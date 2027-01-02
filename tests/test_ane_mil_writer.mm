// Unit tests for the native zero-dependency C++ MIL wire-writer (#235).
//
// Option A (amended ADR-0010): linear_u8_per_channel emitted via
// constexpr_blockwise_shift_scale (CoreML8, specificationVersion=9, weight.bin v2).
//
// Covers:
//   1. Per-channel uint8 affine quantization + [N, K] -> [K, N] transpose.
//   2. weight.bin v2 binary layout (header, 64-byte alignment, 0xDEADBEEF).
//   3. fp16 immediate trap (TensorValue.bytes field 7, NOT floats field 1).
//   4. Manifest.json structure (fileFormatVersion 1.0.0, UUID entries).
//   5. End-to-end single-layer Qwen3.5-4B blk.0.* emit -> CoreML compile & load
//      via AneLayerModel -> MLComputePlan placement -> parity vs Stage 1a fixture.

#include <m1infer/core/ane_mil_writer.hpp>
#include <m1infer/core/qwen4exp_runner.hpp>
#include <m1infer/metal/ane_layer_model.hpp>
#include <m1infer/metal/ane_shared_surface.hpp>
#include <m1infer/weights/gguf.hpp>

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

using namespace m1infer::core;
using namespace m1infer::metal;
using namespace m1infer::weights;

namespace {

float f16_to_f32(std::uint16_t bits) {
    _Float16 h;
    std::memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
}

std::uint16_t f32_to_f16(float value) {
    _Float16 h = static_cast<_Float16>(value);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

std::vector<std::uint8_t> read_file_bytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        return {};
    }
    const std::streamsize n = in.tellg();
    in.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(n));
    if (n > 0) {
        in.read(reinterpret_cast<char*>(buf.data()), n);
    }
    return buf;
}

std::vector<std::uint16_t> read_f16_bin(const std::filesystem::path& path) {
    const auto bytes = read_file_bytes(path);
    std::vector<std::uint16_t> out(bytes.size() / 2);
    if (!bytes.empty()) {
        std::memcpy(out.data(), bytes.data(), out.size() * 2);
    }
    return out;
}

std::uint32_t read_u32_le(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) |
           (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) |
           (static_cast<std::uint32_t>(p[3]) << 24);
}

std::uint64_t read_u64_le(const std::uint8_t* p) {
    std::uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<std::uint64_t>(p[i]) << (i * 8);
    }
    return v;
}

// Minimal protobuf wire-decoder for unit-test verification.
struct PbField {
    std::uint32_t number = 0;
    std::uint32_t wire_type = 0;
    std::uint64_t varint = 0;
    std::vector<std::uint8_t> bytes;
};

std::uint64_t read_varint(const std::uint8_t* buf, std::size_t len, std::size_t& pos) {
    std::uint64_t val = 0;
    int shift = 0;
    while (pos < len) {
        const std::uint8_t b = buf[pos++];
        val |= static_cast<std::uint64_t>(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0) {
            return val;
        }
        shift += 7;
    }
    throw std::runtime_error("truncated varint");
}

std::vector<PbField> decode_pb(const std::uint8_t* buf, std::size_t len) {
    std::vector<PbField> fields;
    std::size_t pos = 0;
    while (pos < len) {
        const std::uint64_t tag = read_varint(buf, len, pos);
        PbField f;
        f.number = static_cast<std::uint32_t>(tag >> 3);
        f.wire_type = static_cast<std::uint32_t>(tag & 7u);
        if (f.wire_type == 0) {
            f.varint = read_varint(buf, len, pos);
        } else if (f.wire_type == 2) {
            const std::uint64_t n = read_varint(buf, len, pos);
            REQUIRE(pos + n <= len);
            f.bytes.assign(buf + pos, buf + pos + n);
            pos += static_cast<std::size_t>(n);
        } else if (f.wire_type == 5) {
            REQUIRE(pos + 4 <= len);
            f.bytes.assign(buf + pos, buf + pos + 4);
            pos += 4;
        } else if (f.wire_type == 1) {
            REQUIRE(pos + 8 <= len);
            f.bytes.assign(buf + pos, buf + pos + 8);
            pos += 8;
        } else {
            throw std::runtime_error("unexpected wire type");
        }
        fields.push_back(std::move(f));
    }
    return fields;
}

std::vector<PbField> decode_pb(const std::string& s) {
    return decode_pb(reinterpret_cast<const std::uint8_t*>(s.data()), s.size());
}

std::vector<PbField> decode_pb(const std::vector<std::uint8_t>& v) {
    return decode_pb(v.data(), v.size());
}

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

std::size_t argmax_row(const std::vector<float>& v, std::size_t offset, std::size_t dim) {
    std::size_t best_i = 0;
    float best_v = v[offset];
    for (std::size_t i = 1; i < dim; ++i) {
        if (v[offset + i] > best_v) {
            best_v = v[offset + i];
            best_i = i;
        }
    }
    return best_i;
}

std::vector<float> load_and_dequant_gguf(const GgufFile& gguf,
                                         const std::string& name,
                                         std::uint64_t& out_dim,
                                         std::uint64_t& in_dim) {
    const TensorDescriptor* info = gguf.find_tensor(name);
    REQUIRE_MESSAGE(info != nullptr, "missing tensor: " << name);
    in_dim = info->dims[0];
    out_dim = (info->n_dims >= 2) ? info->dims[1] : 1;
    std::vector<std::uint8_t> raw(static_cast<std::size_t>(info->byte_size));
    std::ifstream in(gguf.shard_path(info->shard), std::ios::binary);
    REQUIRE(in.good());
    in.seekg(static_cast<std::streamoff>(info->file_offset), std::ios::beg);
    in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(info->byte_size));
    REQUIRE(in.good());
    std::vector<float> dst(static_cast<std::size_t>(in_dim * out_dim));
    dequantize_to_f32(info->type, raw.data(), dst.data(), dst.size());
    return dst;
}

std::vector<float> matmul_f32_nk(const std::vector<std::uint16_t>& x_f16,
                                 std::size_t m,
                                 std::size_t k,
                                 const std::vector<float>& w_nk,
                                 std::size_t n) {
    std::vector<float> out(m * n, 0.0f);
    for (std::size_t r = 0; r < m; ++r) {
        const std::uint16_t* xr = x_f16.data() + r * k;
        float* orow = out.data() + r * n;
        for (std::size_t c = 0; c < n; ++c) {
            const float* wc = w_nk.data() + c * k;
            double acc = 0.0;
            for (std::size_t i = 0; i < k; ++i) {
                acc += static_cast<double>(f16_to_f32(xr[i])) * static_cast<double>(wc[i]);
            }
            orow[c] = static_cast<float>(acc);
        }
    }
    return out;
}

std::vector<float> f16_vec_to_f32(const std::uint16_t* p, std::size_t n) {
    std::vector<float> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = f16_to_f32(p[i]);
    }
    return out;
}

// Inspects MLComputePlan preferred devices for a compiled .mlmodelc function.
bool check_all_matmuls_on_ane(NSURL* compiled_url,
                              NSString* function_name,
                              std::map<std::string, std::string>& matmul_devices,
                              std::map<std::string, int>& device_counts) {
    matmul_devices.clear();
    device_counts.clear();
    if (@available(macOS 14.4, *)) {
        MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
        cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        if (function_name != nil && function_name.length > 0) {
            if (@available(macOS 15.0, *)) {
                cfg.functionName = function_name;
            }
        }
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        __block MLComputePlan* plan = nil;
        __block NSError* load_err = nil;
        [MLComputePlan loadContentsOfURL:compiled_url
                           configuration:cfg
                       completionHandler:^(MLComputePlan* _Nullable p, NSError* _Nullable err) {
                           plan = p;
                           load_err = err;
                           dispatch_semaphore_signal(sem);
                       }];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        if (plan == nil) {
            MESSAGE("MLComputePlan load failed: " << (load_err ? load_err.localizedDescription.UTF8String : "unknown"));
            return false;
        }
        MLModelStructureProgram* prog = plan.modelStructure.program;
        if (prog == nil) {
            return false;
        }
        MLModelStructureProgramFunction* fn = prog.functions[function_name];
        if (fn == nil) {
            return false;
        }
        for (MLModelStructureProgramOperation* op in fn.block.operations) {
            MLComputePlanDeviceUsage* usage = [plan computeDeviceUsageForMLProgramOperation:op];
            if (usage == nil || usage.preferredComputeDevice == nil) {
                continue;
            }
            const std::string dev = std::string(
                NSStringFromClass([usage.preferredComputeDevice class]).UTF8String);
            device_counts[dev] += 1;
            const std::string op_name = std::string(op.operatorName.UTF8String);
            if (op_name.find("matmul") != std::string::npos) {
                const std::string out_name = op.outputs.count > 0
                                                 ? std::string(op.outputs[0].name.UTF8String)
                                                 : "<unnamed>";
                matmul_devices[out_name] = dev;
            }
        }
        if (matmul_devices.empty()) {
            return false;
        }
        for (const auto& [name, dev] : matmul_devices) {
            if (dev.find("NeuralEngine") == std::string::npos) {
                return false;
            }
        }
        return true;
    }
    return false;
}

struct ScopedTempDir {
    std::filesystem::path path;
    explicit ScopedTempDir(const std::string& name)
        : path(std::filesystem::temp_directory_path() / name) {
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

} // namespace

TEST_CASE("quantize_linear_u8_per_channel transposes [N,K]->[K,N] and handles zero row") {
    // N=3 output channels, K=4 input features.
    const std::vector<float> w_nk = {
        -1.0f, 0.0f, 0.5f, 1.0f,   // row 0: symmetric
        0.0f,  0.0f, 0.0f, 0.0f,   // row 1: all zero
        2.0f,  4.0f, 6.0f, 8.0f,   // row 2: strictly positive
    };
    const QuantizedU8Tensor q = quantize_linear_u8_per_channel(w_nk.data(), 3, 4);
    REQUIRE(q.k_dim == 4);
    REQUIRE(q.n_dim == 3);
    REQUIRE(q.data.size() == 12);
    REQUIRE(q.scale_f16.size() == 3);
    REQUIRE(q.offset_u8.size() == 3);

    // Zero row must produce zero scale, offset, and data.
    CHECK(q.scale_f16[1] == 0);
    CHECK(q.offset_u8[1] == 0);
    for (std::size_t k = 0; k < 4; ++k) {
        CHECK(q.data[k * 3 + 1] == 0);
    }

    // Reconstruct and verify max error stays small.
    for (std::size_t n = 0; n < 3; ++n) {
        const float s = f16_to_f32(q.scale_f16[n]);
        const float zp = static_cast<float>(q.offset_u8[n]);
        for (std::size_t k = 0; k < 4; ++k) {
            const float recon = (static_cast<float>(q.data[k * 3 + n]) - zp) * s;
            const float orig = w_nk[n * 4 + k];
            CHECK(std::fabs(recon - orig) <= 0.05f);
        }
    }
}

TEST_CASE("AneWeightBlobWriter produces aligned weight.bin v2 layout") {
    ScopedTempDir td("m1infer_test_ane_wb");
    AneWeightBlobWriter writer;
    const std::vector<std::uint8_t> b0 = {1, 2, 3, 4, 5}; // unaligned length (5 bytes)
    const std::vector<std::uint16_t> b1 = {0x3C00u, 0x4000u};
    const std::uint64_t off0 = writer.append(WeightBlobDtype::Uint8, b0.data(), b0.size());
    const std::uint64_t off1 =
        writer.append(WeightBlobDtype::Float16, b1.data(), b1.size() * sizeof(std::uint16_t));

    CHECK(off0 == 64);
    CHECK(off1 == 192); // align_up(64 + 64 + 5, 64) = 192
    const auto wb_path = td.path / "weight.bin";
    writer.write_to_file(wb_path);

    const auto bytes = read_file_bytes(wb_path);
    REQUIRE(bytes.size() == 192 + 64 + 4);
    CHECK(read_u32_le(bytes.data() + 0) == 2); // count
    CHECK(read_u32_le(bytes.data() + 4) == 2); // version

    // Blob 0 metadata
    CHECK(read_u32_le(bytes.data() + off0 + 0) == 0xDEADBEEFu);
    CHECK(read_u32_le(bytes.data() + off0 + 4) == 3u); // UINT8
    CHECK(read_u64_le(bytes.data() + off0 + 8) == 5u);
    CHECK(read_u64_le(bytes.data() + off0 + 16) == off0 + 64);
    CHECK(std::memcmp(bytes.data() + off0 + 64, b0.data(), b0.size()) == 0);

    // Blob 1 metadata
    CHECK(read_u32_le(bytes.data() + off1 + 0) == 0xDEADBEEFu);
    CHECK(read_u32_le(bytes.data() + off1 + 4) == 1u); // FLOAT16
    CHECK(read_u64_le(bytes.data() + off1 + 8) == 4u);
    CHECK(read_u64_le(bytes.data() + off1 + 16) == off1 + 64);
    CHECK(std::memcmp(bytes.data() + off1 + 64, b1.data(), 4) == 0);
}

TEST_CASE("fp16 immediate TensorValue uses bytes (field 7), never floats (field 1)") {
    const auto v = AneMilTensorValue::from_float16_bytes(0x0011u);
    const std::string encoded = v.encode_mil_value();
    const auto val_fields = decode_pb(encoded);

    bool saw_imm = false;
    for (const auto& f : val_fields) {
        if (f.number == 3 && f.wire_type == 2) { // immediateValue
            saw_imm = true;
            const auto imm_fields = decode_pb(f.bytes);
            REQUIRE(imm_fields.size() == 1);
            REQUIRE(imm_fields[0].number == 1); // tensor
            const auto tv_fields = decode_pb(imm_fields[0].bytes);
            REQUIRE(tv_fields.size() == 1);
            CHECK(tv_fields[0].number == 7); // TensorValue.bytes
            const auto b_fields = decode_pb(tv_fields[0].bytes);
            REQUIRE(b_fields.size() == 1);
            REQUIRE(b_fields[0].number == 1);
            REQUIRE(b_fields[0].bytes.size() == 2);
            CHECK(b_fields[0].bytes[0] == 0x11u);
            CHECK(b_fields[0].bytes[1] == 0x00u);
        }
    }
    CHECK(saw_imm);
}

TEST_CASE("write_ane_manifest_json writes valid CoreML 1.0.0 manifest") {
    ScopedTempDir td("m1infer_test_ane_manifest");
    write_ane_manifest_json(td.path, "ROOT-UUID", "WEIGHTS-UUID");
    const auto raw = read_file_bytes(td.path / "Manifest.json");
    REQUIRE(!raw.empty());
    NSData* data = [NSData dataWithBytes:raw.data() length:raw.size()];
    NSError* err = nil;
    NSDictionary* json = [NSJSONSerialization JSONObjectWithData:data options:0 error:&err];
    REQUIRE((err == nil));
    REQUIRE([json isKindOfClass:[NSDictionary class]]);
    CHECK(std::string([json[@"fileFormatVersion"] UTF8String]) == "1.0.0");
    CHECK(std::string([json[@"rootModelIdentifier"] UTF8String]) == "ROOT-UUID");
    NSDictionary* entries = json[@"itemInfoEntries"];
    REQUIRE([entries isKindOfClass:[NSDictionary class]]);
    CHECK(std::string([entries[@"ROOT-UUID"][@"path"] UTF8String]) ==
          "com.apple.CoreML/model.mlmodel");
    CHECK(std::string([entries[@"WEIGHTS-UUID"][@"path"] UTF8String]) ==
          "com.apple.CoreML/weights");
}

TEST_CASE("native linear_u8_per_channel Qwen3.5-4B layer 0 loads on ANE and matches Stage 1a fixture") {
    const char* env_gguf = std::getenv("M1INFER_QWEN35_GGUF");
    const std::string gguf_path = (env_gguf && env_gguf[0] != '\0')
                                      ? std::string(env_gguf)
                                      : "/Users/justin/models/gguf/Qwen3.5-4B-UD-Q4_K_XL.gguf";
    const std::filesystem::path fix_dir = M1INFER_ANE_STAGE1A_FIXTURE_DIR;

    if (!std::filesystem::exists(gguf_path) || !std::filesystem::exists(fix_dir / "x_in.f16.bin")) {
        MESSAGE("Skipping live single-layer ANE wire-writer test (missing GGUF or fixture)");
        return;
    }

    constexpr std::uint32_t M = 64;
    constexpr std::uint32_t D = 2560;
    constexpr std::uint32_t F = 9216;
    constexpr std::uint32_t Q = 8192;
    constexpr std::uint32_t G = 4096;
    constexpr std::uint32_t H = 32;

    const auto x_in = read_f16_bin(fix_dir / "x_in.f16.bin");
    const auto x_norm = read_f16_bin(fix_dir / "x_norm_ref.f16.bin");
    const auto gdn_out = read_f16_bin(fix_dir / "gdn_out.f16.bin");
    const auto x_out_ref_f16 = read_f16_bin(fix_dir / "x_out_ref.f16.bin");
    REQUIRE(x_in.size() == static_cast<std::size_t>(M) * D);
    REQUIRE(x_norm.size() == static_cast<std::size_t>(M) * D);
    REQUIRE(gdn_out.size() == static_cast<std::size_t>(M) * G);
    REQUIRE(x_out_ref_f16.size() == static_cast<std::size_t>(M) * D);

    // Load ONLY blk.0.* weights directly from GGUF (no full-model load).
    GgufFile gguf = GgufFile::open(gguf_path);
    std::uint64_t n = 0, k = 0;

    auto w_qkv_f32 = load_and_dequant_gguf(gguf, "blk.0.attn_qkv.weight", n, k);
    REQUIRE(n == Q);
    REQUIRE(k == D);
    auto w_gate_f32 = load_and_dequant_gguf(gguf, "blk.0.attn_gate.weight", n, k);
    REQUIRE(n == G);
    REQUIRE(k == D);
    auto w_alpha_f32 = load_and_dequant_gguf(gguf, "blk.0.ssm_alpha.weight", n, k);
    REQUIRE(n == H);
    REQUIRE(k == D);
    auto w_beta_f32 = load_and_dequant_gguf(gguf, "blk.0.ssm_beta.weight", n, k);
    REQUIRE(n == H);
    REQUIRE(k == D);
    auto w_ssm_out_f32 = load_and_dequant_gguf(gguf, "blk.0.ssm_out.weight", n, k);
    REQUIRE(n == D);
    REQUIRE(k == G);
    auto w_post_norm_f32 = load_and_dequant_gguf(gguf, "blk.0.post_attention_norm.weight", n, k);
    REQUIRE(w_post_norm_f32.size() == D);
    auto w_ffn_gate_f32 = load_and_dequant_gguf(gguf, "blk.0.ffn_gate.weight", n, k);
    REQUIRE(n == F);
    REQUIRE(k == D);
    auto w_ffn_up_f32 = load_and_dequant_gguf(gguf, "blk.0.ffn_up.weight", n, k);
    REQUIRE(n == F);
    REQUIRE(k == D);
    auto w_ffn_down_f32 = load_and_dequant_gguf(gguf, "blk.0.ffn_down.weight", n, k);
    REQUIRE(n == D);
    REQUIRE(k == F);

    AneGdnLayerSpec spec;
    spec.bucket_tokens = M;
    spec.d_model = D;
    spec.d_ff = F;
    spec.qkv_dim = Q;
    spec.gate_dim = G;
    spec.ssm_heads = H;
    spec.rms_norm_eps = 1e-6f;
    spec.w_qkv = quantize_linear_u8_per_channel(w_qkv_f32.data(), Q, D);
    spec.w_gate = quantize_linear_u8_per_channel(w_gate_f32.data(), G, D);
    spec.w_alpha = quantize_linear_u8_per_channel(w_alpha_f32.data(), H, D);
    spec.w_beta = quantize_linear_u8_per_channel(w_beta_f32.data(), H, D);
    spec.w_ssm_out = quantize_linear_u8_per_channel(w_ssm_out_f32.data(), D, G);
    spec.w_post_norm_f16.resize(D);
    for (std::uint32_t i = 0; i < D; ++i) {
        spec.w_post_norm_f16[i] = f32_to_f16(w_post_norm_f32[i]);
    }
    spec.w_ffn_gate = quantize_linear_u8_per_channel(w_ffn_gate_f32.data(), F, D);
    spec.w_ffn_up = quantize_linear_u8_per_channel(w_ffn_up_f32.data(), F, D);
    spec.w_ffn_down = quantize_linear_u8_per_channel(w_ffn_down_f32.data(), D, F);

    ScopedTempDir td("m1infer_test_ane_stage2a");
    const std::filesystem::path pkg_dir = td.path / "qwen35_4b_l0_m64_u8_native.mlpackage";
    const AnePackageResult res = write_ane_gdn_layer_mlpackage(spec, pkg_dir);

    // Wire-level structure checks against golden linear_u8_per_channel layout.
    CHECK(res.weight_blob_count == 25u); // 8 * 3 (data, scale, offset) + 1 (w_post_norm fp16)
    CHECK(std::filesystem::exists(pkg_dir / "Manifest.json"));
    CHECK(std::filesystem::exists(pkg_dir / "Data" / "com.apple.CoreML" / "model.mlmodel"));
    CHECK(std::filesystem::exists(pkg_dir / "Data" / "com.apple.CoreML" / "weights" / "weight.bin"));

    const auto model_bytes = read_file_bytes(pkg_dir / "Data" / "com.apple.CoreML" / "model.mlmodel");
    const auto top = decode_pb(model_bytes);
    bool saw_spec_v9 = false, saw_mlprog = false;
    for (const auto& f : top) {
        if (f.number == 1 && f.wire_type == 0) {
            CHECK(f.varint == 9u); // specificationVersion = 9
            saw_spec_v9 = true;
        }
        if (f.number == 502 && f.wire_type == 2) {
            saw_mlprog = true;
            const auto prog = decode_pb(f.bytes);
            bool saw_v1 = false;
            std::map<std::string, std::size_t> op_counts;
            for (const auto& pf : prog) {
                if (pf.number == 1 && pf.wire_type == 0) {
                    CHECK(pf.varint == 1u); // MIL Program.version = 1
                    saw_v1 = true;
                }
                if (pf.number == 2 && pf.wire_type == 2) {
                    const auto fe = decode_pb(pf.bytes);
                    std::string fn_name;
                    std::vector<uint8_t> fn_bytes;
                    for (const auto& ef : fe) {
                        if (ef.number == 1) fn_name.assign(ef.bytes.begin(), ef.bytes.end());
                        if (ef.number == 2) fn_bytes = ef.bytes;
                    }
                    const auto fn = decode_pb(fn_bytes);
                    for (const auto& xf : fn) {
                        if (xf.number == 2) {
                            const std::string opset(xf.bytes.begin(), xf.bytes.end());
                            CHECK(opset == "CoreML8");
                        }
                        if (xf.number == 3) {
                            const auto be = decode_pb(xf.bytes);
                            for (const auto& bf : be) {
                                if (bf.number == 2) {
                                    const auto blk = decode_pb(bf.bytes);
                                    std::size_t n_ops = 0;
                                    for (const auto& kf : blk) {
                                        if (kf.number == 3) ++n_ops;
                                    }
                                    op_counts[fn_name] = n_ops;
                                }
                            }
                        }
                    }
                }
            }
            CHECK(saw_v1);
            CHECK(op_counts["pre_gdn"] == 16u);
            CHECK(op_counts["post_gdn"] == 31u);
        }
    }
    CHECK(saw_spec_v9);
    CHECK(saw_mlprog);

    // Compile once offline for both MLComputePlan placement verification and
    // AneLayerModel loading (AneLayerModel loads pre-compiled .mlmodelc only).
    std::string compiled_path;
    @autoreleasepool {
        NSString* ns_pkg = [NSString stringWithUTF8String:pkg_dir.c_str()];
        NSURL* pkg_url = [NSURL fileURLWithPath:ns_pkg];
        NSError* err = nil;
        NSURL* compiled = [MLModel compileModelAtURL:pkg_url error:&err];
        REQUIRE_MESSAGE((compiled != nil),
                        "compileModelAtURL failed: " << (err ? err.localizedDescription.UTF8String : "unknown"));
        compiled_path = compiled.path.UTF8String;

        std::map<std::string, std::string> pre_mm, post_mm;
        std::map<std::string, int> pre_devs, post_devs;
        const bool pre_ane = check_all_matmuls_on_ane(compiled, @"pre_gdn", pre_mm, pre_devs);
        std::cout << "[stage2a] pre_gdn ANE=" << pre_ane << " matmuls=" << pre_mm.size() << std::endl;
        for (const auto& [name, dev] : pre_mm) {
            std::cout << "  pre_gdn." << name << " -> " << dev << std::endl;
        }
        CHECK(pre_ane);

        const bool post_ane = check_all_matmuls_on_ane(compiled, @"post_gdn", post_mm, post_devs);
        std::cout << "[stage2a] post_gdn ANE=" << post_ane << " matmuls=" << post_mm.size() << std::endl;
        for (const auto& [name, dev] : post_mm) {
            std::cout << "  post_gdn." << name << " -> " << dev << std::endl;
        }
        CHECK(post_ane);
    }

    // Load via CoreML.framework (AneLayerModel) and verify zero-copy execution.
    AneLayerModel pre_model(compiled_path, "pre_gdn");
    AneLayerModel post_model(compiled_path, "post_gdn");
    REQUIRE(pre_model.valid());
    REQUIRE(post_model.valid());

    // Run pre_gdn & post_gdn over zero-copy AneSharedSurface.
    AneSharedSurface s_x_norm({1, M, D}, 2);
    AneSharedSurface s_qkv({1, M, Q}, 2);
    AneSharedSurface s_gate({1, M, G}, 2);
    AneSharedSurface s_alpha({1, M, H}, 2);
    AneSharedSurface s_beta({1, M, H}, 2);
    std::memcpy(s_x_norm.base_address(), x_norm.data(), x_norm.size() * 2);

    pre_model.predict({{"x_norm", &s_x_norm}},
                      {{"qkv", &s_qkv}, {"gate", &s_gate}, {"alpha", &s_alpha}, {"beta", &s_beta}});

    AneSharedSurface s_gdn_out({1, M, G}, 2);
    AneSharedSurface s_x_in({1, M, D}, 2);
    AneSharedSurface s_x_out({1, M, D}, 2);
    std::memcpy(s_gdn_out.base_address(), gdn_out.data(), gdn_out.size() * 2);
    std::memcpy(s_x_in.base_address(), x_in.data(), x_in.size() * 2);

    post_model.predict({{"gdn_out", &s_gdn_out}, {"x_in", &s_x_in}},
                       {{"x_out", &s_x_out}});

    // Parity vs Stage 1a reference.
    const auto ref_qkv = matmul_f32_nk(x_norm, M, D, w_qkv_f32, Q);
    const auto ref_gate = matmul_f32_nk(x_norm, M, D, w_gate_f32, G);
    const auto ref_alpha = matmul_f32_nk(x_norm, M, D, w_alpha_f32, H);
    const auto ref_beta = matmul_f32_nk(x_norm, M, D, w_beta_f32, H);
    const auto ref_x_out = f16_vec_to_f32(x_out_ref_f16.data(), x_out_ref_f16.size());

    const auto out_qkv = f16_vec_to_f32(static_cast<const std::uint16_t*>(s_qkv.base_address()), M * Q);
    const auto out_gate = f16_vec_to_f32(static_cast<const std::uint16_t*>(s_gate.base_address()), M * G);
    const auto out_alpha = f16_vec_to_f32(static_cast<const std::uint16_t*>(s_alpha.base_address()), M * H);
    const auto out_beta = f16_vec_to_f32(static_cast<const std::uint16_t*>(s_beta.base_address()), M * H);
    const auto out_x_out = f16_vec_to_f32(static_cast<const std::uint16_t*>(s_x_out.base_address()), M * D);

    const double cos_qkv = cosine_similarity(out_qkv, ref_qkv);
    const double cos_gate = cosine_similarity(out_gate, ref_gate);
    const double cos_alpha = cosine_similarity(out_alpha, ref_alpha);
    const double cos_beta = cosine_similarity(out_beta, ref_beta);
    const double cos_x_out = cosine_similarity(out_x_out, ref_x_out);

    std::size_t top1_x_out = 0;
    for (std::uint32_t r = 0; r < M; ++r) {
        if (argmax_row(out_x_out, r * D, D) == argmax_row(ref_x_out, r * D, D)) {
            ++top1_x_out;
        }
    }

    std::cout << "[stage2a] parity:"
              << " pre.qkv=" << cos_qkv
              << " pre.gate=" << cos_gate
              << " pre.alpha=" << cos_alpha
              << " pre.beta=" << cos_beta
              << " post.x_out=" << cos_x_out
              << " top1=" << top1_x_out << "/" << M
              << " weight.bin=" << res.weight_bin_bytes << " B"
              << std::endl;

    CHECK(cos_qkv >= 0.999);
    CHECK(cos_gate >= 0.999);
    CHECK(cos_alpha >= 0.999);
    CHECK(cos_beta >= 0.999);
    CHECK(cos_x_out >= 0.999);
    CHECK(top1_x_out == M);
}

TEST_CASE("Ticket 437: write_ane_gdn_proj_layer_mlpackage emits projection-only CoreML8 package") {
    constexpr std::uint32_t M = 8;
    constexpr std::uint32_t D = 16;
    constexpr std::uint32_t Q = 32;
    constexpr std::uint32_t G = 16;
    constexpr std::uint32_t H = 4;

    auto mk_w = [](std::uint32_t n, std::uint32_t k) {
        std::vector<float> f32(static_cast<std::size_t>(n) * k, 0.01f);
        return quantize_linear_u8_per_channel(f32.data(), n, k);
    };

    AneGdnProjLayerSpec spec;
    spec.bucket_tokens = M;
    spec.d_model = D;
    spec.qkv_dim = Q;
    spec.gate_dim = G;
    spec.ssm_heads = H;
    spec.w_qkv = mk_w(Q, D);
    spec.w_gate = mk_w(G, D);
    spec.w_alpha = mk_w(H, D);
    spec.w_beta = mk_w(H, D);
    spec.w_ssm_out = mk_w(D, G);

    ScopedTempDir td("m1infer_test_ane_gdn_proj");
    const std::filesystem::path pkg_dir = td.path / "qwen35moe_l0_m8_proj.mlpackage";
    const AnePackageResult res = write_ane_gdn_proj_layer_mlpackage(spec, pkg_dir);

    // 5 quantized matmuls (qkv, gate, alpha, beta, ssm_out) * 3 blobs each = 15 (no FFN, no post_norm).
    CHECK(res.weight_blob_count == 15u);
    CHECK(std::filesystem::exists(pkg_dir / "Manifest.json"));
    CHECK(std::filesystem::exists(pkg_dir / "Data" / "com.apple.CoreML" / "model.mlmodel"));
    CHECK(std::filesystem::exists(pkg_dir / "Data" / "com.apple.CoreML" / "weights" / "weight.bin"));

    const auto model_bytes = read_file_bytes(pkg_dir / "Data" / "com.apple.CoreML" / "model.mlmodel");
    const auto top = decode_pb(model_bytes);
    bool saw_spec_v9 = false, saw_mlprog = false;
    for (const auto& f : top) {
        if (f.number == 1 && f.wire_type == 0) {
            CHECK(f.varint == 9u);
            saw_spec_v9 = true;
        }
        if (f.number == 502 && f.wire_type == 2) {
            saw_mlprog = true;
            const auto prog = decode_pb(f.bytes);
            std::map<std::string, std::size_t> op_counts;
            for (const auto& pf : prog) {
                if (pf.number == 2 && pf.wire_type == 2) {
                    const auto fe = decode_pb(pf.bytes);
                    std::string fn_name;
                    std::vector<uint8_t> fn_bytes;
                    for (const auto& ef : fe) {
                        if (ef.number == 1) fn_name.assign(ef.bytes.begin(), ef.bytes.end());
                        if (ef.number == 2) fn_bytes = ef.bytes;
                    }
                    const auto fn = decode_pb(fn_bytes);
                    for (const auto& xf : fn) {
                        if (xf.number == 2) {
                            CHECK(std::string(xf.bytes.begin(), xf.bytes.end()) == "CoreML8");
                        }
                        if (xf.number == 3) {
                            const auto be = decode_pb(xf.bytes);
                            for (const auto& bf : be) {
                                if (bf.number == 2) {
                                    const auto blk = decode_pb(bf.bytes);
                                    std::size_t n_ops = 0;
                                    for (const auto& kf : blk) {
                                        if (kf.number == 3) ++n_ops;
                                    }
                                    op_counts[fn_name] = n_ops;
                                }
                            }
                        }
                    }
                }
            }
            CHECK(op_counts["pre_gdn"] == 16u);
            CHECK(op_counts["post_gdn"] == 5u); // constexpr_blockwise_shift_scale + 2 bool + matmul + residual add
        }
    }
    CHECK(saw_spec_v9);
    CHECK(saw_mlprog);
}
