#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/expert_streamed_loader.hpp>
#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/prefix_cache.hpp>
#include <m1infer/core/qwen35_runner.hpp>
#include <m1infer/core/qwen35moe_runner.hpp>
#include <m1infer/core/qwen3next_runner.hpp>
#include <m1infer/core/qwen3next_speculative.hpp>
#include <m1infer/core/warm_turn.hpp>
#include <m1infer/server/generation_engine.hpp>
#include <m1infer/server/model_registry.hpp>
#include <m1infer/weights/gguf.hpp>
#include <m1infer/weights/weight_pack.hpp>

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace m1infer::core;
using m1infer::weights::GgufKvType;
using m1infer::weights::GgmlType;

struct TempFile {
    std::filesystem::path path;
    ~TempFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

void append_u32(std::vector<std::uint8_t>& buf, std::uint32_t v) {
    const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
    buf.insert(buf.end(), p, p + 4);
}
void append_u64(std::vector<std::uint8_t>& buf, std::uint64_t v) {
    const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
    buf.insert(buf.end(), p, p + 8);
}
void append_f32(std::vector<std::uint8_t>& buf, float v) {
    const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
    buf.insert(buf.end(), p, p + 4);
}
void append_str(std::vector<std::uint8_t>& buf, std::string_view s) {
    append_u64(buf, s.size());
    buf.insert(buf.end(), s.begin(), s.end());
}
void append_kv_str(std::vector<std::uint8_t>& buf, std::string_view k, std::string_view v) {
    append_str(buf, k);
    append_u32(buf, static_cast<std::uint32_t>(GgufKvType::String));
    append_str(buf, v);
}
void append_kv_u32(std::vector<std::uint8_t>& buf, std::string_view k, std::uint32_t v) {
    append_str(buf, k);
    append_u32(buf, static_cast<std::uint32_t>(GgufKvType::Uint32));
    append_u32(buf, v);
}
void append_kv_f32(std::vector<std::uint8_t>& buf, std::string_view k, float v) {
    append_str(buf, k);
    append_u32(buf, static_cast<std::uint32_t>(GgufKvType::Float32));
    append_f32(buf, v);
}
void append_kv_str_array(std::vector<std::uint8_t>& buf, std::string_view k,
                         const std::vector<std::string>& values) {
    append_str(buf, k);
    append_u32(buf, static_cast<std::uint32_t>(GgufKvType::Array));
    append_u32(buf, static_cast<std::uint32_t>(GgufKvType::String));
    append_u64(buf, values.size());
    for (const auto& v : values) append_str(buf, v);
}

std::string utf8_encode(std::uint32_t cp) {
    std::string out;
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

// GPT-2 byte-level alphabet: printable bytes map to themselves, the rest to
// code points 256+n. A token list built from this round-trips arbitrary bytes.
std::string gpt2_byte_to_utf8(std::uint8_t b) {
    auto printable = [](int c) {
        return (c >= 33 && c <= 126) || (c >= 161 && c <= 172) || (c >= 174 && c <= 255);
    };
    if (printable(b)) return std::string(1, static_cast<char>(b));
    std::uint32_t n = 0;
    for (int c = 0; c < 256; ++c) {
        if (printable(c)) continue;
        if (c == b) break;
        ++n;
    }
    return utf8_encode(256 + n);
}

std::vector<std::string> byte_tokens() {
    std::vector<std::string> tokens;
    for (int b = 0; b < 256; ++b) tokens.push_back(gpt2_byte_to_utf8(static_cast<std::uint8_t>(b)));
    return tokens;
}

std::uint16_t f32_to_f16(float x) {
    __fp16 h = static_cast<__fp16>(x);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

struct TensorSpec {
    std::string name;
    std::vector<std::uint64_t> dims;
    GgmlType type;
    std::vector<std::uint8_t> data;
    std::uint64_t offset = 0;
};

TensorSpec make_f32_tensor(std::string name, std::vector<std::uint64_t> dims, float fill) {
    std::size_t n = 1;
    for (auto d : dims) n *= d;
    std::vector<std::uint8_t> data(n * 4);
    auto* p = reinterpret_cast<float*>(data.data());
    for (std::size_t i = 0; i < n; ++i) p[i] = fill;
    return {std::move(name), std::move(dims), GgmlType::F32, std::move(data), 0};
}
TensorSpec make_f32_random(std::string name, std::vector<std::uint64_t> dims, std::mt19937& rng,
                           float scale) {
    std::size_t n = 1;
    for (auto d : dims) n *= d;
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<std::uint8_t> data(n * 4);
    auto* p = reinterpret_cast<float*>(data.data());
    for (std::size_t i = 0; i < n; ++i) p[i] = dist(rng);
    return {std::move(name), std::move(dims), GgmlType::F32, std::move(data), 0};
}
TensorSpec make_f16_tensor(std::string name, std::vector<std::uint64_t> dims, std::mt19937& rng,
                           float scale) {
    std::size_t n = 1;
    for (auto d : dims) n *= d;
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<std::uint8_t> data(n * 2);
    auto* p = reinterpret_cast<std::uint16_t*>(data.data());
    for (std::size_t i = 0; i < n; ++i) p[i] = f32_to_f16(dist(rng));
    return {std::move(name), std::move(dims), GgmlType::F16, std::move(data), 0};
}
TensorSpec make_f16_values(std::string name, std::vector<std::uint64_t> dims,
                           const std::vector<std::uint16_t>& values) {
    std::vector<std::uint8_t> data(values.size() * 2);
    std::memcpy(data.data(), values.data(), data.size());
    return {std::move(name), std::move(dims), GgmlType::F16, std::move(data), 0};
}

constexpr std::uint32_t kDModel = 256;
constexpr std::uint32_t kExpertFF = 256;
constexpr std::uint32_t kSharedFF = 256;
constexpr std::uint32_t kExperts = 8;
constexpr std::uint32_t kTopK = 2;

TensorSpec make_f16_uniform_experts(std::string name, std::vector<std::uint64_t> dims,
                                    std::mt19937& rng, float scale) {
    std::size_t n = 1;
    for (auto d : dims) n *= d;
    const std::size_t n_experts = dims.back();
    const std::size_t per_expert = n / n_experts;
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<std::uint8_t> data(n * 2);
    auto* p = reinterpret_cast<std::uint16_t*>(data.data());
    for (std::size_t i = 0; i < per_expert; ++i) p[i] = f32_to_f16(dist(rng));
    for (std::size_t e = 1; e < n_experts; ++e) {
        std::memcpy(p + e * per_expert, p, per_expert * 2);
    }
    return {std::move(name), std::move(dims), GgmlType::F16, std::move(data), 0};
}

void add_layer_common(std::vector<TensorSpec>& tensors, std::mt19937& rng, std::uint32_t l,
                      bool trivial_moe = false) {
    const std::string p = "blk." + std::to_string(l) + ".";
    tensors.push_back(make_f32_tensor(p + "attn_norm.weight", {kDModel}, 1.0f));
    tensors.push_back(make_f32_tensor(p + "post_attention_norm.weight", {kDModel}, 1.0f));
    tensors.push_back(trivial_moe
                          ? make_f32_tensor(p + "ffn_gate_inp.weight", {kDModel, kExperts}, 0.0f)
                          : make_f32_random(p + "ffn_gate_inp.weight", {kDModel, kExperts}, rng,
                                            0.05f));
    tensors.push_back(make_f32_random(p + "ffn_gate_inp_shexp.weight", {kDModel}, rng, 0.02f));
    tensors.push_back(make_f16_tensor(p + "ffn_gate_shexp.weight", {kDModel, kSharedFF}, rng, 0.04f));
    tensors.push_back(make_f16_tensor(p + "ffn_up_shexp.weight", {kDModel, kSharedFF}, rng, 0.04f));
    tensors.push_back(make_f16_tensor(p + "ffn_down_shexp.weight", {kSharedFF, kDModel}, rng, 0.04f));
    auto exp = [&](const std::string& name, std::vector<std::uint64_t> dims) {
        return trivial_moe ? make_f16_uniform_experts(name, std::move(dims), rng, 0.04f)
                           : make_f16_tensor(name, std::move(dims), rng, 0.04f);
    };
    tensors.push_back(exp(p + "ffn_gate_exps.weight", {kDModel, kExpertFF, kExperts}));
    tensors.push_back(exp(p + "ffn_up_exps.weight", {kDModel, kExpertFF, kExperts}));
    tensors.push_back(exp(p + "ffn_down_exps.weight", {kExpertFF, kDModel, kExperts}));
}

// Layer 0 is GatedDeltaNet, layer 1 is full attention. With `qwen3next`
// the GDN layer carries one fused ssm_ba [d_model, 2*n_v] in the GGUF's
// group-interleaved order [b0,b1,a0,a1]; otherwise it carries separate
// ssm_beta / ssm_alpha [d_model, n_v] tensors holding the same values in
// natural head order. Both files are otherwise identical, so their logits
// must agree.
void write_synthetic_hybrid_gguf(const std::filesystem::path& path, bool qwen3next,
                                 bool trivial_moe = false, bool with_tokenizer = false) {
    constexpr std::uint32_t n_q = 4, n_kv = 2, d_head = 128;
    constexpr std::uint32_t ssm_k = 2, ssm_v = 4, ssm_d = 128;
    constexpr std::uint32_t ssm_inner = ssm_v * ssm_d;
    constexpr std::uint32_t ssm_qkv = (2 * ssm_k + ssm_v) * ssm_d;
    constexpr std::uint32_t vocab = 256;
    const std::string arch = qwen3next ? "qwen3next" : "qwen35moe";
    std::mt19937 rng(777);
    std::vector<TensorSpec> tensors;
    tensors.push_back(make_f16_tensor("token_embd.weight", {kDModel, vocab}, rng, 0.05f));
    tensors.push_back(make_f32_tensor("output_norm.weight", {kDModel}, 1.0f));
    tensors.push_back(make_f16_tensor("output.weight", {kDModel, vocab}, rng, 0.05f));

    // blk.0 GatedDeltaNet.
    add_layer_common(tensors, rng, 0, trivial_moe);
    tensors.push_back(make_f16_tensor("blk.0.attn_qkv.weight", {kDModel, ssm_qkv}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.0.attn_gate.weight", {kDModel, ssm_inner}, rng, 0.04f));
    tensors.push_back(make_f32_tensor("blk.0.ssm_a", {ssm_v}, -0.05f));
    tensors.push_back(make_f32_tensor("blk.0.ssm_dt.bias", {ssm_v}, 0.1f));
    {
        // Dedicated RNG so the two fixtures stay aligned despite writing a
        // different number of BA tensors.
        std::mt19937 ba_rng(9001);
        std::uniform_real_distribution<float> dist(-0.1f, 0.1f);
        // GGML layout: dims {in, out} with ne0 (in) fastest, so element
        // (row, col) lives at col * kDModel + row.
        std::vector<std::uint16_t> fused(static_cast<std::size_t>(kDModel) * 2 * ssm_v);
        for (auto& v : fused) v = f32_to_f16(dist(ba_rng));
        if (qwen3next) {
            tensors.push_back(make_f16_values("blk.0.ssm_ba.weight", {kDModel, 2 * ssm_v}, fused));
        } else {
            std::vector<std::uint16_t> beta(static_cast<std::size_t>(kDModel) * ssm_v);
            std::vector<std::uint16_t> alpha(static_cast<std::size_t>(kDModel) * ssm_v);
            for (std::uint32_t row = 0; row < kDModel; ++row) {
                for (std::uint32_t g = 0; g < ssm_k; ++g) {
                    for (std::uint32_t s = 0; s < 4; ++s) {
                        const std::uint16_t val =
                            fused[static_cast<std::size_t>(4 * g + s) * kDModel + row];
                        if (s < 2) {
                            beta[static_cast<std::size_t>(2 * g + s) * kDModel + row] = val;
                        } else {
                            alpha[static_cast<std::size_t>(2 * g + (s - 2)) * kDModel + row] = val;
                        }
                    }
                }
            }
            tensors.push_back(make_f16_values("blk.0.ssm_beta.weight", {kDModel, ssm_v}, beta));
            tensors.push_back(make_f16_values("blk.0.ssm_alpha.weight", {kDModel, ssm_v}, alpha));
        }
    }
    tensors.push_back(make_f32_tensor("blk.0.ssm_conv1d.weight", {4, ssm_qkv}, 0.25f));
    tensors.push_back(make_f32_tensor("blk.0.ssm_norm.weight", {ssm_d}, 1.0f));
    tensors.push_back(make_f16_tensor("blk.0.ssm_out.weight", {ssm_inner, kDModel}, rng, 0.04f));

    // blk.1 full attention: attn_q carries interleaved Q + gate.
    add_layer_common(tensors, rng, 1, trivial_moe);
    tensors.push_back(make_f16_tensor("blk.1.attn_q.weight", {kDModel, n_q * d_head * 2}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.1.attn_k.weight", {kDModel, n_kv * d_head}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.1.attn_v.weight", {kDModel, n_kv * d_head}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.1.attn_output.weight", {n_q * d_head, kDModel}, rng, 0.04f));
    tensors.push_back(make_f32_tensor("blk.1.attn_q_norm.weight", {d_head}, 1.0f));
    tensors.push_back(make_f32_tensor("blk.1.attn_k_norm.weight", {d_head}, 1.0f));

    std::vector<std::uint8_t> hdr;
    append_u32(hdr, 0x46554747u);
    append_u32(hdr, 3u);
    append_u64(hdr, tensors.size());
    append_u64(hdr, 0); // patched below
    std::uint64_t kv_count = 0;
    auto kv_str = [&](std::string_view k, std::string_view v) {
        append_kv_str(hdr, k, v);
        ++kv_count;
    };
    auto kv_u32 = [&](std::string_view k, std::uint32_t v) {
        append_kv_u32(hdr, k, v);
        ++kv_count;
    };
    auto kv_f32 = [&](std::string_view k, float v) {
        append_kv_f32(hdr, k, v);
        ++kv_count;
    };
    kv_str("general.architecture", arch);
    kv_u32(arch + ".block_count", 2);
    kv_u32(arch + ".context_length", 8192);
    kv_u32(arch + ".embedding_length", kDModel);
    kv_u32(arch + ".feed_forward_length", kExpertFF);
    kv_u32(arch + ".expert_count", kExperts);
    kv_u32(arch + ".expert_used_count", kTopK);
    kv_u32(arch + ".expert_feed_forward_length", kExpertFF);
    kv_u32(arch + ".expert_shared_feed_forward_length", kSharedFF);
    kv_u32(arch + ".attention.head_count", n_q);
    kv_u32(arch + ".attention.head_count_kv", n_kv);
    kv_u32(arch + ".attention.key_length", d_head);
    kv_u32(arch + ".attention.value_length", d_head);
    kv_f32(arch + ".attention.layer_norm_rms_epsilon", 1e-6f);
    kv_u32(arch + ".full_attention_interval", 2);
    kv_f32(arch + ".rope.freq_base", 10000000.0f);
    kv_u32(arch + ".rope.dimension_count", 64);
    kv_u32(arch + ".ssm.conv_kernel", 4);
    kv_u32(arch + ".ssm.state_size", ssm_d);
    kv_u32(arch + ".ssm.group_count", ssm_k);
    kv_u32(arch + ".ssm.time_step_rank", ssm_v);
    kv_u32(arch + ".ssm.inner_size", ssm_inner);
    kv_u32("tokenizer.ggml.eos_token_id", 255);
    if (with_tokenizer) {
        auto kv_str_array = [&](std::string_view k, const std::vector<std::string>& v) {
            append_kv_str_array(hdr, k, v);
            ++kv_count;
        };
        kv_str("tokenizer.ggml.model", "gpt2");
        kv_str("tokenizer.ggml.pre", "qwen2");
        kv_str_array("tokenizer.ggml.tokens", byte_tokens());
        kv_str_array("tokenizer.ggml.merges", {});
        kv_str("tokenizer.chat_template",
               "<|im_start|>user\n{{ m.content }}<|im_end|>\n<|im_start|>assistant\n");
    }
    std::memcpy(hdr.data() + 16, &kv_count, 8);

    std::uint64_t cur_off = 0;
    for (auto& t : tensors) {
        cur_off = (cur_off + 31ULL) & ~31ULL;
        t.offset = cur_off;
        cur_off += t.data.size();
        append_str(hdr, t.name);
        append_u32(hdr, static_cast<std::uint32_t>(t.dims.size()));
        for (auto d : t.dims) append_u64(hdr, d);
        append_u32(hdr, static_cast<std::uint32_t>(t.type));
        append_u64(hdr, t.offset);
    }
    while (hdr.size() % 32 != 0) hdr.push_back(0);
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
    std::vector<std::uint8_t> payload(cur_off, 0);
    for (const auto& t : tensors) {
        std::memcpy(payload.data() + t.offset, t.data.data(), t.data.size());
    }
    out.write(reinterpret_cast<const char*>(payload.data()),
              static_cast<std::streamsize>(payload.size()));
}

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0, na = 0, nb = 0;
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

std::vector<std::int32_t> make_tokens(std::uint32_t n) {
    std::vector<std::int32_t> tokens(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        tokens[i] = static_cast<std::int32_t>(10 + (i * 7) % 200);
    }
    return tokens;
}

} // namespace

TEST_CASE("Qwen3NextConfig parses qwen3next GGUF metadata") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen3next.gguf"};
    write_synthetic_hybrid_gguf(tmp.path, /*qwen3next=*/true);

    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    CHECK(pack.architecture() == "qwen3next");
    const auto cfg = Qwen3NextConfig::from_weight_pack(pack);
    CHECK(cfg.architecture == "qwen3next");
    CHECK(cfg.is_moe);
    CHECK(cfg.n_layers == 2);
    CHECK(cfg.n_experts == kExperts);
    CHECK(cfg.top_k_experts == kTopK);
    CHECK(cfg.expert_ff == kExpertFF);
    CHECK(cfg.shared_ff == kSharedFF);
    CHECK(cfg.nextn_predict_layers == 0);
    CHECK_FALSE(cfg.is_full_attention(0));
    CHECK(cfg.is_full_attention(1));
    CHECK(cfg.ssm_config().kv_head_repeat_interleave);
    CHECK(cfg.uses_fused_ssm_ba);
    CHECK(m1infer::weights::WeightPack::open(tmp.path).architecture() != "qwen35moe");
}

TEST_CASE("Qwen3NextRunner splits fused ssm_ba like Qwen35Moe's separate alpha/beta") {
    TempFile next_tmp{std::filesystem::temp_directory_path() / "m1infer_synth_q3n_run.gguf"};
    TempFile moe_tmp{std::filesystem::temp_directory_path() / "m1infer_synth_q35m_twin.gguf"};
    write_synthetic_hybrid_gguf(next_tmp.path, /*qwen3next=*/true, /*trivial_moe=*/true);
    write_synthetic_hybrid_gguf(moe_tmp.path, /*qwen3next=*/false, /*trivial_moe=*/true);

    const auto next_pack = m1infer::weights::WeightPack::open(next_tmp.path);
    const auto moe_pack = m1infer::weights::WeightPack::open(moe_tmp.path);
    CHECK(moe_pack.architecture() == "qwen35moe");
    const auto next_cfg = Qwen3NextConfig::from_weight_pack(next_pack);
    const auto moe_cfg = [&] {
        auto c = Qwen35Config::from_weight_pack(moe_pack);
        CHECK_FALSE(c.uses_fused_ssm_ba);
        // The twin must use the same head mapping so the comparison isolates
        // the fused ssm_ba split.
        c.gdn_kv_head_repeat_interleave = true;
        return c;
    }();

    MemoryLedger next_ledger(13.5);
    MemoryLedger moe_ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    const std::uint64_t slot_bytes = 3ULL * kDModel * kExpertFF * 2ULL; // F16 gate+up+down
    lopts.expert_cache_capacity_bytes_override = 16 * slot_bytes;
    auto next_pool = ExpertStreamedModelPool::load(next_pack, next_ledger, lopts);
    auto moe_pool = ExpertStreamedModelPool::load(moe_pack, moe_ledger, lopts);
    REQUIRE(next_pool.is_loaded());
    REQUIRE(moe_pool.is_loaded());

    Qwen35MoeRunnerOptions next_opts;
    next_opts.max_chunk_tokens = 64;
    next_opts.no_shader_cache = true;
    auto next_runner =
        std::make_unique<Qwen3NextRunner>(next_pool, next_cfg, &next_ledger, next_opts);

    Qwen35MoeRunnerOptions moe_opts;
    moe_opts.max_chunk_tokens = 64;
    moe_opts.no_shader_cache = true;
    auto moe_runner = std::make_unique<Qwen35MoeRunner>(moe_pool, moe_cfg, &moe_ledger, moe_opts);

    const auto tokens = make_tokens(32);
    // Compare one token: a long recurrence amplifies sub-ulp GEMM differences
    // between the fused [M,8] and split [M,4]+[M,4] projections, which would
    // mask a layout bug. One token isolates the split permutation itself.
    const std::vector<std::int32_t> twin_tokens{tokens[0]};
    auto next_state = next_runner->create_prefix_state(4096);
    const auto next_logits = next_runner->eval_logits_f32(twin_tokens, next_state, 0);
    auto moe_state = moe_runner->create_prefix_state(4096);
    const auto moe_logits = moe_runner->eval_logits_f32(twin_tokens, moe_state, 0);
    REQUIRE(next_logits.size() == moe_logits.size());
    const double cos = cosine(next_logits, moe_logits);
    float max_diff = 0.0f;
    for (std::size_t i = 0; i < next_logits.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(next_logits[i] - moe_logits[i]));
    }
    INFO("fused vs split BA: cosine=" << cos << " max_abs_diff=" << max_diff);
    CHECK(cos > 0.9999);
    CHECK(max_diff < 1.0e-2f);

    // The fused path must also agree with itself token-by-token (prefill/decode).
    auto decode_state = next_runner->create_prefix_state(4096);
    std::uint32_t top1_decode = 0;
    for (std::uint32_t i = 0; i < twin_tokens.size(); ++i) {
        const auto cands = next_runner->decode_step(twin_tokens[i], i, decode_state);
        if (i + 1 == twin_tokens.size()) top1_decode = cands[0].token_id;
    }
    const auto argmax = static_cast<std::uint32_t>(
        std::distance(next_logits.begin(), std::max_element(next_logits.begin(), next_logits.end())));
    CHECK(top1_decode == argmax);

    next_runner.reset();
    moe_runner.reset();
    next_pool.unload();
    moe_pool.unload();
    CHECK(next_ledger.reserved_bytes() == 0);
    CHECK(moe_ledger.reserved_bytes() == 0);
}

TEST_CASE("Qwen3NextRunner warm prefix: linear and branched turns reuse SSM checkpoints and match cold prefill") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_q3n_warm.gguf"};
    write_synthetic_hybrid_gguf(tmp.path, /*qwen3next=*/true);

    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    const auto cfg = Qwen3NextConfig::from_weight_pack(pack);
    REQUIRE(cfg.is_moe);

    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    const std::uint64_t slot_bytes = 3ULL * kDModel * kExpertFF * 2ULL; // F16 gate+up+down
    lopts.expert_cache_capacity_bytes_override = 16 * slot_bytes;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
    REQUIRE(pool.is_loaded());

    Qwen35MoeRunnerOptions ropts;
    ropts.max_chunk_tokens = 64;
    ropts.no_shader_cache = true;
    auto runner = std::make_unique<Qwen3NextRunner>(pool, cfg, &ledger, ropts);

    // sys is not page-aligned, so the branch below reuses a partially filled KV
    // page and must copy it (CoW) before writing the divergent suffix.
    std::vector<std::int32_t> sys(40);
    for (std::size_t i = 0; i < sys.size(); ++i) {
        sys[i] = static_cast<std::int32_t>((i * 7 + 3) % 256);
    }
    auto turn1 = sys;
    for (int i = 0; i < 8; ++i) turn1.push_back((i * 11 + 5) % 256);
    auto turn2_linear = turn1;
    for (int i = 0; i < 8; ++i) turn2_linear.push_back((i * 13 + 17) % 256);
    auto turn3_branch = sys;
    for (int i = 0; i < 10; ++i) turn3_branch.push_back((i * 19 + 101) % 256);

    const auto argmax = [](const std::vector<float>& v) -> std::int32_t {
        return static_cast<std::int32_t>(
            std::distance(v.begin(), std::max_element(v.begin(), v.end())));
    };

    // Cold Prefill baselines (F16 KV, matching the Prefix Pool below).
    auto cold_st2 = runner->create_prefix_state(512, m1infer::metal::KvQuantType::F16);
    const auto cold2 = runner->eval_logits_f32(turn2_linear, cold_st2, 0);
    auto cold_st3 = runner->create_prefix_state(512, m1infer::metal::KvQuantType::F16);
    const auto cold3 = runner->eval_logits_f32(turn3_branch, cold_st3, 0);

    Qwen35PrefixPool prefix_pool(cfg, ledger, /*max_pool_pages=*/16, /*max_ram_bytes=*/0,
                                 m1infer::metal::KvQuantType::F16);
    auto warm_st = prefix_pool.create_active_state(512);

    // Turn 1 populates the cache and captures SystemBoundary(40) + TurnTip(48).
    WarmPrefillOptions w1;
    w1.branch_id = 1;
    w1.system_prefix_len = 40;
    WarmPrefillResult r1;
    (void)runner->eval_logits_f32_warm(turn1, prefix_pool, warm_st, w1, &r1);
    CHECK(r1.cache_n == 0);
    CHECK(r1.prompt_n == 48);
    CHECK(r1.checkpoints_captured == 2);

    // The TurnTip checkpoint is the SSM state at the turn boundary.
    const auto tip = prefix_pool.cache().lookup(turn1);
    REQUIRE(tip.checkpoint != nullptr);
    CHECK(tip.checkpoint->token_pos == turn1.size());
    CHECK(tip.checkpoint->kind == CheckpointKind::TurnTip);
    CHECK(tip.checkpoint->accounted_bytes > 0);

    // Turn 2: linear continuation reuses the TurnTip checkpoint and only
    // evaluates the 8 new tokens.
    WarmPrefillOptions w2;
    w2.branch_id = 1;
    WarmPrefillResult r2;
    const auto warm2 = runner->eval_logits_f32_warm(turn2_linear, prefix_pool, warm_st, w2, &r2);
    CHECK(r2.cache_n == 48);
    CHECK(r2.prompt_n == 8);
    CHECK(cosine(warm2, cold2) > 0.9999);
    CHECK(argmax(warm2) == argmax(cold2));

    // Turn 3: branched turn diverges inside the SystemBoundary page, restoring
    // the SSM checkpoint at 40 and CoW-ing the KV page.
    WarmPrefillOptions w3;
    w3.branch_id = 2;
    WarmPrefillResult r3;
    const auto warm3 = runner->eval_logits_f32_warm(turn3_branch, prefix_pool, warm_st, w3, &r3);
    CHECK(r3.cache_n == 40);
    CHECK(r3.prompt_n == 10);
    CHECK(cosine(warm3, cold3) > 0.9999);
    CHECK(argmax(warm3) == argmax(cold3));
    CHECK(prefix_pool.cache().stats().cow_copies >= 1);

    prefix_pool.release();
    runner.reset();
    pool.unload();
    CHECK(ledger.reserved_bytes() == 0);
}


TEST_CASE("Qwen3NextRunner 32-token continuation from a warm prefix matches cold prefill") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_q3n_cont.gguf"};
    write_synthetic_hybrid_gguf(tmp.path, /*qwen3next=*/true);

    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    const auto cfg = Qwen3NextConfig::from_weight_pack(pack);

    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    const std::uint64_t slot_bytes = 3ULL * kDModel * kExpertFF * 2ULL;
    lopts.expert_cache_capacity_bytes_override = 16 * slot_bytes;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
    REQUIRE(pool.is_loaded());

    Qwen35MoeRunnerOptions ropts;
    ropts.max_chunk_tokens = 64;
    ropts.no_shader_cache = true;
    auto runner = std::make_unique<Qwen3NextRunner>(pool, cfg, &ledger, ropts);

    std::vector<std::int32_t> prompt(20);
    for (std::size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = static_cast<std::int32_t>((i * 5 + 9) % 256);
    }
    constexpr int kContinuation = 32;

    // Cold baseline: prefill the prompt, then greedily continue 32 tokens.
    auto cold_st = runner->create_prefix_state(512, m1infer::metal::KvQuantType::F16);
    const auto cold_logits = runner->eval_logits_f32(prompt, cold_st, 0);
    std::vector<std::uint32_t> cold_tokens;
    std::uint32_t next = static_cast<std::uint32_t>(
        std::distance(cold_logits.begin(),
                      std::max_element(cold_logits.begin(), cold_logits.end())));
    for (int i = 0; i < kContinuation; ++i) {
        cold_tokens.push_back(next);
        const auto cands =
            runner->decode_step(static_cast<std::int32_t>(next), prompt.size() + i, cold_st);
        next = cands[0].token_id;
    }

    // Warm: turn 1 prefills and captures the turn tip; turn 2 is a 100% hit.
    Qwen35PrefixPool prefix_pool(cfg, ledger, /*max_pool_pages=*/16, /*max_ram_bytes=*/0,
                                 m1infer::metal::KvQuantType::F16);
    auto warm_st = prefix_pool.create_active_state(512);
    WarmPrefillOptions w;
    w.branch_id = 1;
    WarmPrefillResult r1;
    (void)runner->eval_logits_f32_warm(prompt, prefix_pool, warm_st, w, &r1);
    CHECK(r1.cache_n == 0);
    CHECK(r1.checkpoints_captured == 1); // TurnTip(prompt.size())

    WarmPrefillResult r2;
    const auto warm_logits = runner->eval_logits_f32_warm(prompt, prefix_pool, warm_st, w, &r2);
    CHECK(r2.cache_n == prompt.size());
    CHECK(r2.prompt_n == 0);
    CHECK(cosine(warm_logits, cold_logits) > 0.999);

    // The warm state must continue identically to the cold one for 32 greedy
    // tokens (the hybrid SSM state + KV pages were restored, not re-derived).
    std::uint32_t warm_next = static_cast<std::uint32_t>(
        std::distance(warm_logits.begin(), std::max_element(warm_logits.begin(), warm_logits.end())));
    for (int i = 0; i < kContinuation; ++i) {
        CHECK(warm_next == cold_tokens[static_cast<std::size_t>(i)]);
        const auto cands = runner->decode_step(static_cast<std::int32_t>(cold_tokens[i]),
                                               prompt.size() + i, warm_st);
        warm_next = cands[0].token_id;
    }

    prefix_pool.release();
    runner.reset();
    pool.unload();
    CHECK(ledger.reserved_bytes() == 0);
}


TEST_CASE("qwen3next serve family loads, generates, reports status and unloads") {
    TempFile tmp{std::filesystem::temp_directory_path() /
                 "m1infer_synth_qwen3next_srv.gguf"};
    write_synthetic_hybrid_gguf(tmp.path, /*qwen3next=*/true, /*trivial_moe=*/false,
                                /*with_tokenizer=*/true);

    m1infer::server::ModelEntry entry;
    entry.id = "qwen3next-test";
    entry.path = tmp.path;

    m1infer::server::RealEngineConfig cfg;
    cfg.no_shader_cache = true;
    cfg.max_memory_gib = 3.0;
    auto engine = m1infer::server::make_unified_engine(cfg);

    // Dispatch reaches the qwen3next family rather than falling through to
    // qwen35 (which rejects the architecture at load time).
    CHECK(engine->architecture(entry) == "qwen3next");
    CHECK(engine->max_context_tokens(entry) > 0);
    REQUIRE(engine->tokenize_prompt(entry, "hello") ==
            std::vector<std::int32_t>{104, 101, 108, 108, 111});

    m1infer::server::ResolvedSampling greedy;
    greedy.temperature = 0.0f;
    std::vector<std::string> pieces;
    m1infer::server::GenerationCallbacks cbs;
    cbs.on_token = [&](std::string_view p) { pieces.emplace_back(p); };
    const auto r = engine->generate(entry, "hello", greedy, /*max_tokens=*/3,
                                   /*seed=*/0, cbs);
    CHECK(r.prompt_tokens == 5);
    CHECK(r.timings.predicted_n == 3);
    CHECK(pieces.size() == 3);

    const auto loaded = engine->status();
    REQUIRE(loaded.loaded);
    CHECK(loaded.residency_mode == "Expert-Streamed");
    CHECK(loaded.ledger_prefix_state_bytes > 0);

    // Prefix Store hooks operate on the qwen3next pool, and unload releases
    // every byte the family reserved.
    (void)engine->flush_prefix_state_on_shutdown();
    (void)engine->shed_cold_prefix_state();
    engine->unload();
    CHECK_FALSE(engine->status().loaded);
    CHECK(engine->resident_model_bytes() == 0);
}

TEST_CASE("qwen3next Prefix Store persists and restores a warm prefix across restart") {
    TempFile tmp{std::filesystem::temp_directory_path() /
                 "m1infer_synth_qwen3next_store.gguf"};
    write_synthetic_hybrid_gguf(tmp.path, /*qwen3next=*/true, /*trivial_moe=*/false,
                                /*with_tokenizer=*/true);
    const auto store_dir = std::filesystem::temp_directory_path() /
                           ("m1infer_q3n_prefix_store_" + std::to_string(::getpid()));

    m1infer::server::ModelEntry entry;
    entry.id = "qwen3next-store-test";
    entry.path = tmp.path;

    m1infer::server::RealEngineConfig cfg;
    cfg.no_shader_cache = true;
    cfg.max_memory_gib = 3.0;
    cfg.prefix_store_dir = store_dir;

    m1infer::server::ResolvedSampling greedy;
    greedy.temperature = 0.0f;
    m1infer::server::GenerationCallbacks cbs;
    // The Prefix Store only flushes >= min_sync_flush_tokens (512).
    const std::string prompt(700, 'a');

    {
        auto engine = m1infer::server::make_unified_engine(cfg);
        const auto r = engine->generate(entry, prompt, greedy, /*max_tokens=*/1,
                                       /*seed=*/0, cbs);
        CHECK(r.prompt_tokens == 700);
        CHECK(r.timings.cache_n == 0);
        (void)engine->flush_prefix_state_on_shutdown();
        const auto st = engine->status();
        CHECK(st.prefix_store_segments >= 1);
        CHECK(st.prefix_store_bytes > 0);
        engine->unload();
    }

    {
        auto engine = m1infer::server::make_unified_engine(cfg);
        const auto r = engine->generate(entry, prompt, greedy, /*max_tokens=*/1,
                                       /*seed=*/0, cbs);
        CHECK(r.prompt_tokens == 700);
        // The prefix was restored from disk rather than re-prefilled cold.
        CHECK(r.timings.cache_n > 0);
        CHECK(r.timings.prefix_restore_ms > 0.0);
        engine->unload();
    }

    std::error_code ec;
    std::filesystem::remove_all(store_dir, ec);
}

TEST_CASE("qwen3next adaptive K controller grows on full accept and shrinks on reject") {
    Qwen3NextAdaptiveK ak(/*initial_k=*/3, /*max_k=*/4);
    CHECK(ak.current() == 3);
    CHECK(ak.next_after_round(/*accepted=*/3, /*offered=*/3) == 4);
    CHECK(ak.next_after_round(/*accepted=*/4, /*offered=*/4) == 4); // capped at max_k
    CHECK(ak.next_after_round(/*accepted=*/0, /*offered=*/4) == 1); // floored at 1
    CHECK(ak.next_after_round(/*accepted=*/1, /*offered=*/3) == 2); // accepted + 1
    CHECK(ak.next_after_round(/*accepted=*/0, /*offered=*/0) == 2); // no-op when offered == 0
    ak.reset();
    CHECK(ak.current() == 3);
}

TEST_CASE("qwen3next KV tail rollback zeroes rows across KV Page boundaries without touching prefix") {
    Qwen35Config cfg;
    cfg.n_layers = 4;
    cfg.full_attention_interval = 4; // layer 3 is full attention
    cfg.n_q_heads = 2;
    cfg.n_kv_heads = 2;
    cfg.d_head = 32;
    cfg.ssm_group_count = 2;
    cfg.ssm_time_step_rank = 4;
    cfg.ssm_state_size = 32;
    cfg.ssm_conv_kernel = 4;

    MemoryLedger ledger(1.0);
    Qwen35PrefixPool pool(cfg, ledger, /*max_pool_pages=*/4, 0, m1infer::metal::KvQuantType::Q8_0);
    auto st = pool.create_active_state(512);
    auto* pt = static_cast<std::uint32_t*>(st.page_table_buf.contents());
    pt[0] = 2; // deliberately non-identity physical pages to test page-table indirection
    pt[1] = 1;
    st.current_seq_len = 260;

    // Fill physical pages 2 and 1 with non-zero sentinel bytes.
    const auto view = pool.kv_pool_view();
    REQUIRE(view.k_pools.size() == 1);
    const auto acfg = cfg.attn_config(st.kv_type);
    const std::size_t page_bytes = m1infer::metal::PagedAttention::kv_page_bytes(acfg);
    const std::size_t row_bytes = (acfg.d_head / 32u) * 34u;
    const std::size_t head_stride = static_cast<std::size_t>(acfg.page_tokens) * row_bytes;

    auto* k_pool_base = static_cast<std::uint8_t*>(view.k_pools[0]);
    auto* v_pool_base = static_cast<std::uint8_t*>(view.v_pools[0]);
    std::memset(k_pool_base + 2 * page_bytes, 0x5A, page_bytes);
    std::memset(v_pool_base + 2 * page_bytes, 0xA5, page_bytes);
    std::memset(k_pool_base + 1 * page_bytes, 0x5A, page_bytes);
    std::memset(v_pool_base + 1 * page_bytes, 0xA5, page_bytes);

    CHECK_THROWS_AS(pool.rollback_kv_tail(st, 261), std::invalid_argument);

    const auto rb = pool.rollback_kv_tail(st, 254);
    CHECK(rb.old_len == 260);
    CHECK(rb.new_len == 254);
    CHECK(rb.tokens_rolled_back == 6);
    CHECK(rb.first_page == 0);
    CHECK(rb.last_page == 1);
    CHECK(st.current_seq_len == 254);

    // Verify prefix rows [0, 254) on physical page 2 are intact and tail [254, 256)
    // on page 2 plus [0, 4) on physical page 1 are zeroed for every KV head.
    for (std::uint32_t h = 0; h < acfg.n_kv_heads; ++h) {
        const auto* k_p0 = k_pool_base + 2 * page_bytes + h * head_stride;
        const auto* v_p0 = v_pool_base + 2 * page_bytes + h * head_stride;
        for (std::uint32_t t = 0; t < 254; ++t) {
            CHECK(k_p0[t * row_bytes] == 0x5A);
            CHECK(v_p0[t * row_bytes] == 0xA5);
        }
        for (std::uint32_t t = 254; t < 256; ++t) {
            for (std::size_t b = 0; b < row_bytes; ++b) {
                CHECK(k_p0[t * row_bytes + b] == 0);
                CHECK(v_p0[t * row_bytes + b] == 0);
            }
        }
        const auto* k_p1 = k_pool_base + 1 * page_bytes + h * head_stride;
        const auto* v_p1 = v_pool_base + 1 * page_bytes + h * head_stride;
        for (std::uint32_t t = 0; t < 4; ++t) {
            for (std::size_t b = 0; b < row_bytes; ++b) {
                CHECK(k_p1[t * row_bytes + b] == 0);
                CHECK(v_p1[t * row_bytes + b] == 0);
            }
        }
        // Unwritten tail past old_len on page 1 stays untouched.
        CHECK(k_p1[4 * row_bytes] == 0x5A);
        CHECK(v_p1[4 * row_bytes] == 0xA5);
    }

    pool.release();
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("qwen3next verify_batch matches sequential decode_step and GDN replay matches for all accepted lengths 0..K") {
    TempFile tmp{std::filesystem::temp_directory_path() /
                 ("m1infer_synth_q3n_verify_" + std::to_string(::getpid()) + ".gguf")};
    write_synthetic_hybrid_gguf(tmp.path, /*qwen3next=*/true, /*trivial_moe=*/false);

    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    const auto cfg = Qwen3NextConfig::from_weight_pack(pack);
    MemoryLedger ledger(13.5);
    auto pool = ExpertStreamedModelPool::load(pack, ledger);
    Qwen35MoeRunnerOptions ropts;
    ropts.no_shader_cache = true;
    auto runner = std::make_unique<Qwen3NextRunner>(pool, cfg, &ledger, ropts);

    const std::vector<std::int32_t> prompt = {11, 22, 33, 44, 55, 66, 77, 88};
    const std::vector<std::int32_t> batch = {9, 17, 25, 33, 41}; // M = K + 1 = 5 (K = 4)
    constexpr std::int32_t kCorrectionTok = 53;

    // Reference: sequential decode_step for each token in `batch`, capturing
    // argmax and exact continuation after a correction token at every prefix length 1..5.
    std::vector<std::int32_t> ref_argmax;
    std::vector<std::int32_t> ref_after_correction(batch.size());
    std::vector<std::vector<std::vector<float>>> ref_ssm(batch.size());
    {
        auto st = runner->create_prefix_state(128);
        runner->prefill(prompt, st, 0);
        for (std::size_t i = 0; i < batch.size(); ++i) {
            const auto cands = runner->decode_step(
                batch[i], static_cast<std::uint32_t>(prompt.size() + i), st);
            ref_argmax.push_back(static_cast<std::int32_t>(cands[0].token_id));
            ref_ssm[i].resize(st.ssm_states.size());
            for (std::size_t s = 0; s < st.ssm_states.size(); ++s) {
                const std::size_t nf = st.ssm_states[s].ssm_bytes() / sizeof(float);
                ref_ssm[i][s].assign(st.ssm_states[s].ssm_ptr(),
                                     st.ssm_states[s].ssm_ptr() + nf);
            }
            // Branch a copy for the continuation check at accepted_count = i + 1.
            auto probe = runner->create_prefix_state(128);
            runner->prefill(prompt, probe, 0);
            for (std::size_t j = 0; j <= i; ++j) {
                (void)runner->decode_step(batch[j], static_cast<std::uint32_t>(prompt.size() + j),
                                          probe);
            }
            const auto next_c = runner->decode_step(
                kCorrectionTok, static_cast<std::uint32_t>(prompt.size() + i + 1), probe);
            ref_after_correction[i] = static_cast<std::int32_t>(next_c[0].token_id);
        }
    }

    // Verify batched M = 5 pass and rollback + GDN replay for every accepted count in 0..K-1
    // (adv = accepted + 1 in 1..4) as well as full acceptance (adv = 5).
    for (std::uint32_t adv = 1; adv <= batch.size(); ++adv) {
        auto st = runner->create_prefix_state(128);
        runner->prefill(prompt, st, 0);

        auto& snap = runner->rollback_snapshot();
        snap.ensure_for_state(st);
        snap.snapshot(st);

        const auto got_argmax = runner->verify_batch(
            batch, static_cast<std::uint32_t>(prompt.size()), st);
        REQUIRE(got_argmax == ref_argmax);
        CHECK(st.current_seq_len == prompt.size() + batch.size());
        CHECK(runner->gdn_replay_reserved_bytes() > 0);

        if (adv < batch.size()) {
            const std::uint32_t new_len = static_cast<std::uint32_t>(prompt.size()) + adv;
            (void)rollback_qwen35_kv_tail(cfg, st, new_len);
            snap.rollback_to(st, adv, [&](std::uint32_t n) {
                runner->replay_gdn_from_captured(n, static_cast<std::uint32_t>(prompt.size()), st);
            });
            CHECK(st.current_seq_len == new_len);
        } else {
            snap.discard();
        }

        // Check FP32 SSM state parity and exact greedy continuation after rollback/replay.
        float max_ssm_diff = 0.0f;
        for (std::size_t s = 0; s < st.ssm_states.size(); ++s) {
            const std::size_t nf = st.ssm_states[s].ssm_bytes() / sizeof(float);
            const float* got = st.ssm_states[s].ssm_ptr();
            for (std::size_t k = 0; k < nf; ++k) {
                max_ssm_diff = std::max(max_ssm_diff, std::abs(got[k] - ref_ssm[adv - 1][s][k]));
            }
        }
        INFO("adv=" << adv << " max_ssm_diff=" << max_ssm_diff);
        CHECK(max_ssm_diff < 1e-3f);

        const auto cont = runner->decode_step(
            kCorrectionTok, static_cast<std::uint32_t>(prompt.size() + adv), st);
        CHECK(static_cast<std::int32_t>(cont[0].token_id) == ref_after_correction[adv - 1]);
    }

    runner.reset();
    pool.unload();
    CHECK(ledger.reserved_bytes() == 0);
}

namespace {

void write_synthetic_qwen2_draft_gguf(const std::filesystem::path& path,
                                      std::uint32_t seed = 99u,
                                      std::uint32_t vocab = 256u) {
    constexpr std::uint32_t n_layers = 2;
    constexpr std::uint32_t d_model = 64;
    constexpr std::uint32_t d_ff = 128;
    constexpr std::uint32_t n_q_heads = 2;
    constexpr std::uint32_t n_kv_heads = 1;
    constexpr std::uint32_t d_head = 32;
    constexpr std::uint32_t context_length = 1024;
    constexpr float rms_eps = 1e-6f;
    constexpr float rope_base = 1000000.0f;

    std::mt19937 rng(seed);
    std::vector<TensorSpec> tensors;
    tensors.push_back(make_f16_tensor("token_embd.weight", {d_model, vocab}, rng, 0.05f));
    tensors.push_back(make_f32_tensor("output_norm.weight", {d_model}, 1.0f));
    tensors.push_back(make_f16_tensor("output.weight", {d_model, vocab}, rng, 0.05f));
    for (std::uint32_t l = 0; l < n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        tensors.push_back(make_f32_tensor(p + "attn_norm.weight", {d_model}, 1.0f));
        tensors.push_back(make_f16_tensor(p + "attn_q.weight", {d_model, n_q_heads * d_head}, rng, 0.05f));
        tensors.push_back(make_f16_tensor(p + "attn_k.weight", {d_model, n_kv_heads * d_head}, rng, 0.05f));
        tensors.push_back(make_f16_tensor(p + "attn_v.weight", {d_model, n_kv_heads * d_head}, rng, 0.05f));
        tensors.push_back(make_f16_tensor(p + "attn_output.weight", {n_q_heads * d_head, d_model}, rng, 0.05f));
        tensors.push_back(make_f32_tensor(p + "ffn_norm.weight", {d_model}, 1.0f));
        tensors.push_back(make_f16_tensor(p + "ffn_gate.weight", {d_model, d_ff}, rng, 0.05f));
        tensors.push_back(make_f16_tensor(p + "ffn_up.weight", {d_model, d_ff}, rng, 0.05f));
        tensors.push_back(make_f16_tensor(p + "ffn_down.weight", {d_ff, d_model}, rng, 0.05f));
    }

    std::vector<std::uint8_t> hdr;
    append_u32(hdr, 0x46554747u);
    append_u32(hdr, 3u);
    append_u64(hdr, tensors.size());
    append_u64(hdr, 10u);
    append_kv_str(hdr, "general.architecture", "qwen2");
    append_kv_u32(hdr, "qwen2.block_count", n_layers);
    append_kv_u32(hdr, "qwen2.embedding_length", d_model);
    append_kv_u32(hdr, "qwen2.feed_forward_length", d_ff);
    append_kv_u32(hdr, "qwen2.attention.head_count", n_q_heads);
    append_kv_u32(hdr, "qwen2.attention.head_count_kv", n_kv_heads);
    append_kv_u32(hdr, "qwen2.attention.key_length", d_head);
    append_kv_u32(hdr, "qwen2.context_length", context_length);
    append_kv_f32(hdr, "qwen2.attention.layer_norm_rms_epsilon", rms_eps);
    append_kv_f32(hdr, "qwen2.rope.freq_base", rope_base);

    std::uint64_t cur_off = 0;
    for (const auto& t : tensors) {
        cur_off = (cur_off + 31u) & ~std::uint64_t(31u);
        append_str(hdr, t.name);
        append_u32(hdr, static_cast<std::uint32_t>(t.dims.size()));
        for (std::uint64_t d : t.dims) append_u64(hdr, d);
        append_u32(hdr, static_cast<std::uint32_t>(t.type));
        append_u64(hdr, cur_off);
        cur_off += t.data.size();
    }
    while ((hdr.size() % 32u) != 0) hdr.push_back(0);

    std::vector<std::uint8_t> file_bytes = std::move(hdr);
    const std::size_t data_start = file_bytes.size();
    std::uint64_t written = 0;
    for (const auto& t : tensors) {
        written = (written + 31u) & ~std::uint64_t(31u);
        file_bytes.resize(data_start + written, 0);
        file_bytes.insert(file_bytes.end(), t.data.begin(), t.data.end());
        written += t.data.size();
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(file_bytes.data()),
              static_cast<std::streamsize>(file_bytes.size()));
    REQUIRE(ofs.good());
}

} // namespace

TEST_CASE("qwen3next external draft speculator matches greedy decode across cold, linear warm, and branched warm turns") {
    const std::string pid = std::to_string(::getpid());
    TempFile target_tmp{std::filesystem::temp_directory_path() /
                        ("m1infer_synth_q3n_spec_tgt_" + pid + ".gguf")};
    TempFile draft_tmp{std::filesystem::temp_directory_path() /
                       ("m1infer_synth_q2_spec_dft_" + pid + ".gguf")};
    write_synthetic_hybrid_gguf(target_tmp.path, /*qwen3next=*/true, /*trivial_moe=*/false);
    write_synthetic_qwen2_draft_gguf(draft_tmp.path, /*seed=*/99u, /*vocab=*/256u);

    auto pack = m1infer::weights::WeightPack::open(target_tmp.path);
    const auto cfg = Qwen3NextConfig::from_weight_pack(pack);
    auto draft_gguf = m1infer::weights::GgufFile::open(draft_tmp.path);

    MemoryLedger ledger(13.5);
    Qwen2DraftRunnerOptions dopts;
    dopts.no_shader_cache = true;
    auto draft = Qwen2DraftRunner::load(draft_gguf, ledger, dopts);
    REQUIRE(draft->is_loaded());

    ExpertStreamedLoadOptions lopts;
    lopts.scratch_bytes = kExpertStreamedScratchBytes +
                          draft->ledger_usage().total_bytes() +
                          Qwen35MoeRunner::speculative_rollback_budget_bytes(cfg);
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
    Qwen35MoeRunnerOptions ropts;
    ropts.no_shader_cache = true;
    auto runner = std::make_unique<Qwen3NextRunner>(pool, cfg, &ledger, ropts);
    CHECK(ledger.reserved_bytes() <= kQwen3NextExternalDraftLedgerBudgetBytes);

    const std::vector<std::int32_t> prompt = {11, 22, 33, 44, 55, 66, 77, 88};
    constexpr std::uint32_t gen_tokens = 12;

    // 1. Cold Prefill non-speculative reference.
    std::vector<std::int32_t> ref_tokens;
    {
        auto st = runner->create_prefix_state(128);
        runner->prefill(std::span<const std::int32_t>(prompt.data(), prompt.size() - 1), st, 0);
        auto cands = runner->decode_step(prompt.back(),
                                         static_cast<std::uint32_t>(prompt.size() - 1), st);
        ref_tokens.push_back(static_cast<std::int32_t>(cands[0].token_id));
        for (std::uint32_t i = 1; i < gen_tokens; ++i) {
            cands = runner->decode_step(ref_tokens.back(),
                                        static_cast<std::uint32_t>(prompt.size() - 1 + i), st);
            ref_tokens.push_back(static_cast<std::int32_t>(cands[0].token_id));
        }
    }

    // Persistent draft token history across turns for incremental draft KV sync.
    std::vector<std::int32_t> draft_history;

    // 2. Cold Prefill speculative decode.
    std::vector<std::int32_t> spec_tokens;
    {
        auto st = runner->create_prefix_state(128);
        runner->prefill(std::span<const std::int32_t>(prompt.data(), prompt.size() - 1), st, 0);
        auto cands = runner->decode_step(prompt.back(),
                                         static_cast<std::uint32_t>(prompt.size() - 1), st);
        spec_tokens.push_back(static_cast<std::int32_t>(cands[0].token_id));

        Qwen3NextExternalDraftSpeculator spec(
            *runner, *draft,
            [&cfg](ActivePrefixState& s, std::uint32_t new_len) {
                (void)rollback_qwen35_kv_tail(cfg, s, new_len);
            },
            &draft_history);
        spec.reset(prompt, spec_tokens.back(), static_cast<std::uint32_t>(prompt.size()));
        while (spec_tokens.size() < gen_tokens) {
            const auto round = spec.step(
                st, static_cast<std::uint32_t>(gen_tokens - spec_tokens.size()));
            for (std::int32_t tok : round.emitted) {
                spec_tokens.push_back(tok);
            }
        }
        CHECK(spec_tokens == ref_tokens);
        CHECK(spec.stats().rounds > 0);
        CHECK(spec.stats().drafts_offered > 0);
        CHECK(runner->rollback_snapshot().reserved_bytes() > 0);
        CHECK(st.current_seq_len == prompt.size() + gen_tokens - 1);
        CHECK(draft->current_seq_len() == prompt.size() + gen_tokens - 1);
        CHECK(draft_history.size() == draft->current_seq_len());
    }

    // 3. Linear & Branched Warm Prefix Turns via Qwen35PrefixPool.
    {
        Qwen35PrefixPool prefix_pool(cfg, ledger, /*max_pool_pages=*/16);
        const std::vector<std::int32_t> linear_prompt = {
            11, 22, 33, 44, 55, 66, 77, 88, spec_tokens[0], spec_tokens[1], 101, 102};
        const std::vector<std::int32_t> branch_prompt = {11, 22, 33, 44, 55, 66, 99, 100};

        // Prime target PrefixPool with original prompt.
        {
            auto st = prefix_pool.create_active_state(128);
            (void)runner->eval_logits_f32_warm(prompt, prefix_pool, st);
        }

        auto run_warm_ref = [&](const std::vector<std::int32_t>& p) {
            std::vector<std::int32_t> out;
            auto st = prefix_pool.create_active_state(128);
            const auto logits = runner->eval_logits_f32_warm(p, prefix_pool, st);
            const auto it = std::max_element(logits.begin(), logits.end());
            out.push_back(static_cast<std::int32_t>(it - logits.begin()));
            for (std::uint32_t i = 1; i < gen_tokens; ++i) {
                const auto cands = runner->decode_step(
                    out.back(), static_cast<std::uint32_t>(p.size() - 1 + i), st);
                out.push_back(static_cast<std::int32_t>(cands[0].token_id));
            }
            return out;
        };

        const auto linear_ref = run_warm_ref(linear_prompt);
        const auto branch_ref = run_warm_ref(branch_prompt);

        // 3a. Linear warm turn: draft KV should reuse matching prefix [0..9] (10 tokens).
        {
            std::vector<std::int32_t> linear_spec;
            auto st = prefix_pool.create_active_state(128);
            const auto logits = runner->eval_logits_f32_warm(linear_prompt, prefix_pool, st);
            const auto it = std::max_element(logits.begin(), logits.end());
            linear_spec.push_back(static_cast<std::int32_t>(it - logits.begin()));

            Qwen3NextExternalDraftSpeculator spec(
                *runner, *draft,
                [&prefix_pool](ActivePrefixState& s, std::uint32_t new_len) {
                    (void)prefix_pool.rollback_kv_tail(s, new_len);
                },
                &draft_history);
            spec.reset(linear_prompt, linear_spec.back(),
                       static_cast<std::uint32_t>(linear_prompt.size()));
            CHECK(spec.stats().draft_prefix_reused_tokens == prompt.size() + 2);
            while (linear_spec.size() < gen_tokens) {
                const auto round = spec.step(
                    st, static_cast<std::uint32_t>(gen_tokens - linear_spec.size()));
                for (std::int32_t tok : round.emitted) {
                    linear_spec.push_back(tok);
                }
            }
            CHECK(linear_spec == linear_ref);
            CHECK(st.current_seq_len == linear_prompt.size() + gen_tokens - 1);
            CHECK(draft->current_seq_len() == linear_prompt.size() + gen_tokens - 1);
        }

        // 3b. Branched warm turn: diverges at index 6 -> draft KV rolls back to 6 and
        //     reuses those 6 tokens cleanly.
        {
            std::vector<std::int32_t> branch_spec;
            auto st = prefix_pool.create_active_state(128);
            const auto logits = runner->eval_logits_f32_warm(branch_prompt, prefix_pool, st);
            const auto it = std::max_element(logits.begin(), logits.end());
            branch_spec.push_back(static_cast<std::int32_t>(it - logits.begin()));

            Qwen3NextExternalDraftSpeculator spec(
                *runner, *draft,
                [&prefix_pool](ActivePrefixState& s, std::uint32_t new_len) {
                    (void)prefix_pool.rollback_kv_tail(s, new_len);
                },
                &draft_history);
            spec.reset(branch_prompt, branch_spec.back(),
                       static_cast<std::uint32_t>(branch_prompt.size()));
            CHECK(spec.stats().draft_prefix_reused_tokens == 6);
            while (branch_spec.size() < gen_tokens) {
                const auto round = spec.step(
                    st, static_cast<std::uint32_t>(gen_tokens - branch_spec.size()));
                for (std::int32_t tok : round.emitted) {
                    branch_spec.push_back(tok);
                }
            }
            CHECK(branch_spec == branch_ref);
            CHECK(st.current_seq_len == branch_prompt.size() + gen_tokens - 1);
            CHECK(draft->current_seq_len() == branch_prompt.size() + gen_tokens - 1);
        }

        // 4. Mid-round rollback_last_round (simulating stop token / reasoning budget cut):
        //    rolls back BOTH KV tail and GDN state cleanly so subsequent decode_step matches ref.
        {
            auto st = prefix_pool.create_active_state(128);
            const auto logits = runner->eval_logits_f32_warm(branch_prompt, prefix_pool, st);
            const auto it = std::max_element(logits.begin(), logits.end());
            const std::int32_t first_tok = static_cast<std::int32_t>(it - logits.begin());

            Qwen3NextExternalDraftSpeculator spec(
                *runner, *draft,
                [&prefix_pool](ActivePrefixState& s, std::uint32_t new_len) {
                    (void)prefix_pool.rollback_kv_tail(s, new_len);
                },
                &draft_history);
            spec.set_fixed_k(3);
            spec.reset(branch_prompt, first_tok, static_cast<std::uint32_t>(branch_prompt.size()));
            const auto round = spec.step(st, /*emit_limit=*/4);
            REQUIRE(!round.emitted.empty());
            // Roll back to keeping only 0 of the round's emitted tokens (i.e. keep only
            // `first_tok` fed at pos = branch_prompt.size(), so seq_len == branch_prompt.size() + 1).
            const std::uint32_t target_len = static_cast<std::uint32_t>(branch_prompt.size()) + 1u;
            spec.rollback_last_round(st, /*keep_emitted=*/0);
            CHECK(st.current_seq_len == target_len);
            CHECK(draft->current_seq_len() == target_len);
            CHECK(draft_history.size() == target_len);
            // Continuing with branch_ref[1] at target_len must produce branch_ref[2].
            const auto next_c = runner->decode_step(branch_ref[1], target_len, st);
            CHECK(static_cast<std::int32_t>(next_c[0].token_id) == branch_ref[2]);
        }

        prefix_pool.release();
    }

    // 5. Clean unload releases all draft + GDN snapshot + GDN replay + target bytes to 0.
    draft->unload();
    draft.reset();
    runner.reset();
    pool.unload();
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("qwen3next server engine supports opt-in external draft across cold + branched warm turns and clean unload") {
    const std::string pid = std::to_string(::getpid());
    TempFile target_tmp{std::filesystem::temp_directory_path() /
                        ("m1infer_synth_q3n_srv_draft_" + pid + ".gguf")};
    TempFile draft_tmp{std::filesystem::temp_directory_path() /
                       ("m1infer_synth_q2_srv_draft_" + pid + ".gguf")};
    write_synthetic_hybrid_gguf(target_tmp.path, /*qwen3next=*/true, /*trivial_moe=*/false,
                                /*with_tokenizer=*/true);
    write_synthetic_qwen2_draft_gguf(draft_tmp.path, /*seed=*/123u, /*vocab=*/256u);

    m1infer::server::ModelEntry entry;
    entry.id = "qwen3next-draft-test";
    entry.path = target_tmp.path;

    m1infer::server::RealEngineConfig base_cfg;
    base_cfg.no_shader_cache = true;
    base_cfg.max_memory_gib = 13.5;

    m1infer::server::ResolvedSampling greedy;
    greedy.temperature = 0.0f;

    const std::string turn1_prompt = "hello world alpha";
    const std::string turn2_branch = "hello world beta";

    // Baseline without draft model (cold turn + branched warm turn).
    std::string base_t1, base_t2;
    std::uint64_t base_weights_bytes = 0;
    {
        auto engine = m1infer::server::make_unified_engine(base_cfg);
        m1infer::server::GenerationCallbacks cbs1;
        cbs1.on_token = [&](std::string_view p) { base_t1.append(p); };
        const auto r1 = engine->generate(entry, turn1_prompt, greedy, /*max_tokens=*/8,
                                         /*seed=*/0, cbs1);
        CHECK(r1.timings.predicted_n == 8);
        base_weights_bytes = engine->status().ledger_weights_bytes;

        m1infer::server::GenerationCallbacks cbs2;
        cbs2.on_token = [&](std::string_view p) { base_t2.append(p); };
        const auto r2 = engine->generate(entry, turn2_branch, greedy, /*max_tokens=*/8,
                                         /*seed=*/0, cbs2);
        CHECK(r2.timings.predicted_n == 8);
        engine->unload();
        CHECK(engine->resident_model_bytes() == 0);
    }

    // Opt-in via models.json `draft_model` (cold turn + branched warm turn + non-greedy fallback).
    std::string draft_t1, draft_t2;
    {
        entry.draft_model = draft_tmp.path.string();
        auto engine = m1infer::server::make_unified_engine(base_cfg);
        m1infer::server::GenerationCallbacks cbs1;
        cbs1.on_token = [&](std::string_view p) { draft_t1.append(p); };
        const auto r1 = engine->generate(entry, turn1_prompt, greedy, /*max_tokens=*/8,
                                         /*seed=*/0, cbs1);
        CHECK(r1.timings.predicted_n == 8);
        CHECK(draft_t1 == base_t1);

        const auto st = engine->status();
        REQUIRE(st.loaded);
        CHECK(st.ledger_weights_bytes > base_weights_bytes);
        CHECK(st.ledger_reserved_bytes <= kQwen3NextExternalDraftLedgerBudgetBytes);

        m1infer::server::GenerationCallbacks cbs2;
        cbs2.on_token = [&](std::string_view p) { draft_t2.append(p); };
        const auto r2 = engine->generate(entry, turn2_branch, greedy, /*max_tokens=*/8,
                                         /*seed=*/0, cbs2);
        CHECK(r2.timings.predicted_n == 8);
        CHECK(draft_t2 == base_t2);

        // Non-greedy temperature falls back cleanly without failing.
        m1infer::server::ResolvedSampling sampled;
        sampled.temperature = 0.7f;
        m1infer::server::GenerationCallbacks cbs3;
        const auto r3 = engine->generate(entry, turn2_branch, sampled, /*max_tokens=*/4,
                                         /*seed=*/7, cbs3);
        CHECK(r3.timings.predicted_n == 4);

        engine->unload();
        CHECK_FALSE(engine->status().loaded);
        CHECK(engine->resident_model_bytes() == 0);
        CHECK(engine->status().ledger_reserved_bytes == 0);
    }

    // Opt-in via CLI `RealEngineConfig::draft_model_path` override (serve --draft-model).
    std::string cli_draft_t1;
    {
        entry.draft_model.clear();
        m1infer::server::RealEngineConfig cli_cfg = base_cfg;
        cli_cfg.draft_model_path = draft_tmp.path;
        auto engine = m1infer::server::make_unified_engine(cli_cfg);
        m1infer::server::GenerationCallbacks cbs;
        cbs.on_token = [&](std::string_view p) { cli_draft_t1.append(p); };
        const auto r = engine->generate(entry, turn1_prompt, greedy, /*max_tokens=*/8,
                                        /*seed=*/0, cbs);
        CHECK(r.timings.predicted_n == 8);
        CHECK(cli_draft_t1 == base_t1);
        CHECK(engine->status().ledger_weights_bytes > base_weights_bytes);
        engine->unload();
        CHECK(engine->status().ledger_reserved_bytes == 0);
    }
}

TEST_CASE("qwen3next external draft deducts draft + rollback budget from Expert Cache and guards draft context cap") {
    const std::string pid = std::to_string(::getpid());
    TempFile target_tmp{std::filesystem::temp_directory_path() /
                        ("m1infer_synth_q3n_budget_" + pid + ".gguf")};
    TempFile draft_tmp{std::filesystem::temp_directory_path() /
                       ("m1infer_synth_q2_budget_" + pid + ".gguf")};
    write_synthetic_hybrid_gguf(target_tmp.path, /*qwen3next=*/true, /*trivial_moe=*/false);
    write_synthetic_qwen2_draft_gguf(draft_tmp.path, /*seed=*/77u, /*vocab=*/256u);

    const auto pack = m1infer::weights::WeightPack::open(target_tmp.path);
    const auto cfg = Qwen3NextConfig::from_weight_pack(pack);
    const auto draft_gguf = m1infer::weights::GgufFile::open(draft_tmp.path);

    // Compare Expert Cache capacity with vs without external draft budget deduction.
    std::uint64_t base_cache_cap = 0;
    {
        MemoryLedger ledger(13.5);
        auto pool = ExpertStreamedModelPool::load(pack, ledger);
        base_cache_cap = pool.budget().expert_cache_capacity_bytes;
        pool.unload();
        CHECK(ledger.reserved_bytes() == 0);
    }

    {
        MemoryLedger ledger(13.5);
        Qwen2DraftRunnerOptions dopts;
        dopts.no_shader_cache = true;
        dopts.max_context_tokens = 256; // 1 KV page -> cap = 256 tokens
        auto draft = Qwen2DraftRunner::load(draft_gguf, ledger, dopts);
        REQUIRE(draft->is_loaded());

        CHECK(Qwen3NextExternalDraftSpeculator::draft_max_context(*draft) == 256);
        CHECK(Qwen3NextExternalDraftSpeculator::can_speculate_for_prompt(*draft, 254));
        CHECK_FALSE(Qwen3NextExternalDraftSpeculator::can_speculate_for_prompt(*draft, 255));

        const std::uint64_t extra_budget =
            draft->ledger_usage().total_bytes() +
            Qwen35MoeRunner::speculative_rollback_budget_bytes(cfg);
        ExpertStreamedLoadOptions lopts;
        lopts.scratch_bytes += extra_budget;
        auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
        CHECK(pool.budget().expert_cache_capacity_bytes + extra_budget <= base_cache_cap + 16384u);
        CHECK(pool.budget().expert_cache_capacity_bytes < base_cache_cap);

        draft->unload();
        draft.reset();
        pool.unload();
        CHECK(ledger.reserved_bytes() == 0);
    }
}
