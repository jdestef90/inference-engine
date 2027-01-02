#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace m1infer::core {

// Converts float32 to IEEE 754 binary16 bit representation (round-to-nearest-even).
std::uint16_t ane_f32_to_f16_bits(float value);

// MIL data types (from apple/coremltools mlmodel/format/MIL.proto).
enum class MilDataType : std::uint32_t {
    Bool = 1,
    String = 2,
    Float16 = 10,
    Float32 = 11,
    Int8 = 21,
    Int32 = 23,
    Int4 = 25,
    Uint8 = 31,
    Uint16 = 32,
    Uint4 = 35,
};

// CoreML weight.bin v2 blob metadata dtype identifiers.
enum class WeightBlobDtype : std::uint32_t {
    Float16 = 1,
    Float32 = 2,
    Uint8 = 3,
    Int8 = 4,
    Uint4 = 11,
};

// Per-channel affine uint8 quantized weight matrix stored in [K, N] row-major
// layout for direct consumption by MIL matmul(x[1, M, K], W[K, N]) with
// transpose_y=false via constexpr_blockwise_shift_scale.
struct QuantizedU8Tensor {
    std::uint32_t k_dim = 0; // Input / reduction dimension (rows of [K, N]).
    std::uint32_t n_dim = 0; // Output / channel dimension (cols of [K, N]).
    std::vector<std::uint8_t> data;       // [k_dim * n_dim], row-major [K, N].
    std::vector<std::uint16_t> scale_f16; // [n_dim], IEEE 754 binary16 LE bits.
    std::vector<std::uint8_t> offset_u8;  // [n_dim], zero-point per output channel.
};

// Quantizes a row-major float32 matrix of shape [out_dim, in_dim] (GGUF order:
// N rows x K cols) into per-channel affine uint8 in [K, N] layout.
// Matches coremltools linear_u8_per_channel: dequant = (data - offset) * scale.
QuantizedU8Tensor quantize_linear_u8_per_channel(const float* weight_nk,
                                                  std::uint32_t out_dim,
                                                  std::uint32_t in_dim);

// Writes CoreML weight.bin v2 (64-byte header + 64-byte-aligned metadata records
// with sentinel 0xDEADBEEF followed by raw payload bytes).
class AneWeightBlobWriter {
public:
    static constexpr std::uint32_t kVersion = 2;
    static constexpr std::uint32_t kSentinel = 0xDEADBEEFu;
    static constexpr std::uint64_t kAlignment = 64;
    static constexpr std::string_view kModelPathPrefix = "@model_path/weights/weight.bin";

    // Appends a blob and returns the byte offset of its 64-byte metadata record
    // inside weight.bin (the offset stored in MIL BlobFileValue.offset).
    std::uint64_t append(WeightBlobDtype dtype, const void* data, std::size_t size_bytes);

    std::uint32_t blob_count() const { return blob_count_; }
    std::size_t size_bytes() const { return buffer_.size(); }

    // Finalizes the storage header (count, version=2) and writes weight.bin.
    void write_to_file(const std::filesystem::path& path);

private:
    std::uint32_t blob_count_ = 0;
    std::vector<std::uint8_t> buffer_;
};

// Minimal, zero-dependency protobuf wire-format encoder for CoreML8 MLProgram
// graphs (MIL.proto / Model.proto). Reusable by #245 for both GDN and
// full-attention layers.
class AneMilTensorValue {
public:
    static AneMilTensorValue from_bool(bool v);
    static AneMilTensorValue from_string(std::string v);
    static AneMilTensorValue from_int32_vec(std::vector<std::int32_t> v);
    static AneMilTensorValue from_float32_scalar(float v);
    // Trap: fp16 immediates MUST be encoded in TensorValue.bytes (field 7),
    // never TensorValue.floats (field 1).
    static AneMilTensorValue from_float16_bytes(std::uint16_t fp16_bits);
    static AneMilTensorValue from_blob(MilDataType dtype,
                                       std::vector<std::uint64_t> shape,
                                       std::uint64_t weight_bin_offset,
                                       std::string file_name = std::string(AneWeightBlobWriter::kModelPathPrefix));

    MilDataType dtype() const { return dtype_; }
    const std::vector<std::uint64_t>& shape() const { return shape_; }
    bool is_blob() const { return is_blob_; }

    // Serializes this value as a MIL::Value protobuf message.
    std::string encode_mil_value() const;

private:
    enum class Kind { Bool, String, Int32Vec, Float32Scalar, Float16Bytes, Blob };

    Kind kind_ = Kind::Bool;
    MilDataType dtype_ = MilDataType::Bool;
    std::vector<std::uint64_t> shape_;
    bool is_blob_ = false;
    bool bool_val_ = false;
    std::string str_val_;
    std::vector<std::int32_t> i32_vals_;
    float f32_val_ = 0.0f;
    std::uint16_t f16_bits_ = 0;
    std::uint64_t blob_offset_ = 0;
};

struct AneMilNamedType {
    std::string name;
    MilDataType dtype = MilDataType::Float16;
    std::vector<std::uint64_t> shape;
};

struct AneMilArgumentBinding {
    bool is_name = true;
    std::string name;
    AneMilTensorValue value;

    static AneMilArgumentBinding var(std::string n) {
        AneMilArgumentBinding b;
        b.is_name = true;
        b.name = std::move(n);
        return b;
    }

    static AneMilArgumentBinding val(AneMilTensorValue v) {
        AneMilArgumentBinding b;
        b.is_name = false;
        b.value = std::move(v);
        return b;
    }
};

struct AneMilOperation {
    std::string type;
    std::map<std::string, std::vector<AneMilArgumentBinding>> inputs;
    std::vector<AneMilNamedType> outputs;
    std::map<std::string, AneMilTensorValue> attributes;
};

struct AneMilFunction {
    std::string name;
    std::string opset = "CoreML8";
    std::vector<AneMilNamedType> inputs;
    std::vector<AneMilNamedType> outputs;
    std::vector<AneMilOperation> operations;
};

// Serializes a CoreML Model protobuf (specificationVersion=9, MLProgram v1)
// containing one or more MIL functions with matching ModelDescription entries.
std::string encode_coreml_mlprogram_model(const std::vector<AneMilFunction>& functions,
                                          const std::string& default_function_name);

// Specification for a single Qwen3.5-style GDN transformer layer package with
// two functions: pre_gdn(x_norm) -> (qkv, gate, alpha, beta) and
// post_gdn(gdn_out, x_in) -> (x_out).
struct AneGdnLayerSpec {
    std::uint32_t bucket_tokens = 64;
    std::uint32_t d_model = 2560;
    std::uint32_t d_ff = 9216;
    std::uint32_t qkv_dim = 8192;
    std::uint32_t gate_dim = 4096;
    std::uint32_t ssm_heads = 32;
    float rms_norm_eps = 1e-6f;

    QuantizedU8Tensor w_qkv;    // [d_model, qkv_dim]
    QuantizedU8Tensor w_gate;   // [d_model, gate_dim]
    QuantizedU8Tensor w_alpha;  // [d_model, ssm_heads]
    QuantizedU8Tensor w_beta;   // [d_model, ssm_heads]
    QuantizedU8Tensor w_ssm_out; // [gate_dim, d_model]
    std::vector<std::uint16_t> w_post_norm_f16; // [d_model], fp16 LE bits
    QuantizedU8Tensor w_ffn_gate; // [d_model, d_ff]
    QuantizedU8Tensor w_ffn_up;   // [d_model, d_ff]
    QuantizedU8Tensor w_ffn_down; // [d_ff, d_model]
};

// Specification for a projection-only GDN transformer layer package (used by
// MoE architectures where FFN stays on Metal GPU) with two functions:
// pre_gdn(x_norm) -> (qkv, gate, alpha, beta) and
// post_gdn(gdn_out, x_in) -> (x_out) containing only ssm_out + residual add.
struct AneGdnProjLayerSpec {
    std::uint32_t bucket_tokens = 64;
    std::uint32_t d_model = 2560;
    std::uint32_t qkv_dim = 8192;
    std::uint32_t gate_dim = 4096;
    std::uint32_t ssm_heads = 32;

    QuantizedU8Tensor w_qkv;     // [d_model, qkv_dim]
    QuantizedU8Tensor w_gate;    // [d_model, gate_dim]
    QuantizedU8Tensor w_alpha;   // [d_model, ssm_heads]
    QuantizedU8Tensor w_beta;    // [d_model, ssm_heads]
    QuantizedU8Tensor w_ssm_out; // [gate_dim, d_model]
};

struct AnePackageResult {
    std::filesystem::path pkg_dir;
    std::size_t model_bytes = 0;
    std::size_t weight_bin_bytes = 0;
    std::uint32_t weight_blob_count = 0;
    std::string root_model_identifier;
    std::string weights_identifier;
};

// Writes Manifest.json inside `pkg_dir` matching CoreML's package format 1.0.0.
void write_ane_manifest_json(const std::filesystem::path& pkg_dir,
                             std::string_view root_model_identifier,
                             std::string_view weights_identifier);

// Emits a complete .mlpackage directory (`Manifest.json`,
// `Data/com.apple.CoreML/model.mlmodel`, `Data/com.apple.CoreML/weights/weight.bin`)
// for a single GDN layer using linear_u8_per_channel (constexpr_blockwise_shift_scale).
AnePackageResult write_ane_gdn_layer_mlpackage(const AneGdnLayerSpec& spec,
                                               const std::filesystem::path& pkg_dir);

// Emits a complete .mlpackage directory for a projection-only GDN layer
// (pre_gdn + post_gdn with ssm_out residual add only, no dense SwiGLU FFN).
AnePackageResult write_ane_gdn_proj_layer_mlpackage(const AneGdnProjLayerSpec& spec,
                                                    const std::filesystem::path& pkg_dir);

} // namespace m1infer::core
