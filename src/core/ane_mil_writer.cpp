#include <m1infer/core/ane_mil_writer.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>

namespace m1infer::core {

// --- Minimal IEEE 754 binary16 helpers (round-to-nearest-even) ---

std::uint16_t ane_f32_to_f16_bits(float value) {
    _Float16 h = static_cast<_Float16>(value);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

namespace {

float f16_to_f32(std::uint16_t bits) {
    _Float16 h;
    std::memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
}

// --- Zero-dependency protobuf wire-format encoder ---

class ProtoWriter {
public:
    void write_varint(std::uint64_t v) {
        while (v >= 0x80u) {
            out_.push_back(static_cast<char>((v & 0x7Fu) | 0x80u));
            v >>= 7;
        }
        out_.push_back(static_cast<char>(v));
    }

    void write_tag(std::uint32_t field_number, std::uint32_t wire_type) {
        write_varint((static_cast<std::uint64_t>(field_number) << 3) | wire_type);
    }

    void write_uint64(std::uint32_t field_number, std::uint64_t v) {
        write_tag(field_number, 0);
        write_varint(v);
    }

    void write_enum(std::uint32_t field_number, std::uint32_t v) {
        write_uint64(field_number, v);
    }

    void write_bytes(std::uint32_t field_number, const void* data, std::size_t size) {
        write_tag(field_number, 2);
        write_varint(size);
        out_.append(static_cast<const char*>(data), size);
    }

    void write_string(std::uint32_t field_number, std::string_view s) {
        write_bytes(field_number, s.data(), s.size());
    }

    void write_message(std::uint32_t field_number, const std::string& msg) {
        write_bytes(field_number, msg.data(), msg.size());
    }

    void write_map_entry(std::uint32_t field_number,
                         std::string_view key,
                         const std::string& value_msg) {
        ProtoWriter entry;
        entry.write_string(1, key);
        entry.write_message(2, value_msg);
        write_message(field_number, entry.take());
    }

    void write_packed_uint64(std::uint32_t field_number, const std::vector<std::uint64_t>& vals) {
        ProtoWriter packed;
        for (std::uint64_t v : vals) {
            packed.write_varint(v);
        }
        write_message(field_number, packed.take());
    }

    void write_packed_int32(std::uint32_t field_number, const std::vector<std::int32_t>& vals) {
        ProtoWriter packed;
        for (std::int32_t v : vals) {
            // Protobuf int32 negative values are sign-extended to 64-bit two's complement.
            packed.write_varint(static_cast<std::uint64_t>(static_cast<std::int64_t>(v)));
        }
        write_message(field_number, packed.take());
    }

    void write_packed_bool(std::uint32_t field_number, bool v) {
        const std::uint8_t b = v ? 1u : 0u;
        write_bytes(field_number, &b, 1);
    }

    void write_packed_float(std::uint32_t field_number, float v) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        std::uint8_t le[4] = {
            static_cast<std::uint8_t>(bits & 0xFFu),
            static_cast<std::uint8_t>((bits >> 8) & 0xFFu),
            static_cast<std::uint8_t>((bits >> 16) & 0xFFu),
            static_cast<std::uint8_t>((bits >> 24) & 0xFFu),
        };
        write_bytes(field_number, le, sizeof(le));
    }

    std::string take() { return std::move(out_); }

private:
    std::string out_;
};

// --- MIL protobuf message builders ---

std::string encode_value_type(MilDataType dtype, const std::vector<std::uint64_t>& shape) {
    ProtoWriter tensor_type;
    tensor_type.write_enum(1, static_cast<std::uint32_t>(dtype));
    if (!shape.empty()) {
        tensor_type.write_uint64(2, shape.size());
        for (std::uint64_t dim : shape) {
            ProtoWriter const_dim;
            const_dim.write_uint64(1, dim);
            ProtoWriter dim_msg;
            dim_msg.write_message(1, const_dim.take());
            tensor_type.write_message(3, dim_msg.take());
        }
    }
    ProtoWriter value_type;
    value_type.write_message(1, tensor_type.take());
    return value_type.take();
}

std::string encode_named_value_type(const AneMilNamedType& nt) {
    ProtoWriter w;
    w.write_string(1, nt.name);
    w.write_message(2, encode_value_type(nt.dtype, nt.shape));
    return w.take();
}

std::string encode_operation(const AneMilOperation& op) {
    ProtoWriter w;
    w.write_string(1, op.type);

    for (const auto& [input_name, bindings] : op.inputs) {
        ProtoWriter arg;
        for (const auto& b : bindings) {
            ProtoWriter binding;
            if (b.is_name) {
                binding.write_string(1, b.name);
            } else {
                binding.write_message(2, b.value.encode_mil_value());
            }
            arg.write_message(1, binding.take());
        }
        w.write_map_entry(2, input_name, arg.take());
    }

    for (const auto& out : op.outputs) {
        w.write_message(3, encode_named_value_type(out));
    }

    for (const auto& [attr_name, attr_val] : op.attributes) {
        w.write_map_entry(5, attr_name, attr_val.encode_mil_value());
    }

    return w.take();
}

std::string encode_mil_function(const AneMilFunction& fn) {
    ProtoWriter blk;
    for (const auto& out : fn.outputs) {
        blk.write_string(2, out.name);
    }
    for (const auto& op : fn.operations) {
        blk.write_message(3, encode_operation(op));
    }

    ProtoWriter w;
    for (const auto& inp : fn.inputs) {
        w.write_message(1, encode_named_value_type(inp));
    }
    w.write_string(2, fn.opset);
    w.write_map_entry(3, fn.opset, blk.take());
    return w.take();
}

constexpr std::uint32_t kArrayFeatureFloat16 = 65552u; // 0x10010
constexpr std::uint32_t kArrayFeatureFloat32 = 65568u; // 0x10020

std::uint32_t to_array_feature_dtype(MilDataType dt) {
    if (dt == MilDataType::Float16) {
        return kArrayFeatureFloat16;
    }
    if (dt == MilDataType::Float32) {
        return kArrayFeatureFloat32;
    }
    throw std::invalid_argument("Unsupported ModelDescription feature dtype");
}

std::string encode_feature_description(const AneMilNamedType& nt) {
    ProtoWriter arr;
    arr.write_packed_uint64(1, nt.shape);
    arr.write_enum(2, to_array_feature_dtype(nt.dtype));

    ProtoWriter ftype;
    ftype.write_message(5, arr.take());

    ProtoWriter feat;
    feat.write_string(1, nt.name);
    feat.write_message(3, ftype.take());
    return feat.take();
}

std::string encode_model_description(const std::vector<AneMilFunction>& functions,
                                     const std::string& default_function_name) {
    ProtoWriter desc;
    for (const auto& fn : functions) {
        ProtoWriter fdesc;
        fdesc.write_string(1, fn.name);
        for (const auto& inp : fn.inputs) {
            fdesc.write_message(2, encode_feature_description(inp));
        }
        for (const auto& out : fn.outputs) {
            fdesc.write_message(3, encode_feature_description(out));
        }
        desc.write_message(20, fdesc.take());
    }
    desc.write_string(21, default_function_name);
    return desc.take();
}

void write_u32_le(std::vector<std::uint8_t>& buf, std::size_t off, std::uint32_t v) {
    buf[off + 0] = static_cast<std::uint8_t>(v & 0xFFu);
    buf[off + 1] = static_cast<std::uint8_t>((v >> 8) & 0xFFu);
    buf[off + 2] = static_cast<std::uint8_t>((v >> 16) & 0xFFu);
    buf[off + 3] = static_cast<std::uint8_t>((v >> 24) & 0xFFu);
}

void write_u64_le(std::vector<std::uint8_t>& buf, std::size_t off, std::uint64_t v) {
    for (std::size_t i = 0; i < 8; ++i) {
        buf[off + i] = static_cast<std::uint8_t>((v >> (i * 8)) & 0xFFu);
    }
}

std::uint64_t align_up(std::uint64_t v, std::uint64_t align) {
    return (v + align - 1) & ~(align - 1);
}

std::string generate_uuid_v4() {
    static constexpr char kHex[] = "0123456789ABCDEF";
    std::random_device rd;
    std::uint8_t b[16];
    for (std::size_t i = 0; i < 16; i += 4) {
        const std::uint32_t r = rd();
        b[i + 0] = static_cast<std::uint8_t>(r & 0xFFu);
        b[i + 1] = static_cast<std::uint8_t>((r >> 8) & 0xFFu);
        b[i + 2] = static_cast<std::uint8_t>((r >> 16) & 0xFFu);
        b[i + 3] = static_cast<std::uint8_t>((r >> 24) & 0xFFu);
    }
    b[6] = static_cast<std::uint8_t>((b[6] & 0x0Fu) | 0x40u); // version 4
    b[8] = static_cast<std::uint8_t>((b[8] & 0x3Fu) | 0x80u); // variant 1
    std::string out;
    out.reserve(36);
    for (std::size_t i = 0; i < 16; ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) {
            out.push_back('-');
        }
        out.push_back(kHex[(b[i] >> 4) & 0x0Fu]);
        out.push_back(kHex[b[i] & 0x0Fu]);
    }
    return out;
}

// --- Graph op emitters ---

void emit_const_bool(std::vector<AneMilOperation>& ops, const std::string& name, bool value) {
    AneMilOperation op;
    op.type = "const";
    op.outputs.push_back({name, MilDataType::Bool, {}});
    op.attributes["val"] = AneMilTensorValue::from_bool(value);
    op.attributes["name"] = AneMilTensorValue::from_string(name);
    ops.push_back(std::move(op));
}

void emit_const_int32_vec(std::vector<AneMilOperation>& ops,
                          const std::string& name,
                          std::vector<std::int32_t> vals) {
    AneMilOperation op;
    op.type = "const";
    op.outputs.push_back({name, MilDataType::Int32, {vals.size()}});
    op.attributes["val"] = AneMilTensorValue::from_int32_vec(std::move(vals));
    op.attributes["name"] = AneMilTensorValue::from_string(name);
    ops.push_back(std::move(op));
}

void emit_const_f16_scalar(std::vector<AneMilOperation>& ops,
                           const std::string& name,
                           float value) {
    AneMilOperation op;
    op.type = "const";
    op.outputs.push_back({name, MilDataType::Float16, {}});
    op.attributes["val"] = AneMilTensorValue::from_float16_bytes(ane_f32_to_f16_bits(value));
    op.attributes["name"] = AneMilTensorValue::from_string(name);
    ops.push_back(std::move(op));
}

void emit_const_f32_scalar(std::vector<AneMilOperation>& ops,
                           const std::string& name,
                           float value) {
    AneMilOperation op;
    op.type = "const";
    op.outputs.push_back({name, MilDataType::Float32, {}});
    op.attributes["val"] = AneMilTensorValue::from_float32_scalar(value);
    op.attributes["name"] = AneMilTensorValue::from_string(name);
    ops.push_back(std::move(op));
}

void emit_const_f16_blob(std::vector<AneMilOperation>& ops,
                         AneWeightBlobWriter& blobs,
                         const std::string& name,
                         const std::vector<std::uint16_t>& data,
                         const std::vector<std::uint64_t>& shape) {
    const std::uint64_t off =
        blobs.append(WeightBlobDtype::Float16, data.data(), data.size() * sizeof(std::uint16_t));
    AneMilOperation op;
    op.type = "const";
    op.outputs.push_back({name, MilDataType::Float16, shape});
    op.attributes["val"] = AneMilTensorValue::from_blob(MilDataType::Float16, shape, off);
    op.attributes["name"] = AneMilTensorValue::from_string(name);
    ops.push_back(std::move(op));
}

void validate_quantized_tensor(const QuantizedU8Tensor& w,
                               std::uint32_t expected_k,
                               std::uint32_t expected_n,
                               const char* label) {
    if (w.k_dim != expected_k || w.n_dim != expected_n) {
        throw std::invalid_argument(std::string("AneGdnLayerSpec: shape mismatch for ") + label);
    }
    const std::size_t expected_data = static_cast<std::size_t>(expected_k) * expected_n;
    if (w.data.size() != expected_data || w.scale_f16.size() != expected_n ||
        w.offset_u8.size() != expected_n) {
        throw std::invalid_argument(std::string("AneGdnLayerSpec: buffer size mismatch for ") + label);
    }
}

void emit_quantized_matmul(std::vector<AneMilOperation>& ops,
                           AneWeightBlobWriter& blobs,
                           const std::string& out_name,
                           const std::string& x_name,
                           std::uint32_t bucket_tokens,
                           const QuantizedU8Tensor& w) {
    const std::uint64_t data_off =
        blobs.append(WeightBlobDtype::Uint8, w.data.data(), w.data.size());
    const std::uint64_t scale_off =
        blobs.append(WeightBlobDtype::Float16, w.scale_f16.data(),
                     w.scale_f16.size() * sizeof(std::uint16_t));
    const std::uint64_t offset_off =
        blobs.append(WeightBlobDtype::Uint8, w.offset_u8.data(), w.offset_u8.size());

    const std::string w_name = "w_" + out_name + "_quantized";
    const std::vector<std::uint64_t> kn_shape = {w.k_dim, w.n_dim};
    const std::vector<std::uint64_t> per_ch_shape = {1, w.n_dim};

    AneMilOperation deq;
    deq.type = "constexpr_blockwise_shift_scale";
    deq.inputs["data"] = {
        AneMilArgumentBinding::val(
            AneMilTensorValue::from_blob(MilDataType::Uint8, kn_shape, data_off))};
    deq.inputs["scale"] = {
        AneMilArgumentBinding::val(
            AneMilTensorValue::from_blob(MilDataType::Float16, per_ch_shape, scale_off))};
    deq.inputs["offset"] = {
        AneMilArgumentBinding::val(
            AneMilTensorValue::from_blob(MilDataType::Uint8, per_ch_shape, offset_off))};
    deq.outputs.push_back({w_name, MilDataType::Float16, kn_shape});
    deq.attributes["name"] = AneMilTensorValue::from_string(w_name);
    ops.push_back(std::move(deq));

    const std::string tx_name = out_name + "_transpose_x_0";
    const std::string ty_name = out_name + "_transpose_y_0";
    emit_const_bool(ops, tx_name, false);
    emit_const_bool(ops, ty_name, false);

    AneMilOperation mm;
    mm.type = "matmul";
    mm.inputs["x"] = {AneMilArgumentBinding::var(x_name)};
    mm.inputs["y"] = {AneMilArgumentBinding::var(w_name)};
    mm.inputs["transpose_x"] = {AneMilArgumentBinding::var(tx_name)};
    mm.inputs["transpose_y"] = {AneMilArgumentBinding::var(ty_name)};
    mm.outputs.push_back({out_name, MilDataType::Float16, {1, bucket_tokens, w.n_dim}});
    mm.attributes["name"] = AneMilTensorValue::from_string(out_name);
    ops.push_back(std::move(mm));
}

void emit_binary_op(std::vector<AneMilOperation>& ops,
                    const std::string& type,
                    const std::string& out_name,
                    const std::string& x_name,
                    const std::string& y_name,
                    const std::vector<std::uint64_t>& out_shape) {
    AneMilOperation op;
    op.type = type;
    op.inputs["x"] = {AneMilArgumentBinding::var(x_name)};
    op.inputs["y"] = {AneMilArgumentBinding::var(y_name)};
    op.outputs.push_back({out_name, MilDataType::Float16, out_shape});
    op.attributes["name"] = AneMilTensorValue::from_string(out_name);
    ops.push_back(std::move(op));
}

void write_binary_file(const std::filesystem::path& path, const void* data, std::size_t size) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Failed to open file for writing: " + path.string());
    }
    if (size > 0) {
        out.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
    }
    if (!out) {
        throw std::runtime_error("Failed to write file: " + path.string());
    }
}

} // namespace

// --- Public API ---

QuantizedU8Tensor quantize_linear_u8_per_channel(const float* weight_nk,
                                                  std::uint32_t out_dim,
                                                  std::uint32_t in_dim) {
    if (weight_nk == nullptr || out_dim == 0 || in_dim == 0) {
        throw std::invalid_argument("quantize_linear_u8_per_channel: invalid arguments");
    }

    QuantizedU8Tensor q;
    q.k_dim = in_dim;
    q.n_dim = out_dim;
    q.data.resize(static_cast<std::size_t>(in_dim) * out_dim);
    q.scale_f16.resize(out_dim);
    q.offset_u8.resize(out_dim);

    for (std::uint32_t n = 0; n < out_dim; ++n) {
        const float* row = weight_nk + static_cast<std::size_t>(n) * in_dim;
        float w_min = 0.0f;
        float w_max = 0.0f;
        for (std::uint32_t k = 0; k < in_dim; ++k) {
            const float v = row[k];
            if (v < w_min) w_min = v;
            if (v > w_max) w_max = v;
        }

        const float range = w_max - w_min;
        if (range == 0.0f) {
            q.scale_f16[n] = 0;
            q.offset_u8[n] = 0;
            for (std::uint32_t k = 0; k < in_dim; ++k) {
                q.data[static_cast<std::size_t>(k) * out_dim + n] = 0;
            }
            continue;
        }

        const float scale_f32 = range / 255.0f;
        const std::uint16_t scale_bits = ane_f32_to_f16_bits(scale_f32);
        const float s_eff = f16_to_f32(scale_bits);
        const float inv_s = (s_eff != 0.0f) ? (1.0f / s_eff) : (1.0f / scale_f32);
        const int zp = std::clamp(static_cast<int>(std::lround(-w_min * inv_s)), 0, 255);

        q.scale_f16[n] = scale_bits;
        q.offset_u8[n] = static_cast<std::uint8_t>(zp);

        for (std::uint32_t k = 0; k < in_dim; ++k) {
            const int qi = std::clamp(static_cast<int>(std::lround(row[k] * inv_s)) + zp, 0, 255);
            q.data[static_cast<std::size_t>(k) * out_dim + n] = static_cast<std::uint8_t>(qi);
        }
    }

    return q;
}

std::uint64_t AneWeightBlobWriter::append(WeightBlobDtype dtype,
                                          const void* data,
                                          std::size_t size_bytes) {
    if (buffer_.empty()) {
        // Reserve 64-byte storage header (filled in write_to_file).
        buffer_.assign(kAlignment, 0);
    }

    const std::uint64_t meta_offset = align_up(buffer_.size(), kAlignment);
    const std::uint64_t payload_offset = meta_offset + kAlignment;
    const std::uint64_t new_end = payload_offset + size_bytes;
    buffer_.resize(static_cast<std::size_t>(new_end), 0);

    // 64-byte blob metadata record: sentinel, mil_dtype, size_in_bytes, offset, reserved zeros.
    write_u32_le(buffer_, static_cast<std::size_t>(meta_offset + 0), kSentinel);
    write_u32_le(buffer_, static_cast<std::size_t>(meta_offset + 4), static_cast<std::uint32_t>(dtype));
    write_u64_le(buffer_, static_cast<std::size_t>(meta_offset + 8), size_bytes);
    write_u64_le(buffer_, static_cast<std::size_t>(meta_offset + 16), payload_offset);

    if (size_bytes > 0 && data != nullptr) {
        std::memcpy(buffer_.data() + payload_offset, data, size_bytes);
    }

    ++blob_count_;
    return meta_offset;
}

void AneWeightBlobWriter::write_to_file(const std::filesystem::path& path) {
    if (buffer_.empty()) {
        buffer_.assign(kAlignment, 0);
    }
    write_u32_le(buffer_, 0, blob_count_);
    write_u32_le(buffer_, 4, kVersion);
    std::filesystem::create_directories(path.parent_path());
    write_binary_file(path, buffer_.data(), buffer_.size());
}

AneMilTensorValue AneMilTensorValue::from_bool(bool v) {
    AneMilTensorValue tv;
    tv.kind_ = Kind::Bool;
    tv.dtype_ = MilDataType::Bool;
    tv.bool_val_ = v;
    return tv;
}

AneMilTensorValue AneMilTensorValue::from_string(std::string v) {
    AneMilTensorValue tv;
    tv.kind_ = Kind::String;
    tv.dtype_ = MilDataType::String;
    tv.str_val_ = std::move(v);
    return tv;
}

AneMilTensorValue AneMilTensorValue::from_int32_vec(std::vector<std::int32_t> v) {
    AneMilTensorValue tv;
    tv.kind_ = Kind::Int32Vec;
    tv.dtype_ = MilDataType::Int32;
    tv.shape_ = {v.size()};
    tv.i32_vals_ = std::move(v);
    return tv;
}

AneMilTensorValue AneMilTensorValue::from_float32_scalar(float v) {
    AneMilTensorValue tv;
    tv.kind_ = Kind::Float32Scalar;
    tv.dtype_ = MilDataType::Float32;
    tv.f32_val_ = v;
    return tv;
}

AneMilTensorValue AneMilTensorValue::from_float16_bytes(std::uint16_t fp16_bits) {
    AneMilTensorValue tv;
    tv.kind_ = Kind::Float16Bytes;
    tv.dtype_ = MilDataType::Float16;
    tv.f16_bits_ = fp16_bits;
    return tv;
}

AneMilTensorValue AneMilTensorValue::from_blob(MilDataType dtype,
                                               std::vector<std::uint64_t> shape,
                                               std::uint64_t weight_bin_offset,
                                               std::string file_name) {
    AneMilTensorValue tv;
    tv.kind_ = Kind::Blob;
    tv.dtype_ = dtype;
    tv.shape_ = std::move(shape);
    tv.is_blob_ = true;
    tv.blob_offset_ = weight_bin_offset;
    tv.str_val_ = std::move(file_name);
    return tv;
}

std::string AneMilTensorValue::encode_mil_value() const {
    ProtoWriter val;
    val.write_message(2, encode_value_type(dtype_, shape_));

    if (kind_ == Kind::Blob) {
        ProtoWriter bfv;
        bfv.write_string(1, str_val_);
        bfv.write_uint64(2, blob_offset_);
        val.write_message(5, bfv.take());
        return val.take();
    }

    ProtoWriter tv;
    switch (kind_) {
        case Kind::Bool: {
            ProtoWriter rep;
            rep.write_packed_bool(1, bool_val_);
            tv.write_message(3, rep.take());
            break;
        }
        case Kind::String: {
            ProtoWriter rep;
            rep.write_string(1, str_val_);
            tv.write_message(4, rep.take());
            break;
        }
        case Kind::Int32Vec: {
            ProtoWriter rep;
            rep.write_packed_int32(1, i32_vals_);
            tv.write_message(2, rep.take());
            break;
        }
        case Kind::Float32Scalar: {
            ProtoWriter rep;
            rep.write_packed_float(1, f32_val_);
            tv.write_message(1, rep.take());
            break;
        }
        case Kind::Float16Bytes: {
            // Trap: fp16 immediate tensors MUST use TensorValue.bytes (field 7).
            std::uint8_t le[2] = {
                static_cast<std::uint8_t>(f16_bits_ & 0xFFu),
                static_cast<std::uint8_t>((f16_bits_ >> 8) & 0xFFu),
            };
            ProtoWriter bytes_msg;
            bytes_msg.write_bytes(1, le, sizeof(le));
            tv.write_message(7, bytes_msg.take());
            break;
        }
        case Kind::Blob:
            break;
    }

    ProtoWriter imm;
    imm.write_message(1, tv.take());
    val.write_message(3, imm.take());
    return val.take();
}

std::string encode_coreml_mlprogram_model(const std::vector<AneMilFunction>& functions,
                                          const std::string& default_function_name) {
    if (functions.empty()) {
        throw std::invalid_argument("encode_coreml_mlprogram_model: at least one function required");
    }

    ProtoWriter prog;
    prog.write_uint64(1, 1); // MIL::Program.version = 1
    for (const auto& fn : functions) {
        prog.write_map_entry(2, fn.name, encode_mil_function(fn));
    }

    ProtoWriter model;
    model.write_uint64(1, 9); // CoreML specificationVersion = 9 (macOS 15 / CoreML8)
    model.write_message(2, encode_model_description(functions, default_function_name));
    model.write_message(502, prog.take()); // Model.mlProgram = 502
    return model.take();
}

void write_ane_manifest_json(const std::filesystem::path& pkg_dir,
                             std::string_view root_model_identifier,
                             std::string_view weights_identifier) {
    std::ostringstream oss;
    oss << "{\n"
        << "    \"fileFormatVersion\": \"1.0.0\",\n"
        << "    \"itemInfoEntries\": {\n"
        << "        \"" << weights_identifier << "\": {\n"
        << "            \"author\": \"com.apple.CoreML\",\n"
        << "            \"description\": \"CoreML Model Weights\",\n"
        << "            \"name\": \"weights\",\n"
        << "            \"path\": \"com.apple.CoreML/weights\"\n"
        << "        },\n"
        << "        \"" << root_model_identifier << "\": {\n"
        << "            \"author\": \"com.apple.CoreML\",\n"
        << "            \"description\": \"CoreML Model Specification\",\n"
        << "            \"name\": \"model.mlmodel\",\n"
        << "            \"path\": \"com.apple.CoreML/model.mlmodel\"\n"
        << "        }\n"
        << "    },\n"
        << "    \"rootModelIdentifier\": \"" << root_model_identifier << "\"\n"
        << "}\n";
    const std::string json = oss.str();
    std::filesystem::create_directories(pkg_dir);
    write_binary_file(pkg_dir / "Manifest.json", json.data(), json.size());
}

AnePackageResult write_ane_gdn_layer_mlpackage(const AneGdnLayerSpec& spec,
                                               const std::filesystem::path& pkg_dir) {
    const std::uint32_t M = spec.bucket_tokens;
    const std::uint32_t D = spec.d_model;
    const std::uint32_t F = spec.d_ff;
    const std::uint32_t Q = spec.qkv_dim;
    const std::uint32_t G = spec.gate_dim;
    const std::uint32_t H = spec.ssm_heads;

    if (M == 0 || D == 0 || F == 0 || Q == 0 || G == 0 || H == 0) {
        throw std::invalid_argument("AneGdnLayerSpec: all dimensions must be non-zero");
    }
    validate_quantized_tensor(spec.w_qkv, D, Q, "w_qkv");
    validate_quantized_tensor(spec.w_gate, D, G, "w_gate");
    validate_quantized_tensor(spec.w_alpha, D, H, "w_alpha");
    validate_quantized_tensor(spec.w_beta, D, H, "w_beta");
    validate_quantized_tensor(spec.w_ssm_out, G, D, "w_ssm_out");
    if (spec.w_post_norm_f16.size() != D) {
        throw std::invalid_argument("AneGdnLayerSpec: w_post_norm_f16 size mismatch");
    }
    validate_quantized_tensor(spec.w_ffn_gate, D, F, "w_ffn_gate");
    validate_quantized_tensor(spec.w_ffn_up, D, F, "w_ffn_up");
    validate_quantized_tensor(spec.w_ffn_down, F, D, "w_ffn_down");

    AneWeightBlobWriter blobs;

    // --- Function 1: pre_gdn ---
    AneMilFunction pre_fn;
    pre_fn.name = "pre_gdn";
    pre_fn.opset = "CoreML8";
    pre_fn.inputs = {{"x_norm", MilDataType::Float16, {1, M, D}}};
    pre_fn.outputs = {
        {"qkv", MilDataType::Float16, {1, M, Q}},
        {"gate", MilDataType::Float16, {1, M, G}},
        {"alpha", MilDataType::Float16, {1, M, H}},
        {"beta", MilDataType::Float16, {1, M, H}},
    };
    emit_quantized_matmul(pre_fn.operations, blobs, "qkv", "x_norm", M, spec.w_qkv);
    emit_quantized_matmul(pre_fn.operations, blobs, "gate", "x_norm", M, spec.w_gate);
    emit_quantized_matmul(pre_fn.operations, blobs, "alpha", "x_norm", M, spec.w_alpha);
    emit_quantized_matmul(pre_fn.operations, blobs, "beta", "x_norm", M, spec.w_beta);

    // --- Function 2: post_gdn ---
    AneMilFunction post_fn;
    post_fn.name = "post_gdn";
    post_fn.opset = "CoreML8";
    post_fn.inputs = {
        {"gdn_out", MilDataType::Float16, {1, M, G}},
        {"x_in", MilDataType::Float16, {1, M, D}},
    };
    post_fn.outputs = {{"x_out", MilDataType::Float16, {1, M, D}}};

    const std::vector<std::uint64_t> d_shape = {1, M, D};
    const std::vector<std::uint64_t> d_red_shape = {1, M, 1};
    const std::vector<std::uint64_t> f_shape = {1, M, F};

    emit_quantized_matmul(post_fn.operations, blobs, "ssm_out", "gdn_out", M, spec.w_ssm_out);
    emit_binary_op(post_fn.operations, "add", "resid_attn", "x_in", "ssm_out", d_shape);

    // RMSNorm: sq -> reduce_mean -> add(eps) -> rsqrt -> mul -> mul(w_post_norm)
    emit_binary_op(post_fn.operations, "mul", "h_sq", "resid_attn", "resid_attn", d_shape);
    emit_const_int32_vec(post_fn.operations, "h_mean_sq_axes_0", {-1});
    emit_const_bool(post_fn.operations, "h_mean_sq_keep_dims_0", true);
    {
        AneMilOperation rm;
        rm.type = "reduce_mean";
        rm.inputs["x"] = {AneMilArgumentBinding::var("h_sq")};
        rm.inputs["axes"] = {AneMilArgumentBinding::var("h_mean_sq_axes_0")};
        rm.inputs["keep_dims"] = {AneMilArgumentBinding::var("h_mean_sq_keep_dims_0")};
        rm.outputs.push_back({"h_mean_sq", MilDataType::Float16, d_red_shape});
        rm.attributes["name"] = AneMilTensorValue::from_string("h_mean_sq");
        post_fn.operations.push_back(std::move(rm));
    }
    emit_const_f16_scalar(post_fn.operations, "rms_eps_f16", spec.rms_norm_eps);
    emit_binary_op(post_fn.operations, "add", "h_mean_eps", "h_mean_sq", "rms_eps_f16", d_red_shape);
    emit_const_f32_scalar(post_fn.operations, "h_inv_rms_epsilon_0", 1e-12f);
    {
        AneMilOperation rs;
        rs.type = "rsqrt";
        rs.inputs["x"] = {AneMilArgumentBinding::var("h_mean_eps")};
        rs.inputs["epsilon"] = {AneMilArgumentBinding::var("h_inv_rms_epsilon_0")};
        rs.outputs.push_back({"h_inv_rms", MilDataType::Float16, d_red_shape});
        rs.attributes["name"] = AneMilTensorValue::from_string("h_inv_rms");
        post_fn.operations.push_back(std::move(rs));
    }
    emit_binary_op(post_fn.operations, "mul", "h_scaled", "resid_attn", "h_inv_rms", d_shape);
    emit_const_f16_blob(post_fn.operations, blobs, "w_post_norm", spec.w_post_norm_f16, {1, 1, D});
    emit_binary_op(post_fn.operations, "mul", "h_norm", "h_scaled", "w_post_norm", d_shape);

    // SwiGLU FFN + residual add
    emit_quantized_matmul(post_fn.operations, blobs, "ffn_gate", "h_norm", M, spec.w_ffn_gate);
    emit_quantized_matmul(post_fn.operations, blobs, "ffn_up", "h_norm", M, spec.w_ffn_up);
    {
        AneMilOperation silu;
        silu.type = "silu";
        silu.inputs["x"] = {AneMilArgumentBinding::var("ffn_gate")};
        silu.outputs.push_back({"silu", MilDataType::Float16, f_shape});
        silu.attributes["name"] = AneMilTensorValue::from_string("silu");
        post_fn.operations.push_back(std::move(silu));
    }
    emit_binary_op(post_fn.operations, "mul", "swiglu", "silu", "ffn_up", f_shape);
    emit_quantized_matmul(post_fn.operations, blobs, "ffn_down", "swiglu", M, spec.w_ffn_down);
    emit_binary_op(post_fn.operations, "add", "x_out", "resid_attn", "ffn_down", d_shape);

    // --- Emit .mlpackage directory ---
    const std::string model_bytes = encode_coreml_mlprogram_model({pre_fn, post_fn}, "pre_gdn");
    const std::filesystem::path data_dir = pkg_dir / "Data" / "com.apple.CoreML";
    const std::filesystem::path weights_dir = data_dir / "weights";
    std::filesystem::create_directories(weights_dir);

    write_binary_file(data_dir / "model.mlmodel", model_bytes.data(), model_bytes.size());
    blobs.write_to_file(weights_dir / "weight.bin");

    const std::string root_id = generate_uuid_v4();
    const std::string weights_id = generate_uuid_v4();
    write_ane_manifest_json(pkg_dir, root_id, weights_id);

    AnePackageResult res;
    res.pkg_dir = pkg_dir;
    res.model_bytes = model_bytes.size();
    res.weight_bin_bytes = blobs.size_bytes();
    res.weight_blob_count = blobs.blob_count();
    res.root_model_identifier = root_id;
    res.weights_identifier = weights_id;
    return res;
}

AnePackageResult write_ane_gdn_proj_layer_mlpackage(const AneGdnProjLayerSpec& spec,
                                                    const std::filesystem::path& pkg_dir) {
    const std::uint32_t M = spec.bucket_tokens;
    const std::uint32_t D = spec.d_model;
    const std::uint32_t Q = spec.qkv_dim;
    const std::uint32_t G = spec.gate_dim;
    const std::uint32_t H = spec.ssm_heads;

    if (M == 0 || D == 0 || Q == 0 || G == 0 || H == 0) {
        throw std::invalid_argument("AneGdnProjLayerSpec: all dimensions must be non-zero");
    }
    validate_quantized_tensor(spec.w_qkv, D, Q, "w_qkv");
    validate_quantized_tensor(spec.w_gate, D, G, "w_gate");
    validate_quantized_tensor(spec.w_alpha, D, H, "w_alpha");
    validate_quantized_tensor(spec.w_beta, D, H, "w_beta");
    validate_quantized_tensor(spec.w_ssm_out, G, D, "w_ssm_out");

    AneWeightBlobWriter blobs;

    // --- Function 1: pre_gdn ---
    AneMilFunction pre_fn;
    pre_fn.name = "pre_gdn";
    pre_fn.opset = "CoreML8";
    pre_fn.inputs = {{"x_norm", MilDataType::Float16, {1, M, D}}};
    pre_fn.outputs = {
        {"qkv", MilDataType::Float16, {1, M, Q}},
        {"gate", MilDataType::Float16, {1, M, G}},
        {"alpha", MilDataType::Float16, {1, M, H}},
        {"beta", MilDataType::Float16, {1, M, H}},
    };
    emit_quantized_matmul(pre_fn.operations, blobs, "qkv", "x_norm", M, spec.w_qkv);
    emit_quantized_matmul(pre_fn.operations, blobs, "gate", "x_norm", M, spec.w_gate);
    emit_quantized_matmul(pre_fn.operations, blobs, "alpha", "x_norm", M, spec.w_alpha);
    emit_quantized_matmul(pre_fn.operations, blobs, "beta", "x_norm", M, spec.w_beta);

    // --- Function 2: post_gdn (projection-only: ssm_out + residual add) ---
    AneMilFunction post_fn;
    post_fn.name = "post_gdn";
    post_fn.opset = "CoreML8";
    post_fn.inputs = {
        {"gdn_out", MilDataType::Float16, {1, M, G}},
        {"x_in", MilDataType::Float16, {1, M, D}},
    };
    post_fn.outputs = {{"x_out", MilDataType::Float16, {1, M, D}}};

    emit_quantized_matmul(post_fn.operations, blobs, "ssm_out", "gdn_out", M, spec.w_ssm_out);
    emit_binary_op(post_fn.operations, "add", "x_out", "x_in", "ssm_out", {1, M, D});

    // --- Emit .mlpackage directory ---
    const std::string model_bytes = encode_coreml_mlprogram_model({pre_fn, post_fn}, "pre_gdn");
    const std::filesystem::path data_dir = pkg_dir / "Data" / "com.apple.CoreML";
    const std::filesystem::path weights_dir = data_dir / "weights";
    std::filesystem::create_directories(weights_dir);

    write_binary_file(data_dir / "model.mlmodel", model_bytes.data(), model_bytes.size());
    blobs.write_to_file(weights_dir / "weight.bin");

    const std::string root_id = generate_uuid_v4();
    const std::string weights_id = generate_uuid_v4();
    write_ane_manifest_json(pkg_dir, root_id, weights_id);

    AnePackageResult res;
    res.pkg_dir = pkg_dir;
    res.model_bytes = model_bytes.size();
    res.weight_bin_bytes = blobs.size_bytes();
    res.weight_blob_count = blobs.blob_count();
    res.root_model_identifier = root_id;
    res.weights_identifier = weights_id;
    return res;
}

} // namespace m1infer::core
