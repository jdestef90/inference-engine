#include <m1infer/core/ane_bundle.hpp>
#include <m1infer/core/ane_prefill.hpp>
#include <m1infer/core/qwen4exp_runner.hpp>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace m1infer::metal {
std::string sha256_hex(const std::string& data);
} // namespace m1infer::metal

namespace m1infer::core {

namespace {

std::vector<std::uint32_t> normalize_u32_list(std::vector<std::uint32_t> values) {
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
    return values;
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2);
    for (unsigned char c : s) {
        switch (c) {
        case '\"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20u) {
                static constexpr char kHex[] = "0123456789abcdef";
                out += "\\u00";
                out.push_back(kHex[(c >> 4) & 0xFu]);
                out.push_back(kHex[c & 0xFu]);
            } else {
                out.push_back(static_cast<char>(c));
            }
            break;
        }
    }
    return out;
}

// Minimal recursive-descent JSON reader for bundle_manifest.json so m1infer_core
// stays zero-dependency (no nlohmann_json link required).
class JsonParser {
public:
    explicit JsonParser(std::string_view src) : src_(src) {}

    void skip_ws() {
        while (pos_ < src_.size() &&
               std::isspace(static_cast<unsigned char>(src_[pos_]))) {
            ++pos_;
        }
    }

    char peek() {
        skip_ws();
        if (pos_ >= src_.size()) {
            throw std::runtime_error("ane bundle manifest: unexpected end of JSON");
        }
        return src_[pos_];
    }

    void expect(char c) {
        skip_ws();
        if (pos_ >= src_.size() || src_[pos_] != c) {
            throw std::runtime_error(std::string("ane bundle manifest: expected '") + c + "'");
        }
        ++pos_;
    }

    bool consume_if(char c) {
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == c) {
            ++pos_;
            return true;
        }
        return false;
    }

    std::string parse_string() {
        expect('\"');
        std::string out;
        while (pos_ < src_.size()) {
            const char c = src_[pos_++];
            if (c == '\"') {
                return out;
            }
            if (c == '\\') {
                if (pos_ >= src_.size()) {
                    throw std::runtime_error("ane bundle manifest: truncated escape");
                }
                const char e = src_[pos_++];
                switch (e) {
                case '\"': out.push_back('\"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (pos_ + 4 > src_.size()) {
                        throw std::runtime_error("ane bundle manifest: truncated \\u escape");
                    }
                    std::uint32_t cp = 0;
                    for (int i = 0; i < 4; ++i) {
                        const char h = src_[pos_++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= static_cast<std::uint32_t>(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= static_cast<std::uint32_t>(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= static_cast<std::uint32_t>(h - 'A' + 10);
                        else throw std::runtime_error("ane bundle manifest: invalid \\u hex");
                    }
                    if (cp < 0x80u) {
                        out.push_back(static_cast<char>(cp));
                    } else if (cp < 0x800u) {
                        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    } else {
                        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    }
                    break;
                }
                default:
                    throw std::runtime_error("ane bundle manifest: invalid escape character");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("ane bundle manifest: unterminated string");
    }

    std::uint64_t parse_uint64() {
        skip_ws();
        const std::size_t start = pos_;
        while (pos_ < src_.size() &&
               std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
            ++pos_;
        }
        if (pos_ == start) {
            throw std::runtime_error("ane bundle manifest: expected unsigned integer");
        }
        std::uint64_t value = 0;
        const auto res = std::from_chars(src_.data() + start, src_.data() + pos_, value);
        if (res.ec != std::errc()) {
            throw std::runtime_error("ane bundle manifest: invalid unsigned integer");
        }
        return value;
    }

    bool parse_bool() {
        skip_ws();
        if (src_.substr(pos_, 4) == "true") {
            pos_ += 4;
            return true;
        }
        if (src_.substr(pos_, 5) == "false") {
            pos_ += 5;
            return false;
        }
        throw std::runtime_error("ane bundle manifest: expected boolean");
    }

    void skip_value() {
        const char c = peek();
        if (c == '\"') {
            (void)parse_string();
        } else if (c == '{') {
            expect('{');
            if (consume_if('}')) return;
            for (;;) {
                (void)parse_string();
                expect(':');
                skip_value();
                if (!consume_if(',')) break;
            }
            expect('}');
        } else if (c == '[') {
            expect('[');
            if (consume_if(']')) return;
            for (;;) {
                skip_value();
                if (!consume_if(',')) break;
            }
            expect(']');
        } else if (c == 't') {
            (void)parse_bool();
        } else if (c == 'f') {
            (void)parse_bool();
        } else if (c == 'n') {
            if (src_.substr(pos_, 4) != "null") {
                throw std::runtime_error("ane bundle manifest: invalid literal");
            }
            pos_ += 4;
        } else if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            if (c == '-') ++pos_;
            while (pos_ < src_.size() &&
                   (std::isdigit(static_cast<unsigned char>(src_[pos_])) ||
                    src_[pos_] == '.' || src_[pos_] == 'e' || src_[pos_] == 'E' ||
                    src_[pos_] == '+' || src_[pos_] == '-')) {
                ++pos_;
            }
        } else {
            throw std::runtime_error("ane bundle manifest: unexpected JSON token");
        }
    }

    void finish() {
        skip_ws();
        if (pos_ != src_.size()) {
            throw std::runtime_error("ane bundle manifest: trailing characters");
        }
    }

private:
    std::string_view src_;
    std::size_t pos_ = 0;
};

struct ScopedRemoveDir {
    std::filesystem::path path;
    ~ScopedRemoveDir() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    }
};

std::vector<float> read_and_dequant_tensor(const weights::GgufFile& gguf,
                                           const std::string& name,
                                           std::uint64_t& out_dim,
                                           std::uint64_t& in_dim) {
    const weights::TensorDescriptor* info = gguf.find_tensor(name);
    if (info == nullptr) {
        throw std::runtime_error("ane pack: missing GGUF tensor: " + name);
    }
    in_dim = info->dims[0];
    out_dim = (info->n_dims >= 2) ? info->dims[1] : 1;
    std::vector<std::uint8_t> raw(static_cast<std::size_t>(info->byte_size));
    std::ifstream in(gguf.shard_path(info->shard), std::ios::binary);
    if (!in) {
        throw std::runtime_error("ane pack: failed to open GGUF shard: " +
                                 gguf.shard_path(info->shard).string());
    }
    in.seekg(static_cast<std::streamoff>(info->file_offset), std::ios::beg);
    in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(info->byte_size));
    if (!in) {
        throw std::runtime_error("ane pack: failed to read GGUF tensor: " + name);
    }
    std::vector<float> dst(static_cast<std::size_t>(in_dim * out_dim));
    dequantize_to_f32(info->type, raw.data(), dst.data(), dst.size());
    return dst;
}

std::uint32_t detect_layer_count(const weights::GgufFile& gguf) {
    const std::string block_count_key = gguf.architecture() + ".block_count";
    if (gguf.has_kv(block_count_key)) {
        return gguf.get_u32(block_count_key);
    }
    std::uint32_t max_idx = 0;
    bool found = false;
    for (const auto& t : gguf.tensors()) {
        if (t.name.rfind("blk.", 0) == 0) {
            const std::size_t dot = t.name.find('.', 4);
            if (dot != std::string::npos) {
                std::uint32_t idx = 0;
                const auto res = std::from_chars(t.name.data() + 4, t.name.data() + dot, idx);
                if (res.ec == std::errc()) {
                    if (!found || idx > max_idx) {
                        max_idx = idx;
                        found = true;
                    }
                }
            }
        }
    }
    return found ? (max_idx + 1) : 0;
}

AneGdnLayerSpec load_gdn_layer_spec(const weights::GgufFile& gguf,
                                    std::uint32_t layer_idx,
                                    std::uint32_t bucket_tokens,
                                    float rms_norm_eps) {
    const std::string p = "blk." + std::to_string(layer_idx) + ".";
    std::uint64_t qkv_n = 0, qkv_k = 0;
    std::uint64_t gate_n = 0, gate_k = 0;
    std::uint64_t alpha_n = 0, alpha_k = 0;
    std::uint64_t beta_n = 0, beta_k = 0;
    std::uint64_t ssm_out_n = 0, ssm_out_k = 0;
    std::uint64_t post_norm_n = 0, post_norm_k = 0;
    std::uint64_t ffn_gate_n = 0, ffn_gate_k = 0;
    std::uint64_t ffn_up_n = 0, ffn_up_k = 0;
    std::uint64_t ffn_down_n = 0, ffn_down_k = 0;

    auto w_qkv = read_and_dequant_tensor(gguf, p + "attn_qkv.weight", qkv_n, qkv_k);
    auto w_gate = read_and_dequant_tensor(gguf, p + "attn_gate.weight", gate_n, gate_k);
    auto w_alpha = read_and_dequant_tensor(gguf, p + "ssm_alpha.weight", alpha_n, alpha_k);
    auto w_beta = read_and_dequant_tensor(gguf, p + "ssm_beta.weight", beta_n, beta_k);
    auto w_ssm_out = read_and_dequant_tensor(gguf, p + "ssm_out.weight", ssm_out_n, ssm_out_k);
    auto w_post_norm = read_and_dequant_tensor(gguf, p + "post_attention_norm.weight", post_norm_n, post_norm_k);
    auto w_ffn_gate = read_and_dequant_tensor(gguf, p + "ffn_gate.weight", ffn_gate_n, ffn_gate_k);
    auto w_ffn_up = read_and_dequant_tensor(gguf, p + "ffn_up.weight", ffn_up_n, ffn_up_k);
    auto w_ffn_down = read_and_dequant_tensor(gguf, p + "ffn_down.weight", ffn_down_n, ffn_down_k);

    if (w_post_norm.size() != qkv_k) {
        throw std::runtime_error("ane pack: post_attention_norm size mismatch at layer " +
                                 std::to_string(layer_idx));
    }

    AneGdnLayerSpec spec;
    spec.bucket_tokens = bucket_tokens;
    spec.d_model = static_cast<std::uint32_t>(qkv_k);
    spec.d_ff = static_cast<std::uint32_t>(ffn_gate_n);
    spec.qkv_dim = static_cast<std::uint32_t>(qkv_n);
    spec.gate_dim = static_cast<std::uint32_t>(gate_n);
    spec.ssm_heads = static_cast<std::uint32_t>(alpha_n);
    spec.rms_norm_eps = rms_norm_eps;

    spec.w_qkv = quantize_linear_u8_per_channel(w_qkv.data(), spec.qkv_dim, spec.d_model);
    spec.w_gate = quantize_linear_u8_per_channel(w_gate.data(), spec.gate_dim, spec.d_model);
    spec.w_alpha = quantize_linear_u8_per_channel(w_alpha.data(), spec.ssm_heads, spec.d_model);
    spec.w_beta = quantize_linear_u8_per_channel(w_beta.data(), spec.ssm_heads, spec.d_model);
    spec.w_ssm_out = quantize_linear_u8_per_channel(w_ssm_out.data(), spec.d_model, spec.gate_dim);
    spec.w_post_norm_f16.resize(spec.d_model);
    for (std::uint32_t i = 0; i < spec.d_model; ++i) {
        spec.w_post_norm_f16[i] = ane_f32_to_f16_bits(w_post_norm[i]);
    }
    spec.w_ffn_gate = quantize_linear_u8_per_channel(w_ffn_gate.data(), spec.d_ff, spec.d_model);
    spec.w_ffn_up = quantize_linear_u8_per_channel(w_ffn_up.data(), spec.d_ff, spec.d_model);
    spec.w_ffn_down = quantize_linear_u8_per_channel(w_ffn_down.data(), spec.d_model, spec.d_ff);

    return spec;
}

AneGdnProjLayerSpec load_gdn_proj_layer_spec(const weights::GgufFile& gguf,
                                             std::uint32_t layer_idx,
                                             std::uint32_t bucket_tokens) {
    const std::string p = "blk." + std::to_string(layer_idx) + ".";
    std::uint64_t qkv_n = 0, qkv_k = 0;
    std::uint64_t gate_n = 0, gate_k = 0;
    std::uint64_t alpha_n = 0, alpha_k = 0;
    std::uint64_t beta_n = 0, beta_k = 0;
    std::uint64_t ssm_out_n = 0, ssm_out_k = 0;

    auto w_qkv = read_and_dequant_tensor(gguf, p + "attn_qkv.weight", qkv_n, qkv_k);
    auto w_gate = read_and_dequant_tensor(gguf, p + "attn_gate.weight", gate_n, gate_k);
    auto w_alpha = read_and_dequant_tensor(gguf, p + "ssm_alpha.weight", alpha_n, alpha_k);
    auto w_beta = read_and_dequant_tensor(gguf, p + "ssm_beta.weight", beta_n, beta_k);
    auto w_ssm_out = read_and_dequant_tensor(gguf, p + "ssm_out.weight", ssm_out_n, ssm_out_k);

    AneGdnProjLayerSpec spec;
    spec.bucket_tokens = bucket_tokens;
    spec.d_model = static_cast<std::uint32_t>(qkv_k);
    spec.qkv_dim = static_cast<std::uint32_t>(qkv_n);
    spec.gate_dim = static_cast<std::uint32_t>(gate_n);
    spec.ssm_heads = static_cast<std::uint32_t>(alpha_n);

    spec.w_qkv = quantize_linear_u8_per_channel(w_qkv.data(), spec.qkv_dim, spec.d_model);
    spec.w_gate = quantize_linear_u8_per_channel(w_gate.data(), spec.gate_dim, spec.d_model);
    spec.w_alpha = quantize_linear_u8_per_channel(w_alpha.data(), spec.ssm_heads, spec.d_model);
    spec.w_beta = quantize_linear_u8_per_channel(w_beta.data(), spec.ssm_heads, spec.d_model);
    spec.w_ssm_out = quantize_linear_u8_per_channel(w_ssm_out.data(), spec.d_model, spec.gate_dim);

    return spec;
}

std::vector<std::uint32_t> parse_u32_csv(std::string_view csv, bool allow_zero, const char* label) {
    std::vector<std::uint32_t> out;
    std::size_t pos = 0;
    while (pos <= csv.size()) {
        const std::size_t comma = csv.find(',', pos);
        const std::size_t end = (comma == std::string_view::npos) ? csv.size() : comma;
        std::string_view tok = csv.substr(pos, end - pos);
        while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.front()))) {
            tok.remove_prefix(1);
        }
        while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.back()))) {
            tok.remove_suffix(1);
        }
        if (tok.empty()) {
            throw std::invalid_argument(std::string("empty entry in ") + label);
        }
        std::uint32_t value = 0;
        const auto res = std::from_chars(tok.data(), tok.data() + tok.size(), value);
        if (res.ec != std::errc() || res.ptr != tok.data() + tok.size()) {
            throw std::invalid_argument(std::string("invalid integer in ") + label + ": '" +
                                        std::string(tok) + "'");
        }
        if (!allow_zero && value == 0) {
            throw std::invalid_argument(std::string("zero is not allowed in ") + label);
        }
        out.push_back(value);
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    return normalize_u32_list(std::move(out));
}

} // namespace

std::string compute_ane_model_fingerprint(const weights::GgufFile& gguf) {
    std::ostringstream oss;
    oss << "gguf_v" << gguf.version()
        << "|arch=" << gguf.architecture()
        << "|size=" << gguf.file_size()
        << "|shards=" << gguf.shard_count()
        << "|kv=" << gguf.kv_count()
        << "|align=" << gguf.alignment()
        << "|tensors=" << gguf.tensor_count()
        << "|active_bytes=" << gguf.active_tensor_bytes() << "\n";
    for (const auto& t : gguf.tensors()) {
        oss << t.name << ":" << static_cast<std::uint32_t>(t.type)
            << ":" << t.shard << ":" << t.file_offset << ":" << t.byte_size
            << ":[";
        for (std::uint32_t d = 0; d < t.n_dims; ++d) {
            if (d > 0) oss << ",";
            oss << t.dims[d];
        }
        oss << "]\n";
    }
    return metal::sha256_hex(oss.str());
}

std::string compute_ane_cache_key(const AneCacheKeyInputs& inputs) {
    const auto buckets = normalize_u32_list(inputs.bucket_shapes);
    std::ostringstream oss;
    oss << "v1"
        << "|model=" << inputs.model_fingerprint
        << "|quant=" << inputs.quant_scheme
        << "|os=" << inputs.os_version
        << "|gpu=" << inputs.gpu_name
        << "|buckets=";
    for (std::size_t i = 0; i < buckets.size(); ++i) {
        if (i > 0) oss << ",";
        oss << buckets[i];
    }
    // 128-bit hex prefix (32 chars) keeps cache directory paths compact.
    return metal::sha256_hex(oss.str()).substr(0, 32);
}

std::string serialize_ane_bundle_manifest(const AneBundleManifest& manifest) {
    std::ostringstream oss;
    oss << "{\n";
    oss << "  \"schema_version\": " << manifest.schema_version << ",\n";
    oss << "  \"cache_key\": \"" << json_escape(manifest.cache_key) << "\",\n";
    oss << "  \"quant_scheme\": \"" << json_escape(manifest.quant_scheme) << "\",\n";
    oss << "  \"architecture\": \"" << json_escape(manifest.architecture) << "\",\n";
    oss << "  \"model_fingerprint\": \"" << json_escape(manifest.model_fingerprint) << "\",\n";
    oss << "  \"os_version\": \"" << json_escape(manifest.os_version) << "\",\n";
    oss << "  \"gpu_name\": \"" << json_escape(manifest.gpu_name) << "\",\n";
    oss << "  \"bucket_shapes\": [";
    for (std::size_t i = 0; i < manifest.bucket_shapes.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << manifest.bucket_shapes[i];
    }
    oss << "],\n";
    oss << "  \"total_bytes\": " << manifest.total_bytes << ",\n";
    oss << "  \"layers\": [\n";
    for (std::size_t i = 0; i < manifest.layers.size(); ++i) {
        const auto& l = manifest.layers[i];
        oss << "    {"
            << "\"layer_index\": " << l.layer_index
            << ", \"kind\": \"" << json_escape(l.kind) << "\""
            << ", \"bucket_tokens\": " << l.bucket_tokens
            << ", \"compiled\": " << (l.compiled ? "true" : "false")
            << ", \"mlmodelc_path\": \"" << json_escape(l.mlmodelc_path) << "\""
            << ", \"bytes\": " << l.bytes
            << "}";
        if (i + 1 < manifest.layers.size()) oss << ",";
        oss << "\n";
    }
    oss << "  ]\n";
    oss << "}\n";
    return oss.str();
}

AneBundleManifest parse_ane_bundle_manifest(std::string_view json) {
    JsonParser p(json);
    AneBundleManifest m;
    m.schema_version = 0;
    bool has_cache_key = false;
    bool has_layers = false;

    p.expect('{');
    if (!p.consume_if('}')) {
        for (;;) {
            const std::string key = p.parse_string();
            p.expect(':');
            if (key == "schema_version") {
                m.schema_version = static_cast<std::uint32_t>(p.parse_uint64());
            } else if (key == "cache_key") {
                m.cache_key = p.parse_string();
                has_cache_key = true;
            } else if (key == "quant_scheme") {
                m.quant_scheme = p.parse_string();
            } else if (key == "architecture") {
                m.architecture = p.parse_string();
            } else if (key == "model_fingerprint") {
                m.model_fingerprint = p.parse_string();
            } else if (key == "os_version") {
                m.os_version = p.parse_string();
            } else if (key == "gpu_name") {
                m.gpu_name = p.parse_string();
            } else if (key == "total_bytes") {
                m.total_bytes = p.parse_uint64();
            } else if (key == "bucket_shapes") {
                p.expect('[');
                if (!p.consume_if(']')) {
                    for (;;) {
                        m.bucket_shapes.push_back(static_cast<std::uint32_t>(p.parse_uint64()));
                        if (!p.consume_if(',')) break;
                    }
                    p.expect(']');
                }
            } else if (key == "layers") {
                has_layers = true;
                p.expect('[');
                if (!p.consume_if(']')) {
                    for (;;) {
                        AneBundleLayerEntry entry;
                        p.expect('{');
                        if (!p.consume_if('}')) {
                            for (;;) {
                                const std::string lk = p.parse_string();
                                p.expect(':');
                                if (lk == "layer_index") {
                                    entry.layer_index = static_cast<std::uint32_t>(p.parse_uint64());
                                } else if (lk == "kind") {
                                    entry.kind = p.parse_string();
                                } else if (lk == "bucket_tokens") {
                                    entry.bucket_tokens = static_cast<std::uint32_t>(p.parse_uint64());
                                } else if (lk == "compiled") {
                                    entry.compiled = p.parse_bool();
                                } else if (lk == "mlmodelc_path") {
                                    entry.mlmodelc_path = p.parse_string();
                                } else if (lk == "bytes") {
                                    entry.bytes = p.parse_uint64();
                                } else {
                                    p.skip_value();
                                }
                                if (!p.consume_if(',')) break;
                            }
                            p.expect('}');
                        }
                        m.layers.push_back(std::move(entry));
                        if (!p.consume_if(',')) break;
                    }
                    p.expect(']');
                }
            } else {
                p.skip_value();
            }
            if (!p.consume_if(',')) break;
        }
        p.expect('}');
    }
    p.finish();

    if (m.schema_version == 0 || !has_cache_key || !has_layers) {
        throw std::runtime_error("ane bundle manifest: missing required field");
    }
    return m;
}

void write_ane_bundle_manifest_atomic(const std::filesystem::path& path,
                                      const AneBundleManifest& manifest) {
    std::filesystem::create_directories(path.parent_path());
    const std::string json = serialize_ane_bundle_manifest(manifest);
    std::filesystem::path tmp = path;
    tmp += ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) {
            throw std::runtime_error("ane bundle manifest: failed to open temp file: " +
                                     tmp.string());
        }
        out.write(json.data(), static_cast<std::streamsize>(json.size()));
        out.flush();
        if (!out) {
            throw std::runtime_error("ane bundle manifest: failed to write temp file: " +
                                     tmp.string());
        }
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        throw std::runtime_error("ane bundle manifest: atomic rename failed: " +
                                 path.string());
    }
}

std::filesystem::path default_ane_cache_root() {
    const char* home = std::getenv("HOME");
    if (home == nullptr || home[0] == '\0') {
        throw std::runtime_error("HOME is not set; cannot determine default ANE cache root");
    }
    return std::filesystem::path(home) / "Library" / "Caches" / "m1infer" / "ane";
}

std::uint64_t directory_size_bytes(const std::filesystem::path& dir) {
    std::error_code ec;
    if (!std::filesystem::exists(dir, ec)) {
        return 0;
    }
    std::uint64_t total = 0;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(dir, ec)) {
        if (ec) break;
        if (entry.is_regular_file(ec)) {
            total += entry.file_size(ec);
        }
    }
    return total;
}

std::vector<std::uint32_t> parse_layer_index_list(std::string_view csv) {
    return parse_u32_csv(csv, /*allow_zero=*/true, "--ane-layers");
}

std::vector<std::uint32_t> parse_bucket_shape_list(std::string_view csv) {
    return parse_u32_csv(csv, /*allow_zero=*/false, "--ane-buckets");
}

std::uint64_t emit_compile_and_cleanup_gdn_layer(const AneGdnLayerSpec& spec,
                                                 const std::filesystem::path& staging_pkg_dir,
                                                 const std::filesystem::path& dst_mlmodelc_dir,
                                                 const AneCompileFn& compile_fn) {
    if (!compile_fn) {
        throw std::invalid_argument("ane pack: compile_fn must not be empty");
    }
    ScopedRemoveDir cleanup{staging_pkg_dir};
    std::filesystem::create_directories(staging_pkg_dir.parent_path());
    std::filesystem::create_directories(dst_mlmodelc_dir.parent_path());
    (void)write_ane_gdn_layer_mlpackage(spec, staging_pkg_dir);
    return compile_fn(staging_pkg_dir, dst_mlmodelc_dir);
}

std::uint64_t emit_compile_and_cleanup_gdn_proj_layer(const AneGdnProjLayerSpec& spec,
                                                      const std::filesystem::path& staging_pkg_dir,
                                                      const std::filesystem::path& dst_mlmodelc_dir,
                                                      const AneCompileFn& compile_fn) {
    if (!compile_fn) {
        throw std::invalid_argument("ane pack: compile_fn must not be empty");
    }
    ScopedRemoveDir cleanup{staging_pkg_dir};
    std::filesystem::create_directories(staging_pkg_dir.parent_path());
    std::filesystem::create_directories(dst_mlmodelc_dir.parent_path());
    (void)write_ane_gdn_proj_layer_mlpackage(spec, staging_pkg_dir);
    return compile_fn(staging_pkg_dir, dst_mlmodelc_dir);
}

AnePackResult pack_ane_prefill_bundle(const std::filesystem::path& gguf_path,
                                      const AnePackOptions& options,
                                      const AneCompileFn& compile_fn,
                                      const AneWarmupFn& warmup_fn) {
    if (!compile_fn) {
        throw std::invalid_argument("ane pack: compile_fn must not be empty");
    }

    const weights::GgufFile gguf = weights::GgufFile::open(gguf_path);
    const std::string model_fp = compute_ane_model_fingerprint(gguf);

    std::vector<std::uint32_t> buckets = options.bucket_shapes;
    if (buckets.empty()) {
        buckets.assign(std::begin(AneShapeBuckets::kDefaultCapacities),
                       std::end(AneShapeBuckets::kDefaultCapacities));
    }
    buckets = normalize_u32_list(std::move(buckets));
    if (buckets.empty() || buckets.front() == 0) {
        throw std::invalid_argument("ane pack: bucket_shapes must contain positive integers");
    }

    const std::string quant_scheme = options.quant_scheme.empty()
                                         ? std::string(kAneQuantSchemeU8PerChannel)
                                         : options.quant_scheme;
    const std::string cache_key = compute_ane_cache_key({
        .model_fingerprint = model_fp,
        .bucket_shapes = buckets,
        .os_version = options.os_version,
        .gpu_name = options.gpu_name,
        .quant_scheme = quant_scheme,
    });

    const std::filesystem::path cache_root =
        options.cache_root.empty() ? default_ane_cache_root() : options.cache_root;
    const std::filesystem::path bundle_dir = cache_root / cache_key;
    const std::filesystem::path manifest_path = bundle_dir / "bundle_manifest.json";

    // Fast path: reuse existing validated bundle when cache key matches.
    std::error_code ec;
    if (std::filesystem::exists(manifest_path, ec)) {
        std::ifstream in(manifest_path, std::ios::binary);
        if (in) {
            std::ostringstream oss;
            oss << in.rdbuf();
            try {
                const AneBundleManifest existing = parse_ane_bundle_manifest(oss.str());
                if (existing.schema_version == kAneBundleManifestSchemaVersion &&
                    existing.cache_key == cache_key) {
                    AnePackResult hit;
                    hit.bundle_dir = bundle_dir;
                    hit.manifest_path = manifest_path;
                    hit.cache_key = cache_key;
                    hit.total_bytes = existing.total_bytes;
                    hit.cache_hit = true;
                    for (const auto& l : existing.layers) {
                        if (l.compiled) {
                            ++hit.compiled_layer_count;
                            if (warmup_fn && !l.mlmodelc_path.empty()) {
                                warmup_fn(bundle_dir / l.mlmodelc_path);
                                ++hit.warmed_layer_count;
                            }
                        } else {
                            ++hit.skipped_layer_count;
                        }
                    }
                    return hit;
                }
            } catch (const std::exception&) {
                // Corrupt manifest: rebuild cleanly below.
            }
        }
    }

    const std::uint32_t total_layers = detect_layer_count(gguf);
    std::vector<std::uint32_t> layers = options.layer_indices;
    if (layers.empty()) {
        layers.reserve(total_layers);
        for (std::uint32_t l = 0; l < total_layers; ++l) {
            layers.push_back(l);
        }
    } else {
        layers = normalize_u32_list(std::move(layers));
        for (std::uint32_t l : layers) {
            if (l >= total_layers) {
                throw std::out_of_range("ane pack: layer index " + std::to_string(l) +
                                        " out of range (model has " +
                                        std::to_string(total_layers) + " layers)");
            }
        }
    }

    float rms_norm_eps = 1e-6f;
    const std::string eps_key = gguf.architecture() + ".attention.layer_norm_rms_epsilon";
    if (gguf.has_kv(eps_key)) {
        rms_norm_eps = gguf.get_f32(eps_key);
    }

    const std::filesystem::path staging_dir = bundle_dir / "staging";
    const std::filesystem::path layers_dir = bundle_dir / "layers";
    std::filesystem::create_directories(staging_dir);
    std::filesystem::create_directories(layers_dir);

    AneBundleManifest manifest;
    manifest.schema_version = kAneBundleManifestSchemaVersion;
    manifest.cache_key = cache_key;
    manifest.quant_scheme = quant_scheme;
    manifest.architecture = gguf.architecture();
    manifest.model_fingerprint = model_fp;
    manifest.os_version = options.os_version;
    manifest.gpu_name = options.gpu_name;
    manifest.bucket_shapes = buckets;

    AnePackResult result;
    result.bundle_dir = bundle_dir;
    result.manifest_path = manifest_path;
    result.cache_key = cache_key;

    for (std::uint32_t layer_idx : layers) {
        const std::string prefix = "blk." + std::to_string(layer_idx) + ".";
        const bool is_gdn = (gguf.find_tensor(prefix + "attn_qkv.weight") != nullptr) &&
                            (gguf.find_tensor(prefix + "ssm_out.weight") != nullptr);
        if (!is_gdn) {
            for (std::uint32_t m : buckets) {
                AneBundleLayerEntry entry;
                entry.layer_index = layer_idx;
                entry.kind = "full_attn";
                entry.bucket_tokens = m;
                entry.compiled = false;
                entry.bytes = 0;
                manifest.layers.push_back(std::move(entry));
                ++result.skipped_layer_count;
            }
            continue;
        }

        const bool has_dense_ffn = (gguf.find_tensor(prefix + "ffn_gate.weight") != nullptr);
        for (std::uint32_t m : buckets) {
            const std::string stem = "blk_" + std::to_string(layer_idx) + "_m" + std::to_string(m);
            const std::filesystem::path pkg_dir = staging_dir / (stem + ".mlpackage");
            const std::string rel_modelc = "layers/" + stem + ".mlmodelc";
            const std::filesystem::path dst_modelc = bundle_dir / rel_modelc;

            const std::uint64_t bytes =
                has_dense_ffn
                    ? emit_compile_and_cleanup_gdn_layer(
                          load_gdn_layer_spec(gguf, layer_idx, m, rms_norm_eps),
                          pkg_dir, dst_modelc, compile_fn)
                    : emit_compile_and_cleanup_gdn_proj_layer(
                          load_gdn_proj_layer_spec(gguf, layer_idx, m),
                          pkg_dir, dst_modelc, compile_fn);

            if (warmup_fn) {
                warmup_fn(dst_modelc);
                ++result.warmed_layer_count;
            }

            AneBundleLayerEntry entry;
            entry.layer_index = layer_idx;
            entry.kind = has_dense_ffn ? "gdn" : "gdn_proj";
            entry.bucket_tokens = m;
            entry.compiled = true;
            entry.mlmodelc_path = rel_modelc;
            entry.bytes = bytes;
            manifest.total_bytes += bytes;
            manifest.layers.push_back(std::move(entry));
            ++result.compiled_layer_count;
        }
    }

    // Remove staging directory once all intermediates have been cleaned up.
    std::filesystem::remove_all(staging_dir, ec);

    result.total_bytes = manifest.total_bytes;
    write_ane_bundle_manifest_atomic(manifest_path, manifest);
    return result;
}

AneBundleLoadResult load_ane_bundle_manifest(
    const std::filesystem::path& cache_root,
    const std::string& cache_key,
    std::string_view expected_quant_scheme) {
    AneBundleLoadResult out;
    if (cache_key.empty()) {
        out.reason = "empty cache key";
        return out;
    }
    out.bundle_dir = cache_root / cache_key;
    std::error_code ec;
    if (!std::filesystem::exists(out.bundle_dir, ec) ||
        !std::filesystem::is_directory(out.bundle_dir, ec)) {
        out.reason = "bundle directory does not exist: " + out.bundle_dir.string();
        return out;
    }
    const std::filesystem::path manifest_path = out.bundle_dir / "bundle_manifest.json";
    if (!std::filesystem::exists(manifest_path, ec)) {
        out.reason = "bundle_manifest.json not found in " + out.bundle_dir.string();
        return out;
    }
    std::ifstream in(manifest_path, std::ios::binary);
    if (!in) {
        out.reason = "failed to open " + manifest_path.string();
        return out;
    }
    std::ostringstream oss;
    oss << in.rdbuf();
    AneBundleManifest manifest;
    try {
        manifest = parse_ane_bundle_manifest(oss.str());
    } catch (const std::exception& e) {
        out.reason = std::string("invalid bundle_manifest.json: ") + e.what();
        return out;
    }
    if (manifest.schema_version != kAneBundleManifestSchemaVersion) {
        out.reason = "unsupported manifest schema_version " +
                     std::to_string(manifest.schema_version);
        return out;
    }
    if (manifest.cache_key != cache_key) {
        out.reason = "manifest cache_key mismatch (expected " + cache_key +
                     ", got " + manifest.cache_key + ")";
        return out;
    }
    if (!expected_quant_scheme.empty() && manifest.quant_scheme != expected_quant_scheme) {
        out.reason = "manifest quant_scheme mismatch (expected " +
                     std::string(expected_quant_scheme) + ", got " +
                     manifest.quant_scheme + ")";
        return out;
    }
    std::uint32_t compiled_count = 0;
    for (const auto& entry : manifest.layers) {
        if (!entry.compiled) {
            continue;
        }
        ++compiled_count;
        if (entry.bucket_tokens == 0) {
            out.reason = "compiled layer " + std::to_string(entry.layer_index) +
                         " has bucket_tokens == 0";
            return out;
        }
        if (entry.mlmodelc_path.empty()) {
            out.reason = "compiled layer " + std::to_string(entry.layer_index) +
                         " has empty mlmodelc_path";
            return out;
        }
        const std::filesystem::path model_path = out.bundle_dir / entry.mlmodelc_path;
        std::string ext = model_path.extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (ext != ".mlmodelc") {
            out.reason = "compiled layer " + std::to_string(entry.layer_index) +
                         " path is not a pre-compiled .mlmodelc: " + entry.mlmodelc_path;
            return out;
        }
        ec.clear();
        if (!std::filesystem::exists(model_path, ec)) {
            out.reason = "missing compiled .mlmodelc for layer " +
                         std::to_string(entry.layer_index) + ": " + model_path.string();
            return out;
        }
    }
    if (compiled_count == 0) {
        out.reason = "manifest contains no compiled layers";
        return out;
    }
    out.manifest = std::move(manifest);
    out.found = true;
    return out;
}

} // namespace m1infer::core
