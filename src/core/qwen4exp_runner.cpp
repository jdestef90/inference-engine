#include <m1infer/core/expert_streamed.hpp>
#include <m1infer/core/qwen4exp_runner.hpp>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>

namespace m1infer::core {

namespace {

template <typename Source>
Qwen4ExpConfig config_from_kv(const Source& src, const std::string& arch,
                              const std::function<std::optional<std::uint64_t>()>& vocab_of) {
    if (arch != "qwen4exp") {
        throw std::runtime_error("Qwen4ExpConfig: expected architecture 'qwen4exp', got '" +
                                 arch + "'");
    }
    const std::string p = arch + ".";
    Qwen4ExpConfig cfg;
    cfg.architecture = arch;

    cfg.n_layers = src.get_u32(p + "block_count");
    cfg.d_model = src.get_u32(p + "embedding_length");
    cfg.n_q_heads = src.get_u32(p + "attention.head_count");
    cfg.n_kv_heads = src.get_u32(p + "attention.head_count_kv");
    cfg.d_head = src.get_u32(p + "attention.key_length");
    cfg.full_attention_interval = src.get_u32(p + "full_attention_interval");
    cfg.rms_norm_eps = src.get_f32(p + "attention.layer_norm_rms_epsilon");
    cfg.rope_freq_base = src.get_f32(p + "rope.freq_base");
    cfg.rope_rot_dim = src.get_u32(p + "rope.dimension_count");
    cfg.context_length = src.get_u32(p + "context_length");

    cfg.ssm_conv_kernel = src.get_u32(p + "ssm.conv_kernel");
    cfg.ssm_state_size = src.get_u32(p + "ssm.state_size");
    cfg.ssm_group_count = src.get_u32(p + "ssm.group_count");
    cfg.ssm_time_step_rank = src.get_u32(p + "ssm.time_step_rank");
    cfg.ssm_inner_size = src.get_u32(p + "ssm.inner_size");

    cfg.n_experts = src.get_u32(p + "expert_count");
    cfg.top_k_experts = src.get_u32(p + "expert_used_count");
    cfg.expert_ff = src.get_u32(p + "expert_feed_forward_length");
    cfg.shared_ff = src.get_u32(p + "expert_shared_feed_forward_length");

    cfg.hyper_connection_count = src.get_u32(p + "hyper_connection.count");
    cfg.hyper_connection_low_rank = src.get_u32(p + "hyper_connection.low_rank");

    cfg.indexer_head_count = src.get_u32(p + "attention.indexer.head_count");
    cfg.indexer_key_length = src.get_u32(p + "attention.indexer.key_length");
    cfg.indexer_top_k = src.get_u32(p + "attention.indexer.top_k");

    cfg.ple_ngram_size = src.get_u32(p + "ple.ngram_size");
    cfg.ple_heads_per_ngram = src.get_u32(p + "ple.heads_per_ngram");
    cfg.ple_conv_kernel = src.get_u32(p + "ple.conv_kernel");
    cfg.ple_embd_per_layer = src.get_u32(p + "embedding_length_per_layer_input");
    cfg.ple_eos_token_id = src.get_u32(p + "ple.eos_token_id");
    cfg.ple_image_token_id = src.get_u32(p + "ple.image_token_id");
    cfg.ple_layers = src.get_i32_array(p + "ple.layers");
    cfg.ple_head_offsets = src.get_u64_array(p + "ple.head_offsets");
    cfg.ple_head_vocab_sizes = src.get_u64_array(p + "ple.head_vocab_sizes");
    cfg.ple_layer_multipliers = src.get_u64_array(p + "ple.layer_multipliers");

    cfg.recurrent_layers = src.get_bool_array(p + "attention.recurrent_layers");
    cfg.compress_ratios = src.get_i32_array(p + "attention.compress_ratios");

    const auto& sections = src.get_i32_array(p + "rope.dimension_sections");
    if (sections.size() != cfg.rope_sections.size()) {
        throw std::runtime_error("Qwen4ExpConfig: rope.dimension_sections must have 4 entries");
    }
    std::copy(sections.begin(), sections.end(), cfg.rope_sections.begin());

    cfg.nextn_predict_layers =
        src.has_kv(p + "nextn_predict_layers") ? src.get_u32(p + "nextn_predict_layers") : 0;

    if (const auto vocab = vocab_of()) {
        cfg.vocab_size = static_cast<std::uint32_t>(*vocab);
    }
    if (const auto* eos = src.find_kv("tokenizer.ggml.eos_token_id")) {
        if (std::holds_alternative<std::uint32_t>(eos->data)) {
            cfg.eos_token_id = static_cast<std::int32_t>(std::get<std::uint32_t>(eos->data));
        } else if (std::holds_alternative<std::int32_t>(eos->data)) {
            cfg.eos_token_id = std::get<std::int32_t>(eos->data);
        }
    }

    // Structural validation: the per-layer arrays must cover every layer and
    // the PLE hash-table heads must not overlap.
    if (cfg.recurrent_layers.size() != cfg.n_layers) {
        throw std::runtime_error(
            "Qwen4ExpConfig: attention.recurrent_layers must cover every layer");
    }
    if (cfg.compress_ratios.size() != cfg.n_layers) {
        throw std::runtime_error(
            "Qwen4ExpConfig: attention.compress_ratios must cover every layer");
    }
    if (cfg.ple_head_offsets.size() != cfg.ple_head_vocab_sizes.size() ||
        cfg.ple_head_offsets.empty()) {
        throw std::runtime_error(
            "Qwen4ExpConfig: PLE head offsets and vocab sizes must be non-empty and equal");
    }
    for (std::size_t i = 1; i < cfg.ple_head_offsets.size(); ++i) {
        if (cfg.ple_head_offsets[i] <
            cfg.ple_head_offsets[i - 1] + cfg.ple_head_vocab_sizes[i - 1]) {
            throw std::runtime_error("Qwen4ExpConfig: PLE head ranges overlap");
        }
    }
    for (const std::int32_t layer : cfg.ple_layers) {
        if (layer < 0 || static_cast<std::uint32_t>(layer) >= cfg.n_layers) {
            throw std::runtime_error("Qwen4ExpConfig: PLE layer index out of range");
        }
    }
    if (cfg.nextn_predict_layers > cfg.n_layers) {
        throw std::runtime_error("Qwen4ExpConfig: nextn_predict_layers exceeds block_count");
    }
    if (cfg.n_q_heads % cfg.n_kv_heads != 0) {
        throw std::runtime_error("Qwen4ExpConfig: head_count must be a multiple of head_count_kv");
    }
    return cfg;
}

} // namespace

Qwen4ExpConfig Qwen4ExpConfig::from_gguf(const weights::GgufFile& gguf) {
    return config_from_kv(gguf, gguf.architecture(), [&gguf]() -> std::optional<std::uint64_t> {
        if (const auto* embd = gguf.find_tensor("token_embd.weight")) {
            return embd->dims[1];
        }
        return std::nullopt;
    });
}

Qwen4ExpConfig Qwen4ExpConfig::from_weight_pack(const weights::WeightPack& pack) {
    return config_from_kv(pack, pack.architecture(), [&pack]() -> std::optional<std::uint64_t> {
        if (const auto* embd = pack.find_dense_tensor("token_embd.weight")) {
            return embd->dims[1];
        }
        return std::nullopt;
    });
}

bool Qwen4ExpConfig::is_full_attention(std::uint32_t layer_idx) const {
    if (layer_idx < recurrent_layers.size()) {
        return recurrent_layers[layer_idx] == 0;
    }
    return full_attention_interval > 0 &&
           ((layer_idx + 1) % full_attention_interval) == 0;
}

std::uint32_t Qwen4ExpConfig::full_attention_count() const {
    std::uint32_t count = 0;
    for (std::uint32_t l = 0; l < n_layers; ++l) {
        if (is_full_attention(l)) {
            ++count;
        }
    }
    return count;
}

std::uint32_t Qwen4ExpConfig::compress_ratio(std::uint32_t layer_idx) const {
    return layer_idx < compress_ratios.size()
               ? static_cast<std::uint32_t>(std::max<std::int32_t>(0, compress_ratios[layer_idx]))
               : 0;
}

bool Qwen4ExpConfig::has_ple(std::uint32_t layer_idx) const {
    return std::find(ple_layers.begin(), ple_layers.end(),
                     static_cast<std::int32_t>(layer_idx)) != ple_layers.end();
}

std::uint64_t Qwen4ExpConfig::ple_table_rows() const {
    std::uint64_t rows = 0;
    for (const std::uint64_t size : ple_head_vocab_sizes) {
        rows += size;
    }
    return rows;
}

metal::GatedDeltaNetConfig Qwen4ExpConfig::ssm_config() const {
    metal::GatedDeltaNetConfig c;
    c.n_k_heads = ssm_group_count;
    c.n_v_heads = ssm_time_step_rank;
    c.d_head = ssm_state_size;
    c.conv_kernel = ssm_conv_kernel;
    c.norm_eps = rms_norm_eps;
    c.ssm_a_is_log = false;
    return c;
}

metal::PagedAttentionConfig Qwen4ExpConfig::attn_config(metal::KvQuantType kv_type) const {
    metal::PagedAttentionConfig c;
    c.n_q_heads = n_q_heads;
    c.n_kv_heads = n_kv_heads;
    c.d_head = d_head;
    c.page_tokens = 256;
    c.window_size = 0;
    c.kv_type = kv_type;
    return c;
}

std::uint64_t Qwen4ExpConfig::kv_bytes_per_page() const {
    const std::uint64_t page_bytes =
        metal::PagedAttention::kv_page_bytes(attn_config(metal::KvQuantType::Q8_0));
    return static_cast<std::uint64_t>(full_attention_count()) * 2ULL * page_bytes;
}

// ---------------------------------------------------------------------------
// Split-GGUF tensor binding
// ---------------------------------------------------------------------------

namespace {

constexpr std::int8_t kIQ4NLValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                         1,    13,   25,  38,  53,  69,  89,  113};

float f16_to_f32(std::uint16_t bits) {
    __fp16 h;
    std::memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
}

float bf16_to_f32(std::uint16_t bits) {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

void get_scale_min_k4(int j, const std::uint8_t* q, std::uint8_t& d, std::uint8_t& m) {
    if (j < 4) {
        d = static_cast<std::uint8_t>(q[j] & 63u);
        m = static_cast<std::uint8_t>(q[j + 4] & 63u);
    } else {
        d = static_cast<std::uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<std::uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

std::uint64_t element_count(const std::array<std::uint64_t, 4>& dims, std::uint32_t n_dims) {
    std::uint64_t n = 1;
    for (std::uint32_t i = 0; i < n_dims; ++i) {
        n *= dims[i];
    }
    return n;
}

struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(const std::filesystem::path& p) : fd(::open(p.c_str(), O_RDONLY)) {
        if (fd < 0) {
            throw std::runtime_error("Qwen4ExpWeights: failed to open shard " + p.string());
        }
    }
    ~ScopedFd() {
        if (fd >= 0) ::close(fd);
    }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
};

void pread_exact(int fd, void* dst, std::uint64_t n_bytes, std::uint64_t file_offset) {
    auto* out = static_cast<std::uint8_t*>(dst);
    std::uint64_t done = 0;
    while (done < n_bytes) {
        const ssize_t r = ::pread(fd, out + done, static_cast<std::size_t>(n_bytes - done),
                                 static_cast<off_t>(file_offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("Qwen4ExpWeights: pread() failed");
        }
        if (r == 0) {
            throw std::runtime_error("Qwen4ExpWeights: unexpected EOF during pread()");
        }
        done += static_cast<std::uint64_t>(r);
    }
}

std::string layer_prefix(std::uint32_t layer) {
    return "blk." + std::to_string(layer) + ".";
}

// Every tensor a qwen4exp layer needs, in checking order. The nextn head and
// the PLE tensors are listed only when the metadata says they are present.
std::vector<std::string> required_tensor_names(const Qwen4ExpConfig& cfg) {
    std::vector<std::string> names;
    names.push_back("token_embd.weight");
    names.push_back("output.weight");
    names.push_back("output_hc_norm.weight");
    names.push_back("output_hc_down.weight");
    names.push_back("output_hc_up.weight");

    bool any_ple = false;
    for (std::uint32_t l = 0; l < cfg.n_layers; ++l) {
        const std::string p = layer_prefix(l);
        for (const char* suffix :
             {"hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight",
              "hc_ffn_norm.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight",
              "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight", "ffn_gate_exps.weight",
              "ffn_up_exps.weight", "ffn_down_exps.weight", "ffn_gate_shexp.weight",
              "ffn_up_shexp.weight", "ffn_down_shexp.weight"}) {
            names.push_back(p + suffix);
        }
        if (cfg.is_full_attention(l)) {
            for (const char* suffix :
                 {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                  "attn_q_norm.weight", "attn_k_norm.weight", "indexer.q_proj.weight",
                  "indexer.k_proj.weight", "indexer.q_norm.weight", "indexer.k_norm.weight"}) {
                names.push_back(p + suffix);
            }
        } else {
            for (const char* suffix :
                 {"attn_qkv_gate.weight", "ssm_a", "ssm_beta_alpha.weight", "ssm_conv1d.weight",
                  "ssm_dt.bias", "ssm_norm.weight", "ssm_out.weight"}) {
                names.push_back(p + suffix);
            }
        }
        if (cfg.has_ple(l)) {
            any_ple = true;
            for (const char* suffix :
                 {"ple_key.weight", "ple_value.weight", "ple_conv1d.weight",
                  "ple_norm_query.weight", "ple_norm_key.weight", "ple_norm_conv.weight"}) {
                names.push_back(p + suffix);
            }
        }
    }
    const std::uint32_t nextn_start =
        cfg.nextn_predict_layers > 0 ? cfg.n_layers - cfg.nextn_predict_layers : cfg.n_layers;
    for (std::uint32_t l = nextn_start; l < cfg.n_layers; ++l) {
        const std::string p = layer_prefix(l);
        for (const char* suffix :
             {"nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hnorm.weight",
              "nextn.hc_head_down.weight", "nextn.hc_head_norm.weight",
              "nextn.hc_head_up.weight"}) {
            names.push_back(p + suffix);
        }
    }
    if (any_ple) {
        names.push_back("per_layer_token_embd.weight");
    }
    return names;
}

} // namespace

std::uint64_t Qwen4ExpTensorRef::element_count() const {
    return m1infer::core::element_count(dims, n_dims);
}

void dequantize_to_f32(weights::GgmlType type, const std::uint8_t* src, float* dst,
                       std::uint64_t n_elements) {
    switch (type) {
        case weights::GgmlType::F32: {
            std::memcpy(dst, src, n_elements * sizeof(float));
            return;
        }
        case weights::GgmlType::F16: {
            const auto* p = reinterpret_cast<const std::uint16_t*>(src);
            for (std::uint64_t i = 0; i < n_elements; ++i) dst[i] = f16_to_f32(p[i]);
            return;
        }
        case weights::GgmlType::BF16: {
            const auto* p = reinterpret_cast<const std::uint16_t*>(src);
            for (std::uint64_t i = 0; i < n_elements; ++i) dst[i] = bf16_to_f32(p[i]);
            return;
        }
        case weights::GgmlType::Q8_0: {
            struct Block {
                std::uint16_t d;
                std::int8_t qs[32];
            };
            const auto* blocks = reinterpret_cast<const Block*>(src);
            for (std::uint64_t b = 0; b < n_elements / 32; ++b) {
                const float d = f16_to_f32(blocks[b].d);
                for (int i = 0; i < 32; ++i) {
                    dst[b * 32 + i] = d * static_cast<float>(blocks[b].qs[i]);
                }
            }
            return;
        }
        case weights::GgmlType::Q4_K: {
            struct Block {
                std::uint16_t d;
                std::uint16_t dmin;
                std::uint8_t scales[12];
                std::uint8_t qs[128];
            };
            const auto* blocks = reinterpret_cast<const Block*>(src);
            for (std::uint64_t b = 0; b < n_elements / 256; ++b) {
                const auto& blk = blocks[b];
                const float d = f16_to_f32(blk.d);
                const float dmin = f16_to_f32(blk.dmin);
                const std::uint8_t* qs = blk.qs;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    std::uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4(is, blk.scales, sc1, m1);
                    get_scale_min_k4(is + 1, blk.scales, sc2, m2);
                    const float d1 = d * sc1, min1 = dmin * m1;
                    const float d2 = d * sc2, min2 = dmin * m2;
                    for (int l = 0; l < 32; ++l) {
                        dst[b * 256 + j + l] = d1 * (qs[l] & 0x0F) - min1;
                        dst[b * 256 + j + 32 + l] = d2 * (qs[l] >> 4) - min2;
                    }
                    qs += 32;
                    is += 2;
                }
            }
            return;
        }
        case weights::GgmlType::IQ4_XS: {
            struct Block {
                std::uint16_t d;
                std::uint16_t scales_h;
                std::uint8_t scales_l[4];
                std::uint8_t qs[128];
            };
            const auto* blocks = reinterpret_cast<const Block*>(src);
            for (std::uint64_t b = 0; b < n_elements / 256; ++b) {
                const auto& blk = blocks[b];
                const float d = f16_to_f32(blk.d);
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = static_cast<int>(
                                       (blk.scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                                   ((static_cast<int>((blk.scales_h >> (2 * ib)) & 3)) << 4);
                    const float dl = d * static_cast<float>(ls - 32);
                    for (int j = 0; j < 16; ++j) {
                        const std::uint8_t q = blk.qs[ib * 16 + j];
                        dst[b * 256 + ib * 32 + j] = dl * kIQ4NLValues[q & 0x0F];
                        dst[b * 256 + ib * 32 + 16 + j] = dl * kIQ4NLValues[q >> 4];
                    }
                }
            }
            return;
        }
        default:
            throw std::runtime_error(std::string("Qwen4ExpWeights: unsupported quant type ") +
                                     std::string(weights::to_string(type)));
    }
}

Qwen4ExpWeights Qwen4ExpWeights::bind(const weights::GgufFile& gguf) {
    Qwen4ExpWeights out;
    out.gguf_ = gguf;
    out.config_ = Qwen4ExpConfig::from_gguf(gguf);
    const auto& cfg = out.config_;

    out.tensors_.reserve(gguf.tensors().size());
    for (const auto& desc : gguf.tensors()) {
        Qwen4ExpTensorRef ref;
        ref.name = desc.name;
        ref.shard = desc.shard;
        ref.file_offset = desc.file_offset;
        ref.byte_size = desc.byte_size;
        ref.n_dims = desc.n_dims;
        ref.dims = desc.dims;
        ref.type = desc.type;
        out.index_.emplace(ref.name, out.tensors_.size());
        out.tensors_.push_back(std::move(ref));
    }

    // Collect every missing tensor before throwing: one pass names them all.
    std::string missing;
    for (const auto& name : required_tensor_names(cfg)) {
        if (out.index_.find(name) == out.index_.end()) {
            if (!missing.empty()) missing += ", ";
            missing += "'" + name + "'";
        }
    }
    if (!missing.empty()) {
        throw std::runtime_error("Qwen4ExpRunner: missing required tensors: " + missing);
    }

    out.expert_layouts_.resize(cfg.n_layers);
    for (std::uint32_t l = 0; l < cfg.n_layers; ++l) {
        const std::string p = layer_prefix(l);
        const Qwen4ExpTensorRef* gate = out.find(p + "ffn_gate_up_exps.weight");
        const bool fused = gate != nullptr;
        const Qwen4ExpTensorRef* up = fused ? gate : out.find(p + "ffn_up_exps.weight");
        if (!fused) gate = out.find(p + "ffn_gate_exps.weight");
        const Qwen4ExpTensorRef* down = out.find(p + "ffn_down_exps.weight");
        if (gate == nullptr || up == nullptr || down == nullptr) {
            throw std::runtime_error(
                "Qwen4ExpRunner: missing routed expert tensors for layer " + std::to_string(l));
        }
        for (const auto* t : {gate, up, down}) {
            if (t->n_dims != 3 || t->dims[2] != cfg.n_experts) {
                throw std::runtime_error(
                    "Qwen4ExpRunner: expert tensor '" + t->name +
                    "' must be 3-D with expert_count rows on the last axis");
            }
        }
        Qwen4ExpExpertLayout lay;
        const std::uint64_t gate_expert = gate->byte_size / cfg.n_experts;
        const std::uint64_t down_expert = down->byte_size / cfg.n_experts;
        lay.fused_gate_up = fused;
        lay.gate_type = gate->type;
        lay.up_type = up->type;
        lay.down_type = down->type;
        lay.gate_offset = 0;
        if (fused) {
            lay.gate_expert_bytes = gate_expert / 2;
            lay.up_expert_bytes = gate_expert - gate_expert / 2;
            lay.up_offset = static_cast<std::uint32_t>(lay.gate_expert_bytes);
        } else {
            lay.gate_expert_bytes = gate_expert;
            lay.up_expert_bytes = up->byte_size / cfg.n_experts;
            lay.up_offset = static_cast<std::uint32_t>(lay.gate_expert_bytes);
        }
        lay.down_expert_bytes = down_expert;
        lay.down_offset = static_cast<std::uint32_t>(lay.gate_expert_bytes + lay.up_expert_bytes);
        out.expert_layouts_[l] = lay;
    }
    return out;
}

const Qwen4ExpTensorRef* Qwen4ExpWeights::find(std::string_view name) const {
    const auto it = index_.find(std::string(name));
    return it == index_.end() ? nullptr : &tensors_[it->second];
}

const Qwen4ExpExpertLayout& Qwen4ExpWeights::expert_layout(std::uint32_t layer) const {
    if (layer >= expert_layouts_.size()) {
        throw std::out_of_range("Qwen4ExpWeights: no expert layout for layer " +
                                std::to_string(layer));
    }
    return expert_layouts_[layer];
}

std::vector<std::uint8_t> Qwen4ExpWeights::read_raw(std::string_view name) const {
    const Qwen4ExpTensorRef* t = find(name);
    if (t == nullptr) {
        throw std::runtime_error("Qwen4ExpWeights: tensor not bound: " + std::string(name));
    }
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(t->byte_size));
    if (!bytes.empty()) {
        ScopedFd fd(gguf_.shard_path(t->shard));
        pread_exact(fd.fd, bytes.data(), t->byte_size, t->file_offset);
    }
    return bytes;
}

std::vector<float> Qwen4ExpWeights::read_f32(std::string_view name) const {
    const Qwen4ExpTensorRef* t = find(name);
    if (t == nullptr) {
        throw std::runtime_error("Qwen4ExpWeights: tensor not bound: " + std::string(name));
    }
    const auto raw = read_raw(name);
    std::vector<float> out(static_cast<std::size_t>(t->element_count()));
    dequantize_to_f32(t->type, raw.data(), out.data(), t->element_count());
    return out;
}

Qwen4ExpExpertWeights Qwen4ExpWeights::read_expert(std::uint32_t layer,
                                                   std::uint32_t expert_id) const {
    const auto& lay = expert_layout(layer);
    const std::string p = layer_prefix(layer);
    if (expert_id >= config_.n_experts) {
        throw std::out_of_range("Qwen4ExpWeights: expert id out of range");
    }
    const Qwen4ExpTensorRef* gate_t =
        find(lay.fused_gate_up ? p + "ffn_gate_up_exps.weight" : p + "ffn_gate_exps.weight");
    const Qwen4ExpTensorRef* up_t =
        lay.fused_gate_up ? gate_t : find(p + "ffn_up_exps.weight");
    const Qwen4ExpTensorRef* down_t = find(p + "ffn_down_exps.weight");
    if (gate_t == nullptr || up_t == nullptr || down_t == nullptr) {
        throw std::runtime_error("Qwen4ExpWeights: expert tensors not bound for layer " +
                                 std::to_string(layer));
    }

    Qwen4ExpExpertWeights out;
    const std::uint64_t gate_n = gate_t->dims[0] * gate_t->dims[1];
    const std::uint64_t down_n = down_t->dims[0] * down_t->dims[1];
    out.gate.resize(gate_n);
    out.up.resize(up_t->dims[0] * up_t->dims[1]);
    out.down.resize(down_n);

    const std::uint64_t gate_stride = gate_t->byte_size / config_.n_experts;
    const std::uint64_t up_stride = up_t->byte_size / config_.n_experts;
    const std::uint64_t down_stride = down_t->byte_size / config_.n_experts;

    ScopedFd gate_fd(gguf_.shard_path(gate_t->shard));
    std::vector<std::uint8_t> gate_raw(static_cast<std::size_t>(lay.gate_expert_bytes));
    pread_exact(gate_fd.fd, gate_raw.data(), lay.gate_expert_bytes,
                gate_t->file_offset + expert_id * gate_stride);
    dequantize_to_f32(lay.gate_type, gate_raw.data(), out.gate.data(), gate_n);

    ScopedFd up_fd(gguf_.shard_path(up_t->shard));
    std::vector<std::uint8_t> up_raw(static_cast<std::size_t>(lay.up_expert_bytes));
    const std::uint64_t up_byte_off = lay.fused_gate_up ? lay.gate_expert_bytes : 0;
    pread_exact(up_fd.fd, up_raw.data(), lay.up_expert_bytes,
                up_t->file_offset + expert_id * up_stride + up_byte_off);
    dequantize_to_f32(lay.up_type, up_raw.data(), out.up.data(), out.up.size());

    ScopedFd down_fd(gguf_.shard_path(down_t->shard));
    std::vector<std::uint8_t> down_raw(static_cast<std::size_t>(lay.down_expert_bytes));
    pread_exact(down_fd.fd, down_raw.data(), lay.down_expert_bytes,
                down_t->file_offset + expert_id * down_stride);
    dequantize_to_f32(lay.down_type, down_raw.data(), out.down.data(), down_n);
    return out;
}

// ---------------------------------------------------------------------------
// One SSM layer: Hyper-Connections -> GatedDeltaNet -> Hyper-Connections -> MoE
// ---------------------------------------------------------------------------

namespace {

std::vector<float> matvec(const std::vector<float>& w, std::uint32_t rows_out,
                          std::uint32_t cols_in, std::span<const float> x) {
    std::vector<float> y(rows_out, 0.0f);
    for (std::uint32_t o = 0; o < rows_out; ++o) {
        double acc = 0.0;
        const float* row = w.data() + static_cast<std::size_t>(o) * cols_in;
        for (std::uint32_t i = 0; i < cols_in; ++i) {
            acc += static_cast<double>(row[i]) * static_cast<double>(x[i]);
        }
        y[o] = static_cast<float>(acc);
    }
    return y;
}

float dot(const float* a, const float* b, std::uint32_t n) {
    double acc = 0.0;
    for (std::uint32_t i = 0; i < n; ++i) acc += static_cast<double>(a[i]) * b[i];
    return static_cast<float>(acc);
}

std::vector<float> rms_norm(std::span<const float> x, const float* w, float eps) {
    double ss = 0.0;
    for (float v : x) ss += static_cast<double>(v) * v;
    const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(x.size()) + eps));
    std::vector<float> y(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) y[i] = x[i] * inv * w[i];
    return y;
}

std::vector<float> softmax(std::span<const float> x) {
    float m = x[0];
    for (float v : x) m = std::max(m, v);
    std::vector<float> p(x.size());
    double sum = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        p[i] = std::exp(x[i] - m);
        sum += p[i];
    }
    for (float& v : p) v = static_cast<float>(v / sum);
    return p;
}

float silu(float x) { return x / (1.0f + std::exp(-x)); }
float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float softplus(float x) { return std::log1p(std::exp(x)); }

struct HcMix {
    std::vector<float> streams;
    std::vector<float> coeff;
};

HcMix hc_mix(const Qwen4ExpWeights& w, std::uint32_t layer, const char* tag,
             std::span<const float> x, std::uint32_t hc, std::uint32_t d,
             std::uint32_t low_rank, float eps) {
    const std::string p = layer_prefix(layer) + "hc_" + tag + "_";
    const auto norm = w.read_f32(p + "norm.weight");
    const auto down = w.read_f32(p + "down_inject.weight");
    const auto up = w.read_f32(p + "up.weight");
    const auto down_t = w.find(p + "down_inject.weight");
    const auto up_t = w.find(p + "up.weight");
    if (down_t == nullptr || up_t == nullptr) {
        throw std::runtime_error("Qwen4ExpRunner: HC tensors not bound for layer " +
                                 std::to_string(layer));
    }
    const std::uint32_t h = hc * d;
    const std::uint32_t down_out = static_cast<std::uint32_t>(down_t->dims[1]);

    const auto n = rms_norm(x, norm.data(), eps);
    const auto injected = matvec(down, down_out, h, n);
    std::vector<float> proj(low_rank);
    std::copy_n(injected.begin(), low_rank, proj.begin());
    const auto inj = matvec(up, h, low_rank, proj);

    std::vector<float> mix_logits(hc);
    for (std::uint32_t s = 0; s < hc; ++s) mix_logits[s] = injected[low_rank + s];

    HcMix out;
    out.coeff = softmax(mix_logits);
    out.streams.resize(h);
    for (std::uint32_t s = 0; s < hc; ++s) {
        for (std::uint32_t i = 0; i < d; ++i) {
            float v = inj[s * d + i];
            for (std::uint32_t t = 0; t < hc; ++t) {
                v += out.coeff[t] * x[t * d + i];
            }
            out.streams[s * d + i] = v;
        }
    }
    return out;
}

std::vector<float> gated_delta_net(const Qwen4ExpWeights& w, std::uint32_t layer,
                                   std::span<const float> x) {
    const auto& cfg = w.config();
    const std::string p = layer_prefix(layer);
    const std::uint32_t nkh = cfg.ssm_group_count;
    const std::uint32_t nvh = cfg.ssm_time_step_rank;
    const std::uint32_t dh = cfg.ssm_state_size;
    const std::uint32_t kernel = cfg.ssm_conv_kernel;
    const std::uint32_t qkv_dim = (2 * nkh + nvh) * dh;
    const std::uint32_t inner = nvh * dh;
    const std::uint32_t d = cfg.d_model;

    const auto qkv_gate_w = w.read_f32(p + "attn_qkv_gate.weight");
    const auto beta_alpha_w = w.read_f32(p + "ssm_beta_alpha.weight");
    const auto conv_w = w.read_f32(p + "ssm_conv1d.weight");
    const auto ssm_a = w.read_f32(p + "ssm_a");
    const auto dt_bias = w.read_f32(p + "ssm_dt.bias");
    const auto norm_w = w.read_f32(p + "ssm_norm.weight");
    const auto out_w = w.read_f32(p + "ssm_out.weight");

    const auto qkv_gate = matvec(qkv_gate_w, qkv_dim + inner, d, x);
    const auto beta_alpha = matvec(beta_alpha_w, 2 * nvh, d, x);

    // Causal conv1d with a zero history for this tracer, then SiLU.
    std::vector<float> conv_out(qkv_dim);
    for (std::uint32_t c = 0; c < qkv_dim; ++c) {
        // Row c of [kernel, qkv_dim] holds the taps oldest..newest.
        const float v = conv_w[static_cast<std::size_t>(c) * kernel + (kernel - 1)] * qkv_gate[c];
        conv_out[c] = silu(v);
    }

    const float q_scale = 1.0f / std::sqrt(static_cast<float>(dh));
    std::vector<float> out(inner);
    const std::uint32_t heads_per_k = nvh / nkh;
    std::vector<float> qn(dh), kn(dh);
    for (std::uint32_t hv = 0; hv < nvh; ++hv) {
        const std::uint32_t hk = hv / heads_per_k;
        const float* q_raw = conv_out.data() + hk * dh;
        const float* k_raw = conv_out.data() + nkh * dh + hk * dh;
        const float* v = conv_out.data() + 2 * nkh * dh + hv * dh;

        float qq = 0.0f, kk = 0.0f;
        for (std::uint32_t i = 0; i < dh; ++i) {
            qq += q_raw[i] * q_raw[i];
            kk += k_raw[i] * k_raw[i];
        }
        const float q_inv = q_scale / std::sqrt(qq + 1e-12f);
        const float k_inv = 1.0f / std::sqrt(kk + 1e-12f);
        for (std::uint32_t i = 0; i < dh; ++i) {
            qn[i] = q_raw[i] * q_inv;
            kn[i] = k_raw[i] * k_inv;
        }

        const float beta = sigmoid(beta_alpha[hv]);
        const float alpha = beta_alpha[nvh + hv];
        const float dt = softplus(alpha + dt_bias[hv]);
        // Decay is explicit; from a zero state it does not change this token.
        const float decay = std::exp(dt * ssm_a[hv]);
        (void)decay;

        // One-token delta rule from a zero state: state = beta * k (x) v.
        float vq = 0.0f;
        for (std::uint32_t j = 0; j < dh; ++j) vq += v[j] * qn[j];
        std::vector<float> head_out(dh);
        for (std::uint32_t i = 0; i < dh; ++i) head_out[i] = beta * kn[i] * vq;

        double ss = 0.0;
        for (std::uint32_t i = 0; i < dh; ++i) ss += static_cast<double>(head_out[i]) * head_out[i];
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / dh + cfg.rms_norm_eps));
        for (std::uint32_t i = 0; i < dh; ++i) {
            const float g = qkv_gate[qkv_dim + hv * dh + i];
            out[hv * dh + i] = head_out[i] * inv * norm_w[i] * silu(g);
        }
    }
    return matvec(out_w, d, inner, out);
}

std::vector<float> moe_forward(const Qwen4ExpWeights& w, std::uint32_t layer,
                               std::span<const float> x) {
    const auto& cfg = w.config();
    const std::string p = layer_prefix(layer);
    const std::uint32_t d = cfg.d_model;

    const auto router_w = w.read_f32(p + "ffn_gate_inp.weight");
    const auto router = matvec(router_w, cfg.n_experts, d, x);
    const auto topk = compute_router_topk(router, cfg.top_k_experts, /*renormalize=*/true);

    const auto shexp_gate_in = w.read_f32(p + "ffn_gate_inp_shexp.weight");
    const float shexp_scale = sigmoid(dot(shexp_gate_in.data(), x.data(), d));
    const auto sg = w.read_f32(p + "ffn_gate_shexp.weight");
    const auto su = w.read_f32(p + "ffn_up_shexp.weight");
    const auto sd = w.read_f32(p + "ffn_down_shexp.weight");
    const std::uint32_t sff = cfg.shared_ff;
    const auto sg_out = matvec(sg, sff, d, x);
    const auto su_out = matvec(su, sff, d, x);
    std::vector<float> sact(sff);
    for (std::uint32_t i = 0; i < sff; ++i) sact[i] = silu(sg_out[i]) * su_out[i];
    const auto shared = matvec(sd, d, sff, sact);

    std::vector<float> routed(d, 0.0f);
    for (std::size_t t = 0; t < topk.ids.size(); ++t) {
        const auto ew = w.read_expert(layer, topk.ids[t]);
        const std::uint32_t ff = cfg.expert_ff;
        const auto g = matvec(ew.gate, ff, d, x);
        const auto u = matvec(ew.up, ff, d, x);
        std::vector<float> act(ff);
        for (std::uint32_t i = 0; i < ff; ++i) act[i] = silu(g[i]) * u[i];
        const auto e_out = matvec(ew.down, d, ff, act);
        for (std::uint32_t i = 0; i < d; ++i) routed[i] += topk.weights[t] * e_out[i];
    }
    for (std::uint32_t i = 0; i < d; ++i) routed[i] += shexp_scale * shared[i];
    return routed;
}

} // namespace

Qwen4ExpRunner::Qwen4ExpRunner(const weights::GgufFile& gguf)
    : weights_(Qwen4ExpWeights::bind(gguf)) {}

std::vector<float> Qwen4ExpRunner::initial_streams(std::span<const float> hidden) const {
    const auto& cfg = config();
    const std::uint32_t hc = cfg.hyper_connection_count;
    if (hidden.size() != cfg.d_model) {
        throw std::invalid_argument("Qwen4ExpRunner: initial_streams expects d_model values");
    }
    std::vector<float> streams(static_cast<std::size_t>(hc) * cfg.d_model);
    for (std::uint32_t s = 0; s < hc; ++s) {
        std::copy(hidden.begin(), hidden.end(), streams.begin() + s * cfg.d_model);
    }
    return streams;
}

std::vector<float> Qwen4ExpRunner::eval_ssm_layer(std::uint32_t layer,
                                                  std::span<const float> streams) const {
    const auto& cfg = config();
    const std::uint32_t hc = cfg.hyper_connection_count;
    const std::uint32_t d = cfg.d_model;
    if (cfg.is_full_attention(layer)) {
        throw std::invalid_argument("Qwen4ExpRunner::eval_ssm_layer: layer " +
                                    std::to_string(layer) + " is full attention");
    }
    if (streams.size() != static_cast<std::size_t>(hc) * d) {
        throw std::invalid_argument("Qwen4ExpRunner::eval_ssm_layer: expected hc*d streams");
    }

    const auto attn_hc =
        hc_mix(weights_, layer, "attn", streams, hc, d, cfg.hyper_connection_low_rank,
               cfg.rms_norm_eps);
    std::vector<float> attn_in(d, 0.0f);
    for (std::uint32_t s = 0; s < hc; ++s) {
        for (std::uint32_t i = 0; i < d; ++i) attn_in[i] += attn_hc.streams[s * d + i];
    }
    for (float& v : attn_in) v /= static_cast<float>(hc);
    const auto attn_out = gated_delta_net(weights_, layer, attn_in);

    std::vector<float> after_attn(streams.size());
    for (std::uint32_t s = 0; s < hc; ++s) {
        for (std::uint32_t i = 0; i < d; ++i) {
            after_attn[s * d + i] =
                attn_hc.streams[s * d + i] + attn_hc.coeff[s] * attn_out[i];
        }
    }

    const auto ffn_hc =
        hc_mix(weights_, layer, "ffn", after_attn, hc, d, cfg.hyper_connection_low_rank,
               cfg.rms_norm_eps);
    std::vector<float> ffn_in(d, 0.0f);
    for (std::uint32_t s = 0; s < hc; ++s) {
        for (std::uint32_t i = 0; i < d; ++i) ffn_in[i] += ffn_hc.streams[s * d + i];
    }
    for (float& v : ffn_in) v /= static_cast<float>(hc);
    const auto ffn_out = moe_forward(weights_, layer, ffn_in);

    std::vector<float> out(streams.size());
    for (std::uint32_t s = 0; s < hc; ++s) {
        for (std::uint32_t i = 0; i < d; ++i) {
            out[s * d + i] = ffn_hc.streams[s * d + i] + ffn_hc.coeff[s] * ffn_out[i];
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Independent naive CPU reference (same weights, separate code path)
// ---------------------------------------------------------------------------

namespace {

std::vector<float> ref_matvec(const std::vector<float>& W, std::uint32_t out_rows,
                              std::uint32_t in_cols, std::span<const float> x) {
    std::vector<float> y(out_rows);
    for (std::uint32_t o = 0; o < out_rows; ++o) {
        float acc = 0.0f;
        for (std::uint32_t i = 0; i < in_cols; ++i) {
            acc += W[static_cast<std::size_t>(o) * in_cols + i] * x[i];
        }
        y[o] = acc;
    }
    return y;
}

std::vector<float> ref_rmsnorm(std::span<const float> x, const std::vector<float>& weight,
                              float eps) {
    float ss = 0.0f;
    for (float v : x) ss += v * v;
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(x.size()) + eps);
    std::vector<float> y(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) y[i] = weight[i] * x[i] * inv;
    return y;
}

std::vector<float> ref_softmax(std::span<const float> x) {
    float m = *std::max_element(x.begin(), x.end());
    std::vector<float> e(x.size());
    float sum = 0.0f;
    for (std::size_t i = 0; i < x.size(); ++i) {
        e[i] = std::exp(x[i] - m);
        sum += e[i];
    }
    for (float& v : e) v /= sum;
    return e;
}

float ref_silu(float x) { return x * (1.0f / (1.0f + std::exp(-x))); }
float ref_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float ref_softplus(float x) { return std::log(1.0f + std::exp(x)); }

struct RefHc {
    std::vector<float> streams;
    std::vector<float> coeff;
};

RefHc ref_hc(const Qwen4ExpWeights& w, std::uint32_t layer, const std::string& tag,
             std::span<const float> x, std::uint32_t hc, std::uint32_t d,
             std::uint32_t low_rank, float eps) {
    const std::string p = layer_prefix(layer) + "hc_" + tag + "_";
    const auto norm = w.read_f32(p + "norm.weight");
    const auto down_w = w.read_f32(p + "down_inject.weight");
    const auto up_w = w.read_f32(p + "up.weight");
    const auto* down_t = w.find(p + "down_inject.weight");
    const std::uint32_t down_out = static_cast<std::uint32_t>(down_t->dims[1]);
    const std::uint32_t h = hc * d;

    const auto n = ref_rmsnorm(x, norm, eps);
    const auto low = ref_matvec(down_w, down_out, h, n);
    std::vector<float> lowrank(low.begin(), low.begin() + low_rank);
    const auto injected = ref_matvec(up_w, h, low_rank, lowrank);

    std::vector<float> logits(hc);
    for (std::uint32_t s = 0; s < hc; ++s) logits[s] = low[low_rank + s];
    RefHc out;
    out.coeff = ref_softmax(logits);
    out.streams.assign(h, 0.0f);
    for (std::uint32_t s = 0; s < hc; ++s) {
        for (std::uint32_t i = 0; i < d; ++i) {
            float mixed = 0.0f;
            for (std::uint32_t t = 0; t < hc; ++t) mixed += out.coeff[t] * x[t * d + i];
            out.streams[s * d + i] = mixed + injected[s * d + i];
        }
    }
    return out;
}

std::vector<float> ref_gdn(const Qwen4ExpWeights& w, std::uint32_t layer,
                           std::span<const float> x) {
    const auto& cfg = w.config();
    const std::string p = layer_prefix(layer);
    const std::uint32_t nkh = cfg.ssm_group_count;
    const std::uint32_t nvh = cfg.ssm_time_step_rank;
    const std::uint32_t dh = cfg.ssm_state_size;
    const std::uint32_t kernel = cfg.ssm_conv_kernel;
    const std::uint32_t qkv_dim = (2 * nkh + nvh) * dh;
    const std::uint32_t inner = nvh * dh;
    const std::uint32_t d = cfg.d_model;

    const auto qkv_gate = ref_matvec(w.read_f32(p + "attn_qkv_gate.weight"), qkv_dim + inner, d, x);
    const auto ba = ref_matvec(w.read_f32(p + "ssm_beta_alpha.weight"), 2 * nvh, d, x);
    const auto conv = w.read_f32(p + "ssm_conv1d.weight");
    const auto a = w.read_f32(p + "ssm_a");
    const auto dtb = w.read_f32(p + "ssm_dt.bias");
    const auto nw = w.read_f32(p + "ssm_norm.weight");
    const auto ow = w.read_f32(p + "ssm_out.weight");

    std::vector<float> cv(qkv_dim);
    for (std::uint32_t c = 0; c < qkv_dim; ++c) {
        cv[c] = ref_silu(conv[static_cast<std::size_t>(c) * kernel + kernel - 1] * qkv_gate[c]);
    }
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(dh));
    std::vector<float> o(inner);
    const std::uint32_t repeat = nvh / nkh;
    for (std::uint32_t hv = 0; hv < nvh; ++hv) {
        const std::uint32_t hk = hv / repeat;
        float qq = 0.0f, kk = 0.0f;
        for (std::uint32_t i = 0; i < dh; ++i) {
            const float q = cv[hk * dh + i];
            const float k = cv[nkh * dh + hk * dh + i];
            qq += q * q;
            kk += k * k;
        }
        const float qs = q_scale / std::sqrt(qq + 1e-12f);
        const float ks = 1.0f / std::sqrt(kk + 1e-12f);
        const float beta = ref_sigmoid(ba[hv]);
        const float dt = ref_softplus(ba[nvh + hv] + dtb[hv]);
        (void)std::exp(dt * a[hv]); // zero state: decay does not change this token

        // Zero state: delta = v, state = beta * k (x) v, out = state^T q.
        float vq = 0.0f;
        for (std::uint32_t j = 0; j < dh; ++j) {
            vq += cv[2 * nkh * dh + hv * dh + j] * (cv[hk * dh + j] * qs);
        }
        std::vector<float> head(dh);
        for (std::uint32_t i = 0; i < dh; ++i) {
            head[i] = beta * (cv[nkh * dh + hk * dh + i] * ks) * vq;
        }
        float ss = 0.0f;
        for (std::uint32_t i = 0; i < dh; ++i) ss += head[i] * head[i];
        const float inv = 1.0f / std::sqrt(ss / dh + cfg.rms_norm_eps);
        for (std::uint32_t i = 0; i < dh; ++i) {
            const float g = qkv_gate[qkv_dim + hv * dh + i];
            o[hv * dh + i] = head[i] * inv * nw[i] * ref_silu(g);
        }
    }
    return ref_matvec(ow, d, inner, o);
}

std::vector<float> ref_moe(const Qwen4ExpWeights& w, std::uint32_t layer,
                           std::span<const float> x) {
    const auto& cfg = w.config();
    const std::string p = layer_prefix(layer);
    const std::uint32_t d = cfg.d_model;
    const auto logits = ref_matvec(w.read_f32(p + "ffn_gate_inp.weight"), cfg.n_experts, d, x);
    const auto topk = compute_router_topk(logits, cfg.top_k_experts, true);

    const auto sgi = w.read_f32(p + "ffn_gate_inp_shexp.weight");
    const float sscale = ref_sigmoid(dot(sgi.data(), x.data(), d));
    const std::uint32_t sff = cfg.shared_ff;
    const auto sg = ref_matvec(w.read_f32(p + "ffn_gate_shexp.weight"), sff, d, x);
    const auto su = ref_matvec(w.read_f32(p + "ffn_up_shexp.weight"), sff, d, x);
    std::vector<float> sa(sff);
    for (std::uint32_t i = 0; i < sff; ++i) sa[i] = ref_silu(sg[i]) * su[i];
    const auto shared = ref_matvec(w.read_f32(p + "ffn_down_shexp.weight"), d, sff, sa);

    std::vector<float> out(d, 0.0f);
    for (std::size_t t = 0; t < topk.ids.size(); ++t) {
        const auto ew = w.read_expert(layer, topk.ids[t]);
        const std::uint32_t ff = cfg.expert_ff;
        const auto g = ref_matvec(ew.gate, ff, d, x);
        const auto u = ref_matvec(ew.up, ff, d, x);
        std::vector<float> act(ff);
        for (std::uint32_t i = 0; i < ff; ++i) act[i] = ref_silu(g[i]) * u[i];
        const auto eo = ref_matvec(ew.down, d, ff, act);
        for (std::uint32_t i = 0; i < d; ++i) out[i] += topk.weights[t] * eo[i];
    }
    for (std::uint32_t i = 0; i < d; ++i) out[i] += sscale * shared[i];
    return out;
}

} // namespace

std::vector<float> reference_ssm_layer(const Qwen4ExpWeights& w, std::uint32_t layer,
                                      std::span<const float> streams) {
    const auto& cfg = w.config();
    const std::uint32_t hc = cfg.hyper_connection_count;
    const std::uint32_t d = cfg.d_model;
    if (cfg.is_full_attention(layer)) {
        throw std::invalid_argument("reference_ssm_layer: layer is full attention");
    }
    if (streams.size() != static_cast<std::size_t>(hc) * d) {
        throw std::invalid_argument("reference_ssm_layer: expected hc*d streams");
    }

    const auto ahc = ref_hc(w, layer, "attn", streams, hc, d,
                            cfg.hyper_connection_low_rank, cfg.rms_norm_eps);
    std::vector<float> ain(d);
    for (std::uint32_t i = 0; i < d; ++i) {
        float acc = 0.0f;
        for (std::uint32_t s = 0; s < hc; ++s) acc += ahc.streams[s * d + i];
        ain[i] = acc / static_cast<float>(hc);
    }
    const auto aout = ref_gdn(w, layer, ain);
    std::vector<float> mid(streams.size());
    for (std::uint32_t s = 0; s < hc; ++s) {
        for (std::uint32_t i = 0; i < d; ++i) {
            mid[s * d + i] = ahc.streams[s * d + i] + ahc.coeff[s] * aout[i];
        }
    }
    const auto fhc = ref_hc(w, layer, "ffn", mid, hc, d,
                            cfg.hyper_connection_low_rank, cfg.rms_norm_eps);
    std::vector<float> fin(d);
    for (std::uint32_t i = 0; i < d; ++i) {
        float acc = 0.0f;
        for (std::uint32_t s = 0; s < hc; ++s) acc += fhc.streams[s * d + i];
        fin[i] = acc / static_cast<float>(hc);
    }
    const auto fout = ref_moe(w, layer, fin);
    std::vector<float> out(streams.size());
    for (std::uint32_t s = 0; s < hc; ++s) {
        for (std::uint32_t i = 0; i < d; ++i) {
            out[s * d + i] = fhc.streams[s * d + i] + fhc.coeff[s] * fout[i];
        }
    }
    return out;
}

} // namespace m1infer::core
