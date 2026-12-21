#include <m1infer/core/expert_streamed.hpp>
#include <m1infer/core/ple_table_cache.hpp>
#include <m1infer/core/qwen4exp_prefix.hpp>
#include <m1infer/core/qwen4exp_runner.hpp>
#include <m1infer/core/stage_profiler.hpp>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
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
    // The n-gram hash indexes layer_multipliers[j] for j < ngram_size on every
    // PLE layer; a short array would read past its end during token hashing.
    if (!cfg.ple_layers.empty() &&
        (cfg.ple_ngram_size == 0 ||
         cfg.ple_layer_multipliers.size() < cfg.ple_ngram_size)) {
        throw std::runtime_error(
            "Qwen4ExpConfig: ple.layer_multipliers must cover ple.ngram_size");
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
    // Trunk layers only: the embedded nextn MTP block has no executable
    // attention and must not reserve KV page bytes.
    std::uint32_t count = 0;
    for (std::uint32_t l = 0; l < trunk_layer_count(); ++l) {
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

std::uint32_t Qwen4ExpConfig::trunk_layer_count() const {
    return n_layers - nextn_predict_layers;
}

bool Qwen4ExpConfig::is_nextn_layer(std::uint32_t layer_idx) const {
    return layer_idx >= trunk_layer_count() && layer_idx < n_layers;
}

Qwen4ExpTensorRole Qwen4ExpConfig::tensor_role(std::string_view name) const {
    if (name == "per_layer_token_embd.weight") {
        return Qwen4ExpTensorRole::PleTable;
    }
    constexpr std::string_view kPrefix = "blk.";
    if (name.starts_with(kPrefix)) {
        std::uint64_t layer = 0;
        std::size_t i = kPrefix.size();
        const std::size_t first_digit = i;
        while (i < name.size() && name[i] >= '0' && name[i] <= '9') {
            layer = layer * 10 + static_cast<std::uint64_t>(name[i] - '0');
            ++i;
        }
        if (i > first_digit && i < name.size() && name[i] == '.' &&
            layer < n_layers && is_nextn_layer(static_cast<std::uint32_t>(layer))) {
            return Qwen4ExpTensorRole::Nextn;
        }
    }
    return Qwen4ExpTensorRole::Trunk;
}

metal::GatedDeltaNetConfig Qwen4ExpConfig::ssm_config() const {
    metal::GatedDeltaNetConfig c;
    c.n_k_heads = ssm_group_count;
    c.n_v_heads = ssm_time_step_rank;
    c.d_head = ssm_state_size;
    c.conv_kernel = ssm_conv_kernel;
    c.norm_eps = rms_norm_eps;
    c.ssm_a_is_log = false;
    // The tracer applies sigmoid to the GDN output gate (the reference graph
    // for this family), not the SiLU used by Qwen3.5.
    c.gate_activation = metal::GdnGateActivation::Sigmoid;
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

// Every tensor a qwen4exp trunk layer needs, in checking order. The PLE
// tensors are listed only when the metadata says they are present. Embedded
// nextn MTP blocks are handled separately: only their head tensors are
// required, because their block body is never executed.
std::vector<std::string> required_tensor_names(const Qwen4ExpConfig& cfg) {
    std::vector<std::string> names;
    names.push_back("token_embd.weight");
    names.push_back("output.weight");
    names.push_back("output_hc_norm.weight");
    names.push_back("output_hc_down.weight");
    names.push_back("output_hc_up.weight");

    bool any_ple = false;
    for (std::uint32_t l = 0; l < cfg.trunk_layer_count(); ++l) {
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
    const std::uint32_t nextn_start = cfg.trunk_layer_count();
    for (std::uint32_t l = nextn_start; l < cfg.n_layers; ++l) {
        // The MTP head is loaded deliberately so a later speculative-decode
        // ticket does not have to re-parse the model. The rest of the block
        // (attention, experts) is skipped.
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
        case weights::GgmlType::IQ4_NL: {
            struct Block {
                std::uint16_t d;
                std::uint8_t qs[16];
            };
            const auto* blocks = reinterpret_cast<const Block*>(src);
            for (std::uint64_t b = 0; b < n_elements / 32; ++b) {
                const float d = f16_to_f32(blocks[b].d);
                for (int j = 0; j < 16; ++j) {
                    const std::uint8_t q = blocks[b].qs[j];
                    dst[b * 32 + j] = d * kIQ4NLValues[q & 0x0F];
                    dst[b * 32 + 16 + j] = d * kIQ4NLValues[q >> 4];
                }
            }
            return;
        }
        case weights::GgmlType::Q5_K: {
            struct Block {
                std::uint16_t d;
                std::uint16_t dmin;
                std::uint8_t scales[12];
                std::uint8_t qh[32];
                std::uint8_t qs[128];
            };
            const auto* blocks = reinterpret_cast<const Block*>(src);
            for (std::uint64_t b = 0; b < n_elements / 256; ++b) {
                const auto& blk = blocks[b];
                const float d = f16_to_f32(blk.d);
                const float dmin = f16_to_f32(blk.dmin);
                const std::uint8_t* ql = blk.qs;
                const std::uint8_t* qh = blk.qh;
                int is = 0;
                std::uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 256; j += 64) {
                    std::uint8_t sc, m;
                    get_scale_min_k4(is + 0, blk.scales, sc, m);
                    const float d1 = d * sc, m1 = dmin * m;
                    get_scale_min_k4(is + 1, blk.scales, sc, m);
                    const float d2 = d * sc, m2 = dmin * m;
                    for (int l = 0; l < 32; ++l) {
                        dst[b * 256 + j + l] =
                            d1 * ((ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0)) - m1;
                    }
                    for (int l = 0; l < 32; ++l) {
                        dst[b * 256 + j + 32 + l] =
                            d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
                    }
                    ql += 32;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            return;
        }
        case weights::GgmlType::Q6_K: {
            struct Block {
                std::uint8_t ql[128];
                std::uint8_t qh[64];
                std::int8_t scales[16];
                std::uint16_t d;
            };
            const auto* blocks = reinterpret_cast<const Block*>(src);
            for (std::uint64_t b = 0; b < n_elements / 256; ++b) {
                const auto& blk = blocks[b];
                const float d = f16_to_f32(blk.d);
                const std::uint8_t* ql = blk.ql;
                const std::uint8_t* qh = blk.qh;
                const std::int8_t* sc = blk.scales;
                float* y = dst + b * 256;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const std::int8_t q1 = static_cast<std::int8_t>(
                            (ql[l + 0] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const std::int8_t q2 = static_cast<std::int8_t>(
                            (ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const std::int8_t q3 = static_cast<std::int8_t>(
                            (ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const std::int8_t q4 = static_cast<std::int8_t>(
                            (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[l + 0] = d * sc[is + 0] * q1;
                        y[l + 32] = d * sc[is + 2] * q2;
                        y[l + 64] = d * sc[is + 4] * q3;
                        y[l + 96] = d * sc[is + 6] * q4;
                    }
                    y += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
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
        ref.role = cfg.tensor_role(ref.name);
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

    out.expert_layouts_.resize(cfg.trunk_layer_count());
    for (std::uint32_t l = 0; l < cfg.trunk_layer_count(); ++l) {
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

Qwen4ExpWeights Qwen4ExpWeights::bind(const weights::WeightPack& pack) {
    Qwen4ExpWeights out;
    out.pack_ = pack;
    out.config_ = Qwen4ExpConfig::from_weight_pack(pack);
    const auto& cfg = out.config_;

    auto add_ref = [&out](std::string name, std::uint32_t shard, std::uint64_t file_offset,
                         std::uint64_t byte_size, std::uint32_t n_dims,
                         std::array<std::uint64_t, 4> dims, weights::GgmlType type,
                         Qwen4ExpTensorRole role) {
        Qwen4ExpTensorRef ref;
        ref.name = std::move(name);
        ref.shard = shard;
        ref.file_offset = file_offset;
        ref.byte_size = byte_size;
        ref.n_dims = n_dims;
        ref.dims = dims;
        ref.type = type;
        ref.role = role;
        out.index_.emplace(ref.name, out.tensors_.size());
        out.tensors_.push_back(std::move(ref));
    };

    for (const auto& d : pack.dense_tensors()) {
        add_ref(d.name, d.shard, d.file_offset, d.byte_size, d.n_dims, d.dims, d.type,
                cfg.tensor_role(d.name));
    }
    for (const auto& p : pack.ple_extents()) {
        add_ref(p.name, p.shard, p.file_offset, p.payload_size, p.n_dims, p.dims, p.type,
                cfg.tensor_role(p.name));
    }

    // Routed expert tensors live in per-expert extents rather than one
    // contiguous tensor, so bind synthetic refs for name/shape lookup. The
    // actual bytes are read through WeightPack::read_expert.
    const std::uint32_t d = cfg.d_model;
    const std::uint32_t ff = cfg.expert_ff;
    const std::uint32_t ne = cfg.n_experts;
    out.expert_layouts_.resize(cfg.trunk_layer_count());
    std::uint32_t cur_layer = std::numeric_limits<std::uint32_t>::max();
    for (const auto& ext : pack.expert_extents()) {
        if (ext.layer == cur_layer) continue;
        cur_layer = ext.layer;
        const std::string p = layer_prefix(cur_layer);
        const bool fused = ext.is_fused_gate_up;
        if (fused) {
            add_ref(p + "ffn_gate_up_exps.weight", 0, ext.file_offset,
                    ext.gate_size * static_cast<std::uint64_t>(ne), 3, {d, 2 * ff, ne},
                    ext.gate_type, cfg.tensor_role(p + "ffn_gate_up_exps.weight"));
            // required_tensor_names() asks for the split names even when the
            // model stores one fused tensor; alias them to the same ref.
            const std::size_t idx = out.tensors_.size() - 1;
            out.index_.emplace(p + "ffn_gate_exps.weight", idx);
            out.index_.emplace(p + "ffn_up_exps.weight", idx);
        } else {
            add_ref(p + "ffn_gate_exps.weight", 0, ext.file_offset,
                    ext.gate_size * static_cast<std::uint64_t>(ne), 3, {d, ff, ne},
                    ext.gate_type, cfg.tensor_role(p + "ffn_gate_exps.weight"));
            add_ref(p + "ffn_up_exps.weight", 0, ext.file_offset,
                    ext.up_size * static_cast<std::uint64_t>(ne), 3, {d, ff, ne},
                    ext.up_type, cfg.tensor_role(p + "ffn_up_exps.weight"));
        }
        add_ref(p + "ffn_down_exps.weight", 0, ext.file_offset,
                ext.down_size * static_cast<std::uint64_t>(ne), 3, {ff, d, ne},
                ext.down_type, cfg.tensor_role(p + "ffn_down_exps.weight"));

        if (cur_layer < cfg.trunk_layer_count()) {
            Qwen4ExpExpertLayout lay;
            lay.fused_gate_up = fused;
            lay.gate_type = ext.gate_type;
            lay.up_type = ext.up_type;
            lay.down_type = ext.down_type;
            lay.gate_offset = 0;
            lay.gate_expert_bytes = fused ? ext.gate_size / 2 : ext.gate_size;
            lay.up_expert_bytes =
                fused ? ext.gate_size - lay.gate_expert_bytes : ext.up_size;
            lay.up_offset = fused ? lay.gate_expert_bytes : ext.up_offset;
            lay.down_expert_bytes = ext.down_size;
            lay.down_offset = ext.down_offset;
            out.expert_layouts_[cur_layer] = lay;
        }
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

    return out;
}

const Qwen4ExpTensorRef* Qwen4ExpWeights::find(std::string_view name) const {
    const auto it = index_.find(std::string(name));
    return it == index_.end() ? nullptr : &tensors_[it->second];
}

std::vector<const Qwen4ExpTensorRef*> Qwen4ExpWeights::nextn_tensors() const {
    std::vector<const Qwen4ExpTensorRef*> out;
    for (const auto& t : tensors_) {
        if (t.role == Qwen4ExpTensorRole::Nextn) out.push_back(&t);
    }
    return out;
}

const Qwen4ExpExpertLayout& Qwen4ExpWeights::expert_layout(std::uint32_t layer) const {
    if (config_.is_nextn_layer(layer)) {
        throw std::runtime_error("Qwen4ExpWeights: layer " + std::to_string(layer) +
                                 " is the nextn MTP block and is not executed");
    }
    if (layer >= expert_layouts_.size()) {
        throw std::out_of_range("Qwen4ExpWeights: no expert layout for layer " +
                                std::to_string(layer));
    }
    return expert_layouts_[layer];
}

std::uint64_t q8_0_row_bytes(std::uint32_t n_elements) {
    const std::uint64_t blocks =
        (static_cast<std::uint64_t>(n_elements) + kQ8BlockElements - 1) / kQ8BlockElements;
    return blocks * (sizeof(__fp16) + kQ8BlockElements);
}

void q8_0_quantize_row(const float* src, std::uint8_t* dst, std::uint32_t n_elements) {
    for (std::uint32_t b = 0; b < n_elements; b += kQ8BlockElements) {
        const std::uint32_t count = std::min(kQ8BlockElements, n_elements - b);
        float amax = 0.0f;
        for (std::uint32_t i = 0; i < count; ++i) {
            amax = std::max(amax, std::abs(src[b + i]));
        }
        const float d = amax / 127.0f;
        const __fp16 dh = static_cast<__fp16>(d);
        std::memcpy(dst, &dh, sizeof(dh));
        auto* q = reinterpret_cast<std::int8_t*>(dst + sizeof(dh));
        const float inv = d > 0.0f ? 1.0f / d : 0.0f;
        for (std::uint32_t i = 0; i < kQ8BlockElements; ++i) {
            const float v = i < count ? std::round(src[b + i] * inv) : 0.0f;
            q[i] = static_cast<std::int8_t>(std::clamp(v, -127.0f, 127.0f));
        }
        dst += sizeof(dh) + kQ8BlockElements;
    }
}

void q8_0_dequantize_row(const std::uint8_t* src, float* dst, std::uint32_t n_elements) {
    for (std::uint32_t b = 0; b < n_elements; b += kQ8BlockElements) {
        const std::uint32_t count = std::min(kQ8BlockElements, n_elements - b);
        __fp16 dh;
        std::memcpy(&dh, src, sizeof(dh));
        const float d = static_cast<float>(dh);
        const auto* q = reinterpret_cast<const std::int8_t*>(src + sizeof(dh));
        for (std::uint32_t i = 0; i < count; ++i) dst[b + i] = static_cast<float>(q[i]) * d;
        src += sizeof(dh) + kQ8BlockElements;
    }
}

std::vector<std::uint8_t> Qwen4ExpWeights::read_raw(std::string_view name) const {
    const Qwen4ExpTensorRef* t = find(name);
    if (t == nullptr) {
        throw std::runtime_error("Qwen4ExpWeights: tensor not bound: " + std::string(name));
    }
    if (pack_ && pack_->find_dense_tensor(name) == nullptr &&
        pack_->find_ple(name) == nullptr) {
        throw std::runtime_error(
            "Qwen4ExpWeights: expert tensor must be read through read_expert: " +
            std::string(name));
    }
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(t->byte_size));
    if (!bytes.empty()) {
        ScopedFd fd(pack_ ? pack_->shard_path(t->shard) : gguf_.shard_path(t->shard));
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

std::vector<float> Qwen4ExpWeights::read_rows(std::string_view name, std::uint64_t row0,
                                              std::uint64_t n_rows) const {
    const Qwen4ExpTensorRef* t = find(name);
    if (t == nullptr) {
        throw std::runtime_error("Qwen4ExpWeights: tensor not bound: " + std::string(name));
    }
    if (t->n_dims != 2) {
        throw std::runtime_error("Qwen4ExpWeights: read_rows needs a 2-D tensor: " +
                                 std::string(name));
    }
    const std::uint64_t row_elems = t->dims[0];
    const std::uint64_t total_rows = t->dims[1];
    if (n_rows == 0 || row0 + n_rows > total_rows) {
        throw std::out_of_range("Qwen4ExpWeights: row range out of bounds for " +
                                std::string(name));
    }
    const std::uint64_t row_bytes = t->byte_size / total_rows;
    std::vector<std::uint8_t> raw(static_cast<std::size_t>(row_bytes * n_rows));
    {
        ScopedFd fd(pack_ ? pack_->shard_path(t->shard) : gguf_.shard_path(t->shard));
        pread_exact(fd.fd, raw.data(), raw.size(), t->file_offset + row0 * row_bytes);
    }
    std::vector<float> out(static_cast<std::size_t>(row_elems * n_rows));
    for (std::uint64_t r = 0; r < n_rows; ++r) {
        dequantize_to_f32(t->type, raw.data() + r * row_bytes, out.data() + r * row_elems,
                          row_elems);
    }
    return out;
}

Qwen4ExpExpertWeights Qwen4ExpWeights::read_expert(std::uint32_t layer,
                                                   std::uint32_t expert_id) const {
    const auto& lay = expert_layout(layer);
    if (expert_id >= config_.n_experts) {
        throw std::out_of_range("Qwen4ExpWeights: expert id out of range");
    }
    if (pack_) {
        const weights::ExpertExtent* ext = pack_->find_expert(layer, expert_id);
        if (ext == nullptr) {
            throw std::runtime_error("Qwen4ExpWeights: expert extent not found for layer " +
                                     std::to_string(layer));
        }

        std::vector<std::uint8_t> raw(static_cast<std::size_t>(ext->aligned_size));
        pack_->read_expert(layer, expert_id, raw.data(), raw.size());

        Qwen4ExpExpertWeights out;
        out.gate.resize(static_cast<std::size_t>(config_.d_model) * config_.expert_ff);
        out.up.resize(static_cast<std::size_t>(config_.d_model) * config_.expert_ff);
        out.down.resize(static_cast<std::size_t>(config_.d_model) * config_.expert_ff);

        dequantize_to_f32(ext->gate_type, raw.data() + ext->gate_offset, out.gate.data(),
                          out.gate.size());
        const std::uint8_t* up_src =
            raw.data() +
            (ext->is_fused_gate_up ? ext->gate_offset + lay.gate_expert_bytes
                                   : ext->up_offset);
        dequantize_to_f32(ext->up_type, up_src, out.up.data(), out.up.size());
        dequantize_to_f32(ext->down_type, raw.data() + ext->down_offset, out.down.data(),
                          out.down.size());
        return out;
    }

    const std::string p = layer_prefix(layer);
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

float silu(float x) { return x / (1.0f + std::exp(-x)); }
float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float softplus(float x) { return std::log1p(std::exp(x)); }

// Shifts an oldest-first [rows, width] convolution history left by one row and
// appends `newest` at the end.
void shift_conv_history(std::vector<float>& hist, std::uint32_t rows,
                        std::uint32_t width, const float* newest) {
    if (rows == 0) return;
    if (rows > 1) {
        std::memmove(hist.data(), hist.data() + width,
                     static_cast<std::size_t>(rows - 1) * width * sizeof(float));
    }
    std::memcpy(hist.data() + static_cast<std::size_t>(rows - 1) * width, newest,
                width * sizeof(float));
}

struct HcMix {
    std::vector<float> streams; // mixed [d] stream fed to the sublayer
    std::vector<float> coeff;   // [hc] scatter weights (already 2*sigmoid)
};

// Hyper-Connection mix, matching the reference graph:
//   xn    = grouped RMSNorm(streams) * norm            ([hc*d])
//   lo    = silu(first low_rank rows of down*xn / hc)
//   gate  = up * lo                                   ([hc*d])
//   mixed = mean over streams of xn * sigmoid(gate)    ([d])
//   inject= the last hc rows of down*xn / hc           ([hc])
// When the down tensor has no inject rows (the final head mixer), down_out is
// low_rank and there is no inject output.
HcMix hc_mix_impl(const Qwen4ExpWeights& w, const std::string& norm_name,
                  const std::string& down_name, const std::string& up_name,
                  std::span<const float> x, std::uint32_t hc, std::uint32_t d,
                  std::uint32_t low_rank, float eps) {
    const auto norm = w.read_f32(norm_name);
    const auto down = w.read_f32(down_name);
    const auto up = w.read_f32(up_name);
    const auto down_t = w.find(down_name);
    const auto up_t = w.find(up_name);
    if (down_t == nullptr || up_t == nullptr) {
        throw std::runtime_error("Qwen4ExpRunner: HC tensors not bound: " + norm_name);
    }
    const std::uint32_t h = hc * d;
    const std::uint32_t down_out = static_cast<std::uint32_t>(down_t->dims[1]);
    const bool has_inject = down_out > low_rank;

    // Grouped RMSNorm: one RMS per stream, gamma broadcast over the streams.
    std::vector<float> xn(h);
    for (std::uint32_t s = 0; s < hc; ++s) {
        double ss = 0.0;
        for (std::uint32_t i = 0; i < d; ++i) {
            const float v = x[s * d + i];
            ss += static_cast<double>(v) * v;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / d + eps));
        for (std::uint32_t i = 0; i < d; ++i) {
            xn[s * d + i] = x[s * d + i] * inv * norm[s * d + i];
        }
    }

    const float inv_hc = 1.0f / static_cast<float>(hc);
    const auto lo_inject = matvec(down, down_out, h, xn);
    std::vector<float> lo(low_rank);
    for (std::uint32_t i = 0; i < low_rank; ++i) lo[i] = silu(lo_inject[i] * inv_hc);
    const auto gate = matvec(up, h, low_rank, lo);

    HcMix out;
    out.streams.assign(d, 0.0f);
    std::vector<float> gated(h);
    for (std::uint32_t s = 0; s < hc; ++s) {
        for (std::uint32_t i = 0; i < d; ++i) {
            gated[s * d + i] = xn[s * d + i] * sigmoid(gate[s * d + i]);
            out.streams[i] += gated[s * d + i] * inv_hc;
        }
    }
    out.coeff.resize(hc);
    for (std::uint32_t s = 0; s < hc; ++s) {
        const float inj = has_inject ? lo_inject[low_rank + s] * inv_hc : 0.0f;
        out.coeff[s] = 2.0f * sigmoid(inj);
    }
    return out;
}

HcMix hc_mix(const Qwen4ExpWeights& w, std::uint32_t layer, const char* tag,
             std::span<const float> x, std::uint32_t hc, std::uint32_t d,
             std::uint32_t low_rank, float eps) {
    const std::string p = layer_prefix(layer) + "hc_" + tag + "_";
    return hc_mix_impl(w, p + "norm.weight", p + "down_inject.weight", p + "up.weight",
                       x, hc, d, low_rank, eps);
}

void hc_combine(std::span<const float> coeff, std::span<const float> block_out,
                std::uint32_t hc, std::uint32_t d, std::vector<float>& streams) {
    for (std::uint32_t s = 0; s < hc; ++s) {
        for (std::uint32_t i = 0; i < d; ++i) {
            streams[s * d + i] += block_out[i] * coeff[s];
        }
    }
}

// One GatedDeltaNet token. `conv_hist` is [(kernel-1), qkv_dim] oldest first and
// `ssm_state` is [n_v_heads, d_head, d_head]; both are updated in place, so the
// same call is correct for a prefill chunk and for a resumed prefix.
std::vector<float> gated_delta_net(const Qwen4ExpWeights& w, std::uint32_t layer,
                                   std::span<const float> x, std::vector<float>& conv_hist,
                                   std::vector<float>& ssm_state) {
    const auto& cfg = w.config();
    const std::string p = layer_prefix(layer);
    const std::uint32_t nkh = cfg.ssm_group_count;
    const std::uint32_t nvh = cfg.ssm_time_step_rank;
    const std::uint32_t dh = cfg.ssm_state_size;
    const std::uint32_t kernel = cfg.ssm_conv_kernel;
    const std::uint32_t hist = kernel - 1;
    const std::uint32_t qkv_dim = (2 * nkh + nvh) * dh;
    const std::uint32_t inner = nvh * dh;
    const std::uint32_t d = cfg.d_model;

    if (conv_hist.size() != static_cast<std::size_t>(hist) * qkv_dim ||
        ssm_state.size() != static_cast<std::size_t>(nvh) * dh * dh) {
        throw std::invalid_argument("Qwen4ExpRunner: GatedDeltaNet state has the wrong size");
    }

    const auto qkv_gate_w = w.read_f32(p + "attn_qkv_gate.weight");
    const auto beta_alpha_w = w.read_f32(p + "ssm_beta_alpha.weight");
    const auto conv_w = w.read_f32(p + "ssm_conv1d.weight");
    const auto ssm_a = w.read_f32(p + "ssm_a");
    const auto dt_bias = w.read_f32(p + "ssm_dt.bias");
    const auto norm_w = w.read_f32(p + "ssm_norm.weight");
    const auto out_w = w.read_f32(p + "ssm_out.weight");

    const auto qkv_gate = matvec(qkv_gate_w, qkv_dim + inner, d, x);
    const auto beta_alpha = matvec(beta_alpha_w, 2 * nvh, d, x);

    // Causal conv1d over [history; current] with the newest tap last, then SiLU.
    std::vector<float> conv_out(qkv_dim);
    for (std::uint32_t c = 0; c < qkv_dim; ++c) {
        float acc = 0.0f;
        for (std::uint32_t k = 0; k < kernel; ++k) {
            const float val = (k < hist) ? conv_hist[static_cast<std::size_t>(k) * qkv_dim + c]
                                        : qkv_gate[c];
            acc += val * conv_w[static_cast<std::size_t>(c) * kernel + k];
        }
        conv_out[c] = silu(acc);
    }
    shift_conv_history(conv_hist, hist, qkv_dim, qkv_gate.data());

    std::vector<float> out(inner);
    for (std::uint32_t hv = 0; hv < nvh; ++hv) {
        const std::uint32_t hk = hv % nkh;
        const float* q_raw = conv_out.data() + hk * dh;
        const float* k_raw = conv_out.data() + nkh * dh + hk * dh;
        const float* v_vec = conv_out.data() + 2 * nkh * dh + hv * dh;

        float qq = 0.0f, kk = 0.0f;
        for (std::uint32_t i = 0; i < dh; ++i) {
            qq += q_raw[i] * q_raw[i];
            kk += k_raw[i] * k_raw[i];
        }
        const float q_inv = 1.0f / std::sqrt(qq + 1e-12f);
        const float k_inv = 1.0f / std::sqrt(kk + 1e-12f);
        std::vector<float> qn(dh), kn(dh);
        for (std::uint32_t i = 0; i < dh; ++i) {
            qn[i] = q_raw[i] * q_inv;
            kn[i] = k_raw[i] * k_inv;
        }

        const float beta = sigmoid(beta_alpha[hv]);
        const float dt = softplus(beta_alpha[nvh + hv] + dt_bias[hv]);
        const float g = dt * ssm_a[hv]; // ssm_a is already negative

        float* S = &ssm_state[static_cast<std::size_t>(hv) * dh * dh];
        for (std::uint32_t j = 0; j < dh; ++j) {
            float sk = 0.0f;
            for (std::uint32_t i = 0; i < dh; ++i) {
                S[i * dh + j] *= std::exp(g);
                sk += S[i * dh + j] * kn[i];
            }
            const float delta = beta * (v_vec[j] - sk);
            for (std::uint32_t i = 0; i < dh; ++i) {
                S[i * dh + j] += kn[i] * delta;
            }
        }
        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
        float ss = 0.0f;
        std::vector<float> o(dh, 0.0f);
        for (std::uint32_t j = 0; j < dh; ++j) {
            for (std::uint32_t i = 0; i < dh; ++i) o[j] += S[i * dh + j] * qn[i];
            o[j] *= scale;
            ss += o[j] * o[j];
        }
        const float inv = 1.0f / std::sqrt(ss / dh + cfg.rms_norm_eps);
        for (std::uint32_t j = 0; j < dh; ++j) {
            const float z = qkv_gate[qkv_dim + hv * dh + j];
            out[hv * dh + j] = o[j] * inv * norm_w[j] * sigmoid(z);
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

Qwen4ExpRunner::Qwen4ExpRunner(const weights::WeightPack& pack)
    : weights_(Qwen4ExpWeights::bind(pack)) {}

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
    std::vector<float> conv_hist(static_cast<std::size_t>(cfg.ssm_conv_kernel - 1) *
                                     ((2 * cfg.ssm_group_count + cfg.ssm_time_step_rank) *
                                      cfg.ssm_state_size),
                                 0.0f);
    std::vector<float> ssm_state(static_cast<std::size_t>(cfg.ssm_time_step_rank) *
                                     cfg.ssm_state_size * cfg.ssm_state_size,
                                 0.0f);
    const auto attn_out =
        gated_delta_net(weights_, layer, attn_hc.streams, conv_hist, ssm_state);

    std::vector<float> after_attn(streams.begin(), streams.end());
    hc_combine(attn_hc.coeff, attn_out, hc, d, after_attn);

    const auto ffn_hc =
        hc_mix(weights_, layer, "ffn", after_attn, hc, d, cfg.hyper_connection_low_rank,
               cfg.rms_norm_eps);
    const auto ffn_out = moe_forward(weights_, layer, ffn_hc.streams);

    std::vector<float> out = after_attn;
    hc_combine(ffn_hc.coeff, ffn_out, hc, d, out);
    return out;
}

// ---------------------------------------------------------------------------
// Full forward: 40-layer trunk (30 GatedDeltaNet + 10 full attention) and the
// Hyper-Connection LM head.
// ---------------------------------------------------------------------------

namespace {

// Grouped RMSNorm: one RMS over the `d` values of each of `hc` streams, then
// the [hc*d] gamma.
std::vector<float> grouped_rms_norm(std::span<const float> x, const std::vector<float>& w,
                                   std::uint32_t hc, std::uint32_t d, float eps) {
    std::vector<float> y(x.size());
    for (std::uint32_t s = 0; s < hc; ++s) {
        double ss = 0.0;
        for (std::uint32_t i = 0; i < d; ++i) {
            const float v = x[s * d + i];
            ss += static_cast<double>(v) * v;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / d + eps));
        for (std::uint32_t i = 0; i < d; ++i) {
            y[s * d + i] = x[s * d + i] * inv * w[s * d + i];
        }
    }
    return y;
}

void rms_norm_head(float* x, const float* w, std::uint32_t n, float eps) {
    double ss = 0.0;
    for (std::uint32_t i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
    const float inv = static_cast<float>(1.0 / std::sqrt(ss / n + eps));
    for (std::uint32_t i = 0; i < n; ++i) x[i] = x[i] * inv * w[i];
}

// Partial NeoX RoPE over the first `rot_dim` values of each head.
void rope_neox_partial(float* x, std::uint32_t n_heads, std::uint32_t head_dim,
                       std::uint32_t rot_dim, std::uint32_t pos, float base) {
    const std::uint32_t half = rot_dim / 2;
    for (std::uint32_t h = 0; h < n_heads; ++h) {
        float* head = x + static_cast<std::size_t>(h) * head_dim;
        for (std::uint32_t i = 0; i < half; ++i) {
            const float theta = std::pow(base, -2.0f * static_cast<float>(i) /
                                                   static_cast<float>(rot_dim));
            const float angle = static_cast<float>(pos) * theta;
            const float c = std::cos(angle);
            const float s = std::sin(angle);
            const float a = head[i];
            const float b = head[i + half];
            head[i] = a * c - b * s;
            head[i + half] = b * c + a * s;
        }
    }
}

// Addresses a full-attention layer's K/V either contiguously by position (the
// default Cold Prefill state) or through a Prefix State page table (a shared
// branch). `k_at(pos)`/`v_at(pos)` return the kv_dim-wide row for a position.
struct KvAccess {
    float* k = nullptr;
    float* v = nullptr;
    // When set, KV lives in a Q8_0 Prefix State pool instead of the contiguous
    // F32 cache: reads dequantize a row, writes quantize one.
    std::uint8_t* k_q8 = nullptr;
    std::uint8_t* v_q8 = nullptr;
    const std::uint32_t* page_table = nullptr;
    std::uint32_t page_tokens = 0;
    std::uint32_t kv_dim = 0;

    std::size_t q8_offset(std::uint32_t pos) const {
        const std::uint32_t pid = page_table[pos / page_tokens];
        const std::uint64_t row_bytes = q8_0_row_bytes(kv_dim);
        return (static_cast<std::size_t>(pid) * page_tokens + pos % page_tokens) * row_bytes;
    }

    const float* k_at(std::uint32_t pos) const {
        if (k_q8 != nullptr) {
            if (k_scratch.size() != kv_dim) k_scratch.resize(kv_dim);
            q8_0_dequantize_row(k_q8 + q8_offset(pos), k_scratch.data(), kv_dim);
            return k_scratch.data();
        }
        if (page_table != nullptr) {
            const std::uint32_t pid = page_table[pos / page_tokens];
            return k + (static_cast<std::size_t>(pid) * page_tokens + pos % page_tokens) * kv_dim;
        }
        return k + static_cast<std::size_t>(pos) * kv_dim;
    }
    const float* v_at(std::uint32_t pos) const {
        if (v_q8 != nullptr) {
            if (v_scratch.size() != kv_dim) v_scratch.resize(kv_dim);
            q8_0_dequantize_row(v_q8 + q8_offset(pos), v_scratch.data(), kv_dim);
            return v_scratch.data();
        }
        if (page_table != nullptr) {
            const std::uint32_t pid = page_table[pos / page_tokens];
            return v + (static_cast<std::size_t>(pid) * page_tokens + pos % page_tokens) * kv_dim;
        }
        return v + static_cast<std::size_t>(pos) * kv_dim;
    }
    float* raw_at(float* base, std::uint32_t pos) const {
        if (page_table != nullptr) {
            const std::uint32_t pid = page_table[pos / page_tokens];
            return base + (static_cast<std::size_t>(pid) * page_tokens + pos % page_tokens) * kv_dim;
        }
        return base + static_cast<std::size_t>(pos) * kv_dim;
    }
    void store_k(std::uint32_t pos, const float* src) const {
        if (k_q8 != nullptr) {
            q8_0_quantize_row(src, k_q8 + q8_offset(pos), kv_dim);
            return;
        }
        std::copy(src, src + kv_dim, raw_at(k, pos));
    }
    void store_v(std::uint32_t pos, const float* src) const {
        if (v_q8 != nullptr) {
            q8_0_quantize_row(src, v_q8 + q8_offset(pos), kv_dim);
            return;
        }
        std::copy(src, src + kv_dim, raw_at(v, pos));
    }

    mutable std::vector<float> k_scratch;
    mutable std::vector<float> v_scratch;
};

// One full-attention token: Q(+gate)/K/V, per-head QK RMSNorm, partial NeoX
// RoPE, KV append, causal GQA attention, sigmoid gate, output projection.
std::vector<float> full_attention_step(const Qwen4ExpWeights& w, std::uint32_t layer,
                                       std::span<const float> x, std::uint32_t pos,
                                       KvAccess kv, bool kv_f16) {
    const auto& cfg = w.config();
    const std::string p = layer_prefix(layer);
    const std::uint32_t d = cfg.d_model;
    const std::uint32_t nq = cfg.n_q_heads;
    const std::uint32_t nkv = cfg.n_kv_heads;
    const std::uint32_t dh = cfg.d_head;
    const std::uint32_t q_dim = nq * dh;
    const std::uint32_t kv_dim = nkv * dh;
    const std::uint32_t group = nq / nkv;
    const float eps = cfg.rms_norm_eps;

    const auto q_w = w.read_f32(p + "attn_q.weight");
    const auto k_w = w.read_f32(p + "attn_k.weight");
    const auto v_w = w.read_f32(p + "attn_v.weight");
    const auto o_w = w.read_f32(p + "attn_output.weight");
    const auto qn_w = w.read_f32(p + "attn_q_norm.weight");
    const auto kn_w = w.read_f32(p + "attn_k_norm.weight");

    // The Hyper-Connection mixer already normalized the input; there is no
    // separate pre-attention norm tensor on this architecture.
    const std::span<const float> xn = x;
    const auto qg = matvec(q_w, 2 * q_dim, d, xn);
    auto k = matvec(k_w, kv_dim, d, xn);
    const auto v = matvec(v_w, kv_dim, d, xn);

    std::vector<float> q(q_dim), gate(q_dim);
    for (std::uint32_t h = 0; h < nq; ++h) {
        for (std::uint32_t i = 0; i < dh; ++i) {
            q[h * dh + i] = qg[h * 2 * dh + i];
            gate[h * dh + i] = qg[h * 2 * dh + dh + i];
        }
        rms_norm_head(&q[h * dh], qn_w.data(), dh, eps);
    }
    for (std::uint32_t h = 0; h < nkv; ++h) {
        rms_norm_head(&k[h * dh], kn_w.data(), dh, eps);
    }

    rope_neox_partial(q.data(), nq, dh, cfg.rope_rot_dim, pos, cfg.rope_freq_base);
    rope_neox_partial(k.data(), nkv, dh, cfg.rope_rot_dim, pos, cfg.rope_freq_base);

    auto store_k = k;
    auto store_v = v;
    if (kv_f16) {
        // Round through F16 exactly as F16 KV Pages would.
        for (auto& val : store_k) val = static_cast<float>(static_cast<__fp16>(val));
        for (auto& val : store_v) val = static_cast<float>(static_cast<__fp16>(val));
    }
    kv.store_k(pos, store_k.data());
    kv.store_v(pos, store_v.data());

    const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
    std::vector<float> attn(q_dim, 0.0f);
    std::vector<float> scores(static_cast<std::size_t>(pos) + 1);
    for (std::uint32_t h = 0; h < nq; ++h) {
        const std::uint32_t kh = h / group;
        const float* qh = &q[h * dh];
        float max_score = -INFINITY;
        for (std::uint32_t j = 0; j <= pos; ++j) {
            const float* kj = kv.k_at(j) + kh * dh;
            double acc = 0.0;
            for (std::uint32_t i = 0; i < dh; ++i) acc += static_cast<double>(qh[i]) * kj[i];
            scores[j] = static_cast<float>(acc) * scale;
            max_score = std::max(max_score, scores[j]);
        }
        double sum = 0.0;
        for (std::uint32_t j = 0; j <= pos; ++j) {
            scores[j] = std::exp(scores[j] - max_score);
            sum += scores[j];
        }
        const float inv_sum = static_cast<float>(1.0 / sum);
        for (std::uint32_t j = 0; j <= pos; ++j) {
            const float pj = scores[j] * inv_sum;
            const float* vj = kv.v_at(j) + kh * dh;
            for (std::uint32_t i = 0; i < dh; ++i) attn[h * dh + i] += pj * vj[i];
        }
    }
    for (std::uint32_t i = 0; i < q_dim; ++i) attn[i] *= sigmoid(gate[i]);
    return matvec(o_w, d, q_dim, attn);
}

// Row indices the PLE gather reads for token `t` of the full sequence.
std::vector<std::uint32_t> ple_rows_for(const Qwen4ExpConfig& cfg,
                                        const std::vector<std::int32_t>& seq,
                                        std::uint32_t t) {
    const std::uint32_t n_gram = cfg.ple_ngram_size;
    const std::uint32_t per_gram = cfg.ple_heads_per_ngram;
    const std::int32_t eos = static_cast<std::int32_t>(cfg.ple_eos_token_id);
    std::vector<std::int32_t> ctx(n_gram);
    ctx[0] = seq[t];
    bool cut = false;
    for (std::uint32_t s = 1; s < n_gram; ++s) {
        const std::int32_t prev = (t >= s) ? seq[t - s] : -1;
        if (cut || prev < 0 || prev == eos) {
            cut = true;
            ctx[s] = eos;
        } else {
            ctx[s] = prev;
        }
    }
    std::vector<std::uint32_t> rows;
    rows.reserve((n_gram - 1) * per_gram);
    for (std::uint32_t n = 2; n <= n_gram; ++n) {
        std::uint64_t mixed = static_cast<std::uint64_t>(ctx[0]) * cfg.ple_layer_multipliers[0];
        for (std::uint32_t j = 1; j < n; ++j) {
            mixed ^= static_cast<std::uint64_t>(ctx[j]) * cfg.ple_layer_multipliers[j];
        }
        const std::uint32_t base = (n - 2) * per_gram;
        for (std::uint32_t g = 0; g < per_gram; ++g) {
            const std::uint32_t h = base + g;
            rows.push_back(static_cast<std::uint32_t>(
                mixed % cfg.ple_head_vocab_sizes[h] + cfg.ple_head_offsets[h]));
        }
    }
    return rows;
}

// One PLE sublayer on one token: key/query gate, value broadcast, gated norm,
// dilated depthwise causal conv, and the residual into every HC stream.
void ple_sublayer(const Qwen4ExpWeights& w, std::uint32_t layer,
                  std::vector<float>& streams, std::span<const float> emb,
                  std::vector<float>& conv_hist, std::uint32_t hc, std::uint32_t d,
                  std::uint32_t n_heads, std::uint32_t embd, std::uint32_t ngram,
                  std::uint32_t conv_kern, float eps) {
    const std::string p = layer_prefix(layer);
    const auto key_w = w.read_f32(p + "ple_key.weight");
    const auto value_w = w.read_f32(p + "ple_value.weight");
    const auto norm_key = w.read_f32(p + "ple_norm_key.weight");
    const auto norm_query = w.read_f32(p + "ple_norm_query.weight");
    const auto norm_conv = w.read_f32(p + "ple_norm_conv.weight");
    const auto conv_w = w.read_f32(p + "ple_conv1d.weight");
    (void) n_heads;
    (void) embd;

    const std::uint32_t hc_dim = hc * d;
    // E is the flattened per-head gather: n_heads * embd_per_head values.
    const std::uint32_t ple_dim = static_cast<std::uint32_t>(emb.size());
    const auto key = grouped_rms_norm(matvec(key_w, hc_dim, ple_dim, emb), norm_key, hc, d, eps);
    const auto query = grouped_rms_norm(streams, norm_query, hc, d, eps);
    const auto value = matvec(value_w, d, ple_dim, emb);

    std::vector<float> gate(hc);
    for (std::uint32_t s = 0; s < hc; ++s) {
        double acc = 0.0;
        for (std::uint32_t i = 0; i < d; ++i) {
            acc += static_cast<double>(key[s * d + i]) * query[s * d + i];
        }
        const float sc = static_cast<float>(acc) / std::sqrt(static_cast<float>(d));
        const float mag = std::sqrt(std::max(std::abs(sc), 1e-6f));
        gate[s] = sigmoid((sc < 0.0f ? -1.0f : 1.0f) * mag);
    }
    std::vector<float> gated(hc_dim);
    for (std::uint32_t s = 0; s < hc; ++s) {
        for (std::uint32_t i = 0; i < d; ++i) gated[s * d + i] = value[i] * gate[s];
    }
    const auto normalized = grouped_rms_norm(gated, norm_conv, hc, d, eps);

    const std::uint32_t hist = (conv_kern - 1) * ngram;
    std::vector<float> conv_out(hc_dim);
    for (std::uint32_t i = 0; i < hc_dim; ++i) {
        float acc = 0.0f;
        for (std::uint32_t k = 0; k < conv_kern; ++k) {
            const std::uint32_t idx = k * ngram;
            const float val = (idx < hist) ? conv_hist[static_cast<std::size_t>(idx) * hc_dim + i]
                                           : normalized[i];
            acc += val * conv_w[static_cast<std::size_t>(i) * conv_kern + k];
        }
        conv_out[i] = silu(acc);
    }
    shift_conv_history(conv_hist, hist, hc_dim, normalized.data());

    for (std::uint32_t i = 0; i < hc_dim; ++i) streams[i] += gated[i] + conv_out[i];
}

} // namespace

void Qwen4ExpRunner::ForwardState::reset() {
    n_tokens = 0;
    tokens.clear();
    kv_pages = nullptr;
    page_table.clear();
    for (auto& k : k_cache) std::fill(k.begin(), k.end(), 0.0f);
    for (auto& v : v_cache) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& s : ssm) {
        std::fill(s.conv.begin(), s.conv.end(), 0.0f);
        std::fill(s.state.begin(), s.state.end(), 0.0f);
    }
    for (auto& c : ple_conv) std::fill(c.begin(), c.end(), 0.0f);
    last_streams.clear();
}

Qwen4ExpRunner::ForwardState Qwen4ExpRunner::create_forward_state(
    std::uint32_t max_tokens) const {
    const auto& cfg = config();
    ForwardState st;
    st.max_tokens = max_tokens;
    st.k_cache.resize(cfg.n_layers);
    st.v_cache.resize(cfg.n_layers);
    st.ssm.resize(cfg.n_layers);
    st.ple_conv.resize(cfg.n_layers);
    const std::uint32_t kv_dim = cfg.n_kv_heads * cfg.d_head;
    const std::uint32_t qkv_dim = (2 * cfg.ssm_group_count + cfg.ssm_time_step_rank) *
                                  cfg.ssm_state_size;
    // The last `nextn_predict_layers` blocks are the MTP head, not the trunk:
    // the forward never runs them, so they get no KV or recurrent state.
    const std::uint32_t n_trunk = cfg.trunk_layer_count();
    for (std::uint32_t l = 0; l < n_trunk; ++l) {
        if (cfg.is_full_attention(l)) {
            st.k_cache[l].assign(static_cast<std::size_t>(max_tokens) * kv_dim, 0.0f);
            st.v_cache[l].assign(static_cast<std::size_t>(max_tokens) * kv_dim, 0.0f);
        } else {
            st.ssm[l].conv.assign(static_cast<std::size_t>(cfg.ssm_conv_kernel - 1) * qkv_dim, 0.0f);
            st.ssm[l].state.assign(static_cast<std::size_t>(cfg.ssm_time_step_rank) *
                                       cfg.ssm_state_size * cfg.ssm_state_size,
                                   0.0f);
        }
        if (cfg.has_ple(l)) {
            const std::uint32_t hist = (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size;
            st.ple_conv[l].assign(static_cast<std::size_t>(hist) *
                                     cfg.hyper_connection_count * cfg.d_model,
                                 0.0f);
        }
    }
    return st;
}

const std::vector<std::uint8_t>& Qwen4ExpRunner::token_embd_raw() const {
    if (token_embd_raw_.empty()) token_embd_raw_ = weights_.read_raw("token_embd.weight");
    return token_embd_raw_;
}

void Qwen4ExpRunner::gather_ple_rows(std::span<const std::uint64_t> rows,
                                     std::uint32_t row_elems,
                                     std::vector<float>& out) const {
    const std::string name = "per_layer_token_embd.weight";
    const Qwen4ExpTensorRef* t = weights_.find(name);
    if (t == nullptr) {
        throw std::runtime_error("Qwen4ExpRunner: tensor not bound: " + name);
    }
    out.resize(rows.size() * row_elems);
    if (ple_cache_ == nullptr) {
        for (std::size_t r = 0; r < rows.size(); ++r) {
            const auto vals = weights_.read_rows(name, rows[r], 1);
            std::copy(vals.begin(), vals.end(),
                      out.begin() + static_cast<std::ptrdiff_t>(r * row_elems));
        }
        return;
    }

    const PleTableLayout& layout = ple_cache_->layout();
    const std::uint64_t total_rows = t->dims[1];
    const std::uint64_t row_bytes = t->byte_size / total_rows;
    if (layout.table_rows != total_rows || layout.row_bytes != row_bytes ||
        layout.rows_per_block == 0) {
        throw std::runtime_error(
            "Qwen4ExpRunner: the attached PLE cache does not match the "
            "per_layer_token_embd.weight geometry");
    }

    PleFetch fetch = ple_cache_->fetch(rows);
    fetch.wait();
    const auto& placements = fetch.placements();
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const std::uint64_t row = rows[r];
        const PleBlockPlacement* placement = nullptr;
        for (const auto& p : placements) {
            if (row >= p.first_row && row < p.first_row + layout.rows_per_block) {
                placement = &p;
                break;
            }
        }
        if (placement == nullptr) {
            throw std::runtime_error(
                "Qwen4ExpRunner: PLE cache fetch did not place the requested row");
        }
        const auto* src =
            static_cast<const std::uint8_t*>(ple_cache_->row_pointer(*placement, row));
        dequantize_to_f32(t->type, src,
                          out.data() + static_cast<std::ptrdiff_t>(r * row_elems),
                          row_elems);
    }
}

const std::vector<std::uint8_t>& Qwen4ExpRunner::output_raw() const {
    if (output_raw_.empty()) {
        const auto* t = weights_.find("output.weight");
        if (t == nullptr) throw std::runtime_error("Qwen4ExpRunner: output.weight is not bound");
        output_n_vocab_ = static_cast<std::uint32_t>(t->dims[1]);
        output_n_embd_ = static_cast<std::uint32_t>(t->dims[0]);
        output_raw_ = weights_.read_raw("output.weight");
    }
    return output_raw_;
}

std::vector<float> Qwen4ExpRunner::eval_logits_f32(std::span<const std::int32_t> tokens,
                                                   ForwardState& state,
                                                   std::uint32_t start_pos) const {
    const auto& cfg = config();
    const std::uint32_t hc = cfg.hyper_connection_count;
    const std::uint32_t d = cfg.d_model;
    const std::uint32_t T = static_cast<std::uint32_t>(tokens.size());
    if (T == 0) {
        throw std::invalid_argument("Qwen4ExpRunner::eval_logits_f32: empty tokens");
    }
    if (state.max_tokens == 0) {
        throw std::invalid_argument(
            "Qwen4ExpRunner::eval_logits_f32: state was not created by create_forward_state");
    }
    if (start_pos != state.n_tokens) {
        throw std::invalid_argument(
            "Qwen4ExpRunner::eval_logits_f32: start_pos " + std::to_string(start_pos) +
            " does not match the state's " + std::to_string(state.n_tokens) + " tokens");
    }
    if (start_pos + T > state.max_tokens) {
        throw std::invalid_argument(
            "Qwen4ExpRunner::eval_logits_f32: tokens exceed the state capacity");
    }

    const std::uint32_t n_trunk = cfg.trunk_layer_count();

    // Whole sequence up to the end of this chunk, for the PLE n-gram window.
    std::vector<std::int32_t> seq = state.tokens;
    seq.insert(seq.end(), tokens.begin(), tokens.end());

    // Per-token HC residual streams, initialized from the token embedding.
    std::vector<std::vector<float>> res(
        T, std::vector<float>(static_cast<std::size_t>(hc) * d, 0.0f));
    for (std::uint32_t t = 0; t < T; ++t) {
        const auto emb = weights_.read_rows("token_embd.weight",
                                            static_cast<std::uint64_t>(tokens[t]), 1);
        for (std::uint32_t s = 0; s < hc; ++s) {
            std::copy(emb.begin(), emb.end(), res[t].begin() + static_cast<std::size_t>(s) * d);
        }
    }

    // PLE gather is per token, shared by the one PLE layer.
    const auto table_rows = [&]() -> std::uint64_t {
        const auto* t = weights_.find("per_layer_token_embd.weight");
        return t ? t->dims[1] : 0;
    }();
    const std::uint32_t ple_heads = (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram;
    const std::uint32_t ple_embd = cfg.ple_embd_per_layer;
    std::vector<std::vector<float>> ple_emb(T);
    if (table_rows > 0 && ple_heads > 0) {
        for (std::uint32_t t = 0; t < T; ++t) {
            const auto rows = ple_rows_for(cfg, seq, start_pos + t);
            std::vector<std::uint64_t> rows64(ple_heads);
            for (std::uint32_t h = 0; h < ple_heads; ++h) {
                rows64[h] = std::min<std::uint64_t>(rows[h], table_rows - 1);
            }
            gather_ple_rows(rows64, ple_embd, ple_emb[t]);
        }
    }

    for (std::uint32_t l = 0; l < n_trunk; ++l) {
        const bool full = cfg.is_full_attention(l);
        const bool has_ple = cfg.has_ple(l);
        for (std::uint32_t t = 0; t < T; ++t) {
            const std::uint32_t pos = start_pos + t;
            if (has_ple) {
                ple_sublayer(weights_, l, res[t], ple_emb[t], state.ple_conv[l], hc, d,
                             ple_heads, ple_embd, cfg.ple_ngram_size, cfg.ple_conv_kernel,
                             cfg.rms_norm_eps);
            }
            HcMix am = hc_mix(weights_, l, "attn", res[t], hc, d,
                              cfg.hyper_connection_low_rank, cfg.rms_norm_eps);
            std::vector<float> block;
            if (full) {
                KvAccess kv;
                kv.kv_dim = cfg.n_kv_heads * cfg.d_head;
                if (state.kv_pages != nullptr) {
                    kv.k_q8 = state.kv_pages->k_data(l);
                    kv.v_q8 = state.kv_pages->v_data(l);
                    kv.page_table = state.page_table.data();
                    kv.page_tokens = state.kv_pages->page_tokens;
                } else {
                    kv.k = state.k_cache[l].data();
                    kv.v = state.v_cache[l].data();
                }
                block = full_attention_step(weights_, l, am.streams, pos, kv, state.kv_f16);
            } else {
                block = gated_delta_net(weights_, l, am.streams, state.ssm[l].conv,
                                        state.ssm[l].state);
            }
            hc_combine(am.coeff, block, hc, d, res[t]);

            HcMix fm = hc_mix(weights_, l, "ffn", res[t], hc, d,
                              cfg.hyper_connection_low_rank, cfg.rms_norm_eps);
            const auto ffn_out = moe_forward(weights_, l, fm.streams);
            hc_combine(fm.coeff, ffn_out, hc, d, res[t]);
        }
        // Per-layer hidden dump for parity localization, [tokens, hc*d_model]
        // F32 in token-major order, matching the Metal runner's F16 dump of the
        // same stream. Off unless M1INFER_STAGE_DUMP includes "hidden".
        StageProfiler& prof = StageProfiler::instance();
        if (prof.wants_dump("hidden")) {
            std::vector<float> flat(static_cast<std::size_t>(T) * hc * d);
            for (std::uint32_t t = 0; t < T; ++t) {
                std::copy(res[t].begin(), res[t].end(),
                          flat.begin() + static_cast<std::ptrdiff_t>(t) * hc * d);
            }
            prof.dump("hidden", stage_tag(T, start_pos, l), flat.data(), flat.size(),
                      /*src_is_f16=*/false);
        }
    }

    state.tokens = std::move(seq);
    state.n_tokens += T;
    state.last_streams = res.back();
    return logits_from_streams(state.last_streams);
}

std::vector<float> Qwen4ExpRunner::logits_from_streams(std::span<const float> streams) const {
    const auto& cfg = config();
    const std::uint32_t hc = cfg.hyper_connection_count;
    const std::uint32_t d = cfg.d_model;

    // Final Hyper-Connection mixer is the output norm; then the LM head.
    const auto head = hc_mix_impl(weights_, "output_hc_norm.weight", "output_hc_down.weight",
                                 "output_hc_up.weight", streams, hc, d,
                                 cfg.hyper_connection_low_rank, cfg.rms_norm_eps);

    const auto& raw = output_raw();
    if (output_n_vocab_ != cfg.vocab_size) {
        throw std::runtime_error("Qwen4ExpRunner: output.weight does not match the vocabulary");
    }
    const auto* out_t = weights_.find("output.weight");
    const std::uint64_t row_bytes = out_t->byte_size / output_n_vocab_;
    std::vector<float> logits(output_n_vocab_);
    constexpr std::uint32_t kChunk = 2048;
    std::vector<float> deq(static_cast<std::size_t>(kChunk) * output_n_embd_);
    for (std::uint32_t r0 = 0; r0 < output_n_vocab_; r0 += kChunk) {
        const std::uint32_t rn = std::min(kChunk, output_n_vocab_ - r0);
        dequantize_to_f32(out_t->type, raw.data() + r0 * row_bytes, deq.data(),
                          static_cast<std::uint64_t>(rn) * output_n_embd_);
        for (std::uint32_t r = 0; r < rn; ++r) {
            double acc = 0.0;
            const float* row = deq.data() + static_cast<std::size_t>(r) * output_n_embd_;
            for (std::uint32_t i = 0; i < output_n_embd_; ++i) {
                acc += static_cast<double>(row[i]) * head.streams[i];
            }
            logits[r0 + r] = static_cast<float>(acc);
        }
    }
    return logits;
}

std::vector<float> Qwen4ExpRunner::eval_logits_f32_warm(std::span<const std::int32_t> tokens,
                                                        ForwardState& state) const {
    if (state.n_tokens == 0) {
        throw std::invalid_argument(
            "Qwen4ExpRunner::eval_logits_f32_warm: the state holds no prefix to reuse");
    }
    return eval_logits_f32(tokens, state, state.n_tokens);
}

namespace {
constexpr std::uint32_t kQwen4WarmChunkTokens = 64;
} // namespace

Qwen4ExpWarmResult Qwen4ExpRunner::prefill_warm(
    std::span<const std::int32_t> tokens, Qwen4ExpPrefixPool& pool, ForwardState& state,
    const Qwen4ExpWarmOptions& opts) const {
    Qwen4ExpWarmResult result;
    if (tokens.empty()) return result;
    if (tokens.size() > state.max_tokens) {
        throw std::runtime_error(
            "Qwen4ExpRunner::prefill_warm: sequence exceeds ForwardState capacity");
    }

    auto& cache = pool.cache();
    double restore_ms = 0.0;
    result.restored_from_prefix_store =
        pool.try_restore_from_prefix_store(tokens, opts.branch_id, &restore_ms);
    result.prefix_restore_ms = restore_ms;

    const std::uint32_t total = static_cast<std::uint32_t>(tokens.size());

    // A 100% hit can resume exactly at the tip when the tip checkpoint carries
    // the last token's hidden state: the LM head reads it directly. Otherwise
    // fall back to re-evaluating the final token so a hidden state exists.
    auto match = cache.lookup(tokens);
    const bool full_hit =
        match.cache_n == total && total > 0 && match.checkpoint != nullptr &&
        checkpoint_has_hidden_streams(*match.checkpoint);
    if (match.cache_n == total && total > 0 && !full_hit) {
        match = cache.lookup(tokens.first(tokens.size() - 1));
    }
    const std::uint32_t cache_n = match.cache_n;
    result.cache_n = cache_n;

    if (full_hit) {
        if (opts.should_abort && opts.should_abort()) {
            result.aborted = true;
            result.prompt_n = 0;
            return result;
        }
        state.reset();
        state.kv_pages = &pool.kv_pages();
        state.page_table = match.page_table;
        pool.restore_checkpoint(state, *match.checkpoint);
        state.n_tokens = cache_n;
        state.tokens.assign(tokens.begin(), tokens.end());
        result.prompt_n = 0;
        result.logits = logits_from_streams(state.last_streams);
        return result;
    }

    // A long prompt may need more KV Pages than the pool started with: grow it
    // (within the Memory Ledger) instead of rejecting the warm turn.
    if (pool.kv_pages().page_tokens > 0) {
        const std::uint32_t needed_pages =
            (total + pool.kv_pages().page_tokens - 1u) / pool.kv_pages().page_tokens;
        // Existing branches keep their pages; the new plan shares some and
        // allocates the rest, so reserve both.
        pool.ensure_capacity(cache.stats().active_physical_pages + needed_pages);
    }

    auto plan = cache.begin_branch_write(tokens, match);
    if (plan.page_table.size() > pool.max_pool_pages()) {
        cache.abort_branch_write(plan.pin_handle, {}, plan, opts.branch_id, std::nullopt);
        throw std::runtime_error(
            "Qwen4ExpRunner::prefill_warm: page table exceeds the KV page pool");
    }

    state.reset();
    state.kv_pages = &pool.kv_pages();
    state.page_table = plan.page_table;
    if (match.checkpoint != nullptr) {
        if (match.checkpoint->token_pos != cache_n) {
            cache.abort_branch_write(plan.pin_handle, {}, plan, opts.branch_id, std::nullopt);
            throw std::runtime_error(
                "Qwen4ExpRunner::prefill_warm: checkpoint does not match cache_n");
        }
        pool.restore_checkpoint(state, *match.checkpoint);
    }
    state.n_tokens = cache_n;
    state.tokens.assign(tokens.begin(), tokens.begin() + cache_n);

    std::vector<PrefixCheckpointData> captured;
    const std::uint32_t periodic = cache.config().periodic_checkpoint_interval;
    std::uint32_t pos = cache_n;

    while (pos < total) {
        if (opts.should_abort && opts.should_abort()) {
            const std::uint32_t last_cp_pos =
                captured.empty() ? cache_n : captured.back().token_pos;
            std::vector<PrefixCheckpointData> commit_cps = captured;
            if (pos - last_cp_pos >= cache.config().abort_checkpoint_min_new_tokens) {
                commit_cps.push_back(pool.capture_checkpoint(
                    state, CheckpointKind::AbortBoundary, pos, opts.branch_id));
            }
            result.checkpoints_captured = static_cast<std::uint32_t>(commit_cps.size());
            result.prompt_n = pos - cache_n;
            result.aborted = true;
            if (pos > cache_n) {
                cache.commit_branch_write(plan.pin_handle, tokens.first(pos), plan,
                                          opts.branch_id, std::move(commit_cps));
            } else {
                cache.abort_branch_write(plan.pin_handle, tokens.first(pos), plan,
                                         opts.branch_id, std::nullopt);
            }
            return result;
        }

        const std::uint32_t chunk = opts.chunk_tokens > 0 ? opts.chunk_tokens
                                                          : kQwen4WarmChunkTokens;
        std::uint32_t next_stop = std::min(total, pos + chunk);
        if (opts.system_prefix_len > pos && opts.system_prefix_len < next_stop) {
            next_stop = opts.system_prefix_len;
        }
        if (periodic > 0) {
            const std::uint32_t next_periodic = ((pos / periodic) + 1u) * periodic;
            if (next_periodic > pos && next_periodic < next_stop) next_stop = next_periodic;
        }

        result.logits = eval_logits_f32(tokens.subspan(pos, next_stop - pos), state, pos);
        pos = next_stop;

        if (opts.system_prefix_len > 0 && pos == opts.system_prefix_len && pos > cache_n) {
            captured.push_back(pool.capture_checkpoint(
                state, CheckpointKind::SystemBoundary, pos, opts.branch_id));
        } else if (periodic > 0 && (pos % periodic) == 0 && pos < total) {
            captured.push_back(pool.capture_checkpoint(
                state, CheckpointKind::Periodic, pos, opts.branch_id));
        }
    }

    if (opts.capture_turn_tip && total > cache_n) {
        captured.push_back(
            pool.capture_checkpoint(state, CheckpointKind::TurnTip, total, opts.branch_id));
    }
    result.prompt_n = total - cache_n;
    result.checkpoints_captured = static_cast<std::uint32_t>(captured.size());
    cache.commit_branch_write(plan.pin_handle, tokens, plan, opts.branch_id,
                              std::move(captured));
    return result;
}

std::vector<float> Qwen4ExpRunner::eval_logits_f32_warm(
    std::span<const std::int32_t> tokens, Qwen4ExpPrefixPool& pool, ForwardState& state,
    const Qwen4ExpWarmOptions& opts, Qwen4ExpWarmResult* out_result) const {
    Qwen4ExpWarmResult res = prefill_warm(tokens, pool, state, opts);
    if (out_result != nullptr) *out_result = res;
    if (res.aborted) return {};
    return std::move(res.logits);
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

float ref_silu(float x) { return x * (1.0f / (1.0f + std::exp(-x))); }
float ref_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float ref_softplus(float x) { return std::log(1.0f + std::exp(x)); }

struct RefHc {
    std::vector<float> streams; // mixed [d]
    std::vector<float> coeff;   // [hc]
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

    std::vector<float> xn(h);
    for (std::uint32_t s = 0; s < hc; ++s) {
        float ss = 0.0f;
        for (std::uint32_t i = 0; i < d; ++i) ss += x[s * d + i] * x[s * d + i];
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(d) + eps);
        for (std::uint32_t i = 0; i < d; ++i) xn[s * d + i] = x[s * d + i] * inv * norm[s * d + i];
    }
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const auto li = ref_matvec(down_w, down_out, h, xn);
    std::vector<float> lo(low_rank);
    for (std::uint32_t i = 0; i < low_rank; ++i) lo[i] = ref_silu(li[i] * inv_hc);
    const auto gate = ref_matvec(up_w, h, low_rank, lo);

    RefHc out;
    out.streams.assign(d, 0.0f);
    for (std::uint32_t s = 0; s < hc; ++s) {
        for (std::uint32_t i = 0; i < d; ++i) {
            out.streams[i] += xn[s * d + i] * ref_sigmoid(gate[s * d + i]) * inv_hc;
        }
    }
    out.coeff.resize(hc);
    for (std::uint32_t s = 0; s < hc; ++s) {
        const float inj = (down_out > low_rank) ? li[low_rank + s] * inv_hc : 0.0f;
        out.coeff[s] = 2.0f * ref_sigmoid(inj);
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
    const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
    std::vector<float> o(inner);
    std::vector<float> S(static_cast<std::size_t>(dh) * dh);
    for (std::uint32_t hv = 0; hv < nvh; ++hv) {
        const std::uint32_t hk = hv % nkh;
        float qq = 0.0f, kk = 0.0f;
        for (std::uint32_t i = 0; i < dh; ++i) {
            const float q = cv[hk * dh + i];
            const float k = cv[nkh * dh + hk * dh + i];
            qq += q * q;
            kk += k * k;
        }
        const float qs = 1.0f / std::sqrt(qq + 1e-12f);
        const float ks = 1.0f / std::sqrt(kk + 1e-12f);
        std::vector<float> qn(dh), kn(dh);
        for (std::uint32_t i = 0; i < dh; ++i) {
            qn[i] = cv[hk * dh + i] * qs;
            kn[i] = cv[nkh * dh + hk * dh + i] * ks;
        }
        const float beta = ref_sigmoid(ba[hv]);
        const float dt = ref_softplus(ba[nvh + hv] + dtb[hv]);
        (void) std::exp(dt * a[hv]); // zero state: decay does not change this token

        // One delta-rule step from the zero state, output over the value dim.
        std::fill(S.begin(), S.end(), 0.0f);
        std::vector<float> delta(dh);
        for (std::uint32_t j = 0; j < dh; ++j) {
            float sk = 0.0f;
            for (std::uint32_t i = 0; i < dh; ++i) sk += S[i * dh + j] * kn[i];
            delta[j] = beta * (cv[2 * nkh * dh + hv * dh + j] - sk);
            for (std::uint32_t i = 0; i < dh; ++i) S[i * dh + j] += kn[i] * delta[j];
        }
        float ss = 0.0f;
        std::vector<float> head(dh, 0.0f);
        for (std::uint32_t j = 0; j < dh; ++j) {
            for (std::uint32_t i = 0; i < dh; ++i) head[j] += S[i * dh + j] * qn[i];
            head[j] *= scale;
            ss += head[j] * head[j];
        }
        const float inv = 1.0f / std::sqrt(ss / dh + cfg.rms_norm_eps);
        for (std::uint32_t i = 0; i < dh; ++i) {
            const float z = qkv_gate[qkv_dim + hv * dh + i];
            o[hv * dh + i] = head[i] * inv * nw[i] * ref_sigmoid(z);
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
    const auto aout = ref_gdn(w, layer, ahc.streams);
    std::vector<float> mid(streams.begin(), streams.end());
    for (std::uint32_t s = 0; s < hc; ++s) {
        for (std::uint32_t i = 0; i < d; ++i) mid[s * d + i] += aout[i] * ahc.coeff[s];
    }
    const auto fhc = ref_hc(w, layer, "ffn", mid, hc, d,
                            cfg.hyper_connection_low_rank, cfg.rms_norm_eps);
    const auto fout = ref_moe(w, layer, fhc.streams);
    std::vector<float> out = mid;
    for (std::uint32_t s = 0; s < hc; ++s) {
        for (std::uint32_t i = 0; i < d; ++i) out[s * d + i] += fout[i] * fhc.coeff[s];
    }
    return out;
}

} // namespace m1infer::core
