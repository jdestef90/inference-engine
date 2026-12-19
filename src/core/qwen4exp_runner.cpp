#include <m1infer/core/qwen4exp_runner.hpp>

#include <algorithm>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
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

} // namespace m1infer::core
