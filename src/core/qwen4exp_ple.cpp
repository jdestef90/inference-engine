#include <m1infer/core/qwen4exp_ple.hpp>

#include <limits>
#include <stdexcept>

namespace m1infer::core {

std::uint64_t ple_table_rows(const Qwen4ExpConfig& cfg, const weights::GgufFile& gguf) {
    if (const auto* table = gguf.find_tensor("per_layer_token_embd.weight")) {
        if (table->n_dims >= 2) {
            return table->dims[1];
        }
    }
    return cfg.ple_table_rows();
}

std::uint64_t ple_table_rows(const Qwen4ExpConfig& cfg, const weights::WeightPack& pack) {
    if (const auto* table = pack.find_ple("per_layer_token_embd.weight")) {
        if (table->n_dims >= 2) {
            return table->dims[1];
        }
    }
    if (const auto* table = pack.find_dense_tensor("per_layer_token_embd.weight")) {
        if (table->n_dims >= 2) {
            return table->dims[1];
        }
    }
    return cfg.ple_table_rows();
}

metal::PleConfig ple_config(const Qwen4ExpConfig& cfg, std::uint64_t table_rows) {
    if (table_rows > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("ple_config: PLE table row count exceeds u32");
    }
    metal::PleConfig c;
    c.n_heads = static_cast<std::uint32_t>(cfg.ple_head_offsets.size());
    c.heads_per_ngram = cfg.ple_heads_per_ngram;
    c.ngram_size = cfg.ple_ngram_size;
    c.embd_per_head = cfg.ple_embd_per_layer;
    c.n_streams = cfg.hyper_connection_count;
    c.conv_kernel = cfg.ple_conv_kernel;
    c.eos_token_id = cfg.ple_eos_token_id;
    c.table_rows = static_cast<std::uint32_t>(table_rows);
    c.norm_eps = cfg.rms_norm_eps;

    // Every head range must fit inside the real table; the kernel clamps as a
    // second line of defence but a bad range is a loader error.
    for (std::size_t h = 0; h < cfg.ple_head_offsets.size(); ++h) {
        if (cfg.ple_head_offsets[h] + cfg.ple_head_vocab_sizes[h] > table_rows) {
            throw std::runtime_error(
                "ple_config: PLE head range exceeds the table row count");
        }
    }
    return c;
}

} // namespace m1infer::core
