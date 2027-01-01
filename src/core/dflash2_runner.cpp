#include <m1infer/core/dflash2_runner.hpp>
#include <m1infer/core/quant_utils.hpp>

#ifdef M1INFER_EMBEDDED_SHADER_HEADER
#include M1INFER_EMBEDDED_SHADER_HEADER
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include <string>
#include <vector>

namespace m1infer::core {

namespace {

inline std::size_t align_up(std::size_t val, std::size_t alignment) {
    return (val + alignment - 1u) / alignment * alignment;
}

inline float f16_to_f32(std::uint16_t bits) {
    _Float16 h;
    std::memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
}

inline std::uint16_t f32_to_f16(float v) {
    _Float16 h = static_cast<_Float16>(v);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

inline float bf16_to_f32(std::uint16_t bits) {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

std::vector<std::uint8_t> quantize_f32_to_q4_0(std::span<const float> src) {
    if (src.size() % 32u != 0u) {
        throw std::invalid_argument("quantize_f32_to_q4_0: element count must be divisible by 32");
    }
    const std::size_t n_blocks = src.size() / 32u;
    std::vector<std::uint8_t> out(n_blocks * 18u, 0u);
    for (std::size_t b = 0; b < n_blocks; ++b) {
        const float* blk = src.data() + b * 32u;
        float max_signed = blk[0];
        float max_abs = std::fabs(blk[0]);
        for (std::size_t i = 1; i < 32u; ++i) {
            const float a = std::fabs(blk[i]);
            if (a > max_abs) {
                max_abs = a;
                max_signed = blk[i];
            }
        }
        const float d_f32 = max_signed / -8.0f;
        const std::uint16_t d_f16 = f32_to_f16(d_f32);
        const float d = f16_to_f32(d_f16);
        const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
        std::uint8_t* dst = out.data() + b * 18u;
        std::memcpy(dst, &d_f16, sizeof(d_f16));
        for (std::size_t i = 0; i < 16u; ++i) {
            int q0 = static_cast<int>(std::floor(blk[i] * inv_d + 8.5f));
            int q1 = static_cast<int>(std::floor(blk[i + 16u] * inv_d + 8.5f));
            q0 = std::clamp(q0, 0, 15);
            q1 = std::clamp(q1, 0, 15);
            dst[2u + i] = static_cast<std::uint8_t>(q0 | (q1 << 4u));
        }
    }
    return out;
}

std::vector<float> decode_tensor_to_f32(const std::uint8_t* data,
                                        weights::GgmlType type,
                                        std::size_t n_elem) {
    std::vector<float> out(n_elem);
    if (type == weights::GgmlType::F32) {
        std::memcpy(out.data(), data, n_elem * sizeof(float));
    } else if (type == weights::GgmlType::F16) {
        const auto* p = reinterpret_cast<const std::uint16_t*>(data);
        for (std::size_t i = 0; i < n_elem; ++i) {
            out[i] = f16_to_f32(p[i]);
        }
    } else if (type == weights::GgmlType::BF16) {
        const auto* p = reinterpret_cast<const std::uint16_t*>(data);
        for (std::size_t i = 0; i < n_elem; ++i) {
            out[i] = bf16_to_f32(p[i]);
        }
    } else {
        throw std::runtime_error(std::string("DFlash2Runner: unsupported float decode type ") +
                                 std::string(weights::to_string(type)));
    }
    return out;
}

std::vector<std::uint16_t> decode_tensor_to_f16(const std::uint8_t* data,
                                                weights::GgmlType type,
                                                std::size_t n_elem) {
    std::vector<std::uint16_t> out(n_elem);
    if (type == weights::GgmlType::F16) {
        std::memcpy(out.data(), data, n_elem * sizeof(std::uint16_t));
    } else if (type == weights::GgmlType::BF16) {
        const auto* p = reinterpret_cast<const std::uint16_t*>(data);
        for (std::size_t i = 0; i < n_elem; ++i) {
            out[i] = f32_to_f16(bf16_to_f32(p[i]));
        }
    } else if (type == weights::GgmlType::F32) {
        const auto* p = reinterpret_cast<const float*>(data);
        for (std::size_t i = 0; i < n_elem; ++i) {
            out[i] = f32_to_f16(p[i]);
        }
    } else {
        throw std::runtime_error(std::string("DFlash2Runner: unsupported f16 convert type ") +
                                 std::string(weights::to_string(type)));
    }
    return out;
}

const weights::TensorDescriptor* find_first_tensor(const weights::WeightPack& pack,
                                                   std::initializer_list<std::string> names) {
    for (const auto& name : names) {
        if (const auto* t = pack.find_dense_tensor(name)) {
            return t;
        }
    }
    return nullptr;
}

inline std::size_t tensor_elem_count(const weights::TensorDescriptor& desc) {
    std::size_t n = 1u;
    for (std::uint32_t i = 0; i < desc.n_dims; ++i) {
        n *= static_cast<std::size_t>(desc.dims[i]);
    }
    return n;
}

std::vector<std::uint8_t> read_dense_tensor_bytes(const weights::WeightPack& pack,
                                                  const weights::TensorDescriptor& desc) {
    std::ifstream f(pack.shard_path(desc.shard), std::ios::binary);
    if (!f) {
        throw std::runtime_error("DFlash2Runner: cannot open weight pack file");
    }
    f.seekg(static_cast<std::streamoff>(desc.file_offset));
    std::vector<std::uint8_t> buf(desc.byte_size);
    if (!f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(desc.byte_size))) {
        throw std::runtime_error("DFlash2Runner: short read for tensor " + desc.name);
    }
    return buf;
}

void validate_target_views(const SharedTargetViews& target_views, const DFlash2Config& cfg) {
    if (!target_views.valid()) {
        throw std::invalid_argument("DFlash2Runner: invalid SharedTargetViews");
    }
    if (target_views.vocab_size != cfg.vocab_size) {
        throw std::invalid_argument(
            "DFlash2Runner: vocab_size mismatch between drafter checkpoint (" +
            std::to_string(cfg.vocab_size) + ") and target model (" +
            std::to_string(target_views.vocab_size) + ")");
    }
    if (target_views.d_model != cfg.d_model) {
        throw std::invalid_argument(
            "DFlash2Runner: d_model mismatch between drafter checkpoint (" +
            std::to_string(cfg.d_model) + ") and target model (" +
            std::to_string(target_views.d_model) + ")");
    }
}

void validate_selector_shape(const weights::TensorDescriptor& desc,
                             std::string_view label,
                             std::uint64_t expect_ne0,
                             std::uint64_t expect_ne1) {
    if (desc.n_dims != 2u || desc.dims[0] != expect_ne0 || desc.dims[1] != expect_ne1) {
        const std::string actual =
            desc.n_dims >= 2u
                ? ("[" + std::to_string(desc.dims[0]) + ", " + std::to_string(desc.dims[1]) + "]")
                : (std::to_string(desc.n_dims) + "D");
        throw std::invalid_argument(
            "DFlash2Runner: selector " + std::string(label) + " shape mismatch (got " + actual +
            ", expected GGML [" + std::to_string(expect_ne0) + ", " + std::to_string(expect_ne1) +
            "])");
    }
}

} // namespace

// ---------------------------------------------------------------------------
// DFlash2Config
// ---------------------------------------------------------------------------

DFlash2Config DFlash2Config::from_weight_pack(const weights::WeightPack& pack) {
    const std::string& arch = pack.architecture();
    if (!arch.empty() && !is_dflash2_architecture(arch)) {
        throw std::invalid_argument(
            "DFlash2Config::from_weight_pack: expected architecture 'dflash' or 'dflash2', got '" +
            arch + "'");
    }

    auto get_u32_any = [&](std::initializer_list<std::string_view> keys, std::uint32_t& out) {
        for (const auto k : keys) {
            if (pack.has_kv(k)) {
                out = pack.get_u32(k);
                return true;
            }
        }
        return false;
    };
    auto get_f32_any = [&](std::initializer_list<std::string_view> keys, float& out) {
        for (const auto k : keys) {
            if (pack.has_kv(k)) {
                out = pack.get_f32(k);
                return true;
            }
        }
        return false;
    };

    DFlash2Config cfg;
    get_u32_any({"dflash2.block_size", "dflash.block_size"}, cfg.block_size);
    get_u32_any({"dflash2.mask_token_id", "dflash.mask_token_id", "tokenizer.ggml.mask_token_id"},
                cfg.mask_token_id);
    get_u32_any({"dflash2.conv_kernel_size", "dflash.conv_kernel_size"}, cfg.conv_kernel_size);
    get_u32_any({"dflash2.selector_top_k", "dflash.selector_top_k"}, cfg.selector_top_k);
    get_u32_any({"dflash2.selector_rank", "dflash.selector_rank"}, cfg.selector_rank);
    get_u32_any({"dflash2.block_count", "dflash.block_count"}, cfg.n_layers);
    get_u32_any({"dflash2.embedding_length", "dflash.embedding_length"}, cfg.d_model);
    get_u32_any({"dflash2.attention.head_count", "dflash.attention.head_count"}, cfg.n_q_heads);
    get_u32_any({"dflash2.attention.head_count_kv", "dflash.attention.head_count_kv"}, cfg.n_kv_heads);
    if (!get_u32_any({"dflash2.attention.key_length", "dflash.attention.key_length"}, cfg.head_dim) &&
        cfg.n_q_heads > 0u) {
        cfg.head_dim = cfg.d_model / cfg.n_q_heads;
    }
    get_u32_any({"dflash2.feed_forward_length", "dflash.feed_forward_length"}, cfg.d_ff);

    // Conv groups: accept explicit group count (`dflash2.conv_groups`) or
    // per-group channel width (`dflash.conv_group_size`, used by Gemma-4 DFlash 2 GGUF).
    const bool has_conv_groups = get_u32_any({"dflash2.conv_groups", "dflash.conv_groups"}, cfg.conv_groups);
    std::uint32_t conv_gs = 0u;
    if (get_u32_any({"dflash.conv_group_size", "dflash2.conv_group_size"}, conv_gs)) {
        if (conv_gs == 0u || (cfg.d_model % conv_gs) != 0u) {
            throw std::invalid_argument(
                "DFlash2Config::from_weight_pack: dflash.conv_group_size (" +
                std::to_string(conv_gs) + ") must be > 0 and divide d_model (" +
                std::to_string(cfg.d_model) + ")");
        }
        cfg.conv_group_size = conv_gs;
        if (!has_conv_groups) {
            cfg.conv_groups = cfg.d_model / conv_gs;
        }
    }

    // Vocab size: explicit KV -> tokenizer token array length -> selector codebook dims[1].
    if (!get_u32_any({"dflash2.vocab_size", "dflash.vocab_size"}, cfg.vocab_size)) {
        if (const auto* tok_kv = pack.find_kv("tokenizer.ggml.tokens")) {
            if (const auto* toks = std::get_if<std::vector<std::string>>(&tok_kv->data);
                toks != nullptr && !toks->empty()) {
                cfg.vocab_size = static_cast<std::uint32_t>(toks->size());
            }
        } else if (const auto* pred = find_first_tensor(
                       pack, {"selector_predecessor.weight", "candidate_selector.predecessor_codebook"})) {
            if (pred->n_dims >= 2u && pred->dims[1] > 0u) {
                cfg.vocab_size = static_cast<std::uint32_t>(pred->dims[1]);
            }
        }
    }

    std::uint32_t swa = 0u;
    if (get_u32_any({"dflash2.sliding_window", "dflash.attention.sliding_window"}, swa)) {
        cfg.swa_window = std::max(256u, swa);
    }
    if (const auto* swp_kv = pack.find_kv("dflash.attention.sliding_window_pattern")) {
        if (const auto* flags = std::get_if<std::vector<std::uint8_t>>(&swp_kv->data)) {
            cfg.sliding_window_pattern.clear();
            cfg.sliding_window_pattern.reserve(flags->size());
            for (const auto f : *flags) {
                cfg.sliding_window_pattern.push_back(f != 0u);
            }
        }
    }
    get_f32_any({"dflash2.attention.layer_norm_rms_epsilon", "dflash.attention.layer_norm_rms_epsilon"},
                cfg.rms_norm_eps);
    get_f32_any({"dflash2.rope.freq_base", "dflash.rope.freq_base"}, cfg.rope_freq_base);
    get_f32_any({"dflash.embedding_scale", "dflash2.embedding_scale"}, cfg.embedding_scale);
    get_f32_any({"dflash.final_logit_softcapping", "dflash2.final_logit_softcapping"},
                cfg.final_logit_softcapping);

    std::uint32_t causal_u32 = cfg.is_causal ? 1u : 0u;
    if (get_u32_any({"dflash2.is_causal", "dflash.is_causal"}, causal_u32)) {
        cfg.is_causal = causal_u32 != 0u;
    }
    if (pack.has_kv("dflash2.quantization")) {
        cfg.quantization = pack.get_string("dflash2.quantization");
    } else if (pack.has_kv("dflash.quantization")) {
        cfg.quantization = pack.get_string("dflash.quantization");
    }
    for (const std::string_view key : {"dflash2.target_layer_ids", "dflash.target_layers"}) {
        if (const auto* kv = pack.find_kv(key)) {
            cfg.target_layer_ids.clear();
            if (const auto* u32s = std::get_if<std::vector<std::uint32_t>>(&kv->data)) {
                cfg.target_layer_ids = *u32s;
            } else if (const auto* i32s = std::get_if<std::vector<std::int32_t>>(&kv->data)) {
                for (const auto v : *i32s) {
                    cfg.target_layer_ids.push_back(static_cast<std::uint32_t>(v));
                }
            }
            break;
        }
    }
    return cfg;
}

// ---------------------------------------------------------------------------
// Independent CPU reference helpers
// ---------------------------------------------------------------------------

std::vector<float> dflash2_fc_and_norm_cpu(
    std::span<const float> taps,
    std::span<const float> fc_weight,
    std::span<const float> fc_norm,
    std::uint32_t num_taps,
    std::uint32_t M,
    std::uint32_t d_model,
    float eps) {
    const std::uint32_t in_dim = num_taps * d_model;
    std::vector<float> out(static_cast<std::size_t>(M) * d_model, 0.0f);
    std::vector<float> row(d_model, 0.0f);

    for (std::uint32_t m = 0; m < M; ++m) {
        // Projection: row = W * concat_taps[m]
        double sum_sq = 0.0;
        for (std::uint32_t o = 0; o < d_model; ++o) {
            double acc = 0.0;
            const std::size_t w_row = static_cast<std::size_t>(o) * in_dim;
            for (std::uint32_t t = 0; t < num_taps; ++t) {
                const std::size_t tap_base = (static_cast<std::size_t>(t) * M + m) * d_model;
                const std::size_t col_base = static_cast<std::size_t>(t) * d_model;
                for (std::uint32_t d = 0; d < d_model; ++d) {
                    acc += static_cast<double>(fc_weight[w_row + col_base + d]) *
                           static_cast<double>(taps[tap_base + d]);
                }
            }
            const float val = static_cast<float>(acc);
            row[o] = val;
            sum_sq += static_cast<double>(val) * static_cast<double>(val);
        }
        const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq / d_model) + eps);
        const std::size_t out_base = static_cast<std::size_t>(m) * d_model;
        for (std::uint32_t o = 0; o < d_model; ++o) {
            out[out_base + o] = row[o] * inv_rms * fc_norm[o];
        }
    }
    return out;
}

std::vector<float> dflash2_dynamic_causal_conv2_cpu(
    std::span<const float> x,
    std::span<const float> base_w,
    std::span<const float> mod_delta,
    std::uint32_t M,
    std::uint32_t dim,
    std::uint32_t groups) {
    if (groups == 0 || dim % groups != 0) {
        throw std::invalid_argument("dflash2_dynamic_causal_conv2_cpu: dim must be divisible by groups");
    }
    const std::uint32_t group_size = dim / groups;
    std::vector<float> out(static_cast<std::size_t>(M) * dim, 0.0f);
    for (std::uint32_t m = 0; m < M; ++m) {
        for (std::uint32_t d = 0; d < dim; ++d) {
            const std::uint32_t g = d / group_size;
            const std::size_t base_idx = static_cast<std::size_t>(g) * 2u;
            const std::size_t mod_idx = (static_cast<std::size_t>(m) * groups + g) * 2u;
            const float k0 = base_w[base_idx + 0u] + mod_delta[mod_idx + 0u];
            const float k1 = base_w[base_idx + 1u] + mod_delta[mod_idx + 1u];
            const float x_curr = x[static_cast<std::size_t>(m) * dim + d];
            const float x_prev = (m > 0u) ? x[static_cast<std::size_t>(m - 1u) * dim + d] : 0.0f;
            out[static_cast<std::size_t>(m) * dim + d] = k0 * x_curr + k1 * x_prev;
        }
    }
    return out;
}

DFlash2SelectorResult dflash2_select_path_cpu(
    std::int32_t anchor_token,
    std::span<const metal::TopKCandidate> candidates,
    std::uint32_t K,
    std::uint32_t top_k,
    std::uint32_t rank,
    std::span<const float> selector_a,
    std::span<const float> selector_b,
    std::span<const float> ctx_gates,
    std::uint32_t vocab_size) {
    DFlash2SelectorResult res;
    res.tokens.resize(K);
    res.unary_logits.resize(K);
    res.transition_scores.resize(K);

    const bool has_pairwise = (rank > 0u &&
                               !selector_a.empty() &&
                               !selector_b.empty() &&
                               selector_a.size() >= static_cast<std::size_t>(vocab_size) * rank &&
                               selector_b.size() >= static_cast<std::size_t>(vocab_size) * rank);
    const bool has_gate = (ctx_gates.size() >= static_cast<std::size_t>(K) * rank);

    std::uint32_t prev_id = static_cast<std::uint32_t>(std::max<std::int32_t>(0, anchor_token));
    std::vector<float> gated_a(has_pairwise ? rank : 0u);

    for (std::uint32_t slot = 0; slot < K; ++slot) {
        const metal::TopKCandidate* slot_cands = candidates.data() + static_cast<std::size_t>(slot) * top_k;
        if (!has_pairwise || prev_id >= vocab_size) {
            res.tokens[slot] = static_cast<std::int32_t>(slot_cands[0].token_id);
            res.unary_logits[slot] = slot_cands[0].logit;
            res.transition_scores[slot] = slot_cands[0].logit;
            prev_id = slot_cands[0].token_id;
            continue;
        }

        const float* a_row = selector_a.data() + static_cast<std::size_t>(prev_id) * rank;
        if (has_gate) {
            const float* g_row = ctx_gates.data() + static_cast<std::size_t>(slot) * rank;
            for (std::uint32_t r = 0; r < rank; ++r) {
                gated_a[r] = a_row[r] * g_row[r];
            }
        } else {
            std::memcpy(gated_a.data(), a_row, rank * sizeof(float));
        }

        float best_score = -std::numeric_limits<float>::infinity();
        std::uint32_t best_idx = 0u;
        for (std::uint32_t c = 0; c < top_k; ++c) {
            const std::uint32_t cid = slot_cands[c].token_id;
            float trans = 0.0f;
            if (cid < vocab_size) {
                const float* b_row = selector_b.data() + static_cast<std::size_t>(cid) * rank;
                for (std::uint32_t r = 0; r < rank; ++r) {
                    trans += gated_a[r] * b_row[r];
                }
            }
            const float total = slot_cands[c].logit + trans;
            if (total > best_score ||
                (total == best_score && cid < slot_cands[best_idx].token_id)) {
                best_score = total;
                best_idx = c;
            }
        }

        res.tokens[slot] = static_cast<std::int32_t>(slot_cands[best_idx].token_id);
        res.unary_logits[slot] = slot_cands[best_idx].logit;
        res.transition_scores[slot] = best_score;
        prev_id = slot_cands[best_idx].token_id;
    }

    return res;
}

// ---------------------------------------------------------------------------
// DFlash2Runner
// ---------------------------------------------------------------------------

void DFlash2Runner::init_runtime(const DFlash2RunnerOptions& opts) {
    if (opts.shared_shader_runtime != nullptr) {
        runtime_ = opts.shared_shader_runtime;
    } else {
        metal::ShaderLibraryOptions s_opts;
        s_opts.shader_dir = opts.shader_dir;
        s_opts.no_shader_cache = opts.no_shader_cache;
#ifdef M1INFER_EMBEDDED_SHADER_HEADER
        if (s_opts.shader_dir.empty()) {
            s_opts.embedded_shaders = m1infer::metal::shaders::kEmbeddedShaders;
            s_opts.embedded_fingerprint = m1infer::metal::shaders::kShaderFingerprint;
        }
#endif
        owned_runtime_ = std::make_unique<metal::ShaderRuntime>(device_.handle(), s_opts);
        runtime_ = owned_runtime_.get();
    }
    dense_ = std::make_unique<metal::DenseKernels>(device_.handle(), *runtime_);
    df_kernels_ = std::make_unique<metal::DFlash2Kernels>(device_.handle(), *runtime_);
}

void DFlash2Runner::release_resources() noexcept {
    scratch_buf_.release();
    kv_ring_buf_.release();
    weights_buf_.release();
    selector_a_.clear();
    selector_a_.shrink_to_fit();
    selector_b_.clear();
    selector_b_.shrink_to_fit();
    selector_h_.clear();
    selector_h_.shrink_to_fit();
    if (ledger_) {
        if (scratch_reserved_ > 0u) {
            ledger_->release(scratch_reserved_, LedgerCategory::Scratch);
            scratch_reserved_ = 0u;
        }
        if (kv_reserved_ > 0u) {
            ledger_->release(kv_reserved_, LedgerCategory::PrefixState);
            kv_reserved_ = 0u;
        }
        if (weights_reserved_ > 0u) {
            ledger_->release(weights_reserved_, LedgerCategory::Weights);
            weights_reserved_ = 0u;
        }
        if (selector_reserved_ > 0u) {
            ledger_->release(selector_reserved_, LedgerCategory::Weights);
            selector_reserved_ = 0u;
        }
    }
}

void DFlash2Runner::allocate_kv_and_scratch() {
    kv_ring_.capacity = cfg_.swa_window;
    kv_ring_.reset();

    try {
        // 1. SWA KV ring buffer (LedgerCategory::PrefixState).
        const std::size_t per_layer_kv = static_cast<std::size_t>(cfg_.swa_window) *
                                         cfg_.kv_dim() * sizeof(std::uint16_t);
        const std::size_t total_kv = static_cast<std::size_t>(cfg_.n_layers) * 2u * per_layer_kv;
        if (ledger_) {
            kv_reserved_ = ledger_->reserve(total_kv, LedgerCategory::PrefixState);
        }
        kv_ring_buf_ = metal::ZeroCopyBuffer(total_kv);
        std::memset(kv_ring_buf_.contents(), 0, total_kv);

        for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
            layers_[l].k_ring_offset = static_cast<std::size_t>(l) * 2u * per_layer_kv;
            layers_[l].v_ring_offset = layers_[l].k_ring_offset + per_layer_kv;
        }

        // 2. Activations + selector scratch (LedgerCategory::Scratch).
        const std::uint32_t M = std::max<std::uint32_t>(1u, cfg_.block_size);
        const std::uint32_t K = std::max<std::uint32_t>(1u, cfg_.max_draft_tokens());
        const std::uint32_t num_taps = static_cast<std::uint32_t>(std::max<std::size_t>(1u, cfg_.num_taps()));
        const std::size_t f16 = sizeof(std::uint16_t);

        std::size_t cur = 0;
        auto take = [&cur](std::size_t bytes) -> std::size_t {
            const std::size_t off = align_up(cur, 256u);
            cur = off + bytes;
            return off;
        };

        off_tokens_ = take(M * sizeof(std::uint32_t));
        off_taps_stage_ = take(static_cast<std::size_t>(num_taps) * M * cfg_.d_model * f16);
        off_taps_concat_ = take(static_cast<std::size_t>(M) * num_taps * cfg_.d_model * f16);
        off_fc_out_ = take(static_cast<std::size_t>(M) * cfg_.d_model * sizeof(float));
        off_x_ = take(static_cast<std::size_t>(M) * cfg_.d_model * sizeof(float));
        off_norm_ = take(static_cast<std::size_t>(M) * cfg_.d_model * f16);
        const std::uint32_t conv_mod_width = std::max<std::uint32_t>(cfg_.conv_groups * 2u, max_conv_mod_out_);
        off_conv_mod_ = take(static_cast<std::size_t>(M) * conv_mod_width * f16);
        off_conv_out_ = take(static_cast<std::size_t>(M) * cfg_.d_model * f16);
        off_q_ = take(static_cast<std::size_t>(M) * cfg_.q_dim() * f16);
        off_k_ = take(static_cast<std::size_t>(M) * cfg_.kv_dim() * f16);
        off_v_ = take(static_cast<std::size_t>(M) * cfg_.kv_dim() * f16);
        off_attn_ = take(static_cast<std::size_t>(M) * cfg_.q_dim() * f16);
        off_proj_ = take(static_cast<std::size_t>(M) * cfg_.d_model * f16);
        off_gate_ = take(static_cast<std::size_t>(M) * cfg_.d_ff * sizeof(float));
        off_up_ = take(static_cast<std::size_t>(M) * cfg_.d_ff * sizeof(float));
        off_mlp_act_ = take(static_cast<std::size_t>(M) * cfg_.d_ff * sizeof(float));
        off_logits_ = take(static_cast<std::size_t>(K) * cfg_.vocab_size * sizeof(float));
        max_selector_top_k_ = cfg_.selector_top_k;
        off_topk_cand_ = take(static_cast<std::size_t>(K) * cfg_.selector_top_k * sizeof(metal::TopKCandidate));
        const std::size_t topk_s = metal::DenseKernels::topk_scratch_bytes(cfg_.vocab_size, cfg_.selector_top_k);
        off_topk_scratch_ = take(std::max<std::size_t>(256u, topk_s));

        if (ledger_) {
            scratch_reserved_ = ledger_->reserve(cur, LedgerCategory::Scratch);
        }
        scratch_buf_ = metal::ZeroCopyBuffer(cur);
    } catch (...) {
        scratch_buf_.release();
        kv_ring_buf_.release();
        if (ledger_) {
            if (scratch_reserved_ > 0u) {
                ledger_->release(scratch_reserved_, LedgerCategory::Scratch);
                scratch_reserved_ = 0u;
            }
            if (kv_reserved_ > 0u) {
                ledger_->release(kv_reserved_, LedgerCategory::PrefixState);
                kv_reserved_ = 0u;
            }
        }
        throw;
    }
}

DFlash2Runner::DFlash2Runner(const weights::WeightPack& pack,
                             const SharedTargetViews& target_views,
                             MemoryLedger* ledger,
                             const DFlash2RunnerOptions& opts)
    : cfg_(DFlash2Config::from_weight_pack(pack)),
      target_views_(target_views),
      ledger_(ledger) {
    validate_target_views(target_views_, cfg_);
    if (opts.swa_window_override > 0u) {
        cfg_.swa_window = opts.swa_window_override;
    } else if (cfg_.swa_window > 512u) {
        cfg_.swa_window = 512u; // Cap SWA KV ring at 512 tokens (12 MiB vs 48 MiB) on 16 GiB M1.
    }
    try {
        init_runtime(opts);

        // Stage all converted dense weights into a single ZeroCopyBuffer.
        struct StagedTensor {
            std::vector<std::uint8_t> bytes;
            metal::QuantType qtype = metal::QuantType::F16;
            bool is_q4_0 = false;
            std::size_t offset = 0;
            TensorRef* target = nullptr;
        };
        std::vector<StagedTensor> staged;
        std::size_t total_w = 0;

        auto add_tensor = [&](const weights::TensorDescriptor* desc,
                              TensorRef* target,
                              bool prefer_f32_norm = false) {
            if (!desc) return;
            auto raw = read_dense_tensor_bytes(pack, *desc);
            StagedTensor st;
            if (desc->type == weights::GgmlType::Q4_0) {
                st.bytes = std::move(raw);
                st.is_q4_0 = true;
                st.qtype = metal::QuantType::F16;
            } else if (desc->type == weights::GgmlType::Q8_0) {
                st.bytes = std::move(raw);
                st.qtype = metal::QuantType::Q8_0;
            } else if (prefer_f32_norm) {
                auto f32 = decode_tensor_to_f32(raw.data(), desc->type, tensor_elem_count(*desc));
                st.bytes.resize(f32.size() * sizeof(float));
                std::memcpy(st.bytes.data(), f32.data(), st.bytes.size());
                st.qtype = metal::QuantType::F32;
            } else {
                auto f16 = decode_tensor_to_f16(raw.data(), desc->type, tensor_elem_count(*desc));
                st.bytes.resize(f16.size() * sizeof(std::uint16_t));
                std::memcpy(st.bytes.data(), f16.data(), st.bytes.size());
                st.qtype = metal::QuantType::F16;
            }
            st.offset = align_up(total_w, 256u);
            total_w = st.offset + st.bytes.size();
            target->offset = st.offset;
            target->qtype = st.qtype;
            target->is_q4_0 = st.is_q4_0;
            st.target = target;
            staged.push_back(std::move(st));
        };

        layers_.resize(cfg_.n_layers);
        add_tensor(find_first_tensor(pack, {"fc.weight", "model.fc.weight", "hidden_proj.weight"}), &fc_weight_);
        add_tensor(find_first_tensor(pack, {"fc_norm.weight", "model.fc_norm.weight", "hidden_norm.weight", "enc.output_norm.weight"}), &fc_norm_, true);
        add_tensor(find_first_tensor(pack, {"norm.weight", "model.norm.weight", "output_norm.weight"}), &final_norm_, true);

        for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
            const std::string p_hf = "model.layers." + std::to_string(l) + ".";
            const std::string p_raw = "layers." + std::to_string(l) + ".";
            const std::string p_gg = "blk." + std::to_string(l) + ".";
            auto& lr = layers_[l];
            add_tensor(find_first_tensor(pack, {p_hf + "input_layernorm.weight", p_raw + "input_layernorm.weight", p_gg + "attn_norm.weight"}), &lr.attn_norm, true);
            add_tensor(find_first_tensor(pack, {p_hf + "post_attention_layernorm.weight", p_raw + "post_attention_layernorm.weight", p_gg + "ffn_norm.weight"}), &lr.ffn_norm, true);
            add_tensor(find_first_tensor(pack, {p_hf + "self_attn.q_norm.weight", p_raw + "self_attn.q_norm.weight", p_gg + "attn_q_norm.weight"}), &lr.q_norm, true);
            add_tensor(find_first_tensor(pack, {p_hf + "self_attn.k_norm.weight", p_raw + "self_attn.k_norm.weight", p_gg + "attn_k_norm.weight"}), &lr.k_norm, true);
            add_tensor(find_first_tensor(pack, {p_hf + "self_attn.q_proj.weight", p_raw + "self_attn.q_proj.weight", p_gg + "attn_q.weight"}), &lr.attn_q);
            add_tensor(find_first_tensor(pack, {p_hf + "self_attn.k_proj.weight", p_raw + "self_attn.k_proj.weight", p_gg + "attn_k.weight"}), &lr.attn_k);
            add_tensor(find_first_tensor(pack, {p_hf + "self_attn.v_proj.weight", p_raw + "self_attn.v_proj.weight", p_gg + "attn_v.weight"}), &lr.attn_v);
            add_tensor(find_first_tensor(pack, {p_hf + "self_attn.o_proj.weight", p_raw + "self_attn.o_proj.weight", p_gg + "attn_output.weight"}), &lr.attn_o);
            add_tensor(find_first_tensor(pack, {p_hf + "mlp.gate_proj.weight", p_raw + "mlp.gate_proj.weight", p_gg + "ffn_gate.weight"}), &lr.ffn_gate);
            add_tensor(find_first_tensor(pack, {p_hf + "mlp.up_proj.weight", p_raw + "mlp.up_proj.weight", p_gg + "ffn_up.weight"}), &lr.ffn_up);
            add_tensor(find_first_tensor(pack, {p_hf + "mlp.down_proj.weight", p_raw + "mlp.down_proj.weight", p_gg + "ffn_down.weight"}), &lr.ffn_down);

            auto bind_conv = [&](ConvRefs& c, const std::string& tag, const std::string& alt_tag, const std::string& gg_tag, std::uint32_t site) {
                const auto* db = find_first_tensor(pack, {
                    p_hf + tag + ".base_kernel", p_raw + tag + ".base_kernel",
                    p_hf + alt_tag + ".base_kernel", p_raw + alt_tag + ".base_kernel",
                    p_hf + tag + ".kernel", p_gg + tag + ".weight",
                    p_gg + gg_tag + "_base"});
                const auto* dm = find_first_tensor(pack, {
                    p_hf + tag + ".mod_proj.weight", p_raw + tag + ".mod_proj.weight",
                    p_hf + alt_tag + ".kernel_projection.weight", p_raw + alt_tag + ".kernel_projection.weight",
                    p_hf + tag + ".proj.weight", p_gg + tag + "_proj.weight",
                    p_gg + gg_tag + "_proj.weight"});
                add_tensor(db, &c.base_w);
                add_tensor(dm, &c.mod_proj);
                if (db && dm) {
                    const std::uint32_t dm_rows = static_cast<std::uint32_t>(dm->dims[1]);
                    c.mod_out = dm_rows;
                    max_conv_mod_out_ = std::max(max_conv_mod_out_, dm_rows);
                    if (tensor_elem_count(*db) == static_cast<std::size_t>(4u) * cfg_.d_model && (dm_rows % 4u) == 0u) {
                        c.base_per_channel = true;
                        c.site = site;
                        c.groups = dm_rows / 4u;
                    } else {
                        c.base_per_channel = false;
                        c.site = 0u;
                        c.groups = (dm_rows >= 2u) ? (dm_rows / 2u) : cfg_.conv_groups;
                    }
                }
            };
            bind_conv(lr.pre_attn_conv, "pre_attn_conv", "attention_conv", "attn_conv", 0u);
            bind_conv(lr.post_attn_conv, "post_attn_conv", "attention_conv", "attn_conv", 1u);
            bind_conv(lr.pre_mlp_conv, "pre_mlp_conv", "mlp_conv", "ffn_conv", 0u);
            bind_conv(lr.post_mlp_conv, "post_mlp_conv", "mlp_conv", "ffn_conv", 1u);
        }

        // Load optional CPU selector codebooks (A, B, H) in FP16 and account them in MemoryLedger.
        const auto* desc_a = find_first_tensor(pack, {
            "candidate_selector.predecessor_codebook", "selector_predecessor.weight",
            "selector.A.weight", "selector.a", "selector_a.weight"});
        const auto* desc_b = find_first_tensor(pack, {
            "candidate_selector.successor_codebook", "selector_successor.weight",
            "selector.B.weight", "selector.b", "selector_b.weight"});
        const auto* desc_h = find_first_tensor(pack, {
            "candidate_selector.hidden_projection.weight", "selector_hidden.weight",
            "selector.H.weight", "selector.h", "selector_h.weight"});
        if (cfg_.selector_rank > 0u) {
            // GGML / WeightPack dims order is [ne0, ne1]:
            //   A, B: [selector_rank, vocab_size] (row-major [vocab_size, selector_rank])
            //   H:    [d_model, selector_rank]    (row-major [selector_rank, d_model])
            if (desc_a) {
                validate_selector_shape(*desc_a, "predecessor codebook",
                                        cfg_.selector_rank, cfg_.vocab_size);
            }
            if (desc_b) {
                validate_selector_shape(*desc_b, "successor codebook",
                                        cfg_.selector_rank, cfg_.vocab_size);
            }
            if (desc_h) {
                validate_selector_shape(*desc_h, "hidden projection",
                                        cfg_.d_model, cfg_.selector_rank);
            }
        }
        const std::uint64_t sel_bytes =
            ((desc_a ? tensor_elem_count(*desc_a) : 0u) +
             (desc_b ? tensor_elem_count(*desc_b) : 0u) +
             (desc_h ? tensor_elem_count(*desc_h) : 0u)) * sizeof(std::uint16_t);
        if (sel_bytes > 0u && ledger_) {
            selector_reserved_ = ledger_->reserve(sel_bytes, LedgerCategory::Weights);
        }
        auto load_f16_desc = [&](const weights::TensorDescriptor* desc) -> std::vector<std::uint16_t> {
            if (!desc) return {};
            auto raw = read_dense_tensor_bytes(pack, *desc);
            return decode_tensor_to_f16(raw.data(), desc->type, tensor_elem_count(*desc));
        };
        selector_a_ = load_f16_desc(desc_a);
        selector_b_ = load_f16_desc(desc_b);
        selector_h_ = load_f16_desc(desc_h);

        if (total_w > 0u) {
            if (ledger_) {
                weights_reserved_ = ledger_->reserve(total_w, LedgerCategory::Weights);
            }
            weights_buf_ = metal::ZeroCopyBuffer(total_w);
            auto* base = static_cast<std::uint8_t*>(weights_buf_.contents());
            void* wbuf = weights_buf_.native_buffer();
            for (const auto& st : staged) {
                std::memcpy(base + st.offset, st.bytes.data(), st.bytes.size());
                st.target->buf = wbuf;
            }
        }

        allocate_kv_and_scratch();
    } catch (...) {
        release_resources();
        throw;
    }
}

DFlash2Runner::DFlash2Runner(const DFlash2Config& cfg,
                             const DFlash2SyntheticWeights& weights,
                             const SharedTargetViews& target_views,
                             MemoryLedger* ledger,
                             const DFlash2RunnerOptions& opts)
    : cfg_(cfg),
      target_views_(target_views),
      ledger_(ledger) {
    validate_target_views(target_views_, cfg_);
    if (opts.swa_window_override > 0u) {
        cfg_.swa_window = opts.swa_window_override;
    } else if (cfg_.swa_window > 512u) {
        cfg_.swa_window = 512u; // Cap SWA KV ring at 512 tokens (12 MiB vs 48 MiB) on 16 GiB M1.
    }
    try {
        init_runtime(opts);

        struct Staged {
            std::vector<std::uint8_t> bytes;
            metal::QuantType qtype = metal::QuantType::F16;
            bool is_q4_0 = false;
            std::size_t offset = 0;
            TensorRef* target = nullptr;
        };
        std::vector<Staged> staged;
        std::size_t total_w = 0;

        auto add_f16 = [&](const std::vector<float>& src, TensorRef* target) {
            if (src.empty()) return;
            Staged st;
            st.qtype = metal::QuantType::F16;
            st.bytes.resize(src.size() * sizeof(std::uint16_t));
            auto* dst = reinterpret_cast<std::uint16_t*>(st.bytes.data());
            for (std::size_t i = 0; i < src.size(); ++i) dst[i] = f32_to_f16(src[i]);
            st.offset = align_up(total_w, 256u);
            total_w = st.offset + st.bytes.size();
            st.target = target;
            staged.push_back(std::move(st));
        };
        auto add_f32 = [&](const std::vector<float>& src, TensorRef* target) {
            if (src.empty()) return;
            Staged st;
            st.qtype = metal::QuantType::F32;
            st.bytes.resize(src.size() * sizeof(float));
            std::memcpy(st.bytes.data(), src.data(), st.bytes.size());
            st.offset = align_up(total_w, 256u);
            total_w = st.offset + st.bytes.size();
            st.target = target;
            staged.push_back(std::move(st));
        };
        auto add_proj = [&](const std::vector<float>& src, TensorRef* target) {
            if (src.empty()) return;
            if (weights.quantize_q4_0 && (src.size() % 32u == 0u)) {
                Staged st;
                st.is_q4_0 = true;
                st.qtype = metal::QuantType::F16;
                st.bytes = quantize_f32_to_q4_0(src);
                st.offset = align_up(total_w, 256u);
                total_w = st.offset + st.bytes.size();
                st.target = target;
                staged.push_back(std::move(st));
            } else {
                add_f16(src, target);
            }
        };

        layers_.resize(cfg_.n_layers);
        add_f16(weights.fc_weight, &fc_weight_);
        add_f32(weights.fc_norm, &fc_norm_);
        add_f32(weights.final_norm, &final_norm_);

        for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
            const auto& lw = weights.layers.at(l);
            auto& lr = layers_[l];
            add_f32(lw.attn_norm, &lr.attn_norm);
            add_f32(lw.ffn_norm, &lr.ffn_norm);
            add_f32(lw.q_norm, &lr.q_norm);
            add_f32(lw.k_norm, &lr.k_norm);
            add_proj(lw.attn_q, &lr.attn_q);
            add_proj(lw.attn_k, &lr.attn_k);
            add_proj(lw.attn_v, &lr.attn_v);
            add_proj(lw.attn_o, &lr.attn_o);
            add_proj(lw.ffn_gate, &lr.ffn_gate);
            add_proj(lw.ffn_up, &lr.ffn_up);
            add_proj(lw.ffn_down, &lr.ffn_down);
            add_f16(lw.pre_attn_conv.base_kernel, &lr.pre_attn_conv.base_w);
            add_f16(lw.pre_attn_conv.mod_proj, &lr.pre_attn_conv.mod_proj);
            add_f16(lw.post_attn_conv.base_kernel, &lr.post_attn_conv.base_w);
            add_f16(lw.post_attn_conv.mod_proj, &lr.post_attn_conv.mod_proj);
            add_f16(lw.pre_mlp_conv.base_kernel, &lr.pre_mlp_conv.base_w);
            add_f16(lw.pre_mlp_conv.mod_proj, &lr.pre_mlp_conv.mod_proj);
            add_f16(lw.post_mlp_conv.base_kernel, &lr.post_mlp_conv.base_w);
            add_f16(lw.post_mlp_conv.mod_proj, &lr.post_mlp_conv.mod_proj);
        }

        if (total_w > 0u) {
            if (ledger_) {
                weights_reserved_ = ledger_->reserve(total_w, LedgerCategory::Weights);
            }
            weights_buf_ = metal::ZeroCopyBuffer(total_w);
            auto* base = static_cast<std::uint8_t*>(weights_buf_.contents());
            void* wbuf = weights_buf_.native_buffer();
            for (const auto& st : staged) {
                std::memcpy(base + st.offset, st.bytes.data(), st.bytes.size());
                st.target->buf = wbuf;
                st.target->offset = st.offset;
                st.target->qtype = st.qtype;
                st.target->is_q4_0 = st.is_q4_0;
            }
        }

        const std::uint64_t sel_bytes =
            (weights.selector_a.size() + weights.selector_b.size() + weights.selector_h.size()) *
            sizeof(std::uint16_t);
        if (sel_bytes > 0u && ledger_) {
            selector_reserved_ = ledger_->reserve(sel_bytes, LedgerCategory::Weights);
        }
        auto f32_to_f16_vec = [](const std::vector<float>& src) {
            std::vector<std::uint16_t> dst(src.size());
            for (std::size_t i = 0; i < src.size(); ++i) dst[i] = f32_to_f16(src[i]);
            return dst;
        };
        selector_a_ = f32_to_f16_vec(weights.selector_a);
        selector_b_ = f32_to_f16_vec(weights.selector_b);
        selector_h_ = f32_to_f16_vec(weights.selector_h);

        allocate_kv_and_scratch();
    } catch (...) {
        release_resources();
        throw;
    }
}

DFlash2Runner::~DFlash2Runner() {
    release_resources();
}

void DFlash2Runner::reset() noexcept {
    kv_ring_.reset();
}

void DFlash2Runner::encode_proj(void* enc, const TensorRef& w,
                                const void* x_buf, std::size_t x_off,
                                void* y_buf, std::size_t y_off,
                                std::uint32_t M, std::uint32_t N, std::uint32_t K,
                                bool x_is_f16, bool y_is_f16) {
    if (w.is_q4_0) {
        df_kernels_->encode_gemv_batch_q4_0(enc, w.buf, w.offset, x_buf, x_off, y_buf, y_off, M, N, K, false);
    } else {
        dense_->encode_linear(enc, w.qtype, w.buf, w.offset, x_buf, x_off, y_buf, y_off, M, N, K, x_is_f16, y_is_f16);
    }
}

void DFlash2Runner::encode_conv2(void* enc, const ConvRefs& conv,
                                 const void* x_buf, std::size_t x_off,
                                 void* y_buf, std::size_t y_off,
                                 std::uint32_t M) {
    if (conv.base_w.buf == nullptr || conv.mod_proj.buf == nullptr) {
        return;
    }
    void* sb = scratch_buf_.native_buffer();
    const std::uint32_t groups = (conv.groups > 0u) ? conv.groups : cfg_.conv_groups;
    const std::uint32_t mod_out = (conv.mod_out > 0u) ? conv.mod_out : (groups * 2u);
    dense_->encode_linear(enc, conv.mod_proj.qtype, conv.mod_proj.buf, conv.mod_proj.offset,
                          x_buf, x_off, sb, off_conv_mod_, M, mod_out, cfg_.d_model, true, true);
    df_kernels_->encode_dynamic_causal_conv2_f16(
        enc, x_buf, x_off,
        conv.base_w.buf, conv.base_w.offset,
        sb, off_conv_mod_,
        y_buf, y_off,
        M, cfg_.d_model, groups,
        conv.base_per_channel, conv.site);
}

DFlash2DraftResult DFlash2Runner::draft_block(std::int32_t anchor_token,
                                              const HiddenStateTap& target_taps,
                                              std::uint32_t anchor_pos,
                                              std::uint32_t draft_k) {
    if (!target_taps.configured()) {
        throw std::invalid_argument("DFlash2Runner::draft_block: target_taps is not configured");
    }
    return draft_block_impl(anchor_token,
                            target_taps.mtl_buffer(),
                            target_taps.byte_offset(),
                            target_taps.captured_tokens(),
                            target_taps.max_tokens(),
                            anchor_pos,
                            draft_k);
}

DFlash2DraftResult DFlash2Runner::draft_block(std::int32_t anchor_token,
                                              const HiddenStateTap& target_taps,
                                              std::uint32_t tap_tokens,
                                              std::uint32_t anchor_pos,
                                              std::uint32_t draft_k,
                                              const SamplingParams* sampling,
                                              std::mt19937_64* rng,
                                              std::span<const std::int32_t> recent_tokens) {
    if (!target_taps.configured()) {
        throw std::invalid_argument("DFlash2Runner::draft_block: target_taps is not configured");
    }
    const std::uint32_t n = std::min(tap_tokens, target_taps.captured_tokens());
    return draft_block_impl(anchor_token,
                            target_taps.mtl_buffer(),
                            target_taps.byte_offset(),
                            n,
                            target_taps.max_tokens(),
                            anchor_pos,
                            draft_k,
                            sampling,
                            rng,
                            recent_tokens);
}

DFlash2DraftResult DFlash2Runner::draft_block(std::int32_t anchor_token,
                                              std::span<const std::uint16_t> target_taps_f16,
                                              std::uint32_t tap_tokens,
                                              std::uint32_t anchor_pos,
                                              std::uint32_t draft_k) {
    const std::size_t need = static_cast<std::size_t>(cfg_.num_taps()) * tap_tokens * cfg_.d_model;
    if (target_taps_f16.size() < need) {
        throw std::invalid_argument("DFlash2Runner::draft_block: target_taps_f16 span too small");
    }
    auto* dst = reinterpret_cast<std::uint16_t*>(
        static_cast<std::uint8_t*>(scratch_buf_.contents()) + off_taps_stage_);
    std::memcpy(dst, target_taps_f16.data(), need * sizeof(std::uint16_t));
    return draft_block_impl(anchor_token,
                            scratch_buf_.native_buffer(),
                            off_taps_stage_,
                            tap_tokens,
                            tap_tokens,
                            anchor_pos,
                            draft_k);
}

void DFlash2Runner::ingest_context(const HiddenStateTap& target_taps,
                                   std::uint32_t tap_tokens,
                                   std::uint32_t start_pos) {
    if (!target_taps.configured() || tap_tokens == 0u) {
        return;
    }
    const bool is_hf_dflash2 = !layers_.empty() && layers_[0].pre_attn_conv.base_per_channel;
    if (!is_hf_dflash2 || fc_weight_.buf == nullptr) {
        return;
    }
    const std::uint32_t src_m = std::min(tap_tokens, target_taps.captured_tokens());
    const std::uint32_t num_taps = static_cast<std::uint32_t>(cfg_.num_taps());
    if (src_m == 0u || num_taps == 0u) {
        return;
    }

    void* sb = scratch_buf_.native_buffer();
    void* kvb = kv_ring_buf_.native_buffer();
    const std::uint32_t ctx_write_pos = kv_ring_.advance(src_m);

    void* cb = dense_->new_command_buffer();
    void* enc = dense_->begin_compute_encoder(cb);

    df_kernels_->encode_concat_taps_f16(enc, target_taps.mtl_buffer(), target_taps.byte_offset(),
                                        sb, off_taps_concat_,
                                        num_taps, src_m, cfg_.d_model,
                                        target_taps.max_tokens());
    const std::uint32_t fc_in = num_taps * cfg_.d_model;
    encode_proj(enc, fc_weight_, sb, off_taps_concat_, sb, off_fc_out_, src_m, cfg_.d_model, fc_in,
                /*x_is_f16=*/true, /*y_is_f16=*/true);
    if (fc_norm_.buf != nullptr) {
        dense_->encode_rmsnorm(enc, sb, off_fc_out_, fc_norm_.buf, fc_norm_.offset,
                               sb, off_taps_concat_, src_m, cfg_.d_model, cfg_.rms_norm_eps,
                               0.0f, /*x_is_f16=*/true, fc_norm_.qtype == metal::QuantType::F16,
                               /*out_is_f16=*/true, true);
    } else {
        dense_->encode_residual_add(enc, sb, off_fc_out_, sb, off_fc_out_, sb, off_taps_concat_,
                                    src_m * cfg_.d_model, 0.0f, /*io_is_f16=*/true);
    }

    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        const auto& lr = layers_[l];
        encode_proj(enc, lr.attn_k, sb, off_taps_concat_, sb, off_k_, src_m, cfg_.kv_dim(), cfg_.d_model);
        encode_proj(enc, lr.attn_v, sb, off_taps_concat_, sb, off_v_, src_m, cfg_.kv_dim(), cfg_.d_model);
        if (lr.k_norm.buf != nullptr) {
            dense_->encode_rmsnorm(enc, sb, off_k_, lr.k_norm.buf, lr.k_norm.offset,
                                   sb, off_k_, src_m * cfg_.n_kv_heads, cfg_.head_dim, cfg_.rms_norm_eps,
                                   0.0f, true, lr.k_norm.qtype == metal::QuantType::F16, true, true);
        }
        dense_->encode_rope(enc, sb, off_k_, sb, off_k_, nullptr, 0,
                            src_m, cfg_.n_kv_heads, cfg_.head_dim, cfg_.head_dim,
                            start_pos, cfg_.rope_freq_base, 1.0f, true, true);
        df_kernels_->encode_swa_kv_write_f16(enc, sb, off_k_, sb, off_v_,
                                             kvb, lr.k_ring_offset, kvb, lr.v_ring_offset,
                                             src_m, cfg_.kv_dim(), cfg_.swa_window, ctx_write_pos);
    }

    dense_->end_compute_encoder(enc);
    (void)dense_->commit_and_wait_gpu_ms(cb);
}

DFlash2DraftResult DFlash2Runner::draft_block_impl(std::int32_t anchor_token,
                                                   const void* taps_buf,
                                                   std::size_t taps_offset,
                                                   std::uint32_t tap_tokens,
                                                   std::uint32_t tap_stride_tokens,
                                                   std::uint32_t anchor_pos,
                                                   std::uint32_t draft_k,
                                                   const SamplingParams* sampling,
                                                   std::mt19937_64* rng,
                                                   std::span<const std::int32_t> recent_tokens) {
    if (draft_k == 0u || draft_k > cfg_.max_draft_tokens()) {
        throw std::invalid_argument("DFlash2Runner::draft_block: draft_k out of range [1, block_size-1]");
    }
    const std::uint32_t M = draft_k + 1u;
    const std::uint32_t K = draft_k;
    const std::uint32_t num_taps = static_cast<std::uint32_t>(cfg_.num_taps());
    if (tap_tokens == 0u) {
        throw std::invalid_argument("DFlash2Runner::draft_block: tap_tokens must be >= 1");
    }

    // Populate [anchor_token, mask_token_id, ..., mask_token_id].
    auto* tok_ptr = reinterpret_cast<std::uint32_t*>(
        static_cast<std::uint8_t*>(scratch_buf_.contents()) + off_tokens_);
    tok_ptr[0] = static_cast<std::uint32_t>(anchor_token);
    for (std::uint32_t i = 1; i < M; ++i) {
        tok_ptr[i] = cfg_.mask_token_id;
    }

    void* sb = scratch_buf_.native_buffer();
    void* kvb = kv_ring_buf_.native_buffer();

    const std::uint32_t pre_write_pos = kv_ring_.write_pos;
    const std::uint32_t pre_kv_len = kv_ring_.len;
    const std::uint32_t write_pos = kv_ring_.advance(M);
    const std::uint32_t kv_len = kv_ring_.len;
    const std::uint32_t ring_start = kv_ring_.ring_start();
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));

    // Single command buffer for the entire parallel draft pass.
    void* cb = dense_->new_command_buffer();
    void* enc = dense_->begin_compute_encoder(cb);

    const bool is_hf_dflash2 = !layers_.empty() && layers_[0].pre_attn_conv.base_per_channel;
    const bool use_f32_res = !(layers_.size() > 0 && (layers_[0].attn_o.is_q4_0 || layers_[0].ffn_down.is_q4_0));

    // 1. Borrowed target token embedding lookup: [M, d_model] -> off_x_.
    dense_->encode_embed_lookup(enc, target_views_.token_embd_type,
                                target_views_.token_embd_buf, target_views_.token_embd_offset,
                                sb, off_tokens_,
                                sb, off_x_,
                                M, cfg_.d_model, /*out_is_f16=*/!use_f32_res);
    if (cfg_.embedding_scale > 0.0f && cfg_.embedding_scale != 1.0f) {
        dense_->encode_residual_add(enc, sb, off_x_, sb, off_x_, sb, off_x_,
                                    M * cfg_.d_model, cfg_.embedding_scale - 1.0f,
                                    /*io_is_f16=*/!use_f32_res);
    }

    // 2. Concatenate target hidden-state taps + fc projection + RMSNorm.
    //    - On real HF DFlash 2 checkpoints (`is_hf_dflash2`): store normalized target hidden states
    //      into `off_taps_concat_` (FP16) and inject them as K/V into every draft layer's attention
    //      (per DFlash arXiv:2602.06036). Never add into `off_x_`.
    //    - On legacy/synthetic packs: add projected taps into `off_x_`.
    const std::uint32_t src_m = is_hf_dflash2
        ? std::min(tap_tokens, cfg_.block_size)
        : std::min(tap_tokens, M);
    const std::size_t off_target_h = off_taps_concat_;
    if (fc_weight_.buf != nullptr && num_taps > 0u) {
        df_kernels_->encode_concat_taps_f16(enc, taps_buf, taps_offset,
                                            sb, off_taps_concat_,
                                            num_taps, src_m, cfg_.d_model,
                                            tap_stride_tokens);
        const std::uint32_t fc_in = num_taps * cfg_.d_model;
        if (is_hf_dflash2) {
            encode_proj(enc, fc_weight_, sb, off_taps_concat_, sb, off_fc_out_, src_m, cfg_.d_model, fc_in,
                        /*x_is_f16=*/true, /*y_is_f16=*/true);
            if (fc_norm_.buf != nullptr) {
                dense_->encode_rmsnorm(enc, sb, off_fc_out_, fc_norm_.buf, fc_norm_.offset,
                                       sb, off_target_h, src_m, cfg_.d_model, cfg_.rms_norm_eps,
                                       0.0f, /*x_is_f16=*/true, fc_norm_.qtype == metal::QuantType::F16,
                                       /*out_is_f16=*/true, true);
            } else {
                dense_->encode_residual_add(enc, sb, off_fc_out_, sb, off_fc_out_, sb, off_target_h,
                                            src_m * cfg_.d_model, 0.0f, /*io_is_f16=*/true);
            }
        } else {
            encode_proj(enc, fc_weight_, sb, off_taps_concat_, sb, off_fc_out_, src_m, cfg_.d_model, fc_in,
                        /*x_is_f16=*/true, /*y_is_f16=*/!use_f32_res);
            if (fc_norm_.buf != nullptr) {
                dense_->encode_rmsnorm(enc, sb, off_fc_out_, fc_norm_.buf, fc_norm_.offset,
                                       sb, off_fc_out_, src_m, cfg_.d_model, cfg_.rms_norm_eps,
                                       0.0f, /*x_is_f16=*/!use_f32_res, fc_norm_.qtype == metal::QuantType::F16,
                                       /*out_is_f16=*/!use_f32_res, true);
            }
            dense_->encode_residual_add(enc, sb, off_x_, sb, off_fc_out_, sb, off_x_,
                                        src_m * cfg_.d_model, 1.0f, /*io_is_f16=*/!use_f32_res);
            if (src_m < M) {
                const std::size_t row_bytes = static_cast<std::size_t>(cfg_.d_model) * (use_f32_res ? sizeof(float) : sizeof(std::uint16_t));
                const std::size_t last_fc_off = off_fc_out_ + static_cast<std::size_t>(src_m - 1u) * row_bytes;
                for (std::uint32_t m = src_m; m < M; ++m) {
                    const std::size_t dst_x_off = off_x_ + static_cast<std::size_t>(m) * row_bytes;
                    dense_->encode_residual_add(enc, sb, dst_x_off, sb, last_fc_off, sb, dst_x_off,
                                                cfg_.d_model, 1.0f, /*io_is_f16=*/!use_f32_res);
                }
            }
        }
    }

    // SWA ring write positions for HF target-hidden KV injection (ephemeral draft block does not advance ring).
    std::uint32_t ctx_write_pos = write_pos;
    std::uint32_t blk_write_pos = write_pos;
    std::uint32_t attn_kv_len = kv_len;
    std::uint32_t attn_ring_start = ring_start;
    if (is_hf_dflash2) {
        kv_ring_.write_pos = pre_write_pos;
        kv_ring_.len = pre_kv_len;
        ctx_write_pos = kv_ring_.advance(src_m);
        blk_write_pos = kv_ring_.write_pos;
        attn_kv_len = std::min(cfg_.swa_window, kv_ring_.len + M);
        attn_ring_start = (kv_ring_.len + M > cfg_.swa_window)
            ? ((blk_write_pos + M) % cfg_.swa_window)
            : kv_ring_.ring_start();
    }

    // 3. Causal / block-bidirectional GQA transformer layers with dynamic causal conv & bounded SWA KV ring.
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        const auto& lr = layers_[l];

        // Attention RMSNorm.
        dense_->encode_rmsnorm(enc, sb, off_x_, lr.attn_norm.buf, lr.attn_norm.offset,
                               sb, off_norm_, M, cfg_.d_model, cfg_.rms_norm_eps,
                               0.0f, /*x_is_f16=*/!use_f32_res, lr.attn_norm.qtype == metal::QuantType::F16,
                               /*out_is_f16=*/true, true);

        // Pre-attention two-tap dynamic causal conv (`prepare` caches `off_conv_mod_` for `finish`).
        std::size_t attn_in_off = off_norm_;
        if (lr.pre_attn_conv.base_w.buf != nullptr) {
            encode_conv2(enc, lr.pre_attn_conv, sb, off_norm_, sb, off_conv_out_, M);
            attn_in_off = off_conv_out_;
        }

        // On real HF DFlash 2 checkpoints, inject target hidden-state K/V into the SWA ring BEFORE the block K/V.
        if (is_hf_dflash2 && fc_weight_.buf != nullptr && src_m > 0u) {
            encode_proj(enc, lr.attn_k, sb, off_target_h, sb, off_k_, src_m, cfg_.kv_dim(), cfg_.d_model);
            encode_proj(enc, lr.attn_v, sb, off_target_h, sb, off_v_, src_m, cfg_.kv_dim(), cfg_.d_model);
            if (lr.k_norm.buf != nullptr) {
                dense_->encode_rmsnorm(enc, sb, off_k_, lr.k_norm.buf, lr.k_norm.offset,
                                       sb, off_k_, src_m * cfg_.n_kv_heads, cfg_.head_dim, cfg_.rms_norm_eps,
                                       0.0f, true, lr.k_norm.qtype == metal::QuantType::F16, true, true);
            }
            const std::uint32_t ctx_pos_start = (anchor_pos >= src_m) ? (anchor_pos - src_m) : 0u;
            dense_->encode_rope(enc, sb, off_k_, sb, off_k_, nullptr, 0,
                                src_m, cfg_.n_kv_heads, cfg_.head_dim, cfg_.head_dim,
                                ctx_pos_start, cfg_.rope_freq_base, 1.0f, true, true);
            df_kernels_->encode_swa_kv_write_f16(enc, sb, off_k_, sb, off_v_,
                                                 kvb, lr.k_ring_offset, kvb, lr.v_ring_offset,
                                                 src_m, cfg_.kv_dim(), cfg_.swa_window, ctx_write_pos);
        }

        // Q, K, V projections for the current draft block [anchor, mask, ...].
        encode_proj(enc, lr.attn_q, sb, attn_in_off, sb, off_q_, M, cfg_.q_dim(), cfg_.d_model);
        encode_proj(enc, lr.attn_k, sb, attn_in_off, sb, off_k_, M, cfg_.kv_dim(), cfg_.d_model);
        encode_proj(enc, lr.attn_v, sb, attn_in_off, sb, off_v_, M, cfg_.kv_dim(), cfg_.d_model);

        // Optional Q/K per-head RMSNorm.
        if (lr.q_norm.buf != nullptr) {
            dense_->encode_rmsnorm(enc, sb, off_q_, lr.q_norm.buf, lr.q_norm.offset,
                                   sb, off_q_, M * cfg_.n_q_heads, cfg_.head_dim, cfg_.rms_norm_eps,
                                   0.0f, true, lr.q_norm.qtype == metal::QuantType::F16, true, true);
        }
        if (lr.k_norm.buf != nullptr) {
            dense_->encode_rmsnorm(enc, sb, off_k_, lr.k_norm.buf, lr.k_norm.offset,
                                   sb, off_k_, M * cfg_.n_kv_heads, cfg_.head_dim, cfg_.rms_norm_eps,
                                   0.0f, true, lr.k_norm.qtype == metal::QuantType::F16, true, true);
        }

        // RoPE on Q and K.
        dense_->encode_rope(enc, sb, off_q_, sb, off_q_, nullptr, 0,
                            M, cfg_.n_q_heads, cfg_.head_dim, cfg_.head_dim,
                            anchor_pos, cfg_.rope_freq_base, 1.0f, true, true);
        dense_->encode_rope(enc, sb, off_k_, sb, off_k_, nullptr, 0,
                            M, cfg_.n_kv_heads, cfg_.head_dim, cfg_.head_dim,
                            anchor_pos, cfg_.rope_freq_base, 1.0f, true, true);

        // Write draft block K/V (ephemeral on HF DFlash 2) + GQA attention over SWA ring.
        // Honor per-layer `cfg_.sliding_window_pattern`: SWA layers clamp to `cfg_.swa_window`,
        // full layers attend over the unclipped valid ring up to `kv_ring_.capacity`.
        const auto layer_win = compute_dflash2_layer_attn_window(
            cfg_, l, kv_ring_.capacity, attn_kv_len, attn_ring_start);
        df_kernels_->encode_swa_kv_write_f16(enc, sb, off_k_, sb, off_v_,
                                             kvb, lr.k_ring_offset, kvb, lr.v_ring_offset,
                                             M, cfg_.kv_dim(), kv_ring_.capacity, blk_write_pos);
        df_kernels_->encode_swa_gqa_attn_f16(enc, sb, off_q_,
                                             kvb, lr.k_ring_offset, kvb, lr.v_ring_offset,
                                             sb, off_attn_,
                                             M, cfg_.n_q_heads, cfg_.n_kv_heads, cfg_.head_dim,
                                             kv_ring_.capacity, layer_win.kv_len,
                                             layer_win.ring_start, attn_scale,
                                             cfg_.is_causal);

        // Output projection + (`finish` reusing cached `off_conv_mod_`) + residual add.
        if (is_hf_dflash2) {
            encode_proj(enc, lr.attn_o, sb, off_attn_, sb, off_proj_, M, cfg_.d_model, cfg_.q_dim(), true, true);
            if (lr.post_attn_conv.base_w.buf != nullptr && use_f32_res) {
                const std::uint32_t groups = (lr.post_attn_conv.groups > 0u) ? lr.post_attn_conv.groups : cfg_.conv_groups;
                df_kernels_->encode_conv2_finish_add_f32(
                    enc, sb, off_proj_,
                    lr.post_attn_conv.base_w.buf, lr.post_attn_conv.base_w.offset,
                    sb, off_conv_mod_,
                    sb, off_x_,
                    M, cfg_.d_model, groups, /*site=*/1u);
            } else if (use_f32_res) {
                df_kernels_->encode_add_f16_to_f32(enc, sb, off_x_, sb, off_proj_, M * cfg_.d_model);
            } else if (lr.post_attn_conv.base_w.buf != nullptr) {
                const std::uint32_t groups = (lr.post_attn_conv.groups > 0u) ? lr.post_attn_conv.groups : cfg_.conv_groups;
                df_kernels_->encode_dynamic_causal_conv2_f16(
                    enc, sb, off_proj_,
                    lr.post_attn_conv.base_w.buf, lr.post_attn_conv.base_w.offset,
                    sb, off_conv_mod_,
                    sb, off_conv_out_,
                    M, cfg_.d_model, groups,
                    /*base_per_channel=*/true, /*site=*/1u);
                dense_->encode_residual_add(enc, sb, off_x_, sb, off_conv_out_, sb, off_x_,
                                            M * cfg_.d_model, 1.0f, /*io_is_f16=*/true);
            } else {
                dense_->encode_residual_add(enc, sb, off_x_, sb, off_proj_, sb, off_x_,
                                            M * cfg_.d_model, 1.0f, /*io_is_f16=*/true);
            }
        } else if (lr.attn_o.is_q4_0) {
            encode_proj(enc, lr.attn_o, sb, off_attn_, sb, off_proj_, M, cfg_.d_model, cfg_.q_dim(), true, true);
            dense_->encode_residual_add(enc, sb, off_x_, sb, off_proj_, sb, off_x_,
                                        M * cfg_.d_model, 1.0f, /*io_is_f16=*/true);
        } else {
            encode_proj(enc, lr.attn_o, sb, off_attn_, sb, off_fc_out_, M, cfg_.d_model, cfg_.q_dim(), true, false);
            dense_->encode_residual_add(enc, sb, off_x_, sb, off_fc_out_, sb, off_x_,
                                        M * cfg_.d_model, 1.0f, /*io_is_f16=*/false);
        }

        // MLP RMSNorm + pre-MLP dynamic causal conv (`prepare` caches `off_conv_mod_`).
        dense_->encode_rmsnorm(enc, sb, off_x_, lr.ffn_norm.buf, lr.ffn_norm.offset,
                               sb, off_norm_, M, cfg_.d_model, cfg_.rms_norm_eps,
                               0.0f, /*x_is_f16=*/!use_f32_res, lr.ffn_norm.qtype == metal::QuantType::F16,
                               /*out_is_f16=*/true, true);
        std::size_t mlp_in_off = off_norm_;
        if (lr.pre_mlp_conv.base_w.buf != nullptr) {
            encode_conv2(enc, lr.pre_mlp_conv, sb, off_norm_, sb, off_conv_out_, M);
            mlp_in_off = off_conv_out_;
        }

        // SwiGLU MLP + (`finish` reusing cached `off_conv_mod_` on HF DFlash 2).
        if (is_hf_dflash2) {
            // dflash2_gemv_batch_q4_0 only supports FP16 I/O; keep FP32 for Q8_0/F16 to avoid BF16->FP16 overflow.
            const bool mlp_f16 = lr.ffn_gate.is_q4_0 || lr.ffn_up.is_q4_0 || lr.ffn_down.is_q4_0;
            encode_proj(enc, lr.ffn_gate, sb, mlp_in_off, sb, off_gate_, M, cfg_.d_ff, cfg_.d_model, true, mlp_f16);
            encode_proj(enc, lr.ffn_up, sb, mlp_in_off, sb, off_up_, M, cfg_.d_ff, cfg_.d_model, true, mlp_f16);
            dense_->encode_swiglu(enc, sb, off_gate_, sb, off_up_, sb, off_mlp_act_, M * cfg_.d_ff, mlp_f16);
            encode_proj(enc, lr.ffn_down, sb, off_mlp_act_, sb, off_proj_, M, cfg_.d_model, cfg_.d_ff, mlp_f16, true);
            if (lr.post_mlp_conv.base_w.buf != nullptr && use_f32_res) {
                const std::uint32_t groups = (lr.post_mlp_conv.groups > 0u) ? lr.post_mlp_conv.groups : cfg_.conv_groups;
                df_kernels_->encode_conv2_finish_add_f32(
                    enc, sb, off_proj_,
                    lr.post_mlp_conv.base_w.buf, lr.post_mlp_conv.base_w.offset,
                    sb, off_conv_mod_,
                    sb, off_x_,
                    M, cfg_.d_model, groups, /*site=*/1u);
            } else if (use_f32_res) {
                df_kernels_->encode_add_f16_to_f32(enc, sb, off_x_, sb, off_proj_, M * cfg_.d_model);
            } else if (lr.post_mlp_conv.base_w.buf != nullptr) {
                const std::uint32_t groups = (lr.post_mlp_conv.groups > 0u) ? lr.post_mlp_conv.groups : cfg_.conv_groups;
                df_kernels_->encode_dynamic_causal_conv2_f16(
                    enc, sb, off_proj_,
                    lr.post_mlp_conv.base_w.buf, lr.post_mlp_conv.base_w.offset,
                    sb, off_conv_mod_,
                    sb, off_conv_out_,
                    M, cfg_.d_model, groups,
                    /*base_per_channel=*/true, /*site=*/1u);
                dense_->encode_residual_add(enc, sb, off_x_, sb, off_conv_out_, sb, off_x_,
                                            M * cfg_.d_model, 1.0f, /*io_is_f16=*/true);
            } else {
                dense_->encode_residual_add(enc, sb, off_x_, sb, off_proj_, sb, off_x_,
                                            M * cfg_.d_model, 1.0f, /*io_is_f16=*/true);
            }
        } else if (lr.ffn_gate.is_q4_0 || lr.ffn_up.is_q4_0 || lr.ffn_down.is_q4_0) {
            encode_proj(enc, lr.ffn_gate, sb, mlp_in_off, sb, off_gate_, M, cfg_.d_ff, cfg_.d_model, true, true);
            encode_proj(enc, lr.ffn_up, sb, mlp_in_off, sb, off_up_, M, cfg_.d_ff, cfg_.d_model, true, true);
            dense_->encode_swiglu(enc, sb, off_gate_, sb, off_up_, sb, off_mlp_act_, M * cfg_.d_ff, true);
            encode_proj(enc, lr.ffn_down, sb, off_mlp_act_, sb, off_proj_, M, cfg_.d_model, cfg_.d_ff, true, true);
            dense_->encode_residual_add(enc, sb, off_x_, sb, off_proj_, sb, off_x_,
                                        M * cfg_.d_model, 1.0f, /*io_is_f16=*/true);
        } else {
            encode_proj(enc, lr.ffn_gate, sb, mlp_in_off, sb, off_gate_, M, cfg_.d_ff, cfg_.d_model, true, false);
            encode_proj(enc, lr.ffn_up, sb, mlp_in_off, sb, off_up_, M, cfg_.d_ff, cfg_.d_model, true, false);
            dense_->encode_swiglu(enc, sb, off_gate_, sb, off_up_, sb, off_mlp_act_, M * cfg_.d_ff, false);
            encode_proj(enc, lr.ffn_down, sb, off_mlp_act_, sb, off_fc_out_, M, cfg_.d_model, cfg_.d_ff, false, false);
            dense_->encode_residual_add(enc, sb, off_x_, sb, off_fc_out_, sb, off_x_,
                                        M * cfg_.d_model, 1.0f, /*io_is_f16=*/false);
        }
    }

    // 4. Final RMSNorm on draft rows 1..K (skip row 0 anchor).
    const std::size_t draft_x_off = off_x_ + static_cast<std::size_t>(cfg_.d_model) * (use_f32_res ? sizeof(float) : sizeof(std::uint16_t));
    const std::size_t draft_norm_off = off_norm_ + static_cast<std::size_t>(cfg_.d_model) * sizeof(std::uint16_t);
    if (final_norm_.buf != nullptr) {
        dense_->encode_rmsnorm(enc, sb, draft_x_off, final_norm_.buf, final_norm_.offset,
                               sb, draft_norm_off, K, cfg_.d_model, cfg_.rms_norm_eps,
                               0.0f, /*x_is_f16=*/!use_f32_res, final_norm_.qtype == metal::QuantType::F16,
                               /*out_is_f16=*/true, true);
    }

    // 5. Borrowed target LM head projection -> F32 logits [K, vocab_size].
    const std::size_t lm_in_off = (final_norm_.buf != nullptr) ? draft_norm_off : draft_x_off;
    dense_->encode_linear(enc, target_views_.output_type,
                          target_views_.output_buf, target_views_.output_offset,
                          sb, lm_in_off,
                          sb, off_logits_,
                          K, cfg_.vocab_size, cfg_.d_model, (final_norm_.buf != nullptr) || !use_f32_res, false);
    if (cfg_.final_logit_softcapping > 0.0f) {
        dense_->encode_softcap(enc, sb, off_logits_, K * cfg_.vocab_size,
                               cfg_.final_logit_softcapping, /*io_is_f16=*/false);
    }

    // 6. GPU unary top-k candidates per draft slot via 40_topk.metal.
    const std::uint32_t top_k = std::min(cfg_.selector_top_k, cfg_.vocab_size);
    for (std::uint32_t s = 0; s < K; ++s) {
        const std::size_t logit_off = off_logits_ + static_cast<std::size_t>(s) * cfg_.vocab_size * sizeof(float);
        const std::size_t cand_off = off_topk_cand_ + static_cast<std::size_t>(s) * top_k * sizeof(metal::TopKCandidate);
        dense_->encode_topk(enc, sb, logit_off, sb, cand_off, sb, off_topk_scratch_,
                            cfg_.vocab_size, top_k, false);
    }

    dense_->end_compute_encoder(enc);
    const double gpu_ms = dense_->commit_and_wait_gpu_ms(cb);

    // 7. CPU low-rank pairwise path selector (< 0.1 ms for K <= 7).
    const auto t0 = std::chrono::steady_clock::now();
    const auto* cand_ptr = reinterpret_cast<const metal::TopKCandidate*>(
        static_cast<const std::uint8_t*>(scratch_buf_.contents()) + off_topk_cand_);
    const std::span<const metal::TopKCandidate> cand_span(cand_ptr, static_cast<std::size_t>(K) * top_k);

    std::vector<float> ctx_gates;
    const std::uint32_t rank = cfg_.selector_rank;
    if (!selector_h_.empty() && rank > 0u &&
        selector_h_.size() >= static_cast<std::size_t>(cfg_.d_model) * rank) {
        ctx_gates.assign(static_cast<std::size_t>(K) * rank, 0.0f);
        const auto* h_ptr = reinterpret_cast<const _Float16*>(
            static_cast<const std::uint8_t*>(scratch_buf_.contents()) + lm_in_off);
        const auto* w_ptr = reinterpret_cast<const _Float16*>(selector_h_.data());
        for (std::uint32_t s = 0; s < K; ++s) {
            const _Float16* h_row = h_ptr + static_cast<std::size_t>(s) * cfg_.d_model;
            float* g_row = ctx_gates.data() + static_cast<std::size_t>(s) * rank;
            // HF layout: candidate_selector.hidden_projection.weight is [rank, d_model] row-major.
            for (std::uint32_t r = 0; r < rank; ++r) {
                const _Float16* w_row = w_ptr + static_cast<std::size_t>(r) * cfg_.d_model;
                float acc = 0.0f;
                std::uint32_t d = 0u;
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                float32x4_t acc0 = vdupq_n_f32(0.0f);
                float32x4_t acc1 = vdupq_n_f32(0.0f);
                for (; d + 8u <= cfg_.d_model; d += 8u) {
                    const float16x8_t hv = vld1q_f16(reinterpret_cast<const __fp16*>(h_row + d));
                    const float16x8_t wv = vld1q_f16(reinterpret_cast<const __fp16*>(w_row + d));
                    acc0 = vfmaq_f32(acc0, vcvt_f32_f16(vget_low_f16(hv)), vcvt_f32_f16(vget_low_f16(wv)));
                    acc1 = vfmaq_f32(acc1, vcvt_f32_f16(vget_high_f16(hv)), vcvt_f32_f16(vget_high_f16(wv)));
                }
                acc = vaddvq_f32(vaddq_f32(acc0, acc1));
#endif
                for (; d < cfg_.d_model; ++d) {
                    acc += static_cast<float>(h_row[d]) * static_cast<float>(w_row[d]);
                }
                g_row[r] = acc;
            }
        }
    }

    // Inline FP16->F32 pairwise transition walk (touches only K * top_k rows of A/B).
    const bool do_sample = (sampling != nullptr && sampling->temperature > 0.0f && rng != nullptr);
    DFlash2DraftResult out;
    out.tokens.resize(K);
    out.unary_top_logits.resize(K);
    if (do_sample) {
        out.slot_probs.resize(K);
    }
    const bool has_pairwise = (rank > 0u &&
                               selector_a_.size() >= static_cast<std::size_t>(cfg_.vocab_size) * rank &&
                               selector_b_.size() >= static_cast<std::size_t>(cfg_.vocab_size) * rank);
    const bool has_gate = (ctx_gates.size() >= static_cast<std::size_t>(K) * rank);
    const auto* a_f16 = reinterpret_cast<const _Float16*>(selector_a_.data());
    const auto* b_f16 = reinterpret_cast<const _Float16*>(selector_b_.data());
    std::vector<float> gated_a(has_pairwise ? rank : 0u);
    std::vector<metal::TopKCandidate> slot_scored;
    std::vector<std::int32_t> draft_recent;
    if (do_sample) {
        slot_scored.resize(top_k);
        const std::size_t keep_recent = sampling->repeat_last_n;
        if (keep_recent > 0 && !recent_tokens.empty()) {
            const std::size_t start = recent_tokens.size() > keep_recent
                                          ? (recent_tokens.size() - keep_recent)
                                          : 0;
            draft_recent.assign(recent_tokens.begin() + static_cast<std::ptrdiff_t>(start),
                                recent_tokens.end());
            draft_recent.reserve(draft_recent.size() + K);
        }
    }
    std::uint32_t prev_id = static_cast<std::uint32_t>(std::max<std::int32_t>(0, anchor_token));
    for (std::uint32_t slot = 0; slot < K; ++slot) {
        const metal::TopKCandidate* slot_cands = cand_span.data() + static_cast<std::size_t>(slot) * top_k;
        if (!has_pairwise || prev_id >= cfg_.vocab_size) {
            if (do_sample) {
                auto q_dist = Sampler::compute_distribution(
                    std::span<const metal::TopKCandidate>(slot_cands, top_k),
                    *sampling, draft_recent);
                const std::int32_t chosen = Sampler::sample_from_distribution(q_dist, *rng);
                out.tokens[slot] = chosen;
                float u_logit = slot_cands[0].logit;
                for (std::uint32_t c = 0; c < top_k; ++c) {
                    if (static_cast<std::int32_t>(slot_cands[c].token_id) == chosen) {
                        u_logit = slot_cands[c].logit;
                        break;
                    }
                }
                out.unary_top_logits[slot] = u_logit;
                out.slot_probs[slot] = std::move(q_dist);
                prev_id = static_cast<std::uint32_t>(std::max<std::int32_t>(0, chosen));
                if (sampling->repeat_last_n > 0) {
                    draft_recent.push_back(chosen);
                }
            } else {
                out.tokens[slot] = static_cast<std::int32_t>(slot_cands[0].token_id);
                out.unary_top_logits[slot] = slot_cands[0].logit;
                prev_id = slot_cands[0].token_id;
            }
            continue;
        }
        const _Float16* a_row = a_f16 + static_cast<std::size_t>(prev_id) * rank;
        if (has_gate) {
            const float* g_row = ctx_gates.data() + static_cast<std::size_t>(slot) * rank;
            for (std::uint32_t r = 0; r < rank; ++r) {
                gated_a[r] = static_cast<float>(a_row[r]) * g_row[r];
            }
        } else {
            for (std::uint32_t r = 0; r < rank; ++r) {
                gated_a[r] = static_cast<float>(a_row[r]);
            }
        }
        if (do_sample) {
            for (std::uint32_t c = 0; c < top_k; ++c) {
                const std::uint32_t cid = slot_cands[c].token_id;
                float trans = 0.0f;
                if (cid < cfg_.vocab_size) {
                    const _Float16* b_row = b_f16 + static_cast<std::size_t>(cid) * rank;
                    for (std::uint32_t r = 0; r < rank; ++r) {
                        trans += gated_a[r] * static_cast<float>(b_row[r]);
                    }
                }
                slot_scored[c] = {slot_cands[c].logit + trans, cid};
            }
            auto q_dist = Sampler::compute_distribution(slot_scored, *sampling, draft_recent);
            const std::int32_t chosen = Sampler::sample_from_distribution(q_dist, *rng);
            out.tokens[slot] = chosen;
            float u_logit = slot_cands[0].logit;
            for (std::uint32_t c = 0; c < top_k; ++c) {
                if (static_cast<std::int32_t>(slot_cands[c].token_id) == chosen) {
                    u_logit = slot_cands[c].logit;
                    break;
                }
            }
            out.unary_top_logits[slot] = u_logit;
            out.slot_probs[slot] = std::move(q_dist);
            prev_id = static_cast<std::uint32_t>(std::max<std::int32_t>(0, chosen));
            if (sampling->repeat_last_n > 0) {
                draft_recent.push_back(chosen);
            }
        } else {
            float best_score = -std::numeric_limits<float>::infinity();
            std::uint32_t best_idx = 0u;
            for (std::uint32_t c = 0; c < top_k; ++c) {
                const std::uint32_t cid = slot_cands[c].token_id;
                float trans = 0.0f;
                if (cid < cfg_.vocab_size) {
                    const _Float16* b_row = b_f16 + static_cast<std::size_t>(cid) * rank;
                    for (std::uint32_t r = 0; r < rank; ++r) {
                        trans += gated_a[r] * static_cast<float>(b_row[r]);
                    }
                }
                const float total = slot_cands[c].logit + trans;
                if (total > best_score || (total == best_score && cid < slot_cands[best_idx].token_id)) {
                    best_score = total;
                    best_idx = c;
                }
            }
            out.tokens[slot] = static_cast<std::int32_t>(slot_cands[best_idx].token_id);
            out.unary_top_logits[slot] = slot_cands[best_idx].logit;
            prev_id = slot_cands[best_idx].token_id;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double sel_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    out.draft_gpu_ms = gpu_ms;
    out.selector_cpu_ms = sel_ms;
    return out;
}

void validate_target_views(const SharedTargetViews& target_views, const DFlash2Config& cfg) {
    if (!target_views.valid()) {
        throw std::invalid_argument("DFlash2Runner: invalid SharedTargetViews");
    }
    if (target_views.vocab_size != cfg.vocab_size) {
        throw std::invalid_argument(
            "DFlash2Runner: vocab_size mismatch between drafter checkpoint (" +
            std::to_string(cfg.vocab_size) + ") and target model (" +
            std::to_string(target_views.vocab_size) + ")");
    }
    if (target_views.d_model != cfg.d_model) {
        throw std::invalid_argument(
            "DFlash2Runner: d_model mismatch between drafter checkpoint (" +
            std::to_string(cfg.d_model) + ") and target model (" +
            std::to_string(target_views.d_model) + ")");
    }
}

void validate_selector_shape(const weights::TensorDescriptor& desc,
                             std::string_view label,
                             std::uint64_t expect_ne0,
                             std::uint64_t expect_ne1) {
    if (desc.n_dims != 2u || desc.dims[0] != expect_ne0 || desc.dims[1] != expect_ne1) {
        const std::string actual =
            desc.n_dims >= 2u
                ? ("[" + std::to_string(desc.dims[0]) + ", " + std::to_string(desc.dims[1]) + "]")
                : (std::to_string(desc.n_dims) + "D");
        throw std::invalid_argument(
            "DFlash2Runner: selector " + std::string(label) + " shape mismatch (got " + actual +
            ", expected GGML [" + std::to_string(expect_ne0) + ", " + std::to_string(expect_ne1) +
            "])");
    }
}

} // namespace m1infer::core
