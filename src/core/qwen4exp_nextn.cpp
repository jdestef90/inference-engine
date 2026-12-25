#include <m1infer/core/qwen4exp_nextn.hpp>

#include <m1infer/core/expert_streamed.hpp>
#include <m1infer/core/quant_utils.hpp>
#include <m1infer/core/runner_common.hpp>
#include <m1infer/weights/file_io.hpp>

#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace m1infer::core {

namespace {

using Clock = std::chrono::steady_clock;

inline float sigmoid_f32(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float silu_f32(float x) { return x * sigmoid_f32(x); }

struct ScopedNextnFd {
    int fd = -1;
    explicit ScopedNextnFd(const std::filesystem::path& p) : fd(::open(p.c_str(), O_RDONLY)) {
        if (fd < 0) {
            throw std::runtime_error("Qwen4ExpNextnHead: failed to open shard " + p.string());
        }
    }
    ~ScopedNextnFd() {
        if (fd >= 0) ::close(fd);
    }
    ScopedNextnFd(const ScopedNextnFd&) = delete;
    ScopedNextnFd& operator=(const ScopedNextnFd&) = delete;
};

std::vector<float> rmsnorm_f32(std::span<const float> x, std::span<const float> w, float eps) {
    const std::size_t n = x.size();
    double ss = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double v = x[i];
        ss += v * v;
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(n) + eps));
    std::vector<float> out(n);
    for (std::size_t i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
    return out;
}

std::vector<float> grouped_rmsnorm_f32(std::span<const float> x, std::span<const float> w,
                                       std::uint32_t hc, std::uint32_t d, float eps) {
    std::vector<float> out(static_cast<std::size_t>(hc) * d);
    for (std::uint32_t s = 0; s < hc; ++s) {
        double ss = 0.0;
        for (std::uint32_t i = 0; i < d; ++i) {
            const double v = x[s * d + i];
            ss += v * v;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(d) + eps));
        for (std::uint32_t i = 0; i < d; ++i) {
            out[s * d + i] = x[s * d + i] * inv * w[s * d + i];
        }
    }
    return out;
}

std::vector<float> matvec_f32(const std::vector<float>& w, std::uint32_t rows,
                              std::uint32_t cols, std::span<const float> x) {
    std::vector<float> out(rows, 0.0f);
    if (rows == 0 || cols == 0) return out;
    cblas_sgemv(CblasRowMajor, CblasNoTrans, static_cast<int>(rows), static_cast<int>(cols),
                1.0f, w.data(), static_cast<int>(cols), x.data(), 1, 0.0f, out.data(), 1);
    return out;
}

struct NextnHcMix {
    std::vector<float> mixed; // [d]
    std::vector<float> coeff; // [hc]
};

NextnHcMix nextn_hc_mix(std::span<const float> x, const std::vector<float>& norm,
                        const std::vector<float>& down, const std::vector<float>& up,
                        std::uint32_t down_out, std::uint32_t hc, std::uint32_t d,
                        std::uint32_t low_rank, float eps) {
    const std::uint32_t H = hc * d;
    const bool has_inject = down_out > low_rank;
    const auto xn = grouped_rmsnorm_f32(x, norm, hc, d, eps);
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const auto lo_inject = matvec_f32(down, down_out, H, xn);
    std::vector<float> lo(low_rank);
    for (std::uint32_t i = 0; i < low_rank; ++i) lo[i] = silu_f32(lo_inject[i] * inv_hc);
    const auto gate = matvec_f32(up, H, low_rank, lo);

    NextnHcMix out;
    out.mixed.assign(d, 0.0f);
    for (std::uint32_t s = 0; s < hc; ++s) {
        for (std::uint32_t i = 0; i < d; ++i) {
            out.mixed[i] += xn[s * d + i] * sigmoid_f32(gate[s * d + i]) * inv_hc;
        }
    }
    out.coeff.resize(hc);
    for (std::uint32_t s = 0; s < hc; ++s) {
        const float inj = has_inject ? lo_inject[low_rank + s] * inv_hc : 0.0f;
        out.coeff[s] = 2.0f * sigmoid_f32(inj);
    }
    return out;
}

void nextn_hc_combine(std::span<const float> coeff, std::span<const float> block_out,
                      std::uint32_t hc, std::uint32_t d, std::vector<float>& streams) {
    for (std::uint32_t s = 0; s < hc; ++s) {
        const float c = coeff[s];
        for (std::uint32_t i = 0; i < d; ++i) {
            streams[s * d + i] += block_out[i] * c;
        }
    }
}

void apply_rope_neox_f32(float* vec, std::uint32_t n_heads, std::uint32_t d_head,
                         std::uint32_t rot_dim, std::uint32_t pos, float freq_base) {
    const std::uint32_t half = rot_dim / 2;
    for (std::uint32_t h = 0; h < n_heads; ++h) {
        float* head = vec + static_cast<std::size_t>(h) * d_head;
        for (std::uint32_t i = 0; i < half; ++i) {
            const float freq =
                std::pow(freq_base, -static_cast<float>(2 * i) / static_cast<float>(rot_dim));
            const float angle = static_cast<float>(pos) * freq;
            const float c = std::cos(angle);
            const float s = std::sin(angle);
            const float x0 = head[i];
            const float x1 = head[i + half];
            head[i] = x0 * c - x1 * s;
            head[i + half] = x0 * s + x1 * c;
        }
    }
}

// Reads one routed expert's gate/up/down FP32 weights for the nextn layer
// without touching Qwen4ExpWeights::expert_layout (which intentionally rejects
// nextn layers for trunk invariants). Works identically over WeightPack
// (both raw GGUF and .m1pack) and standalone GgufFile bindings.
// Reuses caller-provided scratch buffers to avoid per-expert mmap/munmap churn.
void read_nextn_expert_into(const Qwen4ExpWeights& weights,
                            std::uint32_t layer_idx,
                            std::uint32_t expert_id,
                            std::vector<std::uint8_t>& raw_buf,
                            std::vector<float>& gate_buf,
                            std::vector<float>& up_buf,
                            std::vector<float>& down_buf) {
    const auto& cfg = weights.config();
    if (expert_id >= cfg.n_experts) {
        throw std::out_of_range("Qwen4ExpNextnHead: expert id out of range");
    }
    const std::size_t elems = static_cast<std::size_t>(cfg.d_model) * cfg.expert_ff;
    gate_buf.resize(elems);
    up_buf.resize(elems);
    down_buf.resize(elems);

    if (const auto* pack = weights.pack(); pack != nullptr) {
        const weights::ExpertExtent* ext = pack->find_expert(layer_idx, expert_id);
        if (ext == nullptr) {
            throw std::runtime_error("Qwen4ExpNextnHead: WeightPack expert extent missing for layer " +
                                     std::to_string(layer_idx));
        }
        raw_buf.resize(static_cast<std::size_t>(ext->aligned_size));
        pack->read_expert(layer_idx, expert_id, raw_buf.data(), raw_buf.size());
        dequantize_to_f32(ext->gate_type, raw_buf.data() + ext->gate_offset, gate_buf.data(), elems);
        const std::uint64_t up_off = ext->is_fused_gate_up
                                         ? (ext->gate_offset + ext->gate_size / 2)
                                         : ext->up_offset;
        dequantize_to_f32(ext->up_type, raw_buf.data() + up_off, up_buf.data(), elems);
        dequantize_to_f32(ext->down_type, raw_buf.data() + ext->down_offset, down_buf.data(), elems);
        return;
    }

    const std::string p = "blk." + std::to_string(layer_idx) + ".";
    const Qwen4ExpTensorRef* gate_t = weights.find(p + "ffn_gate_up_exps.weight");
    const bool fused = gate_t != nullptr;
    if (!fused) gate_t = weights.find(p + "ffn_gate_exps.weight");
    const Qwen4ExpTensorRef* up_t = fused ? gate_t : weights.find(p + "ffn_up_exps.weight");
    const Qwen4ExpTensorRef* down_t = weights.find(p + "ffn_down_exps.weight");
    if (gate_t == nullptr || up_t == nullptr || down_t == nullptr) {
        throw std::runtime_error("Qwen4ExpNextnHead: expert tensors missing for layer " +
                                 std::to_string(layer_idx));
    }

    const std::uint64_t gate_stride = gate_t->byte_size / cfg.n_experts;
    const std::uint64_t gate_bytes = fused ? gate_stride / 2 : gate_stride;
    const std::uint64_t up_stride = up_t->byte_size / cfg.n_experts;
    const std::uint64_t up_bytes = fused ? (gate_stride - gate_bytes) : up_stride;
    const std::uint64_t down_stride = down_t->byte_size / cfg.n_experts;

    {
        ScopedNextnFd fd(weights.gguf().shard_path(gate_t->shard));
        raw_buf.resize(static_cast<std::size_t>(gate_bytes));
        weights::pread_exact_or_throw(fd.fd, raw_buf.data(), gate_bytes,
                                      gate_t->file_offset + expert_id * gate_stride,
                                      "Qwen4ExpNextnHead");
        dequantize_to_f32(gate_t->type, raw_buf.data(), gate_buf.data(), elems);
    }
    {
        ScopedNextnFd fd(weights.gguf().shard_path(up_t->shard));
        raw_buf.resize(static_cast<std::size_t>(up_bytes));
        const std::uint64_t extra = fused ? gate_bytes : 0;
        weights::pread_exact_or_throw(fd.fd, raw_buf.data(), up_bytes,
                                      up_t->file_offset + expert_id * up_stride + extra,
                                      "Qwen4ExpNextnHead");
        dequantize_to_f32(up_t->type, raw_buf.data(), up_buf.data(), elems);
    }
    {
        ScopedNextnFd fd(weights.gguf().shard_path(down_t->shard));
        raw_buf.resize(static_cast<std::size_t>(down_stride));
        weights::pread_exact_or_throw(fd.fd, raw_buf.data(), down_stride,
                                      down_t->file_offset + expert_id * down_stride,
                                      "Qwen4ExpNextnHead");
        dequantize_to_f32(down_t->type, raw_buf.data(), down_buf.data(), elems);
    }
}

Qwen4ExpExpertWeights read_nextn_expert(const Qwen4ExpWeights& weights,
                                        std::uint32_t layer_idx,
                                        std::uint32_t expert_id) {
    Qwen4ExpExpertWeights out;
    std::vector<std::uint8_t> raw;
    read_nextn_expert_into(weights, layer_idx, expert_id, raw, out.gate, out.up, out.down);
    return out;
}

// ---------------------------------------------------------------------------
// Independent naive scalar FP64-accumulated reference helpers (no BLAS)
// ---------------------------------------------------------------------------

std::vector<float> ref_scalar_matvec(const std::vector<float>& w, std::uint32_t rows,
                                     std::uint32_t cols, std::span<const float> x) {
    std::vector<float> out(rows, 0.0f);
    for (std::uint32_t r = 0; r < rows; ++r) {
        double acc = 0.0;
        const float* row = w.data() + static_cast<std::size_t>(r) * cols;
        for (std::uint32_t c = 0; c < cols; ++c) {
            acc += static_cast<double>(row[c]) * static_cast<double>(x[c]);
        }
        out[r] = static_cast<float>(acc);
    }
    return out;
}

NextnHcMix ref_scalar_hc_mix(const Qwen4ExpWeights& weights,
                             const std::string& norm_name,
                             const std::string& down_name,
                             const std::string& up_name,
                             std::span<const float> x,
                             std::uint32_t hc, std::uint32_t d,
                             std::uint32_t low_rank, float eps) {
    const auto norm = weights.read_f32(norm_name);
    const auto down = weights.read_f32(down_name);
    const auto up = weights.read_f32(up_name);
    const auto* down_t = weights.find(down_name);
    const std::uint32_t down_out = static_cast<std::uint32_t>(down_t->dims[1]);
    const std::uint32_t H = hc * d;
    const bool has_inject = down_out > low_rank;

    std::vector<float> xn(H);
    for (std::uint32_t s = 0; s < hc; ++s) {
        double ss = 0.0;
        for (std::uint32_t i = 0; i < d; ++i) {
            const double v = x[s * d + i];
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(d) + static_cast<double>(eps));
        for (std::uint32_t i = 0; i < d; ++i) {
            xn[s * d + i] = static_cast<float>(static_cast<double>(x[s * d + i]) * inv * norm[s * d + i]);
        }
    }

    const double inv_hc = 1.0 / static_cast<double>(hc);
    const auto li = ref_scalar_matvec(down, down_out, H, xn);
    std::vector<float> lo(low_rank);
    for (std::uint32_t i = 0; i < low_rank; ++i) {
        const double z = static_cast<double>(li[i]) * inv_hc;
        lo[i] = static_cast<float>(z / (1.0 + std::exp(-z)));
    }
    const auto gate = ref_scalar_matvec(up, H, low_rank, lo);

    NextnHcMix out;
    out.mixed.assign(d, 0.0f);
    for (std::uint32_t i = 0; i < d; ++i) {
        double acc = 0.0;
        for (std::uint32_t s = 0; s < hc; ++s) {
            const double g = 1.0 / (1.0 + std::exp(-static_cast<double>(gate[s * d + i])));
            acc += static_cast<double>(xn[s * d + i]) * g * inv_hc;
        }
        out.mixed[i] = static_cast<float>(acc);
    }
    out.coeff.resize(hc);
    for (std::uint32_t s = 0; s < hc; ++s) {
        const double inj = has_inject ? static_cast<double>(li[low_rank + s]) * inv_hc : 0.0;
        out.coeff[s] = static_cast<float>(2.0 / (1.0 + std::exp(-inj)));
    }
    return out;
}

} // namespace

const char* qwen4exp_nextn_formula_name(Qwen4ExpNextnInputFormula formula) {
    switch (formula) {
        case Qwen4ExpNextnInputFormula::PerStream_EH_GroupedNorm: return "per_stream_eh_grouped";
        case Qwen4ExpNextnInputFormula::PerStream_HE_GroupedNorm: return "per_stream_he_grouped";
        case Qwen4ExpNextnInputFormula::PerStream_EH_GlobalNorm: return "per_stream_eh_global";
        case Qwen4ExpNextnInputFormula::PerStream_HE_GlobalNorm: return "per_stream_he_global";
        case Qwen4ExpNextnInputFormula::MeanStreams_EH_GroupedNorm: return "mean_eh_grouped";
        case Qwen4ExpNextnInputFormula::MeanStreams_HE_GroupedNorm: return "mean_he_grouped";
        case Qwen4ExpNextnInputFormula::SumStreams_EH_GroupedNorm: return "sum_eh_grouped";
        case Qwen4ExpNextnInputFormula::SumStreams_HE_GroupedNorm: return "sum_he_grouped";
        case Qwen4ExpNextnInputFormula::MeanStreams_EH_GlobalNorm: return "mean_eh_global";
        case Qwen4ExpNextnInputFormula::MeanStreams_HE_GlobalNorm: return "mean_he_global";
        case Qwen4ExpNextnInputFormula::HcHeadMix_EH: return "hc_head_mix_eh";
        case Qwen4ExpNextnInputFormula::HcHeadMix_HE: return "hc_head_mix_he";
    }
    return "unknown";
}

void Qwen4ExpNextnState::allocate(std::uint32_t max_seq_len, std::uint32_t n_kv_heads,
                                  std::uint32_t d_head) {
    const std::size_t n = static_cast<std::size_t>(max_seq_len) * n_kv_heads * d_head;
    k_cache.assign(n, 0.0f);
    v_cache.assign(n, 0.0f);
    n_tokens = 0;
}

void Qwen4ExpNextnState::reset() {
    std::fill(k_cache.begin(), k_cache.end(), 0.0f);
    std::fill(v_cache.begin(), v_cache.end(), 0.0f);
    n_tokens = 0;
}

Qwen4ExpNextnHead::Qwen4ExpNextnHead(const Qwen4ExpWeights& weights,
                                     Qwen4ExpNextnInputFormula formula,
                                     const std::uint8_t* external_output_raw)
    : weights_(weights), cfg_(weights.config()), formula_(formula) {
    if (cfg_.nextn_predict_layers == 0) {
        throw std::runtime_error("Qwen4ExpNextnHead: model has no nextn MTP layer");
    }
    layer_idx_ = cfg_.trunk_layer_count();
    prefix_ = "blk." + std::to_string(layer_idx_) + ".";

    enorm_ = weights_.read_f32(prefix_ + "nextn.enorm.weight");
    hnorm_ = weights_.read_f32(prefix_ + "nextn.hnorm.weight");
    eh_proj_ = weights_.read_f32(prefix_ + "nextn.eh_proj.weight");
    hc_head_norm_ = weights_.read_f32(prefix_ + "nextn.hc_head_norm.weight");
    hc_head_down_ = weights_.read_f32(prefix_ + "nextn.hc_head_down.weight");
    hc_head_up_ = weights_.read_f32(prefix_ + "nextn.hc_head_up.weight");

    const auto* out_t = weights_.find("output.weight");
    if (out_t == nullptr) {
        throw std::runtime_error("Qwen4ExpNextnHead: output.weight not bound");
    }
    output_type_ = out_t->type;
    output_row_bytes_ = out_t->byte_size / cfg_.vocab_size;
    if (external_output_raw != nullptr) {
        output_raw_ptr_ = external_output_raw;
    } else {
        owned_output_raw_ = weights_.read_raw("output.weight");
        output_raw_ptr_ = owned_output_raw_.data();
    }

    has_body_ = weights_.find(prefix_ + "attn_q.weight") != nullptr &&
                weights_.find(prefix_ + "attn_k.weight") != nullptr &&
                weights_.find(prefix_ + "attn_v.weight") != nullptr &&
                weights_.find(prefix_ + "attn_output.weight") != nullptr &&
                weights_.find(prefix_ + "hc_attn_norm.weight") != nullptr &&
                weights_.find(prefix_ + "hc_ffn_norm.weight") != nullptr &&
                weights_.find(prefix_ + "ffn_gate_inp.weight") != nullptr;

    if (has_body_) {
        const auto* wq_t = weights_.find(prefix_ + "attn_q.weight");
        const std::uint64_t expected_q_out =
            2ULL * static_cast<std::uint64_t>(cfg_.n_q_heads) * cfg_.d_head;
        if (wq_t->dims[0] != cfg_.d_model || wq_t->dims[1] != expected_q_out) {
            throw std::runtime_error(
                "Qwen4ExpNextnHead: " + prefix_ + "attn_q.weight must have shape [d_model, 2*q_dim]");
        }

        hc_attn_norm_ = weights_.read_f32(prefix_ + "hc_attn_norm.weight");
        hc_attn_down_ = weights_.read_f32(prefix_ + "hc_attn_down_inject.weight");
        hc_attn_up_ = weights_.read_f32(prefix_ + "hc_attn_up.weight");
        hc_attn_down_out_ = static_cast<std::uint32_t>(
            weights_.find(prefix_ + "hc_attn_down_inject.weight")->dims[1]);

        hc_ffn_norm_ = weights_.read_f32(prefix_ + "hc_ffn_norm.weight");
        hc_ffn_down_ = weights_.read_f32(prefix_ + "hc_ffn_down_inject.weight");
        hc_ffn_up_ = weights_.read_f32(prefix_ + "hc_ffn_up.weight");
        hc_ffn_down_out_ = static_cast<std::uint32_t>(
            weights_.find(prefix_ + "hc_ffn_down_inject.weight")->dims[1]);

        wq_ = weights_.read_f32(prefix_ + "attn_q.weight");
        wk_ = weights_.read_f32(prefix_ + "attn_k.weight");
        wv_ = weights_.read_f32(prefix_ + "attn_v.weight");
        wo_ = weights_.read_f32(prefix_ + "attn_output.weight");
        q_norm_ = weights_.read_f32(prefix_ + "attn_q_norm.weight");
        k_norm_ = weights_.read_f32(prefix_ + "attn_k_norm.weight");

        router_ = weights_.read_f32(prefix_ + "ffn_gate_inp.weight");
        shexp_gate_inp_ = weights_.read_f32(prefix_ + "ffn_gate_inp_shexp.weight");
        shexp_gate_ = weights_.read_f32(prefix_ + "ffn_gate_shexp.weight");
        shexp_up_ = weights_.read_f32(prefix_ + "ffn_up_shexp.weight");
        shexp_down_ = weights_.read_f32(prefix_ + "ffn_down_shexp.weight");
    }
}

Qwen4ExpNextnState Qwen4ExpNextnHead::create_state(std::uint32_t max_seq_len) const {
    Qwen4ExpNextnState st;
    st.allocate(max_seq_len, cfg_.n_kv_heads, cfg_.d_head);
    return st;
}

std::vector<float> Qwen4ExpNextnHead::project_input_cpu(
    std::span<const float> h_streams, std::span<const float> token_embd) const {
    const std::uint32_t hc = cfg_.hyper_connection_count;
    const std::uint32_t d = cfg_.d_model;
    if (h_streams.size() != static_cast<std::size_t>(hc) * d || token_embd.size() != d) {
        throw std::invalid_argument("Qwen4ExpNextnHead::project_input_cpu: shape mismatch");
    }

    const auto e_n = rmsnorm_f32(token_embd, enorm_, cfg_.rms_norm_eps);

    auto concat_and_proj = [&](std::span<const float> h_d, bool e_first) -> std::vector<float> {
        std::vector<float> cat(static_cast<std::size_t>(2) * d);
        if (e_first) {
            std::copy(e_n.begin(), e_n.end(), cat.begin());
            std::copy(h_d.begin(), h_d.end(), cat.begin() + d);
        } else {
            std::copy(h_d.begin(), h_d.end(), cat.begin());
            std::copy(e_n.begin(), e_n.end(), cat.begin() + d);
        }
        return matvec_f32(eh_proj_, d, 2 * d, cat);
    };

    switch (formula_) {
        case Qwen4ExpNextnInputFormula::PerStream_EH_GroupedNorm:
        case Qwen4ExpNextnInputFormula::PerStream_HE_GroupedNorm:
        case Qwen4ExpNextnInputFormula::PerStream_EH_GlobalNorm:
        case Qwen4ExpNextnInputFormula::PerStream_HE_GlobalNorm: {
            const bool global_norm =
                formula_ == Qwen4ExpNextnInputFormula::PerStream_EH_GlobalNorm ||
                formula_ == Qwen4ExpNextnInputFormula::PerStream_HE_GlobalNorm;
            const bool e_first =
                formula_ == Qwen4ExpNextnInputFormula::PerStream_EH_GroupedNorm ||
                formula_ == Qwen4ExpNextnInputFormula::PerStream_EH_GlobalNorm;
            const auto h_n = global_norm
                                 ? rmsnorm_f32(h_streams, hnorm_, cfg_.rms_norm_eps)
                                 : grouped_rmsnorm_f32(h_streams, hnorm_, hc, d, cfg_.rms_norm_eps);
            std::vector<float> streams(static_cast<std::size_t>(hc) * d);
            for (std::uint32_t s = 0; s < hc; ++s) {
                const auto proj = concat_and_proj(
                    std::span<const float>(h_n.data() + static_cast<std::size_t>(s) * d, d),
                    e_first);
                std::copy(proj.begin(), proj.end(),
                          streams.begin() + static_cast<std::ptrdiff_t>(s * d));
            }
            return streams;
        }
        case Qwen4ExpNextnInputFormula::MeanStreams_EH_GroupedNorm:
        case Qwen4ExpNextnInputFormula::MeanStreams_HE_GroupedNorm:
        case Qwen4ExpNextnInputFormula::SumStreams_EH_GroupedNorm:
        case Qwen4ExpNextnInputFormula::SumStreams_HE_GroupedNorm:
        case Qwen4ExpNextnInputFormula::MeanStreams_EH_GlobalNorm:
        case Qwen4ExpNextnInputFormula::MeanStreams_HE_GlobalNorm:
        case Qwen4ExpNextnInputFormula::HcHeadMix_EH:
        case Qwen4ExpNextnInputFormula::HcHeadMix_HE: {
            std::vector<float> h_vec(d, 0.0f);
            bool e_first = true;
            if (formula_ == Qwen4ExpNextnInputFormula::HcHeadMix_EH ||
                formula_ == Qwen4ExpNextnInputFormula::HcHeadMix_HE) {
                h_vec = mix_head_cpu(h_streams);
                e_first = (formula_ == Qwen4ExpNextnInputFormula::HcHeadMix_EH);
            } else {
                const bool global_norm =
                    formula_ == Qwen4ExpNextnInputFormula::MeanStreams_EH_GlobalNorm ||
                    formula_ == Qwen4ExpNextnInputFormula::MeanStreams_HE_GlobalNorm;
                const bool sum_streams =
                    formula_ == Qwen4ExpNextnInputFormula::SumStreams_EH_GroupedNorm ||
                    formula_ == Qwen4ExpNextnInputFormula::SumStreams_HE_GroupedNorm;
                e_first =
                    formula_ == Qwen4ExpNextnInputFormula::MeanStreams_EH_GroupedNorm ||
                    formula_ == Qwen4ExpNextnInputFormula::SumStreams_EH_GroupedNorm ||
                    formula_ == Qwen4ExpNextnInputFormula::MeanStreams_EH_GlobalNorm;
                const auto h_n =
                    global_norm
                        ? rmsnorm_f32(h_streams, hnorm_, cfg_.rms_norm_eps)
                        : grouped_rmsnorm_f32(h_streams, hnorm_, hc, d, cfg_.rms_norm_eps);
                const float scale = sum_streams ? 1.0f : (1.0f / static_cast<float>(hc));
                for (std::uint32_t s = 0; s < hc; ++s) {
                    for (std::uint32_t i = 0; i < d; ++i) {
                        h_vec[i] += h_n[s * d + i] * scale;
                    }
                }
            }
            const auto proj = concat_and_proj(h_vec, e_first);
            std::vector<float> streams(static_cast<std::size_t>(hc) * d);
            for (std::uint32_t s = 0; s < hc; ++s) {
                std::copy(proj.begin(), proj.end(),
                          streams.begin() + static_cast<std::ptrdiff_t>(s * d));
            }
            return streams;
        }
    }
    throw std::invalid_argument("Qwen4ExpNextnHead::project_input_cpu: unknown formula");
}

std::vector<float> Qwen4ExpNextnHead::forward_streams_cpu(
    std::span<const float> h_streams, std::span<const float> token_embd,
    std::uint32_t pos, Qwen4ExpNextnState& state) const {
    if (!has_body_) {
        throw std::runtime_error("Qwen4ExpNextnHead::forward_streams_cpu: body tensors absent");
    }
    const std::uint32_t hc = cfg_.hyper_connection_count;
    const std::uint32_t d = cfg_.d_model;
    const std::uint32_t nq = cfg_.n_q_heads;
    const std::uint32_t nkv = cfg_.n_kv_heads;
    const std::uint32_t dh = cfg_.d_head;
    const std::uint32_t q_dim = nq * dh;
    const std::uint32_t kv_dim = nkv * dh;
    const std::uint32_t max_pos = static_cast<std::uint32_t>(state.k_cache.size() / kv_dim);
    if (pos >= max_pos) {
        throw std::out_of_range("Qwen4ExpNextnHead::forward_streams_cpu: pos exceeds KV cache");
    }

    std::vector<float> streams = project_input_cpu(h_streams, token_embd);

    // 1. Attention Hyper-Connection mix
    const auto am = nextn_hc_mix(streams, hc_attn_norm_, hc_attn_down_, hc_attn_up_,
                                 hc_attn_down_out_, hc, d, cfg_.hyper_connection_low_rank,
                                 cfg_.rms_norm_eps);

    // 2. Full attention (interleaved Q+gate, per-head Q/K norm, partial NeoX RoPE,
    //    causal GQA, sigmoid output gate, output projection — matching qwen4exp trunk).
    const auto qg = matvec_f32(wq_, 2u * q_dim, d, am.mixed);
    auto k = matvec_f32(wk_, kv_dim, d, am.mixed);
    const auto v = matvec_f32(wv_, kv_dim, d, am.mixed);

    std::vector<float> q(q_dim);
    std::vector<float> gate(q_dim);
    for (std::uint32_t h = 0; h < nq; ++h) {
        for (std::uint32_t i = 0; i < dh; ++i) {
            q[h * dh + i] = qg[h * 2u * dh + i];
            gate[h * dh + i] = qg[h * 2u * dh + dh + i];
        }
        std::span<const float> qs(q.data() + h * dh, dh);
        const auto qn = rmsnorm_f32(qs, q_norm_, cfg_.rms_norm_eps);
        std::copy(qn.begin(), qn.end(), q.begin() + h * dh);
    }
    for (std::uint32_t h = 0; h < nkv; ++h) {
        std::span<const float> ks(k.data() + h * dh, dh);
        const auto kn = rmsnorm_f32(ks, k_norm_, cfg_.rms_norm_eps);
        std::copy(kn.begin(), kn.end(), k.begin() + h * dh);
    }
    apply_rope_neox_f32(q.data(), nq, dh, cfg_.rope_rot_dim, pos, cfg_.rope_freq_base);
    apply_rope_neox_f32(k.data(), nkv, dh, cfg_.rope_rot_dim, pos, cfg_.rope_freq_base);

    std::copy(k.begin(), k.end(), state.k_cache.begin() + static_cast<std::ptrdiff_t>(pos * kv_dim));
    std::copy(v.begin(), v.end(), state.v_cache.begin() + static_cast<std::ptrdiff_t>(pos * kv_dim));
    if (pos + 1 > state.n_tokens) state.n_tokens = pos + 1;

    const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
    const std::uint32_t group = nq / nkv;
    std::vector<float> attn_ctx(q_dim, 0.0f);
    std::vector<float> scores(static_cast<std::size_t>(pos) + 1);
    for (std::uint32_t h = 0; h < nq; ++h) {
        const std::uint32_t kvh = h / group;
        const float* qh = q.data() + h * dh;
        float max_s = -INFINITY;
        for (std::uint32_t t = 0; t <= pos; ++t) {
            const float* kh = state.k_cache.data() + static_cast<std::size_t>(t) * kv_dim + kvh * dh;
            double dot = 0.0;
            for (std::uint32_t i = 0; i < dh; ++i) dot += static_cast<double>(qh[i]) * kh[i];
            scores[t] = static_cast<float>(dot) * scale;
            max_s = std::max(max_s, scores[t]);
        }
        double denom = 0.0;
        for (std::uint32_t t = 0; t <= pos; ++t) {
            scores[t] = std::exp(scores[t] - max_s);
            denom += scores[t];
        }
        const float inv = static_cast<float>(1.0 / denom);
        float* oh = attn_ctx.data() + h * dh;
        for (std::uint32_t t = 0; t <= pos; ++t) {
            const float p = scores[t] * inv;
            const float* vh = state.v_cache.data() + static_cast<std::size_t>(t) * kv_dim + kvh * dh;
            for (std::uint32_t i = 0; i < dh; ++i) oh[i] += p * vh[i];
        }
    }
    for (std::uint32_t i = 0; i < q_dim; ++i) attn_ctx[i] *= sigmoid_f32(gate[i]);
    const auto attn_out = matvec_f32(wo_, d, q_dim, attn_ctx);
    nextn_hc_combine(am.coeff, attn_out, hc, d, streams);

    // 3. FFN Hyper-Connection mix
    const auto fm = nextn_hc_mix(streams, hc_ffn_norm_, hc_ffn_down_, hc_ffn_up_,
                                 hc_ffn_down_out_, hc, d, cfg_.hyper_connection_low_rank,
                                 cfg_.rms_norm_eps);

    // 4. Shared expert
    auto sg = matvec_f32(shexp_gate_, cfg_.shared_ff, d, fm.mixed);
    const auto su = matvec_f32(shexp_up_, cfg_.shared_ff, d, fm.mixed);
    for (std::uint32_t i = 0; i < cfg_.shared_ff; ++i) sg[i] = silu_f32(sg[i]) * su[i];
    auto sh_out = matvec_f32(shexp_down_, d, cfg_.shared_ff, sg);
    double gate_dot = 0.0;
    for (std::uint32_t i = 0; i < d; ++i) {
        gate_dot += static_cast<double>(shexp_gate_inp_[i]) * fm.mixed[i];
    }
    const float sh_scale = sigmoid_f32(static_cast<float>(gate_dot));
    for (std::uint32_t i = 0; i < d; ++i) sh_out[i] *= sh_scale;

    // 5. Routed MoE experts (top-k), reusing member scratch buffers to avoid
    //    per-expert mmap/munmap churn.
    const auto r_logits = matvec_f32(router_, cfg_.n_experts, d, fm.mixed);
    const auto topk = compute_router_topk(r_logits, cfg_.top_k_experts, /*renormalize=*/true);
    std::vector<float> ffn_out = std::move(sh_out);
    std::vector<float> eg(cfg_.expert_ff, 0.0f);
    std::vector<float> eu(cfg_.expert_ff, 0.0f);
    std::vector<float> eo(d, 0.0f);
    for (std::uint32_t k_idx = 0; k_idx < cfg_.top_k_experts; ++k_idx) {
        const std::uint32_t eid = topk.ids[k_idx];
        const float ew = topk.weights[k_idx];
        read_nextn_expert_into(weights_, layer_idx_, eid, expert_raw_scratch_,
                               expert_gate_scratch_, expert_up_scratch_, expert_down_scratch_);
        cblas_sgemv(CblasRowMajor, CblasNoTrans, static_cast<int>(cfg_.expert_ff),
                    static_cast<int>(d), 1.0f, expert_gate_scratch_.data(),
                    static_cast<int>(d), fm.mixed.data(), 1, 0.0f, eg.data(), 1);
        cblas_sgemv(CblasRowMajor, CblasNoTrans, static_cast<int>(cfg_.expert_ff),
                    static_cast<int>(d), 1.0f, expert_up_scratch_.data(),
                    static_cast<int>(d), fm.mixed.data(), 1, 0.0f, eu.data(), 1);
        for (std::uint32_t i = 0; i < cfg_.expert_ff; ++i) eg[i] = silu_f32(eg[i]) * eu[i];
        cblas_sgemv(CblasRowMajor, CblasNoTrans, static_cast<int>(d),
                    static_cast<int>(cfg_.expert_ff), 1.0f, expert_down_scratch_.data(),
                    static_cast<int>(cfg_.expert_ff), eg.data(), 1, 0.0f, eo.data(), 1);
        for (std::uint32_t i = 0; i < d; ++i) ffn_out[i] += ew * eo[i];
    }

    nextn_hc_combine(fm.coeff, ffn_out, hc, d, streams);
    return streams;
}

std::vector<float> Qwen4ExpNextnHead::mix_head_cpu(std::span<const float> streams) const {
    const auto m = nextn_hc_mix(streams, hc_head_norm_, hc_head_down_, hc_head_up_,
                                cfg_.hyper_connection_low_rank,
                                cfg_.hyper_connection_count, cfg_.d_model,
                                cfg_.hyper_connection_low_rank, cfg_.rms_norm_eps);
    return m.mixed;
}

std::vector<float> Qwen4ExpNextnHead::logits_cpu(std::span<const float> streams) const {
    const auto mixed = mix_head_cpu(streams);
    const std::uint32_t d = cfg_.d_model;
    const std::uint32_t vocab = cfg_.vocab_size;
    std::vector<float> logits(vocab);
    constexpr std::uint32_t kChunk = 2048;
    std::vector<float> deq(static_cast<std::size_t>(kChunk) * d);
    for (std::uint32_t r0 = 0; r0 < vocab; r0 += kChunk) {
        const std::uint32_t rn = std::min(kChunk, vocab - r0);
        dequantize_to_f32(output_type_,
                          output_raw_ptr_ + static_cast<std::uint64_t>(r0) * output_row_bytes_,
                          deq.data(), static_cast<std::uint64_t>(rn) * d);
        cblas_sgemv(CblasRowMajor, CblasNoTrans, static_cast<int>(rn), static_cast<int>(d),
                    1.0f, deq.data(), static_cast<int>(d), mixed.data(), 1, 0.0f,
                    logits.data() + r0, 1);
    }
    return logits;
}

std::vector<float> Qwen4ExpNextnHead::forward_logits_cpu(
    std::span<const float> h_streams, std::span<const float> token_embd,
    std::uint32_t pos, Qwen4ExpNextnState& state) const {
    const auto streams = forward_streams_cpu(h_streams, token_embd, pos, state);
    return logits_cpu(streams);
}

std::int32_t Qwen4ExpNextnHead::predict_top1_cpu(
    std::span<const float> h_streams, std::span<const float> token_embd,
    std::uint32_t pos, Qwen4ExpNextnState& state,
    std::vector<float>* out_streams, std::vector<float>* out_logits,
    Qwen4ExpNextnTimings* out_timings) const {
    const auto t0 = Clock::now();
    auto streams = forward_streams_cpu(h_streams, token_embd, pos, state);
    const auto t1 = Clock::now();
    auto logits = logits_cpu(streams);
    const auto t2 = Clock::now();
    if (out_timings != nullptr) {
        out_timings->body_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        out_timings->lm_head_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    }
    std::int32_t best = 0;
    for (std::size_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > logits[best]) best = static_cast<std::int32_t>(i);
    }
    if (out_streams != nullptr) *out_streams = std::move(streams);
    if (out_logits != nullptr) *out_logits = std::move(logits);
    return best;
}

std::vector<float> reference_nextn_forward_logits(
    const Qwen4ExpWeights& weights,
    std::span<const float> h_streams,
    std::span<const float> token_embd,
    std::uint32_t pos,
    Qwen4ExpNextnState& state,
    Qwen4ExpNextnInputFormula formula,
    std::vector<float>* out_streams) {
    const auto& cfg = weights.config();
    if (cfg.nextn_predict_layers == 0) {
        throw std::runtime_error("reference_nextn_forward_logits: model has no nextn MTP layer");
    }
    const std::uint32_t layer_idx = cfg.trunk_layer_count();
    const std::string p = "blk." + std::to_string(layer_idx) + ".";
    const std::uint32_t hc = cfg.hyper_connection_count;
    const std::uint32_t d = cfg.d_model;
    const std::uint32_t nq = cfg.n_q_heads;
    const std::uint32_t nkv = cfg.n_kv_heads;
    const std::uint32_t dh = cfg.d_head;
    const std::uint32_t q_dim = nq * dh;
    const std::uint32_t kv_dim = nkv * dh;
    if (h_streams.size() != static_cast<std::size_t>(hc) * d || token_embd.size() != d) {
        throw std::invalid_argument("reference_nextn_forward_logits: input shape mismatch");
    }
    const std::uint32_t max_pos = static_cast<std::uint32_t>(state.k_cache.size() / kv_dim);
    if (pos >= max_pos) {
        throw std::out_of_range("reference_nextn_forward_logits: pos exceeds KV cache");
    }

    // 1. Input fusion (naive scalar)
    const auto enorm = weights.read_f32(p + "nextn.enorm.weight");
    const auto hnorm = weights.read_f32(p + "nextn.hnorm.weight");
    const auto eh_proj = weights.read_f32(p + "nextn.eh_proj.weight");

    std::vector<float> e_n(d);
    {
        double ss = 0.0;
        for (std::uint32_t i = 0; i < d; ++i) ss += static_cast<double>(token_embd[i]) * token_embd[i];
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(d) + static_cast<double>(cfg.rms_norm_eps));
        for (std::uint32_t i = 0; i < d; ++i) {
            e_n[i] = static_cast<float>(static_cast<double>(token_embd[i]) * inv * enorm[i]);
        }
    }

    auto scalar_global_hnorm = [&]() {
        std::vector<float> out(static_cast<std::size_t>(hc) * d);
        double ss = 0.0;
        for (std::size_t i = 0; i < h_streams.size(); ++i) ss += static_cast<double>(h_streams[i]) * h_streams[i];
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(h_streams.size()) + static_cast<double>(cfg.rms_norm_eps));
        for (std::size_t i = 0; i < h_streams.size(); ++i) {
            out[i] = static_cast<float>(static_cast<double>(h_streams[i]) * inv * hnorm[i]);
        }
        return out;
    };
    auto scalar_grouped_hnorm = [&]() {
        std::vector<float> out(static_cast<std::size_t>(hc) * d);
        for (std::uint32_t s = 0; s < hc; ++s) {
            double ss = 0.0;
            for (std::uint32_t i = 0; i < d; ++i) {
                const double v = h_streams[s * d + i];
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / static_cast<double>(d) + static_cast<double>(cfg.rms_norm_eps));
            for (std::uint32_t i = 0; i < d; ++i) {
                out[s * d + i] = static_cast<float>(static_cast<double>(h_streams[s * d + i]) * inv * hnorm[s * d + i]);
            }
        }
        return out;
    };
    auto scalar_cat_proj = [&](std::span<const float> h_d, bool e_first) {
        std::vector<float> cat(static_cast<std::size_t>(2) * d);
        if (e_first) {
            std::copy(e_n.begin(), e_n.end(), cat.begin());
            std::copy(h_d.begin(), h_d.end(), cat.begin() + d);
        } else {
            std::copy(h_d.begin(), h_d.end(), cat.begin());
            std::copy(e_n.begin(), e_n.end(), cat.begin() + d);
        }
        return ref_scalar_matvec(eh_proj, d, 2 * d, cat);
    };

    std::vector<float> streams(static_cast<std::size_t>(hc) * d);
    if (formula == Qwen4ExpNextnInputFormula::PerStream_EH_GroupedNorm ||
        formula == Qwen4ExpNextnInputFormula::PerStream_HE_GroupedNorm ||
        formula == Qwen4ExpNextnInputFormula::PerStream_EH_GlobalNorm ||
        formula == Qwen4ExpNextnInputFormula::PerStream_HE_GlobalNorm) {
        const bool global_n = (formula == Qwen4ExpNextnInputFormula::PerStream_EH_GlobalNorm ||
                               formula == Qwen4ExpNextnInputFormula::PerStream_HE_GlobalNorm);
        const bool e_first = (formula == Qwen4ExpNextnInputFormula::PerStream_EH_GroupedNorm ||
                              formula == Qwen4ExpNextnInputFormula::PerStream_EH_GlobalNorm);
        const auto h_n = global_n ? scalar_global_hnorm() : scalar_grouped_hnorm();
        for (std::uint32_t s = 0; s < hc; ++s) {
            const auto proj = scalar_cat_proj(std::span<const float>(h_n.data() + s * d, d), e_first);
            std::copy(proj.begin(), proj.end(), streams.begin() + static_cast<std::ptrdiff_t>(s * d));
        }
    } else {
        std::vector<float> h_vec(d, 0.0f);
        bool e_first = true;
        if (formula == Qwen4ExpNextnInputFormula::HcHeadMix_EH ||
            formula == Qwen4ExpNextnInputFormula::HcHeadMix_HE) {
            h_vec = ref_scalar_hc_mix(weights, p + "nextn.hc_head_norm.weight",
                                      p + "nextn.hc_head_down.weight",
                                      p + "nextn.hc_head_up.weight",
                                      h_streams, hc, d, cfg.hyper_connection_low_rank,
                                      cfg.rms_norm_eps)
                        .mixed;
            e_first = (formula == Qwen4ExpNextnInputFormula::HcHeadMix_EH);
        } else {
            const bool global_n = (formula == Qwen4ExpNextnInputFormula::MeanStreams_EH_GlobalNorm ||
                                   formula == Qwen4ExpNextnInputFormula::MeanStreams_HE_GlobalNorm);
            const bool sum_s = (formula == Qwen4ExpNextnInputFormula::SumStreams_EH_GroupedNorm ||
                                formula == Qwen4ExpNextnInputFormula::SumStreams_HE_GroupedNorm);
            e_first = (formula == Qwen4ExpNextnInputFormula::MeanStreams_EH_GroupedNorm ||
                       formula == Qwen4ExpNextnInputFormula::SumStreams_EH_GroupedNorm ||
                       formula == Qwen4ExpNextnInputFormula::MeanStreams_EH_GlobalNorm);
            const auto h_n = global_n ? scalar_global_hnorm() : scalar_grouped_hnorm();
            const double scale = sum_s ? 1.0 : (1.0 / static_cast<double>(hc));
            for (std::uint32_t i = 0; i < d; ++i) {
                double acc = 0.0;
                for (std::uint32_t s = 0; s < hc; ++s) acc += static_cast<double>(h_n[s * d + i]) * scale;
                h_vec[i] = static_cast<float>(acc);
            }
        }
        const auto proj = scalar_cat_proj(h_vec, e_first);
        for (std::uint32_t s = 0; s < hc; ++s) {
            std::copy(proj.begin(), proj.end(), streams.begin() + static_cast<std::ptrdiff_t>(s * d));
        }
    }

    // 2. Attention HC mix + full attention with interleaved Q+gate
    const auto am = ref_scalar_hc_mix(weights, p + "hc_attn_norm.weight",
                                      p + "hc_attn_down_inject.weight",
                                      p + "hc_attn_up.weight",
                                      streams, hc, d, cfg.hyper_connection_low_rank,
                                      cfg.rms_norm_eps);
    const auto qg = ref_scalar_matvec(weights.read_f32(p + "attn_q.weight"), 2u * q_dim, d, am.mixed);
    auto k = ref_scalar_matvec(weights.read_f32(p + "attn_k.weight"), kv_dim, d, am.mixed);
    const auto v = ref_scalar_matvec(weights.read_f32(p + "attn_v.weight"), kv_dim, d, am.mixed);
    const auto qn_w = weights.read_f32(p + "attn_q_norm.weight");
    const auto kn_w = weights.read_f32(p + "attn_k_norm.weight");

    std::vector<float> q(q_dim), gate(q_dim);
    for (std::uint32_t h = 0; h < nq; ++h) {
        double ss = 0.0;
        for (std::uint32_t i = 0; i < dh; ++i) {
            const float qv = qg[h * 2u * dh + i];
            q[h * dh + i] = qv;
            gate[h * dh + i] = qg[h * 2u * dh + dh + i];
            ss += static_cast<double>(qv) * qv;
        }
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(dh) + static_cast<double>(cfg.rms_norm_eps));
        for (std::uint32_t i = 0; i < dh; ++i) {
            q[h * dh + i] = static_cast<float>(static_cast<double>(q[h * dh + i]) * inv * qn_w[i]);
        }
    }
    for (std::uint32_t h = 0; h < nkv; ++h) {
        double ss = 0.0;
        for (std::uint32_t i = 0; i < dh; ++i) ss += static_cast<double>(k[h * dh + i]) * k[h * dh + i];
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(dh) + static_cast<double>(cfg.rms_norm_eps));
        for (std::uint32_t i = 0; i < dh; ++i) {
            k[h * dh + i] = static_cast<float>(static_cast<double>(k[h * dh + i]) * inv * kn_w[i]);
        }
    }
    apply_rope_neox_f32(q.data(), nq, dh, cfg.rope_rot_dim, pos, cfg.rope_freq_base);
    apply_rope_neox_f32(k.data(), nkv, dh, cfg.rope_rot_dim, pos, cfg.rope_freq_base);

    std::copy(k.begin(), k.end(), state.k_cache.begin() + static_cast<std::ptrdiff_t>(pos * kv_dim));
    std::copy(v.begin(), v.end(), state.v_cache.begin() + static_cast<std::ptrdiff_t>(pos * kv_dim));
    if (pos + 1 > state.n_tokens) state.n_tokens = pos + 1;

    const double scale = 1.0 / std::sqrt(static_cast<double>(dh));
    const std::uint32_t group = nq / nkv;
    std::vector<float> attn_ctx(q_dim, 0.0f);
    std::vector<double> scores(static_cast<std::size_t>(pos) + 1);
    for (std::uint32_t h = 0; h < nq; ++h) {
        const std::uint32_t kvh = h / group;
        double max_s = -INFINITY;
        for (std::uint32_t t = 0; t <= pos; ++t) {
            const float* kh = state.k_cache.data() + static_cast<std::size_t>(t) * kv_dim + kvh * dh;
            double dot = 0.0;
            for (std::uint32_t i = 0; i < dh; ++i) dot += static_cast<double>(q[h * dh + i]) * kh[i];
            scores[t] = dot * scale;
            max_s = std::max(max_s, scores[t]);
        }
        double denom = 0.0;
        for (std::uint32_t t = 0; t <= pos; ++t) {
            scores[t] = std::exp(scores[t] - max_s);
            denom += scores[t];
        }
        for (std::uint32_t i = 0; i < dh; ++i) {
            double acc = 0.0;
            for (std::uint32_t t = 0; t <= pos; ++t) {
                const float* vh = state.v_cache.data() + static_cast<std::size_t>(t) * kv_dim + kvh * dh;
                acc += (scores[t] / denom) * static_cast<double>(vh[i]);
            }
            const double g = 1.0 / (1.0 + std::exp(-static_cast<double>(gate[h * dh + i])));
            attn_ctx[h * dh + i] = static_cast<float>(acc * g);
        }
    }
    const auto attn_out = ref_scalar_matvec(weights.read_f32(p + "attn_output.weight"), d, q_dim, attn_ctx);
    nextn_hc_combine(am.coeff, attn_out, hc, d, streams);

    // 3. FFN HC mix + shared expert + top-k MoE
    const auto fm = ref_scalar_hc_mix(weights, p + "hc_ffn_norm.weight",
                                      p + "hc_ffn_down_inject.weight",
                                      p + "hc_ffn_up.weight",
                                      streams, hc, d, cfg.hyper_connection_low_rank,
                                      cfg.rms_norm_eps);
    const auto sg = ref_scalar_matvec(weights.read_f32(p + "ffn_gate_shexp.weight"), cfg.shared_ff, d, fm.mixed);
    const auto su = ref_scalar_matvec(weights.read_f32(p + "ffn_up_shexp.weight"), cfg.shared_ff, d, fm.mixed);
    std::vector<float> sa(cfg.shared_ff);
    for (std::uint32_t i = 0; i < cfg.shared_ff; ++i) {
        const double z = sg[i];
        sa[i] = static_cast<float>((z / (1.0 + std::exp(-z))) * su[i]);
    }
    const auto sh_out = ref_scalar_matvec(weights.read_f32(p + "ffn_down_shexp.weight"), d, cfg.shared_ff, sa);
    const auto sh_gate_w = weights.read_f32(p + "ffn_gate_inp_shexp.weight");
    double sh_dot = 0.0;
    for (std::uint32_t i = 0; i < d; ++i) sh_dot += static_cast<double>(sh_gate_w[i]) * fm.mixed[i];
    const double sh_scale = 1.0 / (1.0 + std::exp(-sh_dot));

    std::vector<float> ffn_out(d);
    for (std::uint32_t i = 0; i < d; ++i) ffn_out[i] = static_cast<float>(sh_scale * sh_out[i]);

    const auto r_logits = ref_scalar_matvec(weights.read_f32(p + "ffn_gate_inp.weight"), cfg.n_experts, d, fm.mixed);
    const auto topk = compute_router_topk(r_logits, cfg.top_k_experts, /*renormalize=*/true);
    for (std::uint32_t k_idx = 0; k_idx < cfg.top_k_experts; ++k_idx) {
        const auto ew = read_nextn_expert(weights, layer_idx, topk.ids[k_idx]);
        const auto eg = ref_scalar_matvec(ew.gate, cfg.expert_ff, d, fm.mixed);
        const auto eu = ref_scalar_matvec(ew.up, cfg.expert_ff, d, fm.mixed);
        std::vector<float> ea(cfg.expert_ff);
        for (std::uint32_t i = 0; i < cfg.expert_ff; ++i) {
            const double z = eg[i];
            ea[i] = static_cast<float>((z / (1.0 + std::exp(-z))) * eu[i]);
        }
        const auto eo = ref_scalar_matvec(ew.down, d, cfg.expert_ff, ea);
        for (std::uint32_t i = 0; i < d; ++i) {
            ffn_out[i] += topk.weights[k_idx] * eo[i];
        }
    }
    nextn_hc_combine(fm.coeff, ffn_out, hc, d, streams);
    if (out_streams != nullptr) *out_streams = streams;

    // 4. Output head (nextn.hc_head_* -> shared output.weight, scalar FP64 matvec)
    const auto head = ref_scalar_hc_mix(weights, p + "nextn.hc_head_norm.weight",
                                        p + "nextn.hc_head_down.weight",
                                        p + "nextn.hc_head_up.weight",
                                        streams, hc, d, cfg.hyper_connection_low_rank,
                                        cfg.rms_norm_eps);
    const auto* out_t = weights.find("output.weight");
    if (out_t == nullptr) {
        throw std::runtime_error("reference_nextn_forward_logits: output.weight not bound");
    }
    const std::uint32_t vocab = cfg.vocab_size;
    std::vector<float> logits(vocab);
    constexpr std::uint32_t kChunk = 1024;
    for (std::uint32_t r0 = 0; r0 < vocab; r0 += kChunk) {
        const std::uint32_t rn = std::min(kChunk, vocab - r0);
        const auto rows = weights.read_rows("output.weight", r0, rn);
        for (std::uint32_t r = 0; r < rn; ++r) {
            double acc = 0.0;
            const float* row = rows.data() + static_cast<std::size_t>(r) * d;
            for (std::uint32_t i = 0; i < d; ++i) {
                acc += static_cast<double>(row[i]) * static_cast<double>(head.mixed[i]);
            }
            logits[r0 + r] = static_cast<float>(acc);
        }
    }
    return logits;
}

AdaptiveDraftController::AdaptiveDraftController(const AdaptiveSpecConfig& cfg)
    : cfg_(cfg), current_k_(cfg.max_k) {}

void AdaptiveDraftController::reset() noexcept {
    current_k_ = cfg_.max_k;
    rolling_accept_ = 1.0;
    has_accept_sample_ = false;
    total_steps_ = 0;
    draft_steps_ = 0;
    total_drafted_ = 0;
    total_accepted_ = 0;
    steps_since_change_ = 0;
}

std::uint32_t AdaptiveDraftController::observe(std::uint32_t drafted,
                                               std::uint32_t accepted,
                                               double cache_hit_rate) noexcept {
    ++total_steps_;
    total_drafted_ += drafted;
    total_accepted_ += accepted;

    if (drafted > 0) {
        const double step_rate = std::min(1.0, std::max(0.0,
            static_cast<double>(accepted) / static_cast<double>(drafted)));
        if (!has_accept_sample_) {
            rolling_accept_ = step_rate;
            has_accept_sample_ = true;
        } else {
            rolling_accept_ = (1.0 - cfg_.ema_alpha) * rolling_accept_ +
                              cfg_.ema_alpha * step_rate;
        }
        ++draft_steps_;
    }

    std::uint32_t target_k = cfg_.max_k;
    if (cache_hit_rate >= 0.0) {
        if (cache_hit_rate < cfg_.min_hit_rate_for_k1) {
            target_k = 0;
        } else if (cache_hit_rate < cfg_.min_hit_rate_for_k2) {
            target_k = std::min<std::uint32_t>(target_k, 1u);
        }
    }

    if (has_accept_sample_ && draft_steps_ >= cfg_.warmup_steps) {
        if (rolling_accept_ < cfg_.min_accept_for_k1) {
            target_k = 0;
        } else if (rolling_accept_ < cfg_.min_accept_for_k2) {
            target_k = std::min<std::uint32_t>(target_k, 1u);
        }
    }

    if (target_k < current_k_) {
        current_k_ = target_k;
        steps_since_change_ = 0;
    } else if (current_k_ < cfg_.max_k) {
        const bool can_probe =
            (target_k > current_k_) ||
            (current_k_ == 0u && (cache_hit_rate < 0.0 || cache_hit_rate >= cfg_.min_hit_rate_for_k1));
        if (can_probe) {
            ++steps_since_change_;
            if (steps_since_change_ >= cfg_.probe_interval) {
                ++current_k_;
                steps_since_change_ = 0;
            }
        } else {
            steps_since_change_ = 0;
        }
    } else {
        steps_since_change_ = 0;
    }

    return current_k_;
}

GreedyVerifyOutcome verify_greedy_speculative_logits(
    std::span<const std::int32_t> drafted,
    std::span<const float> batch_logits,
    std::uint32_t vocab_size) {
    const std::uint32_t K = static_cast<std::uint32_t>(drafted.size());
    if (vocab_size == 0) {
        throw std::invalid_argument("verify_greedy_speculative_logits: vocab_size is 0");
    }
    if (batch_logits.size() < static_cast<std::size_t>(K + 1u) * vocab_size) {
        throw std::invalid_argument(
            "verify_greedy_speculative_logits: batch_logits smaller than (K+1)*vocab_size");
    }

    auto argmax_row = [&](std::uint32_t row) -> std::int32_t {
        const float* p = batch_logits.data() + static_cast<std::size_t>(row) * vocab_size;
        std::uint32_t best = 0;
        float best_v = p[0];
        for (std::uint32_t v = 1; v < vocab_size; ++v) {
            if (p[v] > best_v) {
                best_v = p[v];
                best = v;
            }
        }
        return static_cast<std::int32_t>(best);
    };

    GreedyVerifyOutcome out;
    out.emitted.reserve(K + 1u);
    for (std::uint32_t i = 0; i < K; ++i) {
        const std::int32_t target = argmax_row(i);
        if (target == drafted[i]) {
            out.emitted.push_back(drafted[i]);
            ++out.accepted;
        } else {
            out.bonus_token = target;
            out.emitted.push_back(target);
            return out;
        }
    }
    out.bonus_token = argmax_row(K);
    out.emitted.push_back(out.bonus_token);
    return out;
}

} // namespace m1infer::core
