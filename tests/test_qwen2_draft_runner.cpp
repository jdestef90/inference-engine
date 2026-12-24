#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/qwen2_draft_runner.hpp>
#include <m1infer/weights/gguf.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using m1infer::core::kQwen2DraftMaxTotalBytes;
using m1infer::core::kQwen2MaskedSpecialTokenIds;
using m1infer::core::is_qwen2_masked_special_token;
using m1infer::core::LedgerCategory;
using m1infer::core::mask_qwen2_special_logits;
using m1infer::core::MemoryLedger;
using m1infer::core::Qwen2DraftConfig;
using m1infer::core::Qwen2DraftRunner;
using m1infer::core::Qwen2DraftRunnerOptions;
using m1infer::metal::KvQuantType;
using m1infer::weights::GgmlType;
using m1infer::weights::GgufFile;
using m1infer::weights::GgufKvType;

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

std::uint16_t f32_to_f16(float x) {
    __fp16 h = static_cast<__fp16>(x);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

std::vector<std::uint8_t> pack_f16(const std::vector<float>& vals) {
    std::vector<std::uint8_t> out(vals.size() * 2);
    for (std::size_t i = 0; i < vals.size(); ++i) {
        const std::uint16_t h = f32_to_f16(vals[i]);
        std::memcpy(out.data() + i * 2, &h, 2);
    }
    return out;
}

std::vector<std::uint8_t> pack_f32(const std::vector<float>& vals) {
    std::vector<std::uint8_t> out(vals.size() * 4);
    std::memcpy(out.data(), vals.data(), out.size());
    return out;
}

struct TensorSpec {
    std::string name;
    std::vector<std::uint64_t> dims;
    GgmlType type;
    std::vector<std::uint8_t> bytes;
};

TempFile write_gguf(const std::string& filename,
                    const std::string& arch,
                    std::uint32_t n_layers,
                    std::uint32_t d_model,
                    std::uint32_t d_ff,
                    std::uint32_t n_q_heads,
                    std::uint32_t n_kv_heads,
                    std::uint32_t d_head,
                    bool include_key_length,
                    std::uint32_t context_length,
                    float rms_eps,
                    float rope_base,
                    const std::vector<TensorSpec>& tensors) {
    std::vector<std::uint8_t> hdr;
    append_u32(hdr, 0x46554747u); // "GGUF"
    append_u32(hdr, 3u);          // version 3
    append_u64(hdr, tensors.size());

    const std::uint64_t n_kv = include_key_length ? 10u : 9u;
    append_u64(hdr, n_kv);

    const std::string p = arch + ".";
    append_kv_str(hdr, "general.architecture", arch);
    append_kv_u32(hdr, p + "block_count", n_layers);
    append_kv_u32(hdr, p + "embedding_length", d_model);
    append_kv_u32(hdr, p + "feed_forward_length", d_ff);
    append_kv_u32(hdr, p + "attention.head_count", n_q_heads);
    append_kv_u32(hdr, p + "attention.head_count_kv", n_kv_heads);
    if (include_key_length) {
        append_kv_u32(hdr, p + "attention.key_length", d_head);
    }
    append_kv_u32(hdr, p + "context_length", context_length);
    append_kv_f32(hdr, p + "attention.layer_norm_rms_epsilon", rms_eps);
    append_kv_f32(hdr, p + "rope.freq_base", rope_base);

    std::uint64_t cur_off = 0;
    for (const auto& t : tensors) {
        cur_off = (cur_off + 31u) & ~std::uint64_t(31u);
        append_str(hdr, t.name);
        append_u32(hdr, static_cast<std::uint32_t>(t.dims.size()));
        for (std::uint64_t d : t.dims) {
            append_u64(hdr, d);
        }
        append_u32(hdr, static_cast<std::uint32_t>(t.type));
        append_u64(hdr, cur_off);
        cur_off += t.bytes.size();
    }

    while ((hdr.size() % 32u) != 0) {
        hdr.push_back(0);
    }

    std::vector<std::uint8_t> file_bytes = std::move(hdr);
    const std::size_t data_start = file_bytes.size();
    std::uint64_t written = 0;
    for (const auto& t : tensors) {
        written = (written + 31u) & ~std::uint64_t(31u);
        file_bytes.resize(data_start + written, 0);
        file_bytes.insert(file_bytes.end(), t.bytes.begin(), t.bytes.end());
        written += t.bytes.size();
    }

    const auto path = std::filesystem::temp_directory_path() / filename;
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(file_bytes.data()),
              static_cast<std::streamsize>(file_bytes.size()));
    ofs.close();
    return TempFile{path};
}

// Synthetic Qwen2 model weights kept in FP32 for the independent CPU oracle.
struct SyntheticQwen2Model {
    std::uint32_t n_layers = 2;
    std::uint32_t d_model = 64;
    std::uint32_t d_ff = 128;
    std::uint32_t n_q_heads = 2;
    std::uint32_t n_kv_heads = 1;
    std::uint32_t d_head = 32;
    std::uint32_t vocab_size = 48;
    std::uint32_t context_length = 1024;
    float rms_eps = 1e-6f;
    float rope_base = 1000000.0f;

    std::vector<float> token_embd; // [vocab_size, d_model]
    std::vector<float> output_norm;
    struct Layer {
        std::vector<float> attn_norm;
        std::vector<float> wq;
        std::vector<float> bq;
        std::vector<float> wk;
        std::vector<float> bk;
        std::vector<float> wv;
        std::vector<float> bv;
        std::vector<float> wo;
        std::vector<float> ffn_norm;
        std::vector<float> w_gate;
        std::vector<float> w_up;
        std::vector<float> w_down;
    };
    std::vector<Layer> layers;

    static SyntheticQwen2Model make_random(std::uint32_t seed = 42,
                                           std::uint32_t vocab = 48,
                                           std::uint32_t n_layers_in = 2,
                                           std::uint32_t d_model_in = 64,
                                           std::uint32_t d_ff_in = 128,
                                           std::uint32_t n_q = 2,
                                           std::uint32_t n_kv = 1,
                                           std::uint32_t d_h = 32) {
        SyntheticQwen2Model m;
        m.n_layers = n_layers_in;
        m.d_model = d_model_in;
        m.d_ff = d_ff_in;
        m.n_q_heads = n_q;
        m.n_kv_heads = n_kv;
        m.d_head = d_h;
        m.vocab_size = vocab;

        std::mt19937 rng(seed);
        std::normal_distribution<float> dist(0.0f, 0.08f);
        auto rand_vec = [&](std::size_t n, float scale = 1.0f) {
            std::vector<float> v(n);
            for (auto& x : v) x = dist(rng) * scale;
            return v;
        };
        auto ones_vec = [&](std::size_t n) {
            std::vector<float> v(n, 1.0f);
            for (auto& x : v) x += dist(rng) * 0.1f;
            return v;
        };

        const std::uint32_t q_dim = m.n_q_heads * m.d_head;
        const std::uint32_t kv_dim = m.n_kv_heads * m.d_head;
        m.token_embd = rand_vec(static_cast<std::size_t>(m.vocab_size) * m.d_model, 1.0f);
        m.output_norm = ones_vec(m.d_model);
        m.layers.resize(m.n_layers);
        for (auto& l : m.layers) {
            l.attn_norm = ones_vec(m.d_model);
            l.wq = rand_vec(static_cast<std::size_t>(q_dim) * m.d_model);
            l.bq = rand_vec(q_dim, 0.5f);
            l.wk = rand_vec(static_cast<std::size_t>(kv_dim) * m.d_model);
            l.bk = rand_vec(kv_dim, 0.5f);
            l.wv = rand_vec(static_cast<std::size_t>(kv_dim) * m.d_model);
            l.bv = rand_vec(kv_dim, 0.5f);
            l.wo = rand_vec(static_cast<std::size_t>(m.d_model) * q_dim);
            l.ffn_norm = ones_vec(m.d_model);
            l.w_gate = rand_vec(static_cast<std::size_t>(m.d_ff) * m.d_model);
            l.w_up = rand_vec(static_cast<std::size_t>(m.d_ff) * m.d_model);
            l.w_down = rand_vec(static_cast<std::size_t>(m.d_model) * m.d_ff);
        }
        return m;
    }

    TempFile write(const std::string& filename,
                   bool include_key_length = true,
                   const std::vector<float>* override_output_weight = nullptr) const {
        const std::uint32_t q_dim = n_q_heads * d_head;
        const std::uint32_t kv_dim = n_kv_heads * d_head;
        std::vector<TensorSpec> ts;
        ts.push_back({"token_embd.weight", {d_model, vocab_size}, GgmlType::F16,
                      pack_f16(token_embd)});
        ts.push_back({"output_norm.weight", {d_model}, GgmlType::F32, pack_f32(output_norm)});
        if (override_output_weight) {
            ts.push_back({"output.weight", {d_model, vocab_size}, GgmlType::F16,
                          pack_f16(*override_output_weight)});
        }
        for (std::uint32_t i = 0; i < n_layers; ++i) {
            const std::string p = "blk." + std::to_string(i) + ".";
            const auto& l = layers[i];
            ts.push_back({p + "attn_norm.weight", {d_model}, GgmlType::F32, pack_f32(l.attn_norm)});
            ts.push_back({p + "attn_q.weight", {d_model, q_dim}, GgmlType::F16, pack_f16(l.wq)});
            ts.push_back({p + "attn_q.bias", {q_dim}, GgmlType::F32, pack_f32(l.bq)});
            ts.push_back({p + "attn_k.weight", {d_model, kv_dim}, GgmlType::F16, pack_f16(l.wk)});
            ts.push_back({p + "attn_k.bias", {kv_dim}, GgmlType::F32, pack_f32(l.bk)});
            ts.push_back({p + "attn_v.weight", {d_model, kv_dim}, GgmlType::F16, pack_f16(l.wv)});
            ts.push_back({p + "attn_v.bias", {kv_dim}, GgmlType::F32, pack_f32(l.bv)});
            ts.push_back({p + "attn_output.weight", {q_dim, d_model}, GgmlType::F16, pack_f16(l.wo)});
            ts.push_back({p + "ffn_norm.weight", {d_model}, GgmlType::F32, pack_f32(l.ffn_norm)});
            ts.push_back({p + "ffn_gate.weight", {d_model, d_ff}, GgmlType::F16, pack_f16(l.w_gate)});
            ts.push_back({p + "ffn_up.weight", {d_model, d_ff}, GgmlType::F16, pack_f16(l.w_up)});
            ts.push_back({p + "ffn_down.weight", {d_ff, d_model}, GgmlType::F16, pack_f16(l.w_down)});
        }
        return write_gguf(filename, "qwen2", n_layers, d_model, d_ff, n_q_heads, n_kv_heads,
                          d_head, include_key_length, context_length, rms_eps, rope_base, ts);
    }

    // Independent FP32 CPU reference matching the Qwen2 transformer definition.
    std::vector<float> cpu_forward_last_logits(const std::vector<std::int32_t>& tokens) const {
        const std::size_t T = tokens.size();
        const std::uint32_t q_dim = n_q_heads * d_head;
        const std::uint32_t kv_dim = n_kv_heads * d_head;
        const std::uint32_t gqa_ratio = n_q_heads / n_kv_heads;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(d_head));

        auto rmsnorm = [&](const std::vector<float>& x, std::size_t x_off,
                           const std::vector<float>& w, std::vector<float>& out,
                           std::size_t out_off, std::uint32_t dim) {
            float ss = 0.0f;
            for (std::uint32_t i = 0; i < dim; ++i) {
                const float v = x[x_off + i];
                ss += v * v;
            }
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + rms_eps);
            for (std::uint32_t i = 0; i < dim; ++i) {
                out[out_off + i] = x[x_off + i] * inv * w[i];
            }
        };

        auto linear = [&](const std::vector<float>& x, std::size_t x_off,
                          const std::vector<float>& w, std::uint32_t N, std::uint32_t K,
                          const std::vector<float>* bias, std::vector<float>& out,
                          std::size_t out_off) {
            for (std::uint32_t n = 0; n < N; ++n) {
                float acc = bias ? (*bias)[n] : 0.0f;
                const std::size_t w_row = static_cast<std::size_t>(n) * K;
                for (std::uint32_t k = 0; k < K; ++k) {
                    acc += x[x_off + k] * w[w_row + k];
                }
                out[out_off + n] = acc;
            }
        };

        auto apply_rope_neox = [&](std::vector<float>& buf, std::uint32_t n_heads) {
            const std::uint32_t half = d_head / 2u;
            for (std::size_t t = 0; t < T; ++t) {
                for (std::uint32_t h = 0; h < n_heads; ++h) {
                    const std::size_t base = (t * n_heads + h) * d_head;
                    for (std::uint32_t i = 0; i < half; ++i) {
                        const float theta = static_cast<float>(t) *
                                            std::pow(rope_base, -2.0f * static_cast<float>(i) /
                                                                    static_cast<float>(d_head));
                        const float c = std::cos(theta);
                        const float s = std::sin(theta);
                        const float x0 = buf[base + i];
                        const float x1 = buf[base + i + half];
                        buf[base + i] = x0 * c - x1 * s;
                        buf[base + i + half] = x0 * s + x1 * c;
                    }
                }
            }
        };

        std::vector<float> hidden(T * d_model, 0.0f);
        for (std::size_t t = 0; t < T; ++t) {
            const auto row = static_cast<std::size_t>(tokens[t]);
            std::memcpy(hidden.data() + t * d_model, token_embd.data() + row * d_model,
                        d_model * sizeof(float));
        }

        std::vector<float> norm(T * d_model);
        std::vector<float> q(T * q_dim);
        std::vector<float> k(T * kv_dim);
        std::vector<float> v(T * kv_dim);
        std::vector<float> attn_out(T * q_dim);
        std::vector<float> proj(T * d_model);
        std::vector<float> gate(T * d_ff);
        std::vector<float> up(T * d_ff);
        std::vector<float> act(T * d_ff);

        for (std::uint32_t li = 0; li < n_layers; ++li) {
            const auto& l = layers[li];
            for (std::size_t t = 0; t < T; ++t) {
                rmsnorm(hidden, t * d_model, l.attn_norm, norm, t * d_model, d_model);
                linear(norm, t * d_model, l.wq, q_dim, d_model, &l.bq, q, t * q_dim);
                linear(norm, t * d_model, l.wk, kv_dim, d_model, &l.bk, k, t * kv_dim);
                linear(norm, t * d_model, l.wv, kv_dim, d_model, &l.bv, v, t * kv_dim);
            }
            apply_rope_neox(q, n_q_heads);
            apply_rope_neox(k, n_kv_heads);

            for (std::size_t t = 0; t < T; ++t) {
                for (std::uint32_t qh = 0; qh < n_q_heads; ++qh) {
                    const std::uint32_t kvh = qh / gqa_ratio;
                    const std::size_t q_base = (t * n_q_heads + qh) * d_head;
                    std::vector<float> scores(t + 1);
                    float max_s = -std::numeric_limits<float>::infinity();
                    for (std::size_t j = 0; j <= t; ++j) {
                        const std::size_t k_base = (j * n_kv_heads + kvh) * d_head;
                        float dot = 0.0f;
                        for (std::uint32_t d = 0; d < d_head; ++d) {
                            dot += q[q_base + d] * k[k_base + d];
                        }
                        scores[j] = dot * attn_scale;
                        max_s = std::max(max_s, scores[j]);
                    }
                    float sum_e = 0.0f;
                    for (std::size_t j = 0; j <= t; ++j) {
                        scores[j] = std::exp(scores[j] - max_s);
                        sum_e += scores[j];
                    }
                    const std::size_t out_base = (t * n_q_heads + qh) * d_head;
                    for (std::uint32_t d = 0; d < d_head; ++d) {
                        float acc = 0.0f;
                        for (std::size_t j = 0; j <= t; ++j) {
                            const std::size_t v_base = (j * n_kv_heads + kvh) * d_head;
                            acc += (scores[j] / sum_e) * v[v_base + d];
                        }
                        attn_out[out_base + d] = acc;
                    }
                }
                linear(attn_out, t * q_dim, l.wo, d_model, q_dim, nullptr, proj, t * d_model);
                for (std::uint32_t i = 0; i < d_model; ++i) {
                    hidden[t * d_model + i] += proj[t * d_model + i];
                }
            }

            for (std::size_t t = 0; t < T; ++t) {
                rmsnorm(hidden, t * d_model, l.ffn_norm, norm, t * d_model, d_model);
                linear(norm, t * d_model, l.w_gate, d_ff, d_model, nullptr, gate, t * d_ff);
                linear(norm, t * d_model, l.w_up, d_ff, d_model, nullptr, up, t * d_ff);
                for (std::uint32_t i = 0; i < d_ff; ++i) {
                    const float g = gate[t * d_ff + i];
                    const float silu = g / (1.0f + std::exp(-g));
                    act[t * d_ff + i] = silu * up[t * d_ff + i];
                }
                linear(act, t * d_ff, l.w_down, d_model, d_ff, nullptr, proj, t * d_model);
                for (std::uint32_t i = 0; i < d_model; ++i) {
                    hidden[t * d_model + i] += proj[t * d_model + i];
                }
            }
        }

        std::vector<float> final_norm(d_model);
        rmsnorm(hidden, (T - 1) * d_model, output_norm, final_norm, 0, d_model);
        std::vector<float> logits(vocab_size);
        linear(final_norm, 0, token_embd, vocab_size, d_model, nullptr, logits, 0);
        return logits;
    }
};

float cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12));
}

std::int32_t argmax(const std::vector<float>& v) {
    return static_cast<std::int32_t>(std::max_element(v.begin(), v.end()) - v.begin());
}

} // namespace

TEST_CASE("qwen2 special token ID masking (151665-151668)") {
    CHECK_FALSE(is_qwen2_masked_special_token(0));
    CHECK_FALSE(is_qwen2_masked_special_token(151664));
    CHECK(is_qwen2_masked_special_token(151665));
    CHECK(is_qwen2_masked_special_token(151666));
    CHECK(is_qwen2_masked_special_token(151667));
    CHECK(is_qwen2_masked_special_token(151668));
    CHECK_FALSE(is_qwen2_masked_special_token(151669));

    std::vector<float> logits(151672, 1.0f);
    logits[151664] = 2.0f;
    logits[151665] = 100.0f;
    logits[151666] = 200.0f;
    logits[151667] = 300.0f;
    logits[151668] = 400.0f;
    logits[151669] = 3.0f;

    mask_qwen2_special_logits(logits);
    CHECK(logits[151664] == doctest::Approx(2.0f));
    CHECK(logits[151669] == doctest::Approx(3.0f));
    for (std::uint32_t id : kQwen2MaskedSpecialTokenIds) {
        CHECK(logits[id] == -std::numeric_limits<float>::infinity());
    }
}

TEST_CASE("Qwen2DraftConfig::from_gguf parses qwen2 metadata and rejects wrong arch") {
    const auto model = SyntheticQwen2Model::make_random(7);
    // Omitting key_length verifies d_head = d_model / n_q_heads fallback.
    const auto tmp = model.write("m1infer_qwen2_cfg.gguf", /*include_key_length=*/false);
    const auto gguf = GgufFile::open(tmp.path);

    const auto cfg = Qwen2DraftConfig::from_gguf(gguf);
    CHECK(cfg.n_layers == 2);
    CHECK(cfg.d_model == 64);
    CHECK(cfg.d_ff == 128);
    CHECK(cfg.n_q_heads == 2);
    CHECK(cfg.n_kv_heads == 1);
    CHECK(cfg.d_head == 32);
    CHECK(cfg.vocab_size == 48);
    CHECK(cfg.context_length == 1024);

    // Real Qwen2.5-0.5B-Instruct KV page footprint sanity check:
    // 24 layers * 2 (K+V) * 2 heads * 256 tok * (64/32 * 34 B) = 1,671,168 B/page.
    Qwen2DraftConfig real_cfg;
    real_cfg.n_layers = 24;
    real_cfg.n_q_heads = 14;
    real_cfg.n_kv_heads = 2;
    real_cfg.d_head = 64;
    real_cfg.page_tokens = 256;
    real_cfg.kv_type = KvQuantType::Q8_0;
    CHECK(real_cfg.kv_bytes_per_page_all_layers() == 1671168ULL);

    const auto bad = write_gguf("m1infer_qwen2_bad_arch.gguf", "qwen35", 1, 64, 128, 2, 1, 32,
                                true, 512, 1e-6f, 10000.0f,
                                {{"token_embd.weight", {64, 16}, GgmlType::F16,
                                  std::vector<std::uint8_t>(64 * 16 * 2, 0)}});
    const auto bad_gguf = GgufFile::open(bad.path);
    CHECK_THROWS_AS(Qwen2DraftConfig::from_gguf(bad_gguf), std::runtime_error);
}

TEST_CASE("Qwen2DraftRunner forward math matches FP32 CPU reference (prefill + decode)") {
    const auto model = SyntheticQwen2Model::make_random(123);
    const auto tmp = model.write("m1infer_qwen2_fwd.gguf");
    const auto gguf = GgufFile::open(tmp.path);

    MemoryLedger ledger(13.5);
    Qwen2DraftRunnerOptions opts;
    opts.max_chunk_tokens = 32;
    opts.max_context_tokens = 256;
    opts.kv_type = KvQuantType::F16; // isolate transformer math from Q8_0 KV rounding
    auto runner = Qwen2DraftRunner::load(gguf, ledger, opts);

    // 1. Multi-token prefill
    std::vector<std::int32_t> prompt = {1, 5, 12, 7};
    std::vector<float> gpu_logits(model.vocab_size);
    runner->forward_logits(prompt, gpu_logits);
    CHECK(runner->current_seq_len() == 4);

    auto cpu_logits = model.cpu_forward_last_logits(prompt);
    CHECK(cosine_similarity(gpu_logits, cpu_logits) >= 0.9999f);
    CHECK(argmax(gpu_logits) == argmax(cpu_logits));

    // 2. Step-by-step decode
    for (std::int32_t next_tok : {3, 19, 2}) {
        prompt.push_back(next_tok);
        const std::int32_t one[1] = {next_tok};
        runner->forward_logits(one, gpu_logits);
        cpu_logits = model.cpu_forward_last_logits(prompt);
        CHECK(cosine_similarity(gpu_logits, cpu_logits) >= 0.9999f);
        CHECK(argmax(gpu_logits) == argmax(cpu_logits));
    }
    CHECK(runner->current_seq_len() == 7);
    runner->unload();
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Qwen2DraftRunner KV rollback a in [0..K] and cross-page boundary") {
    const auto model = SyntheticQwen2Model::make_random(321);
    const auto tmp = model.write("m1infer_qwen2_rb.gguf");
    const auto gguf = GgufFile::open(tmp.path);

    MemoryLedger ledger(13.5);
    Qwen2DraftRunnerOptions opts;
    opts.max_chunk_tokens = 64;
    opts.max_context_tokens = 512;
    opts.kv_type = KvQuantType::F16;
    auto runner = Qwen2DraftRunner::load(gguf, ledger, opts);

    const std::vector<std::int32_t> prefix = {2, 8, 15, 4};
    constexpr std::uint32_t kDraftK = 4;

    // Test a in {0, 2, K}
    for (std::uint32_t a : {0u, 2u, kDraftK}) {
        runner->reset();
        std::vector<float> dummy;
        runner->forward_logits(prefix, dummy);
        const std::uint32_t base_len = static_cast<std::uint32_t>(prefix.size());
        CHECK(runner->current_seq_len() == base_len);

        const auto drafted = runner->draft_tokens(9, kDraftK);
        CHECK(drafted.size() == kDraftK);
        CHECK(runner->current_seq_len() == base_len + kDraftK);

        const auto rb = runner->rollback_kv(base_len + a);
        CHECK(rb.old_len == base_len + kDraftK);
        CHECK(rb.new_len == base_len + a);
        CHECK(rb.tokens_rolled_back == kDraftK - a);
        CHECK(runner->current_seq_len() == base_len + a);

        // Verify next logits match a clean forward of [prefix, 9, drafted[0..a-1], 11]
        // (draft_tokens feeds `9` then `drafted[0..kDraftK-2]`).
        std::vector<std::int32_t> expected_seq = prefix;
        if (a > 0) {
            expected_seq.push_back(9);
            for (std::uint32_t i = 0; i + 1 < a; ++i) {
                expected_seq.push_back(drafted[i]);
            }
        }
        expected_seq.push_back(11);

        const std::int32_t probe[1] = {11};
        std::vector<float> rb_logits(model.vocab_size);
        runner->forward_logits(probe, rb_logits);

        const auto ref_logits = model.cpu_forward_last_logits(expected_seq);
        CHECK(cosine_similarity(rb_logits, ref_logits) >= 0.9999f);
        CHECK(argmax(rb_logits) == argmax(ref_logits));
    }

    // Cross-page boundary rollback: 252 -> 260 -> rollback to 252
    runner->reset();
    std::vector<std::int32_t> long_seq(260, 1);
    std::vector<float> empty_out;
    runner->forward_logits(long_seq, empty_out);
    CHECK(runner->current_seq_len() == 260);
    const auto xpage = runner->rollback_kv(252);
    CHECK(xpage.old_len == 260);
    CHECK(xpage.new_len == 252);
    CHECK(xpage.tokens_rolled_back == 8);
    CHECK(xpage.first_page == 0);
    CHECK(xpage.last_page == 1);
    CHECK(runner->current_seq_len() == 252);
    CHECK_THROWS_AS(runner->rollback_kv(253), std::invalid_argument);

    runner->unload();
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Qwen2DraftRunner never proposes masked special IDs 151665-151668") {
    constexpr std::uint32_t kVocab = 151672;
    auto model = SyntheticQwen2Model::make_random(99, kVocab, /*n_layers=*/1, /*d_model=*/32,
                                                  /*d_ff=*/64, /*n_q=*/1, /*n_kv=*/1,
                                                  /*d_head=*/32);
    // Construct an output.weight that strongly prefers the 4 forbidden special IDs.
    std::vector<float> lm_head(static_cast<std::size_t>(kVocab) * model.d_model, 0.0f);
    for (std::uint32_t id : kQwen2MaskedSpecialTokenIds) {
        for (std::uint32_t d = 0; d < model.d_model; ++d) {
            lm_head[static_cast<std::size_t>(id) * model.d_model + d] = 10.0f;
        }
    }
    const auto tmp = model.write("m1infer_qwen2_mask.gguf", true, &lm_head);
    const auto gguf = GgufFile::open(tmp.path);

    MemoryLedger ledger(13.5);
    Qwen2DraftRunnerOptions opts;
    opts.max_chunk_tokens = 8;
    opts.max_context_tokens = 256;
    auto runner = Qwen2DraftRunner::load(gguf, ledger, opts);

    std::vector<float> logits(kVocab);
    const std::int32_t tok[1] = {4};
    runner->forward_logits(tok, logits);
    for (std::uint32_t id : kQwen2MaskedSpecialTokenIds) {
        CHECK(logits[id] == -std::numeric_limits<float>::infinity());
    }

    const auto drafted = runner->draft_tokens(4, 4);
    REQUIRE(drafted.size() == 4);
    for (std::int32_t d : drafted) {
        CHECK_FALSE(is_qwen2_masked_special_token(static_cast<std::uint32_t>(d)));
    }

    runner->unload();
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Qwen2DraftRunner Memory Ledger accounting and zero-byte release on unload") {
    const auto model = SyntheticQwen2Model::make_random(55);
    const auto tmp = model.write("m1infer_qwen2_ledger.gguf");
    const auto gguf = GgufFile::open(tmp.path);

    MemoryLedger ledger(13.5);
    Qwen2DraftRunnerOptions opts;
    opts.max_chunk_tokens = 32;
    opts.max_context_tokens = 1024;
    opts.max_total_bytes = kQwen2DraftMaxTotalBytes;

    // Over-tight cap must throw and leave 0 bytes reserved in the ledger.
    {
        Qwen2DraftRunnerOptions tiny = opts;
        tiny.max_total_bytes = 1024; // impossibly small
        CHECK_THROWS_AS(Qwen2DraftRunner::load(gguf, ledger, tiny), std::bad_alloc);
        CHECK(ledger.reserved_bytes() == 0);
    }

    auto runner = Qwen2DraftRunner::load(gguf, ledger, opts);
    const auto usage = runner->ledger_usage();
    CHECK(usage.weights_bytes > 0);
    CHECK(usage.scratch_bytes > 0);
    CHECK(usage.kv_bytes > 0);
    CHECK(usage.total_bytes() <= kQwen2DraftMaxTotalBytes);
    CHECK(ledger.reserved_bytes(LedgerCategory::Weights) == usage.weights_bytes);
    CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) == usage.scratch_bytes);
    CHECK(ledger.reserved_bytes(LedgerCategory::PrefixState) == usage.kv_bytes);
    CHECK(ledger.reserved_bytes() == usage.total_bytes());

    runner->unload();
    CHECK_FALSE(runner->is_loaded());
    CHECK(runner->current_seq_len() == 0);
    CHECK(runner->ledger_usage().total_bytes() == 0);
    CHECK(ledger.reserved_bytes(LedgerCategory::Weights) == 0);
    CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) == 0);
    CHECK(ledger.reserved_bytes(LedgerCategory::PrefixState) == 0);
    CHECK(ledger.reserved_bytes() == 0);
}
