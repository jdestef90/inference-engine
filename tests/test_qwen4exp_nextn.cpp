#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/expert_streamed_loader.hpp>
#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/qwen4exp_metal_runner.hpp>
#include <m1infer/core/qwen4exp_nextn.hpp>
#include <m1infer/core/qwen4exp_runner.hpp>
#include <m1infer/weights/weight_pack.hpp>

#include "qwen4exp_test_model.hpp"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace {

using namespace m1infer::core;
using namespace q4test;
using m1infer::weights::GgmlType;

constexpr std::uint32_t kNextnVocab = 16;
constexpr std::uint32_t kNextnQHeads = 4;
constexpr std::uint32_t kNextnKvHeads = 2;
constexpr float kNextnEps = 1e-6f;

std::vector<float> det_vec(std::size_t n, std::uint64_t seed, float scale = 0.25f) {
    std::vector<float> out(n);
    for (std::size_t i = 0; i < n; ++i) out[i] = synth_value(seed * 131u + i, scale);
    return out;
}

std::vector<float> ref_rmsnorm(const std::vector<float>& x, const std::vector<float>& w,
                               float eps) {
    double ss = 0.0;
    for (float v : x) ss += static_cast<double>(v) * v;
    const float inv = static_cast<float>(1.0 / std::sqrt(ss / x.size() + eps));
    std::vector<float> out(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) out[i] = x[i] * inv * w[i];
    return out;
}

std::vector<float> ref_grouped_rmsnorm(const std::vector<float>& x, const std::vector<float>& w,
                                       std::uint32_t hc, std::uint32_t d, float eps) {
    std::vector<float> out(hc * d);
    for (std::uint32_t s = 0; s < hc; ++s) {
        double ss = 0.0;
        for (std::uint32_t i = 0; i < d; ++i) {
            const double v = x[s * d + i];
            ss += v * v;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / d + eps));
        for (std::uint32_t i = 0; i < d; ++i) {
            out[s * d + i] = x[s * d + i] * inv * w[s * d + i];
        }
    }
    return out;
}

std::vector<float> ref_matvec(const std::vector<float>& w, std::uint32_t rows,
                              std::uint32_t cols, const std::vector<float>& x) {
    std::vector<float> out(rows, 0.0f);
    for (std::uint32_t r = 0; r < rows; ++r) {
        double acc = 0.0;
        for (std::uint32_t c = 0; c < cols; ++c) {
            acc += static_cast<double>(w[static_cast<std::size_t>(r) * cols + c]) * x[c];
        }
        out[r] = static_cast<float>(acc);
    }
    return out;
}

std::vector<SynTensor> make_nextn_model(bool with_body) {
    constexpr std::uint32_t H = kSynHc * kSynD;
    std::vector<SynTensor> ts;
    std::uint64_t salt = 1;
    auto add = [&](std::string name, std::vector<std::uint64_t> dims, float scale = 0.1f) {
        auto t = make_tensor(std::move(name), std::move(dims), GgmlType::F32, scale);
        auto* p = reinterpret_cast<float*>(t.data.data());
        const std::size_t elems = t.data.size() / sizeof(float);
        for (std::size_t i = 0; i < elems; ++i) {
            p[i] = synth_value(salt * 100003u + i, scale);
        }
        ++salt;
        ts.push_back(std::move(t));
    };

    add("token_embd.weight", {kSynD, kNextnVocab});
    add("output.weight", {kSynD, kNextnVocab});
    add("output_hc_norm.weight", {H}, 0.5f);
    add("output_hc_down.weight", {H, kSynLowRank});
    add("output_hc_up.weight", {kSynLowRank, H});

    // Trunk layer 0 (SSM)
    {
        const std::string p = "blk.0.";
        add(p + "hc_attn_norm.weight", {H}, 0.5f);
        add(p + "hc_attn_down_inject.weight", {H, kSynLowRank + kSynHc});
        add(p + "hc_attn_up.weight", {kSynLowRank, H});
        add(p + "hc_ffn_norm.weight", {H}, 0.5f);
        add(p + "hc_ffn_down_inject.weight", {H, kSynLowRank + kSynHc});
        add(p + "hc_ffn_up.weight", {kSynLowRank, H});
        add(p + "ffn_gate_inp.weight", {kSynD, kSynExperts});
        add(p + "ffn_gate_inp_shexp.weight", {kSynD});
        add(p + "ffn_gate_exps.weight", {kSynD, kSynExpertFF, kSynExperts});
        add(p + "ffn_up_exps.weight", {kSynD, kSynExpertFF, kSynExperts});
        add(p + "ffn_down_exps.weight", {kSynExpertFF, kSynD, kSynExperts});
        add(p + "ffn_gate_shexp.weight", {kSynD, kSynSharedFF});
        add(p + "ffn_up_shexp.weight", {kSynD, kSynSharedFF});
        add(p + "ffn_down_shexp.weight", {kSynSharedFF, kSynD});
        add(p + "attn_qkv_gate.weight", {kSynD, kSynQkv + kSynInner});
        add(p + "ssm_a", {kSynVHeads}, 0.02f);
        add(p + "ssm_beta_alpha.weight", {kSynD, 2 * kSynVHeads});
        add(p + "ssm_conv1d.weight", {4, kSynQkv});
        add(p + "ssm_dt.bias", {kSynVHeads});
        add(p + "ssm_norm.weight", {kSynHeadDim}, 0.5f);
        add(p + "ssm_out.weight", {kSynInner, kSynD});
    }

    // Embedded nextn MTP block at layer 1 (matches real Qwen4-35B-A3B blk.40 layout:
    // attn_q.weight is [d_model, 2 * n_q_heads * d_head] with interleaved [q, gate]).
    {
        const std::string p = "blk.1.";
        add(p + "nextn.eh_proj.weight", {2 * kSynD, kSynD});
        add(p + "nextn.enorm.weight", {kSynD}, 0.5f);
        add(p + "nextn.hnorm.weight", {H}, 0.5f);
        add(p + "nextn.hc_head_down.weight", {H, kSynLowRank});
        add(p + "nextn.hc_head_norm.weight", {H}, 0.5f);
        add(p + "nextn.hc_head_up.weight", {kSynLowRank, H});
        if (with_body) {
            add(p + "hc_attn_norm.weight", {H}, 0.5f);
            add(p + "hc_attn_down_inject.weight", {H, kSynLowRank + kSynHc});
            add(p + "hc_attn_up.weight", {kSynLowRank, H});
            add(p + "hc_ffn_norm.weight", {H}, 0.5f);
            add(p + "hc_ffn_down_inject.weight", {H, kSynLowRank + kSynHc});
            add(p + "hc_ffn_up.weight", {kSynLowRank, H});
            add(p + "attn_q.weight", {kSynD, 2 * kNextnQHeads * kSynHeadDim});
            add(p + "attn_k.weight", {kSynD, kNextnKvHeads * kSynHeadDim});
            add(p + "attn_v.weight", {kSynD, kNextnKvHeads * kSynHeadDim});
            add(p + "attn_output.weight", {kNextnQHeads * kSynHeadDim, kSynD});
            add(p + "attn_q_norm.weight", {kSynHeadDim}, 0.5f);
            add(p + "attn_k_norm.weight", {kSynHeadDim}, 0.5f);
            add(p + "ffn_gate_inp.weight", {kSynD, kSynExperts});
            add(p + "ffn_gate_inp_shexp.weight", {kSynD});
            add(p + "ffn_gate_exps.weight", {kSynD, kSynExpertFF, kSynExperts});
            add(p + "ffn_up_exps.weight", {kSynD, kSynExpertFF, kSynExperts});
            add(p + "ffn_down_exps.weight", {kSynExpertFF, kSynD, kSynExperts});
            add(p + "ffn_gate_shexp.weight", {kSynD, kSynSharedFF});
            add(p + "ffn_up_shexp.weight", {kSynD, kSynSharedFF});
            add(p + "ffn_down_shexp.weight", {kSynSharedFF, kSynD});
        }
    }
    return ts;
}

void write_nextn_metadata(GgufBuilder& b) {
    b.write_kv_string("general.architecture", "qwen4exp");
    b.write_kv_u32("qwen4exp.block_count", 2);
    b.write_kv_u32("qwen4exp.nextn_predict_layers", 1);
    b.write_kv_u32("qwen4exp.embedding_length", kSynD);
    b.write_kv_u32("qwen4exp.attention.head_count", kNextnQHeads);
    b.write_kv_u32("qwen4exp.attention.head_count_kv", kNextnKvHeads);
    b.write_kv_u32("qwen4exp.attention.key_length", kSynHeadDim);
    b.write_kv_u32("qwen4exp.full_attention_interval", 4);
    b.write_kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", kNextnEps);
    b.write_kv_f32("qwen4exp.rope.freq_base", 10000.0f);
    b.write_kv_u32("qwen4exp.rope.dimension_count", 8);
    b.write_kv_i32_array("qwen4exp.rope.dimension_sections", {2, 2, 2, 2});
    b.write_kv_u32("qwen4exp.ssm.conv_kernel", 4);
    b.write_kv_u32("qwen4exp.ssm.state_size", kSynHeadDim);
    b.write_kv_u32("qwen4exp.ssm.group_count", kSynHeads);
    b.write_kv_u32("qwen4exp.ssm.time_step_rank", kSynVHeads);
    b.write_kv_u32("qwen4exp.ssm.inner_size", kSynInner);
    b.write_kv_u32("qwen4exp.expert_count", kSynExperts);
    b.write_kv_u32("qwen4exp.expert_used_count", 2);
    b.write_kv_u32("qwen4exp.expert_feed_forward_length", kSynExpertFF);
    b.write_kv_u32("qwen4exp.expert_shared_feed_forward_length", kSynSharedFF);
    b.write_kv_u32("qwen4exp.hyper_connection.count", kSynHc);
    b.write_kv_u32("qwen4exp.hyper_connection.low_rank", kSynLowRank);
    b.write_kv_u32("qwen4exp.attention.indexer.head_count", 2);
    b.write_kv_u32("qwen4exp.attention.indexer.key_length", 8);
    b.write_kv_u32("qwen4exp.attention.indexer.top_k", 8);
    b.write_kv_u32("qwen4exp.ple.ngram_size", 3);
    b.write_kv_u32("qwen4exp.ple.heads_per_ngram", 2);
    b.write_kv_u32("qwen4exp.ple.conv_kernel", 4);
    b.write_kv_u32("qwen4exp.embedding_length_per_layer_input", kFwdPleEmbd);
    b.write_kv_u32("qwen4exp.ple.eos_token_id", 100);
    b.write_kv_u32("qwen4exp.ple.image_token_id", 101);
    b.write_kv_u32("tokenizer.ggml.eos_token_id", 99);
    b.write_kv_i32_array("qwen4exp.ple.layers", {});
    b.write_kv_u64_array("qwen4exp.ple.head_offsets", {0, 16, 32, 48});
    b.write_kv_u64_array("qwen4exp.ple.head_vocab_sizes", {16, 16, 16, 16});
    b.write_kv_u64_array("qwen4exp.ple.layer_multipliers", {3, 5, 7});
    b.write_kv_bool_array("qwen4exp.attention.recurrent_layers", {true, false});
    b.write_kv_i32_array("qwen4exp.attention.compress_ratios", {0, 0});
    b.write_kv_u32("qwen4exp.vocab_size", kNextnVocab);
    b.write_kv_u32("qwen4exp.context_length", 64);
}

SingleModelFile write_nextn_model(const std::string& stem,
                                  const std::vector<SynTensor>& tensors) {
    SingleModelFile out;
    out.path = std::filesystem::temp_directory_path() / (stem + ".gguf");
    GgufBuilder meta;
    write_nextn_metadata(meta);

    GgufBuilder b;
    b.write_header(tensors.size(), meta.kv_count);
    b.buf.insert(b.buf.end(), meta.buf.begin(), meta.buf.end());

    std::vector<std::uint64_t> offsets;
    std::uint64_t cursor = 0;
    for (const auto& t : tensors) {
        offsets.push_back(cursor);
        cursor += t.data.size();
        cursor = (cursor + 31u) & ~std::uint64_t(31u);
    }
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        b.write_tensor_info(tensors[i].name, tensors[i].dims, tensors[i].type, offsets[i]);
    }
    b.pad_to(32);
    const std::uint64_t data_start = b.buf.size();
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        while (b.buf.size() - data_start < offsets[i]) b.buf.push_back(0);
        b.buf.insert(b.buf.end(), tensors[i].data.begin(), tensors[i].data.end());
    }
    std::ofstream file(out.path, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(b.buf.data()),
               static_cast<std::streamsize>(b.buf.size()));
    return out;
}

} // namespace

TEST_CASE("Qwen4ExpNextnHead project_input_cpu matches per-stream and mean-stream formulas") {
    auto tensors = make_nextn_model(/*with_body=*/true);
    auto file = write_nextn_model("m1infer_qwen4exp_nextn_proj", tensors);
    auto gguf = m1infer::weights::GgufFile::open(file.path);
    auto weights = Qwen4ExpWeights::bind(gguf);

    const auto h = det_vec(kSynHc * kSynD, 77, 0.3f);
    const auto e = det_vec(kSynD, 88, 0.3f);
    const auto e_n = ref_rmsnorm(e, weights.read_f32("blk.1.nextn.enorm.weight"), kNextnEps);
    const auto h_n = ref_grouped_rmsnorm(h, weights.read_f32("blk.1.nextn.hnorm.weight"),
                                         kSynHc, kSynD, kNextnEps);
    const auto eh_proj = weights.read_f32("blk.1.nextn.eh_proj.weight");

    // 1. Per-stream EH grouped norm produces 4 distinct streams.
    {
        Qwen4ExpNextnHead head(weights, Qwen4ExpNextnInputFormula::PerStream_EH_GroupedNorm);
        CHECK(head.layer_index() == 1);
        CHECK(head.has_body());

        const auto got = head.project_input_cpu(h, e);
        REQUIRE(got.size() == kSynHc * kSynD);
        for (std::uint32_t s = 0; s < kSynHc; ++s) {
            std::vector<float> cat(2 * kSynD, 0.0f);
            for (std::uint32_t i = 0; i < kSynD; ++i) {
                cat[i] = e_n[i];
                cat[kSynD + i] = h_n[s * kSynD + i];
            }
            const auto proj = ref_matvec(eh_proj, kSynD, 2 * kSynD, cat);
            for (std::uint32_t i = 0; i < kSynD; ++i) {
                CHECK(got[s * kSynD + i] == doctest::Approx(proj[i]).epsilon(1e-5));
            }
        }
        // Streams must be distinct (stream 0 != stream 1).
        bool any_diff = false;
        for (std::uint32_t i = 0; i < kSynD; ++i) {
            if (std::abs(got[i] - got[kSynD + i]) > 1e-4f) any_diff = true;
        }
        CHECK(any_diff);
    }

    // 2. Mean-streams EH grouped norm replicates one projection across streams.
    {
        Qwen4ExpNextnHead head(weights, Qwen4ExpNextnInputFormula::MeanStreams_EH_GroupedNorm);
        const auto got = head.project_input_cpu(h, e);
        REQUIRE(got.size() == kSynHc * kSynD);

        std::vector<float> cat(2 * kSynD, 0.0f);
        for (std::uint32_t i = 0; i < kSynD; ++i) {
            cat[i] = e_n[i];
            float sum = 0.0f;
            for (std::uint32_t s = 0; s < kSynHc; ++s) sum += h_n[s * kSynD + i];
            cat[kSynD + i] = sum / static_cast<float>(kSynHc);
        }
        const auto proj = ref_matvec(eh_proj, kSynD, 2 * kSynD, cat);
        for (std::uint32_t s = 0; s < kSynHc; ++s) {
            for (std::uint32_t i = 0; i < kSynD; ++i) {
                CHECK(got[s * kSynD + i] == doctest::Approx(proj[i]).epsilon(1e-5));
            }
        }
    }

    // 3. Shape mismatch throws std::invalid_argument.
    {
        Qwen4ExpNextnHead head(weights);
        std::vector<float> bad_h(kSynD, 0.0f);
        CHECK_THROWS_AS(head.project_input_cpu(bad_h, e), std::invalid_argument);
    }
}

TEST_CASE("Qwen4ExpNextnHead forward_logits_cpu matches independent scalar CPU reference across positions") {
    auto tensors = make_nextn_model(/*with_body=*/true);
    auto file = write_nextn_model("m1infer_qwen4exp_nextn_parity", tensors);
    auto gguf = m1infer::weights::GgufFile::open(file.path);
    auto weights = Qwen4ExpWeights::bind(gguf);

    for (auto formula : {Qwen4ExpNextnInputFormula::PerStream_EH_GroupedNorm,
                         Qwen4ExpNextnInputFormula::MeanStreams_EH_GroupedNorm,
                         Qwen4ExpNextnInputFormula::HcHeadMix_HE}) {
        Qwen4ExpNextnHead head(weights, formula);
        auto st_fast = head.create_state(8);
        auto st_ref = head.create_state(8);

        for (std::uint32_t pos = 0; pos < 3; ++pos) {
            const auto h = det_vec(kSynHc * kSynD, 11 + pos * 7, 0.35f);
            const auto e = weights.read_rows("token_embd.weight", pos + 1, 1);

            std::vector<float> fast_streams;
            std::vector<float> fast_logits;
            Qwen4ExpNextnTimings timings;
            const std::int32_t top1 = head.predict_top1_cpu(
                h, e, pos, st_fast, &fast_streams, &fast_logits, &timings);

            std::vector<float> ref_streams;
            const auto ref_logits = reference_nextn_forward_logits(
                weights, h, e, pos, st_ref, formula, &ref_streams);

            REQUIRE(fast_logits.size() == kNextnVocab);
            REQUIRE(ref_logits.size() == kNextnVocab);
            REQUIRE(fast_streams.size() == kSynHc * kSynD);
            REQUIRE(ref_streams.size() == kSynHc * kSynD);
            CHECK(st_fast.n_tokens == pos + 1);
            CHECK(st_ref.n_tokens == pos + 1);
            CHECK(timings.body_ms >= 0.0);
            CHECK(timings.lm_head_ms >= 0.0);

            std::int32_t ref_top1 = 0;
            for (std::size_t i = 0; i < kNextnVocab; ++i) {
                CHECK(std::isfinite(fast_logits[i]));
                CHECK(fast_logits[i] == doctest::Approx(ref_logits[i]).epsilon(1e-4));
                if (ref_logits[i] > ref_logits[ref_top1]) ref_top1 = static_cast<std::int32_t>(i);
            }
            CHECK(top1 == ref_top1);
            for (std::size_t i = 0; i < fast_streams.size(); ++i) {
                CHECK(fast_streams[i] == doctest::Approx(ref_streams[i]).epsilon(1e-4));
            }
        }

        // Reset reproduces pos=0 identically.
        st_fast.reset();
        CHECK(st_fast.n_tokens == 0);
        const auto h0 = det_vec(kSynHc * kSynD, 11, 0.35f);
        const auto e0 = weights.read_rows("token_embd.weight", 1, 1);
        auto st_fresh = head.create_state(8);
        const auto l_reset = head.forward_logits_cpu(h0, e0, 0, st_fast);
        const auto l_fresh = head.forward_logits_cpu(h0, e0, 0, st_fresh);
        for (std::size_t i = 0; i < l_reset.size(); ++i) {
            CHECK(l_reset[i] == doctest::Approx(l_fresh[i]).epsilon(1e-6));
        }
    }
}

TEST_CASE("Qwen4ExpNextnHead full attention applies interleaved Q-gate sigmoid gating") {
    auto tensors_a = make_nextn_model(/*with_body=*/true);
    auto tensors_b = tensors_a;
    // Set the gate rows (interleaved second half of each head) in blk.1.attn_q.weight
    // to large positive vs large negative values so sigmoid(gate) swings from ~1 to ~0.
    auto set_gate = [](std::vector<SynTensor>& ts, float bias) {
        for (auto& t : ts) {
            if (t.name == "blk.1.attn_q.weight") {
                auto* p = reinterpret_cast<float*>(t.data.data());
                for (std::uint32_t h = 0; h < kNextnQHeads; ++h) {
                    for (std::uint32_t r = 0; r < kSynHeadDim; ++r) {
                        const std::size_t row =
                            static_cast<std::size_t>(h * 2 * kSynHeadDim + kSynHeadDim + r);
                        for (std::uint32_t c = 0; c < kSynD; ++c) {
                            p[row * kSynD + c] = bias;
                        }
                    }
                }
            }
        }
    };
    set_gate(tensors_a, 8.0f);
    set_gate(tensors_b, -8.0f);

    auto fa = write_nextn_model("m1infer_qwen4exp_nextn_qgate_a", tensors_a);
    auto fb = write_nextn_model("m1infer_qwen4exp_nextn_qgate_b", tensors_b);
    auto ga = m1infer::weights::GgufFile::open(fa.path);
    auto gb = m1infer::weights::GgufFile::open(fb.path);
    auto wa = Qwen4ExpWeights::bind(ga);
    auto wb = Qwen4ExpWeights::bind(gb);

    Qwen4ExpNextnHead ha(wa);
    Qwen4ExpNextnHead hb(wb);
    auto sta = ha.create_state(4);
    auto stb = hb.create_state(4);
    const auto h0 = det_vec(kSynHc * kSynD, 42, 0.35f);
    const auto e0 = wa.read_rows("token_embd.weight", 1, 1);

    const auto sa = ha.forward_streams_cpu(h0, e0, 0, sta);
    const auto sb = hb.forward_streams_cpu(h0, e0, 0, stb);
    float max_diff = 0.0f;
    for (std::size_t i = 0; i < sa.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(sa[i] - sb[i]));
    }
    CHECK(max_diff > 1e-3f);
}

TEST_CASE("Qwen4ExpNextnHead matches identically across GgufFile, WeightPack(GGUF), WeightPack(.m1pack), and external output pointer") {
    auto tensors = make_nextn_model(/*with_body=*/true);
    auto file = write_nextn_model("m1infer_qwen4exp_nextn_wp", tensors);
    const auto m1pack_path =
        std::filesystem::temp_directory_path() / "m1infer_qwen4exp_nextn_wp.m1pack";
    struct Cleanup {
        std::filesystem::path p;
        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }
    } cleanup{m1pack_path};

    m1infer::weights::pack_gguf_to_m1pack(file.path, m1pack_path);

    auto gguf = m1infer::weights::GgufFile::open(file.path);
    auto wp_gguf = m1infer::weights::WeightPack::open(file.path);
    auto wp_pack = m1infer::weights::WeightPack::open(m1pack_path);

    auto w_gguf = Qwen4ExpWeights::bind(gguf);
    auto w_wp_gguf = Qwen4ExpWeights::bind(wp_gguf);
    auto w_wp_pack = Qwen4ExpWeights::bind(wp_pack);

    const auto raw_output = w_gguf.read_raw("output.weight");
    Qwen4ExpNextnHead h_gguf(w_gguf);
    Qwen4ExpNextnHead h_wp_gguf(w_wp_gguf);
    Qwen4ExpNextnHead h_wp_pack(w_wp_pack, Qwen4ExpNextnInputFormula::PerStream_EH_GroupedNorm,
                                raw_output.data());

    auto st_gguf = h_gguf.create_state(4);
    auto st_wp_gguf = h_wp_gguf.create_state(4);
    auto st_wp_pack = h_wp_pack.create_state(4);
    auto st_ref_pack = h_wp_pack.create_state(4);

    for (std::uint32_t pos = 0; pos < 2; ++pos) {
        const auto h = det_vec(kSynHc * kSynD, 50 + pos * 13, 0.3f);
        const auto e = w_gguf.read_rows("token_embd.weight", pos + 3, 1);

        const auto lg = h_gguf.forward_logits_cpu(h, e, pos, st_gguf);
        const auto lwg = h_wp_gguf.forward_logits_cpu(h, e, pos, st_wp_gguf);
        const auto lwp = h_wp_pack.forward_logits_cpu(h, e, pos, st_wp_pack);
        const auto lref = reference_nextn_forward_logits(w_wp_pack, h, e, pos, st_ref_pack);

        REQUIRE(lg.size() == kNextnVocab);
        for (std::size_t i = 0; i < kNextnVocab; ++i) {
            CHECK(lwg[i] == doctest::Approx(lg[i]).epsilon(1e-6));
            CHECK(lwp[i] == doctest::Approx(lg[i]).epsilon(1e-6));
            CHECK(lref[i] == doctest::Approx(lg[i]).epsilon(1e-4));
        }
    }
}

TEST_CASE("Qwen4ExpNextnHead handles head-only models without body tensors") {
    auto tensors = make_nextn_model(/*with_body=*/false);
    auto file = write_nextn_model("m1infer_qwen4exp_nextn_headonly", tensors);
    auto gguf = m1infer::weights::GgufFile::open(file.path);
    auto weights = Qwen4ExpWeights::bind(gguf);

    Qwen4ExpNextnHead head(weights);
    CHECK(head.layer_index() == 1);
    CHECK_FALSE(head.has_body());

    const auto h = det_vec(kSynHc * kSynD, 9, 0.2f);
    const auto e = det_vec(kSynD, 10, 0.2f);
    const auto proj = head.project_input_cpu(h, e);
    CHECK(proj.size() == kSynHc * kSynD);
    const auto logits = head.logits_cpu(proj);
    CHECK(logits.size() == kNextnVocab);

    auto st = head.create_state(4);
    CHECK_THROWS_AS(head.forward_streams_cpu(h, e, 0, st), std::runtime_error);
}

TEST_CASE("Qwen4ExpMetalRunner eval_logits_and_streams_f32 matches eval_logits_f32 and captures all token streams") {
    // Metal-friendly geometry (d_head=32 multiple of 32, d_model=64).
    constexpr std::uint32_t kMD = 64;
    constexpr std::uint32_t kMHc = 4;
    constexpr std::uint32_t kMLowRank = 8;
    constexpr std::uint32_t kMHeads = 4;
    constexpr std::uint32_t kMVHeads = 4;
    constexpr std::uint32_t kMHeadDim = 32;
    constexpr std::uint32_t kMInner = kMVHeads * kMHeadDim;
    constexpr std::uint32_t kMQkv = (2 * 2 + kMVHeads) * kMHeadDim;
    constexpr std::uint32_t kMExperts = 4;
    constexpr std::uint32_t kMExpertFF = 64;
    constexpr std::uint32_t kMSharedFF = 64;
    constexpr std::uint32_t kMH = kMHc * kMD;
    constexpr std::uint32_t kMVocab = 12;

    std::vector<SynTensor> tensors;
    auto add = [&](std::string name, std::vector<std::uint64_t> dims) {
        tensors.push_back(make_tensor(std::move(name), std::move(dims), GgmlType::F32, 0.1f));
    };
    add("token_embd.weight", {kMD, kMVocab});
    add("output.weight", {kMD, kMVocab});
    add("output_hc_norm.weight", {kMH});
    add("output_hc_down.weight", {kMH, kMLowRank});
    add("output_hc_up.weight", {kMLowRank, kMH});

    // Trunk layer 0 (SSM) + nextn layer 1 (head-only, skipped by Metal trunk).
    {
        const std::string p = "blk.0.";
        add(p + "hc_attn_norm.weight", {kMH});
        add(p + "hc_attn_down_inject.weight", {kMH, kMLowRank + kMHc});
        add(p + "hc_attn_up.weight", {kMLowRank, kMH});
        add(p + "hc_ffn_norm.weight", {kMH});
        add(p + "hc_ffn_down_inject.weight", {kMH, kMLowRank + kMHc});
        add(p + "hc_ffn_up.weight", {kMLowRank, kMH});
        add(p + "ffn_gate_inp.weight", {kMD, kMExperts});
        add(p + "ffn_gate_inp_shexp.weight", {kMD});
        add(p + "ffn_gate_exps.weight", {kMD, kMExpertFF, kMExperts});
        add(p + "ffn_up_exps.weight", {kMD, kMExpertFF, kMExperts});
        add(p + "ffn_down_exps.weight", {kMExpertFF, kMD, kMExperts});
        add(p + "ffn_gate_shexp.weight", {kMD, kMSharedFF});
        add(p + "ffn_up_shexp.weight", {kMD, kMSharedFF});
        add(p + "ffn_down_shexp.weight", {kMSharedFF, kMD});
        add(p + "attn_qkv_gate.weight", {kMD, kMQkv + kMInner});
        add(p + "ssm_a", {kMVHeads});
        add(p + "ssm_beta_alpha.weight", {kMD, 2 * kMVHeads});
        add(p + "ssm_conv1d.weight", {4, kMQkv});
        add(p + "ssm_dt.bias", {kMVHeads});
        add(p + "ssm_norm.weight", {kMHeadDim});
        add(p + "ssm_out.weight", {kMInner, kMD});
    }
    {
        const std::string p = "blk.1.";
        add(p + "nextn.eh_proj.weight", {2 * kMD, kMD});
        add(p + "nextn.enorm.weight", {kMD});
        add(p + "nextn.hnorm.weight", {kMH});
        add(p + "nextn.hc_head_down.weight", {kMH, kMLowRank});
        add(p + "nextn.hc_head_norm.weight", {kMH});
        add(p + "nextn.hc_head_up.weight", {kMLowRank, kMH});
    }

    SingleModelFile file;
    file.path = std::filesystem::temp_directory_path() / "m1infer_qwen4exp_nextn_metal_streams.gguf";
    {
        GgufBuilder meta;
        meta.write_kv_string("general.architecture", "qwen4exp");
        meta.write_kv_u32("qwen4exp.block_count", 2);
        meta.write_kv_u32("qwen4exp.nextn_predict_layers", 1);
        meta.write_kv_u32("qwen4exp.embedding_length", kMD);
        meta.write_kv_u32("qwen4exp.attention.head_count", kMHeads);
        meta.write_kv_u32("qwen4exp.attention.head_count_kv", 2);
        meta.write_kv_u32("qwen4exp.attention.key_length", kMHeadDim);
        meta.write_kv_u32("qwen4exp.full_attention_interval", 4);
        meta.write_kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
        meta.write_kv_f32("qwen4exp.rope.freq_base", 10000.0f);
        meta.write_kv_u32("qwen4exp.rope.dimension_count", 8);
        meta.write_kv_i32_array("qwen4exp.rope.dimension_sections", {2, 2, 2, 2});
        meta.write_kv_u32("qwen4exp.context_length", 128);
        meta.write_kv_u32("qwen4exp.ssm.conv_kernel", 4);
        meta.write_kv_u32("qwen4exp.ssm.state_size", kMHeadDim);
        meta.write_kv_u32("qwen4exp.ssm.group_count", 2);
        meta.write_kv_u32("qwen4exp.ssm.time_step_rank", kMVHeads);
        meta.write_kv_u32("qwen4exp.ssm.inner_size", kMInner);
        meta.write_kv_u32("qwen4exp.expert_count", kMExperts);
        meta.write_kv_u32("qwen4exp.expert_used_count", 2);
        meta.write_kv_u32("qwen4exp.expert_feed_forward_length", kMExpertFF);
        meta.write_kv_u32("qwen4exp.expert_shared_feed_forward_length", kMSharedFF);
        meta.write_kv_u32("qwen4exp.hyper_connection.count", kMHc);
        meta.write_kv_u32("qwen4exp.hyper_connection.low_rank", kMLowRank);
        meta.write_kv_u32("qwen4exp.attention.indexer.head_count", 2);
        meta.write_kv_u32("qwen4exp.attention.indexer.key_length", 8);
        meta.write_kv_u32("qwen4exp.attention.indexer.top_k", 8);
        meta.write_kv_u32("qwen4exp.ple.ngram_size", 3);
        meta.write_kv_u32("qwen4exp.ple.heads_per_ngram", 2);
        meta.write_kv_u32("qwen4exp.ple.conv_kernel", 4);
        meta.write_kv_u32("qwen4exp.embedding_length_per_layer_input", 8);
        meta.write_kv_u32("qwen4exp.ple.eos_token_id", 100);
        meta.write_kv_u32("qwen4exp.ple.image_token_id", 101);
        meta.write_kv_u32("tokenizer.ggml.eos_token_id", 9);
        meta.write_kv_i32_array("qwen4exp.ple.layers", {});
        meta.write_kv_u64_array("qwen4exp.ple.head_offsets", {0, 16, 32, 48});
        meta.write_kv_u64_array("qwen4exp.ple.head_vocab_sizes", {16, 16, 16, 16});
        meta.write_kv_u64_array("qwen4exp.ple.layer_multipliers", {3, 5, 7});
        meta.write_kv_bool_array("qwen4exp.attention.recurrent_layers", {1, 0});
        meta.write_kv_i32_array("qwen4exp.attention.compress_ratios", {0, 0});

        GgufBuilder b;
        b.write_header(tensors.size(), meta.kv_count);
        b.buf.insert(b.buf.end(), meta.buf.begin(), meta.buf.end());
        std::vector<std::uint64_t> offsets;
        std::uint64_t cursor = 0;
        for (const auto& t : tensors) {
            offsets.push_back(cursor);
            cursor += t.data.size();
            cursor = (cursor + 31u) & ~std::uint64_t(31u);
        }
        for (std::size_t i = 0; i < tensors.size(); ++i) {
            b.write_tensor_info(tensors[i].name, tensors[i].dims, tensors[i].type, offsets[i]);
        }
        b.pad_to(32);
        const std::uint64_t data_start = b.buf.size();
        for (std::size_t i = 0; i < tensors.size(); ++i) {
            while (b.buf.size() - data_start < offsets[i]) b.buf.push_back(0);
            b.buf.insert(b.buf.end(), tensors[i].data.begin(), tensors[i].data.end());
        }
        std::ofstream out(file.path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(b.buf.data()),
                  static_cast<std::streamsize>(b.buf.size()));
    }

    auto pack = m1infer::weights::WeightPack::open(file.path);

    MemoryLedger ledger(1.0);
    ExpertStreamedLoadOptions lopts;
    lopts.scratch_bytes = 32ULL * 1024 * 1024;
    lopts.prefix_state_cap_bytes = 32ULL * 1024 * 1024;
    lopts.expert_cache_capacity_bytes_override = 16ULL * 1024 * 1024;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

    Qwen4ExpMetalRunnerOptions ropts;
    ropts.max_chunk_tokens = 2; // force 2 chunks for 4 tokens
    ropts.kv_type = m1infer::metal::KvQuantType::Q8_0;
    Qwen4ExpMetalRunner runner(pool, &ledger, ropts);

    const std::vector<std::int32_t> tokens = {1, 3, 5, 7};
    const std::size_t H = static_cast<std::size_t>(kMHc) * kMD;

    auto st_base = runner.create_state(16, m1infer::metal::KvQuantType::Q8_0);
    const auto logits_base = runner.eval_logits_f32(tokens, st_base, 0);

    auto st_cap = runner.create_state(16, m1infer::metal::KvQuantType::Q8_0);
    std::vector<float> captured;
    const auto logits_cap = runner.eval_logits_and_streams_f32(tokens, st_cap, 0, captured);

    REQUIRE(logits_cap.size() == logits_base.size());
    for (std::size_t i = 0; i < logits_base.size(); ++i) {
        CHECK(logits_cap[i] == doctest::Approx(logits_base[i]).epsilon(1e-5));
    }
    REQUIRE(captured.size() == tokens.size() * H);
    REQUIRE(st_cap.last_streams.size() == H);
    for (std::size_t i = 0; i < H; ++i) {
        CHECK(captured[(tokens.size() - 1) * H + i] ==
              doctest::Approx(st_base.last_streams[i]).epsilon(1e-5));
    }

    // Compare each captured row against single-token step evaluation.
    auto st_step = runner.create_state(16, m1infer::metal::KvQuantType::Q8_0);
    for (std::uint32_t t = 0; t < tokens.size(); ++t) {
        const std::int32_t one[1] = {tokens[t]};
        runner.eval_logits_f32(one, st_step, t);
        for (std::size_t i = 0; i < H; ++i) {
            CHECK(captured[t * H + i] == doctest::Approx(st_step.last_streams[i]).epsilon(2e-2));
        }
    }

    const auto snap = runner.snapshot();
    CHECK(snap.invariants_ok());
    CHECK(snap.expert_cache.hits + snap.expert_cache.misses > 0);
}

TEST_CASE("AdaptiveDraftController: default K=2, step-down, probe-up, and reset") {
    AdaptiveSpecConfig cfg;
    cfg.max_k = 2;
    cfg.min_hit_rate_for_k2 = 0.85;
    cfg.min_hit_rate_for_k1 = 0.70;
    cfg.min_accept_for_k2 = 0.60;
    cfg.min_accept_for_k1 = 0.40;
    cfg.warmup_steps = 2;
    cfg.probe_interval = 3;
    cfg.ema_alpha = 0.5;

    AdaptiveDraftController ctrl(cfg);
    CHECK(ctrl.current_k() == 2);

    // High hit rate + high acceptance stays at K=2.
    CHECK(ctrl.observe(2, 2, 0.92) == 2);
    CHECK(ctrl.observe(2, 2, 0.90) == 2);

    // Cache hit rate drop below 85% steps down to K=1 immediately.
    CHECK(ctrl.observe(2, 2, 0.80) == 1);
    // Drop below 70% steps down to K=0 immediately.
    CHECK(ctrl.observe(1, 1, 0.65) == 0);

    // Recovery probes back up after probe_interval good steps.
    CHECK(ctrl.observe(0, 0, 0.95) == 0);
    CHECK(ctrl.observe(0, 0, 0.95) == 0);
    CHECK(ctrl.observe(0, 0, 0.95) == 1);
    CHECK(ctrl.observe(1, 1, 0.95) == 1);
    CHECK(ctrl.observe(1, 1, 0.95) == 1);
    CHECK(ctrl.observe(1, 1, 0.95) == 2);

    // Low rolling acceptance steps down to K=1 then K=0.
    ctrl.reset();
    CHECK(ctrl.current_k() == 2);
    CHECK(ctrl.total_steps() == 0);
    CHECK(ctrl.observe(2, 1, 0.95) == 2); // warmup step 1 (ema=0.5)
    CHECK(ctrl.observe(2, 1, 0.95) == 1); // warmup step 2 (ema=0.5 < 0.60)
    CHECK(ctrl.observe(1, 0, 0.95) == 0); // ema=0.25 < 0.40 -> K=0
}

TEST_CASE("verify_greedy_speculative_logits: all, partial, zero, and K=0") {
    constexpr std::uint32_t V = 6;
    auto make_row = [&](std::uint32_t winner) {
        std::vector<float> row(V, -1.0f);
        row[winner] = 5.0f;
        return row;
    };
    auto concat_rows = [](std::initializer_list<std::vector<float>> rows) {
        std::vector<float> out;
        for (const auto& r : rows) out.insert(out.end(), r.begin(), r.end());
        return out;
    };

    // All K=2 drafts accepted -> emitted = [d0, d1, bonus]
    {
        const std::int32_t drafted[2] = {2, 4};
        const auto logits = concat_rows({make_row(2), make_row(4), make_row(5)});
        const auto res = verify_greedy_speculative_logits(drafted, logits, V);
        CHECK(res.accepted == 2);
        CHECK(res.bonus_token == 5);
        REQUIRE(res.emitted.size() == 3);
        CHECK(res.emitted[0] == 2);
        CHECK(res.emitted[1] == 4);
        CHECK(res.emitted[2] == 5);
    }
    // Partial accept (1 of 2) -> emitted = [d0, target1]
    {
        const std::int32_t drafted[2] = {2, 4};
        const auto logits = concat_rows({make_row(2), make_row(1), make_row(5)});
        const auto res = verify_greedy_speculative_logits(drafted, logits, V);
        CHECK(res.accepted == 1);
        CHECK(res.bonus_token == 1);
        REQUIRE(res.emitted.size() == 2);
        CHECK(res.emitted[0] == 2);
        CHECK(res.emitted[1] == 1);
    }
    // Zero accept (0 of 2) -> emitted = [target0]
    {
        const std::int32_t drafted[2] = {2, 4};
        const auto logits = concat_rows({make_row(3), make_row(4), make_row(5)});
        const auto res = verify_greedy_speculative_logits(drafted, logits, V);
        CHECK(res.accepted == 0);
        CHECK(res.bonus_token == 3);
        REQUIRE(res.emitted.size() == 1);
        CHECK(res.emitted[0] == 3);
    }
    // K=0 -> emitted = [argmax(row[0])]
    {
        const auto logits = make_row(4);
        const auto res = verify_greedy_speculative_logits({}, logits, V);
        CHECK(res.accepted == 0);
        CHECK(res.bonus_token == 4);
        REQUIRE(res.emitted.size() == 1);
        CHECK(res.emitted[0] == 4);
    }
}

TEST_CASE("Qwen4ExpSpeculativeSession step_greedy parity and nextn KV alignment (M=3, #241)") {
    constexpr std::uint32_t kMD = 64;
    constexpr std::uint32_t kMHc = 4;
    constexpr std::uint32_t kMLowRank = 8;
    constexpr std::uint32_t kMHeads = 4;
    constexpr std::uint32_t kMKvHeads = 2;
    constexpr std::uint32_t kMHeadDim = 32;
    constexpr std::uint32_t kMInner = kMHeads * kMHeadDim;
    constexpr std::uint32_t kMQkv = (2 * 2 + kMHeads) * kMHeadDim;
    constexpr std::uint32_t kMExperts = 4;
    constexpr std::uint32_t kMExpertFF = 64;
    constexpr std::uint32_t kMSharedFF = 64;
    constexpr std::uint32_t kMH = kMHc * kMD;
    constexpr std::uint32_t kMVocab = 12;

    std::vector<SynTensor> tensors;
    std::uint64_t salt = 1;
    auto add = [&](std::string name, std::vector<std::uint64_t> dims, float scale = 0.08f) {
        auto t = make_tensor(std::move(name), std::move(dims), GgmlType::F32, scale);
        auto* p = reinterpret_cast<float*>(t.data.data());
        const std::size_t elems = t.data.size() / sizeof(float);
        for (std::size_t i = 0; i < elems; ++i) {
            p[i] = synth_value(salt * 99991u + i, scale);
        }
        ++salt;
        tensors.push_back(std::move(t));
    };

    add("token_embd.weight", {kMD, kMVocab});
    add("output.weight", {kMD, kMVocab});
    add("output_hc_norm.weight", {kMH}, 0.5f);
    add("output_hc_down.weight", {kMH, kMLowRank});
    add("output_hc_up.weight", {kMLowRank, kMH});

    // Trunk layer 0 (SSM)
    {
        const std::string p = "blk.0.";
        add(p + "hc_attn_norm.weight", {kMH}, 0.5f);
        add(p + "hc_attn_down_inject.weight", {kMH, kMLowRank + kMHc});
        add(p + "hc_attn_up.weight", {kMLowRank, kMH});
        add(p + "hc_ffn_norm.weight", {kMH}, 0.5f);
        add(p + "hc_ffn_down_inject.weight", {kMH, kMLowRank + kMHc});
        add(p + "hc_ffn_up.weight", {kMLowRank, kMH});
        add(p + "ffn_gate_inp.weight", {kMD, kMExperts});
        add(p + "ffn_gate_inp_shexp.weight", {kMD});
        add(p + "ffn_gate_exps.weight", {kMD, kMExpertFF, kMExperts});
        add(p + "ffn_up_exps.weight", {kMD, kMExpertFF, kMExperts});
        add(p + "ffn_down_exps.weight", {kMExpertFF, kMD, kMExperts});
        add(p + "ffn_gate_shexp.weight", {kMD, kMSharedFF});
        add(p + "ffn_up_shexp.weight", {kMD, kMSharedFF});
        add(p + "ffn_down_shexp.weight", {kMSharedFF, kMD});
        add(p + "attn_qkv_gate.weight", {kMD, kMQkv + kMInner});
        add(p + "ssm_a", {kMHeads}, 0.02f);
        add(p + "ssm_beta_alpha.weight", {kMD, 2 * kMHeads});
        add(p + "ssm_conv1d.weight", {4, kMQkv});
        add(p + "ssm_dt.bias", {kMHeads});
        add(p + "ssm_norm.weight", {kMHeadDim}, 0.5f);
        add(p + "ssm_out.weight", {kMInner, kMD});
    }
    // Embedded nextn MTP block at layer 1 WITH full body.
    {
        const std::string p = "blk.1.";
        add(p + "nextn.eh_proj.weight", {2 * kMD, kMD});
        add(p + "nextn.enorm.weight", {kMD}, 0.5f);
        add(p + "nextn.hnorm.weight", {kMH}, 0.5f);
        add(p + "nextn.hc_head_down.weight", {kMH, kMLowRank});
        add(p + "nextn.hc_head_norm.weight", {kMH}, 0.5f);
        add(p + "nextn.hc_head_up.weight", {kMLowRank, kMH});
        add(p + "hc_attn_norm.weight", {kMH}, 0.5f);
        add(p + "hc_attn_down_inject.weight", {kMH, kMLowRank + kMHc});
        add(p + "hc_attn_up.weight", {kMLowRank, kMH});
        add(p + "hc_ffn_norm.weight", {kMH}, 0.5f);
        add(p + "hc_ffn_down_inject.weight", {kMH, kMLowRank + kMHc});
        add(p + "hc_ffn_up.weight", {kMLowRank, kMH});
        add(p + "attn_q.weight", {kMD, 2 * kMHeads * kMHeadDim});
        add(p + "attn_k.weight", {kMD, kMKvHeads * kMHeadDim});
        add(p + "attn_v.weight", {kMD, kMKvHeads * kMHeadDim});
        add(p + "attn_output.weight", {kMHeads * kMHeadDim, kMD});
        add(p + "attn_q_norm.weight", {kMHeadDim}, 0.5f);
        add(p + "attn_k_norm.weight", {kMHeadDim}, 0.5f);
        add(p + "ffn_gate_inp.weight", {kMD, kMExperts});
        add(p + "ffn_gate_inp_shexp.weight", {kMD});
        add(p + "ffn_gate_exps.weight", {kMD, kMExpertFF, kMExperts});
        add(p + "ffn_up_exps.weight", {kMD, kMExpertFF, kMExperts});
        add(p + "ffn_down_exps.weight", {kMExpertFF, kMD, kMExperts});
        add(p + "ffn_gate_shexp.weight", {kMD, kMSharedFF});
        add(p + "ffn_up_shexp.weight", {kMD, kMSharedFF});
        add(p + "ffn_down_shexp.weight", {kMSharedFF, kMD});
    }

    SingleModelFile file;
    file.path = std::filesystem::temp_directory_path() / "m1infer_qwen4exp_nextn_spec_opt.gguf";
    {
        GgufBuilder meta;
        meta.write_kv_string("general.architecture", "qwen4exp");
        meta.write_kv_u32("qwen4exp.block_count", 2);
        meta.write_kv_u32("qwen4exp.nextn_predict_layers", 1);
        meta.write_kv_u32("qwen4exp.embedding_length", kMD);
        meta.write_kv_u32("qwen4exp.attention.head_count", kMHeads);
        meta.write_kv_u32("qwen4exp.attention.head_count_kv", kMKvHeads);
        meta.write_kv_u32("qwen4exp.attention.key_length", kMHeadDim);
        meta.write_kv_u32("qwen4exp.full_attention_interval", 4);
        meta.write_kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
        meta.write_kv_f32("qwen4exp.rope.freq_base", 10000.0f);
        meta.write_kv_u32("qwen4exp.rope.dimension_count", 8);
        meta.write_kv_i32_array("qwen4exp.rope.dimension_sections", {2, 2, 2, 2});
        meta.write_kv_u32("qwen4exp.context_length", 128);
        meta.write_kv_u32("qwen4exp.ssm.conv_kernel", 4);
        meta.write_kv_u32("qwen4exp.ssm.state_size", kMHeadDim);
        meta.write_kv_u32("qwen4exp.ssm.group_count", 2);
        meta.write_kv_u32("qwen4exp.ssm.time_step_rank", kMHeads);
        meta.write_kv_u32("qwen4exp.ssm.inner_size", kMInner);
        meta.write_kv_u32("qwen4exp.expert_count", kMExperts);
        meta.write_kv_u32("qwen4exp.expert_used_count", 2);
        meta.write_kv_u32("qwen4exp.expert_feed_forward_length", kMExpertFF);
        meta.write_kv_u32("qwen4exp.expert_shared_feed_forward_length", kMSharedFF);
        meta.write_kv_u32("qwen4exp.hyper_connection.count", kMHc);
        meta.write_kv_u32("qwen4exp.hyper_connection.low_rank", kMLowRank);
        meta.write_kv_u32("qwen4exp.attention.indexer.head_count", 2);
        meta.write_kv_u32("qwen4exp.attention.indexer.key_length", 8);
        meta.write_kv_u32("qwen4exp.attention.indexer.top_k", 8);
        meta.write_kv_u32("qwen4exp.ple.ngram_size", 3);
        meta.write_kv_u32("qwen4exp.ple.heads_per_ngram", 2);
        meta.write_kv_u32("qwen4exp.ple.conv_kernel", 4);
        meta.write_kv_u32("qwen4exp.embedding_length_per_layer_input", 8);
        meta.write_kv_u32("qwen4exp.ple.eos_token_id", 100);
        meta.write_kv_u32("qwen4exp.ple.image_token_id", 101);
        meta.write_kv_u32("tokenizer.ggml.eos_token_id", 9);
        meta.write_kv_i32_array("qwen4exp.ple.layers", {});
        meta.write_kv_u64_array("qwen4exp.ple.head_offsets", {0, 16, 32, 48});
        meta.write_kv_u64_array("qwen4exp.ple.head_vocab_sizes", {16, 16, 16, 16});
        meta.write_kv_u64_array("qwen4exp.ple.layer_multipliers", {3, 5, 7});
        meta.write_kv_bool_array("qwen4exp.attention.recurrent_layers", {1, 0});
        meta.write_kv_i32_array("qwen4exp.attention.compress_ratios", {0, 0});

        GgufBuilder b;
        b.write_header(tensors.size(), meta.kv_count);
        b.buf.insert(b.buf.end(), meta.buf.begin(), meta.buf.end());
        std::vector<std::uint64_t> offsets;
        std::uint64_t cursor = 0;
        for (const auto& t : tensors) {
            offsets.push_back(cursor);
            cursor += t.data.size();
            cursor = (cursor + 31u) & ~std::uint64_t(31u);
        }
        for (std::size_t i = 0; i < tensors.size(); ++i) {
            b.write_tensor_info(tensors[i].name, tensors[i].dims, tensors[i].type, offsets[i]);
        }
        b.pad_to(32);
        const std::uint64_t data_start = b.buf.size();
        for (std::size_t i = 0; i < tensors.size(); ++i) {
            while (b.buf.size() - data_start < offsets[i]) b.buf.push_back(0);
            b.buf.insert(b.buf.end(), tensors[i].data.begin(), tensors[i].data.end());
        }
        std::ofstream out(file.path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(b.buf.data()),
                  static_cast<std::streamsize>(b.buf.size()));
    }

    auto pack = m1infer::weights::WeightPack::open(file.path);
    MemoryLedger ledger(1.0);
    ExpertStreamedLoadOptions lopts;
    lopts.scratch_bytes = 32ULL * 1024 * 1024;
    lopts.prefix_state_cap_bytes = 32ULL * 1024 * 1024;
    lopts.expert_cache_capacity_bytes_override = 16ULL * 1024 * 1024;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

    Qwen4ExpMetalRunnerOptions ropts;
    ropts.max_chunk_tokens = 4; // allow M=3 (K=2) batch verify
    ropts.kv_type = m1infer::metal::KvQuantType::Q8_0;
    Qwen4ExpMetalRunner runner(pool, &ledger, ropts);

    Qwen4ExpNextnHead nextn_head(runner.weights());
    AdaptiveSpecConfig acfg;
    acfg.max_k = 2;
    acfg.min_hit_rate_for_k2 = 0.0;
    acfg.min_hit_rate_for_k1 = 0.0;
    acfg.min_accept_for_k2 = 0.0;
    acfg.min_accept_for_k1 = 0.0;
    Qwen4ExpSpeculativeSession spec(runner, nextn_head, acfg);

    const std::vector<std::int32_t> prompt = {1, 2, 3};
    constexpr std::uint32_t kGen = 8;

    auto argmax_v = [](const std::vector<float>& v) -> std::int32_t {
        std::size_t best = 0;
        float bv = v[0];
        for (std::size_t i = 1; i < v.size(); ++i) {
            if (v[i] > bv) {
                bv = v[i];
                best = i;
            }
        }
        return static_cast<std::int32_t>(best);
    };

    // Baseline non-speculative greedy decode.
    auto ref_st = runner.create_state(32, m1infer::metal::KvQuantType::Q8_0);
    std::vector<std::int32_t> ref_gen;
    {
        std::int32_t tok = argmax_v(runner.eval_logits_f32(prompt, ref_st, 0));
        ref_gen.push_back(tok);
        while (ref_gen.size() < kGen) {
            const std::int32_t one[1] = {tok};
            tok = argmax_v(runner.eval_logits_f32(one, ref_st, ref_st.prefix.current_seq_len));
            ref_gen.push_back(tok);
        }
    }

    // Speculative decode with K=2 (M=3) and verify mtp_state.n_tokens alignment.
    auto spec_st = runner.create_state(32, m1infer::metal::KvQuantType::Q8_0);
    auto mtp_st = nextn_head.create_state(32);
    std::vector<float> prompt_streams;
    std::vector<std::int32_t> spec_gen;
    {
        std::int32_t tok = argmax_v(
            runner.eval_logits_and_streams_f32(prompt, spec_st, 0, prompt_streams));
        spec.prefill_nextn(prompt, prompt_streams, mtp_st);
        CHECK(mtp_st.n_tokens == prompt.size() - 1u);
        spec_gen.push_back(tok);
        while (spec_gen.size() < kGen) {
            const auto pre_p = spec_st.prefix.current_seq_len;
            const auto outcome = spec.step_greedy(tok, spec_st, mtp_st);
            CHECK(mtp_st.n_tokens == pre_p + outcome.accepted);
            for (std::int32_t t : outcome.emitted) {
                if (spec_gen.size() < kGen) spec_gen.push_back(t);
            }
            tok = outcome.bonus_token;
        }
    }

    REQUIRE(spec_gen.size() == ref_gen.size());
    CHECK(spec_gen == ref_gen);
    CHECK(spec.stats().drafted > 0);
}

TEST_CASE("Qwen4ExpMetalRunner nextn body matches CPU reference with KV reuse and ledger release (#306)") {
    constexpr std::uint32_t kMD = 64;
    constexpr std::uint32_t kMHc = 4;
    constexpr std::uint32_t kMLowRank = 8;
    constexpr std::uint32_t kMHeads = 4;
    constexpr std::uint32_t kMKvHeads = 2;
    constexpr std::uint32_t kMHeadDim = 32;
    constexpr std::uint32_t kMInner = kMHeads * kMHeadDim;
    constexpr std::uint32_t kMQkv = (2 * 2 + kMHeads) * kMHeadDim;
    constexpr std::uint32_t kMExperts = 4;
    constexpr std::uint32_t kMExpertFF = 64;
    constexpr std::uint32_t kMSharedFF = 64;
    constexpr std::uint32_t kMH = kMHc * kMD;
    constexpr std::uint32_t kMVocab = 12;

    std::vector<SynTensor> tensors;
    std::uint64_t salt = 1;
    auto add = [&](std::string name, std::vector<std::uint64_t> dims, float scale = 0.08f) {
        auto t = make_tensor(std::move(name), std::move(dims), GgmlType::F32, scale);
        auto* p = reinterpret_cast<float*>(t.data.data());
        const std::size_t elems = t.data.size() / sizeof(float);
        for (std::size_t i = 0; i < elems; ++i) {
            p[i] = synth_value(salt * 99991u + i, scale);
        }
        ++salt;
        tensors.push_back(std::move(t));
    };

    add("token_embd.weight", {kMD, kMVocab});
    add("output.weight", {kMD, kMVocab});
    add("output_hc_norm.weight", {kMH}, 0.5f);
    add("output_hc_down.weight", {kMH, kMLowRank});
    add("output_hc_up.weight", {kMLowRank, kMH});

    {
        const std::string p = "blk.0.";
        add(p + "hc_attn_norm.weight", {kMH}, 0.5f);
        add(p + "hc_attn_down_inject.weight", {kMH, kMLowRank + kMHc});
        add(p + "hc_attn_up.weight", {kMLowRank, kMH});
        add(p + "hc_ffn_norm.weight", {kMH}, 0.5f);
        add(p + "hc_ffn_down_inject.weight", {kMH, kMLowRank + kMHc});
        add(p + "hc_ffn_up.weight", {kMLowRank, kMH});
        add(p + "ffn_gate_inp.weight", {kMD, kMExperts});
        add(p + "ffn_gate_inp_shexp.weight", {kMD});
        add(p + "ffn_gate_exps.weight", {kMD, kMExpertFF, kMExperts});
        add(p + "ffn_up_exps.weight", {kMD, kMExpertFF, kMExperts});
        add(p + "ffn_down_exps.weight", {kMExpertFF, kMD, kMExperts});
        add(p + "ffn_gate_shexp.weight", {kMD, kMSharedFF});
        add(p + "ffn_up_shexp.weight", {kMD, kMSharedFF});
        add(p + "ffn_down_shexp.weight", {kMSharedFF, kMD});
        add(p + "attn_qkv_gate.weight", {kMD, kMQkv + kMInner});
        add(p + "ssm_a", {kMHeads}, 0.02f);
        add(p + "ssm_beta_alpha.weight", {kMD, 2 * kMHeads});
        add(p + "ssm_conv1d.weight", {4, kMQkv});
        add(p + "ssm_dt.bias", {kMHeads});
        add(p + "ssm_norm.weight", {kMHeadDim}, 0.5f);
        add(p + "ssm_out.weight", {kMInner, kMD});
    }
    {
        const std::string p = "blk.1.";
        add(p + "nextn.eh_proj.weight", {2 * kMD, kMD});
        add(p + "nextn.enorm.weight", {kMD}, 0.5f);
        add(p + "nextn.hnorm.weight", {kMH}, 0.5f);
        add(p + "nextn.hc_head_down.weight", {kMH, kMLowRank});
        add(p + "nextn.hc_head_norm.weight", {kMH}, 0.5f);
        add(p + "nextn.hc_head_up.weight", {kMLowRank, kMH});
        add(p + "hc_attn_norm.weight", {kMH}, 0.5f);
        add(p + "hc_attn_down_inject.weight", {kMH, kMLowRank + kMHc});
        add(p + "hc_attn_up.weight", {kMLowRank, kMH});
        add(p + "hc_ffn_norm.weight", {kMH}, 0.5f);
        add(p + "hc_ffn_down_inject.weight", {kMH, kMLowRank + kMHc});
        add(p + "hc_ffn_up.weight", {kMLowRank, kMH});
        add(p + "attn_q.weight", {kMD, 2 * kMHeads * kMHeadDim});
        add(p + "attn_k.weight", {kMD, kMKvHeads * kMHeadDim});
        add(p + "attn_v.weight", {kMD, kMKvHeads * kMHeadDim});
        add(p + "attn_output.weight", {kMHeads * kMHeadDim, kMD});
        add(p + "attn_q_norm.weight", {kMHeadDim}, 0.5f);
        add(p + "attn_k_norm.weight", {kMHeadDim}, 0.5f);
        add(p + "ffn_gate_inp.weight", {kMD, kMExperts});
        add(p + "ffn_gate_inp_shexp.weight", {kMD});
        add(p + "ffn_gate_exps.weight", {kMD, kMExpertFF, kMExperts});
        add(p + "ffn_up_exps.weight", {kMD, kMExpertFF, kMExperts});
        add(p + "ffn_down_exps.weight", {kMExpertFF, kMD, kMExperts});
        add(p + "ffn_gate_shexp.weight", {kMD, kMSharedFF});
        add(p + "ffn_up_shexp.weight", {kMD, kMSharedFF});
        add(p + "ffn_down_shexp.weight", {kMSharedFF, kMD});
    }

    SingleModelFile file;
    file.path = std::filesystem::temp_directory_path() / "m1infer_qwen4exp_nextn_metal_306.gguf";
    {
        GgufBuilder meta;
        meta.write_kv_string("general.architecture", "qwen4exp");
        meta.write_kv_u32("qwen4exp.block_count", 2);
        meta.write_kv_u32("qwen4exp.nextn_predict_layers", 1);
        meta.write_kv_u32("qwen4exp.embedding_length", kMD);
        meta.write_kv_u32("qwen4exp.attention.head_count", kMHeads);
        meta.write_kv_u32("qwen4exp.attention.head_count_kv", kMKvHeads);
        meta.write_kv_u32("qwen4exp.attention.key_length", kMHeadDim);
        meta.write_kv_u32("qwen4exp.full_attention_interval", 4);
        meta.write_kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
        meta.write_kv_f32("qwen4exp.rope.freq_base", 10000.0f);
        meta.write_kv_u32("qwen4exp.rope.dimension_count", 8);
        meta.write_kv_i32_array("qwen4exp.rope.dimension_sections", {2, 2, 2, 2});
        meta.write_kv_u32("qwen4exp.context_length", 128);
        meta.write_kv_u32("qwen4exp.ssm.conv_kernel", 4);
        meta.write_kv_u32("qwen4exp.ssm.state_size", kMHeadDim);
        meta.write_kv_u32("qwen4exp.ssm.group_count", 2);
        meta.write_kv_u32("qwen4exp.ssm.time_step_rank", kMHeads);
        meta.write_kv_u32("qwen4exp.ssm.inner_size", kMInner);
        meta.write_kv_u32("qwen4exp.expert_count", kMExperts);
        meta.write_kv_u32("qwen4exp.expert_used_count", 2);
        meta.write_kv_u32("qwen4exp.expert_feed_forward_length", kMExpertFF);
        meta.write_kv_u32("qwen4exp.expert_shared_feed_forward_length", kMSharedFF);
        meta.write_kv_u32("qwen4exp.hyper_connection.count", kMHc);
        meta.write_kv_u32("qwen4exp.hyper_connection.low_rank", kMLowRank);
        meta.write_kv_u32("qwen4exp.attention.indexer.head_count", 2);
        meta.write_kv_u32("qwen4exp.attention.indexer.key_length", 8);
        meta.write_kv_u32("qwen4exp.attention.indexer.top_k", 8);
        meta.write_kv_u32("qwen4exp.ple.ngram_size", 3);
        meta.write_kv_u32("qwen4exp.ple.heads_per_ngram", 2);
        meta.write_kv_u32("qwen4exp.ple.conv_kernel", 4);
        meta.write_kv_u32("qwen4exp.embedding_length_per_layer_input", 8);
        meta.write_kv_u32("qwen4exp.ple.eos_token_id", 100);
        meta.write_kv_u32("qwen4exp.ple.image_token_id", 101);
        meta.write_kv_u32("tokenizer.ggml.eos_token_id", 9);
        meta.write_kv_i32_array("qwen4exp.ple.layers", {});
        meta.write_kv_u64_array("qwen4exp.ple.head_offsets", {0, 16, 32, 48});
        meta.write_kv_u64_array("qwen4exp.ple.head_vocab_sizes", {16, 16, 16, 16});
        meta.write_kv_u64_array("qwen4exp.ple.layer_multipliers", {3, 5, 7});
        meta.write_kv_bool_array("qwen4exp.attention.recurrent_layers", {1, 0});
        meta.write_kv_i32_array("qwen4exp.attention.compress_ratios", {0, 0});

        GgufBuilder b;
        b.write_header(tensors.size(), meta.kv_count);
        b.buf.insert(b.buf.end(), meta.buf.begin(), meta.buf.end());
        std::vector<std::uint64_t> offsets;
        std::uint64_t cursor = 0;
        for (const auto& t : tensors) {
            offsets.push_back(cursor);
            cursor += t.data.size();
            cursor = (cursor + 31u) & ~std::uint64_t(31u);
        }
        for (std::size_t i = 0; i < tensors.size(); ++i) {
            b.write_tensor_info(tensors[i].name, tensors[i].dims, tensors[i].type, offsets[i]);
        }
        b.pad_to(32);
        const std::uint64_t data_start = b.buf.size();
        for (std::size_t i = 0; i < tensors.size(); ++i) {
            while (b.buf.size() - data_start < offsets[i]) b.buf.push_back(0);
            b.buf.insert(b.buf.end(), tensors[i].data.begin(), tensors[i].data.end());
        }
        std::ofstream out(file.path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(b.buf.data()),
                  static_cast<std::streamsize>(b.buf.size()));
    }

    MemoryLedger ledger(1.0);
    {
        auto pack = m1infer::weights::WeightPack::open(file.path);
        ExpertStreamedLoadOptions lopts;
        lopts.scratch_bytes = 32ULL * 1024 * 1024;
        lopts.prefix_state_cap_bytes = 32ULL * 1024 * 1024;
        lopts.expert_cache_capacity_bytes_override = 16ULL * 1024 * 1024;
        auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

        Qwen4ExpMetalRunnerOptions ropts;
        ropts.max_chunk_tokens = 4;
        ropts.kv_type = m1infer::metal::KvQuantType::F16;
        Qwen4ExpMetalRunner runner(pool, &ledger, ropts);
        CHECK(runner.has_nextn_body());

        Qwen4ExpNextnHead cpu_head(runner.weights());
        auto cpu_state = cpu_head.create_state(32);
        auto metal_state = runner.create_nextn_state(32);
        const std::uint64_t reserved_with_state = ledger.reserved_bytes();
        CHECK(reserved_with_state > 0);

        // Multi-step parity: Metal nextn vs CPU reference nextn with KV reuse.
        std::vector<std::vector<float>> h_seq(4);
        std::vector<std::vector<float>> e_seq(4);
        for (std::uint32_t pos = 0; pos < 4; ++pos) {
            h_seq[pos] = det_vec(kMH, 500 + pos, 0.3f);
            e_seq[pos] = det_vec(kMD, 900 + pos, 0.3f);
            std::vector<float> ref_streams;
            const auto ref_logits = reference_nextn_forward_logits(
                runner.weights(), h_seq[pos], e_seq[pos], pos, cpu_state,
                Qwen4ExpNextnInputFormula::PerStream_EH_GroupedNorm, &ref_streams);
            std::vector<float> metal_streams;
            const auto metal_logits = runner.nextn_forward_logits_metal(
                h_seq[pos], e_seq[pos], pos, metal_state,
                Qwen4ExpNextnInputFormula::PerStream_EH_GroupedNorm, &metal_streams);
            CHECK(metal_state.n_tokens == pos + 1u);
            REQUIRE(metal_streams.size() == ref_streams.size());
            REQUIRE(metal_logits.size() == ref_logits.size());
            float max_s_err = 0.0f;
            for (std::size_t i = 0; i < ref_streams.size(); ++i) {
                max_s_err = std::max(max_s_err, std::fabs(metal_streams[i] - ref_streams[i]));
            }
            float max_l_err = 0.0f;
            for (std::size_t i = 0; i < ref_logits.size(); ++i) {
                max_l_err = std::max(max_l_err, std::fabs(metal_logits[i] - ref_logits[i]));
            }
            CHECK(max_s_err < 1e-2f);
            CHECK(max_l_err < 1e-2f);
            CHECK(spec_argmax(metal_logits) == spec_argmax(ref_logits));
        }

        // KV reuse check: truncate back to pos=2 and re-evaluate pos=2..3 from cached KV[0..1].
        metal_state.n_tokens = 2;
        const auto reused_logits_2 = runner.nextn_forward_logits_metal(
            h_seq[2], e_seq[2], 2, metal_state);
        const auto reused_logits_3 = runner.nextn_forward_logits_metal(
            h_seq[3], e_seq[3], 3, metal_state);
        auto fresh_state = runner.create_nextn_state(32);
        std::vector<float> fresh_logits_3;
        for (std::uint32_t pos = 0; pos < 4; ++pos) {
            fresh_logits_3 = runner.nextn_forward_logits_metal(
                h_seq[pos], e_seq[pos], pos, fresh_state);
        }
        REQUIRE(reused_logits_3.size() == fresh_logits_3.size());
        float max_reuse_err = 0.0f;
        for (std::size_t i = 0; i < fresh_logits_3.size(); ++i) {
            max_reuse_err = std::max(max_reuse_err,
                                     std::fabs(reused_logits_3[i] - fresh_logits_3[i]));
        }
        CHECK(max_reuse_err == doctest::Approx(0.0f).epsilon(1e-5f));
        (void)reused_logits_2;

        // End-to-end speculative decode with Metal nextn state matches greedy baseline.
        AdaptiveSpecConfig acfg;
        acfg.max_k = 2;
        acfg.min_hit_rate_for_k2 = 0.0;
        acfg.min_hit_rate_for_k1 = 0.0;
        acfg.min_accept_for_k2 = 0.0;
        acfg.min_accept_for_k1 = 0.0;
        Qwen4ExpSpeculativeSession spec(runner, cpu_head, acfg);
        const std::vector<std::int32_t> prompt = {1, 2, 3};
        constexpr std::uint32_t kGen = 8;

        auto ref_st = runner.create_state(32, m1infer::metal::KvQuantType::F16);
        std::vector<std::int32_t> ref_gen;
        {
            std::int32_t tok = spec_argmax(runner.eval_logits_f32(prompt, ref_st, 0));
            ref_gen.push_back(tok);
            while (ref_gen.size() < kGen) {
                const std::int32_t one[1] = {tok};
                tok = spec_argmax(
                    runner.eval_logits_f32(one, ref_st, ref_st.prefix.current_seq_len));
                ref_gen.push_back(tok);
            }
        }

        auto spec_st = runner.create_state(32, m1infer::metal::KvQuantType::F16);
        auto mtp_st = runner.create_nextn_state(32);
        std::vector<float> prompt_streams;
        std::vector<std::int32_t> spec_gen;
        {
            std::int32_t tok = spec_argmax(
                runner.eval_logits_and_streams_f32(prompt, spec_st, 0, prompt_streams));
            spec.prefill_nextn(prompt, prompt_streams, mtp_st);
            CHECK(mtp_st.n_tokens == prompt.size() - 1u);
            spec_gen.push_back(tok);
            while (spec_gen.size() < kGen) {
                const auto pre_p = spec_st.prefix.current_seq_len;
                const auto outcome = spec.step_greedy(tok, spec_st, mtp_st);
                CHECK(mtp_st.n_tokens == pre_p + outcome.accepted);
                for (std::int32_t t : outcome.emitted) {
                    if (spec_gen.size() < kGen) spec_gen.push_back(t);
                }
                tok = outcome.bonus_token;
            }
        }
        CHECK(spec_gen == ref_gen);
        CHECK(spec.stats().drafted > 0);
    }
    // Every ledger reservation (weights, scratch, expert staging, nextn KV pages) must be released.
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("qwen4exp hybrid speculation: suffix hit/miss, ReplaySSM rollback, no_admit isolation, exact parity (#308)") {
    constexpr std::uint32_t kMD = 64;
    constexpr std::uint32_t kMHc = 4;
    constexpr std::uint32_t kMLowRank = 8;
    constexpr std::uint32_t kMHeads = 4;
    constexpr std::uint32_t kMKvHeads = 2;
    constexpr std::uint32_t kMHeadDim = 32;
    constexpr std::uint32_t kMInner = kMHeads * kMHeadDim;
    constexpr std::uint32_t kMQkv = (2 * 2 + kMHeads) * kMHeadDim;
    constexpr std::uint32_t kMExperts = 4;
    constexpr std::uint32_t kMExpertFF = 64;
    constexpr std::uint32_t kMSharedFF = 64;
    constexpr std::uint32_t kMH = kMHc * kMD;
    constexpr std::uint32_t kMVocab = 12;

    std::vector<SynTensor> tensors;
    std::uint64_t salt = 1;
    auto add = [&](std::string name, std::vector<std::uint64_t> dims, float scale = 0.08f) {
        auto t = make_tensor(std::move(name), std::move(dims), GgmlType::F32, scale);
        auto* p = reinterpret_cast<float*>(t.data.data());
        const std::size_t elems = t.data.size() / sizeof(float);
        for (std::size_t i = 0; i < elems; ++i) {
            p[i] = synth_value(salt * 99991u + i, scale);
        }
        ++salt;
        tensors.push_back(std::move(t));
    };

    add("token_embd.weight", {kMD, kMVocab});
    add("output.weight", {kMD, kMVocab});
    add("output_hc_norm.weight", {kMH}, 0.5f);
    add("output_hc_down.weight", {kMH, kMLowRank});
    add("output_hc_up.weight", {kMLowRank, kMH});

    {
        const std::string p = "blk.0.";
        add(p + "hc_attn_norm.weight", {kMH}, 0.5f);
        add(p + "hc_attn_down_inject.weight", {kMH, kMLowRank + kMHc});
        add(p + "hc_attn_up.weight", {kMLowRank, kMH});
        add(p + "hc_ffn_norm.weight", {kMH}, 0.5f);
        add(p + "hc_ffn_down_inject.weight", {kMH, kMLowRank + kMHc});
        add(p + "hc_ffn_up.weight", {kMLowRank, kMH});
        add(p + "ffn_gate_inp.weight", {kMD, kMExperts});
        add(p + "ffn_gate_inp_shexp.weight", {kMD});
        add(p + "ffn_gate_exps.weight", {kMD, kMExpertFF, kMExperts});
        add(p + "ffn_up_exps.weight", {kMD, kMExpertFF, kMExperts});
        add(p + "ffn_down_exps.weight", {kMExpertFF, kMD, kMExperts});
        add(p + "ffn_gate_shexp.weight", {kMD, kMSharedFF});
        add(p + "ffn_up_shexp.weight", {kMD, kMSharedFF});
        add(p + "ffn_down_shexp.weight", {kMSharedFF, kMD});
        add(p + "attn_qkv_gate.weight", {kMD, kMQkv + kMInner});
        add(p + "ssm_a", {kMHeads}, 0.02f);
        add(p + "ssm_beta_alpha.weight", {kMD, 2 * kMHeads});
        add(p + "ssm_conv1d.weight", {4, kMQkv});
        add(p + "ssm_dt.bias", {kMHeads});
        add(p + "ssm_norm.weight", {kMHeadDim}, 0.5f);
        add(p + "ssm_out.weight", {kMInner, kMD});
    }
    {
        const std::string p = "blk.1.";
        add(p + "nextn.eh_proj.weight", {2 * kMD, kMD});
        add(p + "nextn.enorm.weight", {kMD}, 0.5f);
        add(p + "nextn.hnorm.weight", {kMH}, 0.5f);
        add(p + "nextn.hc_head_down.weight", {kMH, kMLowRank});
        add(p + "nextn.hc_head_norm.weight", {kMH}, 0.5f);
        add(p + "nextn.hc_head_up.weight", {kMLowRank, kMH});
        add(p + "hc_attn_norm.weight", {kMH}, 0.5f);
        add(p + "hc_attn_down_inject.weight", {kMH, kMLowRank + kMHc});
        add(p + "hc_attn_up.weight", {kMLowRank, kMH});
        add(p + "hc_ffn_norm.weight", {kMH}, 0.5f);
        add(p + "hc_ffn_down_inject.weight", {kMH, kMLowRank + kMHc});
        add(p + "hc_ffn_up.weight", {kMLowRank, kMH});
        add(p + "attn_q.weight", {kMD, 2 * kMHeads * kMHeadDim});
        add(p + "attn_k.weight", {kMD, kMKvHeads * kMHeadDim});
        add(p + "attn_v.weight", {kMD, kMKvHeads * kMHeadDim});
        add(p + "attn_output.weight", {kMHeads * kMHeadDim, kMD});
        add(p + "attn_q_norm.weight", {kMHeadDim}, 0.5f);
        add(p + "attn_k_norm.weight", {kMHeadDim}, 0.5f);
        add(p + "ffn_gate_inp.weight", {kMD, kMExperts});
        add(p + "ffn_gate_inp_shexp.weight", {kMD});
        add(p + "ffn_gate_exps.weight", {kMD, kMExpertFF, kMExperts});
        add(p + "ffn_up_exps.weight", {kMD, kMExpertFF, kMExperts});
        add(p + "ffn_down_exps.weight", {kMExpertFF, kMD, kMExperts});
        add(p + "ffn_gate_shexp.weight", {kMD, kMSharedFF});
        add(p + "ffn_up_shexp.weight", {kMD, kMSharedFF});
        add(p + "ffn_down_shexp.weight", {kMSharedFF, kMD});
    }

    SingleModelFile file;
    file.path = std::filesystem::temp_directory_path() / "m1infer_qwen4exp_hybrid_spec_308.gguf";
    {
        GgufBuilder meta;
        meta.write_kv_string("general.architecture", "qwen4exp");
        meta.write_kv_u32("qwen4exp.block_count", 2);
        meta.write_kv_u32("qwen4exp.nextn_predict_layers", 1);
        meta.write_kv_u32("qwen4exp.embedding_length", kMD);
        meta.write_kv_u32("qwen4exp.attention.head_count", kMHeads);
        meta.write_kv_u32("qwen4exp.attention.head_count_kv", kMKvHeads);
        meta.write_kv_u32("qwen4exp.attention.key_length", kMHeadDim);
        meta.write_kv_u32("qwen4exp.full_attention_interval", 4);
        meta.write_kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
        meta.write_kv_f32("qwen4exp.rope.freq_base", 10000.0f);
        meta.write_kv_u32("qwen4exp.rope.dimension_count", 8);
        meta.write_kv_i32_array("qwen4exp.rope.dimension_sections", {2, 2, 2, 2});
        meta.write_kv_u32("qwen4exp.context_length", 128);
        meta.write_kv_u32("qwen4exp.ssm.conv_kernel", 4);
        meta.write_kv_u32("qwen4exp.ssm.state_size", kMHeadDim);
        meta.write_kv_u32("qwen4exp.ssm.group_count", 2);
        meta.write_kv_u32("qwen4exp.ssm.time_step_rank", kMHeads);
        meta.write_kv_u32("qwen4exp.ssm.inner_size", kMInner);
        meta.write_kv_u32("qwen4exp.expert_count", kMExperts);
        meta.write_kv_u32("qwen4exp.expert_used_count", 2);
        meta.write_kv_u32("qwen4exp.expert_feed_forward_length", kMExpertFF);
        meta.write_kv_u32("qwen4exp.expert_shared_feed_forward_length", kMSharedFF);
        meta.write_kv_u32("qwen4exp.hyper_connection.count", kMHc);
        meta.write_kv_u32("qwen4exp.hyper_connection.low_rank", kMLowRank);
        meta.write_kv_u32("qwen4exp.attention.indexer.head_count", 2);
        meta.write_kv_u32("qwen4exp.attention.indexer.key_length", 8);
        meta.write_kv_u32("qwen4exp.attention.indexer.top_k", 8);
        meta.write_kv_u32("qwen4exp.ple.ngram_size", 3);
        meta.write_kv_u32("qwen4exp.ple.heads_per_ngram", 2);
        meta.write_kv_u32("qwen4exp.ple.conv_kernel", 4);
        meta.write_kv_u32("qwen4exp.embedding_length_per_layer_input", 8);
        meta.write_kv_u32("qwen4exp.ple.eos_token_id", 100);
        meta.write_kv_u32("qwen4exp.ple.image_token_id", 101);
        meta.write_kv_u32("tokenizer.ggml.eos_token_id", 9);
        meta.write_kv_i32_array("qwen4exp.ple.layers", {});
        meta.write_kv_u64_array("qwen4exp.ple.head_offsets", {0, 16, 32, 48});
        meta.write_kv_u64_array("qwen4exp.ple.head_vocab_sizes", {16, 16, 16, 16});
        meta.write_kv_u64_array("qwen4exp.ple.layer_multipliers", {3, 5, 7});
        meta.write_kv_bool_array("qwen4exp.attention.recurrent_layers", {1, 0});
        meta.write_kv_i32_array("qwen4exp.attention.compress_ratios", {0, 0});

        GgufBuilder b;
        b.write_header(tensors.size(), meta.kv_count);
        b.buf.insert(b.buf.end(), meta.buf.begin(), meta.buf.end());
        std::vector<std::uint64_t> offsets;
        std::uint64_t cursor = 0;
        for (const auto& t : tensors) {
            offsets.push_back(cursor);
            cursor += t.data.size();
            cursor = (cursor + 31u) & ~std::uint64_t(31u);
        }
        for (std::size_t i = 0; i < tensors.size(); ++i) {
            b.write_tensor_info(tensors[i].name, tensors[i].dims, tensors[i].type, offsets[i]);
        }
        b.pad_to(32);
        const std::uint64_t data_start = b.buf.size();
        for (std::size_t i = 0; i < tensors.size(); ++i) {
            while (b.buf.size() - data_start < offsets[i]) b.buf.push_back(0);
            b.buf.insert(b.buf.end(), tensors[i].data.begin(), tensors[i].data.end());
        }
        std::ofstream out(file.path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(b.buf.data()),
                  static_cast<std::streamsize>(b.buf.size()));
    }

    MemoryLedger ledger(1.0);
    {
        auto pack = m1infer::weights::WeightPack::open(file.path);
        ExpertStreamedLoadOptions lopts;
        lopts.scratch_bytes = 32ULL * 1024 * 1024;
        lopts.prefix_state_cap_bytes = 32ULL * 1024 * 1024;
        lopts.expert_cache_capacity_bytes_override = 16ULL * 1024 * 1024;
        auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

        Qwen4ExpMetalRunnerOptions ropts;
        ropts.max_chunk_tokens = 8;
        ropts.kv_type = m1infer::metal::KvQuantType::F16;
        Qwen4ExpMetalRunner runner(pool, &ledger, ropts);

        REQUIRE(runner.has_nextn_body());
        Qwen4ExpNextnHead cpu_head(runner.weights());

        // 1. Non-speculative single-token greedy reference over a prompt with a repeated pattern.
        const std::vector<std::int32_t> prompt = {1, 2, 3, 4, 1, 2, 3};
        constexpr std::uint32_t kGen = 10;

        auto ref_st = runner.create_state(32, m1infer::metal::KvQuantType::F16);
        std::vector<std::int32_t> ref_gen;
        {
            std::int32_t tok = spec_argmax(runner.eval_logits_f32(prompt, ref_st, 0));
            ref_gen.push_back(tok);
            while (ref_gen.size() < kGen) {
                const std::int32_t one[1] = {tok};
                tok = spec_argmax(
                    runner.eval_logits_f32(one, ref_st, ref_st.prefix.current_seq_len));
                ref_gen.push_back(tok);
            }
        }

        // 2. Hybrid speculative session: suffix hit bypasses nextn, suffix miss drafts via Metal nextn.
        Qwen4ExpHybridSpecConfig hcfg;
        hcfg.suffix.min_n = 2;
        hcfg.suffix.max_n = 4;
        hcfg.suffix.max_k = 3;
        hcfg.max_draft_k = 3;
        hcfg.adaptive.max_k = 2;
        hcfg.adaptive.min_hit_rate_for_k2 = 0.0;
        hcfg.adaptive.min_hit_rate_for_k1 = 0.0;
        hcfg.adaptive.min_accept_for_k2 = 0.0;
        hcfg.adaptive.min_accept_for_k1 = 0.0;
        Qwen4ExpHybridSpecSession hybrid(runner, cpu_head, hcfg);

        auto hybrid_st = runner.create_state(32, m1infer::metal::KvQuantType::F16);
        auto mtp_st = runner.create_nextn_state(32);
        std::vector<float> prompt_streams;
        std::vector<std::int32_t> hybrid_gen;
        {
            std::int32_t tok = spec_argmax(
                runner.eval_logits_and_streams_f32(prompt, hybrid_st, 0, prompt_streams));
            hybrid.prefill(prompt, prompt_streams, mtp_st);
            CHECK(mtp_st.n_tokens == prompt.size() - 1u);
            hybrid_gen.push_back(tok);

            // Force a deterministic suffix hit on the first step if the pending token
            // matches a repeated n-gram in the prompt; otherwise test both paths explicitly below.
            while (hybrid_gen.size() < kGen) {
                const auto pre_p = hybrid_st.prefix.current_seq_len;
                const auto pre_nextn_steps = hybrid.stats().nextn_draft_steps;
                const auto pre_suffix_hits = hybrid.stats().suffix_hit_rounds;
                const auto outcome = hybrid.step_greedy(tok, hybrid_st, mtp_st);
                CHECK(mtp_st.n_tokens == pre_p + outcome.accepted);
                if (hybrid.stats().suffix_hit_rounds > pre_suffix_hits) {
                    // Suffix hit must bypass Metal nextn drafting completely.
                    CHECK(hybrid.stats().nextn_draft_steps == pre_nextn_steps);
                }
                for (std::int32_t t : outcome.emitted) {
                    if (hybrid_gen.size() < kGen) hybrid_gen.push_back(t);
                }
                tok = outcome.bonus_token;
            }
        }
        CHECK(hybrid_gen == ref_gen);
        CHECK(hybrid.stats().rollbacks > 0);
        CHECK(hybrid.drafter_memory_bytes() > 0);
        CHECK(hybrid.drafter_memory_bytes() < 8u * 1024u * 1024u);
        CHECK(runner.replay_rollback().storage_bytes() > 0);
        CHECK(runner.replay_rollback().storage_bytes() <= 6u * 1024u * 1024u);

        // 3. Explicit suffix-hit test: seed a prompt ending in [5, 6, 7, 8, 5, 6]
        //    and pass pending_token = 7 so suffix drafter unambiguously hits [8].
        {
            auto s_st = runner.create_state(32, m1infer::metal::KvQuantType::F16);
            auto s_mtp = runner.create_nextn_state(32);
            const std::vector<std::int32_t> rep_prompt = {5, 6, 7, 8, 9, 5, 6};
            std::vector<float> rep_streams;
            (void)runner.eval_logits_and_streams_f32(rep_prompt, s_st, 0, rep_streams);

            Qwen4ExpHybridSpecSession hit_sess(runner, cpu_head, hcfg);
            hit_sess.prefill(rep_prompt, rep_streams, s_mtp);

            // Check no_admit isolation: snapshot currently cached hot keys loaded
            // with real weights by prefill, and verify that running a suffix-hit
            // verify pass with no_admit=true never evicts them (before admission).
            auto& cache = pool.expert_cache();
            std::vector<std::uint64_t> hot_keys;
            for (std::uint32_t e = 0; e < kMExperts; ++e) {
                const std::uint64_t k = expert_key(0, e);
                if (cache.contains(k)) hot_keys.push_back(k);
            }
            const auto evictions_before = cache.stats().evictions;

            const auto outcome = hit_sess.step_greedy(/*pending_token=*/7, s_st, s_mtp);
            CHECK(hit_sess.stats().suffix_hit_rounds == 1u);
            CHECK(hit_sess.stats().nextn_draft_rounds == 0u);
            CHECK(hit_sess.stats().nextn_draft_steps == 0u);
            CHECK(outcome.emitted.size() >= 1u);
            // Only the accepted prefix may admit experts; a rejected suffix
            // never adds extra evictions during verify.
            if (outcome.accepted == 0u) {
                for (std::uint64_t k : hot_keys) {
                    CHECK(cache.contains(k));
                }
                CHECK(cache.stats().evictions == evictions_before);
            }

            // Compare token sequence against single-token decode of the same prefix + 7.
            auto r_st = runner.create_state(32, m1infer::metal::KvQuantType::F16);
            (void)runner.eval_logits_f32(rep_prompt, r_st, 0);
            const std::int32_t seven[1] = {7};
            const std::int32_t expected_tok =
                spec_argmax(runner.eval_logits_f32(seven, r_st, r_st.prefix.current_seq_len));
            CHECK(outcome.emitted[0] == expected_tok);
        }

        // 4. Explicit suffix-miss test: unique prompt with no repeated n-grams
        //    must draft via Metal nextn MTP Head.
        {
            auto m_st = runner.create_state(32, m1infer::metal::KvQuantType::F16);
            auto m_mtp = runner.create_nextn_state(32);
            const std::vector<std::int32_t> uniq_prompt = {1, 3, 5, 7, 9, 11};
            std::vector<float> uniq_streams;
            const std::int32_t pending =
                spec_argmax(runner.eval_logits_and_streams_f32(uniq_prompt, m_st, 0, uniq_streams));

            Qwen4ExpHybridSpecSession miss_sess(runner, cpu_head, hcfg);
            miss_sess.prefill(uniq_prompt, uniq_streams, m_mtp);
            const auto outcome = miss_sess.step_greedy(pending, m_st, m_mtp);
            CHECK(miss_sess.stats().suffix_hit_rounds == 0u);
            CHECK(miss_sess.stats().nextn_draft_rounds == 1u);
            CHECK(miss_sess.stats().nextn_draft_steps > 0u);
            CHECK(outcome.emitted.size() >= 1u);
        }
    }
    // Every ledger reservation (weights, scratch, expert staging, nextn KV pages,
    // ReplaySSM rollback buffer) must be released cleanly.
    CHECK(ledger.reserved_bytes() == 0);
}




