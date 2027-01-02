#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "chunk_invariance.hpp"
#include "quant_test_helpers.hpp"

#include <m1infer/core/ane_bundle.hpp>
#include <m1infer/core/expert_streamed_loader.hpp>
#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/qwen35_runner.hpp>
#include <m1infer/metal/dispatch_counters.hpp>
#include <m1infer/core/qwen35moe_runner.hpp>
#include <m1infer/core/spec_policy.hpp>
#include <m1infer/core/suffix_drafter.hpp>
#include <m1infer/weights/gguf.hpp>
#include <m1infer/weights/weight_pack.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace m1infer::core;
using m1infer::weights::GgufFile;
using m1infer::weights::GgufKvType;
using m1infer::weights::GgmlType;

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

struct TensorSpec {
    std::string name;
    std::vector<std::uint64_t> dims;
    GgmlType type;
    std::vector<std::uint8_t> data;
    std::uint64_t offset = 0;
};

TensorSpec make_f32_tensor(std::string name, std::vector<std::uint64_t> dims, float fill) {
    std::size_t n = 1;
    for (auto d : dims) n *= d;
    std::vector<std::uint8_t> data(n * 4);
    auto* p = reinterpret_cast<float*>(data.data());
    for (std::size_t i = 0; i < n; ++i) p[i] = fill;
    return {std::move(name), std::move(dims), GgmlType::F32, std::move(data), 0};
}
TensorSpec make_f32_random(std::string name, std::vector<std::uint64_t> dims, std::mt19937& rng,
                           float scale) {
    std::size_t n = 1;
    for (auto d : dims) n *= d;
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<std::uint8_t> data(n * 4);
    auto* p = reinterpret_cast<float*>(data.data());
    for (std::size_t i = 0; i < n; ++i) p[i] = dist(rng);
    return {std::move(name), std::move(dims), GgmlType::F32, std::move(data), 0};
}
// Router rows almost parallel: logit_e = (1 + e*margin) * dot(x, base), so
// adjacent experts are nearly tied and a tiny numerical difference flips the
// top-k order (the sensitivity the random fixture lacks, #180).
TensorSpec make_f32_near_tied_router(std::string name, std::vector<std::uint64_t> dims,
                                     std::mt19937& rng, float margin) {
    const std::size_t d = dims[0];
    const std::size_t n = dims[1];
    std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
    std::vector<float> base(d);
    for (float& v : base) v = dist(rng);
    std::vector<std::uint8_t> data(d * n * 4);
    auto* p = reinterpret_cast<float*>(data.data());
    for (std::size_t e = 0; e < n; ++e) {
        const float scale = 1.0f + margin * static_cast<float>(e);
        for (std::size_t i = 0; i < d; ++i) p[e * d + i] = base[i] * scale;
    }
    return {std::move(name), std::move(dims), GgmlType::F32, std::move(data), 0};
}

TensorSpec make_f16_tensor(std::string name, std::vector<std::uint64_t> dims, std::mt19937& rng,
                           float scale) {
    std::size_t n = 1;
    for (auto d : dims) n *= d;
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<std::uint8_t> data(n * 2);
    auto* p = reinterpret_cast<std::uint16_t*>(data.data());
    for (std::size_t i = 0; i < n; ++i) p[i] = f32_to_f16(dist(rng));
    return {std::move(name), std::move(dims), GgmlType::F16, std::move(data), 0};
}

constexpr std::uint32_t kDModel = 256;
constexpr std::uint32_t kExpertFF = 256;
constexpr std::uint32_t kSharedFF = 256;
constexpr std::uint32_t kExperts = 8;
constexpr std::uint32_t kTopK = 2;

void add_layer_common(std::vector<TensorSpec>& tensors, std::mt19937& rng, std::uint32_t l,
                      bool mixed_expert_types = false, bool near_tied_router = false,
                      bool iq4_xs_experts = false, std::uint32_t n_experts = kExperts) {
    const std::string p = "blk." + std::to_string(l) + ".";
    tensors.push_back(make_f32_tensor(p + "attn_norm.weight", {kDModel}, 1.0f));
    tensors.push_back(make_f32_tensor(p + "post_attention_norm.weight", {kDModel}, 1.0f));
    tensors.push_back(near_tied_router
                          ? make_f32_near_tied_router(p + "ffn_gate_inp.weight",
                                                     {kDModel, n_experts}, rng, 2e-3f)
                          : make_f32_random(p + "ffn_gate_inp.weight", {kDModel, n_experts}, rng,
                                            0.05f));
    tensors.push_back(make_f32_random(p + "ffn_gate_inp_shexp.weight", {kDModel}, rng, 0.02f));
    tensors.push_back(make_f16_tensor(p + "ffn_gate_shexp.weight", {kDModel, kSharedFF}, rng, 0.04f));
    tensors.push_back(make_f16_tensor(p + "ffn_up_shexp.weight", {kDModel, kSharedFF}, rng, 0.04f));
    tensors.push_back(make_f16_tensor(p + "ffn_down_shexp.weight", {kSharedFF, kDModel}, rng, 0.04f));
    // Finding #3: with mixed_expert_types, layer 1 experts are F32 while
    // layer 0 stay F16 -- dispatch must use per-layer extents, not layer 0's.
    auto make_exp = [&](const std::string& name, std::vector<std::uint64_t> dims) {
        if (mixed_expert_types && l == 1) return make_f32_random(name, dims, rng, 0.04f);
        return make_f16_tensor(name, dims, rng, 0.04f);
    };
    if (iq4_xs_experts) {
        // #361: IQ4_XS experts (Qwen3.6-35B-A3B's on-disk format). Rows are
        // 256-wide (one 136-byte IQ4_XS block per row), matching kDModel ==
        // kExpertFF in this fixture. Small super-block scales keep the
        // dequantized magnitudes in the same range as the F16 fixture.
        m1infer::test::RandomQuantParams qp;
        qp.d_min = 0.0005f;
        qp.d_max = 0.002f;
        qp.d_sub_scale = 0.25f;
        auto make_iq4_xs = [&](const std::string& name, std::vector<std::uint64_t> dims,
                               std::uint32_t rows, std::uint32_t cols, std::uint32_t seed) {
            auto q = m1infer::test::make_random_quant(m1infer::metal::QuantType::IQ4_XS, rows,
                                                      cols, seed, qp);
            return TensorSpec{std::move(name), std::move(dims), GgmlType::IQ4_XS,
                              std::move(q.bytes), 0};
        };
        tensors.push_back(make_iq4_xs(p + "ffn_gate_exps.weight", {kDModel, kExpertFF, n_experts},
                                      kExpertFF * n_experts, kDModel, 9000u + l * 3u));
        tensors.push_back(make_iq4_xs(p + "ffn_up_exps.weight", {kDModel, kExpertFF, n_experts},
                                      kExpertFF * n_experts, kDModel, 9001u + l * 3u));
        tensors.push_back(make_iq4_xs(p + "ffn_down_exps.weight", {kExpertFF, kDModel, n_experts},
                                      kDModel * n_experts, kExpertFF, 9002u + l * 3u));
        return;
    }
    tensors.push_back(make_exp(p + "ffn_gate_exps.weight", {kDModel, kExpertFF, n_experts}));
    tensors.push_back(make_exp(p + "ffn_up_exps.weight", {kDModel, kExpertFF, n_experts}));
    tensors.push_back(make_exp(p + "ffn_down_exps.weight", {kExpertFF, kDModel, n_experts}));
}

void write_synthetic_qwen35moe_gguf(const std::filesystem::path& path,
                                    bool mixed_expert_types = false,
                                    bool near_tied_router = false,
                                    float ssm_a_val = -0.05f,
                                    float ssm_dt_bias_val = 0.1f,
                                    bool iq4_xs_experts = false,
                                    std::uint32_t n_experts = kExperts,
                                    std::uint32_t top_k = kTopK) {
    constexpr std::uint32_t n_q = 4, n_kv = 2, d_head = 128;
    constexpr std::uint32_t ssm_k = 2, ssm_v = 4, ssm_d = 128;
    constexpr std::uint32_t ssm_inner = ssm_v * ssm_d;
    constexpr std::uint32_t ssm_qkv = (2 * ssm_k + ssm_v) * ssm_d;
    constexpr std::uint32_t vocab = 256;
    std::mt19937 rng(777);
    std::vector<TensorSpec> tensors;
    tensors.push_back(make_f16_tensor("token_embd.weight", {kDModel, vocab}, rng, 0.05f));
    tensors.push_back(make_f32_tensor("output_norm.weight", {kDModel}, 1.0f));
    tensors.push_back(make_f16_tensor("output.weight", {kDModel, vocab}, rng, 0.05f));

    // blk.0 SSM
    add_layer_common(tensors, rng, 0, mixed_expert_types, near_tied_router, iq4_xs_experts,
                     n_experts);
    tensors.push_back(make_f16_tensor("blk.0.attn_qkv.weight", {kDModel, ssm_qkv}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.0.attn_gate.weight", {kDModel, ssm_inner}, rng, 0.04f));
    tensors.push_back(make_f32_tensor("blk.0.ssm_a", {ssm_v}, ssm_a_val));
    tensors.push_back(make_f32_tensor("blk.0.ssm_dt.bias", {ssm_v}, ssm_dt_bias_val));
    tensors.push_back(make_f32_random("blk.0.ssm_alpha.weight", {kDModel, ssm_v}, rng, 0.1f));
    tensors.push_back(make_f32_random("blk.0.ssm_beta.weight", {kDModel, ssm_v}, rng, 0.1f));
    tensors.push_back(make_f32_tensor("blk.0.ssm_conv1d.weight", {4, ssm_qkv}, 0.25f));
    tensors.push_back(make_f32_tensor("blk.0.ssm_norm.weight", {ssm_d}, 1.0f));
    tensors.push_back(make_f16_tensor("blk.0.ssm_out.weight", {ssm_inner, kDModel}, rng, 0.04f));

    // blk.1 full attention
    add_layer_common(tensors, rng, 1, mixed_expert_types, near_tied_router, iq4_xs_experts,
                     n_experts);
    tensors.push_back(make_f16_tensor("blk.1.attn_q.weight", {kDModel, n_q * d_head * 2}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.1.attn_k.weight", {kDModel, n_kv * d_head}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.1.attn_v.weight", {kDModel, n_kv * d_head}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.1.attn_output.weight", {n_q * d_head, kDModel}, rng, 0.04f));
    tensors.push_back(make_f32_tensor("blk.1.attn_q_norm.weight", {d_head}, 1.0f));
    tensors.push_back(make_f32_tensor("blk.1.attn_k_norm.weight", {d_head}, 1.0f));

    std::vector<std::uint8_t> hdr;
    append_u32(hdr, 0x46554747u);
    append_u32(hdr, 3u);
    append_u64(hdr, tensors.size());
    append_u64(hdr, 0); // patched below
    const std::size_t kv_begin = hdr.size();
    append_kv_str(hdr, "general.architecture", "qwen35moe");
    append_kv_u32(hdr, "qwen35moe.block_count", 3);
    append_kv_u32(hdr, "qwen35moe.nextn_predict_layers", 1);
    append_kv_u32(hdr, "qwen35moe.context_length", 8192);
    append_kv_u32(hdr, "qwen35moe.embedding_length", kDModel);
    append_kv_u32(hdr, "qwen35moe.expert_count", n_experts);
    append_kv_u32(hdr, "qwen35moe.expert_used_count", top_k);
    append_kv_u32(hdr, "qwen35moe.expert_feed_forward_length", kExpertFF);
    append_kv_u32(hdr, "qwen35moe.expert_shared_feed_forward_length", kSharedFF);
    append_kv_u32(hdr, "qwen35moe.attention.head_count", n_q);
    append_kv_u32(hdr, "qwen35moe.attention.head_count_kv", n_kv);
    append_kv_u32(hdr, "qwen35moe.attention.key_length", d_head);
    append_kv_u32(hdr, "qwen35moe.attention.value_length", d_head);
    append_kv_f32(hdr, "qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f);
    append_kv_u32(hdr, "qwen35moe.full_attention_interval", 2);
    append_kv_f32(hdr, "qwen35moe.rope.freq_base", 10000000.0f);
    append_kv_u32(hdr, "qwen35moe.rope.dimension_count", 64);
    append_kv_u32(hdr, "qwen35moe.ssm.conv_kernel", 4);
    append_kv_u32(hdr, "qwen35moe.ssm.state_size", ssm_d);
    append_kv_u32(hdr, "qwen35moe.ssm.group_count", ssm_k);
    append_kv_u32(hdr, "qwen35moe.ssm.time_step_rank", ssm_v);
    append_kv_u32(hdr, "tokenizer.ggml.eos_token_id", 255);
    const std::uint64_t kv_count = 22;
    std::memcpy(hdr.data() + 16, &kv_count, 8);
    (void)kv_begin;

    std::uint64_t cur_off = 0;
    for (auto& t : tensors) {
        cur_off = (cur_off + 31ULL) & ~31ULL;
        t.offset = cur_off;
        cur_off += t.data.size();
        append_str(hdr, t.name);
        append_u32(hdr, static_cast<std::uint32_t>(t.dims.size()));
        for (auto d : t.dims) append_u64(hdr, d);
        append_u32(hdr, static_cast<std::uint32_t>(t.type));
        append_u64(hdr, t.offset);
    }
    while (hdr.size() % 32 != 0) hdr.push_back(0);
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
    std::vector<std::uint8_t> payload(cur_off, 0);
    for (const auto& t : tensors) {
        std::memcpy(payload.data() + t.offset, t.data.data(), t.data.size());
    }
    out.write(reinterpret_cast<const char*>(payload.data()),
              static_cast<std::streamsize>(payload.size()));
}

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0, na = 0, nb = 0;
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

TEST_CASE("Qwen35MoeRunner synthetic: config, load, Mode A/B parity, warm turn") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35moe.gguf"};
    write_synthetic_qwen35moe_gguf(tmp.path);

    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    CHECK(pack.architecture() == "qwen35moe");
    CHECK_FALSE(pack.is_m1pack());
    const auto cfg = Qwen35Config::from_weight_pack(pack);
    CHECK(cfg.is_moe);
    CHECK(cfg.n_layers == 2); // 3 block_count - 1 nextn
    CHECK(cfg.n_experts == kExperts);
    CHECK(cfg.top_k_experts == kTopK);
    CHECK_FALSE(cfg.is_full_attention(0));
    CHECK(cfg.is_full_attention(1));

    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    const std::uint64_t slot_bytes = 3ULL * kDModel * kExpertFF * 2ULL; // F16 gate+up+down
    lopts.expert_cache_capacity_bytes_override = 16 * slot_bytes;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
    CHECK(pool.is_loaded());
    CHECK(pool.slot_stride_bytes() == slot_bytes);
    CHECK(pool.budget().staging_slots_per_side == kExperts);

    Qwen35MoeRunnerOptions ropts;
    ropts.max_chunk_tokens = 300;
    ropts.no_shader_cache = true;
    auto runner = std::make_unique<Qwen35MoeRunner>(pool, cfg, &ledger, ropts);
    CHECK(ledger.reserved_bytes() <= ledger.ceiling_bytes());

    std::vector<std::int32_t> tokens(300);
    for (std::uint32_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<std::int32_t>(10 + (i * 7) % 200);
    }

    // Mode A: one 300-token prefill chunk -> logits.
    auto state_a = runner->create_prefix_state(4096);
    const auto logits_a = runner->eval_logits_f32(tokens, state_a, 0);
    REQUIRE(logits_a.size() == cfg.vocab_size);
    const auto argmax_a =
        static_cast<std::int32_t>(std::distance(logits_a.begin(),
                                                std::max_element(logits_a.begin(), logits_a.end())));
    // Mode A must not pollute the Expert Cache with the prefill sweep.
    CHECK(pool.expert_cache().resident_count() == 0);

    // Mode B: token-by-token decode over the same tokens must agree on the
    // final top-1 (prefill/decode parity, as in the dense runner test).
    auto state_b = runner->create_prefix_state(4096);
    std::uint32_t top1_b = 0;
    float top1_logit_b = 0;
    for (std::uint32_t i = 0; i < tokens.size(); ++i) {
        const auto cands = runner->decode_step(tokens[i], i, state_b);
        if (i + 1 == tokens.size()) {
            top1_b = cands[0].token_id;
            top1_logit_b = cands[0].logit;
        }
    }
    CHECK(static_cast<std::int32_t>(top1_b) == argmax_a);
    CHECK(top1_logit_b == doctest::Approx(logits_a[argmax_a]).epsilon(0.02));
    // Decode admissions populated the Expert Cache for warm reuse.
    CHECK(pool.expert_cache().resident_count() > 0);
    CHECK(pool.expert_cache().stats().inserts > 0);

    // Determinism: repeating the decode loop hits the warm cache and
    // reproduces the same final top-1.
    const std::uint64_t hits_before = pool.expert_cache().stats().hits;
    auto state_b2 = runner->create_prefix_state(4096);
    std::uint32_t top1_b2 = 0;
    for (std::uint32_t i = 0; i < tokens.size(); ++i) {
        const auto cands = runner->decode_step(tokens[i], i, state_b2);
        if (i + 1 == tokens.size()) {
            top1_b2 = cands[0].token_id;
        }
    }
    CHECK(top1_b2 == top1_b);
    CHECK(pool.expert_cache().stats().hits > hits_before);

    // #56/#108: chunk-length invariance on the hybrid MoE prefill path. A
    // 300-token chunk (Mode A) and single-token chunks (Mode B) must agree,
    // the same acceptance the dense runners assert. The synthetic fixture is
    // not sensitive enough to reproduce the real-model gap measured in #56
    // (Qwen3.6-35B-A3B), which is recorded in docs/benchmarks/BENCH_SUITE.md.
    {
        runner->set_max_chunk_tokens(300);
        auto st_big = runner->create_prefix_state(4096);
        const auto big = runner->eval_logits_f32(tokens, st_big, 0);
        runner->set_max_chunk_tokens(1);
        auto st_small = runner->create_prefix_state(4096);
        const auto small = runner->eval_logits_f32(tokens, st_small, 0);
        runner->set_max_chunk_tokens(300);
        m1infer::test::check_logits_chunk_invariant(small, big,
                                                    "qwen35moe chunk 1 vs 300");
    }

    // Warm Prefix Turn parity: branched suffix vs cold prefill.
    Qwen35PrefixPool prefix_pool(cfg, ledger, 32);
    auto branched = tokens;
    for (std::uint32_t i = 250; i < branched.size(); ++i) {
        branched[i] = static_cast<std::int32_t>(500 + i);
    }
    branched.resize(280);
    auto warm_state = prefix_pool.create_active_state(4096);
    const auto warm_logits = runner->eval_logits_f32_warm(branched, prefix_pool, warm_state);
    auto cold_state = runner->create_prefix_state(4096);
    const auto cold_logits = runner->eval_logits_f32(branched, cold_state, 0);
    CHECK(cosine(warm_logits, cold_logits) > 0.999);

    prefix_pool.release();
    runner.reset();
    pool.unload();
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Qwen35MoeRunner near-tied router: hybrid prefill is chunk-invariant within the SSM-carry bound (#180)") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35moe_router.gguf"};
    write_synthetic_qwen35moe_gguf(tmp.path, /*mixed_expert_types=*/false,
                                  /*near_tied_router=*/true);

    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    const auto cfg = Qwen35Config::from_weight_pack(pack);
    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    const std::uint64_t slot_bytes = 3ULL * kDModel * kExpertFF * 2ULL;
    lopts.expert_cache_capacity_bytes_override = 16 * slot_bytes;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
    REQUIRE(pool.is_loaded());

    Qwen35MoeRunnerOptions ropts;
    ropts.max_chunk_tokens = 64;
    ropts.no_shader_cache = true;
    auto runner = std::make_unique<Qwen35MoeRunner>(pool, cfg, &ledger, ropts);

    std::vector<std::int32_t> tokens(64);
    for (std::uint32_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<std::int32_t>(10 + (i * 7) % 200);
    }

    runner->set_max_chunk_tokens(64);
    pool.expert_cache().clear();
    auto st_big = runner->create_prefix_state(4096);
    const auto big = runner->eval_logits_f32(tokens, st_big, 0);
    runner->set_max_chunk_tokens(1);
    pool.expert_cache().clear();
    auto st_small = runner->create_prefix_state(4096);
    const auto small = runner->eval_logits_f32(tokens, st_small, 0);

    double max_diff = 0.0;
    for (std::size_t i = 0; i < big.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(static_cast<double>(big[i]) - small[i]));
    }
    const double cos = cosine(small, big);
    INFO("near-tied router: cosine=" << cos << " cosine_distance=" << (1.0 - cos)
                                     << " max_abs_diff=" << max_diff);
    // Hybrid-MoE acceptance. The residual is the SSM state carry: chunk=1
    // takes the single-token GDN recurrence while a multi-token chunk takes
    // the WY matrix-form scan, so the last token's recurrent state differs at
    // ~1e-3 (the dense hybrid test pins the same bound). The router amplifies
    // that; with the MoE and router stages forced onto the prefill math the
    // observed difference stays inside the documented hybrid-MoE bound, which
    // a near-tied route flip (~1e-2) would still exceed.
    CHECK(1.0 - cos <= m1infer::test::kHybridMoeChunkInvarianceCosineTolerance);
    CHECK(m1infer::test::argmax_of(small) == m1infer::test::argmax_of(big));

    // Name the residual stage directly: the GDN conv window and recurrent SSM
    // state after the same prompt must agree to the #108 bound even though the
    // chunk splits differ (chunk=1 recurrence vs 64-token WY chunks).
    REQUIRE(st_small.ssm_states.size() == st_big.ssm_states.size());
    for (std::size_t i = 0; i < st_small.ssm_states.size(); ++i) {
        const auto& a = st_small.ssm_states[i];
        const auto& b = st_big.ssm_states[i];
        REQUIRE(a.conv_bytes() == b.conv_bytes());
        REQUIRE(a.ssm_bytes() == b.ssm_bytes());
        double max_conv = 0.0, max_ssm = 0.0;
        for (std::size_t j = 0; j < a.conv_bytes() / sizeof(float); ++j) {
            max_conv = std::max(max_conv,
                                std::abs(static_cast<double>(a.conv_ptr()[j]) - b.conv_ptr()[j]));
        }
        for (std::size_t j = 0; j < a.ssm_bytes() / sizeof(float); ++j) {
            max_ssm = std::max(max_ssm,
                               std::abs(static_cast<double>(a.ssm_ptr()[j]) - b.ssm_ptr()[j]));
        }
        MESSAGE("ssm layer " << i << " conv_max_abs_diff=" << max_conv
                << " ssm_max_abs_diff=" << max_ssm);
        CHECK(max_conv <= 1e-3);
        CHECK(max_ssm <= 1e-3);
    }

    runner.reset();
    pool.unload();
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Qwen35MoeRunner synthetic: decode miss wave-split agrees with the all-hit decode") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35moe_tiny.gguf"};
    write_synthetic_qwen35moe_gguf(tmp.path);

    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    const auto cfg = Qwen35Config::from_weight_pack(pack);
    const std::uint64_t slot_bytes = 3ULL * kDModel * kExpertFF * 2ULL; // F16 gate+up+down

    std::vector<std::int32_t> tokens(300);
    for (std::uint32_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<std::int32_t>(10 + (i * 7) % 200);
    }

    // Run the same decode twice; report the last token's top-1 and how many
    // cache misses the second (aligned) pass saw. A 16-slot cache holds every
    // expert of this model, so pass 2 is the all-hit warm collapse; a 12-slot
    // cache cannot, so pass 2 keeps taking the wave-split miss path. Both are
    // the decode GEMV, so a difference is the wave split, not prefill-vs-decode.
    auto decode_twice = [&](std::uint64_t cache_bytes, std::uint64_t& misses_on_second_pass) {
        MemoryLedger ledger(13.5);
        ExpertStreamedLoadOptions lopts;
        lopts.expert_cache_capacity_bytes_override = cache_bytes;
        auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
        Qwen35MoeRunnerOptions ropts;
        ropts.max_chunk_tokens = 300;
        ropts.no_shader_cache = true;
        auto runner = std::make_unique<Qwen35MoeRunner>(pool, cfg, &ledger, ropts);

        std::pair<std::uint32_t, float> last{0u, 0.0f};
        for (int pass = 0; pass < 2; ++pass) {
            auto state = runner->create_prefix_state(4096);
            const auto m0 = pool.expert_cache().stats().misses;
            for (std::uint32_t i = 0; i < tokens.size(); ++i) {
                const auto cands = runner->decode_step(tokens[i], i, state);
                if (i + 1 == tokens.size()) {
                    last = {cands[0].token_id, cands[0].logit};
                }
            }
            if (pass == 1) {
                misses_on_second_pass = pool.expert_cache().stats().misses - m0;
            }
        }
        runner.reset();
        pool.unload();
        CHECK(ledger.reserved_bytes() == 0);
        return last;
    };

    std::uint64_t warm_misses = 0;
    std::uint64_t split_misses = 0;
    const auto warm = decode_twice(16ULL * slot_bytes, warm_misses);
    const auto split = decode_twice(12ULL * slot_bytes, split_misses);

    CHECK(warm_misses == 0);
    CHECK(split_misses > 0);
    CHECK(split.first == warm.first);
    CHECK(split.second == doctest::Approx(warm.second).epsilon(0.02));

    // #163: a one-slot cache makes admission contend with an in-flight dispatch
    // for the only slot. Pinning the slots a dispatch reads must keep the result
    // equal to the all-hit decode instead of returning recycled weights.
    std::uint64_t tiny_misses = 0;
    const auto tiny = decode_twice(1ULL * slot_bytes, tiny_misses);
    CHECK(tiny_misses > 0);
    CHECK(tiny.first == warm.first);
    CHECK(tiny.second == doctest::Approx(warm.second).epsilon(0.02));
}

// #123: warm decode encodes the whole token into one command buffer, so the
// dispatch counters must show a small constant number of waits per token, not
// one per layer. All-cache-hit must still wait once before reading the top-k.
TEST_CASE("Qwen35MoeRunner deferred-miss decode: warm decode waits per token") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35moe_wait.gguf"};
    write_synthetic_qwen35moe_gguf(tmp.path);

    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    const auto cfg = Qwen35Config::from_weight_pack(pack);
    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    const std::uint64_t slot_bytes = 3ULL * kDModel * kExpertFF * 2ULL;
    lopts.expert_cache_capacity_bytes_override = 16 * slot_bytes;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

    Qwen35MoeRunnerOptions ropts;
    ropts.max_chunk_tokens = 300;
    ropts.no_shader_cache = true;
    auto runner = std::make_unique<Qwen35MoeRunner>(pool, cfg, &ledger, ropts);

    std::vector<std::int32_t> tokens(64);
    for (std::uint32_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<std::int32_t>(10 + (i * 11) % 200);
    }
    auto state = runner->create_prefix_state(4096);
    // Warm every expert in first, so the counted token cannot miss.
    std::uint32_t pos = 0;
    while (pool.expert_cache().resident_count() < cfg.n_experts * cfg.n_layers &&
           pos < tokens.size()) {
        runner->decode_step(tokens[pos], pos, state);
        ++pos;
    }
    REQUIRE(pool.expert_cache().resident_count() == cfg.n_experts * cfg.n_layers);

    const std::uint32_t fallbacks_before = runner->snapshot().deferred_miss_fallbacks;
    m1infer::metal::set_dispatch_counting(true);
    m1infer::metal::reset_dispatch_counts();
    const auto cands = runner->decode_step(tokens[pos], pos, state);
    const auto counts = m1infer::metal::dispatch_counts();
    m1infer::metal::set_dispatch_counting(false);

    CHECK(cands[0].token_id < cfg.vocab_size);
    // One command buffer for the whole token (plus the lm-head/top-k inside
    // it): far below the per-layer pipeline's ~n_layers + 2 waits.
    CHECK(counts.waits >= 1);
    CHECK(counts.waits <= 8);
    CHECK(runner->snapshot().deferred_miss_fallbacks == fallbacks_before);

    // Before/after on the same warm cache: the classic per-layer pipeline.
    ropts.deferred_miss_decode = false;
    {
        auto classic = std::make_unique<Qwen35MoeRunner>(pool, cfg, &ledger, ropts);
        auto classic_state = classic->create_prefix_state(4096);
        m1infer::metal::set_dispatch_counting(true);
        m1infer::metal::reset_dispatch_counts();
        classic->decode_step(tokens[pos], 0, classic_state);
        const auto classic_counts = m1infer::metal::dispatch_counts();
        m1infer::metal::set_dispatch_counting(false);
        CHECK(classic_counts.waits > counts.waits);
        classic.reset();
    }

    runner.reset();
    pool.unload();
    CHECK(ledger.reserved_bytes() == 0);
}

// #123: a forced miss must take the fallback, stream the expert in, and still
// produce the same token as the classic per-layer path.
TEST_CASE("Qwen35MoeRunner deferred-miss decode: forced miss falls back and loads") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35moe_miss.gguf"};
    write_synthetic_qwen35moe_gguf(tmp.path);

    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    const auto cfg = Qwen35Config::from_weight_pack(pack);
    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    const std::uint64_t slot_bytes = 3ULL * kDModel * kExpertFF * 2ULL;
    // Two slots against 16 experts: nearly every routed expert is a miss.
    lopts.expert_cache_capacity_bytes_override = 2 * slot_bytes;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

    Qwen35MoeRunnerOptions ropts;
    ropts.max_chunk_tokens = 300;
    ropts.no_shader_cache = true;
    // Force the optimistic pass on every token so this test keeps exercising
    // the miss-then-replay-and-load fallback; the steady-state gate is covered
    // by the miss-heavy test below.
    ropts.min_miss_free_tokens = 0;
    std::vector<std::int32_t> tokens(16);
    for (std::uint32_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<std::int32_t>(20 + (i * 13) % 200);
    }

    // Optimistic path (deferred-miss on).
    std::vector<std::vector<m1infer::metal::TopKCandidate>> optimistic(16);
    std::uint32_t fallbacks = 0;
    std::uint64_t first_token_waits = 0;
    {
        auto runner = std::make_unique<Qwen35MoeRunner>(pool, cfg, &ledger, ropts);
        auto state = runner->create_prefix_state(4096);
        for (std::uint32_t i = 0; i < tokens.size(); ++i) {
            if (i == 0) {
                m1infer::metal::set_dispatch_counting(true);
                m1infer::metal::reset_dispatch_counts();
            }
            const auto cands = runner->decode_step(tokens[i], i, state);
            if (i == 0) {
                first_token_waits = m1infer::metal::dispatch_counts().waits;
                m1infer::metal::set_dispatch_counting(false);
            }
            REQUIRE(!cands.empty());
            optimistic[i].assign(cands.begin(), cands.end());
        }
        fallbacks = runner->snapshot().deferred_miss_fallbacks;
        runner.reset();
    }
    CHECK(fallbacks > 0);
    // The miss path is not the one-wait warm path: it waits per layer/wave.
    CHECK(first_token_waits > 1);
    CHECK(pool.expert_cache().stats().inserts > 0);

    // Reference: the classic per-layer path on a clean cache. The miss
    // fallback replays exactly that path, so every candidate (token and
    // logit) must be bitwise identical.
    pool.expert_cache().clear();
    ropts.deferred_miss_decode = false;
    {
        auto runner = std::make_unique<Qwen35MoeRunner>(pool, cfg, &ledger, ropts);
        auto state = runner->create_prefix_state(4096);
        for (std::uint32_t i = 0; i < tokens.size(); ++i) {
            const auto cands = runner->decode_step(tokens[i], i, state);
            REQUIRE(!cands.empty());
            REQUIRE(cands.size() == optimistic[i].size());
            bool identical = true;
            for (std::size_t j = 0; j < cands.size(); ++j) {
                identical = identical && cands[j].token_id == optimistic[i][j].token_id &&
                            cands[j].logit == optimistic[i][j].logit;
            }
            CHECK(identical);
        }
        CHECK(runner->snapshot().deferred_miss_fallbacks == 0);
        runner.reset();
    }

    pool.unload();
    CHECK(ledger.reserved_bytes() == 0);
}

// #123: the miss-heavy steady state (a cache far too small for the working
// set) must not pay for an optimistic pass and then replay it. The gate keeps
// the stream on the classic path, so total GPU work is no worse than classic.
TEST_CASE("Qwen35MoeRunner deferred-miss decode: miss-heavy steady state never pays twice") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35moe_heavymiss.gguf"};
    write_synthetic_qwen35moe_gguf(tmp.path);

    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    const auto cfg = Qwen35Config::from_weight_pack(pack);
    const std::uint64_t slot_bytes = 3ULL * kDModel * kExpertFF * 2ULL;
    std::vector<std::int32_t> tokens(24);
    for (std::uint32_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<std::int32_t>(20 + (i * 13) % 200);
    }

    struct Result {
        m1infer::metal::DispatchCounts counts;
        std::uint32_t passes = 0;
        std::uint32_t fallbacks = 0;
    };
    auto run = [&](bool deferred) {
        MemoryLedger ledger(13.5);
        ExpertStreamedLoadOptions lopts;
        // One slot against 2 layers x 8 experts and top_k = 2: every token
        // routes to at least one non-resident expert, so the working set can
        // never be held and the steady state is miss-heavy.
        lopts.expert_cache_capacity_bytes_override = 1 * slot_bytes;
        auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
        Qwen35MoeRunnerOptions ropts;
        ropts.max_chunk_tokens = 300;
        ropts.no_shader_cache = true;
        ropts.deferred_miss_decode = deferred;
        auto runner = std::make_unique<Qwen35MoeRunner>(pool, cfg, &ledger, ropts);
        auto state = runner->create_prefix_state(4096);
        constexpr std::uint32_t kWarmup = 8;
        constexpr std::uint32_t kMeasured = 8;
        std::uint32_t i = 0;
        for (; i < kWarmup; ++i) {
            runner->decode_step(tokens[i], i, state);
        }
        const auto snap_before = runner->snapshot();
        const std::uint32_t passes_before = snap_before.deferred_miss_passes;
        const std::uint32_t fallbacks_before = snap_before.deferred_miss_fallbacks;
        m1infer::metal::set_dispatch_counting(true);
        m1infer::metal::reset_dispatch_counts();
        for (; i < kWarmup + kMeasured; ++i) {
            runner->decode_step(tokens[i], i, state);
        }
        const auto counts = m1infer::metal::dispatch_counts();
        m1infer::metal::set_dispatch_counting(false);
        const auto snap_after = runner->snapshot();
        Result result{counts, snap_after.deferred_miss_passes - passes_before,
                      snap_after.deferred_miss_fallbacks - fallbacks_before};
        runner.reset();
        pool.unload();
        CHECK(ledger.reserved_bytes() == 0);
        return result;
    };

    const Result adaptive = run(/*deferred=*/true);
    const Result classic = run(/*deferred=*/false);

    // Miss-heavy: no optimistic pass is attempted, so nothing is replayed.
    CHECK(adaptive.passes == 0);
    CHECK(adaptive.fallbacks == 0);
    // ...and the total GPU work matches the classic path instead of doubling.
    CHECK(adaptive.counts.waits <= classic.counts.waits);
    CHECK(adaptive.counts.encoders <= classic.counts.encoders);
    CHECK(adaptive.counts.dispatches <= classic.counts.dispatches);
}

TEST_CASE("Qwen35MoeRunner decode I/O pipeline drains without blocking") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35moe_pipe.gguf"};
    write_synthetic_qwen35moe_gguf(tmp.path);

    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    const auto cfg = Qwen35Config::from_weight_pack(pack);
    const std::uint64_t slot_bytes = 3ULL * kDModel * kExpertFF * 2ULL; // F16 gate+up+down
    std::vector<std::int32_t> tokens(24);
    for (std::uint32_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<std::int32_t>(20 + (i * 13) % 200);
    }

    struct Result {
        std::uint64_t drains = 0;
        std::uint64_t blocking = 0;
        std::uint64_t waits = 0;
        std::uint64_t encoders = 0;
    };
    auto run = [&](bool pipeline) {
        MemoryLedger ledger(13.5);
        ExpertStreamedLoadOptions lopts;
        // Half the experts fit: a warm-ish cache that must miss, so the
        // pipeline has real load batches to overlap.
        lopts.expert_cache_capacity_bytes_override = 4 * slot_bytes;
        auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
        Qwen35MoeRunnerOptions ropts;
        ropts.max_chunk_tokens = 300;
        ropts.no_shader_cache = true;
        ropts.deferred_miss_decode = false; // exercise the classic miss path
        ropts.pipeline_expert_io = pipeline;
        auto runner = std::make_unique<Qwen35MoeRunner>(pool, cfg, &ledger, ropts);
        auto state = runner->create_prefix_state(4096);
        m1infer::metal::set_dispatch_counting(true);
        m1infer::metal::reset_dispatch_counts();
        for (std::uint32_t i = 0; i < tokens.size(); ++i) {
            runner->decode_step(tokens[i], i, state);
        }
        const auto counts = m1infer::metal::dispatch_counts();
        m1infer::metal::set_dispatch_counting(false);
        const auto snap = runner->snapshot();
        Result r{snap.io_drains, snap.io_blocking_drains, counts.waits,
                 counts.encoders};
        runner.reset();
        pool.unload();
        CHECK(ledger.reserved_bytes() == 0);
        return r;
    };

    const Result pipelined = run(/*pipeline=*/true);
    const Result blocking = run(/*pipeline=*/false);

    CHECK(pipelined.drains > 0);
    // The GPU is the only waiter: every drain happens after the joined command
    // buffer consumed the load event, so the host never blocks.
    CHECK(pipelined.blocking == 0);
    // The blocking path submits and immediately waits, so the host pays a
    // command-buffer wait that the pipelined path folds into the next layer.
    CHECK(pipelined.waits < blocking.waits);
    CHECK(pipelined.encoders <= blocking.encoders);
}

// #159: the pipeline only changes *when* the host waits, never the math. The
// Expert Cache is cleared before every token so every routed expert is a
// forced miss loaded from storage (and no admission can evict a slot that an
// in-flight dispatch still reads); the pipelined and blocking paths must
// produce bitwise-identical candidates.
TEST_CASE("Qwen35MoeRunner decode I/O pipeline is bitwise identical to blocking") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35moe_pipeeq.gguf"};
    write_synthetic_qwen35moe_gguf(tmp.path);

    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    const auto cfg = Qwen35Config::from_weight_pack(pack);
    const std::uint64_t slot_bytes = 3ULL * kDModel * kExpertFF * 2ULL;
    std::vector<std::int32_t> tokens(16);
    for (std::uint32_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<std::int32_t>(20 + (i * 13) % 200);
    }

    auto run = [&](bool pipeline) {
        MemoryLedger ledger(13.5);
        ExpertStreamedLoadOptions lopts;
        lopts.expert_cache_capacity_bytes_override = 16 * slot_bytes;
        auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
        Qwen35MoeRunnerOptions ropts;
        ropts.max_chunk_tokens = 300;
        ropts.no_shader_cache = true;
        ropts.deferred_miss_decode = false;
        ropts.pipeline_expert_io = pipeline;
        auto runner = std::make_unique<Qwen35MoeRunner>(pool, cfg, &ledger, ropts);
        auto state = runner->create_prefix_state(4096);
        std::vector<std::vector<m1infer::metal::TopKCandidate>> out;
        std::uint64_t misses = 0;
        for (std::uint32_t i = 0; i < tokens.size(); ++i) {
            pool.expert_cache().clear();
            const auto m0 = pool.expert_cache().stats().misses;
            const auto cands = runner->decode_step(tokens[i], i, state);
            misses += pool.expert_cache().stats().misses - m0;
            out.emplace_back(cands.begin(), cands.end());
        }
        CHECK(misses > 0);
        const auto snap = runner->snapshot();
        CHECK(snap.io_drains > 0);
        if (pipeline) {
            // The GPU is the only waiter: every drain happens after the joined
            // command buffer consumed the load event.
            CHECK(snap.io_blocking_drains == 0);
        }
        runner.reset();
        pool.unload();
        CHECK(ledger.reserved_bytes() == 0);
        return out;
    };

    const auto pipelined = run(/*pipeline=*/true);
    const auto blocking = run(/*pipeline=*/false);
    REQUIRE(pipelined.size() == blocking.size());
    for (std::size_t t = 0; t < pipelined.size(); ++t) {
        REQUIRE(pipelined[t].size() == blocking[t].size());
        for (std::size_t j = 0; j < pipelined[t].size(); ++j) {
            CHECK(pipelined[t][j].token_id == blocking[t][j].token_id);
            CHECK(pipelined[t][j].logit == blocking[t][j].logit);
        }
    }
}

// #277: double-buffering Wave 1 and Wave 2 metadata eliminates the second
// blocking GPU wait (wait_completed_gpu_ms(cmd1)) on miss layers while
// preserving bitwise parity with the blocking path.
TEST_CASE("Qwen35MoeRunner double-buffered miss waves skip extra blocking wait and match blocking") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35moe_wave_db.gguf"};
    write_synthetic_qwen35moe_gguf(tmp.path);

    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    const auto cfg = Qwen35Config::from_weight_pack(pack);
    const std::uint64_t slot_bytes = 3ULL * kDModel * kExpertFF * 2ULL;
    // Small cache capacity so decode produces a mix of hits (Wave 1) and misses
    // (Wave 2), exercising decode_wave_split == true on miss layers.
    const std::uint64_t cap_bytes = 6ULL * slot_bytes;
    const std::vector<std::int32_t> tokens = {20, 33, 46, 59, 72, 85, 98, 111};

    auto run = [&](bool pipeline, std::uint64_t& waits_out, std::uint64_t& misses_out) {
        MemoryLedger ledger(13.5);
        ExpertStreamedLoadOptions lopts;
        lopts.expert_cache_capacity_bytes_override = cap_bytes;
        auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
        Qwen35MoeRunnerOptions ropts;
        ropts.max_chunk_tokens = 64;
        ropts.no_shader_cache = true;
        ropts.deferred_miss_decode = false;
        ropts.pipeline_expert_io = pipeline;
        auto runner = std::make_unique<Qwen35MoeRunner>(pool, cfg, &ledger, ropts);
        auto state = runner->create_prefix_state(256);
        std::vector<std::vector<m1infer::metal::TopKCandidate>> out;
        misses_out = 0;
        m1infer::metal::set_dispatch_counting(true);
        m1infer::metal::reset_dispatch_counts();
        for (std::uint32_t i = 0; i < tokens.size(); ++i) {
            const auto m0 = pool.expert_cache().stats().misses;
            const auto cands = runner->decode_step(tokens[i], i, state);
            misses_out += pool.expert_cache().stats().misses - m0;
            out.emplace_back(cands.begin(), cands.end());
        }
        waits_out = m1infer::metal::dispatch_counts().waits;
        m1infer::metal::set_dispatch_counting(false);
        runner.reset();
        pool.unload();
        CHECK(ledger.reserved_bytes() == 0);
        return out;
    };

    std::uint64_t pipe_waits = 0, pipe_misses = 0;
    std::uint64_t block_waits = 0, block_misses = 0;
    const auto pipelined = run(/*pipeline=*/true, pipe_waits, pipe_misses);
    const auto blocking = run(/*pipeline=*/false, block_waits, block_misses);
    CHECK(pipe_misses > 0);
    // Pipelined decode with double-buffered wave metadata waits at most once
    // per layer boundary plus moe.tail and lm_head (no per-miss-layer cmd1 wait).
    const std::uint64_t max_expected_waits =
        static_cast<std::uint64_t>(tokens.size()) * (cfg.n_layers + 2u);
    CHECK_MESSAGE(pipe_waits <= max_expected_waits,
                  "pipe_waits=" << pipe_waits << " max_expected=" << max_expected_waits
                                << " block_waits=" << block_waits);
    CHECK(pipe_waits < block_waits);

    REQUIRE(pipelined.size() == blocking.size());
    for (std::size_t t = 0; t < pipelined.size(); ++t) {
        REQUIRE(pipelined[t].size() == blocking[t].size());
        for (std::size_t j = 0; j < pipelined[t].size(); ++j) {
            CHECK(pipelined[t][j].token_id == blocking[t][j].token_id);
            CHECK(pipelined[t][j].logit == blocking[t][j].logit);
        }
    }
}

TEST_CASE("Qwen35MoeRunner synthetic: mixed expert quant types across layers dispatch per-layer") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35moe_mixed.gguf"};
    write_synthetic_qwen35moe_gguf(tmp.path, /*mixed_expert_types=*/true);

    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    const auto cfg = Qwen35Config::from_weight_pack(pack);
    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    const std::uint64_t mixed_slot_bytes = 3ULL * kDModel * kExpertFF * 4ULL; // F32 layer
    lopts.expert_cache_capacity_bytes_override = 16 * mixed_slot_bytes;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

    // Pool layouts differ per layer...
    CHECK(pool.expert_layout(0).gate_type == GgmlType::F16);
    CHECK(pool.expert_layout(0).down_type == GgmlType::F16);
    CHECK(pool.expert_layout(1).gate_type == GgmlType::F32);
    CHECK(pool.expert_layout(1).down_type == GgmlType::F32);
    const bool offsets_differ =
        pool.expert_layout(1).gate_offset != pool.expert_layout(0).gate_offset ||
        pool.expert_layout(1).down_offset != pool.expert_layout(0).down_offset;
    CHECK(offsets_differ);

    Qwen35MoeRunnerOptions ropts;
    ropts.max_chunk_tokens = 300;
    ropts.no_shader_cache = true;
    auto runner = std::make_unique<Qwen35MoeRunner>(pool, cfg, &ledger, ropts);

    // End-to-end on the mixed-layout model: finite logits, deterministic.
    std::vector<std::int32_t> tokens(300);
    for (std::uint32_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<std::int32_t>(10 + (i * 7) % 200);
    }
    auto state = runner->create_prefix_state(4096);
    const auto logits = runner->eval_logits_f32(tokens, state, 0);
    REQUIRE(logits.size() == cfg.vocab_size);
    for (float v : logits) {
        CHECK(std::isfinite(v));
    }
    auto state2 = runner->create_prefix_state(4096);
    const auto logits2 = runner->eval_logits_f32(tokens, state2, 0);
    CHECK(logits == logits2);

    runner.reset();
    pool.unload();
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Qwen35MoeRunner tracks MTLHeap scratch in MemoryLedger and bounds chunk tokens") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35moe_seam.gguf"};
    write_synthetic_qwen35moe_gguf(tmp.path);
    auto pack = m1infer::weights::WeightPack::open(tmp.path);
    auto cfg = Qwen35Config::from_weight_pack(pack);
    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    lopts.expert_cache_capacity_bytes_override = 16ULL * 3ULL * kDModel * kExpertFF * 4ULL;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

    Qwen35MoeRunnerOptions ropts;
    ropts.no_shader_cache = true;
    ropts.max_chunk_tokens = 256;
    auto runner = std::make_unique<Qwen35MoeRunner>(pool, cfg, &ledger, ropts);
    const auto snap = runner->snapshot();
    CHECK(snap.scratch_bytes > 0);
    CHECK(snap.ledger.scratch.reserved_bytes >= snap.scratch_bytes);
    CHECK(snap.qwen35.has_value());
    CHECK(snap.invariants_ok());

    CHECK(runner->max_chunk_tokens() == 256);
    runner->set_max_chunk_tokens(128);
    CHECK(runner->max_chunk_tokens() == 128);
    runner->set_max_chunk_tokens(256);

    runner.reset();
    pool.unload();
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Qwen35MoeRunner forward_verify_batch matches sequential decode_step logits bitwise") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35moe_verify_parity.gguf"};
    write_synthetic_qwen35moe_gguf(tmp.path, /*mixed_expert_types=*/false, /*near_tied_router=*/true);
    auto pack = m1infer::weights::WeightPack::open(tmp.path);
    auto cfg = Qwen35Config::from_weight_pack(pack);
    const std::uint64_t slot_bytes = 3ULL * kDModel * kExpertFF * 2ULL;

    const std::vector<std::int32_t> prompt = {11, 22, 33, 44, 55};
    const std::vector<std::int32_t> batch = {66, 77, 88, 99};

    for (bool deferred_miss : {false, true}) {
        CAPTURE(deferred_miss);
        MemoryLedger ledger(13.5);
        ExpertStreamedLoadOptions lopts;
        lopts.expert_cache_capacity_bytes_override = 32ULL * slot_bytes;
        auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

        Qwen35MoeRunnerOptions ropts;
        ropts.no_shader_cache = true;
        ropts.max_chunk_tokens = 64;
        ropts.deferred_miss_decode = deferred_miss;
        ropts.pipeline_expert_io = false;
        auto runner = std::make_unique<Qwen35MoeRunner>(pool, cfg, &ledger, ropts);

        // Reference: sequential decode_step (M=1).
        auto state_seq = runner->create_prefix_state(256);
        runner->prefill(prompt, state_seq, 0);
        std::vector<std::vector<float>> seq_logits;
        const std::uint32_t start_pos = static_cast<std::uint32_t>(prompt.size());
        for (std::uint32_t i = 0; i < batch.size(); ++i) {
            runner->decode_step(batch[i], start_pos + i, state_seq, 1);
            const auto logits = runner->verify_logits_row(0);
            seq_logits.emplace_back(logits.begin(), logits.end());
        }

        // Candidate: batched forward_verify_batch (M=2, then M=4) with prefill_math=false.
        for (std::uint32_t m : {2u, 4u}) {
            CAPTURE(m);
            auto state_bat = runner->create_prefix_state(256);
            runner->prefill(prompt, state_bat, 0);
            runner->forward_verify_batch(std::span<const std::int32_t>(batch.data(), m),
                                         start_pos, state_bat);
            std::size_t diffs = 0;
            float max_diff = 0.0f;
            for (std::uint32_t r = 0; r < m; ++r) {
                const auto logits = runner->verify_logits_row(r);
                for (std::uint32_t v = 0; v < cfg.vocab_size; ++v) {
                    const float d = std::fabs(logits[v] - seq_logits[r][v]);
                    if (logits[v] != seq_logits[r][v]) {
                        ++diffs;
                        max_diff = std::max(max_diff, d);
                    }
                }
            }
            CHECK_MESSAGE(diffs == 0, "m=" << m << " deferred_miss=" << deferred_miss
                                           << " diffs=" << diffs << " max_diff=" << max_diff);
        }

        runner.reset();
        pool.unload();
        CHECK(ledger.reserved_bytes() == 0);
    }
}

TEST_CASE("Qwen35MoeRunner forward_verify_batch no_admit streams misses through ring without mutating cache") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35moe_verify_noadmit.gguf"};
    write_synthetic_qwen35moe_gguf(tmp.path, /*mixed_expert_types=*/false, /*near_tied_router=*/true);
    auto pack = m1infer::weights::WeightPack::open(tmp.path);
    auto cfg = Qwen35Config::from_weight_pack(pack);
    const std::uint64_t slot_bytes = 3ULL * kDModel * kExpertFF * 2ULL;

    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    // Small cache so a normal verify batch must evict/insert.
    lopts.expert_cache_capacity_bytes_override = 4ULL * slot_bytes;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

    Qwen35MoeRunnerOptions ropts;
    ropts.no_shader_cache = true;
    ropts.max_chunk_tokens = 64;
    ropts.deferred_miss_decode = false;
    ropts.pipeline_expert_io = false;
    auto runner = std::make_unique<Qwen35MoeRunner>(pool, cfg, &ledger, ropts);

    const std::vector<std::int32_t> prompt = {11, 22, 33, 44, 55};
    const std::vector<std::int32_t> batch = {66, 77, 88, 99};
    const std::uint32_t start_pos = static_cast<std::uint32_t>(prompt.size());

    auto state_noadmit = runner->create_prefix_state(256);
    runner->prefill(prompt, state_noadmit, 0);
    // Warm up cache with a couple of decode steps so entries are resident.
    runner->decode_step(60, start_pos, state_noadmit, 1);
    const std::uint32_t verify_pos = start_pos + 1u;

    const auto stats_before = pool.expert_cache().stats();
    std::vector<std::uint64_t> resident_before;
    for (std::uint32_t l = 0; l < cfg.n_layers; ++l) {
        for (std::uint32_t e = 0; e < cfg.n_experts; ++e) {
            const auto key = expert_key(l, e);
            if (pool.expert_cache().contains(key)) {
                resident_before.push_back(key);
            }
        }
    }
    REQUIRE(!resident_before.empty());

    // no_admit verify must NOT change cache stats or evict any resident entry.
    runner->forward_verify_batch(batch, verify_pos, state_noadmit, /*no_admit=*/true);
    const auto stats_after = pool.expert_cache().stats();
    CHECK(stats_after.hits == stats_before.hits);
    CHECK(stats_after.misses == stats_before.misses);
    CHECK(stats_after.inserts == stats_before.inserts);
    CHECK(stats_after.evictions == stats_before.evictions);
    for (const std::uint64_t key : resident_before) {
        CHECK(pool.expert_cache().contains(key));
    }
    std::vector<std::vector<float>> noadmit_logits;
    for (std::uint32_t r = 0; r < batch.size(); ++r) {
        const auto logits = runner->verify_logits_row(r);
        noadmit_logits.emplace_back(logits.begin(), logits.end());
    }

    // Normal verify must produce bitwise-identical logits.
    auto state_normal = runner->create_prefix_state(256);
    runner->prefill(prompt, state_normal, 0);
    runner->decode_step(60, start_pos, state_normal, 1);
    runner->forward_verify_batch(batch, verify_pos, state_normal, /*no_admit=*/false);
    std::size_t diffs = 0;
    for (std::uint32_t r = 0; r < batch.size(); ++r) {
        const auto logits = runner->verify_logits_row(r);
        for (std::uint32_t v = 0; v < cfg.vocab_size; ++v) {
            if (logits[v] != noadmit_logits[r][v]) {
                ++diffs;
            }
        }
    }
    CHECK(diffs == 0);

    runner.reset();
    pool.unload();
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Qwen35SuffixSpeculator matches sequential greedy decode_step with K=0 fallback and ReplaySSM rollback") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35moe_suffix_spec.gguf"};
    write_synthetic_qwen35moe_gguf(tmp.path, /*mixed_expert_types=*/false, /*near_tied_router=*/false);
    auto pack = m1infer::weights::WeightPack::open(tmp.path);
    auto cfg = Qwen35Config::from_weight_pack(pack);
    const std::uint64_t slot_bytes = 3ULL * kDModel * kExpertFF * 2ULL;

    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    lopts.expert_cache_capacity_bytes_override = 16ULL * slot_bytes;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

    Qwen35MoeRunnerOptions ropts;
    ropts.no_shader_cache = true;
    ropts.max_chunk_tokens = 64;
    ropts.deferred_miss_decode = false;
    ropts.pipeline_expert_io = false;
    auto runner = std::make_unique<Qwen35MoeRunner>(pool, cfg, &ledger, ropts);

    constexpr std::uint32_t kGenLen = 12;
    const std::vector<std::int32_t> prompt = {11, 22, 33, 44, 55};

    // 1. Reference: non-speculative sequential decode_step.
    auto ref_state = runner->create_prefix_state(256);
    runner->prefill(prompt, ref_state, 0);
    std::int32_t first_tok = spec_argmax(runner->verify_logits_row(static_cast<std::uint32_t>(prompt.size() - 1)));

    std::vector<std::int32_t> ref_tokens;
    {
        std::int32_t cur = first_tok;
        std::uint32_t pos = static_cast<std::uint32_t>(prompt.size());
        for (std::uint32_t i = 0; i < kGenLen; ++i) {
            const auto cands = runner->decode_step(cur, pos, ref_state, 1);
            REQUIRE(!cands.empty());
            const std::int32_t nxt = static_cast<std::int32_t>(cands[0].token_id);
            ref_tokens.push_back(nxt);
            cur = nxt;
            ++pos;
        }
    }

    // 2. Unmatched prompt: K=0 fallback pays zero verify/rollback overhead and matches exactly.
    {
        auto spec_state = runner->create_prefix_state(256);
        runner->prefill(prompt, spec_state, 0);

        SuffixDrafterConfig dcfg;
        dcfg.min_n = 2;
        dcfg.max_n = 5;
        dcfg.max_k = 4;
        Qwen35SuffixSpeculator spec(*runner, spec_state, dcfg);
        CHECK(spec.drafter_memory_bytes() < 8ULL * 1024ULL * 1024ULL);

        spec.reset(prompt, first_tok);
        std::vector<std::int32_t> spec_tokens;
        while (spec_tokens.size() < kGenLen) {
            const auto r = spec.step(static_cast<std::uint32_t>(kGenLen - spec_tokens.size()));
            spec_tokens.insert(spec_tokens.end(), r.emitted.begin(), r.emitted.end());
        }
        CHECK(spec_tokens == ref_tokens);
        CHECK(spec.stats().fallback_rounds == kGenLen);
        CHECK(spec.stats().verify_rounds == 0);
        CHECK(spec.stats().rollbacks == 0);
    }

    // 3. Repeated/matched pattern: exercises M=K+1 verify, no-admit ring, and ReplaySSM rollback.
    {
        // Build a synthetic prompt containing a slightly edited copy of the
        // first few tokens so SuffixDrafter proposes real drafts (both hits
        // and rejections) during generation.
        std::vector<std::int32_t> edit_prompt = prompt;
        edit_prompt.push_back(first_tok);
        edit_prompt.push_back(ref_tokens[0]);
        edit_prompt.push_back(ref_tokens[1]);
        edit_prompt.push_back(ref_tokens[2]);
        // Corrupt the 4th continuation token so rejection + ReplaySSM rollback fires.
        edit_prompt.push_back((ref_tokens[3] + 7) % static_cast<std::int32_t>(cfg.vocab_size));
        edit_prompt.push_back((ref_tokens[4] + 13) % static_cast<std::int32_t>(cfg.vocab_size));
        // Also seed a matching pair for later in generation.
        edit_prompt.insert(edit_prompt.end(), {101, 102});
        edit_prompt.push_back(ref_tokens[5]);
        edit_prompt.push_back(ref_tokens[6]);
        edit_prompt.push_back(ref_tokens[7]);
        edit_prompt.push_back(ref_tokens[8]);

        // Reference from edit_prompt.
        auto ref2_state = runner->create_prefix_state(256);
        runner->prefill(edit_prompt, ref2_state, 0);
        const std::int32_t edit_first =
            spec_argmax(runner->verify_logits_row(static_cast<std::uint32_t>(edit_prompt.size() - 1)));

        std::vector<std::int32_t> ref2_tokens;
        {
            std::int32_t cur = edit_first;
            std::uint32_t pos = static_cast<std::uint32_t>(edit_prompt.size());
            for (std::uint32_t i = 0; i < kGenLen; ++i) {
                const auto cands = runner->decode_step(cur, pos, ref2_state, 1);
                REQUIRE(!cands.empty());
                const std::int32_t nxt = static_cast<std::int32_t>(cands[0].token_id);
                ref2_tokens.push_back(nxt);
                cur = nxt;
                ++pos;
            }
        }

        // Seed drafter with an exact prefix that ends with the real prefill
        // token `edit_first` and has a matching 2-gram earlier in the prompt
        // with 2 matching tokens followed by a mismatch (triggers rollback).
        auto spec2_state = runner->create_prefix_state(256);
        runner->prefill(edit_prompt, spec2_state, 0);

        SuffixDrafterConfig dcfg;
        dcfg.min_n = 2;
        dcfg.max_n = 5;
        dcfg.max_k = 3;
        Qwen35SuffixSpeculator spec(*runner, spec2_state, dcfg);
        spec.reset(edit_prompt, edit_first);

        std::vector<std::int32_t> spec2_tokens;
        while (spec2_tokens.size() < kGenLen) {
            const auto r = spec.step(static_cast<std::uint32_t>(kGenLen - spec2_tokens.size()));
            spec2_tokens.insert(spec2_tokens.end(), r.emitted.begin(), r.emitted.end());
        }

        CHECK(spec2_tokens == ref2_tokens);
        CHECK(spec.drafter_memory_bytes() < 8ULL * 1024ULL * 1024ULL);
        // Also verify an explicit matched-suffix round with partial acceptance + rollback:
        {
            auto spec3_state = runner->create_prefix_state(256);
            runner->prefill(edit_prompt, spec3_state, 0);
            const std::uint32_t pos = static_cast<std::uint32_t>(edit_prompt.size());
            const std::vector<std::int32_t> verify_batch = {
                edit_first,
                ref2_tokens[0],
                ref2_tokens[1],
                (ref2_tokens[2] + 5) % static_cast<std::int32_t>(cfg.vocab_size),
            };
            runner->replay_rollback().ensure_for_state(spec3_state, 4u);
            runner->replay_rollback().begin_verify(spec3_state, 4u);
            runner->forward_verify_batch(verify_batch, pos, spec3_state, /*no_admit=*/true,
                                         /*record_replay=*/true);
            const auto drafts = std::span<const std::int32_t>(verify_batch.data() + 1, 3);
            const auto outcome = verify_greedy_speculative_lazy(
                drafts, [&](std::uint32_t row) -> std::int32_t {
                    return spec_argmax(runner->verify_logits_row(row));
                });
            CHECK(outcome.accepted == 2);
            CHECK(outcome.emitted[0] == ref2_tokens[0]);
            CHECK(outcome.emitted[1] == ref2_tokens[1]);
            CHECK(outcome.bonus_token == ref2_tokens[2]);
            runner->admit_accepted_verify_experts(outcome.accepted + 1u);
            runner->rollback_replay_to(spec3_state, outcome.accepted + 1u);
            CHECK(spec3_state.current_seq_len == pos + outcome.accepted + 1u);
            CHECK(runner->replay_rollback().reserved_bytes() <= 6ULL * 1024ULL * 1024ULL);

            // Continue decoding sequentially from rolled-back ReplaySSM state:
            // must match ref2_tokens[3..] exactly!
            std::int32_t cur = outcome.bonus_token;
            for (std::uint32_t i = 3; i < kGenLen; ++i) {
                const auto cands = runner->decode_step(cur, pos + i, spec3_state, 1);
                REQUIRE(!cands.empty());
                const std::int32_t nxt = static_cast<std::int32_t>(cands[0].token_id);
                CHECK(nxt == ref2_tokens[i]);
                cur = nxt;
            }
        }
    }

    runner.reset();
    pool.unload();
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Qwen35MoeRunner verify -> rollback -> chunk_n=1 decode stays finite with fast-forgetting GDN head (#316)") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35moe_fast_forget_316.gguf"};
    // Strong negative decay (a_exp * softplus(dt_bias) ~ -40) produces tiny
    // exp_g (~1e-18) where naive inverse division (ls - k*delta)/exp_g amplifies
    // FP32 rounding error into Inf -> NaN router logits -> 0xFFFFFFFFu expert_id.
    write_synthetic_qwen35moe_gguf(tmp.path, false, false, /*ssm_a_val=*/-40.0f,
                                   /*ssm_dt_bias_val=*/1.0f);
    auto pack = m1infer::weights::WeightPack::open(tmp.path);
    auto cfg = Qwen35Config::from_weight_pack(pack);
    const std::uint64_t slot_bytes = 3ULL * kDModel * kExpertFF * 2ULL;

    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    lopts.expert_cache_capacity_bytes_override = 16ULL * slot_bytes;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

    Qwen35MoeRunnerOptions ropts;
    ropts.no_shader_cache = true;
    ropts.max_chunk_tokens = 64;
    ropts.deferred_miss_decode = false;
    ropts.pipeline_expert_io = false;
    auto runner = std::make_unique<Qwen35MoeRunner>(pool, cfg, &ledger, ropts);

    auto state = runner->create_prefix_state(128);
    const std::vector<std::int32_t> prompt = {1, 2, 3, 4, 5, 6};
    runner->prefill(prompt, state, 0);
    const std::uint32_t pos = static_cast<std::uint32_t>(prompt.size());
    const std::vector<std::int32_t> verify_batch = {7, 8, 9, 10};

    runner->replay_rollback().ensure_for_state(state, 4u);
    runner->replay_rollback().begin_verify(state, 4u);
    runner->forward_verify_batch(verify_batch, pos, state, /*no_admit=*/true,
                                 /*record_replay=*/true);
    // Roll back 3 rejected draft tokens (t = 3, 2, 1).
    runner->rollback_replay_to(state, /*accepted_tokens=*/1u);
    CHECK(state.current_seq_len == pos + 1u);

    // Every SSM state value must remain finite after rollback.
    for (std::size_t i = 0; i < state.ssm_states.size(); ++i) {
        const float* ssm = state.ssm_states[i].ssm_ptr();
        const std::size_t n = state.ssm_states[i].ssm_bytes() / sizeof(float);
        bool all_finite = true;
        for (std::size_t j = 0; j < n; ++j) {
            if (!std::isfinite(ssm[j])) {
                all_finite = false;
                break;
            }
        }
        CHECK(all_finite);
    }

    // Subsequent chunk_n = 1 decode step must succeed without throwing
    // "expert extent not found (... expert_id=4294967295 ...)".
    const auto cands = runner->decode_step(11, pos + 1u, state, /*top_k=*/1);
    REQUIRE(!cands.empty());
    CHECK(cands[0].token_id < cfg.vocab_size);
    CHECK(std::isfinite(cands[0].logit));

    runner.reset();
    pool.unload();
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Qwen35MoeRunner HiddenStateTap captures exact layer outputs with zero unset overhead (#321)") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35moe_tap_321.gguf"};
    write_synthetic_qwen35moe_gguf(tmp.path, /*mixed_expert_types=*/false, /*near_tied_router=*/false);
    auto pack = m1infer::weights::WeightPack::open(tmp.path);
    auto cfg = Qwen35Config::from_weight_pack(pack);
    const std::uint64_t slot_bytes = 3ULL * kDModel * kExpertFF * 2ULL;

    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    lopts.expert_cache_capacity_bytes_override = 16ULL * slot_bytes;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

    Qwen35MoeRunnerOptions ropts;
    ropts.no_shader_cache = true;
    ropts.max_chunk_tokens = 64;
    ropts.deferred_miss_decode = false;
    ropts.pipeline_expert_io = false;
    auto runner = std::make_unique<Qwen35MoeRunner>(pool, cfg, &ledger, ropts);

    const std::vector<std::int32_t> prompt = {11, 22, 33, 44, 55, 66};
    const std::vector<std::int32_t> batch = {77, 88, 99, 101};
    const std::vector<std::uint32_t> target_layers = {0u, 1u};
    constexpr std::uint32_t kMaxTapTokens = 4u;

    // 1. Baseline (tap unset): warm up lazy WY scratch first, then record logits and dispatch counts.
    CHECK(runner->hidden_state_tap() == nullptr);
    auto state_unset = runner->create_prefix_state(256);
    runner->prefill(prompt, state_unset, 0);
    // Warm up the expert cache on the verify batch so baseline and detach runs
    // compare identical warm-cache dispatch counts.
    {
        auto state_warm = runner->create_prefix_state(256);
        runner->prefill(prompt, state_warm, 0);
        runner->forward_verify_batch(batch, static_cast<std::uint32_t>(prompt.size()), state_warm);
    }
    const std::uint64_t ledger_unset = ledger.reserved_bytes();
    std::vector<float> unset_verify_logits;
    m1infer::metal::set_dispatch_counting(true);
    m1infer::metal::reset_dispatch_counts();
    runner->forward_verify_batch(batch, static_cast<std::uint32_t>(prompt.size()), state_unset);
    const auto unset_counts = m1infer::metal::dispatch_counts();
    m1infer::metal::set_dispatch_counting(false);
    for (std::uint32_t r = 0; r < batch.size(); ++r) {
        const auto logits = runner->verify_logits_row(r);
        unset_verify_logits.insert(unset_verify_logits.end(), logits.begin(), logits.end());
    }
    CHECK(ledger.reserved_bytes() == ledger_unset);

    // 2. Ledger-tracked allocate() + prefill tail capture (prompt len 6 > kMaxTapTokens 4).
    HiddenStateTap tap;
    tap.allocate(&ledger, target_layers, kMaxTapTokens, cfg.d_model);
    CHECK(tap.configured());
    CHECK(tap.num_taps() == 2u);
    CHECK(tap.max_tokens() == kMaxTapTokens);
    CHECK(tap.d_model() == cfg.d_model);
    CHECK(tap.total_bytes() == 2u * kMaxTapTokens * cfg.d_model * sizeof(std::uint16_t));
    CHECK(tap.reserved_bytes() >= tap.total_bytes());
    CHECK(tap.tap_index(0u) == 0);
    CHECK(tap.tap_index(1u) == 1);
    CHECK(tap.tap_index(2u) == -1);
    CHECK(ledger.reserved_bytes() == ledger_unset + tap.reserved_bytes());

    runner->set_hidden_state_tap(&tap);
    CHECK(runner->hidden_state_tap() == &tap);

    auto state_tap = runner->create_prefix_state(256);
    runner->prefill(prompt, state_tap, 0);
    CHECK(tap.captured_tokens() == kMaxTapTokens);
    const auto l0_prefill_last = tap.row_f32(0, kMaxTapTokens - 1);
    const auto l1_prefill_last = tap.row_f32(1, kMaxTapTokens - 1);
    REQUIRE(l0_prefill_last.size() == cfg.d_model);
    REQUIRE(l1_prefill_last.size() == cfg.d_model);
    bool layers_differ = false;
    for (std::uint32_t d = 0; d < cfg.d_model; ++d) {
        CHECK(std::isfinite(l0_prefill_last[d]));
        CHECK(std::isfinite(l1_prefill_last[d]));
        if (l0_prefill_last[d] != l1_prefill_last[d]) {
            layers_differ = true;
        }
    }
    CHECK(layers_differ);

    // 3. forward_verify_batch (M=4) captures all 4 rows, matches sequential decode_step bitwise,
    // and leaves verify logits identical to baseline.
    const std::uint32_t verify_pos = static_cast<std::uint32_t>(prompt.size());
    runner->forward_verify_batch(batch, verify_pos, state_tap);
    CHECK(tap.captured_tokens() == batch.size());

    std::vector<float> tap_verify_logits;
    for (std::uint32_t r = 0; r < batch.size(); ++r) {
        const auto logits = runner->verify_logits_row(r);
        tap_verify_logits.insert(tap_verify_logits.end(), logits.begin(), logits.end());
    }
    CHECK(tap_verify_logits == unset_verify_logits);

    // Snapshot verify taps for layer 0 and layer 1 across all M=4 rows.
    std::vector<std::vector<std::uint16_t>> verify_l0(batch.size());
    std::vector<std::vector<std::uint16_t>> verify_l1(batch.size());
    for (std::uint32_t r = 0; r < batch.size(); ++r) {
        const auto s0 = tap.row_f16(0, r);
        const auto s1 = tap.row_f16(1, r);
        verify_l0[r].assign(s0.begin(), s0.end());
        verify_l1[r].assign(s1.begin(), s1.end());
    }

    // Sequential decode_step (M=1) must produce bitwise-identical taps at both layers.
    auto state_seq = runner->create_prefix_state(256);
    runner->prefill(prompt, state_seq, 0);
    for (std::uint32_t r = 0; r < batch.size(); ++r) {
        runner->decode_step(batch[r], verify_pos + r, state_seq, 1);
        CHECK(tap.captured_tokens() == 1u);
        const auto s0 = tap.row_f16(0, 0);
        const auto s1 = tap.row_f16(1, 0);
        CHECK(std::equal(s0.begin(), s0.end(), verify_l0[r].begin(), verify_l0[r].end()));
        CHECK(std::equal(s1.begin(), s1.end(), verify_l1[r].begin(), verify_l1[r].end()));
    }

    // 4. Caller-supplied external buffer via attach_external().
    tap.release();
    CHECK(ledger.reserved_bytes() == ledger_unset);
    m1infer::metal::ZeroCopyBuffer ext_buf(
        HiddenStateTap::required_bytes(target_layers.size(), kMaxTapTokens, cfg.d_model));
    HiddenStateTap ext_tap;
    ext_tap.attach_external(target_layers, kMaxTapTokens, cfg.d_model,
                            ext_buf.native_buffer(),
                            static_cast<std::uint16_t*>(ext_buf.contents()),
                            0, ext_buf.size());
    CHECK(ext_tap.configured());
    CHECK(ext_tap.reserved_bytes() == 0u);
    runner->set_hidden_state_tap(&ext_tap);
    auto state_ext = runner->create_prefix_state(256);
    runner->prefill(prompt, state_ext, 0);
    runner->forward_verify_batch(batch, verify_pos, state_ext);
    CHECK(ext_tap.captured_tokens() == batch.size());
    for (std::uint32_t r = 0; r < batch.size(); ++r) {
        const auto s0 = ext_tap.row_f16(0, r);
        const auto s1 = ext_tap.row_f16(1, r);
        CHECK(std::equal(s0.begin(), s0.end(), verify_l0[r].begin(), verify_l0[r].end()));
        CHECK(std::equal(s1.begin(), s1.end(), verify_l1[r].begin(), verify_l1[r].end()));
    }

    // 5. Detaching restores baseline dispatch counts exactly.
    runner->set_hidden_state_tap(nullptr);
    auto state_detach = runner->create_prefix_state(256);
    runner->prefill(prompt, state_detach, 0);
    m1infer::metal::set_dispatch_counting(true);
    m1infer::metal::reset_dispatch_counts();
    runner->forward_verify_batch(batch, verify_pos, state_detach);
    const auto detach_counts = m1infer::metal::dispatch_counts();
    m1infer::metal::set_dispatch_counting(false);
    CHECK(detach_counts.dispatches == unset_counts.dispatches);
    CHECK(detach_counts.encoders == unset_counts.encoders);
    CHECK(detach_counts.waits == unset_counts.waits);

    // 6. Deferred-miss decode path also captures taps identically.
    ropts.deferred_miss_decode = true;
    auto def_runner = std::make_unique<Qwen35MoeRunner>(pool, cfg, &ledger, ropts);
    def_runner->set_hidden_state_tap(&ext_tap);
    auto state_def = def_runner->create_prefix_state(256);
    def_runner->prefill(prompt, state_def, 0);
    for (std::uint32_t r = 0; r < batch.size(); ++r) {
        def_runner->decode_step(batch[r], verify_pos + r, state_def, 1);
        CHECK(ext_tap.captured_tokens() == 1u);
        const auto s0 = ext_tap.row_f16(0, 0);
        const auto s1 = ext_tap.row_f16(1, 0);
        CHECK(std::equal(s0.begin(), s0.end(), verify_l0[r].begin(), verify_l0[r].end()));
        CHECK(std::equal(s1.begin(), s1.end(), verify_l1[r].begin(), verify_l1[r].end()));
    }

    def_runner.reset();
    runner.reset();
    pool.unload();
    CHECK(ledger.reserved_bytes() == 0);
}

namespace {

// Quantizes FP32 values to Q8_0 blocks (34 bytes per 32 elements: fp16 scale + 32 int8)
// and also returns the dequantized FP16 values so fused Q8_0 and unfused F16 compare
// against the exact same representable weights.
std::pair<TensorSpec, TensorSpec> make_q8_0_and_f16_pair(std::string name,
                                                         std::vector<std::uint64_t> dims,
                                                         std::mt19937& rng,
                                                         float scale) {
    std::size_t n = 1;
    for (auto d : dims) n *= d;
    REQUIRE(n % 32 == 0);
    const std::size_t n_blocks = n / 32;
    std::uniform_real_distribution<float> dist(-scale, scale);

    std::vector<std::uint8_t> q8_data(n_blocks * 34);
    std::vector<std::uint8_t> f16_data(n * 2);
    auto* f16_out = reinterpret_cast<std::uint16_t*>(f16_data.data());

    for (std::size_t b = 0; b < n_blocks; ++b) {
        float vals[32];
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            vals[i] = dist(rng);
            amax = std::max(amax, std::fabs(vals[i]));
        }
        const float d = amax / 127.0f;
        const std::uint16_t d_f16 = f32_to_f16(d);
        // Decode exact fp16 scale for symmetric reference.
        const float d_exact = [d_f16]() -> float {
            const std::uint32_t s = (d_f16 >> 15) & 1u;
            const std::uint32_t e = (d_f16 >> 10) & 0x1fu;
            const std::uint32_t m = d_f16 & 0x3ffu;
            if (e == 0) return (s ? -1.0f : 1.0f) * std::ldexp(static_cast<float>(m), -24);
            if (e == 31) return 0.0f;
            return (s ? -1.0f : 1.0f) * std::ldexp(static_cast<float>(1024u + m),
                                                   static_cast<int>(e) - 25);
        }();
        std::uint8_t* blk = q8_data.data() + b * 34;
        std::memcpy(blk, &d_f16, 2);
        for (int i = 0; i < 32; ++i) {
            const int q = d_exact > 0.0f
                              ? std::clamp(static_cast<int>(std::lround(vals[i] / d_exact)), -127,
                                           127)
                              : 0;
            blk[2 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
            f16_out[b * 32 + i] = f32_to_f16(static_cast<float>(q) * d_exact);
        }
    }
    return {
        {name, dims, GgmlType::Q8_0, std::move(q8_data), 0},
        {std::move(name), std::move(dims), GgmlType::F16, std::move(f16_data), 0},
    };
}

void write_q8_vs_f16_qwen35moe_pair(const std::filesystem::path& q8_path,
                                    const std::filesystem::path& f16_path) {
    constexpr std::uint32_t n_q = 4, n_kv = 2, d_head = 128;
    constexpr std::uint32_t ssm_k = 2, ssm_v = 4, ssm_d = 128;
    constexpr std::uint32_t ssm_inner = ssm_v * ssm_d;
    constexpr std::uint32_t ssm_qkv = (2 * ssm_k + ssm_v) * ssm_d;
    constexpr std::uint32_t vocab = 256;
    std::mt19937 rng(2026);
    std::vector<TensorSpec> q8_tensors;
    std::vector<TensorSpec> f16_tensors;
    auto push_both = [&](TensorSpec t) {
        q8_tensors.push_back(t);
        f16_tensors.push_back(std::move(t));
    };
    auto push_pair = [&](std::string name, std::vector<std::uint64_t> dims, float scale) {
        auto [tq, tf] = make_q8_0_and_f16_pair(std::move(name), std::move(dims), rng, scale);
        q8_tensors.push_back(std::move(tq));
        f16_tensors.push_back(std::move(tf));
    };

    push_both(make_f16_tensor("token_embd.weight", {kDModel, vocab}, rng, 0.05f));
    push_both(make_f32_tensor("output_norm.weight", {kDModel}, 1.0f));
    push_pair("output.weight", {kDModel, vocab}, 0.05f);

    for (std::uint32_t l = 0; l < 2; ++l) {
        std::vector<TensorSpec> common;
        add_layer_common(common, rng, l, false, false);
        for (auto& t : common) push_both(std::move(t));
    }

    // blk.0 SSM (Q8_0 fused rmsnorm+linear projections)
    push_pair("blk.0.attn_qkv.weight", {kDModel, ssm_qkv}, 0.04f);
    push_pair("blk.0.attn_gate.weight", {kDModel, ssm_inner}, 0.04f);
    push_both(make_f32_tensor("blk.0.ssm_a", {ssm_v}, -0.05f));
    push_both(make_f32_tensor("blk.0.ssm_dt.bias", {ssm_v}, 0.1f));
    push_pair("blk.0.ssm_alpha.weight", {kDModel, ssm_v}, 0.08f);
    push_pair("blk.0.ssm_beta.weight", {kDModel, ssm_v}, 0.08f);
    push_both(make_f32_tensor("blk.0.ssm_conv1d.weight", {4, ssm_qkv}, 0.25f));
    push_both(make_f32_tensor("blk.0.ssm_norm.weight", {ssm_d}, 1.0f));
    push_both(make_f16_tensor("blk.0.ssm_out.weight", {ssm_inner, kDModel}, rng, 0.04f));

    // blk.1 full attention (Q8_0 fused rmsnorm+linear projections)
    push_pair("blk.1.attn_q.weight", {kDModel, n_q * d_head * 2}, 0.04f);
    push_pair("blk.1.attn_k.weight", {kDModel, n_kv * d_head}, 0.04f);
    push_pair("blk.1.attn_v.weight", {kDModel, n_kv * d_head}, 0.04f);
    push_both(make_f16_tensor("blk.1.attn_output.weight", {n_q * d_head, kDModel}, rng, 0.04f));
    push_both(make_f32_tensor("blk.1.attn_q_norm.weight", {d_head}, 1.0f));
    push_both(make_f32_tensor("blk.1.attn_k_norm.weight", {d_head}, 1.0f));

    auto write_gguf = [&](const std::filesystem::path& path, std::vector<TensorSpec>& tensors) {
        std::vector<std::uint8_t> hdr;
        append_u32(hdr, 0x46554747u);
        append_u32(hdr, 3u);
        append_u64(hdr, tensors.size());
        append_u64(hdr, 0);
        append_kv_str(hdr, "general.architecture", "qwen35moe");
        append_kv_u32(hdr, "qwen35moe.block_count", 3);
        append_kv_u32(hdr, "qwen35moe.nextn_predict_layers", 1);
        append_kv_u32(hdr, "qwen35moe.context_length", 8192);
        append_kv_u32(hdr, "qwen35moe.embedding_length", kDModel);
        append_kv_u32(hdr, "qwen35moe.expert_count", kExperts);
        append_kv_u32(hdr, "qwen35moe.expert_used_count", kTopK);
        append_kv_u32(hdr, "qwen35moe.expert_feed_forward_length", kExpertFF);
        append_kv_u32(hdr, "qwen35moe.expert_shared_feed_forward_length", kSharedFF);
        append_kv_u32(hdr, "qwen35moe.attention.head_count", n_q);
        append_kv_u32(hdr, "qwen35moe.attention.head_count_kv", n_kv);
        append_kv_u32(hdr, "qwen35moe.attention.key_length", d_head);
        append_kv_u32(hdr, "qwen35moe.attention.value_length", d_head);
        append_kv_f32(hdr, "qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f);
        append_kv_u32(hdr, "qwen35moe.full_attention_interval", 2);
        append_kv_f32(hdr, "qwen35moe.rope.freq_base", 10000000.0f);
        append_kv_u32(hdr, "qwen35moe.rope.dimension_count", 64);
        append_kv_u32(hdr, "qwen35moe.ssm.conv_kernel", 4);
        append_kv_u32(hdr, "qwen35moe.ssm.state_size", ssm_d);
        append_kv_u32(hdr, "qwen35moe.ssm.group_count", ssm_k);
        append_kv_u32(hdr, "qwen35moe.ssm.time_step_rank", ssm_v);
        append_kv_u32(hdr, "tokenizer.ggml.eos_token_id", 255);
        const std::uint64_t kv_count = 22;
        std::memcpy(hdr.data() + 16, &kv_count, 8);

        std::uint64_t cur_off = 0;
        for (auto& t : tensors) {
            cur_off = (cur_off + 31ULL) & ~31ULL;
            t.offset = cur_off;
            cur_off += t.data.size();
            append_str(hdr, t.name);
            append_u32(hdr, static_cast<std::uint32_t>(t.dims.size()));
            for (auto d : t.dims) append_u64(hdr, d);
            append_u32(hdr, static_cast<std::uint32_t>(t.type));
            append_u64(hdr, t.offset);
        }
        while (hdr.size() % 32 != 0) hdr.push_back(0);
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(hdr.data()),
                  static_cast<std::streamsize>(hdr.size()));
        std::vector<std::uint8_t> payload(cur_off, 0);
        for (const auto& t : tensors) {
            std::memcpy(payload.data() + t.offset, t.data.data(), t.data.size());
        }
        out.write(reinterpret_cast<const char*>(payload.data()),
                  static_cast<std::streamsize>(payload.size()));
    };

    write_gguf(q8_path, q8_tensors);
    write_gguf(f16_path, f16_tensors);
}

} // namespace

TEST_CASE("Qwen35MoeRunner fused RMSNorm linear parity and dispatch reduction across M=1,4,8 (#353)") {
    TempFile q8_tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35moe_rmsnorm_q8.gguf"};
    TempFile f16_tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35moe_rmsnorm_f16.gguf"};
    write_q8_vs_f16_qwen35moe_pair(q8_tmp.path, f16_tmp.path);

    auto q8_pack = m1infer::weights::WeightPack::open(q8_tmp.path);
    auto f16_pack = m1infer::weights::WeightPack::open(f16_tmp.path);
    auto q8_cfg = Qwen35Config::from_weight_pack(q8_pack);
    auto f16_cfg = Qwen35Config::from_weight_pack(f16_pack);
    const std::uint64_t slot_bytes = 3ULL * kDModel * kExpertFF * 2ULL;

    MemoryLedger q8_ledger(13.5), f16_ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    lopts.expert_cache_capacity_bytes_override = 32ULL * slot_bytes;
    auto q8_pool = ExpertStreamedModelPool::load(q8_pack, q8_ledger, lopts);
    auto f16_pool = ExpertStreamedModelPool::load(f16_pack, f16_ledger, lopts);

    Qwen35MoeRunnerOptions ropts;
    ropts.no_shader_cache = true;
    ropts.max_chunk_tokens = 64;
    ropts.pipeline_expert_io = false;
    auto q8_runner = std::make_unique<Qwen35MoeRunner>(q8_pool, q8_cfg, &q8_ledger, ropts);
    auto f16_runner = std::make_unique<Qwen35MoeRunner>(f16_pool, f16_cfg, &f16_ledger, ropts);

    const std::vector<std::int32_t> prompt = {5, 13, 29, 41, 53};
    const std::vector<std::int32_t> batch = {7, 19, 31, 47, 61, 73, 89, 97};
    const std::uint32_t start_pos = static_cast<std::uint32_t>(prompt.size());

    for (std::uint32_t m : {1u, 4u, 8u}) {
        CAPTURE(m);
        auto st_q8 = q8_runner->create_prefix_state(256);
        auto st_f16 = f16_runner->create_prefix_state(256);
        q8_runner->prefill(prompt, st_q8, 0);
        f16_runner->prefill(prompt, st_f16, 0);

        m1infer::metal::set_dispatch_counting(true);
        m1infer::metal::reset_dispatch_counts();
        q8_runner->forward_verify_batch(std::span<const std::int32_t>(batch.data(), m),
                                        start_pos, st_q8);
        const auto q8_counts = m1infer::metal::dispatch_counts();
        m1infer::metal::reset_dispatch_counts();
        f16_runner->forward_verify_batch(std::span<const std::int32_t>(batch.data(), m),
                                         start_pos, st_f16);
        const auto f16_counts = m1infer::metal::dispatch_counts();
        m1infer::metal::set_dispatch_counting(false);

        // Fused RMSNorm+linear eliminates standalone rmsnorm dispatches across layers.
        CHECK(q8_counts.dispatches < f16_counts.dispatches);

        for (std::uint32_t r = 0; r < m; ++r) {
            const auto got_span = q8_runner->verify_logits_row(r);
            const auto want_span = f16_runner->verify_logits_row(r);
            const std::vector<float> got(got_span.begin(), got_span.end());
            const std::vector<float> want(want_span.begin(), want_span.end());
            CHECK(cosine(got, want) >= 0.9999);
            CHECK(m1infer::test::argmax_of(got) == m1infer::test::argmax_of(want));
        }
    }

    q8_runner.reset();
    f16_runner.reset();
    q8_pool.unload();
    f16_pool.unload();
    CHECK(q8_ledger.reserved_bytes() == 0);
    CHECK(f16_ledger.reserved_bytes() == 0);
}

// #359: the shared adaptive Mode-A policy (plan_adaptive_mode_a) wired into
// the Qwen3.6 runner. Synthetic geometry is N=8 experts, top_k=2, so the
// policy threshold is T=6: T=4 stays Mode-B (misses admitted to the Expert
// Cache), while T=16/64/128/256 take Mode-A (ring-only, cache untouched).
// Mode-A engagement is observed through Expert Cache residency, the same
// seam the Mode-A/B parity test above uses. Elastic and fixed-ring staging
// must produce identical logits, return every borrowed slot at each chunk
// boundary (the abort seam: a caller that stops between prefill chunks
// observes zero borrowed slots), and leak no Memory Ledger bytes.
TEST_CASE("Qwen35MoeRunner adaptive Mode-A (#359): elastic parity and slot return across T") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35moe_adaptive.gguf"};
    write_synthetic_qwen35moe_gguf(tmp.path);
    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    const auto cfg = Qwen35Config::from_weight_pack(pack);
    REQUIRE(cfg.n_experts == kExperts);
    REQUIRE(cfg.top_k_experts == kTopK);
    // The synthetic threshold the residency expectations below rely on.
    REQUIRE(plan_adaptive_mode_a(4u, cfg.n_experts, cfg.top_k_experts, cfg.n_experts)
                .use_mode_a == false);
    REQUIRE(plan_adaptive_mode_a(16u, cfg.n_experts, cfg.top_k_experts, cfg.n_experts)
                .use_mode_a);

    const std::uint64_t slot_bytes = 3ULL * kDModel * kExpertFF * 2ULL;

    struct RunResult {
        std::vector<float> logits;
        std::uint32_t borrowed_after = 0;
        std::uint32_t resident_after = 0;
    };
    auto run_once = [&](bool elastic, std::uint32_t n_tokens, std::uint32_t max_chunk) {
        CAPTURE(elastic);
        CAPTURE(n_tokens);
        CAPTURE(max_chunk);
        MemoryLedger ledger(13.5);
        ExpertStreamedLoadOptions lopts;
        lopts.elastic_staging = elastic;
        // Elastic double-buffered Mode-A borrows up to 2 * 8 slots; keep the
        // cache deep enough that borrowing never thins the ring.
        lopts.expert_cache_capacity_bytes_override = elastic ? 32ULL * slot_bytes
                                                             : 16ULL * slot_bytes;
        auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
        REQUIRE(pool.is_loaded());
        CHECK(pool.elastic_staging() == elastic);
        Qwen35MoeRunnerOptions ropts;
        ropts.max_chunk_tokens = max_chunk;
        ropts.no_shader_cache = true;
        auto runner = std::make_unique<Qwen35MoeRunner>(pool, cfg, &ledger, ropts);

        std::vector<std::int32_t> tokens(n_tokens);
        for (std::uint32_t i = 0; i < n_tokens; ++i) {
            tokens[i] = static_cast<std::int32_t>(10 + (i * 7) % 200);
        }
        auto state = runner->create_prefix_state(4096);
        RunResult result;
        result.logits = runner->eval_logits_f32(tokens, state, 0);
        result.borrowed_after = pool.expert_cache().borrowed_slot_count();
        result.resident_after = pool.expert_cache().resident_count();

        // Determinism on the same runner/pool: a fresh state reproduces the
        // logits bitwise and still returns every borrowed slot.
        auto state2 = runner->create_prefix_state(4096);
        const auto logits2 = runner->eval_logits_f32(tokens, state2, 0);
        CHECK(logits2 == result.logits);
        CHECK(pool.expert_cache().borrowed_slot_count() == 0u);

        runner.reset();
        pool.unload();
        CHECK(ledger.reserved_bytes() == 0);
        return result;
    };

    for (std::uint32_t t : {4u, 16u, 64u, 128u, 256u}) {
        const RunResult ref = run_once(/*elastic=*/false, t, t);
        const RunResult got = run_once(/*elastic=*/true, t, t);
        CHECK(got.borrowed_after == 0u);
        CHECK(cosine(got.logits, ref.logits) >= 0.9999);
        CHECK(m1infer::test::argmax_of(got.logits) == m1infer::test::argmax_of(ref.logits));
        if (t >= 16u) {
            // Mode-A: ring-only streaming admits nothing to the Expert Cache.
            CHECK(ref.resident_after == 0u);
            CHECK(got.resident_after == 0u);
        } else {
            // Mode-B below the adaptive threshold admits misses.
            CHECK(got.resident_after > 0u);
        }
    }

    // Chunk-boundary abort seam (elastic): prefill in separate 16-token
    // calls, stop after the second chunk, and observe zero borrowed slots
    // with the runner still usable afterwards.
    {
        MemoryLedger ledger(13.5);
        ExpertStreamedLoadOptions lopts;
        lopts.elastic_staging = true;
        lopts.expert_cache_capacity_bytes_override = 32ULL * slot_bytes;
        auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
        REQUIRE(pool.is_loaded());
        Qwen35MoeRunnerOptions ropts;
        ropts.max_chunk_tokens = 16;
        ropts.no_shader_cache = true;
        auto runner = std::make_unique<Qwen35MoeRunner>(pool, cfg, &ledger, ropts);
        std::vector<std::int32_t> tokens(64);
        for (std::uint32_t i = 0; i < tokens.size(); ++i) {
            tokens[i] = static_cast<std::int32_t>(10 + (i * 7) % 200);
        }
        auto state = runner->create_prefix_state(4096);
        runner->prefill(std::span<const std::int32_t>(tokens.data(), 16), state, 0);
        CHECK(pool.expert_cache().borrowed_slot_count() == 0u);
        // Simulated abort: the remaining chunks are simply never issued.
        runner->prefill(std::span<const std::int32_t>(tokens.data() + 16, 16), state, 16);
        CHECK(pool.expert_cache().borrowed_slot_count() == 0u);
        CHECK(pool.expert_cache().resident_count() == 0u); // Mode-A chunks
        runner.reset();
        pool.unload();
        CHECK(ledger.reserved_bytes() == 0);
    }

    // Chunk invariance under the adaptive policy (elastic, hybrid bound):
    // 16-token chunks vs one 64-token chunk, same greedy top-1.
    {
        const RunResult single = run_once(/*elastic=*/true, 64u, 64u);
        const RunResult chunked = run_once(/*elastic=*/true, 64u, 16u);
        const double cos = cosine(chunked.logits, single.logits);
        INFO("adaptive chunk 16 vs 64: cosine=" << cos);
        CHECK(1.0 - cos <= m1infer::test::kHybridMoeChunkInvarianceCosineTolerance);
        CHECK(m1infer::test::argmax_of(chunked.logits) ==
              m1infer::test::argmax_of(single.logits));
        CHECK(chunked.borrowed_after == 0u);
    }
}

TEST_CASE("Qwen35MoeRunner Mode-B IQ4_XS background SoA repack parity vs synchronous AoS (#361)") {
    // #361: on Qwen3.6-35B-A3B (IQ4_XS experts), Mode-B on-admission SoA
    // repacking runs on background I/O workers via the submit-time
    // completion callback. The background-repacked (SoA) path must produce
    // cosine >= 0.9999 logits parity and exact greedy top-1 against the
    // synchronous AoS path (soa repack disabled) on the same synthetic
    // IQ4_XS weights, both on the admitting (cold-cache) Mode-B turn and on
    // a warm turn that re-reads the repacked slots. Runner destruction
    // must drain callbacks and leak zero Memory Ledger bytes.
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35moe_iq4xs_361.gguf"};
    write_synthetic_qwen35moe_gguf(tmp.path, false, false, -0.05f, 0.1f,
                                   /*iq4_xs_experts=*/true);
    auto pack = m1infer::weights::WeightPack::open(tmp.path);
    auto cfg = Qwen35Config::from_weight_pack(pack);

    // IQ4_XS payload per expert: gate+up+down, 256 rows of one 136B block.
    const std::uint64_t slot_bytes = 3ULL * 256ULL * 136ULL;

    auto make_pool_and_runner = [&](MemoryLedger& ledger, bool soa_enabled, auto& pool_out,
                                    auto& runner_out) {
        ExpertStreamedLoadOptions lopts;
        lopts.enable_soa_repack = soa_enabled;
        lopts.expert_cache_capacity_bytes_override = 32ULL * slot_bytes;
        pool_out = ExpertStreamedModelPool::load(pack, ledger, lopts);
        Qwen35MoeRunnerOptions ropts;
        ropts.no_shader_cache = true;
        // Synthetic geometry (N=8, top_k=2) enters adaptive Mode-A at T=6 (#359);
        // cap chunks at 4 tokens so this test stays on Mode-B cold-admission path.
        ropts.max_chunk_tokens = 4;
        runner_out = std::make_unique<Qwen35MoeRunner>(pool_out, cfg, &ledger, ropts);
    };

    MemoryLedger soa_ledger(13.5), aos_ledger(13.5);
    ExpertStreamedModelPool soa_pool, aos_pool;
    std::unique_ptr<Qwen35MoeRunner> soa_runner, aos_runner;
    make_pool_and_runner(soa_ledger, true, soa_pool, soa_runner);
    make_pool_and_runner(aos_ledger, false, aos_pool, aos_runner);
    REQUIRE(soa_pool.is_loaded());
    REQUIRE(aos_pool.is_loaded());
    CHECK(soa_pool.soa_repack_enabled());
    CHECK_FALSE(aos_pool.soa_repack_enabled());
    CHECK(soa_pool.layer_uses_iq4_xs(0));
    CHECK(soa_pool.slot_stride_bytes() == slot_bytes);

    // 16 tokens < kModeBMaxTokens: Mode-B prefill with cold-cache misses
    // admitted (and background-repacked) on the SoA pool.
    const std::vector<std::int32_t> tokens = {3, 17, 29, 41, 53, 67, 71, 83,
                                              97, 103, 113, 127, 131, 149, 157, 163};
    auto soa_state = soa_runner->create_prefix_state(1024);
    auto aos_state = aos_runner->create_prefix_state(1024);
    const auto soa_logits = soa_runner->eval_logits_f32(tokens, soa_state, 0);
    const auto aos_logits = aos_runner->eval_logits_f32(tokens, aos_state, 0);
    CHECK(soa_pool.expert_cache().stats().inserts > 0); // miss wave exercised
    CHECK(aos_pool.expert_cache().stats().inserts > 0);
    CHECK(cosine(soa_logits, aos_logits) >= 0.9999);
    CHECK(m1infer::test::argmax_of(soa_logits) == m1infer::test::argmax_of(aos_logits));

    // Warm turn: fresh state, experts now resident (SoA slots on the SoA
    // pool). Same parity must hold when reading the repacked slots.
    auto soa_state2 = soa_runner->create_prefix_state(1024);
    auto aos_state2 = aos_runner->create_prefix_state(1024);
    const auto soa_logits2 = soa_runner->eval_logits_f32(tokens, soa_state2, 0);
    const auto aos_logits2 = aos_runner->eval_logits_f32(tokens, aos_state2, 0);
    CHECK(cosine(soa_logits2, aos_logits2) >= 0.9999);
    CHECK(m1infer::test::argmax_of(soa_logits2) == m1infer::test::argmax_of(aos_logits2));

    // Decode steps on both paths agree on greedy top-1.
    auto soa_state3 = soa_runner->create_prefix_state(1024);
    auto aos_state3 = aos_runner->create_prefix_state(1024);
    soa_runner->prefill(tokens, soa_state3, 0);
    aos_runner->prefill(tokens, aos_state3, 0);
    std::int32_t soa_next = -1, aos_next = -1;
    for (std::uint32_t i = 0; i < 4; ++i) {
        const auto soa_cands = soa_runner->decode_step(200, 16u + i, soa_state3);
        const auto aos_cands = aos_runner->decode_step(200, 16u + i, aos_state3);
        soa_next = static_cast<std::int32_t>(soa_cands[0].token_id);
        aos_next = static_cast<std::int32_t>(aos_cands[0].token_id);
        CHECK(soa_next == aos_next);
    }

    soa_runner.reset();
    aos_runner.reset();
    soa_pool.unload();
    aos_pool.unload();
    CHECK(soa_ledger.reserved_bytes() == 0);
    CHECK(aos_ledger.reserved_bytes() == 0);
}

TEST_CASE("Qwen35MoeRunner Mode-A IQ4_XS async staging SoA repack parity, abort drain, and zero ledger overhead (#366)") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35moe_iq4xs_366.gguf"};
    write_synthetic_qwen35moe_gguf(tmp.path, false, false, -0.05f, 0.1f,
                                   /*iq4_xs_experts=*/true);
    auto pack = m1infer::weights::WeightPack::open(tmp.path);
    auto cfg = Qwen35Config::from_weight_pack(pack);
    const std::uint64_t slot_bytes = 3ULL * 256ULL * 136ULL;

    auto make_pool_and_runner = [&](MemoryLedger& ledger, bool soa_enabled,
                                    ExpertStreamedModelPool& pool_out,
                                    std::unique_ptr<Qwen35MoeRunner>& runner_out) {
        ExpertStreamedLoadOptions lopts;
        lopts.enable_soa_repack = soa_enabled;
        // Force most experts through the Mode-A Prefill Staging Ring (pool_id=1).
        lopts.expert_cache_capacity_bytes_override = 2ULL * slot_bytes;
        pool_out = ExpertStreamedModelPool::load(pack, ledger, lopts);
        Qwen35MoeRunnerOptions ropts;
        ropts.no_shader_cache = true;
        ropts.max_chunk_tokens = 16; // N=8, top_k=2 -> Mode-A activates at T=6 (#359)
        runner_out = std::make_unique<Qwen35MoeRunner>(pool_out, cfg, &ledger, ropts);
    };

    // 16 tokens >= 6: Mode-A cross-layer prefetch streams IQ4_XS experts into
    // the Prefill Staging Ring, repacks them asynchronously to SoA on I/O
    // workers, and dispatches gather-GEMM with staging_is_soa=true.
    const std::vector<std::int32_t> tokens = {3, 17, 29, 41, 53, 67, 71, 83,
                                              97, 103, 113, 127, 131, 149, 157, 163};

    std::vector<float> soa_logits, aos_logits;
    std::uint64_t soa_reserved = 0, aos_reserved = 0;
    {
        MemoryLedger soa_ledger(13.5), aos_ledger(13.5);
        ExpertStreamedModelPool soa_pool, aos_pool;
        std::unique_ptr<Qwen35MoeRunner> soa_runner, aos_runner;
        make_pool_and_runner(soa_ledger, true, soa_pool, soa_runner);
        make_pool_and_runner(aos_ledger, false, aos_pool, aos_runner);

        CHECK(soa_pool.soa_repack_enabled());
        CHECK_FALSE(aos_pool.soa_repack_enabled());
        CHECK(soa_pool.layer_uses_iq4_xs(0));
        CHECK(soa_pool.slot_stride_bytes() == slot_bytes);
        CHECK(soa_pool.slot_stride_bytes() == aos_pool.slot_stride_bytes());
        soa_reserved = soa_ledger.reserved_bytes();
        aos_reserved = aos_ledger.reserved_bytes();
        CHECK(soa_reserved == aos_reserved); // zero additional Memory Ledger bytes

        auto soa_state = soa_runner->create_prefix_state(1024);
        auto aos_state = aos_runner->create_prefix_state(1024);
        soa_logits = soa_runner->eval_logits_f32(tokens, soa_state, 0);
        aos_logits = aos_runner->eval_logits_f32(tokens, aos_state, 0);
        CHECK(cosine(soa_logits, aos_logits) >= 0.9999);
        CHECK(m1infer::test::argmax_of(soa_logits) == m1infer::test::argmax_of(aos_logits));

        // Mid-prefill abort followed by runner/pool teardown (POST /unload):
        // background Mode-A prefetch/repack jobs must drain cleanly.
        {
            Qwen35PrefixPool prefix_pool(cfg, soa_ledger, 64u);
            auto abort_state = soa_runner->create_prefix_state(1024);
            std::atomic<int> poll_count{0};
            WarmPrefillOptions wopts;
            wopts.should_abort = [&poll_count]() { return poll_count.fetch_add(1) >= 1; };
            const auto res =
                soa_runner->prefill_warm(tokens, prefix_pool, abort_state, wopts);
            (void)res;
        }

        soa_runner.reset();
        aos_runner.reset();
        soa_pool.unload();
        aos_pool.unload();
        CHECK(soa_ledger.reserved_bytes() == 0);
        CHECK(aos_ledger.reserved_bytes() == 0);
    }
}

TEST_CASE("Qwen35MoeRunner Mode-B split-wave overlap across T=9,16,32,48 on IQ4_XS 256x8 (#363)") {
    // Qwen3.6-35B-A3B routing geometry (N=256 experts, top_k=8) puts the
    // adaptive Mode-A cutoff at T=51 (#359), so T=9, 16, 32, and 48 all run
    // as medium Mode-B turns with IQ4_XS experts and background SoA repack.
    constexpr std::uint32_t kBigExperts = 256;
    constexpr std::uint32_t kBigTopK = 8;
    const std::uint64_t slot_bytes = 3ULL * 256ULL * 136ULL; // IQ4_XS gate+up+down

    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35moe_splitwave_363.gguf"};
    write_synthetic_qwen35moe_gguf(tmp.path, false, false, -0.05f, 0.1f,
                                   /*iq4_xs_experts=*/true, kBigExperts, kBigTopK);
    auto pack = m1infer::weights::WeightPack::open(tmp.path);
    auto cfg = Qwen35Config::from_weight_pack(pack);
    REQUIRE(cfg.n_experts == kBigExperts);
    REQUIRE(cfg.top_k_experts == kBigTopK);
    for (std::uint32_t t : {9u, 16u, 32u, 48u}) {
        REQUIRE_FALSE(plan_adaptive_mode_a(t, kBigExperts, kBigTopK, kBigExperts).use_mode_a);
    }

    auto make_tokens = [](std::uint32_t n, std::uint32_t offset = 0) {
        std::vector<std::int32_t> tokens(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            tokens[i] = static_cast<std::int32_t>(5 + ((i + offset) * 13) % 240);
        }
        return tokens;
    };

    for (std::uint32_t t : {9u, 16u, 32u, 48u}) {
        CAPTURE(t);
        MemoryLedger soa_ledger(13.5), ref_ledger(13.5);
        ExpertStreamedLoadOptions soa_lopts, ref_lopts;
        soa_lopts.enable_soa_repack = true;
        ref_lopts.enable_soa_repack = false;
        // Full capacity for all 2 * 256 experts so admitted experts stay
        // resident for mixed hit/miss and all-hit follow-up turns.
        soa_lopts.expert_cache_capacity_bytes_override = 640ULL * slot_bytes;
        ref_lopts.expert_cache_capacity_bytes_override = 640ULL * slot_bytes;
        auto soa_pool = ExpertStreamedModelPool::load(pack, soa_ledger, soa_lopts);
        auto ref_pool = ExpertStreamedModelPool::load(pack, ref_ledger, ref_lopts);
        REQUIRE(soa_pool.is_loaded());
        REQUIRE(ref_pool.is_loaded());

        Qwen35MoeRunnerOptions ropts;
        ropts.no_shader_cache = true;
        ropts.max_chunk_tokens = 64;
        auto soa_runner = std::make_unique<Qwen35MoeRunner>(soa_pool, cfg, &soa_ledger, ropts);
        auto ref_runner = std::make_unique<Qwen35MoeRunner>(ref_pool, cfg, &ref_ledger, ropts);

        // 1. All-miss cold turn: Wave 1 runs shared expert while Wave 2 loads
        //    and repacks misses; zero split-wave dispatches (no cached hits).
        const auto cold_tokens = make_tokens(t, 0);
        auto soa_st_cold = soa_runner->create_prefix_state(1024);
        auto ref_st_cold = ref_runner->create_prefix_state(1024);
        const auto soa_cold = soa_runner->eval_logits_f32(cold_tokens, soa_st_cold, 0);
        const auto ref_cold = ref_runner->eval_logits_f32(cold_tokens, ref_st_cold, 0);
        CHECK(soa_runner->snapshot().mode_b_split_wave_dispatches == 0u);
        CHECK(soa_pool.expert_cache().stats().inserts > 0u);
        CHECK(cosine(soa_cold, ref_cold) >= 0.9999);
        CHECK(m1infer::test::argmax_of(soa_cold) == m1infer::test::argmax_of(ref_cold));

        // 2. All-hit warm turn on the same tokens: warm-hit collapse, zero
        //    split-wave dispatches, zero new inserts.
        const std::uint64_t inserts_before_warm = soa_pool.expert_cache().stats().inserts;
        auto soa_st_warm = soa_runner->create_prefix_state(1024);
        auto ref_st_warm = ref_runner->create_prefix_state(1024);
        const auto soa_warm = soa_runner->eval_logits_f32(cold_tokens, soa_st_warm, 0);
        const auto ref_warm = ref_runner->eval_logits_f32(cold_tokens, ref_st_warm, 0);
        CHECK(soa_runner->snapshot().mode_b_split_wave_dispatches == 0u);
        CHECK(soa_pool.expert_cache().stats().inserts == inserts_before_warm);
        CHECK(cosine(soa_warm, ref_warm) >= 0.9999);
        CHECK(m1infer::test::argmax_of(soa_warm) == m1infer::test::argmax_of(ref_warm));

        // 3. Mixed hit/miss turn: different tokens so some experts hit cache
        //    and others miss. Must take the split-wave path and match AoS
        //    reference with cosine >= 0.9999 and exact greedy top-1.
        const auto mixed_tokens = make_tokens(t, 37);
        const std::uint64_t splits_before = soa_runner->snapshot().mode_b_split_wave_dispatches;
        const std::uint64_t inserts_before_mixed = soa_pool.expert_cache().stats().inserts;
        auto soa_st_mixed = soa_runner->create_prefix_state(1024);
        auto ref_st_mixed = ref_runner->create_prefix_state(1024);
        const auto soa_mixed = soa_runner->eval_logits_f32(mixed_tokens, soa_st_mixed, 0);
        const auto ref_mixed = ref_runner->eval_logits_f32(mixed_tokens, ref_st_mixed, 0);
        CHECK(soa_pool.expert_cache().stats().inserts > inserts_before_mixed);
        CHECK(soa_runner->snapshot().mode_b_split_wave_dispatches > splits_before);
        CHECK(cosine(soa_mixed, ref_mixed) >= 0.9999);
        CHECK(m1infer::test::argmax_of(soa_mixed) == m1infer::test::argmax_of(ref_mixed));

        soa_runner.reset();
        ref_runner.reset();
        soa_pool.unload();
        ref_pool.unload();
        CHECK(soa_ledger.reserved_bytes() == 0u);
        CHECK(ref_ledger.reserved_bytes() == 0u);
    }
}

TEST_CASE("Qwen35MoeRunner gates Mode-A staging SoA repack on T >= 512 (#373)") {
    const std::uint64_t slot_bytes = 3ULL * 256ULL * 136ULL; // IQ4_XS gate+up+down
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35moe_gate_373.gguf"};
    write_synthetic_qwen35moe_gguf(tmp.path, false, false, -0.05f, 0.1f,
                                   /*iq4_xs_experts=*/true);
    auto pack = m1infer::weights::WeightPack::open(tmp.path);
    auto cfg = Qwen35Config::from_weight_pack(pack);

    for (std::uint32_t chunk_t : {256u, 512u}) {
        CAPTURE(chunk_t);
        std::vector<std::int32_t> tokens(chunk_t);
        for (std::uint32_t i = 0; i < chunk_t; ++i) {
            tokens[i] = static_cast<std::int32_t>(3 + (i * 17u) % 240u);
        }

        auto run_one = [&](bool soa_enabled, std::vector<float>& logits,
                           std::uint64_t& soa_dispatches, std::uint64_t& aos_dispatches) {
            MemoryLedger ledger(13.5);
            ExpertStreamedLoadOptions lopts;
            lopts.enable_soa_repack = soa_enabled;
            lopts.expert_cache_capacity_bytes_override = 2ULL * slot_bytes;
            auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
            Qwen35MoeRunnerOptions ropts;
            ropts.no_shader_cache = true;
            ropts.max_chunk_tokens = chunk_t;
            auto runner = std::make_unique<Qwen35MoeRunner>(pool, cfg, &ledger, ropts);
            auto state = runner->create_prefix_state(chunk_t + 64u);
            logits = runner->eval_logits_f32(tokens, state, 0);
            const auto snap = runner->snapshot();
            soa_dispatches = snap.mode_a_staging_soa_dispatches;
            aos_dispatches = snap.mode_a_staging_aos_dispatches;
            runner.reset();
            pool.unload();
            CHECK(ledger.reserved_bytes() == 0u);
        };

        std::vector<float> soa_logits, ref_logits;
        std::uint64_t soa_disp = 0, aos_disp = 0;
        std::uint64_t ref_soa_disp = 0, ref_aos_disp = 0;
        run_one(true, soa_logits, soa_disp, aos_disp);
        run_one(false, ref_logits, ref_soa_disp, ref_aos_disp);

        if (chunk_t < kModeAStagingSoAMinTokens) {
            CHECK(soa_disp == 0u);
            CHECK(aos_disp > 0u);
        } else {
            CHECK(soa_disp > 0u);
            CHECK(aos_disp == 0u);
        }
        CHECK(ref_soa_disp == 0u);
        CHECK(ref_aos_disp > 0u);
        CHECK(cosine(soa_logits, ref_logits) >= 0.9999);
        CHECK(m1infer::test::argmax_of(soa_logits) == m1infer::test::argmax_of(ref_logits));
    }
}

TEST_CASE("Qwen35MoeRunner exposes ANE bundle seam and falls back identically when unattached (#437)") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35moe_ane_437.gguf"};
    write_synthetic_qwen35moe_gguf(tmp.path, /*mixed_expert_types=*/false,
                                   /*near_tied_router=*/false);
    auto pack = m1infer::weights::WeightPack::open(tmp.path);
    auto cfg = Qwen35Config::from_weight_pack(pack);
    const std::uint64_t slot_bytes = 3ULL * kDModel * kExpertFF * 2ULL;

    std::vector<std::int32_t> tokens(64);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<std::int32_t>(1 + (i * 7u) % 200u);
    }

    auto run_eval = [&](bool probe_failed_bundle) {
        MemoryLedger ledger(13.5);
        ExpertStreamedLoadOptions lopts;
        lopts.expert_cache_capacity_bytes_override = 16ULL * slot_bytes;
        auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

        Qwen35MoeRunnerOptions ropts;
        ropts.no_shader_cache = true;
        ropts.max_chunk_tokens = 64;
        auto runner = std::make_unique<Qwen35MoeRunner>(pool, cfg, &ledger, ropts);

        CHECK(runner->ane_layer_count() == 0u);
        CHECK_FALSE(runner->has_ane_layer(0u));
        CHECK(runner->ane_bundle_bytes() == 0u);
        CHECK(runner->ane_bundle_reserved_bytes() == 0u);
        CHECK(runner->ane_surface_reserved_bytes() == 0u);

        if (probe_failed_bundle) {
            const std::uint64_t reserved_before = ledger.reserved_bytes();

            AneBundleManifest empty_manifest;
            std::string err;
            CHECK_FALSE(runner->load_ane_bundle(empty_manifest, tmp.path.parent_path(), &err));
            CHECK_FALSE(err.empty());
            CHECK(runner->ane_layer_count() == 0u);
            CHECK(ledger.reserved_bytes() == reserved_before);

            AneBundleManifest missing_manifest;
            AneBundleLayerEntry entry;
            entry.layer_index = 0u;
            entry.kind = "gdn_proj";
            entry.bucket_tokens = 64u;
            entry.compiled = true;
            entry.mlmodelc_path = "nonexistent_layer0_b64.mlmodelc";
            missing_manifest.layers.push_back(entry);

            err.clear();
            CHECK_FALSE(runner->load_ane_bundle(missing_manifest, tmp.path.parent_path(), &err));
            CHECK_FALSE(err.empty());
            CHECK(runner->ane_layer_count() == 0u);
            CHECK_FALSE(runner->has_ane_layer(0u));
            CHECK(runner->ane_bundle_bytes() == 0u);
            CHECK(runner->ane_bundle_reserved_bytes() == 0u);
            CHECK(runner->ane_surface_reserved_bytes() == 0u);
            CHECK(ledger.reserved_bytes() == reserved_before);

            runner->clear_ane_layers();
        }

        auto state = runner->create_prefix_state(128);
        auto logits = runner->eval_logits_f32(tokens, state, 0);
        runner.reset();
        pool.unload();
        CHECK(ledger.reserved_bytes() == 0u);
        return logits;
    };

    const auto ref_logits = run_eval(false);
    const auto fallback_logits = run_eval(true);
    REQUIRE(ref_logits.size() == fallback_logits.size());
    CHECK(std::memcmp(ref_logits.data(), fallback_logits.data(),
                      ref_logits.size() * sizeof(float)) == 0);
}

} // namespace
