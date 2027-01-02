// qwen4exp Metal trunk + Hyper-Connection LM head parity against the CPU
// tracer oracle on a small synthetic model.
//
// The synthetic GGUF has one SSM+PLE layer and one full-attention layer. The
// Metal runner must return full-vocabulary FP32 logits whose greedy top-1
// matches the oracle and whose cosine is >= 0.999, both for a Cold Prefill and
// for a second call over the populated state. The PLE table must never be
// pinned in the dense pool.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/dflash2_speculator.hpp>
#include <m1infer/core/expert_streamed_loader.hpp>
#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/ple_table_cache.hpp>
#include <m1infer/core/qwen35moe_runner.hpp>
#include <m1infer/core/qwen4exp_metal_runner.hpp>
#include <m1infer/core/qwen4exp_runner.hpp>
#include <m1infer/metal/paged_attention.hpp>
#include <m1infer/weights/gguf.hpp>
#include <m1infer/weights/weight_pack.hpp>

#include "qwen4exp_test_model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace m1infer::core;
using namespace m1infer::weights;

// Metal-friendly geometry: real d_head (PagedAttention needs a multiple of 32)
// with a reduced d_model so the Tier-1 test stays fast.
constexpr std::uint32_t kD = 64;
constexpr std::uint32_t kHc = 4;
constexpr std::uint32_t kLowRank = 8;
constexpr std::uint32_t kHeads = 4;
constexpr std::uint32_t kVHeads = 4;
constexpr std::uint32_t kHeadDim = 32;
constexpr std::uint32_t kInner = kVHeads * kHeadDim;
constexpr std::uint32_t kQkv = (2 * 2 + kVHeads) * kHeadDim;
constexpr std::uint32_t kExperts = 4;
constexpr std::uint32_t kExpertFF = 64;
constexpr std::uint32_t kSharedFF = 64;
constexpr std::uint32_t kLayers = 2;
constexpr std::uint32_t kH = kHc * kD;
constexpr std::uint32_t kPleHeads = 4;
constexpr std::uint32_t kPleEmbd = 8;
constexpr std::uint32_t kPleDim = kPleHeads * kPleEmbd;
constexpr std::uint32_t kVocab = 12;

void write_metadata(q4test::GgufBuilder& b, std::uint32_t n_experts = kExperts,
                    std::uint32_t top_k = 2u) {
    b.write_kv_string("general.architecture", "qwen4exp");
    b.write_kv_u32("qwen4exp.block_count", kLayers);
    b.write_kv_u32("qwen4exp.embedding_length", kD);
    b.write_kv_u32("qwen4exp.attention.head_count", kHeads);
    b.write_kv_u32("qwen4exp.attention.head_count_kv", 2);
    b.write_kv_u32("qwen4exp.attention.key_length", kHeadDim);
    b.write_kv_u32("qwen4exp.full_attention_interval", 2);
    b.write_kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    b.write_kv_f32("qwen4exp.rope.freq_base", 10000.0f);
    b.write_kv_u32("qwen4exp.rope.dimension_count", 8);
    b.write_kv_i32_array("qwen4exp.rope.dimension_sections", {2, 2, 2, 2});
    b.write_kv_u32("qwen4exp.context_length", 1024);
    b.write_kv_u32("qwen4exp.ssm.conv_kernel", 4);
    b.write_kv_u32("qwen4exp.ssm.state_size", kHeadDim);
    b.write_kv_u32("qwen4exp.ssm.group_count", 2);
    b.write_kv_u32("qwen4exp.ssm.time_step_rank", kVHeads);
    b.write_kv_u32("qwen4exp.ssm.inner_size", kInner);
    b.write_kv_u32("qwen4exp.expert_count", n_experts);
    b.write_kv_u32("qwen4exp.expert_used_count", top_k);
    b.write_kv_u32("qwen4exp.expert_feed_forward_length", kExpertFF);
    b.write_kv_u32("qwen4exp.expert_shared_feed_forward_length", kSharedFF);
    b.write_kv_u32("qwen4exp.hyper_connection.count", kHc);
    b.write_kv_u32("qwen4exp.hyper_connection.low_rank", kLowRank);
    b.write_kv_u32("qwen4exp.attention.indexer.head_count", 2);
    b.write_kv_u32("qwen4exp.attention.indexer.key_length", 8);
    b.write_kv_u32("qwen4exp.attention.indexer.top_k", 8);
    b.write_kv_u32("qwen4exp.ple.ngram_size", 3);
    b.write_kv_u32("qwen4exp.ple.heads_per_ngram", 2);
    b.write_kv_u32("qwen4exp.ple.conv_kernel", 4);
    b.write_kv_u32("qwen4exp.embedding_length_per_layer_input", kPleEmbd);
    b.write_kv_u32("qwen4exp.ple.eos_token_id", 100);
    b.write_kv_u32("qwen4exp.ple.image_token_id", 101);
    b.write_kv_u32("qwen4exp.nextn_predict_layers", 0);
    b.write_kv_u32("tokenizer.ggml.eos_token_id", 9);
    b.write_kv_i32_array("qwen4exp.ple.layers", {0});
    b.write_kv_u64_array("qwen4exp.ple.head_offsets", {0, 16, 32, 48});
    b.write_kv_u64_array("qwen4exp.ple.head_vocab_sizes", {16, 16, 16, 16});
    b.write_kv_u64_array("qwen4exp.ple.layer_multipliers", {3, 5, 7});
    b.write_kv_bool_array("qwen4exp.attention.recurrent_layers", {1, 0});
    b.write_kv_i32_array("qwen4exp.attention.compress_ratios", {0, 4});
}

std::vector<q4test::SynTensor> make_model(GgmlType expert_type = GgmlType::F32,
                                          std::uint32_t n_experts = kExperts,
                                          std::uint32_t vocab = kVocab) {
    std::vector<q4test::SynTensor> ts;
    auto add = [&](std::string name, std::vector<std::uint64_t> dims) {
        ts.push_back(q4test::make_tensor(std::move(name), std::move(dims), GgmlType::F32, 0.15f));
    };
    auto add_expert = [&](std::string name, std::vector<std::uint64_t> dims) {
        if (expert_type != GgmlType::IQ4_NL) {
            ts.push_back(q4test::make_tensor(std::move(name), std::move(dims), expert_type, 0.15f));
            return;
        }
        // Valid IQ4_NL blocks: finite FP16 scale per 32-element block plus a
        // deterministic nibble pattern. (A raw byte pattern would put
        // Inf/NaN bit patterns into the scale halves.)
        q4test::SynTensor t;
        t.name = std::move(name);
        t.dims = dims;
        t.type = expert_type;
        const std::uint64_t k_row = dims[0];
        const std::uint64_t rows = dims[1];
        const std::uint64_t n_exp = dims[2];
        const std::uint64_t blocks_per_row = k_row / 32u;
        t.data.resize(static_cast<std::size_t>(n_exp * rows * blocks_per_row * 18u));
        std::uint64_t counter = 0;
        std::size_t off = 0;
        for (std::uint64_t e = 0; e < n_exp; ++e) {
            for (std::uint64_t r = 0; r < rows; ++r) {
                for (std::uint64_t b = 0; b < blocks_per_row; ++b) {
                    const __fp16 scale =
                        static_cast<__fp16>(0.012f + static_cast<float>(counter % 5u) * 0.004f);
                    std::memcpy(t.data.data() + off, &scale, sizeof(scale));
                    off += sizeof(scale);
                    for (std::uint32_t i = 0; i < 16u; ++i) {
                        t.data[off++] =
                            static_cast<std::uint8_t>((counter * 37u + i * 11u + 3u) & 0xFFu);
                    }
                    ++counter;
                }
            }
        }
        ts.push_back(std::move(t));
    };
    add("token_embd.weight", {kD, vocab});
    add("output.weight", {kD, vocab});
    add("output_hc_norm.weight", {kH});
    add("output_hc_down.weight", {kH, kLowRank});
    add("output_hc_up.weight", {kLowRank, kH});
    add("per_layer_token_embd.weight", {kPleEmbd, 80});

    for (std::uint32_t l = 0; l < kLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        for (const char* tag : {"attn", "ffn"}) {
            const std::string h = p + "hc_" + tag + "_";
            add(h + "norm.weight", {kH});
            add(h + "down_inject.weight", {kH, kLowRank + kHc});
            add(h + "up.weight", {kLowRank, kH});
        }
        add(p + "ffn_gate_inp.weight", {kD, n_experts});
        add(p + "ffn_gate_inp_shexp.weight", {kD});
        add_expert(p + "ffn_gate_exps.weight", {kD, kExpertFF, n_experts});
        add_expert(p + "ffn_up_exps.weight", {kD, kExpertFF, n_experts});
        add_expert(p + "ffn_down_exps.weight", {kExpertFF, kD, n_experts});
        add(p + "ffn_gate_shexp.weight", {kD, kSharedFF});
        add(p + "ffn_up_shexp.weight", {kD, kSharedFF});
        add(p + "ffn_down_shexp.weight", {kSharedFF, kD});

        if (l == 0) {
            add(p + "attn_qkv_gate.weight", {kD, kQkv + kInner});
            add(p + "ssm_a", {kVHeads});
            add(p + "ssm_beta_alpha.weight", {kD, 2 * kVHeads});
            add(p + "ssm_conv1d.weight", {4, kQkv});
            add(p + "ssm_dt.bias", {kVHeads});
            add(p + "ssm_norm.weight", {kHeadDim});
            add(p + "ssm_out.weight", {kInner, kD});
            add(p + "ple_key.weight", {kPleDim, kH});
            add(p + "ple_value.weight", {kPleDim, kD});
            add(p + "ple_conv1d.weight", {4, kH});
            add(p + "ple_norm_query.weight", {kH});
            add(p + "ple_norm_key.weight", {kH});
            add(p + "ple_norm_conv.weight", {kH});
        } else {
            add(p + "attn_q.weight", {kD, 2 * kHeads * kHeadDim});
            add(p + "attn_k.weight", {kD, 2 * kHeadDim});
            add(p + "attn_v.weight", {kD, 2 * kHeadDim});
            add(p + "attn_output.weight", {kHeads * kHeadDim, kD});
            add(p + "attn_q_norm.weight", {kHeadDim});
            add(p + "attn_k_norm.weight", {kHeadDim});
            add(p + "indexer.q_proj.weight", {kD, 2 * 8});
            add(p + "indexer.k_proj.weight", {kD, 8});
            add(p + "indexer.q_norm.weight", {8});
            add(p + "indexer.k_norm.weight", {8});
        }
    }
    return ts;
}

struct ModelFile {
    std::filesystem::path path;
    ~ModelFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

ModelFile write_model(const std::string& stem, const std::vector<q4test::SynTensor>& tensors,
                      std::uint32_t n_experts = kExperts, std::uint32_t top_k = 2u) {
    ModelFile out;
    out.path = std::filesystem::temp_directory_path() / (stem + ".gguf");
    q4test::GgufBuilder meta;
    write_metadata(meta, n_experts, top_k);

    q4test::GgufBuilder b;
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

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0, na = 0, nb = 0;
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

std::size_t argmax(const std::vector<float>& v) {
    return static_cast<std::size_t>(std::distance(v.begin(), std::max_element(v.begin(), v.end())));
}

float spread(const std::vector<float>& v) {
    const auto [lo, hi] = std::minmax_element(v.begin(), v.end());
    return *hi - *lo;
}

std::vector<std::int32_t> token_seq(std::uint32_t count, std::int32_t salt = 0) {
    std::vector<std::int32_t> t(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        t[i] = static_cast<std::int32_t>((i * 7u + static_cast<std::uint32_t>(salt) + 3u) % 12u);
    }
    return t;
}

} // namespace

TEST_CASE("qwen4exp Metal trunk and LM head match the CPU oracle on a synthetic model") {
    auto file = write_model("m1infer_qwen4exp_metal_trunk", make_model());

    const auto pack = WeightPack::open(file.path);
    const auto cfg = Qwen4ExpConfig::from_weight_pack(pack);
    REQUIRE(cfg.n_layers == kLayers);

    // CPU tracer oracle over the same weights.
    Qwen4ExpRunner oracle(pack);
    auto oracle_state = oracle.create_forward_state(256);

    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    // The PLE table stays on NVMe: the runner reads its rows from storage.
    lopts.skip_dense_tensor = [](std::string_view name) {
        return name == "per_layer_token_embd.weight";
    };
    lopts.expert_cache_capacity_bytes_override = 1u << 20;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
    CHECK(pool.find_tensor("per_layer_token_embd.weight") == nullptr);

    Qwen4ExpMetalRunnerOptions ropts;
    ropts.no_shader_cache = true;
    ropts.max_chunk_tokens = 8;
    Qwen4ExpMetalRunner runner(pool, &ledger, ropts);
    auto state = runner.create_state(256, m1infer::metal::KvQuantType::F16);

    const std::vector<std::int32_t> prompt = {1, 2, 3, 4, 5};
    const auto want_cold = oracle.eval_logits_f32(prompt, oracle_state, 0);
    const auto got_cold = runner.eval_logits_f32(prompt, state, 0);

    REQUIRE(got_cold.size() == want_cold.size());
    CHECK(spread(got_cold) > 1e-4f);
    CHECK(argmax(got_cold) == argmax(want_cold));
    CHECK(cosine(got_cold, want_cold) >= 0.999);

    // Second call over the populated state (Warm Prefix Turn continuation).
    const std::vector<std::int32_t> more = {6, 7};
    const auto want_warm =
        oracle.eval_logits_f32(more, oracle_state, static_cast<std::uint32_t>(prompt.size()));
    const auto got_warm =
        runner.eval_logits_f32(more, state, static_cast<std::uint32_t>(prompt.size()));

    REQUIRE(got_warm.size() == want_warm.size());
    CHECK(spread(got_warm) > 1e-4f);
    CHECK(argmax(got_warm) == argmax(want_warm));
    CHECK(cosine(got_warm, want_warm) >= 0.999);
}

TEST_CASE("qwen4exp Metal single-token steps match the CPU oracle across a deferred pipeline") {
    // max_chunk_tokens = 1 makes every chunk a decode step, so every layer's FFN
    // command buffer is committed asynchronously and reaped by the next layer's
    // wait. Each step must still match the CPU oracle: a stale or racy deferred
    // buffer anywhere in the pipeline would show up as a logit mismatch here.
    auto file = write_model("m1infer_qwen4exp_metal_deferred", make_model());
    const auto pack = WeightPack::open(file.path);

    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    lopts.skip_dense_tensor = [](std::string_view name) {
        return name == "per_layer_token_embd.weight";
    };
    lopts.expert_cache_capacity_bytes_override = 1u << 20;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

    Qwen4ExpMetalRunnerOptions ropts;
    ropts.no_shader_cache = true;
    ropts.max_chunk_tokens = 1;
    Qwen4ExpMetalRunner runner(pool, &ledger, ropts);
    auto state = runner.create_state(64, m1infer::metal::KvQuantType::F16);

    Qwen4ExpRunner oracle(pack);
    auto oracle_state = oracle.create_forward_state(64);

    const auto tokens = token_seq(8, 2);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const std::int32_t one[1] = {tokens[i]};
        const auto span = std::span<const std::int32_t>(one, 1);
        const auto pos = static_cast<std::uint32_t>(i);
        const auto want = oracle.eval_logits_f32(span, oracle_state, pos);
        const auto got = runner.eval_logits_f32(span, state, pos);
        REQUIRE(got.size() == want.size());
        CHECK(spread(got) > 1e-4f);
        CHECK(argmax(got) == argmax(want));
        CHECK(cosine(got, want) >= 0.999);
    }
}

TEST_CASE("qwen4exp Metal Warm Prefix Turn reuses the LCP, shares KV Pages, and restores checkpoints") {
    auto file = write_model("m1infer_qwen4exp_metal_prefix_warm", make_model());
    const auto pack = WeightPack::open(file.path);

    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    lopts.skip_dense_tensor = [](std::string_view name) {
        return name == "per_layer_token_embd.weight";
    };
    lopts.expert_cache_capacity_bytes_override = 1u << 20;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

    Qwen4ExpMetalRunnerOptions ropts;
    ropts.no_shader_cache = true;
    ropts.max_chunk_tokens = 8;
    ropts.kv_type = m1infer::metal::KvQuantType::Q8_0;
    ropts.prefix_pool_pages = 1; // grows on demand for the 640-token prompt
    Qwen4ExpMetalRunner runner(pool, &ledger, ropts);

    const std::uint64_t kv_reserved = runner.prefix_pool().reserved_ledger_bytes();
    CHECK(kv_reserved > 0);
    CHECK(ledger.reserved_bytes(LedgerCategory::PrefixState) == kv_reserved);

    constexpr std::uint32_t kPrefix = 500;
    const auto full = token_seq(640, 1);
    auto state = runner.create_state(1024, m1infer::metal::KvQuantType::Q8_0);
    Qwen4ExpWarmOptions cold_opts;
    cold_opts.branch_id = 1;
    cold_opts.system_prefix_len = kPrefix;
    const auto cold = runner.prefill_warm(full, state, cold_opts);
    CHECK(cold.cache_n == 0);
    CHECK(cold.prompt_n == full.size());
    REQUIRE(runner.prefix_pool().cache().lookup(full).cache_n == full.size());
    // The pool started with one page and grew to hold the whole prompt.
    CHECK(runner.prefix_pool().max_pool_pages() >=
          (full.size() + runner.prefix_pool().kv_pages().page_tokens - 1) /
              runner.prefix_pool().kv_pages().page_tokens);
    // The committed SSM/PLE checkpoint is accounted in the same ledger.
    CHECK(ledger.reserved_bytes(LedgerCategory::PrefixState) > kv_reserved);

    // Branch diverges at token 500, inside a shared partial tail page.
    auto branch = std::vector<std::int32_t>(full.begin(), full.begin() + kPrefix);
    const auto extra = token_seq(40, 9);
    branch.insert(branch.end(), extra.begin(), extra.end());

    auto branch_state = runner.create_state(1024, m1infer::metal::KvQuantType::Q8_0);
    Qwen4ExpWarmOptions branch_opts;
    branch_opts.branch_id = 2;
    const auto res = runner.prefill_warm(branch, branch_state, branch_opts);
    CHECK(res.cache_n == kPrefix);
    CHECK(res.prompt_n == branch.size() - kPrefix);

    // Cold reference for the same branch: the restored checkpoint must be exact.
    auto cold_state = runner.create_state(1024, m1infer::metal::KvQuantType::Q8_0);
    (void)runner.eval_logits_f32(
        std::span<const std::int32_t>(branch.data(), kPrefix), cold_state, 0);
    const auto want = runner.eval_logits_f32(
        std::span<const std::int32_t>(branch.data() + kPrefix, branch.size() - kPrefix),
        cold_state, kPrefix);
    REQUIRE(res.logits.size() == want.size());
    CHECK(argmax(res.logits) == argmax(want));
    CHECK(cosine(res.logits, want) >= 0.999);

    // The first, fully shared page is the same physical page in both branches,
    // while diverging in a shared tail page forced a copy-on-write.
    const auto full_match = runner.prefix_pool().cache().lookup(full);
    const auto branch_match = runner.prefix_pool().cache().lookup(branch);
    REQUIRE(!full_match.page_table.empty());
    REQUIRE(!branch_match.page_table.empty());
    CHECK(branch_match.page_table[0] == full_match.page_table[0]);
    CHECK(runner.prefix_pool().cache().stats().cow_copies >= 1);

    // Repeating the branch is a 100% hit: the tip checkpoint's hidden state
    // feeds the LM head without evaluating any token.
    auto repeat_state = runner.create_state(1024, m1infer::metal::KvQuantType::Q8_0);
    Qwen4ExpWarmOptions repeat_opts;
    repeat_opts.branch_id = 3;
    const auto repeat = runner.prefill_warm(branch, repeat_state, repeat_opts);
    CHECK(repeat.cache_n == branch.size());
    CHECK(repeat.prompt_n == 0);
    REQUIRE(repeat.logits.size() == res.logits.size());
    CHECK(argmax(repeat.logits) == argmax(res.logits));
    CHECK(cosine(repeat.logits, res.logits) >= 0.999);
}

TEST_CASE("qwen4exp Metal SSM/PLE Prefix Checkpoint restores exactly") {
    auto file = write_model("m1infer_qwen4exp_metal_prefix_cp", make_model());
    const auto pack = WeightPack::open(file.path);
    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    lopts.skip_dense_tensor = [](std::string_view name) {
        return name == "per_layer_token_embd.weight";
    };
    lopts.expert_cache_capacity_bytes_override = 1u << 20;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

    Qwen4ExpMetalRunnerOptions ropts;
    ropts.no_shader_cache = true;
    ropts.max_chunk_tokens = 8;
    ropts.kv_type = m1infer::metal::KvQuantType::Q8_0;
    Qwen4ExpMetalRunner runner(pool, &ledger, ropts);

    const auto tokens = token_seq(20, 1);
    auto state = runner.create_state(128, m1infer::metal::KvQuantType::Q8_0);
    (void)runner.eval_logits_f32(tokens, state, 0);

    const auto cp = runner.prefix_pool().capture_checkpoint(
        state, CheckpointKind::TurnTip, 20, 1);
    CHECK(cp.token_pos == 20);
    CHECK(cp.effective_bytes() > 0);

    auto restored = runner.create_state(128, m1infer::metal::KvQuantType::Q8_0);
    runner.prefix_pool().restore_checkpoint(restored, cp);
    REQUIRE(restored.prefix.ssm_states.size() == state.prefix.ssm_states.size());
    for (std::size_t i = 0; i < state.prefix.ssm_states.size(); ++i) {
        const auto& want = state.prefix.ssm_states[i];
        const auto& got = restored.prefix.ssm_states[i];
        REQUIRE(got.conv_bytes() == want.conv_bytes());
        REQUIRE(got.ssm_bytes() == want.ssm_bytes());
        CHECK(std::memcmp(got.conv_ptr(), want.conv_ptr(), want.conv_bytes()) == 0);
        CHECK(std::memcmp(got.ssm_ptr(), want.ssm_ptr(), want.ssm_bytes()) == 0);
    }
    CHECK(restored.ple_conv == state.ple_conv);

    // A checkpoint captured from a different layout is rejected.
    auto bad = cp;
    bad.layer_blobs[0].push_back(0);
    CHECK_THROWS_AS(runner.prefix_pool().restore_checkpoint(restored, bad),
                    std::runtime_error);
}

TEST_CASE("qwen4exp Metal Prefix Store spill and restore survives an engine restart") {
    auto file = write_model("m1infer_qwen4exp_metal_prefix_restart", make_model());
    const auto pack = WeightPack::open(file.path);
    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    lopts.skip_dense_tensor = [](std::string_view name) {
        return name == "per_layer_token_embd.weight";
    };
    lopts.expert_cache_capacity_bytes_override = 1u << 20;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

    const auto dir = std::filesystem::temp_directory_path() /
                     ("m1infer_qwen4exp_metal_restart_" +
                      std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(dir);
    constexpr std::uint64_t kFingerprint = 0x1234567890ABCDEFULL;
    const auto tokens = token_seq(600, 2);

    Qwen4ExpMetalRunnerOptions ropts;
    ropts.no_shader_cache = true;
    ropts.max_chunk_tokens = 8;
    ropts.kv_type = m1infer::metal::KvQuantType::Q8_0;

    {
        PrefixStore store(PrefixStoreConfig{.store_dir = dir});
        Qwen4ExpMetalRunner runner(pool, &ledger, ropts);
        runner.prefix_pool().attach_prefix_store(&store, kFingerprint);
        auto state = runner.create_state(1024, m1infer::metal::KvQuantType::Q8_0);
        (void)runner.prefill_warm(tokens, state, {.branch_id = 1});
        CHECK(runner.prefix_pool().flush_to_prefix_store() >= 1);
        CHECK(store.stats().segment_count >= 1);
    }

    // Fresh runner over the same weights with a new Prefix Store instance and
    // no in-memory branches: the persisted Prefix State is all that remains.
    {
        PrefixStore store(PrefixStoreConfig{.store_dir = dir});
        Qwen4ExpMetalRunner runner(pool, &ledger, ropts);
        runner.prefix_pool().attach_prefix_store(&store, kFingerprint);
        CHECK(runner.prefix_pool().cache().lookup(tokens).cache_n == 0);

        double restore_ms = 0.0;
        CHECK(runner.prefix_pool().try_restore_from_prefix_store(
            tokens, /*branch_id=*/7, &restore_ms));
        CHECK(store.stats().restores >= 1);

        auto extended = tokens;
        const auto suffix = token_seq(16, 5);
        extended.insert(extended.end(), suffix.begin(), suffix.end());

        auto state = runner.create_state(1024, m1infer::metal::KvQuantType::Q8_0);
        const auto warm = runner.prefill_warm(extended, state, {.branch_id = 7});
        CHECK(warm.cache_n == tokens.size());
        CHECK(warm.prompt_n == suffix.size());

        // Cold reference segmented at the same prefix boundary.
        auto cold_state = runner.create_state(1024, m1infer::metal::KvQuantType::Q8_0);
        (void)runner.eval_logits_f32(tokens, cold_state, 0);
        const auto cold = runner.eval_logits_f32(suffix, cold_state,
                                                static_cast<std::uint32_t>(tokens.size()));
        CHECK(cosine(warm.logits, cold) >= 0.999);
        CHECK(argmax(warm.logits) == argmax(cold));
    }
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

TEST_CASE("qwen4exp Metal sub-agent handoff restores the main prefix and evaluates only its suffix") {
    // The bench scenario (#99) in miniature: main prefix -> spill -> a
    // sub-agent turn on a separate prompt -> restore -> warm main turn. The
    // restored turn must reuse the prefix, not re-prefill it.
    auto file = write_model("m1infer_qwen4exp_metal_prefix_handoff", make_model());
    const auto pack = WeightPack::open(file.path);
    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    lopts.skip_dense_tensor = [](std::string_view name) {
        return name == "per_layer_token_embd.weight";
    };
    lopts.expert_cache_capacity_bytes_override = 1u << 20;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

    const auto dir = std::filesystem::temp_directory_path() /
                     ("m1infer_qwen4exp_metal_handoff_" +
                      std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(dir);
    constexpr std::uint64_t kFingerprint = 0x0BADF00D12345678ULL;

    Qwen4ExpMetalRunnerOptions ropts;
    ropts.no_shader_cache = true;
    ropts.max_chunk_tokens = 8;
    ropts.kv_type = m1infer::metal::KvQuantType::Q8_0;
    ropts.prefix_pool_pages = 64;

    {
        PrefixStore store(PrefixStoreConfig{.store_dir = dir});
        Qwen4ExpMetalRunner runner(pool, &ledger, ropts);
        runner.prefix_pool().attach_prefix_store(&store, kFingerprint);

        const auto main_prefix = token_seq(600, 2);
        const auto sub_prompt = token_seq(200, 9);
        const auto suffix = token_seq(16, 5);
        auto with_suffix = [&] {
            auto ids = main_prefix;
            ids.insert(ids.end(), suffix.begin(), suffix.end());
            return ids;
        };
        const auto main_before = with_suffix();
        auto main_after = main_prefix;
        const auto new_turn = token_seq(16, 11);
        main_after.insert(main_after.end(), new_turn.begin(), new_turn.end());

        auto main_state = runner.create_state(1024, m1infer::metal::KvQuantType::Q8_0);
        auto sub_state = runner.create_state(512, m1infer::metal::KvQuantType::Q8_0);

        // A normal Warm Prefix Turn establishes the main prefix.
        (void)runner.prefill_warm(main_prefix, main_state, {.branch_id = 1});
        const auto before = runner.prefill_warm(main_before, main_state, {.branch_id = 2});
        CHECK(before.cache_n == main_prefix.size());
        CHECK(before.prompt_n == suffix.size());

        // Spill and shed the whole in-memory branch.
        CHECK(runner.prefix_pool().flush_to_prefix_store() >= 1);
        runner.prefix_pool().cache().clear();

        // Sub-agent turn on a separate prompt: a cold prefill.
        const auto sub = runner.prefill_warm(sub_prompt, sub_state, {.branch_id = 7});
        CHECK(sub.cache_n == 0);
        CHECK(sub.prompt_n == sub_prompt.size());

        // Restore the main prefix, then a warm main turn.
        const auto after = runner.prefill_warm(main_after, main_state, {.branch_id = 3});
        CHECK(after.restored_from_prefix_store);
        CHECK(after.cache_n == main_prefix.size());
        CHECK(after.prompt_n == new_turn.size());
        CHECK(after.prompt_n < main_prefix.size());
        }

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

TEST_CASE("qwen4exp Metal aborting mid-prefill preserves pages and an abort checkpoint") {
    auto file = write_model("m1infer_qwen4exp_metal_prefix_abort", make_model());
    const auto pack = WeightPack::open(file.path);
    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    lopts.skip_dense_tensor = [](std::string_view name) {
        return name == "per_layer_token_embd.weight";
    };
    lopts.expert_cache_capacity_bytes_override = 1u << 20;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

    Qwen4ExpMetalRunnerOptions ropts;
    ropts.no_shader_cache = true;
    ropts.max_chunk_tokens = 8;
    ropts.kv_type = m1infer::metal::KvQuantType::Q8_0;
    ropts.prefix_pool_pages = 32;
    ropts.prefix_periodic_checkpoint_interval = 256;
    ropts.prefix_abort_checkpoint_min_new_tokens = 64;
    Qwen4ExpMetalRunner runner(pool, &ledger, ropts);

    const auto long_tokens = token_seq(1024, 7);
    auto state = runner.create_state(2048, m1infer::metal::KvQuantType::Q8_0);
    int calls = 0;
    Qwen4ExpWarmOptions wopts;
    wopts.branch_id = 1;
    wopts.chunk_tokens = 64;
    wopts.should_abort = [&]() { return ++calls > 9; }; // abort after 9 * 64 = 576
    const auto res = runner.prefill_warm(long_tokens, state, wopts);
    CHECK(res.aborted);
    CHECK(res.prompt_n == 576);

    const auto done = runner.prefix_pool().cache().lookup(long_tokens);
    CHECK(done.cache_n == 576);
    CHECK(done.page_table.size() == 3);
    REQUIRE(done.checkpoint != nullptr);
    CHECK(done.checkpoint->kind == CheckpointKind::AbortBoundary);
    CHECK(done.checkpoint->token_pos == 576);

    auto retry = long_tokens;
    const auto more = token_seq(32, 11);
    retry.insert(retry.end(), more.begin(), more.end());
    auto retry_state = runner.create_state(2048, m1infer::metal::KvQuantType::Q8_0);
    const auto res2 = runner.prefill_warm(retry, retry_state, {.branch_id = 2});
    CHECK(res2.cache_n == 576);
    CHECK(res2.prompt_n == retry.size() - 576);
}

TEST_CASE("qwen4exp Metal decode addresses the committed page table and extends it") {
    auto file = write_model("m1infer_qwen4exp_metal_prefix_decode", make_model());
    const auto pack = WeightPack::open(file.path);
    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    lopts.skip_dense_tensor = [](std::string_view name) {
        return name == "per_layer_token_embd.weight";
    };
    lopts.expert_cache_capacity_bytes_override = 1u << 20;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

    Qwen4ExpMetalRunnerOptions ropts;
    ropts.no_shader_cache = true;
    ropts.max_chunk_tokens = 4;
    ropts.kv_type = m1infer::metal::KvQuantType::Q8_0;
    ropts.prefix_pool_pages = 32;
    Qwen4ExpMetalRunner runner(pool, &ledger, ropts);

    // 252 tokens fill a page except for four slots, so decoding crosses a
    // page boundary and must allocate a new KV Page.
    const auto prefix = token_seq(252, 4);
    auto state = runner.create_state(512, m1infer::metal::KvQuantType::Q8_0);
    (void)runner.prefill_warm(prefix, state, {.branch_id = 1});

    runner.begin_decode(state, /*branch_id=*/2);
    std::vector<float> logits;
    const auto suffix = token_seq(8, 6);
    for (const std::int32_t token : suffix) {
        logits = runner.decode_step(token, state);
    }
    runner.finish_decode(state);

    auto full = prefix;
    full.insert(full.end(), suffix.begin(), suffix.end());
    const auto committed = runner.prefix_pool().cache().lookup(full);
    CHECK(committed.cache_n == full.size());
    CHECK(committed.page_table.size() == 2);

    // Cold reference with the same segmentation: chunks of four for the
    // prefix, then one token at a time for the decoded suffix.
    auto cold_state = runner.create_state(512, m1infer::metal::KvQuantType::Q8_0);
    (void)runner.eval_logits_f32(prefix, cold_state, 0);
    std::vector<float> want;
    for (std::size_t i = 0; i < suffix.size(); ++i) {
        const std::int32_t one[1] = {suffix[i]};
        want = runner.eval_logits_f32(
            std::span<const std::int32_t>(one, 1), cold_state,
            static_cast<std::uint32_t>(prefix.size() + i));
    }
    CHECK(argmax(logits) == argmax(want));
    CHECK(cosine(logits, want) >= 0.999);
}

TEST_CASE("qwen4exp Metal Prefix State is accounted in the Memory Ledger") {
    auto file = write_model("m1infer_qwen4exp_metal_prefix_ledger", make_model());
    const auto pack = WeightPack::open(file.path);
    ExpertStreamedLoadOptions lopts;
    lopts.skip_dense_tensor = [](std::string_view name) {
        return name == "per_layer_token_embd.weight";
    };
    lopts.expert_cache_capacity_bytes_override = 1u << 20;

    std::uint64_t kv_reserved = 0;
    {
        MemoryLedger ledger(13.5);
        auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
        Qwen4ExpMetalRunnerOptions ropts;
        ropts.no_shader_cache = true;
        ropts.max_chunk_tokens = 8;
        ropts.kv_type = m1infer::metal::KvQuantType::Q8_0;
        ropts.prefix_pool_pages = 16;
        Qwen4ExpMetalRunner runner(pool, &ledger, ropts);

        const auto& pp = runner.prefix_pool();
        kv_reserved = pp.reserved_ledger_bytes();
        CHECK(kv_reserved > 0);
        CHECK(ledger.reserved_bytes(LedgerCategory::PrefixState) == kv_reserved);
        // Both F16 and Q8_0 KV Pages support the sparse indexer, so the pool
        // reserves the indexer K cache alongside K and V pages.
        CHECK(pp.kv_pages().indexer_page_bytes() > 0);
        const std::uint64_t expected = page_align(
            static_cast<std::uint64_t>(runner.config().full_attention_count()) *
            (2ULL * pp.page_bytes() + pp.kv_pages().indexer_page_bytes()) *
            pp.max_pool_pages());
        CHECK(kv_reserved == expected);

        auto state = runner.create_state(512, m1infer::metal::KvQuantType::Q8_0);
        (void)runner.prefill_warm(token_seq(300, 3), state, {.branch_id = 1});
        // Committed Prefix Checkpoints share the same ledger category.
        CHECK(ledger.reserved_bytes(LedgerCategory::PrefixState) > kv_reserved);

        runner.prefix_pool().release();
        CHECK(ledger.reserved_bytes(LedgerCategory::PrefixState) == 0);
    }
}

// The indexer runs inside the Metal forward: below top-k the layer must stay
// exactly on the dense path, and above it only top-k blocks may be gathered,
// with the per-layer compression ratio deciding the block count.
TEST_CASE("qwen4exp Metal trunk drives the Sparse Attention Indexer in the forward") {
    auto file = write_model("m1infer_qwen4exp_metal_indexer", make_model());
    const auto pack = WeightPack::open(file.path);

    Qwen4ExpRunner oracle(pack);
    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    lopts.skip_dense_tensor = [](std::string_view name) {
        return name == "per_layer_token_embd.weight";
    };
    lopts.expert_cache_capacity_bytes_override = 1u << 20;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

    Qwen4ExpMetalRunnerOptions ropts;
    ropts.no_shader_cache = true;
    ropts.max_chunk_tokens = 8;
    Qwen4ExpMetalRunner runner(pool, &ledger, ropts);

    // The fixture's only full-attention layer (layer 1, compress ratio 4).
    constexpr std::uint32_t kFullAttentionLayer = 1;
    const std::uint32_t cr = runner.config().compress_ratio(kFullAttentionLayer);
    const std::uint32_t top_k = runner.config().indexer_top_k;
    REQUIRE(cr == 4);
    REQUIRE(top_k == 8);

    // Short prompt: kv_len <= top-k, so the dense path runs unchanged and the
    // indexer K cache is still appended (a later long turn needs the history).
    {
        auto state = runner.create_state(256, m1infer::metal::KvQuantType::F16);
        auto oracle_state = oracle.create_forward_state(256);
        const std::vector<std::int32_t> prompt = {1, 2, 3, 4, 5};
        const auto want = oracle.eval_logits_f32(prompt, oracle_state, 0);
        const auto got = runner.eval_logits_f32(prompt, state, 0);

        REQUIRE(got.size() == want.size());
        CHECK(argmax(got) == argmax(want));
        CHECK(cosine(got, want) >= 0.999);

        const auto& ix = state.indexer[kFullAttentionLayer];
        CHECK_FALSE(ix.used_sparse);
        CHECK(ix.selected == 0);
        CHECK(ix.n_blocks == (5 + cr - 1) / cr);

        // The indexer K cache is part of the layer's KV Pages and accounted.
        const auto& kv = state.prefix.attn_kv[
            state.prefix.layer_state_index[kFullAttentionLayer]];
        REQUIRE(kv.indexer_k_pages.size() > 0);
        CHECK(state.prefix.allocated_bytes() >=
              kv.k_pages.size() + kv.v_pages.size() + kv.indexer_k_pages.size());
    }

    // Long prompt: kv_len > top-k * compress_ratio, so selection engages and
    // attention gathers at most top-k blocks instead of the full KV length.
    {
        auto state = runner.create_state(256, m1infer::metal::KvQuantType::F16);
        std::vector<std::int32_t> prompt(40);
        for (std::uint32_t i = 0; i < prompt.size(); ++i) {
            prompt[i] = static_cast<std::int32_t>(i % kVocab);
        }
        const auto got = runner.eval_logits_f32(prompt, state, 0);
        CHECK(spread(got) > 1e-4f);

        const auto& ix = state.indexer[kFullAttentionLayer];
        CHECK(ix.used_sparse);
        CHECK(ix.n_blocks == (40 + cr - 1) / cr);
        CHECK(ix.n_blocks > top_k);
        CHECK(ix.selected == top_k);
    }
}
TEST_CASE("qwen4exp Metal PLE gathers go through the attached cache with real stats and trim") {
    auto file = write_model("m1infer_qwen4exp_metal_ple_cache", make_model());
    const auto pack = WeightPack::open(file.path);

    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    lopts.skip_dense_tensor = [](std::string_view name) {
        return name == "per_layer_token_embd.weight";
    };
    lopts.expert_cache_capacity_bytes_override = 1u << 20;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

    Qwen4ExpMetalRunnerOptions ropts;
    ropts.no_shader_cache = true;
    ropts.max_chunk_tokens = 8;
    Qwen4ExpMetalRunner runner(pool, &ledger, ropts);

    const std::vector<std::int32_t> prompt = {1, 2, 3, 4, 5};
    auto uncached_state = runner.create_state(256, m1infer::metal::KvQuantType::F16);
    const auto uncached = runner.eval_logits_f32(prompt, uncached_state, 0);

    // Routed experts now stream in lazily, so take the Caches baseline after
    // this forward: the PLE cache is the only Caches consumer that changes
    // from here on.
    const auto caches_before = ledger.usage(LedgerCategory::Caches).reserved_bytes;

    const auto bound = Qwen4ExpWeights::bind(pack);
    const auto* table = bound.find("per_layer_token_embd.weight");
    REQUIRE(table != nullptr);
    REQUIRE(table->n_dims >= 2);
    REQUIRE(table->dims[1] > 0);
    PleTableLayout layout;
    layout.path = pack.shard_path(table->shard);
    layout.file_offset = table->file_offset;
    layout.table_rows = table->dims[1];
    layout.row_bytes = table->byte_size / table->dims[1];
    layout.rows_per_block = 8;

    const std::uint64_t capacity = layout.slot_bytes() * layout.block_count();
    std::vector<std::uint8_t> backing(static_cast<std::size_t>(capacity), 0);
    PleTableCache cache(layout, backing.data(), capacity, ledger);

    runner.attach_ple_cache(&cache);
    auto cached_state = runner.create_state(256, m1infer::metal::KvQuantType::F16);
    const auto cached = runner.eval_logits_f32(prompt, cached_state, 0);

    // Same rows, same dequantizer: the gather source does not change values.
    REQUIRE(cached.size() == uncached.size());
    for (std::size_t i = 0; i < cached.size(); ++i) CHECK(cached[i] == uncached[i]);

    const auto first = cache.stats();
    CHECK(first.misses > 0);
    CHECK(first.resident_bytes > 0);
    CHECK(ledger.usage(LedgerCategory::Caches).reserved_bytes ==
          caches_before + first.resident_bytes);
    CHECK(ledger.reserved_bytes() <= ledger.ceiling_bytes());

    // A repeat forward over the same rows is served from the cache.
    auto repeat_state = runner.create_state(256, m1infer::metal::KvQuantType::F16);
    (void)runner.eval_logits_f32(prompt, repeat_state, 0);
    const auto second = cache.stats();
    CHECK(second.hits > first.hits);
    CHECK(second.resident_bytes == first.resident_bytes);

    // Trim releases the resident PLE blocks and their ledger reservations.
    const std::uint64_t released = cache.trim(second.resident_bytes);
    CHECK(released == second.resident_bytes);
    CHECK(cache.stats().resident_bytes == 0);
    CHECK(ledger.usage(LedgerCategory::Caches).reserved_bytes == caches_before);

    runner.attach_ple_cache(nullptr);
}

TEST_CASE("qwen4exp Metal rejects a PLE cache that does not match the table geometry") {
    auto file = write_model("m1infer_qwen4exp_metal_ple_bad_layout", make_model());
    const auto pack = WeightPack::open(file.path);

    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    lopts.skip_dense_tensor = [](std::string_view name) {
        return name == "per_layer_token_embd.weight";
    };
    lopts.expert_cache_capacity_bytes_override = 1u << 20;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

    Qwen4ExpMetalRunnerOptions ropts;
    ropts.no_shader_cache = true;
    ropts.max_chunk_tokens = 8;
    Qwen4ExpMetalRunner runner(pool, &ledger, ropts);

    const auto bound = Qwen4ExpWeights::bind(pack);
    const auto* table = bound.find("per_layer_token_embd.weight");
    REQUIRE(table != nullptr);
    REQUIRE(table->n_dims >= 2);
    REQUIRE(table->dims[1] > 1);
    PleTableLayout layout;
    layout.path = pack.shard_path(table->shard);
    layout.file_offset = table->file_offset;
    // One row short of the real table: the runner must refuse it rather than
    // index past the tensor's row count.
    layout.table_rows = table->dims[1] - 1;
    layout.row_bytes = table->byte_size / table->dims[1];
    layout.rows_per_block = 8;

    const std::uint64_t capacity = layout.slot_bytes() * layout.block_count();
    std::vector<std::uint8_t> backing(static_cast<std::size_t>(capacity), 0);
    PleTableCache cache(layout, backing.data(), capacity, ledger);
    runner.attach_ple_cache(&cache);

    const std::vector<std::int32_t> prompt = {1, 2, 3};
    auto state = runner.create_state(256, m1infer::metal::KvQuantType::F16);
    CHECK_THROWS_AS(runner.eval_logits_f32(prompt, state, 0), std::runtime_error);
    CHECK(cache.stats().misses == 0); // refused before any lookup

    runner.attach_ple_cache(nullptr);
}

TEST_CASE("streamed experts are cache-accounted and evicted under a tiny Expert Cache") {
    // A cache far smaller than the model's expert set forces the runner to
    // stream through the Prefill Staging Ring / Expert Cache instead of
    // pinning every expert dense. Decode admits misses, so the bounded cache
    // must evict and later hit, and logits must still match the oracle.
    auto file = write_model("m1infer_qwen4exp_metal_stream", make_model());
    const auto pack = WeightPack::open(file.path);

    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    lopts.skip_dense_tensor = [](std::string_view name) {
        return name == "per_layer_token_embd.weight";
    };
    lopts.expert_cache_capacity_bytes_override = 320u * 1024u; // a few slots
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

    Qwen4ExpMetalRunnerOptions ropts;
    ropts.no_shader_cache = true;
    ropts.max_chunk_tokens = 1; // every chunk is a decode step (Mode B)
    Qwen4ExpMetalRunner runner(pool, &ledger, ropts);
    auto state = runner.create_state(256, m1infer::metal::KvQuantType::F16);

    Qwen4ExpRunner oracle(pack);
    auto oracle_state = oracle.create_forward_state(256);

    const std::vector<std::int32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    const auto want = oracle.eval_logits_f32(prompt, oracle_state, 0);
    const auto got = runner.eval_logits_f32(prompt, state, 0);

    REQUIRE(got.size() == want.size());
    CHECK(spread(got) > 1e-4f);
    CHECK(argmax(got) == argmax(want));
    CHECK(cosine(got, want) >= 0.999);

    auto& cache = pool.expert_cache();
    // Not every expert is pinned: the cache is smaller than the expert set.
    CHECK(cache.capacity_slots() < kLayers * kExperts);
    CHECK(cache.resident_count() <= cache.capacity_slots());
    CHECK(cache.stats().misses > 0);
    CHECK(cache.stats().evictions > 0);
    CHECK(cache.stats().hits > 0);
    CHECK(ledger.reserved_bytes() <= ledger.ceiling_bytes());

    // A warm continuation keeps hitting the bounded cache.
    const std::uint64_t hits_before = cache.stats().hits;
    const std::vector<std::int32_t> more = {11, 0, 1, 2};
    const auto want_more =
        oracle.eval_logits_f32(more, oracle_state, static_cast<std::uint32_t>(prompt.size()));
    const auto got_more =
        runner.eval_logits_f32(more, state, static_cast<std::uint32_t>(prompt.size()));
    CHECK(argmax(got_more) == argmax(want_more));
    CHECK(cosine(got_more, want_more) >= 0.999);
    CHECK(cache.stats().hits > hits_before);
    CHECK(cache.stats().hit_rate() > 0.0);
}

TEST_CASE("prefill streams through the staging ring without evicting the warm Expert Cache") {
    auto file = write_model("m1infer_qwen4exp_metal_prefill_stream", make_model());
    const auto pack = WeightPack::open(file.path);

    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    lopts.skip_dense_tensor = [](std::string_view name) {
        return name == "per_layer_token_embd.weight";
    };
    lopts.expert_cache_capacity_bytes_override = 320u * 1024u;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

    Qwen4ExpMetalRunnerOptions ropts;
    ropts.no_shader_cache = true;
    ropts.max_chunk_tokens = 256; // one chunk is a prefill wave (Mode A)
    Qwen4ExpMetalRunner runner(pool, &ledger, ropts);

    // Warm the Expert Cache with a decode step first.
    {
        auto warm_state = runner.create_state(512, m1infer::metal::KvQuantType::F16);
        const std::vector<std::int32_t> one = {1};
        (void)runner.eval_logits_f32(one, warm_state, 0);
    }
    auto& cache = pool.expert_cache();
    REQUIRE(cache.resident_count() > 0);
    const std::uint64_t evictions_before = cache.stats().evictions;
    const std::uint32_t resident_before = cache.resident_count();

    Qwen4ExpRunner oracle(pack);
    auto oracle_state = oracle.create_forward_state(512);
    auto state = runner.create_state(512, m1infer::metal::KvQuantType::F16);
    std::vector<std::int32_t> prompt(256);
    for (std::size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = static_cast<std::int32_t>(i % 12);
    }
    const auto want = oracle.eval_logits_f32(prompt, oracle_state, 0);
    const auto got = runner.eval_logits_f32(prompt, state, 0);

    REQUIRE(got.size() == want.size());
    CHECK(argmax(got) == argmax(want));
    // 256 tokens of F16 activations accumulate drift the CPU F32 oracle does
    // not have (same 0.995 with a fully-resident cache); greedy top-1 stays
    // exact, so a looser cosine still catches any streaming placement error.
    CHECK(cosine(got, want) >= 0.99);
    CHECK(cache.stats().evictions == evictions_before);
    CHECK(cache.resident_count() == resident_before);
    CHECK(ledger.reserved_bytes() <= ledger.ceiling_bytes());
}

TEST_CASE("qwen4exp shares single ledger-tracked ScratchHeap, binds HC from dense pool, keeps PLE BF16, and releases cleanly") {
    auto file = write_model("m1infer_qwen4exp_metal_ledger_288", make_model());
    const auto pack = WeightPack::open(file.path);

    MemoryLedger ledger(13.5);
    {
        ExpertStreamedLoadOptions lopts;
        lopts.skip_dense_tensor = [](std::string_view name) {
            return name == "per_layer_token_embd.weight";
        };
        auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

        Qwen4ExpMetalRunnerOptions ropts;
        ropts.no_shader_cache = true;
        ropts.max_chunk_tokens = 256;
        Qwen4ExpMetalRunner runner(pool, &ledger, ropts);

        // 1. All non-concurrent scratch buffers share the runner's single ScratchHeap.
        const auto snap0 = runner.snapshot();
        REQUIRE(snap0.qwen4exp.has_value());
        CHECK(snap0.invariants_ok());
        CHECK(snap0.qwen4exp->ssm_owned_scratch_bytes == 0u);
        CHECK(snap0.qwen4exp->attn_owned_scratch_bytes == 0u);
        CHECK(snap0.qwen4exp->gdn_owned_conv_scratch_bytes == 16u);
        CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) >=
              page_align(snap0.scratch_bytes));

        // 2. HC weights are F32 in dense_buffer_: zero duplicate HC buffer allocations.
        CHECK(snap0.qwen4exp->hc_buffer_count == 0u);

        // 3. PLE key/value converted to BF16 (half of F32), norms bound from dense_buffer_.
        const std::size_t key_elems = static_cast<std::size_t>(kPleDim) * kH;
        const std::size_t val_elems = static_cast<std::size_t>(kPleDim) * kD;
        const std::size_t conv_elems = static_cast<std::size_t>(4u) * kH;
        const std::size_t expected_ple_bytes =
            page_align(key_elems * sizeof(std::uint16_t)) +
            page_align(val_elems * sizeof(std::uint16_t)) +
            page_align(conv_elems * sizeof(float));
        const std::size_t f32_ple_bytes =
            page_align(key_elems * sizeof(float)) +
            page_align(val_elems * sizeof(float)) +
            page_align(conv_elems * sizeof(float));
        CHECK(snap0.qwen4exp->ple_owned_weight_bytes == expected_ple_bytes);
        CHECK(snap0.qwen4exp->ple_owned_weight_bytes < f32_ple_bytes);

        // Run a full 256-token prefill: GDN conv_scratch must remain at 16 bytes (never grow).
        auto state = runner.create_state(512, m1infer::metal::KvQuantType::F16);
        std::vector<std::int32_t> prompt(256);
        for (std::size_t i = 0; i < prompt.size(); ++i) {
            prompt[i] = static_cast<std::int32_t>(i % 12);
        }
        const auto got = runner.eval_logits_f32(prompt, state, 0);
        CHECK(got.size() == kVocab);
        const auto snap1 = runner.snapshot();
        REQUIRE(snap1.qwen4exp.has_value());
        CHECK(snap1.qwen4exp->gdn_owned_conv_scratch_bytes == 16u);
        CHECK(snap1.invariants_ok());
        CHECK(ledger.reserved_bytes() <= ledger.ceiling_bytes());

        // Destroy runner while pool is still live, then unload pool.
    }
    CHECK(ledger.reserved_bytes(LedgerCategory::Weights) == 0u);
    CHECK(ledger.reserved_bytes(LedgerCategory::Caches) == 0u);
    CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) == 0u);
    CHECK(ledger.reserved_bytes(LedgerCategory::PrefixState) == 0u);
    CHECK(ledger.reserved_bytes() == 0u);
}

TEST_CASE("qwen4exp binds BF16 indexer and PLE weights directly from dense_buffer_ with zero duplicates") {
    auto ts = make_model();
    auto to_bf16_tensor = [](q4test::SynTensor& t) {
        const std::size_t n = t.data.size() / sizeof(float);
        std::vector<std::uint8_t> out(n * sizeof(std::uint16_t));
        for (std::size_t i = 0; i < n; ++i) {
            float v = 0.0f;
            std::memcpy(&v, t.data.data() + i * sizeof(float), sizeof(float));
            std::uint32_t bits = 0;
            std::memcpy(&bits, &v, sizeof(bits));
            if ((bits & 0x7f800000u) != 0x7f800000u) {
                bits += 0x7fffu + ((bits >> 16) & 1u);
            }
            const std::uint16_t bf16 = static_cast<std::uint16_t>(bits >> 16);
            std::memcpy(out.data() + i * sizeof(std::uint16_t), &bf16, sizeof(bf16));
        }
        t.type = GgmlType::BF16;
        t.data = std::move(out);
    };
    for (auto& t : ts) {
        if (t.name == "blk.1.indexer.q_proj.weight" ||
            t.name == "blk.1.indexer.k_proj.weight" ||
            t.name == "blk.0.ple_key.weight" ||
            t.name == "blk.0.ple_value.weight") {
            to_bf16_tensor(t);
        }
    }

    auto file = write_model("m1infer_qwen4exp_metal_bf16_bind_288", ts);
    const auto pack = WeightPack::open(file.path);

    MemoryLedger ledger(13.5);
    {
        ExpertStreamedLoadOptions lopts;
        lopts.skip_dense_tensor = [](std::string_view name) {
            return name == "per_layer_token_embd.weight";
        };
        auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

        Qwen4ExpMetalRunnerOptions ropts;
        ropts.no_shader_cache = true;
        ropts.max_chunk_tokens = 32;
        Qwen4ExpMetalRunner runner(pool, &ledger, ropts);

        // Zero duplicate allocations for HC, indexer, and PLE key/value.
        const auto snap = runner.snapshot();
        REQUIRE(snap.qwen4exp.has_value());
        CHECK(snap.invariants_ok());
        CHECK(snap.qwen4exp->hc_buffer_count == 0u);
        CHECK(snap.qwen4exp->indexer_buffer_count == 0u);
        const std::size_t conv_elems = static_cast<std::size_t>(4u) * kH;
        CHECK(snap.qwen4exp->ple_owned_weight_bytes == page_align(conv_elems * sizeof(float)));

        Qwen4ExpRunner oracle(pack);
        auto oracle_state = oracle.create_forward_state(64);
        auto state = runner.create_state(64, m1infer::metal::KvQuantType::F16);
        const std::vector<std::int32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8};
        const auto want = oracle.eval_logits_f32(prompt, oracle_state, 0);
        const auto got = runner.eval_logits_f32(prompt, state, 0);

        REQUIRE(got.size() == want.size());
        CHECK(spread(got) > 1e-4f);
        CHECK(argmax(got) == argmax(want));
        CHECK(cosine(got, want) >= 0.999);
    }
    CHECK(ledger.reserved_bytes() == 0u);
}

TEST_CASE("qwen4exp Metal M=2..4 batched verify passes match sequential M=1 with exact argmax parity (#307)") {
    auto file = write_model("m1infer_qwen4exp_metal_verify_307", make_model());
    const auto pack = WeightPack::open(file.path);

    MemoryLedger ledger(13.5);
    {
        ExpertStreamedLoadOptions lopts;
        lopts.skip_dense_tensor = [](std::string_view name) {
            return name == "per_layer_token_embd.weight";
        };
        auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

        Qwen4ExpMetalRunnerOptions ropts;
        ropts.no_shader_cache = true;
        ropts.max_chunk_tokens = 16;
        Qwen4ExpMetalRunner runner(pool, &ledger, ropts);

        const std::vector<std::int32_t> prefix = {1, 2, 3, 4};
        for (std::uint32_t M : {2u, 3u, 4u}) {
            INFO("M=" << M);
            const auto verify_tokens = token_seq(M, 5 + M);

            auto state_bat = runner.create_state(64, m1infer::metal::KvQuantType::F16);
            (void)runner.eval_logits_f32(prefix, state_bat, 0);
            const auto got_bat = runner.eval_logits_f32(
                verify_tokens, state_bat, static_cast<std::uint32_t>(prefix.size()));

            auto state_seq = runner.create_state(64, m1infer::metal::KvQuantType::F16);
            (void)runner.eval_logits_f32(prefix, state_seq, 0);
            std::vector<float> got_seq;
            for (std::uint32_t t = 0; t < M; ++t) {
                const std::int32_t one[1] = {verify_tokens[t]};
                got_seq = runner.eval_logits_f32(
                    std::span<const std::int32_t>(one, 1), state_seq,
                    static_cast<std::uint32_t>(prefix.size()) + t);
            }

            REQUIRE(got_bat.size() == got_seq.size());
            CHECK(spread(got_bat) > 1e-4f);
            CHECK(argmax(got_bat) == argmax(got_seq));
            CHECK(cosine(got_bat, got_seq) >= 0.999);
        }
    }
    CHECK(ledger.reserved_bytes() == 0u);
}

TEST_CASE("qwen4exp Metal M=5..8 deferred-FFN wait guard matches sequential M=1 (#325)") {
    auto file = write_model("m1infer_qwen4exp_metal_verify_325", make_model());
    const auto pack = WeightPack::open(file.path);

    MemoryLedger ledger(13.5);
    {
        ExpertStreamedLoadOptions lopts;
        lopts.skip_dense_tensor = [](std::string_view name) {
            return name == "per_layer_token_embd.weight";
        };
        auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

        Qwen4ExpMetalRunnerOptions ropts;
        ropts.no_shader_cache = true;
        ropts.max_chunk_tokens = 16;
        Qwen4ExpMetalRunner runner(pool, &ledger, ropts);

        const std::vector<std::int32_t> prefix = {1, 2, 3, 4};
        for (std::uint32_t M : {5u, 6u, 7u, 8u}) {
            INFO("M=" << M);
            const auto verify_tokens = token_seq(M, 5 + M);

            auto state_bat = runner.create_state(64, m1infer::metal::KvQuantType::F16);
            (void)runner.eval_logits_f32(prefix, state_bat, 0);
            const auto got_bat = runner.eval_logits_f32(
                verify_tokens, state_bat, static_cast<std::uint32_t>(prefix.size()));

            auto state_seq = runner.create_state(64, m1infer::metal::KvQuantType::F16);
            (void)runner.eval_logits_f32(prefix, state_seq, 0);
            std::vector<float> got_seq;
            for (std::uint32_t t = 0; t < M; ++t) {
                const std::int32_t one[1] = {verify_tokens[t]};
                got_seq = runner.eval_logits_f32(
                    std::span<const std::int32_t>(one, 1), state_seq,
                    static_cast<std::uint32_t>(prefix.size()) + t);
            }

            REQUIRE(got_bat.size() == got_seq.size());
            CHECK(spread(got_bat) > 1e-4f);
            CHECK(argmax(got_bat) == argmax(got_seq));
            CHECK(cosine(got_bat, got_seq) >= 0.999);
        }
    }
    CHECK(ledger.reserved_bytes() == 0u);
}

TEST_CASE("qwen4exp Metal HiddenStateTap captures HC-mixed layer outputs and has zero overhead when unset (#325)") {
    auto file = write_model("m1infer_qwen4exp_metal_tap_325", make_model());
    const auto pack = WeightPack::open(file.path);

    MemoryLedger ledger(13.5);
    {
        ExpertStreamedLoadOptions lopts;
        lopts.skip_dense_tensor = [](std::string_view name) {
            return name == "per_layer_token_embd.weight";
        };
        auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

        Qwen4ExpMetalRunnerOptions ropts;
        ropts.no_shader_cache = true;
        ropts.max_chunk_tokens = 16;
        Qwen4ExpMetalRunner runner(pool, &ledger, ropts);

        // Default unset state: zero allocation and null pointer.
        CHECK(runner.hidden_state_tap() == nullptr);

        const std::vector<std::int32_t> tokens = {1, 2, 3, 4, 5};
        auto state_unset = runner.create_state(64, m1infer::metal::KvQuantType::F16);
        const auto logits_unset = runner.eval_logits_f32(tokens, state_unset, 0);
        // Steady-state unset tap allocates 0 additional ledger bytes.
        const std::uint64_t baseline_reserved = ledger.reserved_bytes();
        auto state_unset2 = runner.create_state(64, m1infer::metal::KvQuantType::F16);
        const std::uint64_t with_state_reserved = ledger.reserved_bytes();
        (void)runner.eval_logits_f32(tokens, state_unset2, 0);
        CHECK(ledger.reserved_bytes() == with_state_reserved);
        CHECK(with_state_reserved >= baseline_reserved);

        // Attach HiddenStateTap for both trunk layers [0, 1].
        HiddenStateTap tap;
        const std::vector<std::uint32_t> target_layers = {0u, 1u};
        tap.allocate(&ledger, target_layers, /*max_tokens=*/8u, kD);
        CHECK(tap.reserved_bytes() > 0u);
        runner.set_hidden_state_tap(&tap);
        CHECK(runner.hidden_state_tap() == &tap);

        auto state_tap = runner.create_state(64, m1infer::metal::KvQuantType::F16);
        const auto logits_tap = runner.eval_logits_f32(tokens, state_tap, 0);

        // Attaching the tap must not perturb logits.
        REQUIRE(logits_tap.size() == logits_unset.size());
        CHECK(argmax(logits_tap) == argmax(logits_unset));
        CHECK(cosine(logits_tap, logits_unset) >= 0.999999);

        // Captured all 5 tokens across both configured layers with [M, d_model] FP16 shape.
        CHECK(tap.captured_tokens() == 5u);
        CHECK(tap.num_taps() == 2u);
        for (std::uint32_t ti = 0; ti < 2u; ++ti) {
            for (std::uint32_t row = 0; row < 5u; ++row) {
                const auto v = tap.row_f32(ti, row);
                REQUIRE(v.size() == kD);
                float max_abs = 0.0f;
                for (float x : v) {
                    REQUIRE(std::isfinite(x));
                    max_abs = std::max(max_abs, std::fabs(x));
                }
                CHECK(max_abs > 1e-4f);
            }
        }

        // Single-token decode path (mix_fused) also captures properly.
        const std::int32_t next_tok[1] = {6};
        (void)runner.eval_logits_f32(std::span<const std::int32_t>(next_tok, 1), state_tap, 5u);
        CHECK(tap.captured_tokens() == 1u);
        const auto single_row = tap.row_f32(1u, 0u);
        REQUIRE(single_row.size() == kD);
        float max_abs = 0.0f;
        for (float x : single_row) {
            REQUIRE(std::isfinite(x));
            max_abs = std::max(max_abs, std::fabs(x));
        }
        CHECK(max_abs > 1e-4f);

        // Detaching cleanly restores null state and releases ledger bytes.
        runner.set_hidden_state_tap(nullptr);
        CHECK(runner.hidden_state_tap() == nullptr);
        tap.release();
        CHECK(tap.reserved_bytes() == 0u);
    }
    CHECK(ledger.reserved_bytes() == 0u);
}

TEST_CASE("qwen4exp Qwen4ExpDFlash2TargetAdapter disables nextn and keeps greedy parity with M=1 (#325)") {
    auto file = write_model("m1infer_qwen4exp_dflash2_adapter_325", make_model());
    const auto pack = WeightPack::open(file.path);

    class ScriptedDraftBackend final : public DFlash2DraftBackend {
    public:
        explicit ScriptedDraftBackend(std::uint32_t max_k = 5) : max_k_(max_k) {}
        std::uint32_t max_draft_tokens() const noexcept override { return max_k_; }
        std::vector<std::int32_t> draft_block(std::int32_t /*anchor_token*/,
                                              std::uint32_t /*anchor_pos*/,
                                              std::uint32_t draft_k) override {
            ++calls;
            if (queue.empty()) return {};
            auto block = std::move(queue.front());
            queue.erase(queue.begin());
            if (block.size() > draft_k) block.resize(draft_k);
            return block;
        }
        void reset() noexcept override { ++resets; }

        std::uint32_t max_k_ = 5;
        std::vector<std::vector<std::int32_t>> queue;
        std::uint64_t calls = 0;
        std::uint64_t resets = 0;
    };

    MemoryLedger ledger(13.5);
    {
        ExpertStreamedLoadOptions lopts;
        lopts.skip_dense_tensor = [](std::string_view name) {
            return name == "per_layer_token_embd.weight";
        };
        auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

        Qwen4ExpMetalRunnerOptions ropts;
        ropts.no_shader_cache = true;
        ropts.max_chunk_tokens = 16;
        Qwen4ExpMetalRunner runner(pool, &ledger, ropts);

        const std::vector<std::int32_t> prefix = {1, 2, 3, 4};

        // Ground-truth M=1 greedy stream of 10 tokens.
        auto ref_state = runner.create_state(64, m1infer::metal::KvQuantType::F16);
        auto ref_logits = runner.eval_logits_f32(prefix, ref_state, 0);
        const std::int32_t first_tok = static_cast<std::int32_t>(argmax(ref_logits));
        std::vector<std::int32_t> expected;
        std::int32_t pending = first_tok;
        for (std::uint32_t step = 0; step < 10u; ++step) {
            const std::int32_t one[1] = {pending};
            const auto l = runner.eval_logits_f32(
                std::span<const std::int32_t>(one, 1), ref_state,
                static_cast<std::uint32_t>(prefix.size()) + step);
            const std::int32_t nxt = static_cast<std::int32_t>(argmax(l));
            expected.push_back(nxt);
            pending = nxt;
        }

        // Speculative run via Qwen4ExpDFlash2TargetAdapter + DFlash2Speculator.
        auto spec_state = runner.create_state(64, m1infer::metal::KvQuantType::F16);
        (void)runner.eval_logits_f32(prefix, spec_state, 0);

        CHECK(runner.nextn_enabled());
        Qwen4ExpDFlash2TargetAdapter adapter(runner, spec_state, /*max_verify_tokens=*/6u,
                                             &pool.expert_cache());
        // Attaching DFlash 2 must disable nextn MTP Head.
        CHECK_FALSE(runner.nextn_enabled());
        CHECK_FALSE(runner.has_nextn_body());

        ScriptedDraftBackend draft(/*max_k=*/5u);
        // Round 1: full accept of 5 tokens.
        draft.queue.push_back({expected[0], expected[1], expected[2], expected[3], expected[4]});
        // Round 2: partial accept (first 2 match, 3rd wrong) -> triggers ReplaySSM rollback.
        // Round 3+: empty draft -> fallback M=1.
        AdaptiveSpecConfig acfg = AdaptiveSpecConfig::dflash2_default();
        acfg.enabled = false;
        acfg.initial_k = 5;
        acfg.min_k = 5;
        acfg.max_k = 5;

        SuffixDrafterConfig scfg;
        scfg.max_k = 0; // force DFlash 2 rounds cleanly without accidental suffix match
        DFlash2Speculator spec(adapter, draft, acfg, scfg);
        spec.reset(prefix, first_tok);

        std::vector<std::int32_t> got;
        // Inject partial accept queue right before round 2 using exact expected tokens.
        auto r1 = spec.step(10u);
        got.insert(got.end(), r1.emitted.begin(), r1.emitted.end());
        CHECK(r1.used_dflash2);
        CHECK(r1.accepted == 5u);
        CHECK_FALSE(r1.rolled_back);

        // After round 1, pending token is expected[5].
        const std::int32_t wrong_tok = (expected[8] + 1) % static_cast<std::int32_t>(kVocab);
        draft.queue.push_back({expected[6], expected[7], wrong_tok});

        while (got.size() < expected.size()) {
            const std::uint32_t rem = static_cast<std::uint32_t>(expected.size() - got.size());
            auto r = spec.step(rem);
            REQUIRE_FALSE(r.emitted.empty());
            got.insert(got.end(), r.emitted.begin(), r.emitted.end());
        }

        REQUIRE(got.size() == expected.size());
        CHECK(got == expected);
        CHECK(spec.dflash2_rounds() >= 2u);
        CHECK(spec.fallback_rounds() >= 1u);
    }
    CHECK(ledger.reserved_bytes() == 0u);
}

TEST_CASE("qwen4exp deferred_miss_decode M=1 all-hit and forced miss fallback parity (#350)") {
    auto file = write_model("m1infer_qwen4exp_deferred_miss_m1_350", make_model());
    const auto pack = WeightPack::open(file.path);
    const std::vector<std::int32_t> prompt = {1, 2, 3, 4};

    auto run_m1 = [&](bool deferred, std::uint32_t min_streak,
                      std::uint64_t cache_bytes_cap,
                      std::vector<std::int32_t>& out_tokens,
                      std::vector<std::vector<float>>& out_logits,
                      std::uint32_t& out_passes,
                      std::uint32_t& out_fallbacks) {
        MemoryLedger ledger(13.5);
        {
            ExpertStreamedLoadOptions lopts;
            lopts.skip_dense_tensor = [](std::string_view name) {
                return name == "per_layer_token_embd.weight";
            };
            lopts.expert_cache_capacity_bytes_override = cache_bytes_cap;
            auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

            Qwen4ExpMetalRunnerOptions ropts;
            ropts.no_shader_cache = true;
            // Adaptive Mode-A activates at T >= 3 on this 4-expert/top-2
            // synthetic model (#360); keep prompt prefill in Mode-B chunks
            // so the warm all-hit decode test actually populates the cache.
            ropts.max_chunk_tokens = 2;
            ropts.deferred_miss_decode = deferred;
            ropts.min_miss_free_tokens = min_streak;
            Qwen4ExpMetalRunner runner(pool, &ledger, ropts);
            const auto init_snap = runner.snapshot();
            REQUIRE(init_snap.qwen4exp.has_value());
            CHECK(init_snap.qwen4exp->slot_table_gpu_bytes > 0u);
            CHECK(init_snap.qwen4exp->deferred_router_bytes > 0u);

            auto state = runner.create_state(64, m1infer::metal::KvQuantType::F16);
            auto logits = runner.eval_logits_f32(prompt, state, 0);
            std::int32_t tok = static_cast<std::int32_t>(argmax(logits));
            out_tokens.push_back(tok);
            out_logits.push_back(std::move(logits));

            // Record counters after cold prompt prefill so warm all-hit asserts
            // zero fallbacks during decode steps (forced-miss runs with a tiny
            // cache so misses fire during decode steps too).
            const auto before_snap = runner.snapshot();
            const std::uint32_t p_before = before_snap.deferred_miss_passes;
            const std::uint32_t f_before = before_snap.deferred_miss_fallbacks;
            for (std::uint32_t step = 0; step < 6u; ++step) {
                const std::int32_t one[1] = {tok};
                auto l = runner.eval_logits_f32(
                    std::span<const std::int32_t>(one, 1), state,
                    static_cast<std::uint32_t>(prompt.size()) + step);
                tok = static_cast<std::int32_t>(argmax(l));
                out_tokens.push_back(tok);
                out_logits.push_back(std::move(l));
            }
            const auto after_snap = runner.snapshot();
            out_passes = after_snap.deferred_miss_passes - p_before;
            out_fallbacks = after_snap.deferred_miss_fallbacks - f_before;
        }
        CHECK(ledger.reserved_bytes() == 0u);
    };

    // Determine one slot stride so we can force a tiny cache that triggers real misses.
    std::uint64_t tiny_cache_bytes = 0;
    {
        MemoryLedger probe_ledger(13.5);
        ExpertStreamedLoadOptions lopts;
        lopts.skip_dense_tensor = [](std::string_view name) {
            return name == "per_layer_token_embd.weight";
        };
        auto probe_pool = ExpertStreamedModelPool::load(pack, probe_ledger, lopts);
        // Hold fewer than half the experts across layers so routing misses reliably.
        tiny_cache_bytes = std::max<std::uint64_t>(
            probe_pool.slot_stride_bytes() * 4u,
            probe_pool.slot_stride_bytes() * (probe_pool.expert_count() / 2u));
    }

    // Reference: synchronous (deferred_miss_decode = false).
    std::vector<std::int32_t> ref_toks;
    std::vector<std::vector<float>> ref_logits;
    std::uint32_t ref_passes = 0, ref_fallbacks = 0;
    run_m1(false, 3u, 0u, ref_toks, ref_logits, ref_passes, ref_fallbacks);
    CHECK(ref_passes == 0u);
    CHECK(ref_fallbacks == 0u);

    // All-hit warm deferred-miss path (default cache holds all synthetic experts).
    std::vector<std::int32_t> def_toks;
    std::vector<std::vector<float>> def_logits;
    std::uint32_t def_passes = 0, def_fallbacks = 0;
    run_m1(true, 0u, 0u, def_toks, def_logits, def_passes, def_fallbacks);
    CHECK(def_passes > 0u);
    CHECK(def_fallbacks == 0u);
    REQUIRE(def_toks == ref_toks);
    for (std::size_t i = 0; i < ref_logits.size(); ++i) {
        CHECK(cosine(def_logits[i], ref_logits[i]) >= 0.9999f);
    }

    // Forced miss-fallback path: tiny cache with min_miss_free_tokens = 0 so
    // optimistic passes execute and hit real cache misses.
    std::vector<std::int32_t> miss_toks;
    std::vector<std::vector<float>> miss_logits;
    std::uint32_t miss_passes = 0, miss_fallbacks = 0;
    run_m1(true, 0u, tiny_cache_bytes, miss_toks, miss_logits, miss_passes, miss_fallbacks);
    CHECK(miss_passes > 0u);
    CHECK(miss_fallbacks > 0u);
    REQUIRE(miss_toks == ref_toks);
    for (std::size_t i = 0; i < ref_logits.size(); ++i) {
        CHECK(cosine(miss_logits[i], ref_logits[i]) >= 0.9999f);
    }
}

TEST_CASE("qwen4exp deferred_miss_decode warm small-M verify chaining with Replay Undo Log (#350)") {
    auto file = write_model("m1infer_qwen4exp_deferred_miss_batch_350", make_model());
    const auto pack = WeightPack::open(file.path);
    const std::vector<std::int32_t> prompt = {1, 2, 3, 4};

    std::uint64_t tiny_cache_bytes = 0;
    {
        MemoryLedger probe_ledger(13.5);
        ExpertStreamedLoadOptions lopts;
        lopts.skip_dense_tensor = [](std::string_view name) {
            return name == "per_layer_token_embd.weight";
        };
        auto probe_pool = ExpertStreamedModelPool::load(pack, probe_ledger, lopts);
        tiny_cache_bytes = std::max<std::uint64_t>(
            probe_pool.slot_stride_bytes() * 4u,
            probe_pool.slot_stride_bytes() * (probe_pool.expert_count() / 2u));
    }

    for (std::uint32_t M : {2u, 4u, 8u}) {
        CAPTURE(M);
        std::vector<std::int32_t> batch(M);
        for (std::uint32_t i = 0; i < M; ++i) batch[i] = static_cast<std::int32_t>((i + 5) % kVocab);

        auto run_verify = [&](bool deferred, std::uint64_t cache_bytes_cap,
                              std::vector<float>& out_logits,
                              std::vector<std::int32_t>& out_greedy,
                              std::uint32_t& out_passes,
                              std::uint32_t& out_fallbacks) {
            MemoryLedger ledger(13.5);
            {
                ExpertStreamedLoadOptions lopts;
                lopts.skip_dense_tensor = [](std::string_view name) {
                    return name == "per_layer_token_embd.weight";
                };
                lopts.expert_cache_capacity_bytes_override = cache_bytes_cap;
                auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

                Qwen4ExpMetalRunnerOptions ropts;
                ropts.no_shader_cache = true;
                ropts.max_chunk_tokens = 16;
                ropts.deferred_miss_decode = deferred;
                ropts.min_miss_free_tokens = 0u;
                Qwen4ExpMetalRunner runner(pool, &ledger, ropts);

                auto state = runner.create_state(64, m1infer::metal::KvQuantType::F16);
                if (cache_bytes_cap == 0u) {
                    // Adaptive Mode-A activates at T >= 3 on this 4-expert/top-2
                    // synthetic model (#360), so a 4-token prompt streams via
                    // the ring without warming the cache. Pre-warm via M=1
                    // Mode-B steps on a separate state for the warm all-hit
                    // verify assertion.
                    auto warm = runner.create_state(64, m1infer::metal::KvQuantType::F16);
                    for (std::uint32_t i = 0; i < prompt.size(); ++i) {
                        (void)runner.eval_logits_f32(
                            std::span<const std::int32_t>(&prompt[i], 1), warm, i);
                    }
                }
                (void)runner.eval_logits_f32(prompt, state, 0);

                Qwen4ExpDFlash2TargetAdapter adapter(runner, state, /*max_verify_tokens=*/M,
                                                     &pool.expert_cache());
                const auto before_snap = runner.snapshot();
                const std::uint32_t p_before = before_snap.deferred_miss_passes;
                const std::uint32_t f_before = before_snap.deferred_miss_fallbacks;
                adapter.forward_verify_batch(batch, static_cast<std::uint32_t>(prompt.size()));
                const auto after_snap = runner.snapshot();
                out_passes = after_snap.deferred_miss_passes - p_before;
                out_fallbacks = after_snap.deferred_miss_fallbacks - f_before;

                const auto ver_logits = adapter.last_batch_logits();
                REQUIRE(ver_logits.size() == static_cast<std::size_t>(M) * kVocab);
                out_logits.assign(ver_logits.begin(), ver_logits.end());
                out_greedy = adapter.greedy_rows(M);

                // Exercise Replay Undo Log rollback back to 1 accepted token and verify
                // the subsequent M=1 decode token and logits match cleanly.
                adapter.rollback_replay_to(1u);
                const std::int32_t next_tok[1] = {out_greedy[0]};
                const auto after_rb = runner.eval_logits_f32(
                    std::span<const std::int32_t>(next_tok, 1), state,
                    static_cast<std::uint32_t>(prompt.size()) + 1u);
                out_greedy.push_back(static_cast<std::int32_t>(argmax(after_rb)));
                out_logits.insert(out_logits.end(), after_rb.begin(), after_rb.end());
            }
            CHECK(ledger.reserved_bytes() == 0u);
        };

        std::vector<float> ref_logits;
        std::vector<std::int32_t> ref_greedy;
        std::uint32_t ref_passes = 0, ref_fallbacks = 0;
        run_verify(false, 0u, ref_logits, ref_greedy, ref_passes, ref_fallbacks);
        CHECK(ref_passes == 0u);

        // Warm all-hit small-M verify chaining.
        std::vector<float> def_logits;
        std::vector<std::int32_t> def_greedy;
        std::uint32_t def_passes = 0, def_fallbacks = 0;
        run_verify(true, 0u, def_logits, def_greedy, def_passes, def_fallbacks);
        CHECK(def_passes >= 1u);
        CHECK(def_fallbacks == 0u);
        CHECK(def_greedy == ref_greedy);
        CHECK(cosine(def_logits, ref_logits) >= 0.9999f);

        // Forced miss-fallback small-M verify path (tiny cache).
        std::vector<float> miss_logits;
        std::vector<std::int32_t> miss_greedy;
        std::uint32_t miss_passes = 0, miss_fallbacks = 0;
        run_verify(true, tiny_cache_bytes, miss_logits, miss_greedy, miss_passes, miss_fallbacks);
        CHECK(miss_passes >= 1u);
        CHECK(miss_fallbacks >= 1u);
        CHECK(miss_greedy == ref_greedy);
        CHECK(cosine(miss_logits, ref_logits) >= 0.9999f);
    }
}

TEST_CASE("qwen4exp Metal PLE prefill staging is reused FP16, ledger-tracked, parallel-identical, and leak-free (#369)") {
    auto file = write_model("m1infer_qwen4exp_metal_ple_staging_369", make_model());
    const auto pack = WeightPack::open(file.path);

    // T=64 single chunk exercises the parallel gather path (T >= 32).
    const std::vector<std::int32_t> prompt = token_seq(64);

    Qwen4ExpRunner oracle(pack);
    auto oracle_state = oracle.create_forward_state(256);
    const auto want = oracle.eval_logits_f32(prompt, oracle_state, 0);

    const auto bound = Qwen4ExpWeights::bind(pack);
    const auto* table = bound.find("per_layer_token_embd.weight");
    REQUIRE(table != nullptr);
    REQUIRE(table->n_dims >= 2);
    REQUIRE(table->dims[1] > 0);
    PleTableLayout layout;
    layout.path = pack.shard_path(table->shard);
    layout.file_offset = table->file_offset;
    layout.table_rows = table->dims[1];
    layout.row_bytes = table->byte_size / table->dims[1];
    layout.rows_per_block = 8;

    std::vector<float> reference;
    for (bool use_cache : {false, true}) {
        for (bool async_ple : {false, true}) {
            INFO("use_cache=" << use_cache << " async_ple=" << async_ple);
            MemoryLedger ledger(13.5);
            {
                ExpertStreamedLoadOptions lopts;
                lopts.skip_dense_tensor = [](std::string_view name) {
                    return name == "per_layer_token_embd.weight";
                };
                lopts.expert_cache_capacity_bytes_override = 1u << 20;
                auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

                Qwen4ExpMetalRunnerOptions ropts;
                ropts.no_shader_cache = true;
                ropts.max_chunk_tokens = 64;
                Qwen4ExpMetalRunner runner(pool, &ledger, ropts);
                runner.set_async_ple_gather(async_ple);
                CHECK(runner.snapshot().qwen4exp->ple_prefill_staging_reserved_bytes == 0u);

                const std::uint64_t capacity = layout.slot_bytes() * layout.block_count();
                std::vector<std::uint8_t> backing(static_cast<std::size_t>(capacity), 0);
                std::unique_ptr<PleTableCache> cache;
                if (use_cache) {
                    cache = std::make_unique<PleTableCache>(layout, backing.data(), capacity,
                                                             ledger);
                    runner.attach_ple_cache(cache.get());
                }

                auto state = runner.create_state(256, m1infer::metal::KvQuantType::F16);
                const auto got = runner.eval_logits_f32(prompt, state, 0);

                // The flat FP16 staging buffer + row table are allocated once,
                // ledger-accounted in Scratch, and sized for the whole chunk.
                const std::uint64_t want_staging =
                    page_align(64u * kPleDim * sizeof(std::uint16_t)) +
                    page_align(64u * kPleHeads * sizeof(std::uint64_t));
                const auto snap1 = runner.snapshot();
                REQUIRE(snap1.qwen4exp.has_value());
                CHECK(snap1.qwen4exp->ple_prefill_staging_reserved_bytes == want_staging);
                CHECK(ledger.usage(LedgerCategory::Scratch).reserved_bytes >= want_staging);
                const std::uint64_t allocs_after_first =
                    snap1.qwen4exp->ple_prefill_staging_allocations;
                CHECK(allocs_after_first > 0u);

                // A second chunk over a fresh state reuses the same storage:
                // zero new staging allocations, bitwise-identical logits.
                auto state2 = runner.create_state(256, m1infer::metal::KvQuantType::F16);
                const auto got2 = runner.eval_logits_f32(prompt, state2, 0);
                const auto snap2 = runner.snapshot();
                REQUIRE(snap2.qwen4exp.has_value());
                CHECK(snap2.qwen4exp->ple_prefill_staging_allocations == allocs_after_first);
                CHECK(snap2.qwen4exp->ple_prefill_staging_reserved_bytes == want_staging);
                REQUIRE(got2.size() == got.size());
                for (std::size_t i = 0; i < got.size(); ++i) CHECK(got2[i] == got[i]);

                // Tight parity vs the FP32 CPU oracle (the gathered rows now
                // round through FP16 staging), exact greedy top-1.
                REQUIRE(got.size() == want.size());
                const double cos = cosine(got, want);
                CHECK_MESSAGE(cos >= 0.9999, "cosine=" << cos);
                CHECK(argmax(got) == argmax(want));

                if (reference.empty()) {
                    reference = got;
                } else {
                    // Sync/async and cached/uncached gathers are bitwise
                    // identical: parallelism changes scheduling, not values.
                    REQUIRE(got.size() == reference.size());
                    for (std::size_t i = 0; i < got.size(); ++i) CHECK(got[i] == reference[i]);
                }

                if (use_cache) {
                    runner.attach_ple_cache(nullptr);
                    cache->trim(cache->stats().resident_bytes);
                    cache.reset();
                }
            }
            CHECK(ledger.reserved_bytes() == 0u);
        }
    }

    // A failed gather (mismatched cache geometry) drains the async worker,
    // leaves the staging buffer reusable, and releases everything on
    // destruction: 0 leaked Memory Ledger bytes on abort or destruction.
    {
        MemoryLedger ledger(13.5);
        {
            ExpertStreamedLoadOptions lopts;
            lopts.skip_dense_tensor = [](std::string_view name) {
                return name == "per_layer_token_embd.weight";
            };
            lopts.expert_cache_capacity_bytes_override = 1u << 20;
            auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

            Qwen4ExpMetalRunnerOptions ropts;
            ropts.no_shader_cache = true;
            ropts.max_chunk_tokens = 64;
            Qwen4ExpMetalRunner runner(pool, &ledger, ropts);
            runner.set_async_ple_gather(true);

            PleTableLayout bad = layout;
            bad.table_rows = layout.table_rows - 1;
            const std::uint64_t capacity = bad.slot_bytes() * bad.block_count();
            std::vector<std::uint8_t> backing(static_cast<std::size_t>(capacity), 0);
            PleTableCache cache(bad, backing.data(), capacity, ledger);
            runner.attach_ple_cache(&cache);

            auto state = runner.create_state(256, m1infer::metal::KvQuantType::F16);
            CHECK_THROWS_AS(runner.eval_logits_f32(prompt, state, 0), std::runtime_error);
            const std::uint64_t allocs_after_throw =
                runner.snapshot().qwen4exp->ple_prefill_staging_allocations;

            runner.attach_ple_cache(nullptr);
            auto state2 = runner.create_state(256, m1infer::metal::KvQuantType::F16);
            const auto got = runner.eval_logits_f32(prompt, state2, 0);
            CHECK(got.size() == want.size());
            CHECK(runner.snapshot().qwen4exp->ple_prefill_staging_allocations ==
                  allocs_after_throw);
            REQUIRE(got.size() == reference.size());
            for (std::size_t i = 0; i < got.size(); ++i) CHECK(got[i] == reference[i]);
        }
        CHECK(ledger.reserved_bytes(LedgerCategory::Weights) == 0u);
        CHECK(ledger.reserved_bytes(LedgerCategory::Caches) == 0u);
        CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) == 0u);
        CHECK(ledger.reserved_bytes(LedgerCategory::PrefixState) == 0u);
        CHECK(ledger.reserved_bytes() == 0u);
    }
}

TEST_CASE("qwen4exp Metal async PLE gather is bit-identical to sync across decode, verify, rollback, and cache (#354)") {
    auto file = write_model("m1infer_qwen4exp_metal_async_ple_354", make_model());
    const auto pack = WeightPack::open(file.path);

    const std::vector<std::int32_t> prompt = {1, 2, 3, 4, 5, 6};
    const auto decode_toks = token_seq(4, 10);

    const auto bound = Qwen4ExpWeights::bind(pack);
    const auto* table = bound.find("per_layer_token_embd.weight");
    REQUIRE(table != nullptr);
    REQUIRE(table->n_dims >= 2);
    REQUIRE(table->dims[1] > 0);
    PleTableLayout layout;
    layout.path = pack.shard_path(table->shard);
    layout.file_offset = table->file_offset;
    layout.table_rows = table->dims[1];
    layout.row_bytes = table->byte_size / table->dims[1];
    layout.rows_per_block = 8;

    auto run_trace = [&](bool async_ple, bool use_cache, std::vector<float>& out_logits,
                         std::uint64_t& out_jobs) {
        MemoryLedger ledger(13.5);
        {
            ExpertStreamedLoadOptions lopts;
            lopts.skip_dense_tensor = [](std::string_view name) {
                return name == "per_layer_token_embd.weight";
            };
            auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

            Qwen4ExpMetalRunnerOptions ropts;
            ropts.no_shader_cache = true;
            ropts.max_chunk_tokens = 16;
            ropts.deferred_miss_decode = true;
            ropts.min_miss_free_tokens = 0u;
            Qwen4ExpMetalRunner runner(pool, &ledger, ropts);
            runner.set_async_ple_gather(async_ple);
            CHECK(runner.async_ple_gather() == async_ple);

            const std::uint64_t capacity = layout.slot_bytes() * layout.block_count();
            std::vector<std::uint8_t> backing(static_cast<std::size_t>(capacity), 0);
            std::unique_ptr<PleTableCache> cache;
            if (use_cache) {
                cache = std::make_unique<PleTableCache>(layout, backing.data(), capacity, ledger);
                runner.attach_ple_cache(cache.get());
            }

            // 1. Cold prefill + M=1 decode steps.
            auto state = runner.create_state(128, m1infer::metal::KvQuantType::F16);
            auto prefill_logits = runner.eval_logits_f32(prompt, state, 0);
            out_logits.assign(prefill_logits.begin(), prefill_logits.end());

            std::uint32_t pos = static_cast<std::uint32_t>(prompt.size());
            for (std::int32_t tok : decode_toks) {
                const std::int32_t one[1] = {tok};
                auto d_logits = runner.eval_logits_f32(
                    std::span<const std::int32_t>(one, 1), state, pos);
                out_logits.insert(out_logits.end(), d_logits.begin(), d_logits.end());
                ++pos;
            }

            // 2. M=2, 4, 8 speculative verify + Replay Undo Log rollback.
            for (std::uint32_t M : {2u, 4u, 8u}) {
                auto vstate = runner.create_state(128, m1infer::metal::KvQuantType::F16);
                (void)runner.eval_logits_f32(prompt, vstate, 0);
                Qwen4ExpDFlash2TargetAdapter adapter(runner, vstate, /*max_verify_tokens=*/M,
                                                     &pool.expert_cache());
                const auto batch = token_seq(M, 20 + M);
                adapter.forward_verify_batch(batch, static_cast<std::uint32_t>(prompt.size()));
                const auto vlogits = adapter.last_batch_logits();
                REQUIRE(vlogits.size() == static_cast<std::size_t>(M) * kVocab);
                out_logits.insert(out_logits.end(), vlogits.begin(), vlogits.end());

                adapter.rollback_replay_to(1u);
                const std::int32_t next_tok[1] = {batch[0]};
                const auto after_rb = runner.eval_logits_f32(
                    std::span<const std::int32_t>(next_tok, 1), vstate,
                    static_cast<std::uint32_t>(prompt.size()) + 1u);
                out_logits.insert(out_logits.end(), after_rb.begin(), after_rb.end());
            }

            out_jobs = runner.snapshot().qwen4exp->async_ple_gather_jobs;
            if (use_cache) {
                runner.attach_ple_cache(nullptr);
                cache->trim(cache->stats().resident_bytes);
                cache.reset();
            }
        }
        CHECK(ledger.reserved_bytes(LedgerCategory::Weights) == 0u);
        CHECK(ledger.reserved_bytes(LedgerCategory::Caches) == 0u);
        CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) == 0u);
        CHECK(ledger.reserved_bytes(LedgerCategory::PrefixState) == 0u);
        CHECK(ledger.reserved_bytes() == 0u);
    };

    for (bool use_cache : {false, true}) {
        INFO("use_cache=" << use_cache);
        std::vector<float> sync_logits;
        std::uint64_t sync_jobs = 0;
        run_trace(/*async_ple=*/false, use_cache, sync_logits, sync_jobs);
        CHECK(sync_jobs == 0u);

        std::vector<float> async_logits;
        std::uint64_t async_jobs = 0;
        run_trace(/*async_ple=*/true, use_cache, async_logits, async_jobs);
        CHECK(async_jobs > 0u);

        REQUIRE(async_logits.size() == sync_logits.size());
        for (std::size_t i = 0; i < sync_logits.size(); ++i) {
            CHECK(async_logits[i] == sync_logits[i]);
        }
    }
}

TEST_CASE("qwen4exp Metal supports opt-in decode-only Decoupled Renormalization (#355)") {
    auto file = write_model("m1infer_qwen4exp_metal_moe_topk", make_model());
    const auto pack = WeightPack::open(file.path);

    const std::vector<std::int32_t> prompt = {1, 2, 3};
    const std::vector<std::int32_t> decode_tok = {4};

    auto run_with = [&](const MoeTopKConfig& moe_cfg, bool deferred,
                        std::vector<float>& out_prefill, std::vector<float>& out_decode,
                        std::uint32_t& out_decode_passes) {
        MemoryLedger ledger(13.5);
        ExpertStreamedLoadOptions lopts;
        lopts.skip_dense_tensor = [](std::string_view name) {
            return name == "per_layer_token_embd.weight";
        };
        auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

        Qwen4ExpMetalRunnerOptions ropts;
        ropts.no_shader_cache = true;
        ropts.max_chunk_tokens = 16;
        ropts.deferred_miss_decode = deferred;
        ropts.min_miss_free_tokens = 0u;
        ropts.moe_topk = moe_cfg;
        Qwen4ExpMetalRunner runner(pool, &ledger, ropts);

        auto state = runner.create_state(64, m1infer::metal::KvQuantType::F16);
        out_prefill = runner.eval_logits_f32(prompt, state, 0);
        const std::uint32_t p_before = runner.snapshot().deferred_miss_passes;
        out_decode = runner.eval_logits_f32(decode_tok, state,
                                            static_cast<std::uint32_t>(prompt.size()));
        out_decode_passes = runner.snapshot().deferred_miss_passes - p_before;
    };

    // Mutual exclusion is enforced loudly at runner construction.
    {
        MemoryLedger ledger(13.5);
        ExpertStreamedLoadOptions lopts;
        lopts.skip_dense_tensor = [](std::string_view name) {
            return name == "per_layer_token_embd.weight";
        };
        auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
        Qwen4ExpMetalRunnerOptions bad_opts;
        bad_opts.no_shader_cache = true;
        bad_opts.moe_topk.top_k = 1;
        bad_opts.moe_topk.top_p = 0.5f;
        CHECK_THROWS_AS(Qwen4ExpMetalRunner(pool, &ledger, bad_opts), std::invalid_argument);
    }

    // Baseline: default (lossless k_train = 2) on sync path.
    std::vector<float> base_prefill, base_decode;
    std::uint32_t base_passes = 0;
    run_with(MoeTopKConfig{}, /*deferred=*/false, base_prefill, base_decode, base_passes);
    CHECK(base_passes == 0u);

    // Default edge-layer protection (protect_edge_layers = 2) keeps all 2 layers
    // at full k_train even when top_k = 1 is requested.
    MoeTopKConfig edge_cfg;
    edge_cfg.top_k = 1;
    edge_cfg.protect_edge_layers = 2;
    std::vector<float> edge_sync_prefill, edge_sync_decode;
    std::uint32_t edge_sync_passes = 0;
    run_with(edge_cfg, /*deferred=*/false, edge_sync_prefill, edge_sync_decode, edge_sync_passes);
    CHECK(edge_sync_passes == 0u);
    CHECK(edge_sync_prefill == base_prefill);
    CHECK(edge_sync_decode == base_decode);

    std::vector<float> edge_prefill, edge_decode;
    std::uint32_t edge_passes = 0;
    run_with(edge_cfg, /*deferred=*/true, edge_prefill, edge_decode, edge_passes);
    CHECK(edge_passes >= 1u);
    CHECK(cosine(edge_prefill, base_prefill) >= 0.99999f);
    CHECK(cosine(edge_decode, base_decode) >= 0.9999f);

    // Active-k pruning (protect_edge_layers = 0, top_k = 1):
    // - prefill (M = 3) stays lossless at full k_train;
    // - decode (M = 1) prunes the tail expert via Decoupled Renormalization;
    // - deferred-miss decode matches sync decode closely.
    MoeTopKConfig prune_cfg;
    prune_cfg.top_k = 1;
    prune_cfg.protect_edge_layers = 0;
    std::vector<float> sync_prefill, sync_decode;
    std::uint32_t sync_passes = 0;
    run_with(prune_cfg, /*deferred=*/false, sync_prefill, sync_decode, sync_passes);
    CHECK(sync_passes == 0u);
    CHECK(sync_prefill == base_prefill);

    float max_decode_diff = 0.0f;
    for (std::size_t i = 0; i < base_decode.size(); ++i) {
        max_decode_diff = std::max(max_decode_diff, std::fabs(sync_decode[i] - base_decode[i]));
    }
    // Same sync path as base_decode; any nonzero delta comes strictly from
    // dropping the tail expert under Decoupled Renormalization (synthetic
    // weights yield small logits, ~3.5e-5 max delta).
    CHECK(max_decode_diff > 1e-6f);

    std::vector<float> def_prefill, def_decode;
    std::uint32_t def_passes = 0;
    run_with(prune_cfg, /*deferred=*/true, def_prefill, def_decode, def_passes);
    CHECK(def_passes >= 1u);
    CHECK(cosine(def_prefill, base_prefill) >= 0.99999f);
    CHECK(cosine(def_decode, sync_decode) >= 0.9999f);

    // Dynamic --moe-top-p bypasses deferred-miss on single-token decode and keeps
    // prefill lossless.
    MoeTopKConfig topp_cfg;
    topp_cfg.top_p = 0.5f;
    topp_cfg.k_min = 1;
    topp_cfg.protect_edge_layers = 0;
    std::vector<float> topp_prefill, topp_decode;
    std::uint32_t topp_passes = 0;
    run_with(topp_cfg, /*deferred=*/true, topp_prefill, topp_decode, topp_passes);
    CHECK(topp_passes == 0u);
    CHECK(cosine(topp_prefill, base_prefill) >= 0.99999f);
}

// #362: Mode-B IQ4_NL admissions complete SoA repacking on background I/O
// workers (enable_soa_repack=true) before the GPU consumes the slot. The
// result must match the synchronous AoS path (soa disabled) at
// cosine >= 0.9999 with exact greedy top-1, on both the cold admission pass
// and a warm continuation that reads the repacked slots. Destruction after
// the run must drain every background repack and release the whole ledger.
TEST_CASE("qwen4exp Mode-B IQ4_NL background SoA repack matches synchronous AoS path (#362)") {
    auto file = write_model("m1infer_qwen4exp_metal_modeb_soa", make_model(GgmlType::IQ4_NL));
    const auto pack = WeightPack::open(file.path);

    Qwen4ExpRunner oracle(pack);
    auto oracle_state = oracle.create_forward_state(256);
    const std::vector<std::int32_t> prompt = {1, 2, 3, 4, 5};
    const std::vector<std::int32_t> more = {6, 7, 8};
    const auto want_cold = oracle.eval_logits_f32(prompt, oracle_state, 0);
    const auto want_warm =
        oracle.eval_logits_f32(more, oracle_state, static_cast<std::uint32_t>(prompt.size()));

    auto run_one = [&](bool soa_enabled, std::vector<float>& cold, std::vector<float>& warm) {
        MemoryLedger ledger(13.5);
        {
            ExpertStreamedLoadOptions lopts;
            lopts.skip_dense_tensor = [](std::string_view name) {
                return name == "per_layer_token_embd.weight";
            };
            lopts.expert_cache_capacity_bytes_override = 1u << 20;
            lopts.enable_soa_repack = soa_enabled;
            auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
            CHECK(pool.soa_repack_enabled() == soa_enabled);
            CHECK(pool.layer_uses_iq4_nl(0));

            Qwen4ExpMetalRunnerOptions ropts;
            ropts.no_shader_cache = true;
            // Adaptive Mode-A activates at T >= 3 on this 4-expert/top-2
            // synthetic model (#360); cap chunks at 2 so every chunk runs
            // Mode-B and triggers background SoA repack on admission.
            ropts.max_chunk_tokens = 2;
            Qwen4ExpMetalRunner runner(pool, &ledger, ropts);
            auto state = runner.create_state(256, m1infer::metal::KvQuantType::F16);

            cold = runner.eval_logits_f32(prompt, state, 0);
            CHECK(pool.expert_cache().resident_count() > 0u); // admissions happened
            warm = runner.eval_logits_f32(more, state, static_cast<std::uint32_t>(prompt.size()));
        }
        // Runner + pool destruction drained all background repacks cleanly.
        CHECK(ledger.reserved_bytes() == 0u);
    };

    std::vector<float> aos_cold, aos_warm, soa_cold, soa_warm;
    run_one(false, aos_cold, aos_warm); // synchronous AoS reference path
    run_one(true, soa_cold, soa_warm);  // background I/O-worker SoA repack

    REQUIRE(aos_cold.size() == soa_cold.size());
    REQUIRE(aos_warm.size() == soa_warm.size());
    CHECK(argmax(soa_cold) == argmax(aos_cold));
    CHECK(argmax(soa_warm) == argmax(aos_warm));
    CHECK(cosine(soa_cold, aos_cold) >= 0.9999);
    CHECK(cosine(soa_warm, aos_warm) >= 0.9999);

    // Both paths also track the CPU oracle on the same IQ4_NL weights.
    CHECK(argmax(soa_cold) == argmax(want_cold));
    CHECK(argmax(soa_warm) == argmax(want_warm));
    CHECK(cosine(soa_cold, want_cold) >= 0.999);
    CHECK(cosine(soa_warm, want_warm) >= 0.999);
}

// #360: wire the shared adaptive Mode-A policy (plan_adaptive_mode_a) and
// proportional elastic Prefill Staging Ring sizing into Qwen4ExpMetalRunner.
// Synthetic geometry is N=4 experts, top_k=2, so the policy threshold is T=3:
// T=2 stays Mode-B (misses admitted to the Expert Cache), while T=16, 64, 128,
// and 256 take Mode-A (ring-only, cache untouched).
TEST_CASE("qwen4exp adaptive Mode-A (#360): elastic parity, chunk invariance, and clean release") {
    auto file = write_model("m1infer_qwen4exp_metal_adaptive_mode_a", make_model());
    const auto pack = WeightPack::open(file.path);
    const auto cfg = Qwen4ExpConfig::from_weight_pack(pack);
    REQUIRE(cfg.n_experts == kExperts);
    REQUIRE(cfg.top_k_experts == 2u);
    REQUIRE(plan_adaptive_mode_a(2u, cfg.n_experts, cfg.top_k_experts, cfg.n_experts)
                .use_mode_a == false);
    REQUIRE(plan_adaptive_mode_a(16u, cfg.n_experts, cfg.top_k_experts, cfg.n_experts)
                .use_mode_a);

    // One F32 expert slot: gate + up + down = 3 * kD * kExpertFF * 4 bytes.
    const std::uint64_t slot_bytes = 3ULL * kD * kExpertFF * sizeof(float);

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
        RunResult result;
        {
            ExpertStreamedLoadOptions lopts;
            lopts.skip_dense_tensor = [](std::string_view name) {
                return name == "per_layer_token_embd.weight";
            };
            lopts.elastic_staging = elastic;
            // Elastic double-buffered Mode-A borrows up to 2 * kExperts slots;
            // keep the cache deep enough that borrowing never thins the ring.
            lopts.expert_cache_capacity_bytes_override =
                elastic ? 16ULL * slot_bytes : 8ULL * slot_bytes;
            auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
            REQUIRE(pool.is_loaded());
            CHECK(pool.elastic_staging() == elastic);

            Qwen4ExpMetalRunnerOptions ropts;
            ropts.no_shader_cache = true;
            ropts.max_chunk_tokens = max_chunk;
            Qwen4ExpMetalRunner runner(pool, &ledger, ropts);

            std::vector<std::int32_t> tokens(n_tokens);
            for (std::uint32_t i = 0; i < n_tokens; ++i) {
                tokens[i] = static_cast<std::int32_t>(i % kVocab);
            }
            auto state = runner.create_state(512, m1infer::metal::KvQuantType::F16);
            result.logits = runner.eval_logits_f32(tokens, state, 0);
            result.borrowed_after = pool.expert_cache().borrowed_slot_count();
            result.resident_after = pool.expert_cache().resident_count();

            // Determinism on the same runner/pool: fresh state reproduces
            // logits and releases every borrowed slot. Above 256 total routed
            // pairs (n_tokens * top_k > 256), moe_count_and_bin orders
            // sorted_pairs with device atomics, so compare with cosine >= 0.999
            // and exact top-1 rather than bitwise equality.
            auto state2 = runner.create_state(512, m1infer::metal::KvQuantType::F16);
            const auto logits2 = runner.eval_logits_f32(tokens, state2, 0);
            if (n_tokens * cfg.top_k_experts <= 256u) {
                CHECK(logits2 == result.logits);
            } else {
                CHECK(cosine(logits2, result.logits) >= 0.999);
                CHECK(argmax(logits2) == argmax(result.logits));
            }
            CHECK(pool.expert_cache().borrowed_slot_count() == 0u);
        }
        CHECK(ledger.reserved_bytes() == 0u);
        return result;
    };

    for (std::uint32_t t : {2u, 16u, 64u, 128u, 256u}) {
        const RunResult ref = run_once(/*elastic=*/false, t, t);
        const RunResult got = run_once(/*elastic=*/true, t, t);
        CHECK(got.borrowed_after == 0u);
        const double parity_tol = (t * cfg.top_k_experts <= 256u) ? 0.9999 : 0.999;
        CHECK(cosine(got.logits, ref.logits) >= parity_tol);
        CHECK(argmax(got.logits) == argmax(ref.logits));
        if (t >= 16u) {
            // Mode-A: ring-only streaming admits nothing to the Expert Cache.
            CHECK(ref.resident_after == 0u);
            CHECK(got.resident_after == 0u);
        } else {
            // Mode-B below the adaptive threshold admits misses.
            CHECK(got.resident_after > 0u);
        }
    }

    // Chunk-boundary invariance under the adaptive policy (elastic):
    // 16-token chunks vs one 64/128/256-token chunk, exact top-1.
    for (std::uint32_t t : {64u, 128u, 256u}) {
        const RunResult single = run_once(/*elastic=*/true, t, t);
        const RunResult chunked = run_once(/*elastic=*/true, t, 16u);
        const double cos = cosine(chunked.logits, single.logits);
        const double tol = (t * cfg.top_k_experts <= 256u) ? 0.9999 : 0.999;
        INFO("adaptive chunk 16 vs " << t << ": cosine=" << cos);
        CHECK(cos >= tol);
        CHECK(argmax(chunked.logits) == argmax(single.logits));
        CHECK(chunked.borrowed_after == 0u);
    }

    // Abort seam (elastic): stop mid-prefill between chunks and also trigger
    // an invalid-start_pos exception; borrowed slots must always return to 0.
    {
        MemoryLedger ledger(13.5);
        {
            ExpertStreamedLoadOptions lopts;
            lopts.skip_dense_tensor = [](std::string_view name) {
                return name == "per_layer_token_embd.weight";
            };
            lopts.elastic_staging = true;
            lopts.expert_cache_capacity_bytes_override = 16ULL * slot_bytes;
            auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
            REQUIRE(pool.is_loaded());

            Qwen4ExpMetalRunnerOptions ropts;
            ropts.no_shader_cache = true;
            ropts.max_chunk_tokens = 16;
            Qwen4ExpMetalRunner runner(pool, &ledger, ropts);

            std::vector<std::int32_t> tokens(64);
            for (std::uint32_t i = 0; i < tokens.size(); ++i) {
                tokens[i] = static_cast<std::int32_t>(i % kVocab);
            }
            auto state = runner.create_state(512, m1infer::metal::KvQuantType::F16);
            (void)runner.eval_logits_f32(
                std::span<const std::int32_t>(tokens.data(), 16), state, 0);
            CHECK(pool.expert_cache().borrowed_slot_count() == 0u);
            CHECK(pool.expert_cache().resident_count() == 0u);

            // Second chunk then stop (remaining chunks never issued).
            (void)runner.eval_logits_f32(
                std::span<const std::int32_t>(tokens.data() + 16, 16), state, 16);
            CHECK(pool.expert_cache().borrowed_slot_count() == 0u);
            CHECK(pool.expert_cache().resident_count() == 0u);

            // Error abort path: mismatched start_pos throws cleanly.
            CHECK_THROWS_AS(
                (void)runner.eval_logits_f32(
                    std::span<const std::int32_t>(tokens.data() + 32, 16), state, 0),
                std::invalid_argument);
            CHECK(pool.expert_cache().borrowed_slot_count() == 0u);
        }
        CHECK(ledger.reserved_bytes() == 0u);
    }
}

// #366: Mode-A cross-layer prefetch on Qwen4 (IQ4_NL experts) repacks staged
// experts from AoS to coalesced SoA on background I/O workers and dispatches
// gather-GEMM with staging_is_soa=true, with zero extra Memory Ledger bytes,
// cosine >= 0.9999 parity, exact greedy top-1, and clean drain on unload.
TEST_CASE("qwen4exp Mode-A IQ4_NL async staging SoA repack parity and abort drain (#366)") {
    auto file = write_model("m1infer_qwen4exp_metal_modea_soa_366", make_model(GgmlType::IQ4_NL));
    const auto pack = WeightPack::open(file.path);

    std::vector<std::int32_t> prompt(256);
    for (std::size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = static_cast<std::int32_t>(i % 12);
    }

    auto run_one = [&](bool soa_enabled, std::vector<float>& logits,
                       std::uint64_t& reserved_after_load, std::uint64_t& stride_out) {
        MemoryLedger ledger(13.5);
        {
            ExpertStreamedLoadOptions lopts;
            lopts.skip_dense_tensor = [](std::string_view name) {
                return name == "per_layer_token_embd.weight";
            };
            // Tiny cache forces uncached IQ4_NL experts through Mode-A staging ring.
            lopts.expert_cache_capacity_bytes_override = 160u * 1024u;
            lopts.enable_soa_repack = soa_enabled;
            auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
            CHECK(pool.soa_repack_enabled() == soa_enabled);
            CHECK(pool.layer_uses_iq4_nl(0));
            stride_out = pool.slot_stride_bytes();
            reserved_after_load = ledger.reserved_bytes();

            Qwen4ExpMetalRunnerOptions ropts;
            ropts.no_shader_cache = true;
            ropts.max_chunk_tokens = 256; // Mode-A cross-layer prefetch
            ropts.kv_type = m1infer::metal::KvQuantType::Q8_0;
            ropts.prefix_pool_pages = 16;
            Qwen4ExpMetalRunner runner(pool, &ledger, ropts);
            auto state = runner.create_state(512, m1infer::metal::KvQuantType::Q8_0);

            logits = runner.eval_logits_f32(prompt, state, 0);

            // Simulate mid-prefill abort + immediate unload drain.
            auto abort_state = runner.create_state(512, m1infer::metal::KvQuantType::Q8_0);
            int calls = 0;
            Qwen4ExpWarmOptions wopts;
            wopts.branch_id = 1;
            wopts.chunk_tokens = 256;
            wopts.should_abort = [&]() { return ++calls >= 1; };
            const auto res = runner.prefill_warm(prompt, abort_state, wopts);
            CHECK(res.aborted);
        }
        CHECK(ledger.reserved_bytes() == 0u);
    };

    std::vector<float> aos_logits, soa_logits;
    std::uint64_t aos_reserved = 0, soa_reserved = 0;
    std::uint64_t aos_stride = 0, soa_stride = 0;
    run_one(false, aos_logits, aos_reserved, aos_stride);
    run_one(true, soa_logits, soa_reserved, soa_stride);

    CHECK(soa_stride == aos_stride);
    CHECK(soa_reserved == aos_reserved); // zero additional Memory Ledger bytes
    REQUIRE(aos_logits.size() == soa_logits.size());
    CHECK(argmax(soa_logits) == argmax(aos_logits));
    CHECK(cosine(soa_logits, aos_logits) >= 0.9999);
}

// #364: extend MTLSharedEvent Wave 1/Wave 2 overlap to medium Mode-B turns
// (T = 9 up to the adaptive Mode-A cutoff) on Qwen4-35B-A3B while preserving
// Hyper-Connection streams, PLE state, and Prefix Checkpoint compatibility.
TEST_CASE("qwen4exp medium Mode-B split-wave overlap (T=9,16,32,48) matches AoS parity (#364)") {
    constexpr std::uint32_t kBigExperts = 256;
    constexpr std::uint32_t kBigTopK = 8;
    constexpr std::uint32_t kBigVocab = 64;

    auto file = write_model("m1infer_qwen4exp_metal_split_wave_364",
                            make_model(GgmlType::IQ4_NL, kBigExperts, kBigVocab),
                            kBigExperts, kBigTopK);
    auto pack = m1infer::weights::WeightPack::open(file.path);
    const auto cfg = Qwen4ExpConfig::from_weight_pack(pack);
    REQUIRE(cfg.n_experts == kBigExperts);
    REQUIRE(cfg.top_k_experts == kBigTopK);
    for (std::uint32_t t : {9u, 16u, 32u, 48u}) {
        REQUIRE_FALSE(plan_adaptive_mode_a(t, kBigExperts, kBigTopK, kBigExperts).use_mode_a);
    }

    // One IQ4_NL expert slot (gate + up + down) with alignment headroom.
    const std::uint64_t slot_bytes =
        3ULL * ((static_cast<std::uint64_t>(kD) * kExpertFF / 32u) * 18u + 256u);

    auto make_tokens = [](std::uint32_t n, std::uint32_t offset = 0) {
        std::vector<std::int32_t> tokens(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            tokens[i] = static_cast<std::int32_t>((i * 7u + offset) % kBigVocab);
        }
        return tokens;
    };

    for (std::uint32_t t : {9u, 16u, 32u, 48u}) {
        CAPTURE(t);
        MemoryLedger soa_ledger(13.5), ref_ledger(13.5);
        ExpertStreamedLoadOptions soa_lopts, ref_lopts;
        soa_lopts.enable_soa_repack = true;
        ref_lopts.enable_soa_repack = false;
        auto skip_ple = [](std::string_view name) {
            return name == "per_layer_token_embd.weight";
        };
        soa_lopts.skip_dense_tensor = skip_ple;
        ref_lopts.skip_dense_tensor = skip_ple;
        // Full capacity for all 2 * 256 experts so admitted experts stay
        // resident for all-hit and mixed hit/miss follow-up turns.
        soa_lopts.expert_cache_capacity_bytes_override = 640ULL * slot_bytes;
        ref_lopts.expert_cache_capacity_bytes_override = 640ULL * slot_bytes;
        auto soa_pool = ExpertStreamedModelPool::load(pack, soa_ledger, soa_lopts);
        auto ref_pool = ExpertStreamedModelPool::load(pack, ref_ledger, ref_lopts);
        REQUIRE(soa_pool.is_loaded());
        REQUIRE(ref_pool.is_loaded());

        Qwen4ExpMetalRunnerOptions ropts;
        ropts.no_shader_cache = true;
        ropts.max_chunk_tokens = 64;
        auto soa_runner = std::make_unique<Qwen4ExpMetalRunner>(soa_pool, &soa_ledger, ropts);
        auto ref_runner = std::make_unique<Qwen4ExpMetalRunner>(ref_pool, &ref_ledger, ropts);

        // 1. All-miss cold turn: Wave 1 runs shared expert while Wave 2 loads
        //    and repacks misses; zero split-wave dispatches (no cached hits).
        const auto cold_tokens = make_tokens(t, 0u);
        auto soa_st_cold = soa_runner->create_state(512, m1infer::metal::KvQuantType::F16);
        auto ref_st_cold = ref_runner->create_state(512, m1infer::metal::KvQuantType::F16);
        const auto soa_cold = soa_runner->eval_logits_f32(cold_tokens, soa_st_cold, 0);
        const auto ref_cold = ref_runner->eval_logits_f32(cold_tokens, ref_st_cold, 0);
        CHECK(soa_runner->snapshot().mode_b_split_wave_dispatches == 0u);
        CHECK(soa_pool.expert_cache().stats().inserts > 0u);
        CHECK(cosine(soa_cold, ref_cold) >= 0.9999);
        CHECK(argmax(soa_cold) == argmax(ref_cold));

        // 2. All-hit warm turn on the same tokens: warm-hit collapse, zero
        //    split-wave dispatches, zero new inserts.
        const std::uint64_t inserts_before_warm = soa_pool.expert_cache().stats().inserts;
        auto soa_st_warm = soa_runner->create_state(512, m1infer::metal::KvQuantType::F16);
        auto ref_st_warm = ref_runner->create_state(512, m1infer::metal::KvQuantType::F16);
        const auto soa_warm = soa_runner->eval_logits_f32(cold_tokens, soa_st_warm, 0);
        const auto ref_warm = ref_runner->eval_logits_f32(cold_tokens, ref_st_warm, 0);
        CHECK(soa_runner->snapshot().mode_b_split_wave_dispatches == 0u);
        CHECK(soa_pool.expert_cache().stats().inserts == inserts_before_warm);
        CHECK(cosine(soa_warm, ref_warm) >= 0.9999);
        CHECK(argmax(soa_warm) == argmax(ref_warm));

        // 3. Mixed hit/miss turn: shifted tokens so some experts hit cache and
        //    others miss. Must overlap Wave 1/Wave 2 and match AoS reference
        //    with cosine >= 0.9999 and exact greedy top-1.
        const auto mixed_tokens = make_tokens(t, 19u);
        const std::uint64_t splits_before = soa_runner->snapshot().mode_b_split_wave_dispatches;
        const std::uint64_t inserts_before_mixed = soa_pool.expert_cache().stats().inserts;
        auto soa_st_mixed = soa_runner->create_state(512, m1infer::metal::KvQuantType::F16);
        auto ref_st_mixed = ref_runner->create_state(512, m1infer::metal::KvQuantType::F16);
        const auto soa_mixed = soa_runner->eval_logits_f32(mixed_tokens, soa_st_mixed, 0);
        const auto ref_mixed = ref_runner->eval_logits_f32(mixed_tokens, ref_st_mixed, 0);
        CHECK(soa_pool.expert_cache().stats().inserts > inserts_before_mixed);
        CHECK(soa_runner->snapshot().mode_b_split_wave_dispatches > splits_before);
        CHECK(cosine(soa_mixed, ref_mixed) >= 0.9999);
        CHECK(argmax(soa_mixed) == argmax(ref_mixed));

        soa_runner.reset();
        ref_runner.reset();
        soa_pool.unload();
        ref_pool.unload();
        CHECK(soa_ledger.reserved_bytes() == 0u);
        CHECK(ref_ledger.reserved_bytes() == 0u);
    }
}

// #373: Mode-A Prefill Staging Ring SoA repack and staging_is_soa are gated on
// chunk size T >= 512 so medium Mode-A turns (T < 512) keep AoS staging while
// large chunks (T >= 512) repack staged experts to coalesced SoA.
TEST_CASE("qwen4exp gates Mode-A staging SoA repack on T >= 512 (#373)") {
    auto file = write_model("m1infer_qwen4exp_metal_gate_373", make_model(GgmlType::IQ4_NL));
    const auto pack = WeightPack::open(file.path);

    for (std::uint32_t chunk_t : {256u, 512u}) {
        CAPTURE(chunk_t);
        std::vector<std::int32_t> prompt(chunk_t);
        for (std::uint32_t i = 0; i < chunk_t; ++i) {
            prompt[i] = static_cast<std::int32_t>(i % 12u);
        }

        auto run_one = [&](bool soa_enabled, std::vector<float>& logits,
                           std::uint64_t& soa_dispatches, std::uint64_t& aos_dispatches) {
            MemoryLedger ledger(13.5);
            {
                ExpertStreamedLoadOptions lopts;
                lopts.skip_dense_tensor = [](std::string_view name) {
                    return name == "per_layer_token_embd.weight";
                };
                lopts.expert_cache_capacity_bytes_override = 160u * 1024u;
                lopts.enable_soa_repack = soa_enabled;
                auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

                Qwen4ExpMetalRunnerOptions ropts;
                ropts.no_shader_cache = true;
                ropts.max_chunk_tokens = chunk_t;
                ropts.kv_type = m1infer::metal::KvQuantType::Q8_0;
                ropts.prefix_pool_pages = 16;
                Qwen4ExpMetalRunner runner(pool, &ledger, ropts);
                auto state = runner.create_state(chunk_t + 64u, m1infer::metal::KvQuantType::Q8_0);
                logits = runner.eval_logits_f32(prompt, state, 0);
                const auto snap = runner.snapshot();
                soa_dispatches = snap.mode_a_staging_soa_dispatches;
                aos_dispatches = snap.mode_a_staging_aos_dispatches;
            }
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
        REQUIRE(soa_logits.size() == ref_logits.size());
        CHECK(argmax(soa_logits) == argmax(ref_logits));
        CHECK(cosine(soa_logits, ref_logits) >= 0.9999);
    }
}
