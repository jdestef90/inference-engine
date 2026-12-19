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

#include <m1infer/core/expert_streamed_loader.hpp>
#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/ple_table_cache.hpp>
#include <m1infer/core/qwen4exp_metal_runner.hpp>
#include <m1infer/core/qwen4exp_runner.hpp>
#include <m1infer/metal/paged_attention.hpp>
#include <m1infer/weights/gguf.hpp>
#include <m1infer/weights/weight_pack.hpp>

#include "qwen4exp_test_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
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

void write_metadata(q4test::GgufBuilder& b) {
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
    b.write_kv_u32("qwen4exp.expert_count", kExperts);
    b.write_kv_u32("qwen4exp.expert_used_count", 2);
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

std::vector<q4test::SynTensor> make_model() {
    std::vector<q4test::SynTensor> ts;
    auto add = [&](std::string name, std::vector<std::uint64_t> dims) {
        ts.push_back(q4test::make_tensor(std::move(name), std::move(dims), GgmlType::F32, 0.15f));
    };
    add("token_embd.weight", {kD, kVocab});
    add("output.weight", {kD, kVocab});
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
        add(p + "ffn_gate_inp.weight", {kD, kExperts});
        add(p + "ffn_gate_inp_shexp.weight", {kD});
        add(p + "ffn_gate_exps.weight", {kD, kExpertFF, kExperts});
        add(p + "ffn_up_exps.weight", {kD, kExpertFF, kExperts});
        add(p + "ffn_down_exps.weight", {kExpertFF, kD, kExperts});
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

ModelFile write_model(const std::string& stem, const std::vector<q4test::SynTensor>& tensors) {
    ModelFile out;
    out.path = std::filesystem::temp_directory_path() / (stem + ".gguf");
    q4test::GgufBuilder meta;
    write_metadata(meta);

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
