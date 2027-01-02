#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "chunk_invariance.hpp"
#include "qwen35_ane_executor.hpp"

#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/prefix_store.hpp>
#include <m1infer/core/quant_utils.hpp>
#include <m1infer/core/qwen35_runner.hpp>
#include <m1infer/core/ram_resident_loader.hpp>
#include <m1infer/core/sampler.hpp>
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

using m1infer::core::MemoryLedger;
using m1infer::core::Qwen35Runner;
using m1infer::core::Qwen35RunnerOptions;
using m1infer::core::RamResidentModelPool;
using m1infer::core::Sampler;
using m1infer::core::SamplingParams;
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

struct TensorSpec {
    std::string name;
    std::vector<std::uint64_t> dims;
    GgmlType type;
    std::vector<std::uint8_t> data;
    std::uint64_t offset = 0;
};

TensorSpec make_f32_tensor(std::string name, std::vector<std::uint64_t> dims, float fill_val) {
    std::size_t n = 1;
    for (auto d : dims) n *= d;
    std::vector<std::uint8_t> data(n * 4);
    auto* p = reinterpret_cast<float*>(data.data());
    for (std::size_t i = 0; i < n; ++i) p[i] = fill_val;
    return {std::move(name), std::move(dims), GgmlType::F32, std::move(data), 0};
}

TensorSpec make_f16_tensor(std::string name, std::vector<std::uint64_t> dims, std::mt19937& rng, float scale) {
    std::size_t n = 1;
    for (auto d : dims) n *= d;
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<std::uint8_t> data(n * 2);
    auto* p = reinterpret_cast<std::uint16_t*>(data.data());
    for (std::size_t i = 0; i < n; ++i) p[i] = f32_to_f16(dist(rng));
    return {std::move(name), std::move(dims), GgmlType::F16, std::move(data), 0};
}

void write_synthetic_qwen35_gguf(const std::filesystem::path& path) {
    constexpr std::uint32_t d_model = 256;
    constexpr std::uint32_t d_ff = 512;
    constexpr std::uint32_t n_q_heads = 4;
    constexpr std::uint32_t n_kv_heads = 2;
    constexpr std::uint32_t d_head = 128;
    constexpr std::uint32_t ssm_k_heads = 2;
    constexpr std::uint32_t ssm_v_heads = 4;
    constexpr std::uint32_t ssm_d_head = 128;
    constexpr std::uint32_t ssm_inner = ssm_v_heads * ssm_d_head; // 512
    constexpr std::uint32_t ssm_qkv = (2 * ssm_k_heads + ssm_v_heads) * ssm_d_head; // 1024
    constexpr std::uint32_t vocab = 256;

    std::mt19937 rng(2026);
    std::vector<TensorSpec> tensors;
    tensors.push_back(make_f16_tensor("token_embd.weight", {d_model, vocab}, rng, 0.05f));
    tensors.push_back(make_f32_tensor("output_norm.weight", {d_model}, 1.0f));

    // blk.0: SSM layer
    tensors.push_back(make_f32_tensor("blk.0.attn_norm.weight", {d_model}, 1.0f));
    tensors.push_back(make_f32_tensor("blk.0.post_attention_norm.weight", {d_model}, 1.0f));
    tensors.push_back(make_f16_tensor("blk.0.attn_qkv.weight", {d_model, ssm_qkv}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.0.attn_gate.weight", {d_model, ssm_inner}, rng, 0.04f));
    tensors.push_back(make_f32_tensor("blk.0.ssm_a", {ssm_v_heads}, -0.05f));
    tensors.push_back(make_f32_tensor("blk.0.ssm_dt.bias", {ssm_v_heads}, 0.1f));
    tensors.push_back(make_f16_tensor("blk.0.ssm_alpha.weight", {d_model, ssm_v_heads}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.0.ssm_beta.weight", {d_model, ssm_v_heads}, rng, 0.04f));
    tensors.push_back(make_f32_tensor("blk.0.ssm_conv1d.weight", {4, ssm_qkv}, 0.25f));
    tensors.push_back(make_f32_tensor("blk.0.ssm_norm.weight", {ssm_d_head}, 1.0f));
    tensors.push_back(make_f16_tensor("blk.0.ssm_out.weight", {ssm_inner, d_model}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.0.ffn_gate.weight", {d_model, d_ff}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.0.ffn_up.weight", {d_model, d_ff}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.0.ffn_down.weight", {d_ff, d_model}, rng, 0.04f));

    // blk.1: Full-attention layer
    tensors.push_back(make_f32_tensor("blk.1.attn_norm.weight", {d_model}, 1.0f));
    tensors.push_back(make_f32_tensor("blk.1.post_attention_norm.weight", {d_model}, 1.0f));
    tensors.push_back(make_f16_tensor("blk.1.attn_q.weight", {d_model, n_q_heads * d_head * 2}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.1.attn_k.weight", {d_model, n_kv_heads * d_head}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.1.attn_v.weight", {d_model, n_kv_heads * d_head}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.1.attn_output.weight", {n_q_heads * d_head, d_model}, rng, 0.04f));
    tensors.push_back(make_f32_tensor("blk.1.attn_q_norm.weight", {d_head}, 1.0f));
    tensors.push_back(make_f32_tensor("blk.1.attn_k_norm.weight", {d_head}, 1.0f));
    tensors.push_back(make_f16_tensor("blk.1.ffn_gate.weight", {d_model, d_ff}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.1.ffn_up.weight", {d_model, d_ff}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.1.ffn_down.weight", {d_ff, d_model}, rng, 0.04f));

    std::vector<std::uint8_t> hdr;
    append_u32(hdr, 0x46554747u); // GGUF
    append_u32(hdr, 3u);          // v3
    append_u64(hdr, tensors.size());
    constexpr std::uint64_t kv_count = 16;
    append_u64(hdr, kv_count);

    append_kv_str(hdr, "general.architecture", "qwen35");
    append_kv_u32(hdr, "qwen35.block_count", 2);
    append_kv_u32(hdr, "qwen35.context_length", 2048);
    append_kv_u32(hdr, "qwen35.embedding_length", d_model);
    append_kv_u32(hdr, "qwen35.feed_forward_length", d_ff);
    append_kv_u32(hdr, "qwen35.attention.head_count", n_q_heads);
    append_kv_u32(hdr, "qwen35.attention.head_count_kv", n_kv_heads);
    append_kv_u32(hdr, "qwen35.attention.key_length", d_head);
    append_kv_u32(hdr, "qwen35.attention.value_length", d_head);
    append_kv_f32(hdr, "qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
    append_kv_u32(hdr, "qwen35.full_attention_interval", 2);
    append_kv_f32(hdr, "qwen35.rope.freq_base", 10000000.0f);
    append_kv_u32(hdr, "qwen35.rope.dimension_count", 64);
    append_kv_u32(hdr, "qwen35.ssm.conv_kernel", 4);
    append_kv_u32(hdr, "qwen35.ssm.state_size", ssm_d_head);
    append_kv_u32(hdr, "qwen35.ssm.group_count", ssm_k_heads);
    // Note: time_step_rank is kv #17 — let's keep kv_count accurate!
    // Wait: let's patch kv_count at byte 16..24 after writing KVs.
    append_kv_u32(hdr, "qwen35.ssm.time_step_rank", ssm_v_heads);

    const std::uint64_t actual_kv_count = 17;
    std::memcpy(hdr.data() + 16, &actual_kv_count, 8);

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
    out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
}

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

} // namespace

TEST_CASE("Qwen35Runner chunked prefill vs decode parity and greedy determinism") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35.gguf"};
    write_synthetic_qwen35_gguf(tmp.path);

    auto gguf = GgufFile::open(tmp.path);
    MemoryLedger ledger(13.5);
    auto pool = RamResidentModelPool::load(gguf, ledger);

    Qwen35RunnerOptions opts;
    opts.max_chunk_tokens = 4; // Force multi-chunk prefill on a 6-token prompt
    Qwen35Runner runner(gguf, pool, opts);

    const std::vector<std::int32_t> prompt = {1, 5, 17, 42, 99, 7};

    // 1. Chunked prefill (F16 KV)
    auto state_chunked_f16 = runner.create_prefix_state(512, KvQuantType::F16);
    const auto logits_chunked_f16 = runner.eval_logits_f32(prompt, state_chunked_f16);
    REQUIRE(logits_chunked_f16.size() == 256);

    // 2. Token-by-token evaluation (F16 KV)
    auto state_tok_f16 = runner.create_prefix_state(512, KvQuantType::F16);
    std::vector<float> logits_tok_f16;
    for (std::uint32_t i = 0; i < prompt.size(); ++i) {
        std::span<const std::int32_t> one(&prompt[i], 1);
        logits_tok_f16 = runner.eval_logits_f32(one, state_tok_f16, i);
    }
    CHECK(cosine_similarity(logits_chunked_f16, logits_tok_f16) >= 0.999);

    auto argmax = [](const std::vector<float>& v) -> std::int32_t {
        return static_cast<std::int32_t>(
            std::distance(v.begin(), std::max_element(v.begin(), v.end())));
    };
    CHECK(argmax(logits_chunked_f16) == argmax(logits_tok_f16));

    // 3. Q8_0 KV vs F16 KV parity
    auto state_q8 = runner.create_prefix_state(512, KvQuantType::Q8_0);
    const auto logits_q8 = runner.eval_logits_f32(prompt, state_q8);
    CHECK(cosine_similarity(logits_chunked_f16, logits_q8) >= 0.995);

    // 4. Decode loop determinism at temperature = 0
    auto run_decode = [&]() {
        auto st = runner.create_prefix_state(512, KvQuantType::Q8_0);
        runner.prefill(prompt, st, 0);
        std::vector<std::int32_t> gen;
        SamplingParams sp;
        sp.temperature = 0.0f;
        std::mt19937_64 rng(0);
        std::int32_t cur = argmax(logits_q8);
        gen.push_back(cur);
        for (std::uint32_t step = 0; step < 5; ++step) {
            auto cands = runner.decode_step(cur, static_cast<std::uint32_t>(prompt.size() + step), st);
            auto res = Sampler::sample(cands, sp, gen, rng);
            cur = res.token_id;
            gen.push_back(cur);
        }
        return gen;
    };
    CHECK(run_decode() == run_decode());
}

TEST_CASE("Weight Pack and source GGUF produce the same Qwen3.5 runner logits") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35_pack.gguf"};
    write_synthetic_qwen35_gguf(tmp.path);
    TempFile pack_tmp{tmp.path.parent_path() / "m1infer_synth_qwen35_pack.m1pack"};
    (void)m1infer::weights::pack_gguf_to_m1pack(tmp.path, pack_tmp.path);

    const auto gguf = GgufFile::open(tmp.path);
    const auto pack = m1infer::weights::WeightPack::open(pack_tmp.path);
    CHECK(pack.architecture() == gguf.architecture());

    MemoryLedger ledger(13.5);
    auto pool_gguf = RamResidentModelPool::load(gguf, ledger);
    auto pool_pack = RamResidentModelPool::load(pack, ledger);

    Qwen35RunnerOptions opts;
    opts.max_chunk_tokens = 4;
    Qwen35Runner runner_gguf(gguf, pool_gguf, opts);
    Qwen35Runner runner_pack(pack, pool_pack, opts);

    const std::vector<std::int32_t> prompt = {1, 5, 17, 42, 99, 7};
    auto st_gguf = runner_gguf.create_prefix_state(512, KvQuantType::F16);
    auto st_pack = runner_pack.create_prefix_state(512, KvQuantType::F16);
    const auto logits_gguf = runner_gguf.eval_logits_f32(prompt, st_gguf);
    const auto logits_pack = runner_pack.eval_logits_f32(prompt, st_pack);
    REQUIRE(logits_pack.size() == logits_gguf.size());
    CHECK(cosine_similarity(logits_pack, logits_gguf) >= 0.9999);
    auto argmax = [](const std::vector<float>& v) {
        return std::distance(v.begin(), std::max_element(v.begin(), v.end()));
    };
    CHECK(argmax(logits_pack) == argmax(logits_gguf));
}

TEST_CASE("Slice 4: Qwen35Runner linear and branched Warm Prefix Turns match Cold Prefill logits with 0 ledger leaks") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35_warm.gguf"};
    write_synthetic_qwen35_gguf(tmp.path);

    auto gguf = GgufFile::open(tmp.path);
    MemoryLedger ledger(13.5);
    {
        auto model_pool = RamResidentModelPool::load(gguf, ledger);
        Qwen35RunnerOptions opts;
        opts.max_chunk_tokens = 64;
        Qwen35Runner runner(gguf, model_pool, opts);

        // Build prompts:
        //   sys: 280 tokens (1 full 256-token page + 24 tokens in page 1 -> tests tail CoW!)
        //   turn1: sys + 20 tokens = 300 tokens
        //   turn2_linear: turn1 + 40 tokens = 340 tokens
        //   turn3_branch: sys + 45 different tokens = 325 tokens
        std::vector<std::int32_t> sys(280);
        for (std::size_t i = 0; i < sys.size(); ++i) {
            sys[i] = static_cast<std::int32_t>((i * 7 + 3) % 256);
        }
        auto turn1 = sys;
        for (int i = 0; i < 20; ++i) turn1.push_back((i * 11 + 5) % 256);

        auto turn2_linear = turn1;
        for (int i = 0; i < 40; ++i) turn2_linear.push_back((i * 13 + 17) % 256);

        auto turn3_branch = sys;
        for (int i = 0; i < 45; ++i) turn3_branch.push_back((i * 19 + 101) % 256);

        // Cold Prefill baselines (F16 KV)
        auto cold_st2 = runner.create_prefix_state(512, KvQuantType::F16);
        const auto cold_logits2 = runner.eval_logits_f32(turn2_linear, cold_st2);

        auto cold_st3 = runner.create_prefix_state(512, KvQuantType::F16);
        const auto cold_logits3 = runner.eval_logits_f32(turn3_branch, cold_st3);

        // Warm Prefix Turns using Qwen35PrefixPool
        m1infer::core::Qwen35PrefixPool prefix_pool(
            runner.config(), ledger, /*max_pool_pages=*/16, /*max_ram_bytes=*/0, KvQuantType::F16);
        CHECK(prefix_pool.reserved_ledger_bytes() > 0);

        auto warm_st = prefix_pool.create_active_state(512);

        // Turn 1 (cold into cache, captures SystemBoundary at 280 and TurnTip at 300)
        m1infer::core::WarmPrefillOptions w1_opts;
        w1_opts.branch_id = 1;
        w1_opts.system_prefix_len = 280;
        m1infer::core::WarmPrefillResult r1;
        (void)runner.eval_logits_f32_warm(turn1, prefix_pool, warm_st, w1_opts, &r1);
        CHECK(r1.cache_n == 0);
        CHECK(r1.prompt_n == 300);
        CHECK(r1.checkpoints_captured == 2); // SystemBoundary(280) + TurnTip(300)

        // Turn 2: Linear Warm Prefix Turn (reuses 300 tokens, evaluates 40)
        m1infer::core::WarmPrefillOptions w2_opts;
        w2_opts.branch_id = 1;
        m1infer::core::WarmPrefillResult r2;
        const auto warm_logits2 = runner.eval_logits_f32_warm(turn2_linear, prefix_pool, warm_st, w2_opts, &r2);
        CHECK(r2.cache_n == 300);
        CHECK(r2.prompt_n == 40);
        CHECK(cosine_similarity(cold_logits2, warm_logits2) >= 0.9999);

        auto argmax = [](const std::vector<float>& v) -> std::int32_t {
            return static_cast<std::int32_t>(
                std::distance(v.begin(), std::max_element(v.begin(), v.end())));
        };
        CHECK(argmax(cold_logits2) == argmax(warm_logits2));

        // Turn 3: Branched Warm Prefix Turn (diverges at 280 -> reuses 280 tokens via SystemBoundary + CoW!)
        m1infer::core::WarmPrefillOptions w3_opts;
        w3_opts.branch_id = 2;
        m1infer::core::WarmPrefillResult r3;
        const auto warm_logits3 = runner.eval_logits_f32_warm(turn3_branch, prefix_pool, warm_st, w3_opts, &r3);
        CHECK(r3.cache_n == 280);
        CHECK(r3.prompt_n == 45);
        CHECK(cosine_similarity(cold_logits3, warm_logits3) >= 0.9999);
        CHECK(argmax(cold_logits3) == argmax(warm_logits3));
        CHECK(prefix_pool.cache().stats().cow_copies == 1);

        prefix_pool.release();
        model_pool.unload();
    }
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Slice 5 (Ticket 22): Qwen35PrefixPool cross-restart PrefixStore restore and active-tip eviction restore parity") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35_ps.gguf"};
    write_synthetic_qwen35_gguf(tmp.path);

    const auto store_dir = std::filesystem::temp_directory_path() / "m1infer_synth_ps_dir";
    std::error_code ec;
    std::filesystem::remove_all(store_dir, ec);
    struct DirCleanup {
        std::filesystem::path p;
        ~DirCleanup() {
            std::error_code e;
            std::filesystem::remove_all(p, e);
        }
    } cleanup{store_dir};

    auto gguf = GgufFile::open(tmp.path);
    const std::uint64_t fp = m1infer::core::PrefixStore::compute_model_fingerprint(tmp.path);
    MemoryLedger ledger(13.5);
    {
        auto model_pool = RamResidentModelPool::load(gguf, ledger);
        Qwen35RunnerOptions opts;
        opts.max_chunk_tokens = 64;
        Qwen35Runner runner(gguf, model_pool, opts);

        std::vector<std::int32_t> prefix(560);
        for (std::size_t i = 0; i < prefix.size(); ++i) {
            prefix[i] = static_cast<std::int32_t>((i * 11 + 5) % 256);
        }
        auto full_prompt = prefix;
        for (int i = 0; i < 32; ++i) {
            full_prompt.push_back((i * 17 + 19) % 256);
        }

        // Cold Prefill parity reference.
        auto cold_st = runner.create_prefix_state(1024, KvQuantType::F16);
        const auto cold_logits = runner.eval_logits_f32(full_prompt, cold_st);
        auto argmax = [](const std::vector<float>& v) -> std::int32_t {
            return static_cast<std::int32_t>(
                std::distance(v.begin(), std::max_element(v.begin(), v.end())));
        };

        // 1. Cross-restart flush & restore.
        {
            m1infer::core::PrefixStore store(
                m1infer::core::PrefixStoreConfig{.store_dir = store_dir});
            m1infer::core::Qwen35PrefixPool pool1(
                runner.config(), ledger, /*max_pool_pages=*/8, /*max_ram_bytes=*/0, KvQuantType::F16);
            pool1.attach_prefix_store(&store, fp);
            auto st1 = pool1.create_active_state(1024);

            m1infer::core::WarmPrefillOptions w1;
            w1.branch_id = 1;
            (void)runner.eval_logits_f32_warm(prefix, pool1, st1, w1);
            CHECK(pool1.flush_to_prefix_store() >= 1);
            pool1.release();
        }

        {
            m1infer::core::PrefixStore store2(
                m1infer::core::PrefixStoreConfig{.store_dir = store_dir});
            m1infer::core::Qwen35PrefixPool pool2(
                runner.config(), ledger, /*max_pool_pages=*/8, /*max_ram_bytes=*/0, KvQuantType::F16);
            pool2.attach_prefix_store(&store2, fp);
            auto st2 = pool2.create_active_state(1024);

            m1infer::core::WarmPrefillOptions w2;
            w2.branch_id = 2;
            m1infer::core::WarmPrefillResult r2;
            const auto warm_logits = runner.eval_logits_f32_warm(full_prompt, pool2, st2, w2, &r2);
            CHECK(r2.restored_from_prefix_store);
            CHECK(r2.cache_n == 560);
            CHECK(r2.prompt_n == 32);
            CHECK(cosine_similarity(cold_logits, warm_logits) >= 0.9999);
            CHECK(argmax(cold_logits) == argmax(warm_logits));
            pool2.release();
        }

        // 2. Evicted active branch tip flush & restore under tight max_pool_pages = 4.
        {
            std::filesystem::remove_all(store_dir, ec);
            m1infer::core::PrefixStore store3(
                m1infer::core::PrefixStoreConfig{.store_dir = store_dir});
            m1infer::core::Qwen35PrefixPool pool3(
                runner.config(), ledger, /*max_pool_pages=*/4, /*max_ram_bytes=*/0, KvQuantType::F16);
            pool3.attach_prefix_store(&store3, fp);
            auto st3 = pool3.create_active_state(1024);

            std::vector<std::int32_t> branch_a(512);
            std::vector<std::int32_t> branch_b(512);
            std::vector<std::int32_t> branch_c(512);
            for (std::size_t i = 0; i < 512; ++i) {
                branch_a[i] = static_cast<std::int32_t>((i * 3 + 1) % 256);
                branch_b[i] = static_cast<std::int32_t>((i * 5 + 77) % 256);
                branch_c[i] = static_cast<std::int32_t>((i * 7 + 150) % 256);
            }
            auto branch_a_ext = branch_a;
            for (int i = 0; i < 24; ++i) {
                branch_a_ext.push_back((i * 13 + 9) % 256);
            }

            auto cold_a_st = runner.create_prefix_state(1024, KvQuantType::F16);
            const auto cold_a_logits = runner.eval_logits_f32(branch_a_ext, cold_a_st);

            (void)runner.eval_logits_f32_warm(branch_a, pool3, st3, {.branch_id = 10});
            (void)runner.eval_logits_f32_warm(branch_b, pool3, st3, {.branch_id = 11});
            (void)runner.eval_logits_f32_warm(branch_c, pool3, st3, {.branch_id = 12});

            // Branch A's active tip must have been evicted from RAM and spilled to PrefixStore.
            CHECK(pool3.cache().lookup(branch_a).cache_n == 0);
            CHECK(pool3.cache().stats().tip_spills >= 1);

            m1infer::core::WarmPrefillResult ra;
            const auto warm_a_logits = runner.eval_logits_f32_warm(
                branch_a_ext, pool3, st3, {.branch_id = 10}, &ra);
            CHECK(ra.restored_from_prefix_store);
            CHECK(ra.cache_n == 512);
            CHECK(ra.prompt_n == 24);
            CHECK(cosine_similarity(cold_a_logits, warm_a_logits) >= 0.9999);
            CHECK(argmax(cold_a_logits) == argmax(warm_a_logits));
            pool3.release();
        }

        model_pool.unload();
    }
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("PrefixPool::ensure_turn_capacity grows for the resident working set before a restore") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35_capacity.gguf"};
    write_synthetic_qwen35_gguf(tmp.path);
    auto gguf = GgufFile::open(tmp.path);
    MemoryLedger ledger(13.5);
    {
        auto model_pool = RamResidentModelPool::load(gguf, ledger);
        Qwen35RunnerOptions opts;
        opts.max_chunk_tokens = 64;
        Qwen35Runner runner(gguf, model_pool, opts);

        // Four pages fit exactly one 1,024-token branch or two 512-token ones.
        m1infer::core::Qwen35PrefixPool pool(runner.config(), ledger,
                                            /*max_pool_pages=*/4, /*max_ram_bytes=*/0,
                                            KvQuantType::F16);
        auto st = pool.create_active_state(2048);
        std::vector<std::int32_t> branch_a(512);
        std::vector<std::int32_t> branch_b(512);
        for (std::size_t i = 0; i < 512; ++i) {
            branch_a[i] = static_cast<std::int32_t>((i * 3 + 1) % 256);
            branch_b[i] = static_cast<std::int32_t>((i * 5 + 77) % 256);
        }
        (void)runner.eval_logits_f32_warm(branch_a, pool, st, {.branch_id = 10});
        (void)runner.eval_logits_f32_warm(branch_b, pool, st, {.branch_id = 11});
        CHECK(pool.cache().stats().active_physical_pages == 4);

        // A returning turn needs branch_a's two pages again on top of the two
        // resident branch_b pages. Without headroom the restore would evict and
        // re-spill branch_b; the capacity planner must grow the pool instead.
        const std::uint32_t grown =
            pool.ensure_turn_capacity(/*seq_pages=*/2, /*restore_extra_pages=*/2,
                                      /*page_cap=*/0);
        CHECK(grown >= 6);
        CHECK(pool.max_pool_pages() >= 6);
        CHECK(pool.cache().lookup(branch_a).cache_n == 512);
        CHECK(pool.cache().lookup(branch_b).cache_n == 512);

        // The model's Prefix State page cap still wins over the working set.
        CHECK(pool.ensure_turn_capacity(/*seq_pages=*/64, /*restore_extra_pages=*/64,
                                        /*page_cap=*/6) == 6);
        CHECK(m1infer::core::planned_pool_pages(10, 0, 0, 0) == 10);
        CHECK(m1infer::core::planned_pool_pages(10, 20, 5, 0) == 25);
        CHECK(m1infer::core::planned_pool_pages(10, 20, 5, 30) == 25);
        CHECK(m1infer::core::planned_pool_pages(40, 20, 5, 30) == 30);
        pool.release();
        model_pool.unload();
    }
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Slice 6 (Ticket 24): warm prefill abort at chunk boundary commits pages + AbortBoundary checkpoint, retry is warm and exact") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35_abort24.gguf"};
    write_synthetic_qwen35_gguf(tmp.path);
    auto gguf = GgufFile::open(tmp.path);
    MemoryLedger ledger(13.5);
    {
        auto model_pool = RamResidentModelPool::load(gguf, ledger);
        Qwen35RunnerOptions opts;
        opts.max_chunk_tokens = 64;
        // Disable intra-chunk CB splitting so the poll counter below fires at
        // the chunk boundary (1024 tokens) rather than mid-chunk (#335).
        opts.prefill_cmd_buf_budget_ms = 0.0;
        Qwen35Runner runner(gguf, model_pool, opts);
        std::vector<std::int32_t> tokens(1500);
        for (std::size_t i = 0; i < tokens.size(); ++i) tokens[i] = static_cast<std::int32_t>((i * 7 + 3) % 256);
        m1infer::core::Qwen35PrefixPool prefix_pool(runner.config(), ledger, 32, 0, KvQuantType::F16);
        auto st = prefix_pool.create_active_state(2048);
        int polls = 0;
        m1infer::core::WarmPrefillOptions aopts;
        aopts.branch_id = 1;
        aopts.should_abort = [&] { return ++polls > 16; };
        m1infer::core::WarmPrefillResult ares;
        const auto abort_logits = runner.eval_logits_f32_warm(tokens, prefix_pool, st, aopts, &ares);
        CHECK(ares.aborted);
        CHECK(ares.prompt_n == 1024);
        CHECK(abort_logits.empty());
        const auto m = prefix_pool.cache().lookup(tokens);
        CHECK(m.cache_n == 1024);
        REQUIRE(m.checkpoint != nullptr);
        CHECK(m.checkpoint->kind == m1infer::core::CheckpointKind::AbortBoundary);
        auto retry = tokens;
        retry.resize(1024);
        for (int i = 0; i < 32; ++i) retry.push_back((i * 29 + 211) % 256);
        auto cold_st = runner.create_prefix_state(2048, KvQuantType::F16);
        const auto cold_logits = runner.eval_logits_f32(retry, cold_st);
        m1infer::core::WarmPrefillResult rres;
        const auto retry_logits = runner.eval_logits_f32_warm(retry, prefix_pool, st, {.branch_id = 1}, &rres);
        CHECK_FALSE(rres.aborted);
        CHECK(rres.cache_n == 1024);
        CHECK(rres.prompt_n == 32);
        REQUIRE(retry_logits.size() == 256);
        CHECK(cosine_similarity(cold_logits, retry_logits) >= 0.9999);
        prefix_pool.release();
        model_pool.unload();
    }
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Slice 6b (Ticket 24): abort before first chunk discards everything and engine stays healthy") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35_abort24b.gguf"};
    write_synthetic_qwen35_gguf(tmp.path);
    auto gguf = GgufFile::open(tmp.path);
    MemoryLedger ledger(13.5);
    {
        auto model_pool = RamResidentModelPool::load(gguf, ledger);
        Qwen35RunnerOptions opts;
        opts.max_chunk_tokens = 64;
        Qwen35Runner runner(gguf, model_pool, opts);
        std::vector<std::int32_t> tokens(300);
        for (std::size_t i = 0; i < tokens.size(); ++i) tokens[i] = static_cast<std::int32_t>((i * 11 + 5) % 256);
        m1infer::core::Qwen35PrefixPool prefix_pool(runner.config(), ledger, 16, 0, KvQuantType::F16);
        auto st = prefix_pool.create_active_state(512);
        m1infer::core::WarmPrefillOptions aopts;
        aopts.branch_id = 1;
        aopts.should_abort = [] { return true; };
        m1infer::core::WarmPrefillResult ares;
        const auto abort_logits = runner.eval_logits_f32_warm(tokens, prefix_pool, st, aopts, &ares);
        CHECK(ares.aborted);
        CHECK(ares.prompt_n == 0);
        CHECK(abort_logits.empty());
        CHECK(prefix_pool.cache().lookup(tokens).cache_n == 0);
        m1infer::core::WarmPrefillResult rres;
        const auto retry_logits = runner.eval_logits_f32_warm(tokens, prefix_pool, st, {.branch_id = 1}, &rres);
        CHECK_FALSE(rres.aborted);
        CHECK(rres.cache_n == 0);
        CHECK(rres.prompt_n == 300);
        CHECK(retry_logits.size() == 256);
        prefix_pool.release();
        model_pool.unload();
    }
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Slice 6c (Ticket 24): abort preserves Periodic checkpoint captured in the aborted run") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35_abort24c.gguf"};
    write_synthetic_qwen35_gguf(tmp.path);
    auto gguf = GgufFile::open(tmp.path);
    MemoryLedger ledger(13.5);
    {
        auto model_pool = RamResidentModelPool::load(gguf, ledger);
        Qwen35RunnerOptions opts;
        opts.max_chunk_tokens = 64;
        // Disable intra-chunk CB splitting so the poll counter below fires at
        // the chunk boundary (1024 tokens) rather than mid-chunk (#335).
        opts.prefill_cmd_buf_budget_ms = 0.0;
        Qwen35Runner runner(gguf, model_pool, opts);
        std::vector<std::int32_t> turn1(3500);
        for (std::size_t i = 0; i < turn1.size(); ++i) turn1[i] = static_cast<std::int32_t>((i * 7 + 3) % 256);
        m1infer::core::Qwen35PrefixPool prefix_pool(runner.config(), ledger, 32, 0, KvQuantType::F16);
        auto st = prefix_pool.create_active_state(4608);
        (void)runner.eval_logits_f32_warm(turn1, prefix_pool, st, {.branch_id = 1});
        REQUIRE(prefix_pool.cache().lookup(turn1).cache_n == 3500);
        auto turn2 = turn1;
        for (int i = 0; i < 700; ++i) turn2.push_back((i * 13 + 17) % 256);
        int polls = 0;
        m1infer::core::WarmPrefillOptions aopts;
        aopts.branch_id = 1;
        aopts.should_abort = [&] { return ++polls >= 12; };
        m1infer::core::WarmPrefillResult ares;
        const auto abort_logits = runner.eval_logits_f32_warm(turn2, prefix_pool, st, aopts, &ares);
        CHECK(ares.aborted);
        CHECK(ares.prompt_n == 660);
        CHECK(abort_logits.empty());
        const auto m = prefix_pool.cache().lookup(turn2);
        CHECK(m.cache_n == 4096);
        REQUIRE(m.checkpoint != nullptr);
        CHECK(m.checkpoint->kind == m1infer::core::CheckpointKind::Periodic);
        prefix_pool.release();
        model_pool.unload();
    }
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("quant_utils: to_metal_quant covers all 8 v1 quant formats plus F16/F32") {
    using m1infer::core::to_metal_quant;
    using m1infer::metal::QuantType;

    CHECK(to_metal_quant(GgmlType::F32) == QuantType::F32);
    CHECK(to_metal_quant(GgmlType::F16) == QuantType::F16);
    CHECK(to_metal_quant(GgmlType::Q5_0) == QuantType::Q5_0);
    CHECK(to_metal_quant(GgmlType::Q8_0) == QuantType::Q8_0);
    CHECK(to_metal_quant(GgmlType::Q6_K) == QuantType::Q6_K);
    CHECK(to_metal_quant(GgmlType::Q5_K) == QuantType::Q5_K);
    CHECK(to_metal_quant(GgmlType::Q4_K) == QuantType::Q4_K);
    CHECK(to_metal_quant(GgmlType::IQ4_XS) == QuantType::IQ4_XS);
    CHECK(to_metal_quant(GgmlType::IQ4_NL) == QuantType::IQ4_NL);
    CHECK(to_metal_quant(GgmlType::IQ3_S) == QuantType::IQ3_S);

    bool threw = false;
    try {
        (void)to_metal_quant(GgmlType::Q2_K, "TestRunner");
    } catch (const std::runtime_error& e) {
        threw = true;
        CHECK(std::string(e.what()).find("TestRunner") != std::string::npos);
    }
    CHECK(threw);
}

TEST_CASE("Qwen35Runner reserves layer-aliased MTLHeap scratch in MemoryLedger and returns to 0 on destroy") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35_heap.gguf"};
    write_synthetic_qwen35_gguf(tmp.path);
    auto gguf = GgufFile::open(tmp.path);
    MemoryLedger ledger(13.5);
    {
        auto model_pool = RamResidentModelPool::load(gguf, ledger, /*scratch_bytes=*/0);
        CHECK(ledger.reserved_bytes(m1infer::core::LedgerCategory::Scratch) == 0);
        {
            Qwen35RunnerOptions opts;
            opts.max_chunk_tokens = 64;
            Qwen35Runner runner(gguf, model_pool, opts, &ledger);
            CHECK(runner.scratch_reserved_bytes() > 0);
            CHECK(runner.prefill_runner().scratch_heap() != nullptr);
            CHECK(ledger.reserved_bytes(m1infer::core::LedgerCategory::Scratch) ==
                  runner.scratch_reserved_bytes());
        }
        CHECK(ledger.reserved_bytes(m1infer::core::LedgerCategory::Scratch) == 0);
        model_pool.unload();
    }
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Qwen35Runner double-buffers decode command buffers across alternating slots") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35_dbuf.gguf"};
    write_synthetic_qwen35_gguf(tmp.path);
    auto gguf = GgufFile::open(tmp.path);
    MemoryLedger ledger(13.5);
    auto model_pool = RamResidentModelPool::load(gguf, ledger, /*scratch_bytes=*/0);
    Qwen35RunnerOptions opts;
    opts.max_chunk_tokens = 64;
    Qwen35Runner runner(gguf, model_pool, opts, &ledger);

    CHECK(runner.decode_slot() == 0);
    CHECK_FALSE(runner.has_pending_decode_cmd(0));
    CHECK_FALSE(runner.has_pending_decode_cmd(1));

    auto state = runner.create_prefix_state(128);
    const std::vector<std::int32_t> prompt = {1, 2, 3, 4};
    runner.prefill(prompt, state, 0);

    const auto s0 = runner.decode_step(5, 4, state, 16);
    CHECK(s0.size() == 16);
    CHECK(runner.decode_slot() == 1);
    CHECK_FALSE(runner.has_pending_decode_cmd(0));
    CHECK(runner.has_pending_decode_cmd(1));

    const auto s1 = runner.decode_step(s0[0].token_id, 5, state, 16);
    CHECK(s1.size() == 16);
    CHECK(runner.decode_slot() == 0);
    CHECK(runner.has_pending_decode_cmd(0));
    CHECK_FALSE(runner.has_pending_decode_cmd(1));
}

TEST_CASE("Ticket #37: Qwen35PrefixPool::grow preserves live branches and multi-page decode (>512 tokens) commits TurnTip") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35_t37.gguf"};
    write_synthetic_qwen35_gguf(tmp.path);

    auto gguf = GgufFile::open(tmp.path);
    MemoryLedger ledger(13.5);
    {
        auto model_pool = RamResidentModelPool::load(gguf, ledger);
        Qwen35RunnerOptions opts;
        opts.max_chunk_tokens = 64;
        Qwen35Runner runner(gguf, model_pool, opts);

        std::vector<std::int32_t> prompt(200);
        for (std::size_t i = 0; i < prompt.size(); ++i) {
            prompt[i] = static_cast<std::int32_t>((i * 7 + 3) % 256);
        }

        m1infer::core::Qwen35PrefixPool prefix_pool(runner.config(), ledger, 4, 0, KvQuantType::F16);
        {
            auto st1 = prefix_pool.create_active_state(256);
            (void)runner.eval_logits_f32_warm(prompt, prefix_pool, st1, {.branch_id = 1});
            REQUIRE(prefix_pool.cache().lookup(prompt).cache_n == 200);
        }

        // Grow mid-session: live branch must remain intact.
        CHECK(prefix_pool.grow(16));
        CHECK(prefix_pool.max_pool_pages() == 16);
        CHECK(prefix_pool.cache().lookup(prompt).cache_n == 200);

        // Multi-page decode across >= 2 page boundaries (> 512 generated tokens).
        auto st2 = prefix_pool.create_active_state(1024);
        const auto logits = runner.eval_logits_f32_warm(prompt, prefix_pool, st2, {.branch_id = 1});
        auto match = prefix_pool.cache().lookup(prompt);
        auto plan = prefix_pool.cache().begin_branch_write(prompt, match);
        auto* pt = static_cast<std::uint32_t*>(st2.page_table_buf.contents());
        for (std::size_t i = 0; i < plan.page_table.size(); ++i) pt[i] = plan.page_table[i];

        std::vector<std::int32_t> full_seq = prompt;
        auto argmax_fn = [](const std::vector<float>& v) -> std::int32_t {
            return static_cast<std::int32_t>(
                std::distance(v.begin(), std::max_element(v.begin(), v.end())));
        };
        std::int32_t cur = argmax_fn(logits);
        for (std::uint32_t step = 0; step < 560; ++step) {
            const std::uint32_t pos = static_cast<std::uint32_t>(prompt.size()) + step;
            const std::uint32_t page_idx = pos / 256u;
            if (page_idx >= plan.page_table.size()) {
                pt[page_idx] = prefix_pool.cache().allocate_decode_page(plan.pin_handle, plan);
            }
            full_seq.push_back(cur);
            auto cands = runner.decode_step(cur, pos, st2);
            cur = cands.empty() ? 0 : cands[0].token_id;
        }
        REQUIRE(plan.page_table.size() == 3); // 760 tokens -> 3 pages (0..255, 256..511, 512..759)

        auto cp = prefix_pool.capture_checkpoint(
            st2, m1infer::core::CheckpointKind::TurnTip,
            static_cast<std::uint32_t>(full_seq.size()), 1);
        prefix_pool.cache().commit_branch_write(
            plan.pin_handle, full_seq, plan, 1, {std::move(cp)});

        // Next turn reusing full_seq + 1 token should hit cache_n == 760.
        auto next_turn = full_seq;
        next_turn.push_back(cur);
        auto cold_st = runner.create_prefix_state(1024, KvQuantType::F16);
        const auto cold_logits = runner.eval_logits_f32(next_turn, cold_st);

        auto st3 = prefix_pool.create_active_state(1024);
        m1infer::core::WarmPrefillResult wres;
        const auto warm_logits = runner.eval_logits_f32_warm(
            next_turn, prefix_pool, st3, {.branch_id = 1}, &wres);
        CHECK(wres.cache_n == 760);
        CHECK(wres.prompt_n == 1);
        CHECK(cosine_similarity(cold_logits, warm_logits) >= 0.9999);
        CHECK(argmax_fn(cold_logits) == argmax_fn(warm_logits));

        prefix_pool.release();
        model_pool.unload();
    }
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Fix Pass D: exact-match PrefixStore restore (res.prompt_n == 0) restores SystemBoundary < N and never falls back to m_prev.cache_n == 0") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35_fix_d.gguf"};
    write_synthetic_qwen35_gguf(tmp.path);

    const auto store_dir =
        std::filesystem::temp_directory_path() / "m1infer_test_prefix_store_qwen35_fix_d";
    std::error_code ec;
    std::filesystem::remove_all(store_dir, ec);
    struct DirCleanup {
        std::filesystem::path dir;
        ~DirCleanup() {
            std::error_code e;
            std::filesystem::remove_all(dir, e);
        }
    } cleanup{store_dir};

    auto gguf = GgufFile::open(tmp.path);
    MemoryLedger ledger(13.5);
    {
        auto model_pool = RamResidentModelPool::load(gguf, ledger);
        m1infer::core::Qwen35RunnerOptions opts;
        opts.max_chunk_tokens = 64;
        Qwen35Runner runner(gguf, model_pool, opts);

        constexpr std::uint32_t S = 560;
        constexpr std::uint32_t N = 592;
        std::vector<std::int32_t> tokens(N);
        for (std::uint32_t i = 0; i < N; ++i) {
            tokens[i] = static_cast<std::int32_t>((i * 11 + 5) % 256);
        }

        auto cold_st = runner.create_prefix_state(1024, KvQuantType::F16);
        const auto cold_logits = runner.eval_logits_f32(tokens, cold_st);
        const auto argmax = [](const std::vector<float>& v) {
            return static_cast<std::int32_t>(
                std::distance(v.begin(), std::max_element(v.begin(), v.end())));
        };

        const std::uint64_t fp = m1infer::core::PrefixStore::compute_model_fingerprint(tmp.path);

        // Turn 1: prefill with SystemBoundary at S and TurnTip at N, persist via async write-behind.
        {
            m1infer::core::PrefixStore store(
                m1infer::core::PrefixStoreConfig{.store_dir = store_dir});
            m1infer::core::Qwen35PrefixPool pool1(
                runner.config(), ledger, /*max_pool_pages=*/8, /*max_ram_bytes=*/0, KvQuantType::F16);
            pool1.attach_prefix_store(&store, fp);
            auto st1 = pool1.create_active_state(1024);

            m1infer::core::WarmPrefillOptions w1;
            w1.branch_id = 1;
            w1.system_prefix_len = S;
            (void)runner.eval_logits_f32_warm(tokens, pool1, st1, w1);
            store.drain_async_writes();
            pool1.release();
        }

        // Turn 2 on a fresh PrefixCache: exact-match tokens (len N) must restore TurnTip(N) AND
        // eval_logits_f32_warm must find m_prev.cache_n >= S (never 0).
        {
            m1infer::core::PrefixStore store2(
                m1infer::core::PrefixStoreConfig{.store_dir = store_dir});
            m1infer::core::Qwen35PrefixPool pool2(
                runner.config(), ledger, /*max_pool_pages=*/8, /*max_ram_bytes=*/0, KvQuantType::F16);
            pool2.attach_prefix_store(&store2, fp);
            auto st2 = pool2.create_active_state(1024);

            m1infer::core::WarmPrefillOptions w2;
            w2.branch_id = 2;
            w2.system_prefix_len = S;
            m1infer::core::WarmPrefillResult r2;
            const auto warm_logits = runner.eval_logits_f32_warm(tokens, pool2, st2, w2, &r2);
            CHECK(r2.restored_from_prefix_store);
            CHECK(r2.cache_n == N);
            CHECK(r2.prompt_n == 0);
            // #281 intentionally spills only active branch tips (TurnTip at N)
            // for opaque-state models, so covered SystemBoundary(S) is not
            // duplicated on disk. Verify exact-match TurnTip(N) restoration.
            const auto m_full =
                pool2.cache().lookup(std::span<const std::int32_t>(tokens.data(), tokens.size()));
            CHECK(m_full.cache_n == N);
            CHECK(cosine_similarity(cold_logits, warm_logits) >= 0.9999);
            CHECK(argmax(cold_logits) == argmax(warm_logits));
            pool2.release();
        }

        model_pool.unload();
    }
    CHECK(ledger.reserved_bytes() == 0);
}

// #108: the hybrid-SSM family. The logits must not depend on the chunk split,
// and the Prefix Checkpoint state carried across chunk boundaries (GDN conv
// and recurrent SSM state) must land in the same place as token-by-token
// evaluation, not just the final logits.
TEST_CASE("Qwen35 chunk invariance: chunk=1 and chunk=2048 logits and SSM state agree") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35_chunkinv.gguf"};
    write_synthetic_qwen35_gguf(tmp.path);
    auto gguf = GgufFile::open(tmp.path);
    MemoryLedger ledger(13.5);
    auto pool = RamResidentModelPool::load(gguf, ledger);

    Qwen35RunnerOptions opts;
    opts.max_chunk_tokens = 2048;
    Qwen35Runner runner(gguf, pool, opts);

    std::vector<std::int32_t> prompt(48);
    for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = (i * 7 + 3) % 256;

    auto run = [&](std::uint32_t chunk, m1infer::core::ActivePrefixState& st) {
        runner.prefill_runner().set_max_chunk_tokens(chunk);
        return runner.eval_logits_f32(prompt, st);
    };
    auto st1 = runner.create_prefix_state(1024, KvQuantType::F16);
    auto st2048 = runner.create_prefix_state(1024, KvQuantType::F16);
    const auto logits_chunk1 = run(1, st1);
    const auto logits_chunk2048 = run(2048, st2048);
    m1infer::test::check_logits_chunk_invariant(logits_chunk1, logits_chunk2048,
                                                "Qwen35 hybrid");

    REQUIRE(st1.ssm_states.size() == st2048.ssm_states.size());
    for (std::size_t i = 0; i < st1.ssm_states.size(); ++i) {
        const auto& a = st1.ssm_states[i];
        const auto& b = st2048.ssm_states[i];
        REQUIRE(a.conv_bytes() == b.conv_bytes());
        REQUIRE(a.ssm_bytes() == b.ssm_bytes());
        double max_conv = 0.0, max_ssm = 0.0;
        const float* ca = a.conv_ptr();
        const float* cb = b.conv_ptr();
        for (std::size_t j = 0; j < a.conv_bytes() / sizeof(float); ++j)
            max_conv = std::max(max_conv, std::abs(static_cast<double>(ca[j]) - cb[j]));
        const float* sa = a.ssm_ptr();
        const float* sb = b.ssm_ptr();
        for (std::size_t j = 0; j < a.ssm_bytes() / sizeof(float); ++j)
            max_ssm = std::max(max_ssm, std::abs(static_cast<double>(sa[j]) - sb[j]));
        MESSAGE("ssm layer " << i << " conv_max_abs_diff=" << max_conv
                << " ssm_max_abs_diff=" << max_ssm);
        CHECK(max_conv <= 1e-3);
        CHECK(max_ssm <= 1e-3);
    }
    pool.unload();
    CHECK(ledger.reserved_bytes() == 0);
}

// #128: llama.cpp normalizes GatedDeltaNet Q/K with build_gdn_l2_norm using
// f_norm_rms_eps (models.h:14, qwen35.cpp:472), i.e. x / sqrt(sum(x^2) + eps)
// with eps = attention.layer_norm_rms_epsilon. The Metal GDN kernel computes
// x * rsqrt(sum(x^2) + l2_eps), so l2_eps must be that same epsilon rather than
// the kernel's generic 1e-12 default.
TEST_CASE("Qwen35Config GatedDeltaNet L2 epsilon follows llama.cpp's RMS epsilon") {
    m1infer::core::Qwen35Config cfg;
    cfg.rms_norm_eps = 9.999999974752427e-07f; // Qwen3.5/3.6 GGUF value
    const auto ssm = cfg.ssm_config();
    CHECK(ssm.l2_eps == cfg.rms_norm_eps);
    CHECK(ssm.norm_eps == cfg.rms_norm_eps);
    // Qwen3.5/3.6 leave the kernel's scale default: 1/sqrt(head_v_dim=128).
    CHECK(ssm.q_scale == 0.0f);
    CHECK(ssm.d_head == 128u);
}

TEST_CASE("Qwen35Runner ANE bundle wiring falls back transparently to Metal when bundle is missing") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35_ane_fallback.gguf"};
    write_synthetic_qwen35_gguf(tmp.path);
    auto gguf = GgufFile::open(tmp.path);

    const std::filesystem::path empty_cache =
        std::filesystem::temp_directory_path() / "m1infer_empty_ane_cache_test";
    std::error_code ec;
    std::filesystem::remove_all(empty_cache, ec);
    std::filesystem::create_directories(empty_cache);

    MemoryLedger ledger(13.5);
    {
        auto pool = RamResidentModelPool::load(gguf, ledger, /*scratch_bytes=*/0);
        const auto weights_before = ledger.reserved_bytes(m1infer::core::LedgerCategory::Weights);

        // Flag off: ANE bundle is never looked up.
        {
            Qwen35RunnerOptions off_opts;
            off_opts.max_chunk_tokens = 64;
            off_opts.ane_prefill = m1infer::core::AnePrefillConfig::from_env("0", "64", empty_cache.c_str());
            Qwen35Runner runner(gguf, pool, off_opts, &ledger);
            CHECK_FALSE(runner.has_ane_bundle());
            CHECK_FALSE(runner.prefill_runner().has_ane_layer(0));
            CHECK(runner.ane_bundle_bytes() == 0);
            CHECK(ledger.reserved_bytes(m1infer::core::LedgerCategory::Weights) == weights_before);
        }

        // Flag on with missing bundle: does not throw, falls back cleanly to Metal GPU.
        {
            Qwen35RunnerOptions on_opts;
            on_opts.max_chunk_tokens = 128;
            on_opts.ane_prefill = m1infer::core::AnePrefillConfig::from_env("1", "64,128", empty_cache.c_str());
            Qwen35Runner runner(gguf, pool, on_opts, &ledger);
            CHECK_FALSE(runner.has_ane_bundle());
            CHECK_FALSE(runner.prefill_runner().has_ane_layer(0));
            CHECK(runner.ane_bundle_bytes() == 0);
            CHECK(runner.ane_bundle_reserved_bytes() == 0);
            CHECK(ledger.reserved_bytes(m1infer::core::LedgerCategory::Weights) == weights_before);
        }

        pool.unload();
    }
    CHECK(ledger.reserved_bytes() == 0);
    std::filesystem::remove_all(empty_cache, ec);
}

TEST_CASE("Qwen35PrefillRunner accounts 32-layer ANE bundle bytes in MemoryLedger and releases on unload/swap") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35_ane_ledger.gguf"};
    write_synthetic_qwen35_gguf(tmp.path);
    auto gguf = GgufFile::open(tmp.path);

    const std::filesystem::path bundle_dir =
        std::filesystem::temp_directory_path() / "m1infer_ane_fixture_bundle_ledger";
    std::error_code ec;
    std::filesystem::remove_all(bundle_dir, ec);

    m1infer::core::AneBundleManifest manifest;
    manifest.schema_version = m1infer::core::kAneBundleManifestSchemaVersion;
    manifest.cache_key = "abcdef0123456789abcdef0123456789";
    manifest.quant_scheme = std::string(m1infer::core::kAneQuantSchemeU8PerChannel);
    manifest.bucket_shapes = {64};
    std::uint64_t expected_raw_bytes = 0;
    for (std::uint32_t l = 0; l < 32; ++l) {
        m1infer::core::AneBundleLayerEntry entry;
        entry.layer_index = l;
        const bool is_full = ((l + 1u) % 4u) == 0u;
        entry.kind = is_full ? "full_attn" : "gdn";
        entry.bucket_tokens = 64u;
        entry.compiled = !is_full;
        if (entry.compiled) {
            entry.mlmodelc_path = "layers/blk_" + std::to_string(l) + "_m64.mlmodelc";
            entry.bytes = 100000u; // intentionally non-page-aligned
            expected_raw_bytes += entry.bytes;
            std::filesystem::create_directories(bundle_dir / entry.mlmodelc_path);
        }
        manifest.layers.push_back(std::move(entry));
    }
    manifest.total_bytes = expected_raw_bytes;
    const std::uint64_t expected_reserved = m1infer::core::page_align(expected_raw_bytes);

    MemoryLedger ledger(13.5);
    {
        auto pool = RamResidentModelPool::load(gguf, ledger, /*scratch_bytes=*/0);
        const auto base_weights = ledger.reserved_bytes(m1infer::core::LedgerCategory::Weights);

        {
            Qwen35RunnerOptions opts;
            opts.max_chunk_tokens = 64;
            Qwen35Runner runner(gguf, pool, opts, &ledger);
            const auto base_scratch = runner.scratch_reserved_bytes();

            // 1. Real CoreML load failure on dummy .mlmodelc dir rolls back cleanly via production interface.
            std::string err;
            CHECK_FALSE(runner.prefill_runner().load_ane_bundle(manifest, bundle_dir, &err));
            CHECK_FALSE(runner.has_ane_bundle());
            CHECK_FALSE(runner.prefill_runner().has_ane_layer(0));
            CHECK(runner.ane_bundle_reserved_bytes() == 0u);
            CHECK(runner.prefill_runner().ane_surface_reserved_bytes() == 0u);
            CHECK(ledger.reserved_bytes(m1infer::core::LedgerCategory::Weights) == base_weights);
            CHECK(ledger.reserved_bytes(m1infer::core::LedgerCategory::Scratch) == base_scratch);

            // 2. Load 24 compiled GDN layers (skipping 8 full_attn layers) via executor seam.
            std::vector<std::uint32_t> attached_layers;
            {
                m1infer::core::Qwen35AneExecutor executor(
                    runner.config(), &ledger,
                    [&](std::uint32_t layer_idx, std::uint32_t bucket_tokens, const std::string&) {
                        CHECK(bucket_tokens == 64u);
                        attached_layers.push_back(layer_idx);
                    });
                REQUIRE(executor.load_bundle(manifest, bundle_dir, &err));
                CHECK(attached_layers.size() == 24u);
                CHECK(executor.layer_count() == 24u);
                CHECK(executor.bundle_bytes() == expected_raw_bytes);
                CHECK(executor.bundle_reserved_bytes() == expected_reserved);
                CHECK(executor.surface_reserved_bytes() > 0u);
                CHECK(ledger.reserved_bytes(m1infer::core::LedgerCategory::Weights) ==
                      base_weights + expected_reserved);
                CHECK(ledger.reserved_bytes(m1infer::core::LedgerCategory::Scratch) ==
                      base_scratch + executor.surface_reserved_bytes());

                // 3. clear() releases ANE residency and surface bytes synchronously.
                executor.clear();
                CHECK(executor.layer_count() == 0u);
                CHECK(executor.bundle_bytes() == 0u);
                CHECK(executor.bundle_reserved_bytes() == 0u);
                CHECK(executor.surface_reserved_bytes() == 0u);
                CHECK(ledger.reserved_bytes(m1infer::core::LedgerCategory::Weights) == base_weights);
                CHECK(ledger.reserved_bytes(m1infer::core::LedgerCategory::Scratch) == base_scratch);
            }

            // 4. Partial attach failure rolls back cleanly to 0 ANE ledger bytes.
            {
                std::uint32_t seen = 0;
                m1infer::core::Qwen35AneExecutor executor(
                    runner.config(), &ledger,
                    [&](std::uint32_t, std::uint32_t, const std::string&) {
                        if (++seen == 5u) {
                            throw std::runtime_error("simulated layer load failure");
                        }
                    });
                CHECK_FALSE(executor.load_bundle(manifest, bundle_dir, &err));
                CHECK(executor.layer_count() == 0u);
                CHECK(executor.bundle_reserved_bytes() == 0u);
                CHECK(executor.surface_reserved_bytes() == 0u);
                CHECK(ledger.reserved_bytes(m1infer::core::LedgerCategory::Weights) == base_weights);
                CHECK(ledger.reserved_bytes(m1infer::core::LedgerCategory::Scratch) == base_scratch);
            }

            // 5. Re-load and verify executor destruction releases ANE residency and surface bytes.
            {
                m1infer::core::Qwen35AneExecutor executor(
                    runner.config(), &ledger,
                    [](std::uint32_t, std::uint32_t, const std::string&) {});
                REQUIRE(executor.load_bundle(manifest, bundle_dir, &err));
                CHECK(ledger.reserved_bytes(m1infer::core::LedgerCategory::Weights) ==
                      base_weights + expected_reserved);
                CHECK(ledger.reserved_bytes(m1infer::core::LedgerCategory::Scratch) ==
                      base_scratch + executor.surface_reserved_bytes());
            }
            CHECK(ledger.reserved_bytes(m1infer::core::LedgerCategory::Weights) == base_weights);
            CHECK(ledger.reserved_bytes(m1infer::core::LedgerCategory::Scratch) == base_scratch);
        }
        // After runner destruction, only base Metal weights remain.
        CHECK(ledger.reserved_bytes(m1infer::core::LedgerCategory::Weights) == base_weights);
        CHECK(ledger.reserved_bytes(m1infer::core::LedgerCategory::Scratch) == 0u);

        pool.unload();
    }
    // Zero-overlap invariant satisfied after full unload / Model-Swap Turn.
    CHECK(ledger.reserved_bytes() == 0u);
    std::filesystem::remove_all(bundle_dir, ec);
}

TEST_CASE("Qwen35PrefillRunner retains multiple buckets for the same ANE layer and frees ledger bytes") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35_ane_multibucket.gguf"};
    write_synthetic_qwen35_gguf(tmp.path);
    auto gguf = GgufFile::open(tmp.path);

    const std::filesystem::path bundle_dir =
        std::filesystem::temp_directory_path() / "m1infer_ane_fixture_bundle_multibucket";
    std::error_code ec;
    std::filesystem::remove_all(bundle_dir, ec);

    m1infer::core::AneBundleManifest manifest;
    manifest.schema_version = m1infer::core::kAneBundleManifestSchemaVersion;
    manifest.cache_key = "fedcba9876543210fedcba9876543210";
    manifest.quant_scheme = std::string(m1infer::core::kAneQuantSchemeU8PerChannel);
    manifest.bucket_shapes = {64, 128};

    std::uint64_t expected_raw_bytes = 0;
    for (const std::uint32_t bucket : {64u, 128u}) {
        m1infer::core::AneBundleLayerEntry entry;
        entry.layer_index = 0;
        entry.kind = "gdn";
        entry.bucket_tokens = bucket;
        entry.compiled = true;
        entry.mlmodelc_path = "layers/blk_0_m" + std::to_string(bucket) + ".mlmodelc";
        entry.bytes = 64000u + bucket;
        expected_raw_bytes += entry.bytes;
        std::filesystem::create_directories(bundle_dir / entry.mlmodelc_path);
        manifest.layers.push_back(std::move(entry));
    }
    manifest.total_bytes = expected_raw_bytes;
    const std::uint64_t expected_reserved = m1infer::core::page_align(expected_raw_bytes);

    MemoryLedger ledger(13.5);
    {
        auto pool = RamResidentModelPool::load(gguf, ledger, /*scratch_bytes=*/0);
        const auto base_weights = ledger.reserved_bytes(m1infer::core::LedgerCategory::Weights);
        {
            Qwen35RunnerOptions opts;
            opts.max_chunk_tokens = 128;
            Qwen35Runner runner(gguf, pool, opts, &ledger);
            const auto base_scratch = runner.scratch_reserved_bytes();

            std::vector<std::uint32_t> buckets_seen;
            std::string err;
            m1infer::core::Qwen35AneExecutor executor(
                runner.config(), &ledger,
                [&](std::uint32_t layer_idx, std::uint32_t bucket_tokens, const std::string&) {
                    CHECK(layer_idx == 0u);
                    buckets_seen.push_back(bucket_tokens);
                });
            REQUIRE(executor.load_bundle(manifest, bundle_dir, &err));
            REQUIRE(buckets_seen.size() == 2u);
            CHECK(executor.has_layer(0u));
            CHECK_FALSE(executor.has_layer(1u));
            CHECK(executor.layer_count() == 2u);
            CHECK(executor.bundle_bytes() == expected_raw_bytes);
            CHECK(executor.bundle_reserved_bytes() == expected_reserved);
            CHECK(executor.surface_reserved_bytes() > 0u);
            CHECK(ledger.reserved_bytes(m1infer::core::LedgerCategory::Weights) ==
                  base_weights + expected_reserved);
            CHECK(ledger.reserved_bytes(m1infer::core::LedgerCategory::Scratch) ==
                  base_scratch + executor.surface_reserved_bytes());

            // Bucket lookup reuses AneShapeBuckets: exact match, >=50% util padding for M>=64.
            CHECK(executor.select_bucket(0u, 64u) == 64u);
            CHECK(executor.select_bucket(0u, 128u) == 128u);
            CHECK(executor.select_bucket(0u, 65u) == 128u);  // 65*2 >= 128
            CHECK(executor.select_bucket(0u, 32u) == 0u);    // M < 64 non-exact
            CHECK(executor.select_bucket(0u, 129u) == 0u);   // exceeds max bucket
            CHECK(executor.select_bucket(1u, 64u) == 0u);    // unloaded layer

            executor.clear();
            CHECK_FALSE(executor.has_layer(0u));
            CHECK(executor.layer_count() == 0u);
            CHECK(executor.bundle_bytes() == 0u);
            CHECK(executor.bundle_reserved_bytes() == 0u);
            CHECK(executor.surface_reserved_bytes() == 0u);
            CHECK(ledger.reserved_bytes(m1infer::core::LedgerCategory::Weights) == base_weights);
            CHECK(ledger.reserved_bytes(m1infer::core::LedgerCategory::Scratch) == base_scratch);
        }
        CHECK(ledger.reserved_bytes(m1infer::core::LedgerCategory::Weights) == base_weights);
        CHECK(ledger.reserved_bytes(m1infer::core::LedgerCategory::Scratch) == 0u);
        pool.unload();
    }
    CHECK(ledger.reserved_bytes() == 0u);
    std::filesystem::remove_all(bundle_dir, ec);
}

TEST_CASE("Ticket 283: Qwen35AneExecutor pools AneSharedSurface buffers across sequential layers") {
    const std::filesystem::path bundle_dir =
        std::filesystem::temp_directory_path() / "m1infer_ane_fixture_pool_283";
    std::error_code ec;
    std::filesystem::remove_all(bundle_dir, ec);

    auto make_manifest = [&](std::uint32_t gdn_layers,
                             const std::vector<std::uint32_t>& buckets) {
        m1infer::core::AneBundleManifest manifest;
        manifest.schema_version = m1infer::core::kAneBundleManifestSchemaVersion;
        manifest.cache_key = "11223344556677881122334455667788";
        manifest.quant_scheme = std::string(m1infer::core::kAneQuantSchemeU8PerChannel);
        manifest.bucket_shapes = buckets;
        std::uint64_t total = 0;
        for (std::uint32_t layer = 0; layer < gdn_layers; ++layer) {
            for (const std::uint32_t bucket : buckets) {
                m1infer::core::AneBundleLayerEntry entry;
                entry.layer_index = layer;
                entry.kind = "gdn";
                entry.bucket_tokens = bucket;
                entry.compiled = true;
                entry.mlmodelc_path =
                    "layers/blk_" + std::to_string(layer) + "_m" + std::to_string(bucket) + ".mlmodelc";
                entry.bytes = 64000u;
                total += entry.bytes;
                std::filesystem::create_directories(bundle_dir / entry.mlmodelc_path);
                manifest.layers.push_back(std::move(entry));
            }
        }
        manifest.total_bytes = total;
        return manifest;
    };

    m1infer::core::Qwen35Config qwen35_4b_cfg;
    qwen35_4b_cfg.d_model = 2560;
    qwen35_4b_cfg.ssm_group_count = 16;
    qwen35_4b_cfg.ssm_time_step_rank = 32;
    qwen35_4b_cfg.ssm_state_size = 128;

    MemoryLedger ledger(13.5);
    std::string err;

    // 1. Measure single-layer surface reservation at M=1024 (8 surfaces).
    std::uint64_t one_layer_1024_bytes = 0;
    {
        auto manifest = make_manifest(/*gdn_layers=*/1, {1024});
        m1infer::core::Qwen35AneExecutor executor(
            qwen35_4b_cfg, &ledger,
            [](std::uint32_t, std::uint32_t, const std::string&) {});
        REQUIRE(executor.load_bundle(manifest, bundle_dir, &err));
        one_layer_1024_bytes = executor.surface_reserved_bytes();
        CHECK(one_layer_1024_bytes > 0u);
        CHECK(one_layer_1024_bytes <= 120u * 1024u * 1024u);
    }
    CHECK(ledger.reserved_bytes() == 0u);

    // 2. 24 sequential GDN layers at M=1024 must reuse the single 8-surface pool
    //    (keeping Qwen3.5-4B ANE Scratch well under the 120 MiB budget).
    {
        auto manifest = make_manifest(/*gdn_layers=*/24, {1024});
        m1infer::core::Qwen35AneExecutor executor(
            qwen35_4b_cfg, &ledger,
            [](std::uint32_t, std::uint32_t, const std::string&) {});
        REQUIRE(executor.load_bundle(manifest, bundle_dir, &err));
        CHECK(executor.layer_count() == 24u);
        CHECK(executor.surface_pool_count() == 1u);
        CHECK(executor.surface_count() == 8u);
        CHECK(executor.surface_reserved_bytes() == one_layer_1024_bytes);
        CHECK(executor.surface_reserved_bytes() <= 120u * 1024u * 1024u);
        CHECK(ledger.reserved_bytes(m1infer::core::LedgerCategory::Scratch) ==
              executor.surface_reserved_bytes());
        executor.clear();
        CHECK(executor.surface_pool_count() == 0u);
        CHECK(executor.surface_count() == 0u);
        CHECK(executor.surface_reserved_bytes() == 0u);
        CHECK(ledger.reserved_bytes() == 0u);
    }

    // 3. Multiple buckets share one pool per distinct bucket_tokens (not per layer).
    std::uint64_t one_layer_64_bytes = 0;
    std::uint64_t one_layer_128_bytes = 0;
    {
        auto m64 = make_manifest(/*gdn_layers=*/1, {64});
        m1infer::core::Qwen35AneExecutor exec64(
            qwen35_4b_cfg, &ledger,
            [](std::uint32_t, std::uint32_t, const std::string&) {});
        REQUIRE(exec64.load_bundle(m64, bundle_dir, &err));
        one_layer_64_bytes = exec64.surface_reserved_bytes();
    }
    {
        auto m128 = make_manifest(/*gdn_layers=*/1, {128});
        m1infer::core::Qwen35AneExecutor exec128(
            qwen35_4b_cfg, &ledger,
            [](std::uint32_t, std::uint32_t, const std::string&) {});
        REQUIRE(exec128.load_bundle(m128, bundle_dir, &err));
        one_layer_128_bytes = exec128.surface_reserved_bytes();
    }
    {
        auto m_multi = make_manifest(/*gdn_layers=*/4, {64, 128});
        m1infer::core::Qwen35AneExecutor executor(
            qwen35_4b_cfg, &ledger,
            [](std::uint32_t, std::uint32_t, const std::string&) {});
        REQUIRE(executor.load_bundle(m_multi, bundle_dir, &err));
        CHECK(executor.layer_count() == 8u);
        CHECK(executor.surface_pool_count() == 2u);
        CHECK(executor.surface_count() == 16u);
        CHECK(executor.surface_reserved_bytes() == one_layer_64_bytes + one_layer_128_bytes);
        CHECK(ledger.reserved_bytes(m1infer::core::LedgerCategory::Scratch) ==
              executor.surface_reserved_bytes());
    }
    CHECK(ledger.reserved_bytes() == 0u);

    std::filesystem::remove_all(bundle_dir, ec);
}

TEST_CASE("Ticket 437: Qwen35AneExecutor tracks gdn_proj vs gdn and returns Fallback when unattached") {
    const std::filesystem::path bundle_dir =
        std::filesystem::temp_directory_path() / "m1infer_ane_fixture_proj_437";
    std::error_code ec;
    std::filesystem::remove_all(bundle_dir, ec);

    m1infer::core::AneBundleManifest manifest;
    manifest.schema_version = m1infer::core::kAneBundleManifestSchemaVersion;
    manifest.cache_key = "aaaabbbbccccddddeeeeffff00001111";
    manifest.quant_scheme = std::string(m1infer::core::kAneQuantSchemeU8PerChannel);
    manifest.bucket_shapes = {64};
    for (std::uint32_t layer = 0; layer < 2; ++layer) {
        m1infer::core::AneBundleLayerEntry entry;
        entry.layer_index = layer;
        entry.kind = (layer == 0) ? "gdn_proj" : "gdn";
        entry.bucket_tokens = 64u;
        entry.compiled = true;
        entry.mlmodelc_path = "layers/blk_" + std::to_string(layer) + "_m64.mlmodelc";
        entry.bytes = 4096u;
        std::filesystem::create_directories(bundle_dir / entry.mlmodelc_path);
        manifest.total_bytes += entry.bytes;
        manifest.layers.push_back(std::move(entry));
    }

    m1infer::core::Qwen35Config cfg;
    cfg.d_model = 2560;
    cfg.ssm_group_count = 16;
    cfg.ssm_time_step_rank = 32;
    cfg.ssm_state_size = 128;

    MemoryLedger ledger(13.5);
    std::string err;
    m1infer::core::Qwen35AneExecutor executor(
        cfg, &ledger, [](std::uint32_t, std::uint32_t, const std::string&) {});
    REQUIRE(executor.load_bundle(manifest, bundle_dir, &err));
    CHECK(executor.layer_count() == 2u);
    CHECK(executor.surface_pool_count() == 1u);
    CHECK(executor.surface_count() == 8u);
    CHECK(executor.is_proj_only_layer(0u, 64u));
    CHECK_FALSE(executor.is_proj_only_layer(1u, 64u));
    CHECK_FALSE(executor.is_proj_only_layer(99u, 64u));

    std::filesystem::remove_all(bundle_dir, ec);
}

TEST_CASE("Ticket 276: pre_think_prefix_len reuses multi-turn <think> prefixes incrementally with parity") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35_think_pin.gguf"};
    write_synthetic_qwen35_gguf(tmp.path);

    auto gguf = GgufFile::open(tmp.path);
    MemoryLedger ledger(13.5);
    {
        auto model_pool = RamResidentModelPool::load(gguf, ledger);
        Qwen35RunnerOptions opts;
        opts.max_chunk_tokens = 64;
        Qwen35Runner runner(gguf, model_pool, opts);

        // Simulate a hybrid opaque-state model with:
        //   system prefix = 200 tokens
        //   turn1 prompt  = sys(200) + user1(98) + <think>\n(2) = 300 tokens (pre_think = 298)
        //   turn2 stripped= sys(200) + user1(98) + answer1_user2(50) + <think>\n(2) = 350 tokens (pre_think = 348)
        //   turn3 stripped= sys(200) + user1(98) + answer1_user2(50) + answer2_user3(50) + <think>\n(2) = 400 tokens
        std::vector<std::int32_t> sys(200);
        for (std::size_t i = 0; i < sys.size(); ++i) {
            sys[i] = static_cast<std::int32_t>((i * 7 + 3) % 256);
        }
        auto pre_think_1 = sys;
        for (int i = 0; i < 98; ++i) pre_think_1.push_back((i * 11 + 5) % 256);
        auto turn1 = pre_think_1;
        turn1.push_back(240); // synthetic <think>
        turn1.push_back(241); // synthetic \n

        auto pre_think_2 = pre_think_1;
        for (int i = 0; i < 50; ++i) pre_think_2.push_back((i * 13 + 17) % 256);
        auto turn2_stripped = pre_think_2;
        turn2_stripped.push_back(240);
        turn2_stripped.push_back(241);

        auto pre_think_3 = pre_think_2;
        for (int i = 0; i < 50; ++i) pre_think_3.push_back((i * 17 + 29) % 256);
        auto turn3_stripped = pre_think_3;
        turn3_stripped.push_back(240);
        turn3_stripped.push_back(241);

        // Preserved thinking mode: turn2 extends directly past turn1's TurnTip (300)
        // (simulating client sending reasoning_content so <think>...</think> stays in prompt).
        auto turn2_preserved = turn1;
        for (int i = 0; i < 48; ++i) turn2_preserved.push_back((i * 19 + 41) % 256);
        turn2_preserved.push_back(240);
        turn2_preserved.push_back(241);

        auto argmax = [](const std::vector<float>& v) -> std::int32_t {
            return static_cast<std::int32_t>(
                std::distance(v.begin(), std::max_element(v.begin(), v.end())));
        };

        auto cold_st2 = runner.create_prefix_state(512, KvQuantType::F16);
        const auto cold_logits2 = runner.eval_logits_f32(turn2_stripped, cold_st2);
        auto cold_st3 = runner.create_prefix_state(512, KvQuantType::F16);
        const auto cold_logits3 = runner.eval_logits_f32(turn3_stripped, cold_st3);
        auto cold_st_pres = runner.create_prefix_state(512, KvQuantType::F16);
        const auto cold_logits_pres = runner.eval_logits_f32(turn2_preserved, cold_st_pres);

        m1infer::core::Qwen35PrefixPool prefix_pool(
            runner.config(), ledger, /*max_pool_pages=*/16, /*max_ram_bytes=*/0, KvQuantType::F16);
        auto warm_st = prefix_pool.create_active_state(512);

        // Turn 1: captures SystemBoundary(200), pre-think Periodic(298), TurnTip(300).
        m1infer::core::WarmPrefillOptions w1;
        w1.branch_id = 1;
        w1.system_prefix_len = 200;
        w1.pre_think_prefix_len = 298;
        m1infer::core::WarmPrefillResult r1;
        (void)runner.eval_logits_f32_warm(turn1, prefix_pool, warm_st, w1, &r1);
        CHECK(r1.cache_n == 0);
        CHECK(r1.prompt_n == 300);
        CHECK(r1.checkpoints_captured == 3);

        // Turn 2 (stripped reasoning_content): must reuse through pre-think checkpoint 298
        // instead of snapping back to SystemBoundary(200).
        m1infer::core::WarmPrefillOptions w2;
        w2.branch_id = 1;
        w2.system_prefix_len = 200;
        w2.pre_think_prefix_len = 348;
        m1infer::core::WarmPrefillResult r2;
        const auto warm_logits2 = runner.eval_logits_f32_warm(turn2_stripped, prefix_pool, warm_st, w2, &r2);
        CHECK(r2.cache_n == 298);
        CHECK(r2.prompt_n == 52);
        CHECK(cosine_similarity(cold_logits2, warm_logits2) >= 0.9999);
        CHECK(argmax(cold_logits2) == argmax(warm_logits2));

        // Turn 3 (stripped reasoning_content): must reuse incrementally through 348.
        m1infer::core::WarmPrefillOptions w3;
        w3.branch_id = 1;
        w3.system_prefix_len = 200;
        w3.pre_think_prefix_len = 398;
        m1infer::core::WarmPrefillResult r3;
        const auto warm_logits3 = runner.eval_logits_f32_warm(turn3_stripped, prefix_pool, warm_st, w3, &r3);
        CHECK(r3.cache_n == 348);
        CHECK(r3.prompt_n == 52);
        CHECK(cosine_similarity(cold_logits3, warm_logits3) >= 0.9999);
        CHECK(argmax(cold_logits3) == argmax(warm_logits3));

        // Preserved thinking mode: reuses straight through turn1's TurnTip(300).
        m1infer::core::WarmPrefillOptions wp;
        wp.branch_id = 2;
        wp.system_prefix_len = 200;
        wp.pre_think_prefix_len = 348;
        m1infer::core::WarmPrefillResult rp;
        const auto warm_logits_pres =
            runner.eval_logits_f32_warm(turn2_preserved, prefix_pool, warm_st, wp, &rp);
        CHECK(rp.cache_n == 300);
        CHECK(rp.prompt_n == 50);
        CHECK(cosine_similarity(cold_logits_pres, warm_logits_pres) >= 0.9999);
        CHECK(argmax(cold_logits_pres) == argmax(warm_logits_pres));

        prefix_pool.release();
        model_pool.unload();
    }
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("PrefillCommandBufferBudget keeps submissions bounded at <= 2 s") {
    using m1infer::core::PrefillCommandBufferBudget;

    // Cold start is conservative (1 layer) before observing GPU time.
    PrefillCommandBufferBudget budget(2000.0);
    CHECK(budget.next_layer_batch(32, 2048) == 1);

    // Qwen3.5-4B (~469 ms/layer at 2048 tokens) -> 3 layers (~1407 ms < 2000 ms).
    budget.record_batch(1, 2048, 469.0);
    CHECK(budget.next_layer_batch(31, 2048) == 3);
    CHECK(budget.next_layer_batch(2, 2048) == 2);

    // Gemma-4-12b (~917 ms/layer at 2048 tokens) -> 1 layer (~917 ms < 2000 ms).
    PrefillCommandBufferBudget gemma_budget(2000.0);
    gemma_budget.record_batch(1, 2048, 917.0);
    CHECK(gemma_budget.next_layer_batch(48, 2048) == 1);

    // Slowdown shrinks the next batch.
    budget.record_batch(3, 2048, 3000.0); // 1000 ms/layer
    CHECK(budget.next_layer_batch(20, 2048) == 1);

    // Override cap is respected.
    PrefillCommandBufferBudget fixed(2000.0, /*max_layers_override=*/2);
    CHECK(fixed.next_layer_batch(8, 2048) == 2);
    CHECK(fixed.next_layer_batch(1, 2048) == 1);

    // Non-positive budget with no override disables splitting (single CB).
    PrefillCommandBufferBudget disabled(0.0, /*max_layers_override=*/0);
    CHECK(disabled.next_layer_batch(32, 2048) == 32);
}

TEST_CASE("Qwen35Runner multi-submission prefill equivalence and mid-chunk abort (#335)") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen35_cb_split.gguf"};
    write_synthetic_qwen35_gguf(tmp.path);

    auto gguf = GgufFile::open(tmp.path);
    MemoryLedger ledger(13.5);
    {
        auto pool = RamResidentModelPool::load(gguf, ledger);
        std::vector<std::int32_t> prompt(64);
        for (std::size_t i = 0; i < prompt.size(); ++i) {
            prompt[i] = static_cast<std::int32_t>((i * 11 + 5) % 256);
        }

        Qwen35RunnerOptions single_opts;
        single_opts.prefill_cmd_buf_budget_ms = 0.0;
        single_opts.prefill_max_layers_per_cmd = 0;
        Qwen35Runner single_runner(gguf, pool, single_opts);

        Qwen35RunnerOptions split_opts;
        split_opts.prefill_max_layers_per_cmd = 1;
        Qwen35Runner split_runner(gguf, pool, split_opts);

        auto st_single = single_runner.create_prefix_state(512, KvQuantType::F16);
        auto st_split = split_runner.create_prefix_state(512, KvQuantType::F16);

        const auto single_stats = single_runner.prefill(prompt, st_single, 0);
        const auto split_stats = split_runner.prefill(prompt, st_split, 0);
        CHECK_FALSE(single_stats.aborted);
        CHECK_FALSE(split_stats.aborted);
        CHECK(single_stats.command_buffers_submitted == 1);
        CHECK(split_stats.command_buffers_submitted == split_runner.config().n_layers);

        auto argmax = [](const std::vector<float>& v) {
            return static_cast<std::size_t>(
                std::max_element(v.begin(), v.end()) - v.begin());
        };
        auto st_logits_single = single_runner.create_prefix_state(512, KvQuantType::F16);
        auto st_logits_split = split_runner.create_prefix_state(512, KvQuantType::F16);
        const auto logits_single = single_runner.eval_logits_f32(prompt, st_logits_single, 0);
        const auto logits_split = split_runner.eval_logits_f32(prompt, st_logits_split, 0);
        CHECK(cosine_similarity(logits_single, logits_split) >= 0.99999);
        CHECK(argmax(logits_single) == argmax(logits_split));

        // Direct mid-chunk abort stops between submissions without advancing seq_len.
        auto st_abort = split_runner.create_prefix_state(512, KvQuantType::F16);
        int polls = 0;
        const auto abort_stats = split_runner.prefill(
            prompt, st_abort, 0, /*prefill_math=*/true, [&]() { return ++polls >= 1; });
        CHECK(abort_stats.aborted);
        CHECK(abort_stats.tokens_processed == 0);
        CHECK(st_abort.current_seq_len == 0);
        CHECK(abort_stats.command_buffers_submitted == 1);
        CHECK(abort_stats.command_buffers_submitted < split_runner.config().n_layers);

        // Warm mid-chunk abort preserves prior clean checkpoints without
        // capturing a torn AbortBoundary Prefix Checkpoint at `pos`.
        m1infer::core::Qwen35PrefixPool prefix_pool(
            split_runner.config(), ledger, /*max_pool_pages=*/16, /*max_ram_bytes=*/0,
            KvQuantType::F16);
        auto st_warm = prefix_pool.create_active_state(512);
        std::vector<std::int32_t> long_prompt(300);
        for (std::size_t i = 0; i < long_prompt.size(); ++i) {
            long_prompt[i] = static_cast<std::int32_t>((i * 13 + 7) % 256);
        }
        int warm_polls = 0;
        m1infer::core::WarmPrefillOptions wopts;
        wopts.branch_id = 1;
        wopts.system_prefix_len = 128; // Chunk 1 ends cleanly at 128 -> SystemBoundary.
        const int target_poll = static_cast<int>(split_runner.config().n_layers) + 2;
        wopts.should_abort = [&]() {
            // Chunk 1: 1 top-of-loop poll + (n_layers - 1) intra-chunk polls.
            // Chunk 2: 1 top-of-loop poll + 1 intra-chunk poll -> aborts mid-chunk 2.
            return ++warm_polls >= target_poll;
        };
        const auto wres = split_runner.prefill_warm(long_prompt, prefix_pool, st_warm, wopts);
        CHECK(wres.aborted);
        CHECK(wres.prompt_n == 128);
        CHECK(st_warm.current_seq_len == 128);
        // Only the clean SystemBoundary checkpoint at 128 should be preserved.
        CHECK(wres.checkpoints_captured == 1);
        const auto lookup = prefix_pool.cache().lookup(long_prompt);
        CHECK(lookup.cache_n == 128);
        CHECK(lookup.checkpoint != nullptr);
        CHECK(lookup.checkpoint->kind == m1infer::core::CheckpointKind::SystemBoundary);
        CHECK(lookup.checkpoint->token_pos == 128);

        // Retry completes cleanly and matches cold logits.
        auto st_cold = single_runner.create_prefix_state(512, KvQuantType::F16);
        const auto cold_logits = single_runner.eval_logits_f32(long_prompt, st_cold, 0);
        m1infer::core::WarmPrefillOptions wretry;
        wretry.branch_id = 1;
        wretry.system_prefix_len = 128;
        m1infer::core::WarmPrefillResult rres;
        const auto retry_logits =
            split_runner.eval_logits_f32_warm(long_prompt, prefix_pool, st_warm, wretry, &rres);
        CHECK_FALSE(rres.aborted);
        CHECK(rres.cache_n == 128);
        CHECK(cosine_similarity(cold_logits, retry_logits) >= 0.9999);
        CHECK(argmax(cold_logits) == argmax(retry_logits));

        prefix_pool.release();
        pool.unload();
    }
    CHECK(ledger.reserved_bytes() == 0);
}
