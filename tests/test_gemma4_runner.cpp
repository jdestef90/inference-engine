#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "chunk_invariance.hpp"

#include <m1infer/core/expert_streamed.hpp>
#include <m1infer/core/gemma4_runner.hpp>
#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/prefix_store.hpp>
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

using m1infer::core::Gemma4Config;
using m1infer::core::Gemma4PrefixPool;
using m1infer::core::Gemma4Runner;
using m1infer::core::MemoryLedger;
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
void append_kv_u32_array(std::vector<std::uint8_t>& buf, std::string_view k,
                         const std::vector<std::uint32_t>& vals) {
    append_str(buf, k);
    append_u32(buf, static_cast<std::uint32_t>(GgufKvType::Array));
    append_u32(buf, static_cast<std::uint32_t>(GgufKvType::Uint32));
    append_u64(buf, vals.size());
    for (auto v : vals) append_u32(buf, v);
}
void append_kv_bool_array(std::vector<std::uint8_t>& buf, std::string_view k,
                          const std::vector<std::uint8_t>& vals) {
    append_str(buf, k);
    append_u32(buf, static_cast<std::uint32_t>(GgufKvType::Array));
    append_u32(buf, static_cast<std::uint32_t>(GgufKvType::Bool));
    append_u64(buf, vals.size());
    buf.insert(buf.end(), vals.begin(), vals.end());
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

TensorSpec make_f16_tensor(std::string name, std::vector<std::uint64_t> dims,
                           std::mt19937& rng, float scale) {
    std::size_t n = 1;
    for (auto d : dims) n *= d;
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<std::uint8_t> data(n * 2);
    auto* p = reinterpret_cast<std::uint16_t*>(data.data());
    for (std::size_t i = 0; i < n; ++i) p[i] = f32_to_f16(dist(rng));
    return {std::move(name), std::move(dims), GgmlType::F16, std::move(data), 0};
}

// Layer geometry of the synthetic 6-layer gemma4 (5 SWA + 1 global, no attn_v
// on the global layer). The defaults are a tiny model for fast tests; the
// parity-reproduction case uses Gemma-4-12b's real head geometry.
struct SynthGemma4Geom {
    std::uint32_t d_model = 256;
    std::uint32_t d_ff = 512;
    std::uint32_t n_q = 4;
    std::uint32_t d_head_swa = 64;
    std::uint32_t d_head_global = 128;
    std::uint32_t kv_swa = 2;
    std::uint32_t kv_global = 1;
};

// Synthetic 6-layer gemma4: 5 SWA + 1 global (no attn_v).
void write_synthetic_gemma4_gguf(const std::filesystem::path& path,
                                 std::uint32_t sliding_window = 1024,
                                 const SynthGemma4Geom& geom = {}) {
    const std::uint32_t d_model = geom.d_model;
    const std::uint32_t d_ff = geom.d_ff;
    const std::uint32_t n_q = geom.n_q;
    constexpr std::uint32_t vocab = 256;
    const std::vector<std::uint32_t> kv_expected = {
        geom.kv_swa, geom.kv_swa, geom.kv_swa, geom.kv_swa, geom.kv_swa, geom.kv_global};

    std::mt19937 rng(2026);
    std::vector<TensorSpec> tensors;
    tensors.push_back(make_f16_tensor("token_embd.weight", {d_model, vocab}, rng, 0.05f));
    tensors.push_back(make_f32_tensor("output_norm.weight", {d_model}, 1.0f));

    for (std::uint32_t l = 0; l < 6; ++l) {
        const bool swa = l < 5;
        const std::uint32_t d_head = swa ? geom.d_head_swa : geom.d_head_global;
        const std::uint32_t n_kv = kv_expected[l];
        const std::string p = "blk." + std::to_string(l) + ".";
        tensors.push_back(make_f32_tensor(p + "attn_norm.weight", {d_model}, 1.0f));
        tensors.push_back(make_f32_tensor(p + "post_attention_norm.weight", {d_model}, 1.0f));
        tensors.push_back(make_f32_tensor(p + "ffn_norm.weight", {d_model}, 1.0f));
        tensors.push_back(make_f32_tensor(p + "post_ffw_norm.weight", {d_model}, 1.0f));
        tensors.push_back(make_f16_tensor(p + "attn_q.weight", {d_model, n_q * d_head}, rng, 0.04f));
        tensors.push_back(make_f32_tensor(p + "attn_q_norm.weight", {d_head}, 1.0f));
        tensors.push_back(make_f16_tensor(p + "attn_k.weight", {d_model, n_kv * d_head}, rng, 0.04f));
        tensors.push_back(make_f32_tensor(p + "attn_k_norm.weight", {d_head}, 1.0f));
        if (swa) {
            tensors.push_back(make_f16_tensor(p + "attn_v.weight", {d_model, n_kv * d_head}, rng, 0.04f));
        }
        tensors.push_back(make_f16_tensor(p + "attn_output.weight", {n_q * d_head, d_model}, rng, 0.04f));
        tensors.push_back(make_f16_tensor(p + "ffn_gate.weight", {d_model, d_ff}, rng, 0.04f));
        tensors.push_back(make_f16_tensor(p + "ffn_up.weight", {d_model, d_ff}, rng, 0.04f));
        tensors.push_back(make_f16_tensor(p + "ffn_down.weight", {d_ff, d_model}, rng, 0.04f));
        tensors.push_back(make_f32_tensor(p + "layer_output_scale.weight", {1}, l == 2 ? 0.5f : 1.0f));
    }

    std::vector<std::uint8_t> kvs;
    std::uint64_t kv_count = 0;
    auto ks = [&](std::string_view k, std::string_view v) { append_kv_str(kvs, k, v); ++kv_count; };
    auto ku = [&](std::string_view k, std::uint32_t v) { append_kv_u32(kvs, k, v); ++kv_count; };
    auto kf = [&](std::string_view k, float v) { append_kv_f32(kvs, k, v); ++kv_count; };
    ks("general.architecture", "gemma4");
    ku("gemma4.block_count", 6);
    ku("gemma4.context_length", 8192);
    ku("gemma4.embedding_length", d_model);
    ku("gemma4.feed_forward_length", d_ff);
    ku("gemma4.attention.head_count", n_q);
    kf("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
    ku("gemma4.attention.key_length", geom.d_head_global);
    ku("gemma4.attention.value_length", geom.d_head_global);
    ku("gemma4.attention.key_length_swa", geom.d_head_swa);
    ku("gemma4.attention.value_length_swa", geom.d_head_swa);
    ku("gemma4.attention.sliding_window", sliding_window);
    append_kv_bool_array(kvs, "gemma4.attention.sliding_window_pattern", {1, 1, 1, 1, 1, 0});
    ++kv_count;
    append_kv_u32_array(kvs, "gemma4.attention.head_count_kv", kv_expected);
    ++kv_count;
    kf("gemma4.rope.freq_base", 1000000.0f);
    kf("gemma4.rope.freq_base_swa", 10000.0f);
    ku("gemma4.rope.dimension_count", geom.d_head_global);
    ku("gemma4.rope.dimension_count_swa", geom.d_head_swa);
    kf("gemma4.final_logit_softcapping", 30.0f);
    ku("gemma4.attention.shared_kv_layers", 0);
    ku("gemma4.embedding_length_per_layer_input", 0);
    ku("tokenizer.ggml.eos_token_id", 106);

    std::vector<std::uint8_t> hdr;
    append_u32(hdr, 0x46554747u);
    append_u32(hdr, 3u);
    append_u64(hdr, tensors.size());
    append_u64(hdr, kv_count);
    hdr.insert(hdr.end(), kvs.begin(), kvs.end());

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

std::int32_t argmax_of(const std::vector<float>& v) {
    return static_cast<std::int32_t>(std::distance(v.begin(), std::max_element(v.begin(), v.end())));
}

} // namespace

TEST_CASE("Gemma4Config parses 5:1 SWA/global pattern from GGUF metadata") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4_cfg.gguf"};
    write_synthetic_gemma4_gguf(tmp.path);
    auto gguf = GgufFile::open(tmp.path);
    const auto cfg = Gemma4Config::from_gguf(gguf);
    CHECK(cfg.n_layers == 6);
    CHECK(cfg.is_swa(0));
    CHECK(cfg.is_swa(4));
    CHECK(!cfg.is_swa(5));
    CHECK(cfg.n_kv_heads(0) == 2);
    CHECK(cfg.n_kv_heads(5) == 1);
    CHECK(cfg.head_dim(0) == 64);
    CHECK(cfg.head_dim(5) == 128);
    CHECK(cfg.window_size(0) == 1024);
    CHECK(cfg.window_size(5) == 0);
    CHECK(cfg.attn_config(0, KvQuantType::Q8_0).attn_scale == 1.0f);
    CHECK(cfg.n_swa_layers() == 5);
    CHECK(cfg.final_logit_softcapping == 30.0f);
    CHECK(cfg.vocab_size == 256);
    // Uniform padded stride covers both layer shapes.
    CHECK(cfg.uniform_page_stride_bytes(KvQuantType::Q8_0) >=
          m1infer::metal::PagedAttention::kv_page_bytes(cfg.attn_config(5, KvQuantType::Q8_0)));
}

TEST_CASE("Gemma4Runner chunked prefill matches token-by-token and decode is deterministic") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4.gguf"};
    write_synthetic_gemma4_gguf(tmp.path);
    auto gguf = GgufFile::open(tmp.path);
    MemoryLedger ledger(13.5);
    auto pool = RamResidentModelPool::load(gguf, ledger);

    m1infer::core::Gemma4RunnerOptions opts;
    opts.max_chunk_tokens = 4;
    Gemma4Runner runner(gguf, pool, opts);

    const std::vector<std::int32_t> prompt = {1, 5, 17, 42, 99, 7, 200, 3};

    auto st_chunked = runner.create_prefix_state(512, KvQuantType::F16);
    const auto logits_chunked = runner.eval_logits_f32(prompt, st_chunked);
    REQUIRE(logits_chunked.size() == 256);
    // Softcap bounds logits to (-30, 30).
    for (float v : logits_chunked) {
        CHECK(std::abs(v) < 30.0f);
    }

    auto st_tok = runner.create_prefix_state(512, KvQuantType::F16);
    std::vector<float> logits_tok;
    for (std::uint32_t i = 0; i < prompt.size(); ++i) {
        logits_tok = runner.eval_logits_f32(
            std::span<const std::int32_t>(&prompt[i], 1), st_tok, i);
    }
    CHECK(cosine_similarity(logits_chunked, logits_tok) >= 0.999);
    CHECK(argmax_of(logits_chunked) == argmax_of(logits_tok));

    auto st_q8 = runner.create_prefix_state(512, KvQuantType::Q8_0);
    const auto logits_q8 = runner.eval_logits_f32(prompt, st_q8);
    CHECK(cosine_similarity(logits_chunked, logits_q8) >= 0.99);

    auto run_decode = [&]() {
        auto st = runner.create_prefix_state(512, KvQuantType::Q8_0);
        runner.prefill(prompt, st, 0);
        std::vector<std::int32_t> gen;
        SamplingParams sp;
        sp.temperature = 0.0f;
        std::mt19937_64 rng(0);
        std::int32_t cur = argmax_of(logits_q8);
        gen.push_back(cur);
        for (int step = 0; step < 5; ++step) {
            auto cands = runner.decode_step(
                cur, static_cast<std::uint32_t>(prompt.size() + step), st);
            auto res = Sampler::sample(cands, sp, gen, rng);
            cur = res.token_id;
            gen.push_back(cur);
        }
        return gen;
    };
    CHECK(run_decode() == run_decode());
}

TEST_CASE("Weight Pack and source GGUF produce the same Gemma-4 runner logits") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4_pack.gguf"};
    write_synthetic_gemma4_gguf(tmp.path);
    TempFile pack_tmp{tmp.path.parent_path() / "m1infer_synth_gemma4_pack.m1pack"};
    (void)m1infer::weights::pack_gguf_to_m1pack(tmp.path, pack_tmp.path);

    const auto gguf = GgufFile::open(tmp.path);
    const auto pack = m1infer::weights::WeightPack::open(pack_tmp.path);
    CHECK(pack.architecture() == gguf.architecture());

    MemoryLedger ledger(13.5);
    auto pool_gguf = RamResidentModelPool::load(gguf, ledger);
    auto pool_pack = RamResidentModelPool::load(pack, ledger);

    m1infer::core::Gemma4RunnerOptions opts;
    opts.max_chunk_tokens = 4;
    Gemma4Runner runner_gguf(gguf, pool_gguf, opts);
    Gemma4Runner runner_pack(pack, pool_pack, opts);

    const std::vector<std::int32_t> prompt = {1, 5, 17, 42, 99, 7, 200, 3};
    auto st_gguf = runner_gguf.create_prefix_state(512, KvQuantType::F16);
    auto st_pack = runner_pack.create_prefix_state(512, KvQuantType::F16);
    const auto logits_gguf = runner_gguf.eval_logits_f32(prompt, st_gguf);
    const auto logits_pack = runner_pack.eval_logits_f32(prompt, st_pack);
    REQUIRE(logits_pack.size() == logits_gguf.size());
    CHECK(cosine_similarity(logits_pack, logits_gguf) >= 0.9999);
    CHECK(argmax_of(logits_pack) == argmax_of(logits_gguf));
}

TEST_CASE("Gemma4PrefixPool SlidingWindowKV checkpoint captures window tail and restores it") {
    Gemma4Config cfg;
    cfg.n_layers = 6;
    cfg.d_model = 64;
    cfg.d_ff = 128;
    cfg.n_q_heads = 4;
    cfg.sliding_window_pattern = {true, true, true, true, true, false};
    cfg.n_kv_heads_per_layer = {2, 2, 2, 2, 2, 1};
    cfg.key_length = 128;
    cfg.key_length_swa = 64;
    cfg.value_length = 128;
    cfg.value_length_swa = 64;
    cfg.sliding_window = 256;

    MemoryLedger ledger(13.5);
    Gemma4PrefixPool pool(cfg, ledger, 4, 0, KvQuantType::Q8_0);
    auto state = pool.create_active_state(1024);

    // Dress every layer's backing (owned SWA ring buffers + shared global pool);
    // remember token 299/head 0 K row on SWA layer 0.
    const auto view = pool.kv_pool_view();
    CHECK(view.k_pools.size() == 1);
    CHECK(view.v_pools.size() == 1);
    CHECK(pool.global_page_stride_bytes() == cfg.global_page_stride_bytes(KvQuantType::Q8_0));
    CHECK(pool.swa_page_stride_bytes() == cfg.swa_page_stride_bytes(KvQuantType::Q8_0));
    const std::size_t swa_stride = pool.swa_page_stride_bytes();
    const std::size_t global_stride = pool.global_page_stride_bytes();
    const std::uint32_t ring_pages = cfg.swa_ring_pages();
    CHECK(ring_pages == 2u); // ceil(256/256) + 1
    std::vector<std::uint8_t> saved_row;
    for (std::size_t l = 0; l < 6; ++l) {
        const auto& kv = state.attn_kv[state.layer_state_index[l]];
        std::uint8_t* kbase = nullptr;
        std::uint8_t* vbase = nullptr;
        std::size_t bytes = 0;
        if (cfg.is_swa(static_cast<std::uint32_t>(l))) {
            REQUIRE(kv.is_swa_ring);
            REQUIRE(kv.ring_pages == ring_pages);
            kbase = static_cast<std::uint8_t*>(kv.k_pages.contents());
            vbase = static_cast<std::uint8_t*>(kv.v_pages.contents());
            bytes = ring_pages * swa_stride;
        } else {
            REQUIRE(!kv.is_swa_ring);
            kbase = static_cast<std::uint8_t*>(view.k_pools[0]);
            vbase = static_cast<std::uint8_t*>(view.v_pools[0]);
            bytes = 4 * global_stride;
        }
        for (std::size_t i = 0; i < bytes; ++i) {
            kbase[i] = static_cast<std::uint8_t>((i * 31 + l * 7) & 0xFF);
            vbase[i] = static_cast<std::uint8_t>((i * 17 + l * 11) & 0xFF);
        }
        if (l == 0) {
            const std::size_t row_bytes = 2 * 34; // d=64 Q8_0
            const std::uint32_t t = 299;
            const std::uint32_t phys = state.page_table_data_for(kv)[t / 256];
            const std::size_t off = static_cast<std::size_t>(phys) * swa_stride +
                                    static_cast<std::size_t>(t % 256) * row_bytes;
            saved_row.assign(kbase + off, kbase + off + row_bytes);
        }
    }

    const auto cp = pool.capture_checkpoint(state, m1infer::core::CheckpointKind::TurnTip, 300, 7);
    CHECK(cp.layer_blobs.size() == 5);
    // Window tail = tokens [44, 300): 256 tokens per SWA layer.
    const std::size_t row_bytes = 2 * 34;
    CHECK(cp.layer_blobs[0].size() == 256u * 2u * row_bytes * 2u);
    CHECK(cp.accounted_bytes > 0);

    // Wipe pools and ring buffers, then restore and verify the saved row is back in place.
    for (std::size_t l = 0; l < 6; ++l) {
        if (cfg.is_swa(static_cast<std::uint32_t>(l))) {
            const auto& kv = state.attn_kv[state.layer_state_index[l]];
            std::memset(kv.k_pages.contents(), 0, ring_pages * swa_stride);
            std::memset(kv.v_pages.contents(), 0, ring_pages * swa_stride);
        } else {
            std::memset(view.k_pools[0], 0, 4 * global_stride);
            std::memset(view.v_pools[0], 0, 4 * global_stride);
        }
    }
    pool.restore_checkpoint(state, cp);
    const auto& kv0 = state.attn_kv[state.layer_state_index[0]];
    const auto* kbase0 = static_cast<const std::uint8_t*>(kv0.k_pages.contents());
    const std::uint32_t t = 299;
    const std::uint32_t phys = state.page_table_data_for(kv0)[t / 256];
    const std::size_t off = static_cast<std::size_t>(phys) * swa_stride +
                            static_cast<std::size_t>(t % 256) * row_bytes;
    CHECK(std::memcmp(kbase0 + off, saved_row.data(), saved_row.size()) == 0);
    pool.release();
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Gemma4 SWA ring wraparound, checkpoint restore across ring boundary, and 128K budget") {
    // 1. SWA ring wraparound and checkpoint restore across ring boundary.
    Gemma4Config cfg;
    cfg.n_layers = 6;
    cfg.d_model = 64;
    cfg.d_ff = 128;
    cfg.n_q_heads = 4;
    cfg.sliding_window_pattern = {true, true, true, true, true, false};
    cfg.n_kv_heads_per_layer = {2, 2, 2, 2, 2, 1};
    cfg.key_length = 128;
    cfg.key_length_swa = 64;
    cfg.value_length = 128;
    cfg.value_length_swa = 64;
    cfg.sliding_window = 512; // ring_pages = ceil(512/256) + 1 = 3

    const std::uint32_t ring_pages = cfg.swa_ring_pages();
    REQUIRE(ring_pages == 3u);

    MemoryLedger ledger(13.5);
    Gemma4PrefixPool pool(cfg, ledger, 8, 0, KvQuantType::Q8_0);
    auto state = pool.create_active_state(2048); // 8 logical pages over 3 ring slots
    const auto& kv0 = state.attn_kv[state.layer_state_index[0]];
    REQUIRE(kv0.is_swa_ring);
    const auto* swa_pt = state.page_table_data_for(kv0);
    CHECK(swa_pt[0] == 0u);
    CHECK(swa_pt[1] == 1u);
    CHECK(swa_pt[2] == 2u);
    CHECK(swa_pt[3] == 0u);
    CHECK(swa_pt[4] == 1u);
    CHECK(swa_pt[5] == 2u);
    CHECK(swa_pt[6] == 0u);

    // Populate tokens spanning across the ring wrap boundary [1000, 1400).
    // Window of 512 ending at 1400 is [888, 1400), covering logical pages 3, 4, 5
    // -> ring slots 0, 1, 2 (wraps around from page 2 -> 0 -> 1 -> 2).
    const std::size_t swa_stride = pool.swa_page_stride_bytes();
    const std::size_t row_bytes = 2 * 34; // d=64 Q8_0
    const std::size_t head_stride = 256u * row_bytes;
    auto write_tok = [&](std::uint32_t t, std::uint8_t k_tag, std::uint8_t v_tag) {
        for (std::uint32_t l = 0; l < cfg.n_layers; ++l) {
            if (!cfg.is_swa(l)) continue;
            const auto& kv = state.attn_kv[state.layer_state_index[l]];
            auto* kbase = static_cast<std::uint8_t*>(kv.k_pages.contents());
            auto* vbase = static_cast<std::uint8_t*>(kv.v_pages.contents());
            const std::uint32_t phys = state.page_table_data_for(kv)[t / 256u];
            const std::size_t tok_off = static_cast<std::size_t>(t % 256u) * row_bytes;
            for (std::uint32_t h = 0; h < 2u; ++h) {
                const std::size_t off = static_cast<std::size_t>(phys) * swa_stride +
                                        static_cast<std::size_t>(h) * head_stride + tok_off;
                std::memset(kbase + off, static_cast<int>((k_tag + l + h) & 0xFF), row_bytes);
                std::memset(vbase + off, static_cast<int>((v_tag + l + h) & 0xFF), row_bytes);
            }
        }
    };
    const std::uint32_t end_pos = 1400;
    const std::uint32_t begin_pos = end_pos - cfg.sliding_window; // 888
    for (std::uint32_t t = begin_pos; t < end_pos; ++t) {
        write_tok(t, static_cast<std::uint8_t>(t & 0xFF),
                  static_cast<std::uint8_t>((t * 3u) & 0xFF));
    }

    const auto cp =
        pool.capture_checkpoint(state, m1infer::core::CheckpointKind::TurnTip, end_pos, 42);
    REQUIRE(cp.layer_blobs.size() == cfg.n_swa_layers());

    // Wipe ring buffers and restore across the ring wrap boundary.
    for (std::uint32_t l = 0; l < cfg.n_layers; ++l) {
        if (!cfg.is_swa(l)) continue;
        const auto& kv = state.attn_kv[state.layer_state_index[l]];
        std::memset(kv.k_pages.contents(), 0, ring_pages * swa_stride);
        std::memset(kv.v_pages.contents(), 0, ring_pages * swa_stride);
    }
    pool.restore_checkpoint(state, cp);

    // Every token in [888, 1400) must match byte-for-byte in its wrapped ring slot.
    for (std::uint32_t t : {888u, 1023u, 1024u, 1279u, 1280u, 1399u}) {
        const auto& kv = state.attn_kv[state.layer_state_index[0]];
        const auto* kbase = static_cast<const std::uint8_t*>(kv.k_pages.contents());
        const auto* vbase = static_cast<const std::uint8_t*>(kv.v_pages.contents());
        const std::uint32_t phys = state.page_table_data_for(kv)[t / 256u];
        const std::size_t off = static_cast<std::size_t>(phys) * swa_stride +
                                static_cast<std::size_t>(t % 256u) * row_bytes;
        CHECK(kbase[off] == static_cast<std::uint8_t>(t & 0xFF));
        CHECK(vbase[off] == static_cast<std::uint8_t>((t * 3u) & 0xFF));
    }
    pool.release();
    CHECK(ledger.reserved_bytes() == 0);

    // 2. plan_pinned_prefix_budget sizing at 128K / 196K / 262K for Gemma-4-12b & 26B-A4B geometry.
    Gemma4Config full_cfg;
    full_cfg.n_layers = 48;
    full_cfg.d_model = 3840;
    full_cfg.n_q_heads = 16;
    full_cfg.key_length = 512;
    full_cfg.key_length_swa = 256;
    full_cfg.sliding_window = 1024;
    CHECK(full_cfg.n_swa_layers() == 40u);
    CHECK(full_cfg.n_global_layers() == 8u);
    CHECK(full_cfg.swa_ring_pages() == 5u);

    const std::uint64_t kv_per_page_q8 = full_cfg.kv_bytes_per_page(KvQuantType::Q8_0);
    // Only 8 global layers: 8 * 2 * (1 * 512/32 * 34 * 256) = 2,228,224 bytes/page.
    CHECK(kv_per_page_q8 == 8ULL * 2ULL * 139264ULL);

    // Gemma-4-12b/26B-A4B fits 128K (512 pages -> ~1.06 GiB) and 256K (~2.125 GiB)
    // comfortably inside a 3.0 GiB Prefix State budget.
    const std::uint64_t prefix_budget = 3ULL * 1024 * 1024 * 1024;
    const auto b128 = m1infer::core::plan_pinned_prefix_budget(
        131072, /*explicit_ctx=*/true, 262144, kv_per_page_q8,
        m1infer::core::kDefaultKvPageTokens, prefix_budget, /*kv_is_q4=*/false);
    CHECK(b128.effective_context_tokens == 131072u);
    CHECK(b128.kv_pages == 512u);
    CHECK(b128.kv_bytes == 512ULL * kv_per_page_q8);
    CHECK(b128.total_prefix_cap_bytes <= prefix_budget);

    const auto b256 = m1infer::core::plan_pinned_prefix_budget(
        262144, /*explicit_ctx=*/true, 262144, kv_per_page_q8,
        m1infer::core::kDefaultKvPageTokens, prefix_budget, /*kv_is_q4=*/false);
    CHECK(b256.effective_context_tokens == 262144u);
    CHECK(b256.kv_pages == 1024u);
    CHECK(b256.total_prefix_cap_bytes <= prefix_budget);
}

TEST_CASE("Gemma4 warm linear and branched turns match Cold Prefill logits") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4_warm.gguf"};
    write_synthetic_gemma4_gguf(tmp.path);
    auto gguf = GgufFile::open(tmp.path);
    MemoryLedger ledger(13.5);
    {
        auto model_pool = RamResidentModelPool::load(gguf, ledger);
        m1infer::core::Gemma4RunnerOptions opts;
        opts.max_chunk_tokens = 64;
        Gemma4Runner runner(gguf, model_pool, opts);

        std::vector<std::int32_t> sys(280);
        for (std::size_t i = 0; i < sys.size(); ++i) sys[i] = (i * 7 + 3) % 256;
        auto turn1 = sys;
        for (int i = 0; i < 20; ++i) turn1.push_back((i * 11 + 5) % 256);
        auto turn2_linear = turn1;
        for (int i = 0; i < 40; ++i) turn2_linear.push_back((i * 13 + 17) % 256);
        auto turn3_branch = sys;
        for (int i = 0; i < 45; ++i) turn3_branch.push_back((i * 19 + 101) % 256);

        auto cold_st2 = runner.create_prefix_state(512, KvQuantType::F16);
        const auto cold_logits2 = runner.eval_logits_f32(turn2_linear, cold_st2);
        auto cold_st3 = runner.create_prefix_state(512, KvQuantType::F16);
        const auto cold_logits3 = runner.eval_logits_f32(turn3_branch, cold_st3);

        Gemma4PrefixPool prefix_pool(runner.config(), ledger, 16, 0, KvQuantType::F16);
        auto warm_st = prefix_pool.create_active_state(512);

        m1infer::core::WarmPrefillOptions w1;
        w1.branch_id = 1;
        w1.system_prefix_len = 280;
        m1infer::core::WarmPrefillResult r1;
        (void)runner.eval_logits_f32_warm(turn1, prefix_pool, warm_st, w1, &r1);
        CHECK(r1.cache_n == 0);
        CHECK(r1.prompt_n == 300);
        CHECK(r1.checkpoints_captured == 2);

        m1infer::core::WarmPrefillResult r2;
        const auto warm_logits2 = runner.eval_logits_f32_warm(
            turn2_linear, prefix_pool, warm_st, {.branch_id = 1}, &r2);
        CHECK(r2.cache_n == 300);
        CHECK(r2.prompt_n == 40);
        CHECK(cosine_similarity(cold_logits2, warm_logits2) >= 0.9999);
        CHECK(argmax_of(cold_logits2) == argmax_of(warm_logits2));

        m1infer::core::WarmPrefillResult r3;
        const auto warm_logits3 = runner.eval_logits_f32_warm(
            turn3_branch, prefix_pool, warm_st, {.branch_id = 2}, &r3);
        CHECK(r3.cache_n == 280);
        CHECK(r3.prompt_n == 45);
        CHECK(cosine_similarity(cold_logits3, warm_logits3) >= 0.999);
        CHECK(argmax_of(cold_logits3) == argmax_of(warm_logits3));
        CHECK(prefix_pool.cache().stats().cow_copies >= 1);

        prefix_pool.release();
        model_pool.unload();
    }
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Gemma4PrefixPool flushes to PrefixStore and restores across restarts") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4_ps.gguf"};
    write_synthetic_gemma4_gguf(tmp.path);
    const auto store_dir = std::filesystem::temp_directory_path() / "m1infer_synth_gemma4_ps_dir";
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
        m1infer::core::Gemma4RunnerOptions opts;
        opts.max_chunk_tokens = 64;
        Gemma4Runner runner(gguf, model_pool, opts);

        std::vector<std::int32_t> prefix(560);
        for (std::size_t i = 0; i < prefix.size(); ++i) prefix[i] = (i * 11 + 5) % 256;
        auto full_prompt = prefix;
        for (int i = 0; i < 32; ++i) full_prompt.push_back((i * 17 + 19) % 256);

        auto cold_st = runner.create_prefix_state(1024, KvQuantType::F16);
        const auto cold_logits = runner.eval_logits_f32(full_prompt, cold_st);

        {
            m1infer::core::PrefixStore store(m1infer::core::PrefixStoreConfig{.store_dir = store_dir});
            Gemma4PrefixPool pool1(runner.config(), ledger, 8, 0, KvQuantType::F16);
            pool1.attach_prefix_store(&store, fp);
            auto st1 = pool1.create_active_state(1024);
            (void)runner.eval_logits_f32_warm(prefix, pool1, st1, {.branch_id = 1});
            CHECK(pool1.flush_to_prefix_store() >= 1);
            pool1.release();
        }
        {
            m1infer::core::PrefixStore store2(m1infer::core::PrefixStoreConfig{.store_dir = store_dir});
            Gemma4PrefixPool pool2(runner.config(), ledger, 8, 0, KvQuantType::F16);
            pool2.attach_prefix_store(&store2, fp);
            auto st2 = pool2.create_active_state(1024);
            m1infer::core::WarmPrefillResult r2;
            const auto warm_logits =
                runner.eval_logits_f32_warm(full_prompt, pool2, st2, {.branch_id = 2}, &r2);
            CHECK(r2.restored_from_prefix_store);
            CHECK(r2.cache_n == 560);
            CHECK(r2.prompt_n == 32);
            CHECK(cosine_similarity(cold_logits, warm_logits) >= 0.9999);
            CHECK(argmax_of(cold_logits) == argmax_of(warm_logits));
            pool2.release();
        }
        model_pool.unload();
    }
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Ticket #37: Gemma4PrefixPool::grow preserves live branches and multi-page decode (>512 tokens) commits TurnTip") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4_t37.gguf"};
    write_synthetic_gemma4_gguf(tmp.path);

    auto gguf = GgufFile::open(tmp.path);
    MemoryLedger ledger(13.5);
    {
        auto model_pool = RamResidentModelPool::load(gguf, ledger);
        m1infer::core::Gemma4RunnerOptions opts;
        opts.max_chunk_tokens = 64;
        Gemma4Runner runner(gguf, model_pool, opts);

        std::vector<std::int32_t> prompt(200);
        for (std::size_t i = 0; i < prompt.size(); ++i) {
            prompt[i] = static_cast<std::int32_t>((i * 11 + 5) % 256);
        }

        Gemma4PrefixPool prefix_pool(runner.config(), ledger, 4, 0, KvQuantType::F16);
        {
            auto st1 = prefix_pool.create_active_state(256);
            (void)runner.eval_logits_f32_warm(prompt, prefix_pool, st1, {.branch_id = 1});
            REQUIRE(prefix_pool.cache().lookup(prompt).cache_n == 200);
        }

        CHECK(prefix_pool.grow(16));
        CHECK(prefix_pool.max_pool_pages() == 16);
        CHECK(prefix_pool.cache().lookup(prompt).cache_n == 200);

        auto st2 = prefix_pool.create_active_state(1024);
        const auto logits = runner.eval_logits_f32_warm(prompt, prefix_pool, st2, {.branch_id = 1});
        auto match = prefix_pool.cache().lookup(prompt);
        auto plan = prefix_pool.cache().begin_branch_write(prompt, match);
        auto* pt = static_cast<std::uint32_t*>(st2.page_table_buf.contents());
        for (std::size_t i = 0; i < plan.page_table.size(); ++i) pt[i] = plan.page_table[i];

        std::vector<std::int32_t> full_seq = prompt;
        std::int32_t cur = argmax_of(logits);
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
        REQUIRE(plan.page_table.size() == 3);

        auto cp = prefix_pool.capture_checkpoint(
            st2, m1infer::core::CheckpointKind::TurnTip,
            static_cast<std::uint32_t>(full_seq.size()), 1);
        prefix_pool.cache().commit_branch_write(
            plan.pin_handle, full_seq, plan, 1, {std::move(cp)});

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
        CHECK(cosine_similarity(cold_logits, warm_logits) >= 0.999);
        CHECK(argmax_of(cold_logits) == argmax_of(warm_logits));

        prefix_pool.release();
        model_pool.unload();
    }
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Ticket #37: Gemma4 system-boundary checkpoint captures at system_prefix_len and reuses preamble on branched Warm Prefix Turn") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4_sys.gguf"};
    write_synthetic_gemma4_gguf(tmp.path);

    auto gguf = GgufFile::open(tmp.path);
    MemoryLedger ledger(13.5);
    {
        auto model_pool = RamResidentModelPool::load(gguf, ledger);
        m1infer::core::Gemma4RunnerOptions opts;
        opts.max_chunk_tokens = 64;
        Gemma4Runner runner(gguf, model_pool, opts);

        const std::uint32_t sys_len = 200;
        std::vector<std::int32_t> sys_preamble(sys_len);
        for (std::size_t i = 0; i < sys_preamble.size(); ++i) {
            sys_preamble[i] = static_cast<std::int32_t>((i * 7 + 3) % 256);
        }
        auto turn1 = sys_preamble;
        for (int i = 0; i < 40; ++i) turn1.push_back((i * 13 + 11) % 256);
        auto turn2_branch = sys_preamble;
        for (int i = 0; i < 45; ++i) turn2_branch.push_back((i * 19 + 77) % 256);

        auto cold_st2 = runner.create_prefix_state(512, KvQuantType::F16);
        const auto cold_logits2 = runner.eval_logits_f32(turn2_branch, cold_st2);

        Gemma4PrefixPool prefix_pool(runner.config(), ledger, 8, 0, KvQuantType::F16);
        auto st1 = prefix_pool.create_active_state(512);
        m1infer::core::WarmPrefillOptions wopts1;
        wopts1.branch_id = 1;
        wopts1.system_prefix_len = sys_len;
        m1infer::core::WarmPrefillResult r1;
        (void)runner.eval_logits_f32_warm(turn1, prefix_pool, st1, wopts1, &r1);
        CHECK(r1.checkpoints_captured >= 1);

        // Branched turn 2 with different user message reuses the SystemBoundary checkpoint.
        auto st2 = prefix_pool.create_active_state(512);
        m1infer::core::WarmPrefillOptions wopts2;
        wopts2.branch_id = 1;
        wopts2.system_prefix_len = sys_len;
        m1infer::core::WarmPrefillResult r2;
        const auto warm_logits2 =
            runner.eval_logits_f32_warm(turn2_branch, prefix_pool, st2, wopts2, &r2);
        CHECK(r2.cache_n == sys_len);
        CHECK(r2.prompt_n == 45);
        CHECK(cosine_similarity(cold_logits2, warm_logits2) >= 0.9999);
        CHECK(argmax_of(cold_logits2) == argmax_of(warm_logits2));

        prefix_pool.release();
        model_pool.unload();
    }
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Gemma4PrefillRunner: chunk size step-down 2048 -> 1024 -> 512 and recovery -> 2048") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4_chunk.gguf"};
    write_synthetic_gemma4_gguf(tmp.path);
    auto gguf = GgufFile::open(tmp.path);
    MemoryLedger ledger(13.5);
    auto model_pool = RamResidentModelPool::load(gguf, ledger);
    m1infer::core::Gemma4RunnerOptions opts;
    opts.max_chunk_tokens = 2048;
    Gemma4Runner runner(gguf, model_pool, opts);

    auto& prefill = runner.prefill_runner();
    CHECK(prefill.max_chunk_tokens() == 2048);

    prefill.set_max_chunk_tokens(1024);
    CHECK(prefill.max_chunk_tokens() == 1024);

    prefill.set_max_chunk_tokens(512);
    CHECK(prefill.max_chunk_tokens() == 512);

    // Recovery back to 2048 must succeed without throwing.
    prefill.set_max_chunk_tokens(2048);
    CHECK(prefill.max_chunk_tokens() == 2048);

    // Values outside [1, allocated_max_chunk_tokens] must still throw.
    CHECK_THROWS_AS(prefill.set_max_chunk_tokens(0), std::invalid_argument);
    CHECK_THROWS_AS(prefill.set_max_chunk_tokens(2049), std::invalid_argument);

    model_pool.unload();
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Gemma4Runner reserves layer-aliased MTLHeap scratch in MemoryLedger and returns to 0 on destroy") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4_heap.gguf"};
    write_synthetic_gemma4_gguf(tmp.path);
    auto gguf = GgufFile::open(tmp.path);
    MemoryLedger ledger(13.5);
    {
        auto model_pool = RamResidentModelPool::load(gguf, ledger, /*scratch_bytes=*/0);
        CHECK(ledger.reserved_bytes(m1infer::core::LedgerCategory::Scratch) == 0);
        {
            m1infer::core::Gemma4RunnerOptions opts;
            opts.max_chunk_tokens = 64;
            Gemma4Runner runner(gguf, model_pool, opts, &ledger);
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

TEST_CASE("Gemma4Runner double-buffers decode command buffers across alternating slots") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4_dbuf.gguf"};
    write_synthetic_gemma4_gguf(tmp.path);
    auto gguf = GgufFile::open(tmp.path);
    MemoryLedger ledger(13.5);
    auto model_pool = RamResidentModelPool::load(gguf, ledger, /*scratch_bytes=*/0);
    m1infer::core::Gemma4RunnerOptions opts;
    opts.max_chunk_tokens = 64;
    Gemma4Runner runner(gguf, model_pool, opts, &ledger);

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

TEST_CASE("Fix Pass D: Gemma4 exact-match PrefixStore restore (res.prompt_n == 0) restores SystemBoundary < N and never falls back to m_prev.cache_n == 0") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4_fix_d.gguf"};
    write_synthetic_gemma4_gguf(tmp.path);

    const auto store_dir =
        std::filesystem::temp_directory_path() / "m1infer_test_prefix_store_gemma4_fix_d";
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
        m1infer::core::Gemma4RunnerOptions opts;
        opts.max_chunk_tokens = 64;
        Gemma4Runner runner(gguf, model_pool, opts);

        constexpr std::uint32_t S = 560;
        constexpr std::uint32_t N = 592;
        std::vector<std::int32_t> tokens(N);
        for (std::uint32_t i = 0; i < N; ++i) {
            tokens[i] = static_cast<std::int32_t>((i * 11 + 5) % 256);
        }

        auto cold_st = runner.create_prefix_state(1024, KvQuantType::F16);
        const auto cold_logits = runner.eval_logits_f32(tokens, cold_st);
        const std::uint64_t fp = m1infer::core::PrefixStore::compute_model_fingerprint(tmp.path);

        {
            m1infer::core::PrefixStore store(
                m1infer::core::PrefixStoreConfig{.store_dir = store_dir,
                                                 .min_async_write_tokens = 512});
            Gemma4PrefixPool pool1(runner.config(), ledger, 8, 0, KvQuantType::F16);
            pool1.attach_prefix_store(&store, fp);
            auto st1 = pool1.create_active_state(1024);

            m1infer::core::WarmPrefillOptions w1;
            w1.branch_id = 1;
            w1.system_prefix_len = S;
            (void)runner.eval_logits_f32_warm(tokens, pool1, st1, w1);
            store.drain_async_writes();
            pool1.release();
        }

        {
            m1infer::core::PrefixStore store2(
                m1infer::core::PrefixStoreConfig{.store_dir = store_dir});
            Gemma4PrefixPool pool2(runner.config(), ledger, 8, 0, KvQuantType::F16);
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
            const auto m_prev =
                pool2.cache().lookup(std::span<const std::int32_t>(tokens.data(), tokens.size() - 1));
            CHECK(m_prev.cache_n >= S);
            CHECK(cosine_similarity(cold_logits, warm_logits) >= 0.9999);
            CHECK(argmax_of(cold_logits) == argmax_of(warm_logits));
            pool2.release();
        }

        model_pool.unload();
    }
    CHECK(ledger.reserved_bytes() == 0);
}

// #108: a prompt must not change answer because the prefill runner split it
// differently. Gemma-4 is the dense family where chunked prefill and
// token-by-token execution diverged (0.9846 on the 12B model); the small-M
// GEMV/scalar-attention path and the large-M GEMM/tiled-attention path used
// to pick different arithmetic, so chunk=1 and chunk=2048 disagreed. The
// short sliding window case also crosses window boundaries inside a chunk.
TEST_CASE("Gemma4 chunk invariance: chunk=1 and chunk=2048 logits agree") {
    for (const std::uint32_t sliding_window : {1024u, 8u}) {
        TempFile tmp{std::filesystem::temp_directory_path() /
                     ("m1infer_synth_gemma4_chunkinv_" + std::to_string(sliding_window) + ".gguf")};
        write_synthetic_gemma4_gguf(tmp.path, sliding_window);
        auto gguf = GgufFile::open(tmp.path);
        MemoryLedger ledger(13.5);
        auto pool = RamResidentModelPool::load(gguf, ledger);

        m1infer::core::Gemma4RunnerOptions opts;
        opts.max_chunk_tokens = 2048;
        Gemma4Runner runner(gguf, pool, opts);

        // Longer than 8 tokens so the large-M kernels are genuinely exercised.
        std::vector<std::int32_t> prompt(48);
        for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = (i * 7 + 3) % 256;

        auto run = [&](std::uint32_t chunk) {
            runner.prefill_runner().set_max_chunk_tokens(chunk);
            auto st = runner.create_prefix_state(1024, KvQuantType::F16);
            return runner.eval_logits_f32(prompt, st);
        };
        const auto logits_chunk1 = run(1);
        const auto logits_chunk2048 = run(2048);
        m1infer::test::check_logits_chunk_invariant(
            logits_chunk1, logits_chunk2048,
            sliding_window == 8u ? "Gemma4 dense (window=8)" : "Gemma4 dense");
        pool.unload();
        CHECK(ledger.reserved_bytes() == 0);
    }
}

// #110: the real Gemma-4-12b parity run is a cold Q8_0 prefill of a prompt
// longer than the sliding window, at 16 Q heads / 8 SWA KV / 1 global KV and
// head dims 256 (SWA) / 512 (global). Chunk invariance must hold there too:
// the residual against the oracle cannot be blamed on chunking if m1infer
// agrees with itself between a 1-token and a whole-prompt chunk.
TEST_CASE("Gemma4 real-geometry chunk invariance: Q8_0 and F16 KV across the SWA window") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4_realgeom.gguf"};
    SynthGemma4Geom geom;
    geom.d_model = 1024;
    geom.d_ff = 2048;
    geom.n_q = 16;
    geom.d_head_swa = 256;
    geom.d_head_global = 512;
    geom.kv_swa = 8;
    geom.kv_global = 1;
    write_synthetic_gemma4_gguf(tmp.path, /*sliding_window=*/128, geom);

    auto gguf = GgufFile::open(tmp.path);
    MemoryLedger ledger(13.5);
    auto pool = RamResidentModelPool::load(gguf, ledger);
    m1infer::core::Gemma4RunnerOptions opts;
    opts.max_chunk_tokens = 2048;
    Gemma4Runner runner(gguf, pool, opts);

    // 200 tokens: longer than the 128-token window and more than one KV page.
    std::vector<std::int32_t> prompt(200);
    for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = (i * 7 + 3) % 256;

    for (const auto kv_type : {KvQuantType::F16, KvQuantType::Q8_0}) {
        auto run = [&](std::uint32_t chunk) {
            runner.prefill_runner().set_max_chunk_tokens(chunk);
            auto st = runner.create_prefix_state(1024, kv_type);
            return runner.eval_logits_f32(prompt, st);
        };
        const auto logits_chunk1 = run(1);
        const auto logits_chunk2048 = run(2048);
        m1infer::test::check_logits_chunk_invariant(
            logits_chunk1, logits_chunk2048,
            kv_type == KvQuantType::F16 ? "Gemma4 real geometry F16 KV"
                                        : "Gemma4 real geometry Q8_0 KV");
    }
    pool.unload();
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Gemma4Runner multi-submission prefill equivalence and mid-chunk abort (#335)") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4_cb_split.gguf"};
    write_synthetic_gemma4_gguf(tmp.path, /*sliding_window=*/128);

    auto gguf = GgufFile::open(tmp.path);
    MemoryLedger ledger(13.5);
    {
        auto pool = RamResidentModelPool::load(gguf, ledger);
        std::vector<std::int32_t> prompt(64);
        for (std::size_t i = 0; i < prompt.size(); ++i) {
            prompt[i] = static_cast<std::int32_t>((i * 7 + 3) % 256);
        }

        m1infer::core::Gemma4RunnerOptions single_opts;
        single_opts.prefill_cmd_buf_budget_ms = 0.0;
        single_opts.prefill_max_layers_per_cmd = 0;
        Gemma4Runner single_runner(gguf, pool, single_opts);

        m1infer::core::Gemma4RunnerOptions split_opts;
        split_opts.prefill_max_layers_per_cmd = 1;
        Gemma4Runner split_runner(gguf, pool, split_opts);

        auto st_single = single_runner.create_prefix_state(512, KvQuantType::F16);
        auto st_split = split_runner.create_prefix_state(512, KvQuantType::F16);
        const auto single_stats = single_runner.prefill(prompt, st_single, 0);
        const auto split_stats = split_runner.prefill(prompt, st_split, 0);
        CHECK_FALSE(single_stats.aborted);
        CHECK_FALSE(split_stats.aborted);
        CHECK(single_stats.command_buffers_submitted == 1);
        CHECK(split_stats.command_buffers_submitted == split_runner.config().n_layers);

        auto st_ls = single_runner.create_prefix_state(512, KvQuantType::F16);
        auto st_lm = split_runner.create_prefix_state(512, KvQuantType::F16);
        const auto logits_single = single_runner.eval_logits_f32(prompt, st_ls, 0);
        const auto logits_split = split_runner.eval_logits_f32(prompt, st_lm, 0);
        m1infer::test::check_logits_chunk_invariant(
            logits_single, logits_split, "Gemma4 multi-CB vs single-CB");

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

        // Warm mid-chunk abort on Gemma4 preserves AbortBoundary at clean `pos`
        // (>= abort_checkpoint_min_new_tokens = 1024) without corrupting active
        // KV pages from the aborted chunk.
        Gemma4PrefixPool prefix_pool(
            split_runner.config(), ledger, /*max_pool_pages=*/16, /*max_ram_bytes=*/0,
            KvQuantType::F16);
        auto st_warm = prefix_pool.create_active_state(1536);
        std::vector<std::int32_t> long_prompt(1200);
        for (std::size_t i = 0; i < long_prompt.size(); ++i) {
            long_prompt[i] = static_cast<std::int32_t>((i * 7 + 3) % 256);
        }
        int warm_polls = 0;
        m1infer::core::WarmPrefillOptions wopts;
        wopts.branch_id = 1;
        wopts.system_prefix_len = 1024;
        // n_layers == 6: 1 poll before chunk 1 + 5 intra-chunk polls in chunk 1
        // + 1 poll before chunk 2 + 2 intra-chunk polls -> aborts mid-chunk 2.
        const int target_poll = static_cast<int>(split_runner.config().n_layers) + 3;
        wopts.should_abort = [&]() { return ++warm_polls >= target_poll; };
        const auto wres = split_runner.prefill_warm(long_prompt, prefix_pool, st_warm, wopts);
        CHECK(wres.aborted);
        CHECK(wres.prompt_n == 1024);
        CHECK(st_warm.current_seq_len == 1024);
        const auto lookup = prefix_pool.cache().lookup(long_prompt);
        CHECK(lookup.cache_n == 1024);
        CHECK(lookup.lcp_tokens == 1024);

        // Retry completes cleanly and matches cold logits.
        auto st_cold = single_runner.create_prefix_state(1536, KvQuantType::F16);
        const auto cold_logits = single_runner.eval_logits_f32(long_prompt, st_cold, 0);
        m1infer::core::WarmPrefillOptions wretry;
        wretry.branch_id = 1;
        wretry.system_prefix_len = 1024;
        m1infer::core::WarmPrefillResult rres;
        const auto retry_logits =
            split_runner.eval_logits_f32_warm(long_prompt, prefix_pool, st_warm, wretry, &rres);
        CHECK_FALSE(rres.aborted);
        CHECK(rres.cache_n == 1024);
        m1infer::test::check_logits_chunk_invariant(
            cold_logits, retry_logits, "Gemma4 retry after mid-chunk abort");

        prefix_pool.release();
        pool.unload();
    }
    CHECK(ledger.reserved_bytes() == 0);
}
