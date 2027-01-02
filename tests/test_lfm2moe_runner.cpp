#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/expert_streamed_loader.hpp>
#include <m1infer/core/lfm2moe_runner.hpp>
#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/weights/gguf.hpp>
#include <m1infer/weights/weight_pack.hpp>

#include <algorithm>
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

// IEEE-754 float -> binary16 (round-to-nearest-even) for deterministic test blocks.
std::uint16_t f32_to_f16(float x) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    const std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    const std::uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) return static_cast<std::uint16_t>(sign);
    if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00u);
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | (mant >> 13));
}

struct XorShift32 {
    std::uint32_t s = 0x12345678u;
    std::uint32_t next() {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    }
    float next_f32(float lo, float hi) {
        const float u = static_cast<float>(next() & 0xFFFFFFu) / static_cast<float>(0x1000000u);
        return lo + u * (hi - lo);
    }
};

std::vector<std::uint8_t> make_f32_bytes(std::size_t n, float val) {
    std::vector<float> v(n, val);
    std::vector<std::uint8_t> out(n * sizeof(float));
    std::memcpy(out.data(), v.data(), out.size());
    return out;
}

std::vector<std::uint8_t> make_f32_rand(std::size_t n, XorShift32& rng, float lo, float hi) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = rng.next_f32(lo, hi);
    std::vector<std::uint8_t> out(n * sizeof(float));
    std::memcpy(out.data(), v.data(), out.size());
    return out;
}

std::vector<std::uint8_t> make_q4_0_bytes(std::size_t n_elems, XorShift32& rng, float scale) {
    const std::size_t n_blocks = n_elems / 32u;
    std::vector<std::uint8_t> out(n_blocks * 18u);
    const std::uint16_t d = f32_to_f16(scale);
    for (std::size_t b = 0; b < n_blocks; ++b) {
        std::uint8_t* blk = out.data() + b * 18u;
        std::memcpy(blk, &d, sizeof(d));
        for (std::size_t i = 0; i < 16u; ++i) {
            const std::uint8_t lo = static_cast<std::uint8_t>(rng.next() & 0x0Fu);
            const std::uint8_t hi = static_cast<std::uint8_t>(rng.next() & 0x0Fu);
            blk[2u + i] = static_cast<std::uint8_t>(lo | (hi << 4));
        }
    }
    return out;
}

std::vector<std::uint8_t> make_q6_k_bytes(std::size_t n_elems, XorShift32& rng, float scale) {
    const std::size_t n_blocks = n_elems / 256u;
    std::vector<std::uint8_t> out(n_blocks * 210u);
    const std::uint16_t d = f32_to_f16(scale);
    for (std::size_t b = 0; b < n_blocks; ++b) {
        std::uint8_t* blk = out.data() + b * 210u;
        for (std::size_t i = 0; i < 128u; ++i) blk[i] = static_cast<std::uint8_t>(rng.next() & 0xFFu);
        for (std::size_t i = 0; i < 64u; ++i) blk[128u + i] = static_cast<std::uint8_t>(rng.next() & 0xFFu);
        for (std::size_t i = 0; i < 16u; ++i) blk[192u + i] = static_cast<std::uint8_t>(1);
        std::memcpy(blk + 208u, &d, sizeof(d));
    }
    return out;
}

class GgufBuilder {
public:
    void write_u32(std::uint32_t v) { append(&v, sizeof(v)); }
    void write_i32(std::int32_t v) { append(&v, sizeof(v)); }
    void write_u64(std::uint64_t v) { append(&v, sizeof(v)); }
    void write_f32(float v) { append(&v, sizeof(v)); }
    void write_str(std::string_view s) {
        write_u64(s.size());
        append(s.data(), s.size());
    }
    void write_header(std::uint32_t version, std::uint64_t tensor_count, std::uint64_t kv_count) {
        append("GGUF", 4);
        write_u32(version);
        write_u64(tensor_count);
        write_u64(kv_count);
    }
    void write_kv_string(std::string_view k, std::string_view v) {
        write_str(k);
        write_u32(static_cast<std::uint32_t>(GgufKvType::String));
        write_str(v);
    }
    void write_kv_u32(std::string_view k, std::uint32_t v) {
        write_str(k);
        write_u32(static_cast<std::uint32_t>(GgufKvType::Uint32));
        write_u32(v);
    }
    void write_kv_f32(std::string_view k, float v) {
        write_str(k);
        write_u32(static_cast<std::uint32_t>(GgufKvType::Float32));
        write_f32(v);
    }
    void write_kv_i32_array(std::string_view k, const std::vector<std::int32_t>& vals) {
        write_str(k);
        write_u32(static_cast<std::uint32_t>(GgufKvType::Array));
        write_u32(static_cast<std::uint32_t>(GgufKvType::Int32));
        write_u64(vals.size());
        for (auto v : vals) write_i32(v);
    }
    void add_tensor(std::string name, std::vector<std::uint64_t> dims, GgmlType type,
                    std::vector<std::uint8_t> bytes) {
        while (data_.size() % 32u != 0u) data_.push_back(0);
        Tensor t{std::move(name), std::move(dims), type, data_.size()};
        data_.insert(data_.end(), bytes.begin(), bytes.end());
        tensors_.push_back(std::move(t));
    }
    std::vector<std::uint8_t> finish() {
        GgufBuilder hdr;
        hdr.write_header(3, tensors_.size(), kvs_.size());
        hdr.buf.insert(hdr.buf.end(), kvs_.begin(), kvs_.end());
        for (const auto& t : tensors_) {
            hdr.write_str(t.name);
            hdr.write_u32(static_cast<std::uint32_t>(t.dims.size()));
            for (auto d : t.dims) hdr.write_u64(d);
            hdr.write_u32(static_cast<std::uint32_t>(t.type));
            hdr.write_u64(t.offset);
        }
        while (hdr.buf.size() % 32u != 0u) hdr.buf.push_back(0);
        hdr.buf.insert(hdr.buf.end(), data_.begin(), data_.end());
        return hdr.buf;
    }

    struct Tensor {
        std::string name;
        std::vector<std::uint64_t> dims;
        GgmlType type;
        std::uint64_t offset;
    };

    std::vector<std::uint8_t> kvs_;
    std::vector<std::uint8_t> data_;
    std::vector<Tensor> tensors_;
    std::vector<std::uint8_t> buf;

    void append(const void* p, std::size_t n) {
        const auto* b = static_cast<const std::uint8_t*>(p);
        buf.insert(buf.end(), b, b + n);
    }
};

struct TempFile {
    std::filesystem::path path;
    TempFile(std::string_view name, const std::vector<std::uint8_t>& bytes)
        : path(std::filesystem::temp_directory_path() / name) {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    ~TempFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

// Tiny synthetic LFM2.5-shaped hybrid MoE GGUF matching the real model's exact
// quant mix (Q6_K tied embedding, F32 norms/conv/router/bias, Q4_0 projections & experts):
//   4 layers: [conv+dense, conv+dense, GQA+MoE, conv+MoE]
std::vector<std::uint8_t> build_synthetic_lfm2moe_gguf() {
    constexpr std::uint32_t n_layers = 4;
    constexpr std::uint32_t H = 256;
    constexpr std::uint32_t d_ff = 256;
    constexpr std::uint32_t n_q_heads = 4;
    constexpr std::uint32_t d_head = 64;
    constexpr std::uint32_t n_kv_heads = 2;
    constexpr std::uint32_t l_cache = 3;
    constexpr std::uint32_t n_experts = 4;
    constexpr std::uint32_t top_k = 2;
    constexpr std::uint32_t expert_ff = 64;
    constexpr std::uint32_t vocab_size = 64;
    constexpr std::uint32_t leading_dense = 2;

    XorShift32 rng;
    GgufBuilder g;
    auto push_kv = [&](auto fn) {
        GgufBuilder tmp;
        fn(tmp);
        g.kvs_.insert(g.kvs_.end(), tmp.buf.begin(), tmp.buf.end());
    };

    std::size_t kv_count = 0;
    auto kv_str = [&](std::string_view k, std::string_view v) {
        ++kv_count;
        push_kv([&](GgufBuilder& b) { b.write_kv_string(k, v); });
    };
    auto kv_u32 = [&](std::string_view k, std::uint32_t v) {
        ++kv_count;
        push_kv([&](GgufBuilder& b) { b.write_kv_u32(k, v); });
    };
    auto kv_f32 = [&](std::string_view k, float v) {
        ++kv_count;
        push_kv([&](GgufBuilder& b) { b.write_kv_f32(k, v); });
    };
    auto kv_i32_arr = [&](std::string_view k, const std::vector<std::int32_t>& v) {
        ++kv_count;
        push_kv([&](GgufBuilder& b) { b.write_kv_i32_array(k, v); });
    };

    kv_str("general.architecture", "lfm2moe");
    kv_u32("lfm2moe.block_count", n_layers);
    kv_u32("lfm2moe.context_length", 1024);
    kv_u32("lfm2moe.embedding_length", H);
    kv_u32("lfm2moe.feed_forward_length", d_ff);
    kv_u32("lfm2moe.attention.head_count", n_q_heads);
    kv_i32_arr("lfm2moe.attention.head_count_kv", {0, 0, static_cast<std::int32_t>(n_kv_heads), 0});
    kv_f32("lfm2moe.rope.freq_base", 10000000.0f);
    kv_f32("lfm2moe.attention.layer_norm_rms_epsilon", 1e-5f);
    kv_u32("lfm2moe.expert_count", n_experts);
    kv_u32("lfm2moe.expert_used_count", top_k);
    kv_u32("lfm2moe.expert_feed_forward_length", expert_ff);
    kv_u32("lfm2moe.leading_dense_block_count", leading_dense);
    kv_u32("lfm2moe.expert_gating_func", 2);
    kv_u32("lfm2moe.vocab_size", vocab_size);
    kv_u32("lfm2moe.shortconv.l_cache", l_cache);

    // Tied embedding (Q6_K) + final norm (F32).
    g.add_tensor("token_embd.weight", {H, vocab_size}, GgmlType::Q6_K,
                 make_q6_k_bytes(H * vocab_size, rng, 0.005f));
    g.add_tensor("token_embd_norm.weight", {H}, GgmlType::F32, make_f32_bytes(H, 1.0f));

    for (std::uint32_t l = 0; l < n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        g.add_tensor(p + "attn_norm.weight", {H}, GgmlType::F32, make_f32_bytes(H, 1.0f));
        g.add_tensor(p + "ffn_norm.weight", {H}, GgmlType::F32, make_f32_bytes(H, 1.0f));

        if (l == 2) {
            g.add_tensor(p + "attn_q.weight", {H, n_q_heads * d_head}, GgmlType::Q4_0,
                         make_q4_0_bytes(H * n_q_heads * d_head, rng, 0.01f));
            g.add_tensor(p + "attn_k.weight", {H, n_kv_heads * d_head}, GgmlType::Q4_0,
                         make_q4_0_bytes(H * n_kv_heads * d_head, rng, 0.01f));
            g.add_tensor(p + "attn_v.weight", {H, n_kv_heads * d_head}, GgmlType::Q4_0,
                         make_q4_0_bytes(H * n_kv_heads * d_head, rng, 0.01f));
            g.add_tensor(p + "attn_q_norm.weight", {d_head}, GgmlType::F32,
                         make_f32_bytes(d_head, 1.0f));
            g.add_tensor(p + "attn_k_norm.weight", {d_head}, GgmlType::F32,
                         make_f32_bytes(d_head, 1.0f));
            g.add_tensor(p + "attn_output.weight", {n_q_heads * d_head, H}, GgmlType::Q4_0,
                         make_q4_0_bytes(n_q_heads * d_head * H, rng, 0.01f));
        } else {
            g.add_tensor(p + "shortconv.conv.weight", {l_cache, H}, GgmlType::F32,
                         make_f32_rand(l_cache * H, rng, -0.1f, 0.1f));
            g.add_tensor(p + "shortconv.in_proj.weight", {H, 3 * H}, GgmlType::Q4_0,
                         make_q4_0_bytes(H * 3 * H, rng, 0.01f));
            g.add_tensor(p + "shortconv.out_proj.weight", {H, H}, GgmlType::Q4_0,
                         make_q4_0_bytes(H * H, rng, 0.01f));
        }

        if (l < leading_dense) {
            g.add_tensor(p + "ffn_gate.weight", {H, d_ff}, GgmlType::Q4_0,
                         make_q4_0_bytes(H * d_ff, rng, 0.01f));
            g.add_tensor(p + "ffn_up.weight", {H, d_ff}, GgmlType::Q4_0,
                         make_q4_0_bytes(H * d_ff, rng, 0.01f));
            g.add_tensor(p + "ffn_down.weight", {d_ff, H}, GgmlType::Q4_0,
                         make_q4_0_bytes(d_ff * H, rng, 0.01f));
        } else {
            g.add_tensor(p + "ffn_gate_inp.weight", {H, n_experts}, GgmlType::F32,
                         make_f32_rand(H * n_experts, rng, -0.05f, 0.05f));
            g.add_tensor(p + "exp_probs_b.bias", {n_experts}, GgmlType::F32,
                         make_f32_rand(n_experts, rng, -0.2f, 0.2f));
            g.add_tensor(p + "ffn_gate_exps.weight", {H, expert_ff, n_experts}, GgmlType::Q4_0,
                         make_q4_0_bytes(H * expert_ff * n_experts, rng, 0.01f));
            g.add_tensor(p + "ffn_up_exps.weight", {H, expert_ff, n_experts}, GgmlType::Q4_0,
                         make_q4_0_bytes(H * expert_ff * n_experts, rng, 0.01f));
            g.add_tensor(p + "ffn_down_exps.weight", {expert_ff, H, n_experts}, GgmlType::Q4_0,
                         make_q4_0_bytes(expert_ff * H * n_experts, rng, 0.01f));
        }
    }

    GgufBuilder hdr;
    hdr.write_header(3, g.tensors_.size(), kv_count);
    hdr.buf.insert(hdr.buf.end(), g.kvs_.begin(), g.kvs_.end());
    for (const auto& t : g.tensors_) {
        hdr.write_str(t.name);
        hdr.write_u32(static_cast<std::uint32_t>(t.dims.size()));
        for (auto d : t.dims) hdr.write_u64(d);
        hdr.write_u32(static_cast<std::uint32_t>(t.type));
        hdr.write_u64(t.offset);
    }
    while (hdr.buf.size() % 32u != 0u) hdr.buf.push_back(0);
    hdr.buf.insert(hdr.buf.end(), g.data_.begin(), g.data_.end());
    return hdr.buf;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    float d = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        d = std::max(d, std::fabs(a[i] - b[i]));
    }
    return d;
}

} // namespace

TEST_CASE("Lfm2MoeRunner parses config, runs prefill/decode parity, checkpoint restore, and leaks 0 ledger bytes") {
    TempFile tmp("m1infer_synthetic_lfm2moe.gguf", build_synthetic_lfm2moe_gguf());
    WeightPack pack = WeightPack::open(tmp.path);
    const Lfm2MoeConfig cfg = Lfm2MoeConfig::from_weight_pack(pack);

    CHECK(cfg.architecture == "lfm2moe");
    CHECK(cfg.n_layers == 4);
    CHECK(cfg.num_full_attention_layers() == 1);
    CHECK(cfg.num_shortconv_layers() == 3);
    CHECK(cfg.conv_state_bytes_per_layer() == (cfg.conv_l_cache - 1u) * cfg.d_model * sizeof(float));
    CHECK(cfg.total_conv_state_bytes() == 3u * 2u * 256u * sizeof(float));

    MemoryLedger ledger(2.0); // 2 GiB cap for synthetic model
    {
        ExpertStreamedLoadOptions lopts;
        lopts.scratch_bytes = 64ULL << 20;
        lopts.prefix_state_cap_bytes = 64ULL << 20;
        ExpertStreamedModelPool pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
        Lfm2MoeRunnerOptions ropts;
        ropts.max_chunk_tokens = 8;
        Lfm2MoeRunner runner(pool, cfg, &ledger, ropts);

        const std::vector<std::int32_t> prompt = {1, 5, 9, 13, 17, 21};

        // 1. Full prefill vs chunked prefill (split at 3 + 3 tokens) parity.
        auto state_full = runner.create_prefix_state(256);
        const auto logits_full = runner.eval_logits_f32(prompt, state_full, 0);
        REQUIRE(logits_full.size() == cfg.vocab_size);
        for (float v : logits_full) CHECK(std::isfinite(v));

        auto state_chunk = runner.create_prefix_state(256);
        const auto pstats =
            runner.prefill(std::span<const std::int32_t>(prompt.data(), 3), state_chunk, 0);
        // Batched CB count: exactly (n_moe_layers + 1) = 3 CBs on 4-layer (2 dense + 2 MoE).
        CHECK(pstats.command_buffers_submitted ==
              (cfg.n_layers - cfg.leading_dense_block_count) + 1u);
        const auto logits_chunk =
            runner.eval_logits_f32(std::span<const std::int32_t>(prompt.data() + 3, 3),
                                   state_chunk, 3);
        CHECK(max_abs_diff(logits_full, logits_chunk) < 0.05f);

        // 2. PrefixCheckpoint save/restore exact match for short-conv state + KV pages.
        Lfm2MoePrefixPool prefix_pool(cfg, ledger, 4);
        auto state_a = prefix_pool.create_active_state(256);
        runner.prefill(std::span<const std::int32_t>(prompt.data(), 4), state_a, 0);
        const auto cp = prefix_pool.capture_checkpoint(state_a, CheckpointKind::TurnTip, 4, 1);
        const auto tail_a =
            runner.eval_logits_f32(std::span<const std::int32_t>(prompt.data() + 4, 2), state_a, 4);

        auto state_b = prefix_pool.create_active_state(256);
        prefix_pool.restore_checkpoint(state_b, cp);
        state_b.current_seq_len = 4;
        const auto tail_b =
            runner.eval_logits_f32(std::span<const std::int32_t>(prompt.data() + 4, 2), state_b, 4);
        CHECK(max_abs_diff(tail_a, tail_b) == doctest::Approx(0.0f).epsilon(1e-4f));

        // 3. Single-token decode step returns valid sorted top-k candidates.
        const auto cands = runner.decode_step(25, 6, state_a, 8);
        REQUIRE(cands.size() == 8);
        CHECK(std::isfinite(cands[0].logit));
        for (std::size_t i = 1; i < cands.size(); ++i) {
            CHECK(cands[i - 1].logit >= cands[i].logit);
        }

        // Snapshot invariants & non-zero ledger accounting while live.
        const auto snap = runner.snapshot();
        CHECK(snap.scratch_bytes > 0);
        CHECK(snap.invariants_ok());

        prefix_pool.release();
        pool.unload();
    }

    // 4. Zero leaked MemoryLedger bytes after teardown.
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Lfm2MoeRunner accounts unpooled KV/conv state and pooled conv state in MemoryLedger") {
    TempFile tmp("m1infer_synthetic_lfm2moe_ledger.gguf", build_synthetic_lfm2moe_gguf());
    WeightPack pack = WeightPack::open(tmp.path);
    const Lfm2MoeConfig cfg = Lfm2MoeConfig::from_weight_pack(pack);

    MemoryLedger ledger(2.0);
    {
        ExpertStreamedLoadOptions lopts;
        lopts.scratch_bytes = 64ULL << 20;
        lopts.prefix_state_cap_bytes = 64ULL << 20;
        ExpertStreamedModelPool pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
        Lfm2MoeRunnerOptions ropts;
        ropts.max_chunk_tokens = 8;
        Lfm2MoeRunner runner(pool, cfg, &ledger, ropts);

        const std::uint64_t baseline_prefix = ledger.reserved_bytes(LedgerCategory::PrefixState);
        const std::uint64_t baseline_total = ledger.reserved_bytes();

        // Unpooled state: reserves page_table + k_pages/v_pages + conv_states.
        {
            auto st = runner.create_prefix_state(256);
            const std::uint64_t live_prefix = ledger.reserved_bytes(LedgerCategory::PrefixState);
            CHECK(live_prefix > baseline_prefix);
            CHECK(st.ledger_lease.reserved_bytes == (live_prefix - baseline_prefix));
            CHECK(st.ledger_lease.reserved_bytes >= st.allocated_bytes());
        }
        CHECK(ledger.reserved_bytes(LedgerCategory::PrefixState) == baseline_prefix);
        CHECK(ledger.reserved_bytes() == baseline_total);

        // Pooled state: pool reserves KV pages; bind_active_state reserves page_table + conv_states.
        Lfm2MoePrefixPool prefix_pool(cfg, ledger, 4);
        const std::uint64_t pool_prefix = ledger.reserved_bytes(LedgerCategory::PrefixState);
        CHECK(pool_prefix > baseline_prefix);
        {
            auto st_a = prefix_pool.create_active_state(256);
            const std::uint64_t with_a = ledger.reserved_bytes(LedgerCategory::PrefixState);
            CHECK(with_a > pool_prefix);
            CHECK(st_a.ledger_lease.reserved_bytes == (with_a - pool_prefix));
            CHECK(st_a.ledger_lease.reserved_bytes >= st_a.allocated_bytes());

            // Move-assign preserves single accounting with no double-release or leak.
            ActivePrefixState st_moved = std::move(st_a);
            CHECK(ledger.reserved_bytes(LedgerCategory::PrefixState) == with_a);
            (void)st_moved;
        }
        CHECK(ledger.reserved_bytes(LedgerCategory::PrefixState) == pool_prefix);

        prefix_pool.release();
        CHECK(ledger.reserved_bytes(LedgerCategory::PrefixState) == baseline_prefix);
        pool.unload();
    }
    CHECK(ledger.reserved_bytes() == 0);
}
