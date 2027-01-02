// On-demand live budget-gate harness for Qwen4-35B-A3B's embedded nextn MTP Head
// (Ticket #240, Spec #237). NOT registered with ctest: it needs the 30+ GiB
// two-shard GGUF on disk.
//
//   verify_live_qwen4exp_nextn_budget <model.gguf>
//
// Environment overrides:
//   Q4EXP_NEXTN_STEPS=N     greedy decode steps per prompt (default 32)
//   Q4EXP_NEXTN_VERIFY=N    batched verify calls per M in {1,2,3} (default 12)
//   Q4EXP_NEXTN_FORMULA=I   force formula index 0..11 instead of auto-selecting

#include <m1infer/core/expert_streamed_loader.hpp>
#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/ple_table_cache.hpp>
#include <m1infer/core/qwen35_tokenizer.hpp>
#include <m1infer/core/qwen4exp_metal_runner.hpp>
#include <m1infer/core/qwen4exp_nextn.hpp>
#include <m1infer/core/qwen4exp_runner.hpp>
#include <m1infer/weights/ple_table.hpp>
#include <m1infer/weights/weight_pack.hpp>

#include <mach/mach.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

std::int32_t argmax(const std::vector<float>& v) {
    std::int32_t best = 0;
    for (std::size_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[best]) best = static_cast<std::int32_t>(i);
    }
    return best;
}

std::size_t rank_of(const std::vector<float>& v, std::int32_t target) {
    const float tv = v[static_cast<std::size_t>(target)];
    std::size_t r = 1;
    for (float x : v) {
        if (x > tv) ++r;
    }
    return r;
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double va = a[i];
        const double vb = b[i];
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::abs(a[i] - b[i]));
    }
    return mx;
}

double median_of(std::vector<double> vals) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const std::size_t n = vals.size();
    return (n & 1u) ? vals[n / 2] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

double mean_of(const std::vector<double>& vals) {
    if (vals.empty()) return 0.0;
    return std::accumulate(vals.begin(), vals.end(), 0.0) / static_cast<double>(vals.size());
}

int env_int(const char* name, int def) {
    const char* s = std::getenv(name);
    if (!s || !*s) return def;
    const int v = std::atoi(s);
    return v > 0 ? v : def;
}

double phys_footprint_mib() {
    task_vm_info_data_t vm_info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm_info),
                  &count) != KERN_SUCCESS) {
        return -1.0;
    }
    return static_cast<double>(vm_info.phys_footprint) / (1024.0 * 1024.0);
}

double swap_used_mib() {
    xsw_usage swap{};
    std::size_t len = sizeof(swap);
    if (sysctlbyname("vm.swapusage", &swap, &len, nullptr, 0) != 0) {
        return -1.0;
    }
    return static_cast<double>(swap.xsu_used) / (1024.0 * 1024.0);
}

struct PromptSpec {
    const char* label;
    const char* text;
};

struct CacheDelta {
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t insertions = 0;
    std::uint64_t evictions = 0;

    static CacheDelta diff(const m1infer::core::ExpertCache::Stats& a,
                           const m1infer::core::ExpertCache::Stats& b) {
        return {b.hits - a.hits, b.misses - a.misses,
                b.inserts - a.inserts, b.evictions - a.evictions};
    }

    double hit_rate() const {
        const auto tot = hits + misses;
        return tot ? static_cast<double>(hits) / static_cast<double>(tot) : 0.0;
    }
};

struct AcceptanceResult {
    std::string label;
    std::uint32_t prompt_tokens = 0;
    double nextn_prefill_ms = 0.0;
    std::uint32_t pairs_k1 = 0;
    std::uint32_t hits_k1 = 0;
    std::uint32_t pairs_k2 = 0;
    std::uint32_t hits_k2_both = 0;
    std::uint32_t hits_k2_first = 0;
    std::vector<double> draft_body_ms;
    std::vector<double> draft_lm_head_ms;
    std::vector<double> draft_total_ms;
    std::vector<double> target_decode_ms;
    std::vector<std::int32_t> generated;
};

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: " << argv[0] << " <model.gguf>\n";
        return 2;
    }
    const std::string model_path = argv[1];
    const int n_steps = env_int("Q4EXP_NEXTN_STEPS", 32);
    const int n_verify = env_int("Q4EXP_NEXTN_VERIFY", 12);
    const char* force_formula = std::getenv("Q4EXP_NEXTN_FORMULA");

    double loadavg[3] = {0, 0, 0};
    getloadavg(loadavg, 3);
    const double swap_start = swap_used_mib();
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== Qwen4-35B-A3B nextn MTP Budget Harness (#240) ===\n";
    std::cout << "model: " << model_path << "\n";
    std::cout << "loadavg_start: " << loadavg[0] << " " << loadavg[1] << " " << loadavg[2]
              << " swap_used_mib=" << swap_start
              << " phys_footprint_mib=" << phys_footprint_mib() << "\n";
    std::cout << "steps=" << n_steps << " verify_iters=" << n_verify << "\n";

    using namespace m1infer::core;
    // Leave ~1.0 GiB below 13.5 GiB ceiling for Qwen4ExpNextnHead's F32 dense blk.40 cache (~200 MiB).
    MemoryLedger ledger(12.5);

    auto pack = m1infer::weights::WeightPack::open(model_path);
    ExpertStreamedLoadOptions lopts;
    lopts.skip_dense_tensor = [](std::string_view name) {
        return name == "per_layer_token_embd.weight";
    };
    ExpertStreamedModelPool pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

    // Attach bounded PLE cache (same 128 MiB / 16 KiB slot policy as bench & serve).
    std::vector<std::uint8_t> ple_backing;
    std::unique_ptr<PleTableCache> ple_cache;
    {
        const auto geometry = m1infer::weights::ple_table_geometry(pack);
        if (geometry.valid()) {
            const auto layout = PleTableLayout::from_geometry(
                geometry,
                static_cast<std::uint32_t>(std::max<std::uint64_t>(
                    1, kPleSlotTargetBytes / geometry.row_bytes)));
            const std::uint64_t capacity = layout.capacity_bytes(kPleCacheBytes);
            ple_backing.assign(static_cast<std::size_t>(capacity), 0);
            ple_cache = std::make_unique<PleTableCache>(layout, ple_backing.data(), capacity, ledger);
        }
    }

    Qwen4ExpMetalRunnerOptions ropts;
    ropts.max_chunk_tokens = 32;
    ropts.kv_type = m1infer::metal::KvQuantType::Q8_0;
    Qwen4ExpMetalRunner runner(pool, &ledger, ropts);
    if (ple_cache) runner.attach_ple_cache(ple_cache.get());

    std::cout << "expert_cache_slots=" << pool.expert_cache().capacity_slots()
              << " staging_slots_per_side=" << pool.budget().staging_slots_per_side
              << " phys_after_load_mib=" << phys_footprint_mib() << "\n";

    const auto& weights = runner.weights();
    const auto& cfg = runner.config();
    const std::size_t H = static_cast<std::size_t>(cfg.hyper_connection_count) * cfg.d_model;

    auto tok_gguf = m1infer::weights::GgufFile::open(model_path);
    Qwen35Tokenizer tokenizer = Qwen35Tokenizer::from_gguf(tok_gguf);
    std::cout << "tokenizer loaded (vocab=" << cfg.vocab_size << ")\n";

    // Borrow output.weight directly from the pinned dense pool (avoids 418 MiB duplicate copy).
    const auto* out_view = pool.find_tensor("output.weight");
    const auto* ext_output_ptr =
        out_view != nullptr ? static_cast<const std::uint8_t*>(out_view->data) : nullptr;

    const auto t_load_nextn0 = Clock::now();
    Qwen4ExpNextnHead nextn(weights, Qwen4ExpNextnInputFormula::PerStream_EH_GroupedNorm,
                            ext_output_ptr);
    const double load_nextn_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - t_load_nextn0).count();
    std::cout << "nextn loaded: layer=" << nextn.layer_index()
              << " has_body=" << nextn.has_body()
              << " zero_copy_output_weight=" << (ext_output_ptr != nullptr ? 1 : 0)
              << " load_ms=" << load_nextn_ms
              << " phys_after_nextn_mib=" << phys_footprint_mib() << "\n";

    const PromptSpec prompts[] = {
        {"code",
         "Write a C++20 function that computes binary search on a sorted std::vector<int>:\n"
         "```cpp\n"
         "int binary_search(const std::vector<int>& a, int target) {\n"},
        {"agent",
         "You are a coding assistant. Read the error log, identify the root cause, "
         "and propose a minimal patch.\n"
         "Error: undefined reference to `m1infer::core::Qwen4ExpNextnHead::mix_head_cpu`\n"
         "Plan:\n1."},
    };

    // Phase 1: Confirm nextn input formula on real weights (with full prompt KV alignment)
    // and run real-weight numerical parity against the independent naive scalar CPU reference.
    Qwen4ExpNextnInputFormula best_formula = Qwen4ExpNextnInputFormula::PerStream_EH_GroupedNorm;
    {
        auto p_ids = tokenizer.encode(prompts[0].text, /*add_special=*/true);
        const std::uint32_t P = static_cast<std::uint32_t>(p_ids.size());
        auto st = runner.create_state(P + 64, m1infer::metal::KvQuantType::Q8_0);
        std::vector<float> p_streams;
        auto logits0 = runner.eval_logits_and_streams_f32(p_ids, st, 0, p_streams);
        const std::int32_t y0 = argmax(logits0);

        const std::int32_t one0[1] = {y0};
        auto logits1 = runner.eval_logits_f32(one0, st, P);
        const std::int32_t y1 = argmax(logits1);
        const std::vector<float> h_after_y0 = st.last_streams;

        const std::int32_t one1[1] = {y1};
        auto logits2 = runner.eval_logits_f32(one1, st, P + 1);
        const std::int32_t y2 = argmax(logits2);

        // Pre-read prompt embeddings for fast formula sweep.
        std::vector<std::vector<float>> p_emb(P);
        for (std::uint32_t t = 0; t < P; ++t) {
            p_emb[t] = weights.read_rows("token_embd.weight", static_cast<std::uint64_t>(p_ids[t]), 1);
        }
        const auto e_y0 = weights.read_rows("token_embd.weight", static_cast<std::uint64_t>(y0), 1);
        const auto e_y1 = weights.read_rows("token_embd.weight", static_cast<std::uint64_t>(y1), 1);

        std::cout << "\n--- Phase 1a: nextn input formula sweep (P=" << P
                  << ", target y0=" << y0 << ", y1=" << y1 << ", y2=" << y2 << ") ---\n";

        if (force_formula != nullptr && *force_formula != '\0') {
            best_formula = static_cast<Qwen4ExpNextnInputFormula>(std::atoi(force_formula));
            std::cout << "forced formula: " << qwen4exp_nextn_formula_name(best_formula) << "\n";
        } else {
            std::size_t best_rank_sum = static_cast<std::size_t>(-1);
            double best_logit_sum = -1e30;
            for (std::uint32_t f = 0; f < kQwen4ExpNextnFormulaCount; ++f) {
                auto formula = static_cast<Qwen4ExpNextnInputFormula>(f);
                nextn.set_formula(formula);
                auto nst = nextn.create_state(P + 8);
                // Prefill nextn KV cache over prompt positions 0 .. P-2.
                for (std::uint32_t t = 0; t + 1 < P; ++t) {
                    std::span<const float> ht(p_streams.data() + static_cast<std::size_t>(t) * H, H);
                    (void)nextn.forward_streams_cpu(ht, p_emb[t + 1], t, nst);
                }
                std::span<const float> h_last(p_streams.data() + static_cast<std::size_t>(P - 1) * H, H);
                const auto nlogits1 = nextn.forward_logits_cpu(h_last, e_y0, P - 1, nst);
                const std::int32_t pred1 = argmax(nlogits1);
                const std::size_t rk1 = rank_of(nlogits1, y1);
                const float lg1 = nlogits1[static_cast<std::size_t>(y1)];

                const auto nlogits2 = nextn.forward_logits_cpu(h_after_y0, e_y1, P, nst);
                const std::int32_t pred2 = argmax(nlogits2);
                const std::size_t rk2 = rank_of(nlogits2, y2);
                const float lg2 = nlogits2[static_cast<std::size_t>(y2)];

                std::cout << "  [" << std::setw(2) << f << "] " << std::setw(24) << std::left
                          << qwen4exp_nextn_formula_name(formula) << std::right
                          << " y1_pred=" << pred1 << " match1=" << (pred1 == y1 ? 1 : 0)
                          << " rk1=" << rk1 << " lg1=" << lg1
                          << " | y2_pred=" << pred2 << " match2=" << (pred2 == y2 ? 1 : 0)
                          << " rk2=" << rk2 << " lg2=" << lg2 << "\n";

                const std::size_t rsum = rk1 + rk2;
                const double lsum = static_cast<double>(lg1) + static_cast<double>(lg2);
                if (rsum < best_rank_sum || (rsum == best_rank_sum && lsum > best_logit_sum)) {
                    best_rank_sum = rsum;
                    best_logit_sum = lsum;
                    best_formula = formula;
                }
            }
            std::cout << "selected_formula: " << qwen4exp_nextn_formula_name(best_formula)
                      << " (rank_sum=" << best_rank_sum << ")\n";
        }
        nextn.set_formula(best_formula);

        // Phase 1b: Numerical parity of Qwen4ExpNextnHead (BLAS) against independent
        // naive scalar FP64 reference on real Qwen4-35B-A3B weights across 2 causal positions.
        std::cout << "\n--- Phase 1b: Real-weight numerical parity (BLAS vs naive scalar CPU ref) ---\n";
        auto st_fast = nextn.create_state(4);
        auto st_ref = nextn.create_state(4);
        bool parity_ok = true;
        for (std::uint32_t pos = 0; pos < 2; ++pos) {
            std::span<const float> h_in =
                (pos == 0)
                    ? std::span<const float>(p_streams.data() + static_cast<std::size_t>(P - 1) * H, H)
                    : std::span<const float>(h_after_y0);
            const auto& e_in = (pos == 0) ? e_y0 : e_y1;

            std::vector<float> fast_streams, fast_logits;
            const std::int32_t fast_top1 =
                nextn.predict_top1_cpu(h_in, e_in, pos, st_fast, &fast_streams, &fast_logits);

            std::vector<float> ref_streams;
            const auto ref_logits = reference_nextn_forward_logits(
                weights, h_in, e_in, pos, st_ref, best_formula, &ref_streams);
            const std::int32_t ref_top1 = argmax(ref_logits);

            const double s_cos = cosine_sim(fast_streams, ref_streams);
            const float s_diff = max_abs_diff(fast_streams, ref_streams);
            const double l_cos = cosine_sim(fast_logits, ref_logits);
            const float l_diff = max_abs_diff(fast_logits, ref_logits);
            const bool step_ok = (fast_top1 == ref_top1) && (l_cos >= 0.99999) && (l_diff < 1e-2f);
            parity_ok = parity_ok && step_ok;

            std::cout << "  pos=" << pos
                      << " fast_top1=" << fast_top1 << " ref_top1=" << ref_top1
                      << " match=" << (fast_top1 == ref_top1 ? 1 : 0)
                      << " streams_cos=" << std::setprecision(7) << s_cos
                      << " streams_max_diff=" << std::setprecision(6) << s_diff
                      << " logits_cos=" << std::setprecision(7) << l_cos
                      << " logits_max_diff=" << std::setprecision(6) << l_diff
                      << std::setprecision(4) << "\n";
        }
        std::cout << "real_weight_parity_gate: " << (parity_ok ? "PASS" : "FAIL") << "\n";
        if (!parity_ok) {
            std::cerr << "ERROR: real-weight numerical parity gate FAILED\n";
            return 1;
        }
    }

    // Phase 2: Measure real greedy draft acceptance at K = 1 and K = 2 on code and agent prompts
    // (with full prompt KV alignment in blk.40).
    std::cout << "\n--- Phase 2: Greedy draft acceptance (K=1, K=2, prompt-aligned KV) ---\n";
    std::vector<AcceptanceResult> acc_results;
    for (const auto& ps : prompts) {
        AcceptanceResult ar;
        ar.label = ps.label;
        auto p_ids = tokenizer.encode(ps.text, /*add_special=*/true);
        const std::uint32_t P = static_cast<std::uint32_t>(p_ids.size());
        ar.prompt_tokens = P;
        const std::uint32_t max_seq = P + static_cast<std::uint32_t>(n_steps) + 64;
        auto st = runner.create_state(max_seq, m1infer::metal::KvQuantType::Q8_0);

        std::vector<float> p_streams;
        auto logits = runner.eval_logits_and_streams_f32(p_ids, st, 0, p_streams);
        std::vector<std::vector<float>> h_hist;
        std::vector<std::int32_t> y_hist;
        h_hist.reserve(static_cast<std::size_t>(n_steps));
        y_hist.reserve(static_cast<std::size_t>(n_steps));

        std::uint32_t pos = P;
        for (int s = 0; s < n_steps; ++s) {
            const std::int32_t y = argmax(logits);
            h_hist.push_back(st.last_streams);
            y_hist.push_back(y);
            ar.generated.push_back(y);
            if (s + 1 < n_steps) {
                const std::int32_t one[1] = {y};
                const auto t0 = Clock::now();
                logits = runner.eval_logits_f32(one, st, pos);
                const double ms =
                    std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                ar.target_decode_ms.push_back(ms);
                ++pos;
            }
        }

        auto nst_k1 = nextn.create_state(P + static_cast<std::uint32_t>(n_steps) + 8);
        const auto t_np0 = Clock::now();
        for (std::uint32_t t = 0; t + 1 < P; ++t) {
            std::span<const float> ht(p_streams.data() + static_cast<std::size_t>(t) * H, H);
            const auto e_next =
                weights.read_rows("token_embd.weight", static_cast<std::uint64_t>(p_ids[t + 1]), 1);
            (void)nextn.forward_streams_cpu(ht, e_next, t, nst_k1);
        }
        ar.nextn_prefill_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - t_np0).count();

        for (int i = 0; i + 1 < n_steps; ++i) {
            const std::uint32_t npos = P - 1u + static_cast<std::uint32_t>(i);
            const auto e_i = weights.read_rows("token_embd.weight",
                                               static_cast<std::uint64_t>(y_hist[i]), 1);
            std::vector<float> nextn_streams;
            Qwen4ExpNextnTimings t1{};
            const std::int32_t d1 = nextn.predict_top1_cpu(
                h_hist[i], e_i, npos, nst_k1, &nextn_streams, nullptr, &t1);
            ar.draft_body_ms.push_back(t1.body_ms);
            ar.draft_lm_head_ms.push_back(t1.lm_head_ms);
            ar.draft_total_ms.push_back(t1.body_ms + t1.lm_head_ms);

            ++ar.pairs_k1;
            const bool ok1 = (d1 == y_hist[i + 1]);
            if (ok1) ++ar.hits_k1;

            if (i + 2 < n_steps) {
                Qwen4ExpNextnState nst_k2 = nst_k1;
                const auto e_d1 = weights.read_rows("token_embd.weight",
                                                    static_cast<std::uint64_t>(d1), 1);
                Qwen4ExpNextnTimings t2{};
                const std::int32_t d2 = nextn.predict_top1_cpu(
                    nextn_streams, e_d1, npos + 1u, nst_k2, nullptr, nullptr, &t2);
                ar.draft_body_ms.push_back(t2.body_ms);
                ar.draft_lm_head_ms.push_back(t2.lm_head_ms);
                ar.draft_total_ms.push_back(t2.body_ms + t2.lm_head_ms);

                ++ar.pairs_k2;
                if (ok1) ++ar.hits_k2_first;
                if (ok1 && d2 == y_hist[i + 2]) ++ar.hits_k2_both;
            }
        }

        const double alpha1 =
            ar.pairs_k1 ? static_cast<double>(ar.hits_k1) / static_cast<double>(ar.pairs_k1) : 0.0;
        const double alpha2_both =
            ar.pairs_k2 ? static_cast<double>(ar.hits_k2_both) / static_cast<double>(ar.pairs_k2)
                        : 0.0;
        const double alpha2_first =
            ar.pairs_k2 ? static_cast<double>(ar.hits_k2_first) / static_cast<double>(ar.pairs_k2)
                        : 0.0;
        const double exp_k1 = 1.0 + alpha1;
        const double exp_k2 = 1.0 + alpha2_first + alpha2_both;

        std::cout << "prompt=" << ar.label << " prompt_tokens=" << ar.prompt_tokens
                  << " gen=" << n_steps << " nextn_prefill_ms=" << ar.nextn_prefill_ms << "\n";
        std::cout << "  K=1: accept=" << ar.hits_k1 << "/" << ar.pairs_k1
                  << " (" << (alpha1 * 100.0) << "%) E[tok/step]=" << exp_k1 << "\n";
        std::cout << "  K=2: accept1=" << ar.hits_k2_first << "/" << ar.pairs_k2
                  << " (" << (alpha2_first * 100.0) << "%), accept1&2=" << ar.hits_k2_both
                  << "/" << ar.pairs_k2 << " (" << (alpha2_both * 100.0)
                  << "%) E[tok/step]=" << exp_k2 << "\n";
        std::cout << "  cpu_draft_body_ms: median=" << median_of(ar.draft_body_ms)
                  << " mean=" << mean_of(ar.draft_body_ms) << "\n";
        std::cout << "  cpu_draft_lm_head_ms: median=" << median_of(ar.draft_lm_head_ms)
                  << " mean=" << mean_of(ar.draft_lm_head_ms) << "\n";
        std::cout << "  cpu_draft_total_ms: median=" << median_of(ar.draft_total_ms)
                  << " mean=" << mean_of(ar.draft_total_ms) << "\n";
        std::cout << "  target_M1_ms: median=" << median_of(ar.target_decode_ms)
                  << " mean=" << mean_of(ar.target_decode_ms) << "\n";
        acc_results.push_back(std::move(ar));
    }

    // Phase 3: Controlled batched M=1, M=2, M=3 verification cost & Expert Cache hit/miss delta.
    // Clears Expert Cache before each M and runs identical prompt prefill + 4 M=1 warmup steps
    // so every M starts from an identical warm Expert Cache state on fresh real tokens.
    std::cout << "\n--- Phase 3: Controlled batched verify latency & Expert Cache delta (Mode B) ---\n";
    struct VerifyRow {
        std::uint32_t m = 1;
        double median_ms = 0.0;
        double mean_ms = 0.0;
        CacheDelta delta;
        double hits_per_step = 0.0;
        double misses_per_step = 0.0;
        double distinct_per_layer = 0.0;
    };
    std::vector<VerifyRow> verify_rows;

    auto base_ids = tokenizer.encode(prompts[0].text, /*add_special=*/true);
    std::vector<std::int32_t> stream_tokens;
    for (const auto& ar : acc_results) {
        stream_tokens.insert(stream_tokens.end(), ar.generated.begin(), ar.generated.end());
    }
    const std::size_t need_tokens = static_cast<std::size_t>(4 + n_verify * 3 + 4);
    while (stream_tokens.size() < need_tokens) {
        stream_tokens.push_back(stream_tokens[stream_tokens.size() % acc_results[0].generated.size()]);
    }

    for (std::uint32_t m : {1u, 2u, 3u}) {
        pool.expert_cache().clear();
        const std::uint32_t max_seq =
            static_cast<std::uint32_t>(base_ids.size()) + 4u + m * static_cast<std::uint32_t>(n_verify) + 16u;
        auto st = runner.create_state(max_seq, m1infer::metal::KvQuantType::Q8_0);

        // Identical prefill + 4 M=1 warmup tokens so every M begins with the same cache residency.
        runner.eval_logits_f32(base_ids, st, 0);
        std::uint32_t pos = static_cast<std::uint32_t>(base_ids.size());
        for (std::uint32_t w = 0; w < 4; ++w) {
            const std::int32_t one[1] = {stream_tokens[w]};
            runner.eval_logits_f32(one, st, pos);
            ++pos;
        }

        const auto before = runner.snapshot().expert_cache;
        std::vector<double> times;
        times.reserve(static_cast<std::size_t>(n_verify));
        for (int i = 0; i < n_verify; ++i) {
            const std::size_t off = 4u + static_cast<std::size_t>(i) * m;
            std::span<const std::int32_t> chunk(stream_tokens.data() + off, m);
            const auto t0 = Clock::now();
            runner.eval_logits_f32(chunk, st, pos);
            const double ms =
                std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            times.push_back(ms);
            pos += m;
        }
        const auto after = runner.snapshot().expert_cache;

        VerifyRow row;
        row.m = m;
        row.median_ms = median_of(times);
        row.mean_ms = mean_of(times);
        row.delta = CacheDelta::diff(before, after);
        row.hits_per_step = static_cast<double>(row.delta.hits) / static_cast<double>(n_verify);
        row.misses_per_step = static_cast<double>(row.delta.misses) / static_cast<double>(n_verify);
        row.distinct_per_layer =
            (row.hits_per_step + row.misses_per_step) / static_cast<double>(cfg.trunk_layer_count());
        verify_rows.push_back(row);

        std::cout << "  M=" << m << " (K=" << (m - 1) << "): median_ms=" << row.median_ms
                  << " mean_ms=" << row.mean_ms
                  << " ms/tok=" << (row.median_ms / static_cast<double>(m))
                  << " hits/step=" << row.hits_per_step
                  << " misses/step=" << row.misses_per_step
                  << " distinct_exps/layer=" << row.distinct_per_layer
                  << " hit_rate=" << (row.delta.hit_rate() * 100.0) << "%"
                  << " evictions=" << row.delta.evictions << "\n";
    }

    // Phase 4: Summary & Go/No-Go Speedup Envelope.
    const double t_m1 = verify_rows[0].median_ms;
    const double t_m2 = verify_rows[1].median_ms;
    const double t_m3 = verify_rows[2].median_ms;

    double sum_a1 = 0.0, sum_a2f = 0.0, sum_a2b = 0.0, sum_cpu_draft = 0.0;
    for (const auto& ar : acc_results) {
        sum_a1 += static_cast<double>(ar.hits_k1) / static_cast<double>(ar.pairs_k1);
        sum_a2f += static_cast<double>(ar.hits_k2_first) / static_cast<double>(ar.pairs_k2);
        sum_a2b += static_cast<double>(ar.hits_k2_both) / static_cast<double>(ar.pairs_k2);
        sum_cpu_draft += median_of(ar.draft_total_ms);
    }
    const double avg_a1 = sum_a1 / static_cast<double>(acc_results.size());
    const double avg_a2f = sum_a2f / static_cast<double>(acc_results.size());
    const double avg_a2b = sum_a2b / static_cast<double>(acc_results.size());
    const double avg_cpu_draft_ms = sum_cpu_draft / static_cast<double>(acc_results.size());

    // Metal LM head cost (~9.2 ms/tok measured in docs/research/2026-12-23-qwen4-bucket.md).
    // Verify for M=K+1 needs K extra LM head rows beyond eval_logits_f32's 1 row.
    // Projected Metal draft cost per token: 1 full-attention+MoE layer (~t_m1/40) + 1 Metal LM head.
    constexpr double kMetalLmHeadMs = 9.5;
    const double proj_gpu_draft_ms = (t_m1 / static_cast<double>(cfg.trunk_layer_count())) + kMetalLmHeadMs;

    const double exp_k1 = 1.0 + avg_a1;
    const double exp_k2 = 1.0 + avg_a2f + avg_a2b;

    const double step_k1_cpu = avg_cpu_draft_ms + t_m2 + kMetalLmHeadMs;
    const double step_k2_cpu = 2.0 * avg_cpu_draft_ms + t_m3 + 2.0 * kMetalLmHeadMs;
    const double step_k1_gpu = proj_gpu_draft_ms + t_m2 + kMetalLmHeadMs;
    const double step_k2_gpu = 2.0 * proj_gpu_draft_ms + t_m3 + 2.0 * kMetalLmHeadMs;

    std::cout << "\n--- Phase 4: Speedup envelope (combined code + agent) ---\n";
    std::cout << "  baseline M=1: " << t_m1 << " ms/tok (" << (1000.0 / t_m1) << " tok/s)\n";
    std::cout << "  M=2/M=1 ratio: " << (t_m2 / t_m1)
              << "  M=3/M=1 ratio: " << (t_m3 / t_m1) << "\n";
    std::cout << "  misses/step delta vs M=1: M=2 +"
              << (verify_rows[1].misses_per_step - verify_rows[0].misses_per_step)
              << "  M=3 +"
              << (verify_rows[2].misses_per_step - verify_rows[0].misses_per_step) << "\n";
    std::cout << "  avg E[tok/step]: K=1 " << exp_k1 << "  K=2 " << exp_k2 << "\n";
    std::cout << "  CPU-draft speedup: K=1 " << ((exp_k1 / step_k1_cpu) * t_m1) << "x"
              << "  K=2 " << ((exp_k2 / step_k2_cpu) * t_m1) << "x\n";
    std::cout << "  Projected Metal-draft speedup (1/40 trunk + 9.5ms head): K=1 "
              << ((exp_k1 / step_k1_gpu) * t_m1) << "x ("
              << (1000.0 * exp_k1 / step_k1_gpu) << " tok/s)"
              << "  K=2 " << ((exp_k2 / step_k2_gpu) * t_m1) << "x ("
              << (1000.0 * exp_k2 / step_k2_gpu) << " tok/s)\n";

    getloadavg(loadavg, 3);
    const double swap_end = swap_used_mib();
    std::cout << "loadavg_end: " << loadavg[0] << " " << loadavg[1] << " " << loadavg[2]
              << " swap_used_mib=" << swap_end
              << " swap_delta_mib=" << (swap_end - swap_start)
              << " phys_footprint_mib=" << phys_footprint_mib() << "\n";
    return 0;
}
