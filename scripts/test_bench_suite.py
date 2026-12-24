#!/usr/bin/env python3
"""Unit tests for bench_suite.py pure logic (stdlib unittest, no models/GPU)."""
import json
import math
import os
import re
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_suite as bs  # noqa: E402


class TestCosineAndLogprobAlignment(unittest.TestCase):
    def test_cosine_identical(self):
        self.assertAlmostEqual(bs.cosine([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), 1.0, places=12)

    def test_cosine_orthogonal(self):
        self.assertAlmostEqual(bs.cosine([1.0, 0.0], [0.0, 1.0]), 0.0, places=12)

    def test_cosine_opposite(self):
        self.assertAlmostEqual(bs.cosine([1.0, 2.0], [-1.0, -2.0]), -1.0, places=12)

    @staticmethod
    def _oracle_logprobs(logits):
        lse = bs.logsumexp(logits)
        return [v - lse for v in logits]

    @staticmethod
    def _old_shifted_cosine(m1_logits, oracle_logprobs):
        """The pre-#50 form: oracle shifted onto the m1 logit scale by LSE(m1),
        then compared against the raw m1 logits. Kept here only to pin that it
        is not shift-invariant."""
        shift = bs.logsumexp(m1_logits)
        return bs.cosine(m1_logits, [lp + shift for lp in oracle_logprobs])

    def test_normalized_comparison_is_shift_invariant(self):
        # Mirrors the measured Q8 case: the oracle distribution is slightly
        # flatter than m1's, and the score must not depend on the arbitrary
        # additive constant of m1's logits.
        true_logits = [2.0, 0.5, -1.0, 3.0, 0.25, -2.0]
        oracle = self._oracle_logprobs([v * 0.8 for v in true_logits])
        reference = bs.cosine(bs.normalize_logits(true_logits), oracle)
        old_scores = []
        for c in (0.0, 1.0, 5.0, 20.0):
            m1 = [v + c for v in true_logits]
            self.assertAlmostEqual(bs.cosine(bs.normalize_logits(m1), oracle),
                                   reference, places=12)
            old_scores.append(self._old_shifted_cosine(m1, oracle))
        # The old, non-invariant form visibly depends on the constant
        # (measured here: 0.958 .. 0.9998 for the same m1 distribution).
        self.assertGreater(max(old_scores) - min(old_scores), 0.01)

    def test_perfect_m1_scores_above_gate(self):
        # A perfect m1 (exact logits up to the arbitrary constant) must clear
        # the F16 release gate under the normalized comparison.
        true_logits = [2.0, 0.5, -1.0, 3.0, 0.25, -2.0]
        oracle = self._oracle_logprobs(true_logits)
        for c in (-12.0, 0.0, 7.5):
            m1 = [v + c for v in true_logits]
            self.assertGreaterEqual(bs.cosine(bs.normalize_logits(m1), oracle),
                                    0.9999)

    def test_normalize_logits_is_log_softmax(self):
        logits = [2.0, 0.5, -1.0, 3.0]
        norm = bs.normalize_logits(logits)
        self.assertAlmostEqual(bs.logsumexp(norm), 0.0, places=12)
        # Identical argmax and pairwise log-ratio structure.
        self.assertEqual(bs.argmax(norm), bs.argmax(logits))
        self.assertAlmostEqual(norm[0] - norm[3], logits[0] - logits[3], places=12)

    def test_argmax_first(self):
        self.assertEqual(bs.argmax([1.0, 5.0, 5.0]), 1)


class TestBenchOutputParsing(unittest.TestCase):
    SAMPLE = (
        "model=/m/x.gguf kv_type=Q8_0 prompt_n=5 predicted_n=32 prefill_ms=400.56 "
        "prompt_per_second=12.48 decode_ms=2282.75 predicted_per_second=14.02 "
        "load_ms=900.00 expert_cache_hits=90 expert_cache_misses=10 "
        "expert_cache_hit_rate=0.90\n"
        "prompt_token_ids=[760,6511,314]\n"
        "generated_token_ids=[11,13,198]\n"
        "generated_text= Paris.\n"
    )

    def test_parse_summary_kv(self):
        out = bs.parse_bench_output(self.SAMPLE)
        self.assertEqual(out["prompt_n"], 5)
        self.assertAlmostEqual(out["load_ms"], 900.0)
        self.assertAlmostEqual(out["expert_cache_hit_rate"], 0.90)
        self.assertAlmostEqual(out["predicted_per_second"], 14.02)

    def test_parse_token_ids(self):
        out = bs.parse_bench_output(self.SAMPLE)
        self.assertEqual(out["prompt_token_ids"], [760, 6511, 314])
        self.assertEqual(out["generated_token_ids"], [11, 13, 198])
        self.assertEqual(out["generated_text"], " Paris.")

    def test_parse_parity_line(self):
        out = bs.parse_bench_output("parity cosine=0.999500 token_match=31/32 cache_n=4000 restored=0\n")
        self.assertAlmostEqual(out["parity_cosine"], 0.9995)
        self.assertEqual(out["parity_token_match"], (31, 32))
        self.assertEqual(out["cache_n"], 4000)

    def test_parse_branch_parity_and_turn_lines(self):
        out = bs.parse_bench_output(
            "turn=turn3_branched_warm cache_n=6000 prompt_n=64 ttft_ms=2189.38\n"
            "parity branch_cosine=1.000000 token_match=32/32\n")
        self.assertEqual(out["warm_turn3_cache_n"], 6000)
        self.assertAlmostEqual(out["parity_cosine"], 1.0)
        self.assertEqual(out["parity_token_match"], (32, 32))

    def test_parse_warm_branch_token_ids(self):
        out = bs.parse_bench_output("warm_branch_token_ids=[1, 2, 3]\n")
        self.assertEqual(out["warm_branch_token_ids"], [1, 2, 3])

    def test_parse_warm_scenario_marker(self):
        out = bs.parse_bench_output(
            "parity branch_cosine=1.000000 token_match=32/32 "
            "scenario=synthetic_system_prefix\n")
        self.assertEqual(out["warm_scenario"], "synthetic_system_prefix")

    def test_parse_empty(self):
        self.assertEqual(bs.parse_bench_output(""), {})


class TestMoeWarmDecodeTokens(unittest.TestCase):
    def test_moe_decode_extends_to_warm_boundary(self):
        # 64 tokens from cold is compulsory-miss dominated; the hit-rate gate
        # must see a warm run, so MoE decode is extended to 256.
        self.assertEqual(bs.MOE_WARM_DECODE_TOKENS, 256)
        self.assertEqual(bs.moe_decode_tokens(64), 256)
        self.assertEqual(bs.moe_decode_tokens(1), 256)

    def test_moe_decode_keeps_longer_requested_run(self):
        self.assertEqual(bs.moe_decode_tokens(512), 512)


class TestBaselineSummary(unittest.TestCase):
    def _data(self):
        return {"models": {
            "Qwen3.5-4B": {
                "cold_load": {"total_wall_ms": 3940.04, "ttft_first_token_ms": 3758.6},
                "cold_sweep": {"1024": {"timings": {"prompt_per_second": 200.0, "predicted_per_second": 16.0}}},
                "warm_prefix": {"turn3_branched_warm": {"ttft_first_token_ms": 520.07, "timings": {"cache_n": 5925}}},
            },
            "Gemma-4-26B-A4B": {
                "cold_load": {"total_wall_ms": 40160.18},
                "cold_sweep": {"4096": {"timings": {"prompt_per_second": 52.0}}},
                "warm_prefix": {"turn3_branched_warm": {"ttft_first_token_ms": None}},
            },
        }, "swaps": {
            "pair_b_moe_dense": {"swap_back_gemma4_26b_4k_prefix": {"ttft_first_token_ms": 34000.0}}
        }}

    def test_summary_values(self):
        s = bs.baseline_summary(self._data())
        self.assertAlmostEqual(s["Qwen3.5-4B"]["cold_load_s"], 3.94004)
        self.assertAlmostEqual(s["Qwen3.5-4B"]["cold_prefill_1024_tps"], 200.0)
        self.assertAlmostEqual(s["Qwen3.5-4B"]["warm_branched_ttft_ms"], 520.07)
        self.assertIsNone(s["Gemma-4-26B-A4B"]["warm_branched_ttft_ms"])
        self.assertAlmostEqual(s["Gemma-4-26B-A4B"]["cold_prefill_tps"], 52.0)

    def test_summary_missing_model(self):
        s = bs.baseline_summary({"models": {}})
        self.assertEqual(s, {})


class TestWorkloadTiers(unittest.TestCase):
    def test_tier_values(self):
        self.assertEqual(bs.WORKLOAD_TIERS, {"short": 256, "medium": 1024, "long": 4096})

    def test_gating_default_is_medium(self):
        self.assertEqual(bs.DEFAULT_GENERATED_TOKENS, 1024)
        self.assertEqual(bs.DEFAULT_GENERATED_TOKENS, bs.WORKLOAD_TIERS["medium"])

    def test_resolve_default(self):
        self.assertEqual(bs.resolve_workload_tokens(), bs.DEFAULT_GENERATED_TOKENS)

    def test_resolve_named_tiers(self):
        self.assertEqual(bs.resolve_workload_tokens("short"), 256)
        self.assertEqual(bs.resolve_workload_tokens("medium"), 1024)
        self.assertEqual(bs.resolve_workload_tokens("long"), 4096)

    def test_explicit_decode_tokens_wins_over_tier(self):
        self.assertEqual(bs.resolve_workload_tokens("long", 64), 64)

    def test_unknown_tier_rejected(self):
        with self.assertRaises(ValueError):
            bs.resolve_workload_tokens("huge")

    def test_estimate_runtime(self):
        self.assertAlmostEqual(bs.estimate_runtime_s(4096, 2.5), 1638.4)
        self.assertIsNone(bs.estimate_runtime_s(4096, 0))
        self.assertIsNone(bs.estimate_runtime_s(4096, None))

    def test_qwen4_long_tier_is_about_27_minutes(self):
        table = bs.tier_cost_table()
        self.assertAlmostEqual(table["long"]["Qwen4-35B-A3B"] / 60.0, 27.3, places=1)

    def test_cost_table_covers_every_model_and_tier(self):
        table = bs.tier_cost_table()
        self.assertEqual(sorted(table), ["long", "medium", "short"])
        for tier in table:
            self.assertEqual(sorted(table[tier]), sorted(bs.MODEL_SPECS))

    def test_format_cost_table_mentions_qwen4_and_minutes(self):
        text = "\n".join(bs.format_tier_cost_table())
        self.assertIn("Qwen4-35B-A3B", text)
        self.assertIn("min", text)

    def test_baseline_workload_tiers(self):
        data = {"workload_tiers": {"tiers": {"short": 256, "medium": 1024, "long": 4096}}}
        self.assertEqual(bs.baseline_workload_tiers(data),
                         {"short": 256, "medium": 1024, "long": 4096})
        self.assertEqual(bs.baseline_workload_tiers({}), {})

    def test_workload_source_tracks_the_real_flag(self):
        self.assertEqual(bs.workload_source(), "default")
        self.assertEqual(bs.workload_source("long"), "--tier")
        self.assertEqual(bs.workload_source(None, 64), "--decode-tokens")
        self.assertEqual(bs.workload_source("long", 64), "--decode-tokens")

    def test_baseline_tier_mismatches(self):
        good = {"workload_tiers": {"tiers": {"short": 256, "medium": 1024, "long": 4096}}}
        self.assertEqual(bs.baseline_tier_mismatches(good), [])
        bad = {"workload_tiers": {"tiers": {"medium": 256, "huge": 8192}}}
        self.assertEqual(bs.baseline_tier_mismatches(bad),
                         [("medium", 256, 1024), ("huge", 8192, None)])
        self.assertEqual(bs.baseline_tier_mismatches({}), [])

    def test_cpp_tier_chain_matches_python_authority(self):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir,
                            "src", "cli", "bench.cpp")
        with open(path) as f:
            text = f.read()
        pairs = {m.group(1): int(m.group(2)) for m in re.finditer(
            r'tier == "(short|medium|long)"\)\s*\{\s*tier_tokens = (\d+);', text)}
        self.assertEqual(pairs, bs.WORKLOAD_TIERS)

    def test_repo_baseline_keeps_legacy_sections_and_adds_tiers(self):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            os.pardir, "docs", "benchmarks", "m1-16gb-baseline.json")
        with open(path) as f:
            data = json.load(f)
        for key in ("timestamp_utc", "initial_unload", "initial_system_memory",
                    "models", "swaps", "final_unload", "final_system_memory",
                    "llama_bench", "gguf_inventory"):
            self.assertIn(key, data)
        self.assertEqual(len(data["models"]), 5)
        self.assertEqual(bs.baseline_workload_tiers(data),
                         {"short": 256, "medium": 1024, "long": 4096})
        self.assertEqual(bs.baseline_tier_mismatches(data), [])


class TestRunCmdOutputDecoding(unittest.TestCase):
    def test_invalid_utf8_output_is_replaced_not_an_error(self):
        # A model can emit raw bytes that are not valid UTF-8 (Qwen4 did in the
        # Tier-2 pass); the harness must not turn that into a fake rc=127.
        rc, out, _ = bs.run_cmd(
            [sys.executable, "-c",
             "import sys; sys.stdout.buffer.write(b'ok \\x80\\xe3\\x84 tail')"])
        self.assertEqual(rc, 0)
        self.assertIn("ok", out)
        self.assertIn("\ufffd", out)
        self.assertIn("tail", out)

    def test_missing_command_still_reports_an_error(self):
        rc, _out, _ = bs.run_cmd(["/definitely/not/a/binary-xyz"])
        self.assertNotEqual(rc, 0)


class TestSystemMemoryParsing(unittest.TestCase):
    def test_parse_swap(self):
        raw = "total = 1024.00M  used = 155.56M  free = 868.44M  (encrypted)"
        self.assertAlmostEqual(bs.parse_swap_used_mib(raw), 155.56)

    def test_parse_swap_missing(self):
        self.assertIsNone(bs.parse_swap_used_mib("nonsense"))

    def test_swap_delta(self):
        self.assertAlmostEqual(bs.swap_delta_mib(155.56, 155.56), 0.0)
        self.assertAlmostEqual(bs.swap_delta_mib(100.0, 159.44), 59.44)

    def test_footprint_units(self):
        self.assertAlmostEqual(bs.parse_footprint_mib("Footprint: 512 KB"), 0.5)
        self.assertAlmostEqual(bs.parse_footprint_mib("Footprint: 42 MB"), 42.0)
        self.assertAlmostEqual(bs.parse_footprint_mib("Footprint: 1.5 GB"), 1536.0)
        self.assertIsNone(bs.parse_footprint_mib("nothing"))

    def test_parse_process_swap_from_vmmap_total(self):
        # Real `vmmap -summary` shape: the TOTAL row is
        # VIRTUAL RESIDENT DIRTY SWAPPED VOLATILE NONVOL EMPTY REGION_COUNT.
        text = (
            "                                VIRTUAL RESIDENT    DIRTY  SWAPPED VOLATILE"
            "  NONVOL    EMPTY   REGION\n"
            "REGION TYPE                        SIZE     SIZE     SIZE     SIZE     SIZE"
            "     SIZE     SIZE    COUNT\n"
            "===========                     ======= ======== ======== ======== ========"
            " ======== ======== ========\n"
            "TOTAL                            815.6M    46.4M    1537K     512K       0K"
            "      16K       0K      293\n"
        )
        self.assertAlmostEqual(bs.parse_vmmap_swapped_mib(text), 0.5)

    def test_parse_process_swap_units(self):
        for raw, want in (("0K", 0.0), ("1M", 1.0), ("2G", 2048.0), ("1024K", 1.0)):
            text = f"TOTAL  1G  1M  0K  {raw}  0K  0K  0K  1\n"
            self.assertAlmostEqual(bs.parse_vmmap_swapped_mib(text), want)

    def test_parse_process_swap_missing(self):
        self.assertIsNone(bs.parse_vmmap_swapped_mib(""))
        self.assertIsNone(bs.parse_vmmap_swapped_mib("no totals here"))


class TestGateLogic(unittest.TestCase):
    def test_ttft_improvement_ratio(self):
        self.assertAlmostEqual(bs.ttft_improvement(30535.79, 520.07), 30535.79 / 520.07)

    def test_ttft_improvement_missing(self):
        self.assertIsNone(bs.ttft_improvement(None, 10.0))
        self.assertIsNone(bs.ttft_improvement(100.0, None))
        self.assertIsNone(bs.ttft_improvement(100.0, 0.0))

    def test_aggregate_fail_beats_skip(self):
        results = [bs.GateResult("a", "SKIP", "missing"), bs.GateResult("b", "FAIL", "bad")]
        self.assertEqual(bs.aggregate_status(results), "FAIL")

    def test_aggregate_skip(self):
        results = [bs.GateResult("a", "PASS", ""), bs.GateResult("b", "SKIP", "missing")]
        self.assertEqual(bs.aggregate_status(results), "SKIP")

    def test_aggregate_pass(self):
        results = [bs.GateResult("a", "PASS", ""), bs.GateResult("b", "PASS", "")]
        self.assertEqual(bs.aggregate_status(results), "PASS")

    def test_exit_code_hard_skip_fails(self):
        results = [bs.GateResult("a", "PASS", ""), bs.GateResult("b", "SKIP", "missing oracle")]
        self.assertEqual(bs.exit_code(results, lenient_skip=False), 1)
        self.assertEqual(bs.exit_code(results, lenient_skip=True), 0)

    def test_exit_code_fail(self):
        results = [bs.GateResult("a", "FAIL", "cosine")]
        self.assertEqual(bs.exit_code(results, lenient_skip=True), 1)

    def test_exit_code_pass(self):
        self.assertEqual(bs.exit_code([bs.GateResult("a", "PASS", "")], lenient_skip=False), 0)

    def test_invalid_status_rejected(self):
        with self.assertRaises(ValueError):
            bs.GateResult("a", "MAYBE", "")

    def test_report_never_changes_exit_code(self):
        r = bs.GateResult("subagent/x", "REPORT", "reported metric, not a gate yet")
        self.assertEqual(bs.exit_code([r], lenient_skip=False), 0)
        self.assertEqual(bs.aggregate_status([r]), "REPORT")

    def test_report_mixed_with_pass_aggregates_pass(self):
        results = [bs.GateResult("a", "PASS", ""), bs.GateResult("b", "REPORT", "")]
        self.assertEqual(bs.aggregate_status(results), "PASS")

    def test_subagent_gate_is_opt_in_and_report_only(self):
        self.assertIn("subagent", bs.GATES)
        self.assertNotIn("subagent", bs.DEFAULT_GATES)


class TestWarmOracleChain(unittest.TestCase):
    def test_empty_oracle_chain_is_inconclusive_not_a_mismatch(self):
        # The Tier-2 artifact: oracle returned no completion tokens. It must
        # not read as a 0/32 branch mismatch.
        verdict, match, n_cmp, note = bs.classify_warm_oracle_chain([], [1] * 32)
        self.assertEqual((verdict, match, n_cmp), ("inconclusive", 0, 0))
        self.assertIn("inconclusive", note)

    def test_missing_warm_branch_ids_is_inconclusive(self):
        # The dense warm paths printed only turn 1's continuation under
        # generated_token_ids; the harness must not compare that to the oracle.
        verdict, match, n_cmp, note = bs.classify_warm_oracle_chain(list(range(32)), [])
        self.assertEqual((verdict, match, n_cmp), ("inconclusive", 0, 0))
        self.assertIn("no branch continuation ids", note)

    def test_short_oracle_chain_is_inconclusive(self):
        verdict, _, n_cmp, _ = bs.classify_warm_oracle_chain(list(range(9)), list(range(32)))
        self.assertEqual((verdict, n_cmp), ("inconclusive", 9))

    def test_full_chain_match(self):
        ids = list(range(32))
        verdict, match, n_cmp, note = bs.classify_warm_oracle_chain(ids, ids, margin=7.9)
        self.assertEqual((verdict, match, n_cmp), ("match", 32, 32))
        self.assertIn("branch_tip_margin=7.900nats", note)

    def test_full_chain_divergence_is_diagnostic(self):
        warm = list(range(32))
        oracle = warm[:9] + [999] + warm[10:]
        verdict, match, n_cmp, note = bs.classify_warm_oracle_chain(oracle, warm)
        self.assertEqual((verdict, match, n_cmp), ("diverge", 31, 32))
        self.assertIn("not a branch verdict", note)


class TestOracleParsing(unittest.TestCase):
    def test_completion_tokens(self):
        obj = {"completion_probabilities": [{"id": 5}, {"id": 9}, {"id": 9}]}
        self.assertEqual(bs.oracle_token_ids(obj), [5, 9, 9])

    def test_completion_tokens_missing(self):
        self.assertEqual(bs.oracle_token_ids({}), [])

    def test_full_logprobs_to_vector(self):
        obj = {"completion_probabilities": [{"id": 2, "logprob": -0.1,
                "top_logprobs": [{"id": 2, "logprob": -0.1}, {"id": 0, "logprob": -2.0}, {"id": 1, "logprob": -3.0}]}]}
        vec = bs.oracle_full_logprob_vector(obj, vocab_size=3)
        self.assertEqual(len(vec), 3)
        self.assertAlmostEqual(vec[2], -0.1)
        self.assertAlmostEqual(vec[0], -2.0)
        self.assertAlmostEqual(bs.oracle_logprob_coverage(obj, 3), 1.0)

    def test_truncated_logprobs_impute_mass_instead_of_certainty(self):
        # The oracle returned only two of four ids. The old zero-fill made the
        # two missing tokens certain (logprob 0), which dominates the norm.
        obj = {"completion_probabilities": [{"top_logprobs": [
            {"id": 0, "logprob": -0.2}, {"id": 3, "logprob": -1.8}]}]}
        vec = bs.oracle_full_logprob_vector(obj, vocab_size=4)
        self.assertEqual(len(vec), 4)
        self.assertAlmostEqual(vec[0], -0.2)
        self.assertAlmostEqual(vec[3], -1.8)
        # Imputed entries are equal and low, and the whole vector is a
        # normalized log-distribution (sum of probabilities == 1).
        self.assertAlmostEqual(vec[1], vec[2])
        self.assertLess(vec[1], -1.8)
        self.assertAlmostEqual(sum(math.exp(v) for v in vec), 1.0, places=6)
        self.assertAlmostEqual(bs.oracle_logprob_coverage(obj, 4), 0.5)

    def test_empty_oracle_logprobs_stay_zero(self):
        self.assertEqual(bs.oracle_full_logprob_vector({}, 3), [0.0, 0.0, 0.0])
        self.assertEqual(bs.oracle_logprob_coverage({}, 3), 0.0)

    def test_duplicate_and_out_of_range_ids(self):
        obj = {"completion_probabilities": [{"top_logprobs": [
            {"id": 1, "logprob": -0.5}, {"id": 1, "logprob": -0.6},
            {"id": 99, "logprob": -0.1}, {"id": "bad", "logprob": -0.1}]}]}
        vec = bs.oracle_full_logprob_vector(obj, vocab_size=2)
        self.assertAlmostEqual(vec[1], -0.6)  # last duplicate wins
        self.assertAlmostEqual(bs.oracle_logprob_coverage(obj, 2), 0.5)

    def test_top1_margin(self):
        # Decisive vs coin-flip branch tips (the t56 near-tie evidence).
        decisive = [{"id": 220, "logprob": -0.035}, {"id": 2423, "logprob": -4.041}]
        self.assertAlmostEqual(bs.top1_margin(decisive), 4.006, places=6)
        coin_flip = [{"id": 808, "logprob": -1.3804}, {"id": 1854, "logprob": -1.4648}]
        self.assertAlmostEqual(bs.top1_margin(coin_flip), 0.0844, places=4)
        self.assertLess(bs.top1_margin(coin_flip), 0.5)

    def test_top1_margin_missing(self):
        self.assertIsNone(bs.top1_margin(None))
        self.assertIsNone(bs.top1_margin([]))
        self.assertIsNone(bs.top1_margin([{"id": 1, "logprob": -0.1}]))
        self.assertIsNone(bs.top1_margin([{"id": 1}, {"id": 2}]))


class TestModelDiscovery(unittest.TestCase):
    def test_discover_present_and_missing(self):
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "sub"))
            open(os.path.join(td, "Qwen3.5-4B-UD-Q4_K_XL.gguf"), "w").close()
            open(os.path.join(td, "sub", "mtp-gemma-4-12b-it.gguf"), "w").close()
            found = bs.discover_models(td, overrides={})
            self.assertTrue(found["Qwen3.5-4B"]["path"].endswith("Qwen3.5-4B-UD-Q4_K_XL.gguf"))
            self.assertIsNone(found["Gemma-4-26B-A4B"]["path"])
            self.assertTrue(found["Gemma-4-12b"]["draft_path"].endswith("mtp-gemma-4-12b-it.gguf"))

    def test_override_wins(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "custom.gguf")
            open(p, "w").close()
            found = bs.discover_models(td, overrides={"Qwen3.5-4B": p})
            self.assertEqual(found["Qwen3.5-4B"]["path"], p)


class TestFilterModels(unittest.TestCase):
    def test_filter_keeps_selected_and_unknown_missing(self):
        found = bs.discover_models("/nonexistent-dir-xyz", overrides={})
        out = bs.filter_models(found, "Qwen3.5-4B,Bogus-9B")
        self.assertEqual(sorted(out), ["Bogus-9B", "Qwen3.5-4B"])
        self.assertIsNone(out["Bogus-9B"]["path"])

    def test_filter_none_keeps_all(self):
        found = bs.discover_models("/nonexistent-dir-xyz", overrides={})
        self.assertEqual(len(bs.filter_models(found, None)), len(bs.MODEL_SPECS))
        self.assertIn("Qwen3-Next-80B-A3B", bs.filter_models(found, None))


class TestIssue224SuiteReconciliation(unittest.TestCase):
    def test_qwen3next_registered_in_model_specs_and_tier_reference(self):
        self.assertIn("Qwen3-Next-80B-A3B", bs.MODEL_SPECS)
        spec = bs.MODEL_SPECS["Qwen3-Next-80B-A3B"]
        self.assertTrue(spec["moe"])
        self.assertEqual(spec["kind"], "moe")
        self.assertIn("Qwen3-Next-80B-A3B", bs.TIER_REFERENCE_TPS)
        self.assertGreater(spec["decode_gate_tps"], 0)

    def test_baseline_summary_separates_bench_and_serve_cold_prefill(self):
        data = {
            "models": {
                "Qwen3.5-4B": {
                    "cold_load": {"total_wall_ms": 3940.04},
                    "cold_sweep": {"1024": {"timings": {"prompt_per_second": 204.98}}},
                    "warm_prefix": {"turn3_branched_warm": {"ttft_first_token_ms": 520.07}},
                },
            },
            "workload_tiers": {
                "cold_prefill_tps": {
                    "Qwen3.5-4B": {
                        "short": {"median_tps": 133.73},
                        "medium": {"median_tps": 133.72},
                        "long": {"median_tps": 133.35},
                    },
                },
            },
        }
        s = bs.baseline_summary(data)
        self.assertAlmostEqual(s["Qwen3.5-4B"]["cold_prefill_serve_tps"], 204.98)
        self.assertAlmostEqual(s["Qwen3.5-4B"]["cold_prefill_bench_tps"], 133.72)
        self.assertEqual(
            s["Qwen3.5-4B"]["cold_prefill_bench_by_tier"],
            {"short": 133.73, "medium": 133.72, "long": 133.35},
        )

    def test_baseline_summary_does_not_fall_back_to_serve_for_bench_prefill(self):
        data = {
            "models": {
                "Gemma-4-12b": {
                    "cold_sweep": {"1024": {"timings": {"prompt_per_second": 62.16}}},
                },
            },
        }
        s = bs.baseline_summary(data)
        self.assertAlmostEqual(s["Gemma-4-12b"]["cold_prefill_serve_tps"], 62.16)
        self.assertIsNone(s["Gemma-4-12b"]["cold_prefill_bench_tps"])

    @staticmethod
    def _make_fake_cfg(prompt_tps, decode_tps, baseline):
        class FakeBench:
            def bench(self, path, prompt_tokens=None, prompt=None, max_tokens=8):
                if prompt_tokens:
                    return {"_rc": 0, "prompt_per_second": prompt_tps, "prefill_ms": 7500.0,
                            "predicted_per_second": decode_tps, "load_ms": 500.0, "_wall_s": 8.0}
                return {"_rc": 0, "predicted_per_second": decode_tps, "_wall_s": 10.0}

        class FakeArgs:
            cold_prompt_tokens = 1024
            decode_tokens = 1024
            tier = "medium"
            repetitions = 1
            quiet_abort = False
            quiet_load_max = 2.0
            quiet_swap_max_mib = 0.0
            warm_prefix_tokens = 4096
            max_memory_gib = 13.5

        class FakeCfg:
            bench = FakeBench()
            args = FakeArgs()
            quiet_sampler = None
            m1infer = "/nonexistent"

        cfg = FakeCfg()
        cfg.baseline = baseline
        return cfg

    def test_dense_cold_prefill_gate_compares_bench_to_bench(self):
        cfg = self._make_fake_cfg(135.0, 12.0, {
            "Qwen3.5-4B": {
                "cold_prefill_tps": 204.98,
                "cold_prefill_serve_tps": 204.98,
                "cold_prefill_bench_tps": 133.72,
                "cold_prefill_bench_by_tier": {"medium": 133.72},
            },
        })
        info = {"path": "/tmp/fake.gguf", "draft_path": None, "moe": False,
                "decode_gate_tps": 16.0}
        results = bs._perf_model(cfg, "Qwen3.5-4B", info)
        prefill_gate = next(r for r in results if r.name.endswith("dense-cold-prefill"))
        # 135.0 >= 133.72 (bench-to-bench PASS), NOT compared against 204.98 (serve).
        self.assertEqual(prefill_gate.status, "PASS")
        self.assertAlmostEqual(prefill_gate.measured["baseline_tps"], 133.72)
        self.assertEqual(prefill_gate.measured["baseline_path"], "bench")
        self.assertAlmostEqual(prefill_gate.measured["serve_baseline_tps"], 204.98)

    def test_dense_cold_prefill_skips_when_bench_baseline_missing(self):
        cfg = self._make_fake_cfg(46.0, 4.5, {
            "Gemma-4-12b": {
                "cold_prefill_tps": 62.16,
                "cold_prefill_serve_tps": 62.16,
                "cold_prefill_bench_tps": None,
            },
        })
        info = {"path": "/tmp/fake.gguf", "draft_path": None, "moe": False,
                "decode_gate_tps": 9.6}
        results = bs._perf_model(cfg, "Gemma-4-12b", info)
        prefill_gate = next(r for r in results if r.name.endswith("dense-cold-prefill"))
        self.assertEqual(prefill_gate.status, "SKIP")
        self.assertIn("bench", prefill_gate.detail.lower())

    def test_repo_baseline_has_dual_bmoe_references_for_all_moes(self):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            os.pardir, "docs", "benchmarks", "m1-16gb-baseline.json")
        with open(path) as f:
            data = json.load(f)
        refs = bs.bmoe_decode_references(data)
        moe_models = [name for name, spec in bs.MODEL_SPECS.items() if spec["moe"]]
        for name in moe_models:
            self.assertIn(name, refs, f"missing bmoe_decode_references entry for {name}")
            self.assertIn("cache_4gib_default_tps", refs[name])
            self.assertIn("cache_matched_tps", refs[name])
            self.assertIn("matched_cache_mib", refs[name])
        q3n = refs["Qwen3-Next-80B-A3B"]
        self.assertAlmostEqual(q3n["cache_4gib_default_tps"], 6.607, places=3)
        self.assertAlmostEqual(q3n["cache_matched_tps"], 9.158, places=3)
        self.assertEqual(q3n["matched_cache_mib"], 10240)
        summary = bs.baseline_summary(data)
        self.assertIn("Qwen3-Next-80B-A3B", summary)
        self.assertEqual(summary["Qwen3-Next-80B-A3B"]["bmoe_decode_reference"], q3n)


class TestSubagentHandoff(unittest.TestCase):
    SAMPLE = (
        "turn=handoff_main_seed cache_n=0 prompt_n=8256 prompt_ms=900.00 ttft_ms=905.00 "
        "restored=0 predicted_n=8\n"
        "turn=handoff_main_before cache_n=8192 prompt_n=64 prompt_ms=40.00 ttft_ms=45.00 "
        "restored=0 predicted_n=8\n"
        "subagent_handoff main_prefix_n=8192 suffix_n=64 main_before_ttft_ms=45.00 "
        "main_after_ttft_ms=61.50 main_after_cache_n=8192 main_after_prompt_n=64 "
        "prefix_spill_ms=8.50 prefix_restore_ms=12.25 restored=1 sub_prompt_n=2048 sub_ttft_ms=700.00 "
        "sub_predicted_n=8 spill_bytes=1048576 restore_bytes=1048576 store_segments=2 "
        "store_sync_flushes=2 store_restores=1\n"
    )

    def test_parse_handoff_line(self):
        out = bs.parse_bench_output(self.SAMPLE)
        self.assertEqual(out["handoff_main_prefix_n"], 8192)
        self.assertEqual(out["handoff_main_after_cache_n"], 8192)
        self.assertEqual(out["handoff_main_after_prompt_n"], 64)
        self.assertEqual(out["handoff_restored"], 1)
        self.assertEqual(out["handoff_spill_bytes"], 1048576)
        self.assertEqual(out["handoff_restore_bytes"], 1048576)
        self.assertAlmostEqual(out["handoff_main_before_ttft_ms"], 45.00)
        self.assertAlmostEqual(out["handoff_prefix_spill_ms"], 8.50)
        self.assertAlmostEqual(out["handoff_prefix_restore_ms"], 12.25)

    def test_suffix_slack_matches_cpp_constant(self):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir,
                            "src", "cli", "bench.cpp")
        with open(path) as f:
            text = f.read()
        m = re.search(r"kSubagentSuffixSlack\s*=\s*(\d+)u?;", text)
        self.assertIsNotNone(m)
        self.assertEqual(int(m.group(1)), bs.SUBAGENT_SUFFIX_SLACK)

    def test_handoff_accepts_suffix_only_restore(self):
        parsed = bs.parse_bench_output(self.SAMPLE)
        a = bs.assess_subagent_handoff(parsed, swap_before_mib=100.0, swap_after_mib=100.0)
        self.assertTrue(a["evaluated_ok"])
        self.assertTrue(a["bytes_ok"])
        self.assertTrue(a["swap_ok"])
        self.assertTrue(a["ok"])

    def test_handoff_rejects_full_reprefill(self):
        parsed = bs.parse_bench_output(self.SAMPLE)
        parsed["handoff_main_after_prompt_n"] = 8256  # re-evaluated the whole prefix
        a = bs.assess_subagent_handoff(parsed, 100.0, 100.0)
        self.assertFalse(a["evaluated_ok"])
        self.assertFalse(a["ok"])

    def test_handoff_rejects_unrestored_prefix(self):
        parsed = bs.parse_bench_output(self.SAMPLE)
        parsed["handoff_restored"] = 0
        a = bs.assess_subagent_handoff(parsed, 100.0, 100.0)
        self.assertFalse(a["evaluated_ok"])

    def test_handoff_reports_swap_growth(self):
        parsed = bs.parse_bench_output(self.SAMPLE)
        a = bs.assess_subagent_handoff(parsed, swap_before_mib=100.0, swap_after_mib=104.5)
        self.assertAlmostEqual(a["swap_delta_mib"], 4.5)
        self.assertFalse(a["swap_ok"])
        self.assertFalse(a["ok"])

    def test_handoff_requires_spill_and_restore_bytes(self):
        parsed = bs.parse_bench_output(self.SAMPLE)
        parsed.pop("handoff_restore_bytes")
        a = bs.assess_subagent_handoff(parsed, 100.0, 100.0)
        self.assertFalse(a["bytes_ok"])
        self.assertFalse(a["ok"])


class TestQuietSignalParsing(unittest.TestCase):
    def test_parse_loadavg_braced(self):
        self.assertAlmostEqual(bs.parse_loadavg("{ 1.23 2.34 3.45 }"), 1.23)

    def test_parse_loadavg_plain_and_prefixed(self):
        self.assertAlmostEqual(bs.parse_loadavg("0.50 0.75 1.00"), 0.5)
        self.assertAlmostEqual(bs.parse_loadavg("load averages: 2.50 1.00 0.50"), 2.5)

    def test_parse_loadavg_unavailable(self):
        self.assertIsNone(bs.parse_loadavg(""))
        self.assertIsNone(bs.parse_loadavg("nonsense"))

    def test_parse_pmset_therm_key_value(self):
        text = ("CPU_Scheduler_Limit \t= 100\n"
                "CPU_Available_CPUs \t= 8\n"
                "CPU_Speed_Limit \t= 80\n")
        therm = bs.parse_pmset_therm(text)
        self.assertEqual(therm["cpu_speed_limit"], 80)
        self.assertEqual(therm["cpu_scheduler_limit"], 100)
        self.assertEqual(therm["cpu_available_cpus"], 8)

    def test_parse_pmset_therm_colon_form_and_alias(self):
        therm = bs.parse_pmset_therm("CPU power status: 0\nCurrent CPU_Speed_Limit = 90\n")
        self.assertEqual(therm["cpu_power_status"], 0)
        self.assertEqual(therm["cpu_speed_limit"], 90)

    def test_parse_pmset_therm_notes(self):
        text = ("Note: No thermal warning level has been recorded\n"
                "Note: No CPU power status has been recorded\n")
        therm = bs.parse_pmset_therm(text)
        self.assertEqual(len(therm["notes"]), 2)
        self.assertNotIn("cpu_speed_limit", therm)

    def test_parse_pmset_therm_unavailable(self):
        self.assertEqual(bs.parse_pmset_therm(""), {})

    def test_quiet_signals_reports_all_three(self):
        sig = bs.quiet_signals(0.42, 100.0, 120.5,
                               {"cpu_speed_limit": 100, "notes": ["n"]})
        self.assertAlmostEqual(sig["load_avg_1m"], 0.42)
        self.assertAlmostEqual(sig["swap_before_mib"], 100.0)
        self.assertAlmostEqual(sig["swap_after_mib"], 120.5)
        self.assertAlmostEqual(sig["swap_delta_mib"], 20.5)
        self.assertEqual(sig["cpu_speed_limit"], 100)
        self.assertEqual(sig["thermal_notes"], ["n"])

    def test_quiet_signals_missing_swap(self):
        sig = bs.quiet_signals(None, None, None, {})
        self.assertIsNone(sig["load_avg_1m"])
        self.assertIsNone(sig["swap_delta_mib"])

    def test_quiet_abort_implies_quiet_check(self):
        self.assertFalse(bs.effective_quiet_check(False, False))
        self.assertTrue(bs.effective_quiet_check(True, False))
        self.assertTrue(bs.effective_quiet_check(False, True))


class TestContentionClassification(unittest.TestCase):
    def test_quiet_machine_is_not_contended(self):
        sig = bs.quiet_signals(0.4, 100.0, 100.0, {"cpu_speed_limit": 100,
                                                  "cpu_scheduler_limit": 100})
        self.assertEqual(bs.contention_reasons(sig), [])

    def test_high_load_is_contended(self):
        sig = bs.quiet_signals(4.0, 0.0, 0.0, {})
        reasons = bs.contention_reasons(sig)
        self.assertTrue(any("load" in r for r in reasons), reasons)

    def test_swap_growth_is_contended(self):
        sig = bs.quiet_signals(0.1, 100.0, 155.5, {})
        reasons = bs.contention_reasons(sig)
        self.assertTrue(any("swap" in r for r in reasons), reasons)

    def test_swap_shrink_is_not_contended(self):
        sig = bs.quiet_signals(0.1, 155.5, 100.0, {})
        self.assertEqual(bs.contention_reasons(sig), [])

    def test_thermal_throttle_is_contended(self):
        sig = bs.quiet_signals(0.1, 0.0, 0.0, {"cpu_speed_limit": 60})
        reasons = bs.contention_reasons(sig)
        self.assertTrue(any("cpu_speed_limit" in r for r in reasons), reasons)

    def test_missing_signals_are_not_contended(self):
        sig = bs.quiet_signals(None, None, None, {})
        self.assertEqual(bs.contention_reasons(sig), [])

    def test_thresholds_are_tunable(self):
        sig = bs.quiet_signals(1.5, 0.0, 0.0, {})
        self.assertEqual(bs.contention_reasons(sig), [])
        self.assertTrue(bs.contention_reasons(sig, load_max=1.0))


class TestMedianProtocol(unittest.TestCase):
    def test_median_odd(self):
        self.assertEqual(bs.median([3, 1, 2]), 2)

    def test_median_even(self):
        self.assertAlmostEqual(bs.median([4, 1, 3, 2]), 2.5)

    def test_median_skips_non_numeric(self):
        self.assertEqual(bs.median([2, None, 4, "x"]), 3)

    def test_median_empty(self):
        self.assertIsNone(bs.median([]))

    def test_numeric_stats(self):
        st = bs.numeric_stats([10, 20, 30])
        self.assertEqual(st["n"], 3)
        self.assertEqual(st["median"], 20)
        self.assertEqual(st["min"], 10)
        self.assertEqual(st["max"], 30)
        self.assertEqual(st["samples"], [10, 20, 30])

    def test_numeric_stats_empty(self):
        st = bs.numeric_stats([None, "x"])
        self.assertEqual(st["n"], 0)
        self.assertIsNone(st["median"])
        self.assertIsNone(st["min"])
        self.assertIsNone(st["max"])

    def test_protocol_reports_every_sample_and_the_median(self):
        values = iter([10, 30, 20])
        res = bs.measure_with_protocol(
            lambda: {"tps": next(values)},
            config=bs.ProtocolConfig(repetitions=3, metric_keys=("tps",)))
        self.assertEqual(res["n"], 3)
        self.assertEqual(res["requested_n"], 3)
        self.assertEqual([s["tps"] for s in res["samples"]], [10, 30, 20])
        self.assertEqual(res["metrics"]["tps"]["median"], 20)
        self.assertEqual(res["metrics"]["tps"]["samples"], [10, 30, 20])
        self.assertFalse(res["contended"])
        self.assertFalse(res["aborted"])

    def test_protocol_repetitions_floor_at_one(self):
        res = bs.measure_with_protocol(
            lambda: {"tps": 5},
            config=bs.ProtocolConfig(repetitions=0, metric_keys=("tps",)))
        self.assertEqual(res["n"], 1)
        self.assertEqual(res["metrics"]["tps"]["median"], 5)

    def test_protocol_marks_contended_without_failing(self):
        class FakeSampler:
            def sample(self, run_once):
                return run_once(), {"load_avg_1m": 9.0, "swap_before_mib": 0.0,
                                    "swap_after_mib": 0.0, "swap_delta_mib": 0.0}

        res = bs.measure_with_protocol(
            lambda: {"tps": 10},
            config=bs.ProtocolConfig(repetitions=2, sampler=FakeSampler(),
                                     metric_keys=("tps",)))
        self.assertTrue(res["contended"])
        self.assertTrue(all(s["contended"] for s in res["quiet_samples"]))
        self.assertFalse(res["aborted"])
        self.assertEqual(res["n"], 2)
        self.assertEqual(res["metrics"]["tps"]["median"], 10)

    def test_protocol_hard_abort_stops_after_first_contended_sample(self):
        class FakeSampler:
            def sample(self, run_once):
                return run_once(), {"load_avg_1m": 9.0}

        calls = []
        res = bs.measure_with_protocol(
            lambda: calls.append(1) or {"tps": 1},
            config=bs.ProtocolConfig(repetitions=3, sampler=FakeSampler(),
                                     hard_abort=True))
        self.assertTrue(res["aborted"])
        self.assertEqual(res["n"], 1)
        self.assertEqual(len(calls), 1)

    def test_quiet_sampler_injects_fake_command_outputs(self):
        loads = iter([0.2, 0.3])
        swaps = iter([100.0, 140.0])
        sampler = bs.QuietSampler(load_fn=lambda: next(loads),
                                  swap_fn=lambda: next(swaps),
                                  therm_fn=lambda: {"cpu_speed_limit": 100})
        result, signals = sampler.sample(lambda: {"ok": True})
        self.assertEqual(result, {"ok": True})
        self.assertAlmostEqual(signals["load_avg_1m"], 0.2)
        self.assertAlmostEqual(signals["swap_delta_mib"], 40.0)
        self.assertEqual(signals["cpu_speed_limit"], 100)
        self.assertIn("wall_s", signals)

    def test_contention_does_not_change_exit_code(self):
        result = bs.GateResult("performance/x dense-cold-prefill", "PASS", "contended",
                               {"contended": True})
        self.assertEqual(bs.exit_code([result], lenient_skip=False), 0)


class TestTextGeneration(unittest.TestCase):
    def test_deterministic_and_seed_sensitive(self):
        a = bs.make_text(256, seed_offset=100)
        b = bs.make_text(256, seed_offset=100)
        c = bs.make_text(256, seed_offset=999)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_approx_size(self):
        t = bs.make_text(1000, seed_offset=7)
        words = len(t.split())
        self.assertTrue(500 <= words <= 900, words)


if __name__ == "__main__":
    unittest.main(verbosity=2)
