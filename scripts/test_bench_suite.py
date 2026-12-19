#!/usr/bin/env python3
"""Unit tests for bench_suite.py pure logic (stdlib unittest, no models/GPU)."""
import math
import os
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
        self.assertEqual(len(bs.filter_models(found, None)), 4)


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
