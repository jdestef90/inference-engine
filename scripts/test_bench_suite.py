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

    def test_logprob_alignment_recovers_logits(self):
        true_logits = [2.0, 0.5, -1.0, 3.0]
        lse = bs.logsumexp(true_logits)
        logprobs = [v - lse for v in true_logits]
        aligned = bs.logprobs_to_logits(logprobs, true_logits)
        self.assertAlmostEqual(bs.cosine(true_logits, aligned), 1.0, places=9)
        self.assertEqual(bs.argmax(aligned), 3)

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

    GEMMA4_DENSE_SAMPLE = (
        "model=/m/gemma4.gguf kv_type=Q8_0 prompt_n=9 predicted_n=8 "
        "prefill_ms=120.50 prompt_per_second=74.69 decode_ms=500.00 predicted_per_second=16.00\n"
        "prompt_token_ids=[2,100,101]\n"
        "generated_token_ids=[200,201]\n"
        "generated_text= hi\n"
    )

    GEMMA4_MOE_SAMPLE = (
        "model=/m/gemma4moe.m1pack kv_type=Q8_0 prompt_n=9 predicted_n=8 "
        "prefill_ms=300.00 prompt_per_second=30.00 decode_ms=800.00 predicted_per_second=10.00 "
        "load_ms=1500.00 expert_cache_hits=7 expert_cache_misses=3 expert_cache_hit_rate=0.70\n"
        "prompt_token_ids=[2,100,101]\n"
        "generated_token_ids=[200,201]\n"
        "generated_text= hi\n"
    )

    QWEN_DENSE_SAMPLE = (
        "model=/m/qwen.gguf kv_type=Q8_0 prompt_n=5 predicted_n=4 "
        "prefill_ms=50.00 prompt_per_second=100.00 decode_ms=200.00 predicted_per_second=20.00\n"
        "prompt_token_ids=[1,2]\n"
        "generated_token_ids=[3,4]\n"
        "generated_text= ok\n"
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

    def test_parse_gemma4_dense_predicted_per_second_present(self):
        out = bs.parse_bench_output(self.GEMMA4_DENSE_SAMPLE)
        self.assertEqual(out["prompt_n"], 9)
        self.assertEqual(out["predicted_n"], 8)
        self.assertAlmostEqual(out["prefill_ms"], 120.5)
        self.assertAlmostEqual(out["prompt_per_second"], 74.69)
        self.assertAlmostEqual(out["decode_ms"], 500.0)
        self.assertAlmostEqual(out["predicted_per_second"], 16.0)
        self.assertEqual(out["prompt_token_ids"], [2, 100, 101])
        self.assertEqual(out["generated_token_ids"], [200, 201])
        self.assertEqual(out["generated_text"], " hi")

    def test_parse_dense_and_moe_summary_keys_consistent(self):
        for sample in (self.GEMMA4_DENSE_SAMPLE, self.GEMMA4_MOE_SAMPLE, self.QWEN_DENSE_SAMPLE):
            out = bs.parse_bench_output(sample)
            for key in ("prompt_n", "predicted_n", "prefill_ms", "prompt_per_second",
                        "decode_ms", "predicted_per_second"):
                self.assertIn(key, out, key)
            self.assertIn("prompt_token_ids", out)
            self.assertIn("generated_token_ids", out)
            self.assertIn("generated_text", out)
        moe = bs.parse_bench_output(self.GEMMA4_MOE_SAMPLE)
        self.assertAlmostEqual(moe["load_ms"], 1500.0)
        self.assertEqual(moe["expert_cache_hits"], 7)
        self.assertEqual(moe["expert_cache_misses"], 3)
        self.assertAlmostEqual(moe["expert_cache_hit_rate"], 0.7)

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
