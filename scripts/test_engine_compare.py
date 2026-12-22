#!/usr/bin/env python3
"""Unit tests for engine_compare.py pure logic (stdlib unittest, no models/GPU)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine_compare as ec  # noqa: E402


class TestLlamaBenchParsing(unittest.TestCase):
    def test_list_with_tests_and_defaults(self):
        text = ('[{"test":"pp1024","avg_ts":106.4},'
                '{"test":"tg128","avg_ts":9.2,"n_gen":128},'
                '{"n_prompt":4096,"n_gen":0,"avg_ts":120.5}]')
        self.assertEqual(ec.parse_llama_bench_json(text),
                         {"pp1024": 106.4, "tg128": 9.2, "pp4096": 120.5})

    def test_single_object(self):
        self.assertEqual(ec.parse_llama_bench_json('{"test":"pp512","avg_ts":50.0}'),
                         {"pp512": 50.0})

    def test_invalid_inputs(self):
        self.assertEqual(ec.parse_llama_bench_json("not json"), {})
        self.assertEqual(ec.parse_llama_bench_json('[{"test":"pp1","avg_ts":"bad"}]'), {})
        self.assertEqual(ec.parse_llama_bench_json(""), {})


class TestRowsAndTable(unittest.TestCase):
    def _arm(self, label, pp, tg, ttft, cache_n, warm_ttft=120.0):
        return {"label": label, "turns": {
            "prefill_1024": {"ttft_ms": ttft, "timings": {"prompt_per_second": pp}},
            "decode_4": {"ttft_ms": 50.0, "timings": {"predicted_per_second": tg}},
            "warm_turn1": {"ttft_ms": 900.0, "timings": {}},
            "warm_turn2": {"ttft_ms": warm_ttft, "timings": {"cache_n": cache_n}},
        }}

    def test_merge_and_best(self):
        turns = ec.build_turns([1024], 4, 512)
        specs = ec.measurement_specs(turns, 4)
        rows = ec.merge_rows([r for a in (self._arm("bmoe", 102.4, 9.2, 1000.0, 500),
                                         self._arm("llama.cpp", 125.0, 8.5, 800.0, 0,
                                                   warm_ttft=90.0))
                              for r in ec.measurement_rows(a, specs)])
        by_name = {r["workload"]: r for r in rows}
        self.assertEqual(set(by_name["prefill 1024"]["values"]), {"bmoe", "llama.cpp"})
        self.assertEqual(ec.best_arm(by_name["prefill 1024"], ["bmoe", "llama.cpp"]), "llama.cpp")
        self.assertEqual(ec.best_arm(by_name["decode 4"], ["bmoe", "llama.cpp"]), "bmoe")
        # lower is better for TTFT
        self.assertEqual(ec.best_arm(by_name["warm turn2 TTFT"], ["bmoe", "llama.cpp"]), "llama.cpp")
        self.assertEqual(ec.best_arm(by_name["warm turn2 cache_n"], ["bmoe", "llama.cpp"]), "bmoe")

    def test_missing_values_and_ties(self):
        rows = [{"workload": "x", "unit": "tok/s", "better": "higher",
                 "values": {"a": 5.0, "b": 5.0}},
                {"workload": "y", "unit": "ms", "better": "lower", "values": {"a": 10.0}}]
        self.assertEqual(ec.best_arm(rows[0], ["a", "b"]), "tie")
        self.assertEqual(ec.best_arm(rows[1], ["a", "b"]), "a")
        table = ec.format_table(rows, ["a", "b"])
        self.assertIn("x", table)
        self.assertIn("10", table)
        self.assertNotIn("None", table)

    def test_format_value_units(self):
        self.assertEqual(ec.format_value(123.456, "ms"), "123")
        self.assertEqual(ec.format_value(9.876, "tok/s"), "9.9")
        self.assertEqual(ec.format_value(5962.0, "tokens"), "5962")


class TestTurnGeneration(unittest.TestCase):
    def test_deterministic_and_unique(self):
        a = ec.build_turns([1024, 4096], 8, 256)
        b = ec.build_turns([1024, 4096], 8, 256)
        self.assertEqual([t["id"] for t in a],
                         ["prefill_1024", "prefill_4096", "decode_8", "warm_turn1", "warm_turn2"])
        self.assertEqual([t["prompt"] for t in a], [t["prompt"] for t in b])
        self.assertEqual(len({t["prompt"] for t in a}), len(a))

    def test_warm_turns_share_prefix(self):
        turns = ec.build_turns([], 4, 512)
        t1 = next(t for t in turns if t["id"] == "warm_turn1")["prompt"]
        t2 = next(t for t in turns if t["id"] == "warm_turn2")["prompt"]
        common = 0
        for a, b in zip(t1, t2):
            if a != b:
                break
            common += 1
        self.assertGreater(common, 500)

    def test_parse_csv_ints(self):
        self.assertEqual(ec.parse_csv_ints("1024, 4096,8192"), [1024, 4096, 8192])
        self.assertEqual(ec.parse_csv_ints(""), [])


if __name__ == "__main__":
    unittest.main()
