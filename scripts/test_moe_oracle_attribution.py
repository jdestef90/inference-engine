#!/usr/bin/env python3
"""Unit tests for moe_oracle_attribution.py pure logic.

Stdlib unittest only: no models, no GPU, no llama-server. The real-model
comparison is the PENDING validation phase documented in
docs/benchmarks/MOE_ORACLE_ATTRIBUTION.md.
"""
import contextlib
import io
import json
import math
import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moe_oracle_attribution as ma  # noqa: E402


def unit(*idx, dim=4):
    """A unit vector along one axis of a ``dim``-dimensional space."""
    v = [0.0] * dim
    for i in idx:
        v[i] = 1.0
    return v


class TestMath(unittest.TestCase):
    def test_normalize_logits_is_shift_invariant(self):
        a = ma.normalize_logits([1.0, 2.0, 3.0])
        b = ma.normalize_logits([11.0, 12.0, 13.0])
        for x, y in zip(a, b):
            self.assertAlmostEqual(x, y, places=6)
        # It really is log-softmax: exp sums to 1.
        self.assertAlmostEqual(sum(math.exp(v) for v in a), 1.0, places=6)

    def test_cosine_identical_orthogonal_and_zero(self):
        self.assertAlmostEqual(ma.cosine([1.0, 2.0], [1.0, 2.0]), 1.0, places=12)
        self.assertAlmostEqual(ma.cosine([1.0, 0.0], [0.0, 1.0]), 0.0, places=12)
        self.assertEqual(ma.cosine([0.0, 0.0], [1.0, 1.0]), 0.0)

    def test_argmax_ties_break_to_smaller_index(self):
        self.assertEqual(ma.argmax([1.0, 3.0, 3.0, 0.0]), 1)
        self.assertEqual(ma.argmax({2: 1.5, 0: 1.5, 1: 1.5}), 0)

    def test_top1_margin(self):
        probs = [{"id": 4, "logprob": -0.1}, {"id": 9, "logprob": -1.6}]
        self.assertAlmostEqual(ma.top1_margin(probs), 1.5, places=6)
        self.assertIsNone(ma.top1_margin(probs[:1]))
        self.assertIsNone(ma.top1_margin(None))


class TestVectorIO(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def path(self, name):
        return os.path.join(self.dir, name)

    def write_f32(self, name, vals):
        p = self.path(name)
        with open(p, "wb") as f:
            f.write(struct.pack("<%df" % len(vals), *vals))
        return p

    def test_read_f32_roundtrip_and_trailing_bytes(self):
        p = self.write_f32("a.f32", [1.0, -2.5, 0.0, 3.25])
        self.assertEqual(ma.read_f32(p), [1.0, -2.5, 0.0, 3.25])
        with open(p, "ab") as f:
            f.write(b"\x01\x02")
        self.assertEqual(ma.read_f32(p), [1.0, -2.5, 0.0, 3.25])

    def test_load_vector_json_list_and_object(self):
        p = self.path("v.json")
        with open(p, "w") as f:
            json.dump([1.0, 2.0], f)
        self.assertEqual(ma.load_vector(p), [1.0, 2.0])
        with open(p, "w") as f:
            json.dump({"logprobs": [3.0, 4.0]}, f)
        self.assertEqual(ma.load_vector(p), [3.0, 4.0])

    def test_load_vector_rejects_unknown_json(self):
        p = self.path("v.json")
        with open(p, "w") as f:
            json.dump({"nope": 1}, f)
        with self.assertRaises(ma.AttributionError):
            ma.load_vector(p)

    def test_oracle_logprob_map_and_token_ids(self):
        obj = {"completion_probabilities": [
            {"id": 5, "top_logprobs": [
                {"id": 5, "logprob": -0.2},
                {"id": 2, "logprob": -2.0},
            ]},
            {"id": 7, "top_logprobs": [{"id": 7, "logprob": -0.1}]},
        ]}
        self.assertEqual(ma.oracle_logprob_map(obj), {5: -0.2, 2: -2.0})
        self.assertEqual(ma.oracle_token_ids(obj), [5, 7])

    def test_oracle_logprob_map_empty(self):
        self.assertEqual(ma.oracle_logprob_map({}), {})
        self.assertEqual(ma.oracle_logprob_map(None), {})

    def test_parse_generated_token_ids(self):
        text = ("model=x prompt_n=3 predicted_n=2\n"
                "generated_token_ids=[11,42]\ngenerated_text=hi\n")
        self.assertEqual(ma.parse_generated_token_ids(text), [11, 42])
        self.assertEqual(ma.parse_generated_token_ids("nothing here"), [])


class TestCompare(unittest.TestCase):
    def test_compare_identical(self):
        m = ma.compare_vectors([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
        self.assertEqual(m["count"], 3)
        self.assertAlmostEqual(m["cosine"], 1.0, places=12)
        self.assertEqual(m["max_abs"], 0.0)
        self.assertTrue(m["top1_agree"])
        self.assertEqual(m["coverage_a"], 1.0)
        self.assertEqual(m["coverage_b"], 1.0)

    def test_compare_intersects_maps_and_reports_coverage(self):
        # Oracle returned only two of four vocabulary entries.
        a = {0: -0.1, 3: -2.0}
        b = [10.0, 0.0, 0.0, 9.0]
        m = ma.compare_vectors(a, b)
        self.assertEqual(m["count"], 2)
        self.assertAlmostEqual(m["coverage_a"], 1.0)
        self.assertAlmostEqual(m["coverage_b"], 0.5)
        self.assertEqual(m["top1_a"], 0)
        self.assertEqual(m["top1_b"], 0)

    def test_compare_disjoint_is_empty_not_error(self):
        m = ma.compare_vectors({0: 1.0}, {1: 1.0})
        self.assertEqual(m["count"], 0)
        self.assertEqual(m["cosine"], 0.0)

    def test_pairwise_names_sorted_and_unique(self):
        pairs = ma.pairwise({"b": [1.0, 0.0], "a": [1.0, 0.0], "c": [0.0, 1.0]})
        self.assertEqual([(p["a"], p["b"]) for p in pairs],
                         [("a", "b"), ("a", "c"), ("b", "c")])


class TestClassify(unittest.TestCase):
    def classify(self, vectors, **kw):
        return ma.classify(vectors, **kw)

    def test_insufficient_evidence_without_both_oracles(self):
        r = self.classify({ma.ORACLE_CPU: unit(0), ma.M1_METAL: unit(0)})
        self.assertEqual(r["verdict"], "insufficient-evidence")
        self.assertIn("oracle-gpu-moe", r["reason"])

    def test_insufficient_evidence_without_m1(self):
        r = self.classify({ma.ORACLE_CPU: unit(0), ma.ORACLE_GPU: unit(0)})
        self.assertEqual(r["verdict"], "insufficient-evidence")

    def test_pass_when_oracles_agree_and_m1_matches(self):
        r = self.classify({ma.ORACLE_CPU: unit(0),
                           ma.ORACLE_GPU: unit(0),
                           ma.M1_METAL: unit(0)})
        self.assertEqual(r["verdict"], "pass")

    def test_engine_bug_when_oracles_agree_but_m1_does_not(self):
        r = self.classify({ma.ORACLE_CPU: unit(0),
                           ma.ORACLE_GPU: unit(0),
                           ma.M1_METAL: unit(1)})
        self.assertEqual(r["verdict"], "engine-bug")
        self.assertEqual(r["chosen_m1"], ma.M1_METAL)

    def test_oracle_artifact_when_m1_matches_gpu_oracle_only(self):
        # Oracle paths disagree (cos 0.99); m1 matches the GPU path exactly.
        c = 0.99
        gpu = [c, math.sqrt(1.0 - c * c), 0.0, 0.0]
        r = self.classify({ma.ORACLE_CPU: unit(0),
                           ma.ORACLE_GPU: gpu,
                           ma.M1_METAL: gpu})
        self.assertEqual(r["verdict"], "oracle-artifact")
        self.assertEqual(r["outlier_oracle"], ma.ORACLE_CPU)

    def test_oracle_artifact_when_m1_matches_cpu_oracle_only(self):
        c = 0.99
        cpu = [c, math.sqrt(1.0 - c * c), 0.0, 0.0]
        r = self.classify({ma.ORACLE_CPU: cpu,
                           ma.ORACLE_GPU: unit(0),
                           ma.M1_METAL: cpu})
        self.assertEqual(r["verdict"], "oracle-artifact")
        self.assertEqual(r["outlier_oracle"], ma.ORACLE_GPU)

    def test_ambiguous_when_oracles_disagree_and_m1_is_between(self):
        r = self.classify({ma.ORACLE_CPU: unit(0),
                           ma.ORACLE_GPU: unit(1),
                           ma.M1_METAL: [1.0, 1.0, 0.0, 0.0]})
        self.assertEqual(r["verdict"], "oracle-ambiguous")

    def test_engine_bug_when_oracles_agree_better_with_each_other(self):
        c = 0.9
        gpu = [c, math.sqrt(1.0 - c * c), 0.0, 0.0]
        r = self.classify({ma.ORACLE_CPU: unit(0),
                           ma.ORACLE_GPU: gpu,
                           ma.M1_METAL: unit(2)})
        self.assertEqual(r["verdict"], "engine-bug")

    def test_cpu_tracer_is_used_when_metal_absent(self):
        r = self.classify({ma.ORACLE_CPU: unit(0),
                           ma.ORACLE_GPU: unit(0),
                           ma.M1_TRACER: unit(0)})
        self.assertEqual(r["verdict"], "pass")
        self.assertEqual(r["chosen_m1"], ma.M1_TRACER)

    def test_token_evidence_and_layers_are_reported(self):
        r = self.classify(
            {ma.ORACLE_CPU: unit(0), ma.ORACLE_GPU: unit(0), ma.M1_METAL: unit(1)},
            tokens={ma.ORACLE_CPU: [1, 2, 3], ma.ORACLE_GPU: [1, 2, 3],
                    ma.M1_METAL: [1, 9, 3]},
            layers={f"{ma.M1_METAL} vs {ma.ORACLE_CPU}": {"first_diverging": 12,
                                                         "peak_incremental": {"layer": 12,
                                                                              "incr_rel": 0.4}}})
        self.assertEqual(r["verdict"], "engine-bug")
        self.assertEqual(r["stage_hint"], "layer L12")
        self.assertEqual(r["token_pairs"][0]["match"], 2)
        self.assertIn("layers", r)

    def test_no_threshold_weakening_knob_changes_pass(self):
        # A strict engine gate can turn a match into a bug, but the gate is an
        # argument, not silently lowered inside the classifier.
        vecs = {ma.ORACLE_CPU: unit(0), ma.ORACLE_GPU: unit(0),
                ma.M1_METAL: [0.9995, math.sqrt(1 - 0.9995 ** 2), 0.0, 0.0]}
        self.assertEqual(self.classify(vecs)["verdict"], "pass")
        self.assertEqual(self.classify(vecs, engine_gate=0.9999)["verdict"],
                         "engine-bug")


class TestPlan(unittest.TestCase):
    def plan(self, arch, **kw):
        return ma.build_plan(arch=arch, model="m.gguf", m1infer="m1infer",
                             oracle="llama-server", prompt="hello",
                             outdir="out", **kw)

    def by_path(self, plan):
        return {step["path"]: step for step in plan}

    def test_moe_oracle_commands_use_n_cpu_moe(self):
        steps = self.by_path(self.plan("qwen35moe", gpu_moe_ok=True))
        self.assertIn("--n-cpu-moe 999", " ".join(steps[ma.ORACLE_CPU]["commands"]))
        gpu_cmd = " ".join(steps[ma.ORACLE_GPU]["commands"])
        self.assertNotIn("--n-cpu-moe 999", gpu_cmd)
        self.assertIn("-ngl 99", gpu_cmd)

    def test_gpu_oracle_is_conditional_without_memory_ok(self):
        steps = self.by_path(self.plan("gemma4"))
        self.assertFalse(steps[ma.ORACLE_GPU]["available"])
        self.assertIn("small enough", steps[ma.ORACLE_GPU]["reason"])
        steps = self.by_path(self.plan("gemma4", gpu_moe_ok=True))
        self.assertTrue(steps[ma.ORACLE_GPU]["available"])

    def test_cpu_tracer_only_for_qwen4exp(self):
        steps = self.by_path(self.plan("qwen4exp"))
        self.assertTrue(steps[ma.M1_TRACER]["available"])
        self.assertIn("--cpu-oracle", " ".join(steps[ma.M1_TRACER]["commands"]))
        steps = self.by_path(self.plan("qwen35moe"))
        self.assertFalse(steps[ma.M1_TRACER]["available"])
        self.assertIn("no CPU tracer", steps[ma.M1_TRACER]["reason"])

    def test_m1_metal_dumps_logits_and_tokens(self):
        steps = self.by_path(self.plan("qwen35moe"))
        cmd = " ".join(steps[ma.M1_METAL]["commands"])
        self.assertIn("--dump-logits", cmd)
        self.assertIn("m1-metal.logits.f32", cmd)
        self.assertIn("m1-metal.log", cmd)

    def test_format_plan_marks_pending_steps(self):
        text = ma.format_plan(self.plan("gemma4"))
        self.assertIn("PENDING", text)
        self.assertIn(ma.ORACLE_CPU, text)
        self.assertIn(ma.M1_TRACER, text)


class TestCli(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def run_cli(self, argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = ma.main(argv)
        return rc, buf.getvalue()

    def write_f32(self, name, vals):
        p = os.path.join(self.dir, name)
        with open(p, "wb") as f:
            f.write(struct.pack("<%df" % len(vals), *vals))
        return p

    def test_plan_cli_lists_paths(self):
        rc, out = self.run_cli(["plan", "--arch", "qwen4exp", "--model", "m.gguf",
                                "--m1infer", "m1infer", "--outdir", self.dir])
        self.assertEqual(rc, 0)
        self.assertIn(ma.ORACLE_CPU, out)
        self.assertIn(ma.M1_TRACER, out)

    def test_compare_cli_from_directory(self):
        # Two oracle JSON files and one m1 logits file, in the agreed layout.
        obj = {"completion_probabilities": [{"id": 0, "top_logprobs": [
            {"id": 0, "logprob": -0.1}, {"id": 1, "logprob": -2.0}]}]}
        for name in (ma.ORACLE_CPU, ma.ORACLE_GPU):
            with open(os.path.join(self.dir, name + ".first.json"), "w") as f:
                json.dump(obj, f)
        self.write_f32("m1-metal.logits.f32", [-0.1, -2.0])
        rc, out = self.run_cli(["compare", "--dir", self.dir, "--json"])
        self.assertEqual(rc, 0)
        report = json.loads(out)
        self.assertEqual(report["verdict"], "pass")
        self.assertEqual(len(report["pairs"]), 3)

    def test_compare_cli_explicit_vectors(self):
        a = self.write_f32("a.f32", [1.0, 0.0])
        b = self.write_f32("b.f32", [0.0, 1.0])
        rc, out = self.run_cli(["compare", "--vector", "x=" + a,
                                "--vector", "y=" + b, "--json"])
        self.assertEqual(rc, 0)
        report = json.loads(out)
        self.assertEqual(report["pairs"][0]["cosine"], 0.0)

    def test_compare_cli_rejects_bad_vector_spec(self):
        rc, _ = self.run_cli(["compare", "--vector", "nope"])
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
