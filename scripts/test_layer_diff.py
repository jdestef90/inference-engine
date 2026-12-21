#!/usr/bin/env python3
"""Unit tests for layer_diff.py pure logic (stdlib unittest, no models/GPU)."""
import contextlib
import io
import json
import math
import os
import random
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import layer_diff as ld  # noqa: E402


def write_f32(path, vals):
    with open(path, "wb") as f:
        f.write(struct.pack("<%df" % len(vals), *vals))
    return path


def to_f16(x):
    """Round a float to the nearest F16 value, as the HC stream store does."""
    try:
        return struct.unpack("<e", struct.pack("<e", x))[0]
    except (OverflowError, struct.error):
        return math.copysign(float("inf"), x)


def residual_trajectory(layers=40, d=32, gain=0.15, seed=7, round_fn=None):
    """A random-walk residual stream, optionally rounded like an F16 buffer."""
    rng = random.Random(seed)
    A = [[rng.gauss(0, 1) / math.sqrt(d) for _ in range(d)] for _ in range(d)]
    x = [rng.gauss(0, 1) for _ in range(d)]
    states = []
    for _ in range(layers):
        u = [gain * sum(A[i][j] * x[j] for j in range(d)) for i in range(d)]
        if round_fn is not None:
            u = [round_fn(v) for v in u]
            x = [round_fn(x[i] + u[i]) for i in range(d)]
        else:
            x = [x[i] + u[i] for i in range(d)]
        states.append(x)
    return states


class TempDirTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def path(self, *parts):
        p = os.path.join(self.dir, *parts)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        return p


class TestReadF32(TempDirTest):
    def test_roundtrip(self):
        p = write_f32(self.path("a.f32"), [1.0, -2.5, 0.0, 3.25])
        self.assertEqual(list(ld.read_f32(p)), [1.0, -2.5, 0.0, 3.25])

    def test_partial_trailing_bytes_ignored(self):
        p = self.path("b.f32")
        with open(p, "wb") as f:
            f.write(struct.pack("<2f", 1.0, 2.0) + b"\x00\x01")
        self.assertEqual(list(ld.read_f32(p)), [1.0, 2.0])

    def test_missing_file_raises(self):
        with self.assertRaises(OSError):
            ld.read_f32(os.path.join(self.dir, "nope.f32"))


class TestTagsAndManifest(TempDirTest):
    def test_parse_stage_tag(self):
        self.assertEqual(ld.parse_stage_tag("chunk4_pos128_L12"),
                         {"chunk": 4, "pos": 128, "layer": 12})

    def test_parse_stage_tag_rejects_garbage(self):
        self.assertIsNone(ld.parse_stage_tag("chunk4_L12"))

    def test_parse_manifest(self):
        p = self.path("manifest.txt")
        with open(p, "w") as f:
            f.write("/tmp/d/hidden__chunk4_pos0_L0.f32 stage=hidden "
                    "tag=chunk4_pos0_L0 count=8 src=f16\n")
            f.write("/tmp/d/router__chunk4_pos0_L1.f32 stage=router "
                    "tag=chunk4_pos0_L1 count=4 src=f32\n")
        rows = ld.parse_manifest(p)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["stage"], "hidden")
        self.assertEqual(rows[0]["tag"], "chunk4_pos0_L0")
        self.assertEqual(rows[0]["count"], 8)
        self.assertEqual(rows[0]["src"], "f16")
        self.assertEqual(rows[1]["stage"], "router")

    def test_parse_manifest_missing_file_is_empty(self):
        self.assertEqual(ld.parse_manifest(os.path.join(self.dir, "none.txt")), [])


class TestDiscoverM1(TempDirTest):
    def _hidden(self, layer, chunk=2, pos=0, vals=(1.0, 2.0)):
        name = "hidden__chunk%d_pos%d_L%d.f32" % (chunk, pos, layer)
        return write_f32(self.path("m1", name), list(vals))

    def test_filename_fallback(self):
        for l in range(3):
            self._hidden(l)
        got = ld.discover_m1_dumps(self.path("m1"))
        self.assertEqual(sorted(got), [0, 1, 2])
        self.assertTrue(got[1].endswith("hidden__chunk2_pos0_L1.f32"))

    def test_manifest_preferred_and_relative_path_resolved(self):
        hidden = self._hidden(7)
        with open(self.path("m1", "manifest.txt"), "w") as f:
            # The profiler writes the path it used; a relative one must still
            # resolve against the dump directory.
            f.write("hidden__chunk2_pos0_L7.f32 stage=hidden "
                    "tag=chunk2_pos0_L7 count=2 src=f16\n")
        got = ld.discover_m1_dumps(self.path("m1"))
        self.assertEqual(sorted(got), [7])
        self.assertTrue(os.path.samefile(got[7], hidden))

    def test_ignores_non_hidden_stages(self):
        self._hidden(0)
        write_f32(self.path("m1", "router__chunk2_pos0_L0.f32"), [1.0])
        got = ld.discover_m1_dumps(self.path("m1"))
        self.assertEqual(sorted(got), [0])

    def test_selects_one_chunk_pos(self):
        self._hidden(0, chunk=2, pos=0, vals=(1.0,))
        self._hidden(1, chunk=2, pos=0, vals=(2.0,))
        self._hidden(0, chunk=1, pos=3, vals=(3.0,))
        got = ld.discover_m1_dumps(self.path("m1"), chunk=1, pos=3)
        self.assertEqual(sorted(got), [0])
        self.assertTrue(got[0].endswith("hidden__chunk1_pos3_L0.f32"))

    def test_ambiguous_chunk_pos_raises(self):
        self._hidden(0, chunk=2, pos=0)
        self._hidden(0, chunk=1, pos=3)
        with self.assertRaises(ld.DumpError) as cm:
            ld.discover_m1_dumps(self.path("m1"))
        self.assertIn("chunk", str(cm.exception))

    def test_empty_raises(self):
        os.makedirs(self.path("m1"))
        with self.assertRaises(ld.DumpError):
            ld.discover_m1_dumps(self.path("m1"))


class TestDiscoverOracle(TempDirTest):
    def test_layer_files_sorted_and_unpadded(self):
        d = self.path("oracle")
        os.makedirs(d)
        write_f32(os.path.join(d, "layer_10.f32"), [1.0])
        write_f32(os.path.join(d, "layer_0.f32"), [2.0])
        write_f32(os.path.join(d, "layer_2.f32"), [3.0])
        with open(os.path.join(d, "notes.txt"), "w") as f:
            f.write("not a dump\n")
        got = ld.discover_oracle_layers(d)
        self.assertEqual(sorted(got), [0, 2, 10])

    def test_hidden_stage_dumps_accepted(self):
        # The CPU tracer writes the same hidden__<tag>.f32 format as m1infer.
        d = self.path("oracle")
        os.makedirs(d)
        for l in range(3):
            write_f32(os.path.join(d, "hidden__chunk1_pos0_L%d.f32" % l), [float(l)])
        got = ld.discover_oracle_layers(d)
        self.assertEqual(sorted(got), [0, 1, 2])

    def test_hidden_stage_dumps_select_chunk_pos(self):
        d = self.path("oracle")
        os.makedirs(d)
        write_f32(os.path.join(d, "hidden__chunk1_pos0_L0.f32"), [1.0])
        write_f32(os.path.join(d, "hidden__chunk1_pos0_L1.f32"), [2.0])
        write_f32(os.path.join(d, "hidden__chunk4_pos8_L0.f32"), [3.0])
        got = ld.discover_oracle_layers(d, chunk=4, pos=8)
        self.assertEqual(sorted(got), [0])

    def test_hidden_stage_dumps_ambiguous_raises(self):
        d = self.path("oracle")
        os.makedirs(d)
        write_f32(os.path.join(d, "hidden__chunk1_pos0_L0.f32"), [1.0])
        write_f32(os.path.join(d, "hidden__chunk4_pos8_L0.f32"), [2.0])
        with self.assertRaises(ld.DumpError) as cm:
            ld.discover_oracle_layers(d)
        self.assertIn("chunk", str(cm.exception))

    def test_layer_files_take_precedence_over_hidden(self):
        d = self.path("oracle")
        os.makedirs(d)
        write_f32(os.path.join(d, "layer_5.f32"), [1.0])
        write_f32(os.path.join(d, "hidden__chunk1_pos0_L0.f32"), [2.0])
        got = ld.discover_oracle_layers(d)
        self.assertEqual(sorted(got), [5])

    def test_explicit_layer_overrides(self):
        d = self.path("oracle")
        os.makedirs(d)
        p = write_f32(self.path("other", "embd.f32"), [5.0])
        got = ld.discover_oracle_layers(d, ["0=" + p])
        self.assertEqual(sorted(got), [0])

    def test_bad_explicit_layer_raises(self):
        os.makedirs(self.path("oracle"))
        with self.assertRaises(ld.DumpError):
            ld.discover_oracle_layers(self.path("oracle"), ["zero=x.f32"])

    def test_empty_raises(self):
        os.makedirs(self.path("oracle"))
        with self.assertRaises(ld.DumpError):
            ld.discover_oracle_layers(self.path("oracle"))


class TestMetrics(unittest.TestCase):
    def test_cosine(self):
        self.assertAlmostEqual(ld.cosine([1, 2, 3], [1, 2, 3]), 1.0, places=12)
        self.assertAlmostEqual(ld.cosine([1, 2], [2, 4]), 1.0, places=12)
        self.assertAlmostEqual(ld.cosine([1, 0], [0, 1]), 0.0, places=12)
        self.assertEqual(ld.cosine([0, 0], [1, 1]), 0.0)

    def test_rel_error(self):
        self.assertAlmostEqual(ld.rel_error([1, 2], [1, 2]), 0.0)
        self.assertAlmostEqual(ld.rel_error([2, 0], [1, 0]), 1.0)

    def test_compare_series_alignment_and_first_divergence(self):
        # Oracle states at layer inputs 0..5; each transformer layer adds e1.
        o = {0: [1.0, 0.0, 0.0, 0.0]}
        for l in range(1, 6):
            o[l] = list(o[l - 1])
            o[l][1] += 1.0
        # m1 hidden L maps to oracle layer L+1. Exact through L1, then L2 adds
        # e2, and later layers apply the same update as the oracle.
        m = {0: list(o[1]), 1: list(o[2])}
        m[2] = list(o[3])
        m[2][2] += 1.0
        for l in range(3, 5):
            m[l] = list(m[l - 1])
            m[l][1] += 1.0
        res = ld.compare_series(m, o, offset=1, threshold=0.1)
        rows = {r["layer"]: r for r in res["rows"]}
        self.assertEqual(sorted(rows), [0, 1, 2, 3, 4])
        self.assertEqual(rows[0]["oracle_layer"], 1)
        self.assertAlmostEqual(rows[0]["accum_cos"], 1.0, places=6)
        self.assertIsNone(rows[0]["incr_rel"])
        self.assertAlmostEqual(rows[1]["incr_rel"], 0.0, places=6)
        self.assertGreater(rows[2]["incr_rel"], 0.5)
        self.assertAlmostEqual(rows[3]["incr_rel"], 0.0, places=6)
        self.assertEqual(res["first_diverging"], 2)
        self.assertEqual(res["peak_incremental"]["layer"], 2)

    def test_compare_series_no_divergence(self):
        o = {l: [float(l + 1), 1.0] for l in range(4)}
        m = {l: list(o[l + 1]) for l in range(3)}
        res = ld.compare_series(m, o, offset=1, threshold=0.01)
        self.assertIsNone(res["first_diverging"])
        for r in res["rows"]:
            self.assertAlmostEqual(r["accum_cos"], 1.0, places=6)

    def test_compare_series_missing_oracle_is_skipped(self):
        m = {0: [1.0, 2.0], 1: [1.0, 3.0], 5: [1.0, 4.0]}
        o = {1: [1.0, 2.0], 2: [1.0, 3.0]}
        res = ld.compare_series(m, o, offset=1, threshold=0.01)
        self.assertEqual([r["layer"] for r in res["rows"]], [0, 1])
        self.assertEqual(res["skipped"], [{"layer": 5, "oracle_layer": 6,
                                           "reason": "missing oracle layer"}])

    def test_compare_series_length_mismatch_uses_common_prefix(self):
        m = {0: [1.0, 2.0]}
        o = {1: [1.0, 2.0, 3.0]}
        res = ld.compare_series(m, o, offset=1, threshold=0.01)
        self.assertEqual(res["rows"][0]["count"], 2)
        self.assertTrue(res["warnings"])

    def test_compare_series_empty_raises(self):
        with self.assertRaises(ld.DumpError):
            ld.compare_series({}, {1: [1.0]}, offset=1)


class TestAccumulationSignature(unittest.TestCase):
    """The curve shape separates accumulation noise from a structural bug."""

    def test_f16_rounding_spreads_error_across_layers(self):
        f32 = residual_trajectory()
        f16 = residual_trajectory(round_fn=to_f16)
        res = ld.compare_series({l: f16[l] for l in range(len(f16))},
                                {l: f32[l] for l in range(len(f32))},
                                offset=0, threshold=0.01)
        rels = sorted(r["incr_rel"] for r in res["rows"]
                      if r["incr_rel"] is not None)
        median = rels[len(rels) // 2]
        self.assertGreater(median, 0.0)
        # No layer dominates: the rounding error is spread evenly, unlike a
        # structural mismatch that spikes at the layer that computes wrongly.
        self.assertLess(rels[-1], 3.0 * median)
        self.assertIsNone(res["first_diverging"])
        self.assertLess(res["rows"][-1]["accum_cos"], 1.0)

    def test_one_structural_error_is_named(self):
        f32 = residual_trajectory()
        broken = [list(v) for v in f32]
        for l in range(12, len(broken)):
            broken[l][0] += 0.5  # a persistent offset first introduced at L12
        res = ld.compare_series({l: broken[l] for l in range(len(broken))},
                                {l: f32[l] for l in range(len(f32))},
                                offset=0, threshold=0.01)
        self.assertEqual(res["first_diverging"], 12)
        self.assertEqual(res["peak_incremental"]["layer"], 12)


class TestCli(TempDirTest):
    def _fixture(self):
        # Oracle layer inputs 0..5, one transformer layer adds e1 per step.
        o = {0: [1.0, 0.0, 0.0, 0.0]}
        for l in range(1, 6):
            o[l] = list(o[l - 1])
            o[l][1] += 1.0
        od = self.path("oracle")
        os.makedirs(od)
        for l, v in o.items():
            write_f32(os.path.join(od, "layer_%d.f32" % l), v)
        m = {0: list(o[1]), 1: list(o[2])}
        m[2] = list(o[3])
        m[2][2] += 1.0
        for l in range(3, 5):
            m[l] = list(m[l - 1])
            m[l][1] += 1.0
        md = self.path("m1")
        os.makedirs(md)
        for l, v in m.items():
            write_f32(os.path.join(md, "hidden__chunk2_pos0_L%d.f32" % l), v)
        return od, md

    def test_cli_prints_curve_and_first_diverging_layer(self):
        od, md = self._fixture()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = ld.main(["--oracle", od, "--m1", md, "--threshold", "0.1"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("accum_cos", out)
        self.assertIn("incr_rel", out)
        self.assertIn("first diverging layer: L2", out)

    def test_cli_json(self):
        od, md = self._fixture()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = ld.main(["--oracle", od, "--m1", md, "--threshold", "0.1",
                          "--json"])
        self.assertEqual(rc, 0)
        obj = json.loads(buf.getvalue())
        self.assertEqual(obj["first_diverging"], 2)
        self.assertEqual(obj["offset"], 1)
        self.assertEqual(len(obj["rows"]), 5)

    def test_cli_fail_on_divergence(self):
        od, md = self._fixture()
        with contextlib.redirect_stdout(io.StringIO()):
            rc = ld.main(["--oracle", od, "--m1", md, "--threshold", "0.1",
                          "--fail-on-divergence"])
        self.assertEqual(rc, 2)

    def test_cli_missing_dir(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = ld.main(["--oracle", os.path.join(self.dir, "no"),
                          "--m1", os.path.join(self.dir, "no2")])
        self.assertEqual(rc, 1)
        self.assertIn("layer_diff", err.getvalue())


if __name__ == "__main__":
    unittest.main()
