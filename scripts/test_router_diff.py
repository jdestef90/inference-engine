#!/usr/bin/env python3
"""Unit tests for router_diff.py pure logic (stdlib unittest, no models/GPU)."""
import contextlib
import io
import json
import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import router_diff as rd  # noqa: E402


def write_f32(path, vals):
    with open(path, "wb") as f:
        f.write(struct.pack("<%df" % len(vals), *vals))
    return path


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

    def dump(self, side, pos, layer, logits, ids=None):
        d = os.path.join(self.dir, side)
        os.makedirs(d, exist_ok=True)
        tag = "chunk1_pos%d_L%d" % (pos, layer)
        write_f32(os.path.join(d, "router__%s.f32" % tag), logits)
        if ids is not None:
            write_f32(os.path.join(d, "router_ids__%s.f32" % tag), ids)


class TestSelection(TempDirTest):
    def test_top_k_descending(self):
        self.assertEqual(rd.top_k([0.1, 5.0, -1.0, 5.0], 2), [1, 3])

    def test_top_k_tie_prefers_lower_id(self):
        # Matches compute_router_topk's `a < b` tie-break.
        self.assertEqual(rd.top_k([2.0, 2.0, 2.0], 1), [0])

    def test_margin_is_kth_minus_first_rejected(self):
        self.assertAlmostEqual(rd.margin([0.0, 3.0, 1.0, 2.0], 2), 1.0)

    def test_margin_saturated(self):
        self.assertEqual(rd.margin([1.0, 2.0], 2), float("inf"))

    def test_compare_row_flip(self):
        # Seven experts are safely selected; the last slot goes to id 7 on
        # Metal (1.000 vs 0.999) and to id 8 on the CPU (0.990 vs 1.000).
        metal = [10.0] * 7 + [1.000, 0.999, -10.0]
        cpu = [10.0] * 7 + [0.990, 1.000, -10.0]
        row = rd.compare_row(metal, cpu, 8)
        self.assertIn(7, row["metal_ids"])
        self.assertIn(8, row["cpu_ids"])
        self.assertEqual(row["only_metal"], [7])
        self.assertEqual(row["only_cpu"], [8])
        self.assertAlmostEqual(row["max_abs_dlogit"], 0.01)

    def test_compare_row_no_flip_with_wide_margin(self):
        metal = [0.0] * 8 + [10.0]
        cpu = [0.0] * 8 + [10.001]
        row = rd.compare_row(metal, cpu, 8)
        self.assertEqual(row["only_metal"], [])
        self.assertEqual(row["only_cpu"], [])


class TestCli(TempDirTest):
    def _fixture(self):
        self.dump("m", 2, 29, [10.0] * 7 + [1.0, 0.9, -10.0], [0] * 8)
        self.dump("c", 2, 29, [10.0] * 7 + [1.0, 0.9, -10.0], [0] * 8)
        self.dump("m", 2, 30, [10.0] * 7 + [1.0, 0.9, -10.0], [0] * 8)
        self.dump("c", 2, 30, [10.0] * 7 + [0.8, 1.0, -10.0], [0] * 8)
        return os.path.join(self.dir, "m"), os.path.join(self.dir, "c")

    def test_cli_json(self):
        md, cd = self._fixture()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = rd.main(["--metal", md, "--cpu", cd, "--json"])
        self.assertEqual(rc, 0)
        obj = json.loads(buf.getvalue())
        self.assertEqual(obj["top_k"], 8)
        self.assertEqual(len(obj["rows"]), 2)
        flip = [r for r in obj["rows"] if r["only_metal"] or r["only_cpu"]]
        self.assertEqual(len(flip), 1)
        self.assertEqual(flip[0]["layer"], 30)

    def test_cli_filters(self):
        md, cd = self._fixture()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = rd.main(["--metal", md, "--cpu", cd, "--layer-min", "30",
                          "--json"])
        self.assertEqual(rc, 0)
        rows = json.loads(buf.getvalue())["rows"]
        self.assertEqual([r["layer"] for r in rows], [30])

    def test_cli_missing_dir(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = rd.main(["--metal", os.path.join(self.dir, "no"),
                          "--cpu", os.path.join(self.dir, "no2")])
        self.assertEqual(rc, 1)
        self.assertIn("router_diff", err.getvalue())


if __name__ == "__main__":
    unittest.main()
