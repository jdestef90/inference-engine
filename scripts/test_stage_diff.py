#!/usr/bin/env python3
"""Unit tests for stage_diff.py pure logic (stdlib unittest, no models/GPU)."""
import contextlib
import io
import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage_diff as sd  # noqa: E402


def write_f32(vals):
    f = tempfile.NamedTemporaryFile(suffix=".f32", delete=False)
    f.write(struct.pack("<%df" % len(vals), *vals))
    f.close()
    return f.name


class TestReadF32(unittest.TestCase):
    def test_roundtrip(self):
        path = write_f32([1.0, -2.5, 0.0, 3.25])
        try:
            self.assertEqual(sd.read_f32(path), [1.0, -2.5, 0.0, 3.25])
        finally:
            os.unlink(path)


class TestDiffStats(unittest.TestCase):
    def test_identical(self):
        st = sd.diff_stats([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
        self.assertEqual(st["count"], 3)
        self.assertAlmostEqual(st["cosine"], 1.0, places=12)
        self.assertEqual(st["max_abs"], 0.0)
        self.assertEqual(st["mean_abs"], 0.0)

    def test_scale_invariant_cosine(self):
        st = sd.diff_stats([1.0, 2.0, 3.0], [2.0, 4.0, 6.0])
        self.assertAlmostEqual(st["cosine"], 1.0, places=12)
        self.assertAlmostEqual(st["max_abs"], 3.0, places=12)

    def test_worst_sorted_and_limited(self):
        a = [0.0] * 10
        b = [0.0] * 10
        b[3] = 1.0
        b[7] = -5.0
        b[1] = 2.0
        st = sd.diff_stats(a, b, top=2)
        self.assertEqual([w[0] for w in st["worst"]], [7, 1])
        self.assertAlmostEqual(st["worst"][0][3], 5.0)

    def test_mismatched_lengths_use_min(self):
        st = sd.diff_stats([1.0, 2.0], [1.0, 2.0, 3.0])
        self.assertEqual(st["count"], 2)
        self.assertEqual(st["len_a"], 2)
        self.assertEqual(st["len_b"], 3)

    def test_empty_inputs(self):
        st = sd.diff_stats([], [])
        self.assertEqual(st["count"], 0)
        self.assertEqual(st["cosine"], 0.0)


class TestCli(unittest.TestCase):
    def test_cli_prints_report(self):
        pa = write_f32([1.0, 2.0, 3.0])
        pb = write_f32([1.0, 2.5, 3.0])
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                rc = sd.main([pa, pb])
        finally:
            os.unlink(pa)
            os.unlink(pb)
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("cosine", out)
        self.assertIn("max_abs", out)

    def test_cli_json_output(self):
        pa = write_f32([1.0, 2.0])
        pb = write_f32([1.0, 4.0])
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                rc = sd.main([pa, pb, "--json"])
        finally:
            os.unlink(pa)
            os.unlink(pb)
        self.assertEqual(rc, 0)
        import json
        st = json.loads(buf.getvalue())
        self.assertEqual(st["count"], 2)
        self.assertAlmostEqual(st["max_abs"], 2.0)

    def test_cli_missing_file(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = sd.main(["/nonexistent/a.f32", "/nonexistent/b.f32"])
        self.assertNotEqual(rc, 0)
        self.assertIn("stage_diff", err.getvalue())


if __name__ == "__main__":
    unittest.main()
