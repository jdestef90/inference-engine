#!/usr/bin/env python3
"""Unit tests for stage_attribution.py pure logic (stdlib unittest, no models)."""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage_attribution as sa  # noqa: E402


class TestFamily(unittest.TestCase):
    def test_dense_qwen_layers(self):
        self.assertEqual(sa.family("prefill.L0.gdn"), "prefill.gdn")
        self.assertEqual(sa.family("decode.L31.attn"), "decode.attn")
        self.assertEqual(sa.family("prefill.embed"), "embed")
        self.assertEqual(sa.family("decode.lm_head"), "output_head")

    def test_moe_layer_substages(self):
        self.assertEqual(sa.family("moe.L4.wave1"), "moe.layer.wave1")
        self.assertEqual(sa.family("moe.L4.moe_deferred"),
                         "moe.layer.moe_deferred")
        self.assertEqual(sa.family("moe.tail"), "moe.tail")
        self.assertEqual(sa.family("moe.router"), "router")
        self.assertEqual(sa.family("moe.io_wait"), "io_wait")

    def test_qwen4_ssm_and_attention(self):
        self.assertEqual(sa.family("prefill.ssm.io_wait"), "prefill.io_wait")
        self.assertEqual(sa.family("prefill.ssm.moe_gpu"), "prefill.ssm.gpu")
        self.assertEqual(sa.family("decode.ssm.attn_gpu"), "decode.ssm.gpu")
        self.assertEqual(sa.family("prefill.attn.layer2_gpu"),
                         "prefill.attn.gpu")
        self.assertEqual(sa.family("decode.moe.io_wait"), "decode.io_wait")
        self.assertEqual(sa.family("prefill.ple_gpu"), "prefill.ple")
        self.assertEqual(sa.family("decode.ssm.expert_prepare"),
                         "decode.encode")
        self.assertEqual(sa.family("output_head.hc_mix"), "output_head")

    def test_gemma_dense_layers_and_swa(self):
        self.assertEqual(sa.family("prefill.L4.attn"), "prefill.attn")
        self.assertEqual(sa.family("decode.L4.attn_swa"), "decode.attn")
        self.assertEqual(sa.family("prefill.embed"), "embed")
        self.assertEqual(sa.family("mtp.verify.L0.attn_swa"),
                         "mtp.verify.attn")
        self.assertEqual(sa.family("mtp.verify.lm_head"),
                         "mtp.verify.lm_head")

    def test_unknown_stage_is_kept_readable(self):
        self.assertEqual(sa.family("mystery.stage"), "mystery.stage")


SAMPLE = """\
[stage] profile (total 130.0 ms)
[stage] prefill.L0.gdn                         60.0 ms   46.15%  n=1  avg=60.0 ms
[stage] decode.L0.gdn                          40.0 ms   30.77%  n=4  avg=10.0 ms
[stage] moe.L1.wave1                           20.0 ms   15.38%  n=2  avg=10.0 ms
[stage] decode.lm_head                        10.0 ms    7.69%  n=4  avg=2.5 ms
model=/tmp/m.gguf kv_type=Q8_0 prompt_n=8 predicted_n=4 prefill_ms=70.0 prompt_per_second=114.3 decode_ms=44.0 predicted_per_second=90.9 load_ms=1.0 expert_cache_hits=9 expert_cache_misses=1 expert_cache_hit_rate=0.9
"""


class TestParseLog(unittest.TestCase):
    def write(self, text):
        f = tempfile.NamedTemporaryFile("w", suffix=".log", delete=False)
        f.write(text)
        f.close()
        self.addCleanup(os.unlink, f.name)
        return f.name

    def test_families_and_summary(self):
        families, total, summary = sa.parse_log(self.write(SAMPLE))
        self.assertEqual(total, 130.0)
        self.assertEqual(families["prefill.gdn"], {"total_ms": 60.0, "n": 1})
        self.assertEqual(families["decode.gdn"], {"total_ms": 40.0, "n": 4})
        self.assertEqual(families["moe.layer.wave1"],
                         {"total_ms": 20.0, "n": 2})
        self.assertEqual(summary["predicted_n"], 4)
        self.assertAlmostEqual(summary["decode_tps"], 90.9)
        self.assertAlmostEqual(summary["expert_cache_hit_rate"], 0.9)

    def test_report_shares(self):
        report = sa.build_report(self.write(SAMPLE))
        shares = {r["family"]: r["share_pct"] for r in report["families"]}
        self.assertEqual(shares["prefill.gdn"], 46.2)
        self.assertEqual(shares["output_head"], 7.7)
        # Sorted by descending total.
        self.assertEqual(report["families"][0]["family"], "prefill.gdn")

    def test_missing_summary_is_fine(self):
        families, total, summary = sa.parse_log(
            self.write("[stage] profile (total 5.0 ms)\n"
                       "[stage] moe.tail 5.0 ms 100.00% n=1 avg=5.0 ms\n"))
        self.assertIsNone(summary)
        self.assertEqual(total, 5.0)
        self.assertEqual(families["moe.tail"], {"total_ms": 5.0, "n": 1})


if __name__ == "__main__":
    unittest.main()
