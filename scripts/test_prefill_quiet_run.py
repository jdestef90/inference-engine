#!/usr/bin/env python3
"""Unit tests for scripts/prefill_quiet_run.py."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import prefill_quiet_run as pqr


class TestPrefillQuietRun(unittest.TestCase):
    def test_parse_swapusage_mib(self) -> None:
        line = "vm.swapusage: total = 1024.00M  used = 204.81M  free = 819.19M  (encrypted)"
        self.assertAlmostEqual(pqr.parse_swapusage_mib(line), 204.81)
        self.assertAlmostEqual(pqr.parse_swapusage_mib("used = 1.50G"), 1536.0)
        self.assertAlmostEqual(pqr.parse_swapusage_mib("used = 512K"), 0.5)
        self.assertIsNone(pqr.parse_swapusage_mib("unparseable"))

    def test_prompt_suite_deterministic_and_distinct(self) -> None:
        s1 = pqr.build_prompt_suite()
        s2 = pqr.build_prompt_suite()
        self.assertEqual(s1, s2)
        expected = {
            "cold_64",
            "cold_256",
            "cold_1024",
            "cold_4096",
            "warm_base_1024",
            "warm_suffix_64",
            "warm_suffix_256",
        }
        self.assertEqual(set(s1.keys()), expected)
        # Warm suffixes must share the exact warm_base_1024 system message.
        base_sys = s1["warm_base_1024"]["messages"][0]["content"]
        self.assertEqual(s1["warm_suffix_64"]["messages"][0]["content"], base_sys)
        self.assertEqual(s1["warm_suffix_256"]["messages"][0]["content"], base_sys)
        # Cold prompts must not share a leading prefix with each other.
        cold_headers = {
            s1[k]["prompt"][:36]
            for k in ("cold_64", "cold_256", "cold_1024", "cold_4096")
        }
        self.assertEqual(len(cold_headers), 4)

    def test_parse_stage_profile_qwen4_and_qwen36(self) -> None:
        sample = """
[stage] profile (total 1200.500 ms)
[stage] prefill.ssm.io_wait               100.250 ms    8.35%  n=30  avg=3.342 ms
[stage] prefill.ssm.moe_gpu               300.000 ms   24.99%  n=30  avg=10.000 ms
[stage] prefill.ssm.attn_gpu              250.000 ms   20.82%  n=30  avg=8.333 ms
[stage] prefill.attn.layer1_gpu           180.000 ms   14.99%  n=10  avg=18.000 ms
[stage] prefill.attn.layer2_gpu           120.000 ms   10.00%  n=10  avg=12.000 ms
[stage] prefill.ple_gather_wait            40.000 ms    3.33%  n=1   avg=40.000 ms
[stage] moe.prefill_attn_gpu              150.000 ms   12.49%  n=40  avg=3.750 ms
[stage] moe.L0.attn                        10.000 ms    0.83%  n=1   avg=10.000 ms
[stage] moe.L0.joined_attn                 15.000 ms    1.25%  n=1   avg=15.000 ms
[stage] moe.L0.event_wait                  25.000 ms    2.08%  n=1   avg=25.000 ms
[stage] moe.L0.joined_moe                  30.000 ms    2.50%  n=1   avg=30.000 ms
[stage] moe.L0.moe_deferred                45.000 ms    3.75%  n=1   avg=45.000 ms
[stage] prefill.ssm.moe_encode              2.000 ms    0.17%  n=30  avg=0.067 ms
[stage] prefill.ssm.shexp_gate_up_encode    3.000 ms    0.25%  n=30  avg=0.100 ms
[stage] moe.prefill_wave_io_wait           60.250 ms    5.02%  n=40  avg=1.506 ms
[stage] output_head.lm_head                 7.000 ms    0.58%  n=1   avg=7.000 ms
[stage] dispatch                       waits=82  encoders=120  tokens=1
"""
        parsed = pqr.parse_stage_profile(sample)
        self.assertAlmostEqual(parsed["profile_total_ms"], 1200.5)
        self.assertEqual(parsed["dispatch"], {"waits": 82, "encoders": 120, "tokens": 1})
        self.assertAlmostEqual(parsed["buckets_ms"]["nvme_expert_wait"], 185.5)
        # moe.L0.moe_deferred (45 ms) is excluded because joined_moe is present;
        # ssm.moe_encode (2) + ssm.shexp_gate_up_encode (3) fold into moe_gather_gemm_ffn.
        self.assertAlmostEqual(parsed["buckets_ms"]["moe_gather_gemm_ffn"], 455.0)
        self.assertAlmostEqual(parsed["buckets_ms"]["gdn_ssm_and_dense"], 250.0)
        self.assertAlmostEqual(parsed["buckets_ms"]["attn_indexer_and_dense"], 180.0)
        self.assertAlmostEqual(parsed["buckets_ms"]["gdn_attn_and_dense"], 175.0)
        self.assertAlmostEqual(parsed["buckets_ms"]["ple"], 40.0)
        self.assertAlmostEqual(parsed["buckets_ms"]["embed_tail_lm_head"], 7.0)

    def test_compare_parity(self) -> None:
        base = {
            "models": {
                "qwen4": {
                    "unprofiled_cases": {
                        "cold_64": {"parity_sha256": "aaaa"},
                        "warm_base_1024": {"parity_sha256": None},
                    }
                }
            }
        }
        same = {
            "models": {
                "qwen4": {
                    "unprofiled_cases": {
                        "cold_64": {"parity_sha256": "aaaa"},
                        "warm_base_1024": {"parity_sha256": None},
                    }
                }
            }
        }
        diff = {
            "models": {
                "qwen4": {
                    "unprofiled_cases": {
                        "cold_64": {"parity_sha256": "bbbb"},
                    }
                }
            }
        }
        ok, errs = pqr.compare_parity(base, same)
        self.assertTrue(ok)
        self.assertEqual(errs, [])
        ok2, errs2 = pqr.compare_parity(base, diff)
        self.assertFalse(ok2)
        self.assertEqual(len(errs2), 1)

    def test_build_opencode_config(self) -> None:
        cfg = pqr.build_opencode_config("http://127.0.0.1:10099", "qwen4", 131072)
        self.assertEqual(cfg["model"], "local/qwen4")
        local = cfg["providers"]["local"]
        self.assertEqual(local["settings"]["baseURL"], "http://127.0.0.1:10099/v1")
        self.assertEqual(local["models"]["qwen4"]["modelID"], "Qwen4-35B-A3B-UD-IQ4_NL")
        self.assertEqual(local["models"]["qwen4"]["limit"]["context"], 131072)

    def test_extract_opencode_metrics(self) -> None:
        import json
        import sqlite3
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".db") as f:
            conn = sqlite3.connect(f.name)
            conn.execute(
                "CREATE TABLE session_v2 (id TEXT PRIMARY KEY, title TEXT, "
                "tokens_input INT, tokens_output INT, tokens_reasoning INT, "
                "tokens_cache_read INT, time_created INT, time_updated INT, idle_outcome TEXT)"
            )
            conn.execute(
                "CREATE TABLE session_message (session_id TEXT, seq INT, type TEXT, data TEXT)"
            )
            conn.execute(
                "INSERT INTO session_v2 VALUES (?,?,?,?,?,?,?,?,?)",
                ("ses_test", "Quiet run test", 9000, 300, 0, 7500, 1000, 5000, "completed"),
            )
            turns = [
                (
                    1,
                    {
                        "time": {"created": 1000, "firstToken": 101000, "completed": 121000},
                        "tokens": {"input": 7000, "output": 100, "reasoning": 0, "cache": {"read": 0}},
                        "finish": "tool-calls",
                    },
                ),
                (
                    2,
                    {
                        "time": {"created": 122000, "firstToken": 222000, "completed": 262000},
                        "tokens": {"input": 2000, "output": 200, "reasoning": 0, "cache": {"read": 7500}},
                        "finish": "stop",
                    },
                ),
            ]
            for seq, payload in turns:
                conn.execute(
                    "INSERT INTO session_message VALUES (?,?,?,?)",
                    ("ses_test", seq, "assistant", json.dumps(payload)),
                )
            conn.commit()
            conn.close()

            res = pqr.extract_opencode_metrics(f.name)
            self.assertEqual(res["session_id"], "ses_test")
            self.assertEqual(res["status"], "completed")
            s = res["summary"]
            self.assertEqual(s["turn_count"], 2)
            self.assertEqual(s["tool_call_turns"], 1)
            self.assertEqual(s["error_turns"], 0)
            self.assertAlmostEqual(s["cold_prefill_tps"], 70.0, places=2)
            self.assertAlmostEqual(s["warm_prefill_tps_median"], 20.0, places=2)
            self.assertAlmostEqual(s["decode_tps_median"], 5.0, places=2)
            self.assertAlmostEqual(s["ttft_ms_max"], 100000.0, places=1)
            self.assertAlmostEqual(s["cache_reuse_ratio"], 7500 / 16500, places=4)

    def test_parse_server_request_logs(self) -> None:
        log = """
level=info msg="listening host=127.0.0.1 port=10099 models=1"
level=info msg="request method=stream path=/v1/chat/completions model=Qwen4-35B-A3B-UD-IQ4_NL prompt_tokens=6248 prompt_n=6248 cache_n=0 prompt_ms=80000.5 prefix_restore_ms=0.0 predicted_n=66 finish=tool_calls"
level=info msg="request method=stream path=/v1/chat/completions model=Qwen4-35B-A3B-UD-IQ4_NL prompt_tokens=480 prompt_n=480 cache_n=0 prompt_ms=6100.2 prefix_restore_ms=0.0 predicted_n=8 finish=stop"
level=info msg="request method=stream path=/v1/chat/completions model=Qwen4-35B-A3B-UD-IQ4_NL prompt_tokens=14248 prompt_n=8000 cache_n=6248 prompt_ms=95000.0 prefix_restore_ms=12.4 predicted_n=10 finish=aborted"
"""
        reqs, summary = pqr.parse_server_request_logs(log)
        self.assertEqual(len(reqs), 3)
        self.assertEqual(reqs[0]["prompt_tokens"], 6248)
        self.assertEqual(reqs[0]["prompt_n"], 6248)
        self.assertEqual(reqs[0]["cache_n"], 0)
        self.assertEqual(reqs[0]["finish"], "tool_calls")
        self.assertAlmostEqual(reqs[2]["prefix_restore_ms"], 12.4)
        self.assertEqual(reqs[2]["cache_n"], 6248)
        self.assertEqual(reqs[2]["finish"], "aborted")
        self.assertEqual(summary["request_count"], 3)
        self.assertEqual(summary["warm_request_count"], 1)
        self.assertEqual(summary["aborted_request_count"], 1)
        self.assertEqual(summary["total_prompt_n"], 14728)
        self.assertEqual(summary["total_cache_n"], 6248)
        self.assertAlmostEqual(
            summary["cache_reuse_ratio"], 6248 / (14728 + 6248), places=4
        )
        self.assertEqual(summary["max_cache_n"], 6248)

    def test_parse_server_request_logs_empty(self) -> None:
        reqs, summary = pqr.parse_server_request_logs("")
        self.assertEqual(reqs, [])
        self.assertEqual(summary["request_count"], 0)
        self.assertEqual(summary["cache_reuse_ratio"], 0.0)


if __name__ == "__main__":
    unittest.main()
