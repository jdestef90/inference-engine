#!/usr/bin/env python3
"""Unit tests for quality_eval.py (stdlib unittest, no live server/GPU)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quality_eval as qe  # noqa: E402


class TestConfigAndRequestBuilder(unittest.TestCase):
    def test_default_config_disables_thinking(self):
        cfg = qe.validate_eval_config(enable_thinking=False, max_tokens=256)
        self.assertFalse(cfg["enable_thinking"])
        self.assertEqual(cfg["max_tokens"], 256)

    def test_thinking_enabled_requires_min_1024_tokens(self):
        with self.assertRaises(ValueError):
            qe.validate_eval_config(enable_thinking=True, max_tokens=512)
        cfg = qe.validate_eval_config(enable_thinking=True, max_tokens=1024)
        self.assertTrue(cfg["enable_thinking"])
        self.assertEqual(cfg["max_tokens"], 1024)

    def test_build_chat_request_thinking_disabled_sets_both_fields(self):
        msgs = [{"role": "user", "content": "hi"}]
        req = qe.build_chat_request(
            model="qwen3.6",
            messages=msgs,
            enable_thinking=False,
            max_tokens=256,
        )
        self.assertEqual(req["model"], "qwen3.6")
        self.assertEqual(req["messages"], msgs)
        self.assertEqual(req["max_tokens"], 256)
        self.assertEqual(req["temperature"], 0.0)
        self.assertEqual(req["stream"], False)
        self.assertEqual(req["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(req["reasoning_budget"], 0)

    def test_build_chat_request_thinking_enabled_and_tools(self):
        tools = [{"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}}]
        req = qe.build_chat_request(
            model="qwen3.6",
            messages=[{"role": "user", "content": "time?"}],
            enable_thinking=True,
            max_tokens=1024,
            tools=tools,
        )
        self.assertEqual(req["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual(req["reasoning_budget"], -1)
        self.assertEqual(req["tools"], tools)

    def test_parse_bool_flag(self):
        self.assertTrue(qe.parse_bool("true"))
        self.assertTrue(qe.parse_bool("True"))
        self.assertTrue(qe.parse_bool("1"))
        self.assertFalse(qe.parse_bool("false"))
        self.assertFalse(qe.parse_bool("0"))
        with self.assertRaises(ValueError):
            qe.parse_bool("maybe")


class TestRepetitionLoopDetection(unittest.TestCase):
    def test_normal_text_is_not_a_loop(self):
        text = "def add(a, b):\n    return a + b\n"
        self.assertFalse(qe.detect_repetition_loop(text)["loop_detected"])

    def test_repeated_ngram_loop_detected(self):
        text = " ".join(["the model keeps repeating this phrase"] * 6)
        res = qe.detect_repetition_loop(text)
        self.assertTrue(res["loop_detected"])
        self.assertEqual(res["reason"], "repeated_ngram")

    def test_repeated_line_loop_detected(self):
        text = "\n".join(["print('stuck')"] * 6)
        res = qe.detect_repetition_loop(text)
        self.assertTrue(res["loop_detected"])
        self.assertEqual(res["reason"], "repeated_line")

    def test_repeated_char_run_detected(self):
        text = "Result: " + ("a" * 80)
        res = qe.detect_repetition_loop(text)
        self.assertTrue(res["loop_detected"])
        self.assertEqual(res["reason"], "repeated_char")

    def test_empty_or_short_text_is_not_a_loop(self):
        self.assertFalse(qe.detect_repetition_loop("")["loop_detected"])
        self.assertFalse(qe.detect_repetition_loop("42")["loop_detected"])

    def test_math_multiplication_and_latex_delimiters_are_not_loops(self):
        math_text = (
            "Compute $2^8$:\n"
            "$$\n"
            "2 \\times 2 \\times 2 \\times 2 \\times 2 \\times 2 \\times 2 \\times 2 = 256\n"
            "$$\n"
            "$$\n"
            "2^8 = 256\n"
            "$$\n"
            "$$\n"
            "\\text{Answer: } 256\n"
            "$$\n"
        )
        self.assertFalse(qe.detect_repetition_loop(math_text)["loop_detected"])


class TestJsonSchemaAndToolCalls(unittest.TestCase):
    SCHEMA = {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "days": {"type": "integer", "minimum": 1, "maximum": 14},
            "units": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            "include_hourly": {"type": "boolean"},
            "tags": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["city", "units"],
        "additionalProperties": False,
    }

    def test_valid_object_passes(self):
        errs = qe.validate_json_schema(
            {"city": "Boston", "days": 3, "units": "celsius", "include_hourly": False, "tags": ["wind"]},
            self.SCHEMA,
        )
        self.assertEqual(errs, [])

    def test_rejects_bool_as_integer_and_number(self):
        errs = qe.validate_json_schema({"city": "Boston", "days": True, "units": "celsius"}, self.SCHEMA)
        self.assertTrue(any("integer" in e for e in errs), errs)
        num_errs = qe.validate_json_schema(False, {"type": "number"})
        self.assertTrue(any("number" in e for e in num_errs), num_errs)

    def test_rejects_missing_required_unexpected_key_and_bad_enum(self):
        errs = qe.validate_json_schema({"city": "Boston", "units": "kelvin", "extra": 1}, self.SCHEMA)
        self.assertTrue(any("enum" in e for e in errs), errs)
        self.assertTrue(any("unexpected" in e for e in errs), errs)
        errs_req = qe.validate_json_schema({"city": "Boston"}, self.SCHEMA)
        self.assertTrue(any("required" in e for e in errs_req), errs_req)

    def test_rejects_out_of_range_and_bad_array_item(self):
        errs = qe.validate_json_schema(
            {"city": "Boston", "units": "celsius", "days": 0, "tags": ["ok", 123]},
            self.SCHEMA,
        )
        self.assertTrue(any("minimum" in e for e in errs), errs)
        self.assertTrue(any("string" in e for e in errs), errs)

    def test_tool_call_task_count_and_multi_turn(self):
        self.assertGreaterEqual(len(qe.TOOL_CALL_TASKS), 15)
        self.assertLessEqual(len(qe.TOOL_CALL_TASKS), 20)
        for task in qe.TOOL_CALL_TASKS:
            self.assertGreaterEqual(len(task["messages"]), 3)
            self.assertTrue(task["tools"])
            self.assertIn("expected_tool", task)

    def test_score_tool_call_from_openai_tool_calls(self):
        task = qe.TOOL_CALL_TASKS[0]
        msg = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": task["expected_tool"],
                        "arguments": '{"path": "src/server/server.cpp", "start_line": 1, "end_line": 50}',
                    },
                }
            ],
        }
        res = qe.score_tool_call_task(task, msg)
        self.assertTrue(res["passed"], res)
        self.assertTrue(res["schema_valid"], res)

    def test_score_tool_call_from_fenced_json_and_rejects_invalid_json(self):
        task = qe.TOOL_CALL_TASKS[0]
        fenced = (
            '```json\n'
            f'{{"name": "{task["expected_tool"]}", "arguments": {{"path": "README.md", "start_line": 1, "end_line": 10}}}}\n'
            '```'
        )
        res = qe.score_tool_call_task(task, {"role": "assistant", "content": fenced})
        self.assertTrue(res["passed"], res)
        bad = qe.score_tool_call_task(task, {"role": "assistant", "content": "{not json"})
        self.assertFalse(bad["passed"])
        self.assertFalse(bad["schema_valid"])


class TestCodingSuite(unittest.TestCase):
    def test_coding_task_count_within_spec(self):
        self.assertGreaterEqual(len(qe.CODING_TASKS), 20)
        self.assertLessEqual(len(qe.CODING_TASKS), 30)
        ids = [t["id"] for t in qe.CODING_TASKS]
        self.assertEqual(len(ids), len(set(ids)))

    def test_extract_python_code_fenced_and_raw(self):
        fenced = "Sure!\n```python\ndef add(a, b):\n    return a + b\n```\nDone."
        self.assertEqual(qe.extract_python_code(fenced), "def add(a, b):\n    return a + b")
        raw = "def sub(a, b):\n    return a - b\n"
        self.assertEqual(qe.extract_python_code(raw), "def sub(a, b):\n    return a - b")

    def test_score_coding_task_pass_fail_and_timeout(self):
        task = qe.CODING_TASKS[0]
        good_code = "```python\ndef reverse_words(s):\n    return ' '.join(reversed(s.split()))\n```"
        res_ok = qe.score_coding_task(task, good_code)
        self.assertTrue(res_ok["passed"], res_ok)

        bad_code = "```python\ndef reverse_words(s):\n    return s\n```"
        res_bad = qe.score_coding_task(task, bad_code)
        self.assertFalse(res_bad["passed"])

        loop_code = "```python\ndef reverse_words(s):\n    while True: pass\n```"
        res_to = qe.score_coding_task(task, loop_code, timeout_s=0.3)
        self.assertFalse(res_to["passed"])
        self.assertIn("timeout", res_to["error"].lower())


class TestMathAndRetrievalSuites(unittest.TestCase):
    def test_math_tasks_scoring(self):
        self.assertGreaterEqual(len(qe.MATH_TASKS), 10)
        task = qe.MATH_TASKS[0]
        self.assertTrue(qe.score_math_task(task, f"The final answer is {task['answer']}.")["passed"])
        self.assertTrue(qe.score_math_task(task, f"FINAL: {task['answer']}")["passed"])
        self.assertFalse(qe.score_math_task(task, "The final answer is 999999.")["passed"])

    def test_math_handles_commas_and_decimals(self):
        task = {"id": "m_tmp", "prompt": "x", "answer": 1250.5, "tolerance": 1e-3}
        self.assertTrue(qe.score_math_task(task, "Answer: 1,250.50")["passed"])
        self.assertFalse(qe.score_math_task(task, "Answer: 1,250.00")["passed"])

    def test_retrieval_prompt_is_approx_4k_tokens_and_contains_needle(self):
        self.assertGreaterEqual(len(qe.RETRIEVAL_TASKS), 4)
        for task in qe.RETRIEVAL_TASKS:
            prompt = qe.build_retrieval_prompt(task)
            # ~4 chars per token -> 4K tokens is roughly 15K-20K chars.
            self.assertGreaterEqual(len(prompt), 14000)
            self.assertIn(task["needle"], prompt)

    def test_score_retrieval_task(self):
        task = qe.RETRIEVAL_TASKS[0]
        self.assertTrue(qe.score_retrieval_task(task, f"The code is {task['answer']}.")["passed"])
        self.assertFalse(qe.score_retrieval_task(task, "I could not find the code.")["passed"])


class TestRunnerComparisonAndReport(unittest.TestCase):
    def _mock_complete(self, fail_math=False, bad_tool_schema=False, inject_loop=False):
        def complete(payload):
            self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
            self.assertEqual(payload["reasoning_budget"], 0)
            if payload.get("tools"):
                fn_name = payload["tools"][0]["function"]["name"]
                if bad_tool_schema:
                    args = "{}"
                elif fn_name == "read_file":
                    args = '{"path": "a.py", "start_line": 1, "end_line": 10}'
                elif fn_name == "run_tests":
                    args = '{"target": "t", "suite": "unit", "verbose": true}'
                else:
                    args = "{}"
                return {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {"type": "function", "function": {"name": fn_name, "arguments": args}}
                                ],
                            }
                        }
                    ]
                }
            prompt = payload["messages"][-1]["content"]
            if "reverse_words" in prompt:
                content = "```python\ndef reverse_words(s):\n    return ' '.join(reversed(s.split()))\n```"
                if inject_loop:
                    content += "\n" + "\n".join(["# loop"] * 6)
                return {"choices": [{"message": {"role": "assistant", "content": content}}]}
            if "is_palindrome" in prompt:
                return {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "```python\ndef is_palindrome(s):\n    t = ''.join(c.lower() for c in s if c.isalnum())\n    return t == t[::-1]\n```",
                            }
                        }
                    ]
                }
            if "7x - 15 = 34" in prompt:
                ans = "999" if fail_math else "7"
                return {"choices": [{"message": {"role": "assistant", "content": f"Answer: {ans}"}}]}
            if "Falcon" in prompt:
                return {"choices": [{"message": {"role": "assistant", "content": "FALCON-7391-OMEGA"}}]}
            return {"choices": [{"message": {"role": "assistant", "content": "unknown"}}]}

        return complete

    def test_evaluate_suite_and_compare_pass(self):
        base = qe.evaluate_suite(
            model="qwen3.6-base",
            complete_fn=self._mock_complete(),
            enable_thinking=False,
            max_tokens=256,
            suites=("coding", "tool_call", "math", "retrieval"),
            limit=1,
        )
        cand = qe.evaluate_suite(
            model="qwen3.6-k5",
            complete_fn=self._mock_complete(),
            enable_thinking=False,
            max_tokens=256,
            suites=("coding", "tool_call", "math", "retrieval"),
            limit=1,
        )
        comp = qe.compare_reports(base, cand)
        self.assertTrue(comp["all_gates_passed"], comp)
        md = qe.render_markdown_report(cand, comp)
        self.assertIn("qwen3.6-k5", md)
        self.assertIn("PASS", md)

    def test_compare_catches_spec_274_gate_failures(self):
        base = qe.evaluate_suite(
            model="base",
            complete_fn=self._mock_complete(),
            suites=("coding", "tool_call", "math", "retrieval"),
            limit=1,
        )
        cand = qe.evaluate_suite(
            model="cand",
            complete_fn=self._mock_complete(fail_math=True, bad_tool_schema=True, inject_loop=True),
            suites=("coding", "tool_call", "math", "retrieval"),
            limit=1,
        )
        comp = qe.compare_reports(base, cand)
        self.assertFalse(comp["all_gates_passed"])
        self.assertFalse(comp["gates"]["tool_call_schema_100"]["passed"])
        self.assertFalse(comp["gates"]["math_retrieval_drop_le_3pct"]["passed"])
        self.assertFalse(comp["gates"]["zero_repetition_loops"]["passed"])

    def test_cli_dry_run_and_low_thinking_guard(self):
        rc_ok = qe.main(["--dry-run", "--model", "qwen3.6", "--enable-thinking", "false"])
        self.assertEqual(rc_ok, 0)
        rc_bad = qe.main(["--dry-run", "--model", "qwen3.6", "--enable-thinking", "true", "--max-tokens", "256"])
        self.assertNotEqual(rc_bad, 0)


if __name__ == "__main__":
    unittest.main()
