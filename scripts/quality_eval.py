#!/usr/bin/env python3
"""enable_thinking-aware quality evaluation harness for m1infer (issue #310).

Zero-dependency stdlib Python 3. Gates controlled-approximation speed levers
(e.g., opt-in MoE active-expert pruning from Spec #274) against an
OpenAI-compatible ``/v1/chat/completions`` endpoint across:

  coding       24 deterministic Python coding tasks verified in an isolated
               subprocess with a timeout.
  tool_call    16 multi-turn JSON tool-call prompts with strict JSON schema
               validation (exact types, required fields, enums, and
               additionalProperties: false).
  math         10 deterministic math accuracy checks.
  retrieval    4 4K-context needle-in-a-haystack retrieval checks.
  repetition   Degenerate repetition-loop detection across all generated text.

Spec #274 Acceptance Bars (candidate vs. baseline):
  - Coding drop <= 2% (0.02)
  - Tool-call valid JSON schema == 100% (1.0)
  - Math + 4K-context drop <= 3% (0.03)
  - 0 repetition loops

Why ``enable_thinking`` matters (issue #263):
  Models like Qwen3.6 default to thinking mode and can spend 128-512 token
  budgets entirely inside ``reasoning_content``. This harness defaults to
  ``enable_thinking=false`` (sending both ``chat_template_kwargs.enable_thinking``
  and ``reasoning_budget: 0`` for compatibility with llama-server and
  ``m1infer serve``) and rejects ``max_tokens < 1024`` when thinking is enabled.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable

MIN_THINKING_MAX_TOKENS = 1024
DEFAULT_MAX_TOKENS = 512
DEFAULT_TIMEOUT_S = 120.0
DEFAULT_CODE_TIMEOUT_S = 5.0

# Spec #274 acceptance bars
MAX_CODING_DROP = 0.02
REQUIRED_TOOL_CALL_SCHEMA_RATE = 1.0
MAX_MATH_RETRIEVAL_DROP = 0.03
MAX_REPETITION_LOOPS = 0


def parse_bool(value: str | bool) -> bool:
    """Parse CLI boolean values ('true'/'false'/'1'/'0'/'yes'/'no')."""
    if isinstance(value, bool):
        return value
    norm = str(value).strip().lower()
    if norm in ("true", "1", "yes", "on"):
        return True
    if norm in ("false", "0", "no", "off"):
        return False
    raise ValueError(f"invalid boolean value {value!r}; expected true or false")


def validate_eval_config(
    enable_thinking: bool = False,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    allow_low_thinking_tokens: bool = False,
) -> dict[str, Any]:
    """Validate thinking/token-budget settings against the #263 guard."""
    if max_tokens <= 0:
        raise ValueError(f"max_tokens must be positive, got {max_tokens}")
    warnings: list[str] = []
    if enable_thinking and max_tokens < MIN_THINKING_MAX_TOKENS:
        msg = (
            f"enable_thinking=true requires max_tokens >= {MIN_THINKING_MAX_TOKENS} "
            f"(got {max_tokens}) so reasoning_content does not exhaust the answer budget "
            "(see #263)"
        )
        if not allow_low_thinking_tokens:
            raise ValueError(msg)
        warnings.append(msg)
    return {
        "enable_thinking": bool(enable_thinking),
        "max_tokens": int(max_tokens),
        "warnings": warnings,
    }


def build_chat_request(
    model: str,
    messages: list[dict[str, Any]],
    enable_thinking: bool = False,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    tools: list[dict[str, Any]] | None = None,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Build an OpenAI-compatible /v1/chat/completions payload."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
        # m1infer serve uses reasoning_budget: 0 to disable thinking, -1 for unlimited.
        "reasoning_budget": -1 if enable_thinking else 0,
    }
    if tools is not None:
        payload["tools"] = tools
    return payload


# --------------------------------------------------------------------------
# Repetition-loop detection
# --------------------------------------------------------------------------
def detect_repetition_loop(
    text: str,
    ngram_size: int = 5,
    min_ngram_repeats: int = 5,
    min_line_repeats: int = 5,
    min_char_run: int = 40,
) -> dict[str, Any]:
    """Detect degenerate looping output via repeated lines, word n-grams, or char runs."""
    if not text:
        return {"loop_detected": False, "reason": None, "detail": ""}

    # 1. Repeated non-empty lines
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= min_line_repeats:
        counts: dict[str, int] = {}
        for ln in lines:
            counts[ln] = counts.get(ln, 0) + 1
            if counts[ln] >= min_line_repeats:
                return {
                    "loop_detected": True,
                    "reason": "repeated_line",
                    "detail": f"line repeated {counts[ln]}x: {ln[:80]!r}",
                }

    # 2. Repeated word n-grams
    words = text.split()
    if len(words) >= ngram_size * min_ngram_repeats:
        gram_counts: dict[tuple[str, ...], int] = {}
        for i in range(len(words) - ngram_size + 1):
            gram = tuple(words[i : i + ngram_size])
            c = gram_counts.get(gram, 0) + 1
            gram_counts[gram] = c
            if c >= min_ngram_repeats:
                return {
                    "loop_detected": True,
                    "reason": "repeated_ngram",
                    "detail": f"{ngram_size}-gram repeated {c}x: {' '.join(gram)[:80]!r}",
                }

    # 3. Degenerate single-character run (ignore whitespace and separator chars like - or =)
    m = re.search(r"([^\s\-=_*#])\1{" + str(min_char_run - 1) + r",}", text)
    if m:
        ch = m.group(1)
        run_len = len(m.group(0))
        return {
            "loop_detected": True,
            "reason": "repeated_char",
            "detail": f"char {ch!r} repeated {run_len}x",
        }

    return {"loop_detected": False, "reason": None, "detail": ""}


# --------------------------------------------------------------------------
# Strict JSON schema validation & multi-turn tool-call suite (16 tasks)
# --------------------------------------------------------------------------
def _check_json_type(value: Any, expected: str) -> bool:
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "null":
        return value is None
    return False


def validate_json_schema(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Strict pure-stdlib JSON schema validator for tool-call arguments."""
    errors: list[str] = []
    if not isinstance(schema, dict):
        return [f"{path}: schema must be an object"]

    expected_type = schema.get("type")
    if isinstance(expected_type, str):
        if not _check_json_type(value, expected_type):
            errors.append(f"{path}: expected type {expected_type}, got {type(value).__name__}")
            return errors
    elif isinstance(expected_type, list):
        if not any(_check_json_type(value, t) for t in expected_type):
            errors.append(f"{path}: expected one of types {expected_type}, got {type(value).__name__}")
            return errors

    if "enum" in schema:
        allowed = schema["enum"]
        # Match both value and exact bool/int distinction.
        if not any(value == a and type(value) is type(a) for a in allowed):
            errors.append(f"{path}: value {value!r} not in enum {allowed!r}")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: value {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: value {value} > maximum {schema['maximum']}")

    if isinstance(value, dict):
        props = schema.get("properties") or {}
        for req in schema.get("required") or []:
            if req not in value:
                errors.append(f"{path}: missing required key {req!r}")
        if schema.get("additionalProperties") is False:
            for k in value:
                if k not in props:
                    errors.append(f"{path}: unexpected key {k!r}")
        for k, prop_schema in props.items():
            if k in value:
                errors.extend(validate_json_schema(value[k], prop_schema, f"{path}.{k}"))

    if isinstance(value, list) and "items" in schema:
        item_schema = schema["items"]
        for i, item in enumerate(value):
            errors.extend(validate_json_schema(item, item_schema, f"{path}[{i}]"))

    return errors


def _extract_json_blob(text: str) -> str | None:
    if not text:
        return None
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if m:
        return m.group(1).strip()
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped
    # Fall back to first {...} object span.
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        return stripped[start : end + 1]
    return None


def extract_tool_call(message: dict[str, Any]) -> tuple[str | None, Any, str | None]:
    """Extract (tool_name, parsed_arguments, error) from an assistant message."""
    if not isinstance(message, dict):
        return None, None, "assistant message is not an object"

    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        first = tool_calls[0]
        fn = first.get("function") if isinstance(first, dict) else None
        if not isinstance(fn, dict):
            return None, None, "tool_calls[0].function is missing"
        name = fn.get("name")
        raw_args = fn.get("arguments")
        if isinstance(raw_args, dict):
            return name, raw_args, None
        if not isinstance(raw_args, str):
            return name, None, f"tool_calls[0].function.arguments must be JSON string, got {type(raw_args).__name__}"
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError as exc:
            return name, None, f"invalid JSON in tool_calls[0].function.arguments: {exc}"
        return name, parsed, None

    content = message.get("content") or ""
    blob = _extract_json_blob(content)
    if blob is None:
        return None, None, "no tool_calls or JSON object found in assistant response"
    try:
        parsed = json.loads(blob)
    except json.JSONDecodeError as exc:
        return None, None, f"invalid JSON in content: {exc}"
    if not isinstance(parsed, dict):
        return None, None, "parsed JSON tool call must be an object"
    name = parsed.get("name")
    args = parsed.get("arguments")
    if not isinstance(name, str) or "arguments" not in parsed:
        return None, None, "JSON content must contain 'name' (str) and 'arguments'"
    return name, args, None


def _make_tool_def(name: str, description: str, parameters: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    }


def _tc_task(
    task_id: str,
    tool_def: dict[str, Any],
    messages: list[dict[str, Any]],
    arg_checks: dict[str, Any] | None = None,
) -> dict[str, Any]:
    fn = tool_def["function"]
    return {
        "id": task_id,
        "tools": [tool_def],
        "messages": messages,
        "expected_tool": fn["name"],
        "schema": fn["parameters"],
        "arg_checks": arg_checks or {},
    }


_TOOL_READ_FILE = _make_tool_def(
    "read_file",
    "Read a line range from a workspace file.",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "start_line": {"type": "integer", "minimum": 1},
            "end_line": {"type": "integer", "minimum": 1},
        },
        "required": ["path", "start_line", "end_line"],
        "additionalProperties": False,
    },
)
_TOOL_RUN_TESTS = _make_tool_def(
    "run_tests",
    "Run a unit test suite with optional filter.",
    {
        "type": "object",
        "properties": {
            "target": {"type": "string"},
            "suite": {"type": "string", "enum": ["unit", "integration", "parity"]},
            "verbose": {"type": "boolean"},
        },
        "required": ["target", "suite"],
        "additionalProperties": False,
    },
)
_TOOL_GIT_DIFF = _make_tool_def(
    "git_diff",
    "Show git diff between two refs.",
    {
        "type": "object",
        "properties": {
            "base": {"type": "string"},
            "head": {"type": "string"},
            "stat_only": {"type": "boolean"},
        },
        "required": ["base", "head"],
        "additionalProperties": False,
    },
)
_TOOL_SEARCH_CODE = _make_tool_def(
    "search_code",
    "Search repository text using regex or literal query.",
    {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "path_glob": {"type": "string"},
            "case_sensitive": {"type": "boolean"},
        },
        "required": ["query"],
        "additionalProperties": False,
    },
)
_TOOL_SET_CONFIG = _make_tool_def(
    "set_runtime_flag",
    "Set an opt-in runtime flag for benchmarking.",
    {
        "type": "object",
        "properties": {
            "flag": {"type": "string", "enum": ["moe_top_k", "moe_top_p", "kv_type"]},
            "value": {"type": "number"},
            "decode_only": {"type": "boolean"},
        },
        "required": ["flag", "value", "decode_only"],
        "additionalProperties": False,
    },
)
_TOOL_CREATE_ISSUE = _make_tool_def(
    "create_issue",
    "Create a GitHub issue with labels.",
    {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "labels": {"type": "array", "items": {"type": "string"}},
            "priority": {"type": "string", "enum": ["low", "medium", "high"]},
        },
        "required": ["title", "labels", "priority"],
        "additionalProperties": False,
    },
)
_TOOL_GET_WEATHER = _make_tool_def(
    "get_weather",
    "Fetch weather forecast for a city.",
    {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "days": {"type": "integer", "minimum": 1, "maximum": 14},
            "units": {"type": "string", "enum": ["celsius", "fahrenheit"]},
        },
        "required": ["city", "days", "units"],
        "additionalProperties": False,
    },
)
_TOOL_SQL_QUERY = _make_tool_def(
    "sql_query",
    "Run a read-only SQL query with row limit.",
    {
        "type": "object",
        "properties": {
            "sql": {"type": "string"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 1000},
            "read_only": {"type": "boolean"},
        },
        "required": ["sql", "limit", "read_only"],
        "additionalProperties": False,
    },
)

TOOL_CALL_TASKS: list[dict[str, Any]] = [
    _tc_task(
        "tc_01_read_file_lines",
        _TOOL_READ_FILE,
        [
            {"role": "system", "content": "Always call the requested tool with strict JSON arguments."},
            {"role": "user", "content": "I'm debugging src/server/server.cpp."},
            {"role": "assistant", "content": "Which lines would you like me to inspect?"},
            {"role": "user", "content": "Call read_file for src/server/server.cpp from line 1 to 50."},
        ],
    ),
    _tc_task(
        "tc_02_read_file_header",
        _TOOL_READ_FILE,
        [
            {"role": "user", "content": "We need to check the benchmark script."},
            {"role": "assistant", "content": "Sure, I can inspect scripts/bench_suite.py."},
            {"role": "user", "content": "Read lines 10 through 80 of scripts/bench_suite.py."},
        ],
    ),
    _tc_task(
        "tc_03_run_unit_tests",
        _TOOL_RUN_TESTS,
        [
            {"role": "user", "content": "I finished editing the parser."},
            {"role": "assistant", "content": "Would you like me to run tests on it?"},
            {"role": "user", "content": "Yes, call run_tests on target test_parser with suite unit and verbose true."},
        ],
        {"suite": "unit", "verbose": True},
    ),
    _tc_task(
        "tc_04_run_parity_tests",
        _TOOL_RUN_TESTS,
        [
            {"role": "user", "content": "Before merging, verify parity."},
            {"role": "assistant", "content": "Which target should I run parity checks on?"},
            {"role": "user", "content": "Run run_tests with target qwen35moe, suite parity, verbose false."},
        ],
        {"suite": "parity", "verbose": False},
    ),
    _tc_task(
        "tc_05_run_integration_tests",
        _TOOL_RUN_TESTS,
        [
            {"role": "user", "content": "We need a full server check."},
            {"role": "assistant", "content": "Ready to run the integration suite."},
            {"role": "user", "content": "Call run_tests for target http_server with suite integration."},
        ],
        {"suite": "integration"},
    ),
    _tc_task(
        "tc_06_git_diff_stat",
        _TOOL_GIT_DIFF,
        [
            {"role": "user", "content": "Let's inspect the ticket branch changes."},
            {"role": "assistant", "content": "Which base and head refs should I compare?"},
            {"role": "user", "content": "Use git_diff with base main, head HEAD, and stat_only true."},
        ],
        {"stat_only": True},
    ),
    _tc_task(
        "tc_07_git_diff_full",
        _TOOL_GIT_DIFF,
        [
            {"role": "user", "content": "Show the code changes against integration/spec-274."},
            {"role": "assistant", "content": "Should I show stat only or the full diff?"},
            {"role": "user", "content": "Full diff please: base integration/spec-274, head ticket/310, stat_only false."},
        ],
        {"stat_only": False},
    ),
    _tc_task(
        "tc_08_search_code_regex",
        _TOOL_SEARCH_CODE,
        [
            {"role": "user", "content": "I want to find where enable_thinking is handled."},
            {"role": "assistant", "content": "Should I scope the search to src/server?"},
            {"role": "user", "content": "Yes, search_code for query enable_thinking, path_glob src/server/*, case_sensitive true."},
        ],
        {"case_sensitive": True},
    ),
    _tc_task(
        "tc_09_search_code_insensitive",
        _TOOL_SEARCH_CODE,
        [
            {"role": "user", "content": "Look for any mentions of replayssm."},
            {"role": "assistant", "content": "Should the search be case-insensitive?"},
            {"role": "user", "content": "Yes, call search_code with query replayssm and case_sensitive false."},
        ],
        {"case_sensitive": False},
    ),
    _tc_task(
        "tc_10_set_moe_topk",
        _TOOL_SET_CONFIG,
        [
            {"role": "user", "content": "Let's test MoE pruning at k=5."},
            {"role": "assistant", "content": "Decode-only mode is recommended by Spec #274."},
            {"role": "user", "content": "Call set_runtime_flag with flag moe_top_k, value 5, decode_only true."},
        ],
        {"flag": "moe_top_k", "decode_only": True},
    ),
    _tc_task(
        "tc_11_set_moe_topp",
        _TOOL_SET_CONFIG,
        [
            {"role": "user", "content": "Now test cumulative probability pruning."},
            {"role": "assistant", "content": "What threshold should I pass for moe_top_p?"},
            {"role": "user", "content": "Use flag moe_top_p, value 0.8, decode_only true."},
        ],
        {"flag": "moe_top_p", "decode_only": True},
    ),
    _tc_task(
        "tc_12_create_issue_high",
        _TOOL_CREATE_ISSUE,
        [
            {"role": "user", "content": "We spotted a swap regression during model unload."},
            {"role": "assistant", "content": "What priority and labels should I assign?"},
            {"role": "user", "content": "Call create_issue with title 'Fix unload swap regression', labels ['bug', 'memory'], priority high."},
        ],
        {"priority": "high"},
    ),
    _tc_task(
        "tc_13_create_issue_low",
        _TOOL_CREATE_ISSUE,
        [
            {"role": "user", "content": "The README has a small typo."},
            {"role": "assistant", "content": "Happy to file a low-priority doc issue."},
            {"role": "user", "content": "Call create_issue with title 'Fix README typo', labels ['docs'], priority low."},
        ],
        {"priority": "low"},
    ),
    _tc_task(
        "tc_14_weather_celsius",
        _TOOL_GET_WEATHER,
        [
            {"role": "user", "content": "I'm planning a trip to Tokyo."},
            {"role": "assistant", "content": "How many days and what temperature units do you prefer?"},
            {"role": "user", "content": "Call get_weather for city Tokyo, days 5, units celsius."},
        ],
        {"units": "celsius"},
    ),
    _tc_task(
        "tc_15_weather_fahrenheit",
        _TOOL_GET_WEATHER,
        [
            {"role": "user", "content": "Checking weekend weather in Denver."},
            {"role": "assistant", "content": "Should I use fahrenheit for a 2-day forecast?"},
            {"role": "user", "content": "Yes, get_weather with city Denver, days 2, units fahrenheit."},
        ],
        {"units": "fahrenheit"},
    ),
    _tc_task(
        "tc_16_sql_readonly",
        _TOOL_SQL_QUERY,
        [
            {"role": "user", "content": "I need the latest benchmark runs from the metrics table."},
            {"role": "assistant", "content": "I'll keep it read-only and capped."},
            {"role": "user", "content": "Call sql_query with sql 'SELECT id, tps FROM runs ORDER BY id DESC', limit 25, read_only true."},
        ],
        {"read_only": True},
    ),
]


def score_tool_call_task(task: dict[str, Any], message: dict[str, Any]) -> dict[str, Any]:
    """Score one multi-turn tool-call task against strict JSON schema rules."""
    raw_text = ""
    if isinstance(message, dict):
        raw_text = message.get("content") or ""
        if isinstance(message.get("tool_calls"), list):
            raw_text = raw_text + "\n" + json.dumps(message["tool_calls"])
    loop = detect_repetition_loop(raw_text)

    name, args, extract_err = extract_tool_call(message)
    if extract_err is not None:
        return {
            "id": task["id"],
            "passed": False,
            "schema_valid": False,
            "loop_detected": loop["loop_detected"],
            "error": extract_err,
            "schema_errors": [extract_err],
        }

    schema_errors = validate_json_schema(args, task["schema"])
    schema_valid = len(schema_errors) == 0
    tool_match = name == task["expected_tool"]

    arg_errors: list[str] = []
    if schema_valid and isinstance(args, dict):
        for k, expected in (task.get("arg_checks") or {}).items():
            actual = args.get(k)
            if actual != expected or type(actual) is not type(expected):
                arg_errors.append(f"arg {k!r}: expected {expected!r}, got {actual!r}")

    passed = tool_match and schema_valid and not arg_errors and not loop["loop_detected"]
    err = None
    if not tool_match:
        err = f"expected tool {task['expected_tool']!r}, got {name!r}"
    elif schema_errors:
        err = "; ".join(schema_errors)
    elif arg_errors:
        err = "; ".join(arg_errors)
    elif loop["loop_detected"]:
        err = loop["detail"]

    return {
        "id": task["id"],
        "passed": passed,
        "schema_valid": schema_valid,
        "tool_match": tool_match,
        "loop_detected": loop["loop_detected"],
        "error": err,
        "schema_errors": schema_errors,
    }


# --------------------------------------------------------------------------
# Deterministic coding suite (24 Python tasks) with safe subprocess runner
# --------------------------------------------------------------------------
def extract_python_code(text: str) -> str:
    """Extract Python source from a markdown code fence or return stripped raw text."""
    if not text:
        return ""
    m = re.search(r"```(?:python|py)?\s*\n([\s\S]*?)```", text)
    if m:
        return m.group(1).strip()
    return text.strip()


def run_code_check(
    code: str,
    tests: str,
    timeout_s: float = DEFAULT_CODE_TIMEOUT_S,
) -> tuple[bool, str]:
    """Execute generated code + unit assertions in an isolated subprocess."""
    if not code.strip():
        return False, "empty code output"
    script = f"{code}\n\n{tests}\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            errors="replace",
        )
    except subprocess.TimeoutExpired:
        return False, f"timeout after {timeout_s}s"
    except OSError as exc:
        return False, f"subprocess error: {exc}"
    if proc.returncode == 0:
        return True, ""
    detail = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
    return False, detail[-400:]


CODING_TASKS: list[dict[str, Any]] = [
    {
        "id": "code_01_reverse_words",
        "prompt": "Write a Python function `reverse_words(s)` that reverses the order of whitespace-separated words and joins them with single spaces. Return only Python code.",
        "tests": "assert reverse_words('hello world') == 'world hello'\nassert reverse_words('  a   b  c ') == 'c b a'\nassert reverse_words('') == ''",
    },
    {
        "id": "code_02_is_palindrome",
        "prompt": "Write a Python function `is_palindrome(s)` that checks whether `s` is a palindrome ignoring case and non-alphanumeric characters. Return only Python code.",
        "tests": "assert is_palindrome('A man, a plan, a canal: Panama') is True\nassert is_palindrome('race a car') is False\nassert is_palindrome('') is True",
    },
    {
        "id": "code_03_fibonacci",
        "prompt": "Write a Python function `fibonacci(n)` returning the n-th Fibonacci number with fibonacci(0)=0 and fibonacci(1)=1. Return only Python code.",
        "tests": "assert [fibonacci(i) for i in range(8)] == [0, 1, 1, 2, 3, 5, 8, 13]\nassert fibonacci(20) == 6765",
    },
    {
        "id": "code_04_is_prime",
        "prompt": "Write a Python function `is_prime(n)` returning True if integer `n` is prime, else False. Return only Python code.",
        "tests": "assert is_prime(1) is False\nassert is_prime(2) is True\nassert is_prime(17) is True\nassert is_prime(18) is False\nassert is_prime(-5) is False",
    },
    {
        "id": "code_05_flatten_list",
        "prompt": "Write a Python function `flatten(items)` that recursively flattens arbitrarily nested lists into a single flat list. Return only Python code.",
        "tests": "assert flatten([1, [2, [3, 4], 5], []]) == [1, 2, 3, 4, 5]\nassert flatten([]) == []",
    },
    {
        "id": "code_06_two_sum",
        "prompt": "Write a Python function `two_sum(nums, target)` returning a tuple `(i, j)` with `i < j` such that `nums[i] + nums[j] == target`, or None if no pair exists. Return only Python code.",
        "tests": "assert two_sum([2, 7, 11, 15], 9) == (0, 1)\nassert two_sum([3, 2, 4], 6) == (1, 2)\nassert two_sum([1, 2], 10) is None",
    },
    {
        "id": "code_07_dedupe_preserve_order",
        "prompt": "Write a Python function `dedupe(items)` that removes duplicate elements while preserving first-seen order. Return only Python code.",
        "tests": "assert dedupe([3, 1, 2, 1, 3, 4]) == [3, 1, 2, 4]\nassert dedupe([]) == []",
    },
    {
        "id": "code_08_merge_sorted",
        "prompt": "Write a Python function `merge_sorted(a, b)` merging two sorted lists into a single sorted list. Return only Python code.",
        "tests": "assert merge_sorted([1, 3, 5], [2, 3, 4, 6]) == [1, 2, 3, 3, 4, 5, 6]\nassert merge_sorted([], [1]) == [1]",
    },
    {
        "id": "code_09_balanced_brackets",
        "prompt": "Write a Python function `is_balanced(s)` checking if parentheses `()`, brackets `[]`, and braces `{}` in `s` are balanced (ignoring other characters). Return only Python code.",
        "tests": "assert is_balanced('{[a+(b)]}') is True\nassert is_balanced('([)]') is False\nassert is_balanced('((') is False",
    },
    {
        "id": "code_10_word_counts",
        "prompt": "Write a Python function `word_counts(text)` returning a dict mapping lowercased whitespace-separated words to their counts. Return only Python code.",
        "tests": "assert word_counts('The cat and the Cat') == {'the': 2, 'cat': 2, 'and': 1}\nassert word_counts('') == {}",
    },
    {
        "id": "code_11_binary_search",
        "prompt": "Write a Python function `binary_search(nums, target)` returning the index of `target` in sorted list `nums`, or -1 if absent. Return only Python code.",
        "tests": "assert binary_search([1, 3, 5, 7, 9], 7) == 3\nassert binary_search([1, 3, 5, 7, 9], 2) == -1\nassert binary_search([], 1) == -1",
    },
    {
        "id": "code_12_matrix_transpose",
        "prompt": "Write a Python function `transpose(matrix)` that transposes a 2D list of rows (returning [] for empty matrix). Return only Python code.",
        "tests": "assert transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]\nassert transpose([]) == []",
    },
    {
        "id": "code_13_gcd",
        "prompt": "Write a Python function `gcd(a, b)` returning the non-negative greatest common divisor of integers `a` and `b`. Return only Python code.",
        "tests": "assert gcd(48, 18) == 6\nassert gcd(0, 5) == 5\nassert gcd(-12, 8) == 4",
    },
    {
        "id": "code_14_chunk_list",
        "prompt": "Write a Python function `chunks(items, size)` splitting `items` into consecutive sublists of length at most `size`. Raise ValueError if `size <= 0`. Return only Python code.",
        "tests": "assert chunks([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]\nassert chunks([], 3) == []\ntry:\n    chunks([1], 0)\n    assert False\nexcept ValueError:\n    pass",
    },
    {
        "id": "code_15_run_length_encode",
        "prompt": "Write a Python function `rle_encode(s)` returning a list of `(char, count)` tuples for consecutive runs in `s`. Return only Python code.",
        "tests": "assert rle_encode('aaabbc') == [('a', 3), ('b', 2), ('c', 1)]\nassert rle_encode('') == []",
    },
    {
        "id": "code_16_merge_intervals",
        "prompt": "Write a Python function `merge_intervals(intervals)` that merges overlapping `[start, end]` pairs and returns them sorted by start. Return only Python code.",
        "tests": "assert merge_intervals([[1, 3], [2, 6], [8, 10], [9, 12]]) == [[1, 6], [8, 12]]\nassert merge_intervals([]) == []",
    },
    {
        "id": "code_17_anagrams",
        "prompt": "Write a Python function `are_anagrams(a, b)` returning True if `a` and `b` are anagrams ignoring case and spaces. Return only Python code.",
        "tests": "assert are_anagrams('Listen', 'Silent') is True\nassert are_anagrams('Dormitory', 'Dirty room') is True\nassert are_anagrams('hello', 'world') is False",
    },
    {
        "id": "code_18_clamp",
        "prompt": "Write a Python function `clamp(value, lo, hi)` clamping `value` to `[lo, hi]`. Return only Python code.",
        "tests": "assert clamp(5, 0, 10) == 5\nassert clamp(-2, 0, 10) == 0\nassert clamp(15, 0, 10) == 10",
    },
    {
        "id": "code_19_rotate_list",
        "prompt": "Write a Python function `rotate_right(items, k)` rotating `items` right by `k` positions without mutating `items`. Return only Python code.",
        "tests": "x = [1, 2, 3, 4, 5]\nassert rotate_right(x, 2) == [4, 5, 1, 2, 3]\nassert x == [1, 2, 3, 4, 5]\nassert rotate_right([], 3) == []",
    },
    {
        "id": "code_20_longest_common_prefix",
        "prompt": "Write a Python function `longest_common_prefix(strings)` returning the longest shared prefix across all strings ('' if empty). Return only Python code.",
        "tests": "assert longest_common_prefix(['flower', 'flow', 'flight']) == 'fl'\nassert longest_common_prefix(['dog', 'racecar']) == ''\nassert longest_common_prefix([]) == ''",
    },
    {
        "id": "code_21_unique_chars",
        "prompt": "Write a Python function `has_unique_chars(s)` returning True if all characters in `s` are distinct. Return only Python code.",
        "tests": "assert has_unique_chars('abcdef') is True\nassert has_unique_chars('hello') is False\nassert has_unique_chars('') is True",
    },
    {
        "id": "code_22_deep_get",
        "prompt": "Write a Python function `deep_get(d, keys, default=None)` walking nested dicts using sequence `keys`, returning `default` if any key is missing. Return only Python code.",
        "tests": "assert deep_get({'a': {'b': {'c': 42}}}, ['a', 'b', 'c']) == 42\nassert deep_get({'a': {}}, ['a', 'x'], -1) == -1",
    },
    {
        "id": "code_23_normalize_scores",
        "prompt": "Write a Python function `min_max_normalize(values)` mapping numbers to [0.0, 1.0]. Return [] for empty input and all 0.0 if all values are equal. Return only Python code.",
        "tests": "assert min_max_normalize([10, 20, 30]) == [0.0, 0.5, 1.0]\nassert min_max_normalize([5, 5]) == [0.0, 0.0]\nassert min_max_normalize([]) == []",
    },
    {
        "id": "code_24_is_sorted",
        "prompt": "Write a Python function `is_sorted(items)` returning True if `items` is in non-decreasing order. Return only Python code.",
        "tests": "assert is_sorted([1, 2, 2, 5]) is True\nassert is_sorted([3, 1, 2]) is False\nassert is_sorted([]) is True",
    },
]


def score_coding_task(
    task: dict[str, Any],
    response_text: str,
    timeout_s: float = DEFAULT_CODE_TIMEOUT_S,
) -> dict[str, Any]:
    """Extract Python code, check for repetition loops, and run unit assertions."""
    loop = detect_repetition_loop(response_text)
    code = extract_python_code(response_text)
    ok, err = run_code_check(code, task["tests"], timeout_s=timeout_s)
    passed = ok and not loop["loop_detected"]
    return {
        "id": task["id"],
        "passed": passed,
        "code_passed": ok,
        "loop_detected": loop["loop_detected"],
        "error": err or (loop["detail"] if loop["loop_detected"] else None),
    }


# --------------------------------------------------------------------------
# Deterministic math suite (10 tasks) and 4K-context retrieval (4 tasks)
# --------------------------------------------------------------------------
MATH_TASKS: list[dict[str, Any]] = [
    {"id": "math_01_linear", "prompt": "Solve for x: 7x - 15 = 34. Reply with the final numeric value.", "answer": 7, "tolerance": 1e-6},
    {"id": "math_02_percent", "prompt": "A server runs at 12.5 tokens/sec and gets 20% faster. What is the new speed in tokens/sec?", "answer": 15.0, "tolerance": 1e-6},
    {"id": "math_03_sum_arithmetic", "prompt": "Compute the sum of integers from 1 to 100 inclusive.", "answer": 5050, "tolerance": 1e-6},
    {"id": "math_04_powers", "prompt": "What is 2^10 + 3^4?", "answer": 1105, "tolerance": 1e-6},
    {"id": "math_05_ratio", "prompt": "A model has 8 experts per token and pruning reduces average active experts to 5.2. By what percentage (0-100) was expert work reduced?", "answer": 35.0, "tolerance": 1e-6},
    {"id": "math_06_combinatorics", "prompt": "How many ways are there to choose 2 items from 10 distinct items (C(10, 2))?", "answer": 45, "tolerance": 1e-6},
    {"id": "math_07_rate", "prompt": "At 12.5 tokens/sec, how many seconds does it take to generate 250 tokens?", "answer": 20.0, "tolerance": 1e-6},
    {"id": "math_08_modular", "prompt": "What is (123 * 45) mod 7?", "answer": 4, "tolerance": 1e-6},
    {"id": "math_09_average", "prompt": "What is the arithmetic mean of 14, 18, 22, 26, and 40?", "answer": 24.0, "tolerance": 1e-6},
    {"id": "math_10_geometry", "prompt": "What is the area of a right triangle with legs 9 and 12?", "answer": 54.0, "tolerance": 1e-6},
]


def _extract_last_number(text: str) -> float | None:
    if not text:
        return None
    matches = re.findall(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", text)
    if not matches:
        return None
    try:
        return float(matches[-1].replace(",", ""))
    except ValueError:
        return None


def score_math_task(task: dict[str, Any], response_text: str) -> dict[str, Any]:
    """Score a deterministic math task by extracting the last numeric token."""
    loop = detect_repetition_loop(response_text)
    got = _extract_last_number(response_text)
    expected = float(task["answer"])
    tol = float(task.get("tolerance", 1e-6))
    num_ok = got is not None and abs(got - expected) <= tol
    passed = num_ok and not loop["loop_detected"]
    err = None
    if got is None:
        err = "no numeric answer found"
    elif not num_ok:
        err = f"expected {expected}, got {got}"
    elif loop["loop_detected"]:
        err = loop["detail"]
    return {
        "id": task["id"],
        "passed": passed,
        "expected": expected,
        "got": got,
        "loop_detected": loop["loop_detected"],
        "error": err,
    }




_FILLER_SENTENCES = (
    "The telemetry collector records aggregate latency buckets once per reporting window without storing raw payloads.",
    "During routine maintenance, read-only replicas verify checksum manifests across cold archive segments before rotation.",
    "Scheduling policies balance background compaction against foreground interactive queries using weighted fair queues.",
    "Configuration snapshots are immutable once tagged and remain addressable by their canonical content digest.",
    "Each worker publishes heartbeat metrics including queue depth, resident memory footprint, and cache hit ratio.",
    "Network gateways enforce per-route timeouts and propagate correlation identifiers across upstream service boundaries.",
)

RETRIEVAL_TASKS: list[dict[str, Any]] = [
    {
        "id": "ctx4k_01_early",
        "needle": "NOTE: The primary release verification code for Falcon is FALCON-7391-OMEGA.",
        "question": "What is the primary release verification code for Falcon? Reply with the exact code.",
        "answer": "FALCON-7391-OMEGA",
        "position_frac": 0.15,
    },
    {
        "id": "ctx4k_02_middle",
        "needle": "NOTE: The backup archive checksum token for Cedar is CEDAR-4820-DELTA.",
        "question": "What is the backup archive checksum token for Cedar? Reply with the exact token.",
        "answer": "CEDAR-4820-DELTA",
        "position_frac": 0.50,
    },
    {
        "id": "ctx4k_03_late",
        "needle": "NOTE: The emergency failover port assigned to Harbor is 49182.",
        "question": "What is the emergency failover port assigned to Harbor? Reply with the exact number.",
        "answer": "49182",
        "position_frac": 0.85,
    },
    {
        "id": "ctx4k_04_kv_owner",
        "needle": "NOTE: The assigned on-call owner for the PrefixStore subsystem is MIRA-CHEN-904.",
        "question": "Who is the assigned on-call owner identifier for the PrefixStore subsystem? Reply with the exact identifier.",
        "answer": "MIRA-CHEN-904",
        "position_frac": 0.35,
    },
]


def build_retrieval_prompt(task: dict[str, Any], target_chars: int = 16000) -> str:
    """Build a deterministic ~4K-token haystack prompt containing task['needle']."""
    blocks: list[str] = []
    idx = 0
    cur_len = 0
    while cur_len < target_chars:
        line = f"[{idx:04d}] {_FILLER_SENTENCES[idx % len(_FILLER_SENTENCES)]}"
        blocks.append(line)
        cur_len += len(line) + 1
        idx += 1
    pos = max(0, min(len(blocks), int(len(blocks) * float(task.get("position_frac", 0.5)))))
    blocks.insert(pos, task["needle"])
    haystack = "\n".join(blocks)
    return f"Read the log below and answer the question at the end.\n\n{haystack}\n\nQuestion: {task['question']}"


def score_retrieval_task(task: dict[str, Any], response_text: str) -> dict[str, Any]:
    """Score a 4K-context retrieval task by checking exact substring match."""
    loop = detect_repetition_loop(response_text)
    answer = str(task["answer"])
    found = answer.lower() in (response_text or "").lower()
    passed = found and not loop["loop_detected"]
    err = None
    if not found:
        err = f"expected {answer!r} in response"
    elif loop["loop_detected"]:
        err = loop["detail"]
    return {
        "id": task["id"],
        "passed": passed,
        "found": found,
        "expected": answer,
        "loop_detected": loop["loop_detected"],
        "error": err,
    }


# --------------------------------------------------------------------------
# HTTP client, evaluation runner, comparison report, and CLI
# --------------------------------------------------------------------------
ALL_SUITES = ("coding", "tool_call", "math", "retrieval")


def make_http_completer(base_url: str, timeout_s: float = DEFAULT_TIMEOUT_S) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Build a urllib-based /v1/chat/completions callable."""
    endpoint = base_url.rstrip("/") + "/v1/chat/completions"

    def _complete(payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
            raise RuntimeError(f"HTTP {exc.code} from {endpoint}: {err_body[:300]}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"request failed for {endpoint}: {exc}") from exc
        return json.loads(raw)

    return _complete


def _extract_message(response: dict[str, Any]) -> dict[str, Any]:
    choices = response.get("choices") if isinstance(response, dict) else None
    if not isinstance(choices, list) or not choices:
        return {"role": "assistant", "content": ""}
    msg = choices[0].get("message") if isinstance(choices[0], dict) else None
    return msg if isinstance(msg, dict) else {"role": "assistant", "content": ""}


def _rate(passed: int, total: int) -> float | None:
    if total <= 0:
        return None
    return float(passed) / float(total)


def evaluate_suite(
    model: str,
    complete_fn: Callable[[dict[str, Any]], dict[str, Any]],
    enable_thinking: bool = False,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    allow_low_thinking_tokens: bool = False,
    suites: tuple[str, ...] = ALL_SUITES,
    limit: int | None = None,
    code_timeout_s: float = DEFAULT_CODE_TIMEOUT_S,
) -> dict[str, Any]:
    """Run selected evaluation suites and return a reproducible JSON report dict."""
    cfg = validate_eval_config(
        enable_thinking=enable_thinking,
        max_tokens=max_tokens,
        allow_low_thinking_tokens=allow_low_thinking_tokens,
    )
    selected = tuple(suites)
    unknown = [s for s in selected if s not in ALL_SUITES]
    if unknown:
        raise ValueError(f"unknown suite(s) {unknown}; choose from {ALL_SUITES}")

    t_start = time.monotonic()
    results_by_suite: dict[str, list[dict[str, Any]]] = {}
    summary: dict[str, Any] = {}
    total_loops = 0

    def _slice(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if limit is None:
            return tasks
        return tasks[: max(0, int(limit))]

    if "coding" in selected:
        items = []
        for task in _slice(CODING_TASKS):
            payload = build_chat_request(
                model=model,
                messages=[{"role": "user", "content": task["prompt"]}],
                enable_thinking=cfg["enable_thinking"],
                max_tokens=cfg["max_tokens"],
            )
            msg = _extract_message(complete_fn(payload))
            res = score_coding_task(task, msg.get("content") or "", timeout_s=code_timeout_s)
            total_loops += 1 if res.get("loop_detected") else 0
            items.append(res)
        results_by_suite["coding"] = items
        passed = sum(1 for r in items if r["passed"])
        summary["coding"] = {
            "passed": passed,
            "total": len(items),
            "pass_rate": _rate(passed, len(items)),
            "loops": sum(1 for r in items if r.get("loop_detected")),
        }

    if "tool_call" in selected:
        items = []
        for task in _slice(TOOL_CALL_TASKS):
            payload = build_chat_request(
                model=model,
                messages=task["messages"],
                enable_thinking=cfg["enable_thinking"],
                max_tokens=cfg["max_tokens"],
                tools=task["tools"],
            )
            msg = _extract_message(complete_fn(payload))
            res = score_tool_call_task(task, msg)
            total_loops += 1 if res.get("loop_detected") else 0
            items.append(res)
        results_by_suite["tool_call"] = items
        passed = sum(1 for r in items if r["passed"])
        schema_ok = sum(1 for r in items if r.get("schema_valid"))
        summary["tool_call"] = {
            "passed": passed,
            "schema_valid": schema_ok,
            "total": len(items),
            "pass_rate": _rate(passed, len(items)),
            "schema_valid_rate": _rate(schema_ok, len(items)),
            "loops": sum(1 for r in items if r.get("loop_detected")),
        }

    if "math" in selected:
        items = []
        for task in _slice(MATH_TASKS):
            payload = build_chat_request(
                model=model,
                messages=[{"role": "user", "content": task["prompt"]}],
                enable_thinking=cfg["enable_thinking"],
                max_tokens=cfg["max_tokens"],
            )
            msg = _extract_message(complete_fn(payload))
            res = score_math_task(task, msg.get("content") or "")
            total_loops += 1 if res.get("loop_detected") else 0
            items.append(res)
        results_by_suite["math"] = items
        passed = sum(1 for r in items if r["passed"])
        summary["math"] = {
            "passed": passed,
            "total": len(items),
            "pass_rate": _rate(passed, len(items)),
            "loops": sum(1 for r in items if r.get("loop_detected")),
        }

    if "retrieval" in selected:
        items = []
        for task in _slice(RETRIEVAL_TASKS):
            prompt = build_retrieval_prompt(task)
            payload = build_chat_request(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                enable_thinking=cfg["enable_thinking"],
                max_tokens=cfg["max_tokens"],
            )
            msg = _extract_message(complete_fn(payload))
            res = score_retrieval_task(task, msg.get("content") or "")
            total_loops += 1 if res.get("loop_detected") else 0
            items.append(res)
        results_by_suite["retrieval"] = items
        passed = sum(1 for r in items if r["passed"])
        summary["retrieval"] = {
            "passed": passed,
            "total": len(items),
            "pass_rate": _rate(passed, len(items)),
            "loops": sum(1 for r in items if r.get("loop_detected")),
        }

    # Combined math + 4K-context metric for Spec #274 gate.
    mr_passed = (summary.get("math", {}).get("passed", 0) + summary.get("retrieval", {}).get("passed", 0))
    mr_total = (summary.get("math", {}).get("total", 0) + summary.get("retrieval", {}).get("total", 0))
    summary["math_and_retrieval"] = {
        "passed": mr_passed,
        "total": mr_total,
        "pass_rate": _rate(mr_passed, mr_total),
    }
    summary["total_loops"] = total_loops

    return {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "config": cfg,
        "suites": list(selected),
        "elapsed_s": round(time.monotonic() - t_start, 3),
        "summary": summary,
        "results": results_by_suite,
    }


def _drop(baseline_rate: float | None, candidate_rate: float | None) -> float | None:
    if baseline_rate is None or candidate_rate is None:
        return None
    return round(baseline_rate - candidate_rate, 6)


def compare_reports(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Compare candidate vs. baseline report against Spec #274 acceptance bars."""
    bsum = baseline.get("summary") or {}
    csum = candidate.get("summary") or {}

    coding_drop = _drop(
        (bsum.get("coding") or {}).get("pass_rate"),
        (csum.get("coding") or {}).get("pass_rate"),
    )
    tool_schema_rate = (csum.get("tool_call") or {}).get("schema_valid_rate")
    mr_drop = _drop(
        (bsum.get("math_and_retrieval") or {}).get("pass_rate"),
        (csum.get("math_and_retrieval") or {}).get("pass_rate"),
    )
    loops = int(csum.get("total_loops") or 0)

    gates: dict[str, dict[str, Any]] = {}
    if coding_drop is not None:
        gates["coding_drop_le_2pct"] = {
            "passed": coding_drop <= MAX_CODING_DROP + 1e-12,
            "baseline_rate": (bsum.get("coding") or {}).get("pass_rate"),
            "candidate_rate": (csum.get("coding") or {}).get("pass_rate"),
            "drop": coding_drop,
            "threshold": MAX_CODING_DROP,
        }
    if tool_schema_rate is not None:
        gates["tool_call_schema_100"] = {
            "passed": tool_schema_rate >= REQUIRED_TOOL_CALL_SCHEMA_RATE - 1e-12,
            "candidate_rate": tool_schema_rate,
            "threshold": REQUIRED_TOOL_CALL_SCHEMA_RATE,
        }
    if mr_drop is not None:
        gates["math_retrieval_drop_le_3pct"] = {
            "passed": mr_drop <= MAX_MATH_RETRIEVAL_DROP + 1e-12,
            "baseline_rate": (bsum.get("math_and_retrieval") or {}).get("pass_rate"),
            "candidate_rate": (csum.get("math_and_retrieval") or {}).get("pass_rate"),
            "drop": mr_drop,
            "threshold": MAX_MATH_RETRIEVAL_DROP,
        }
    gates["zero_repetition_loops"] = {
        "passed": loops <= MAX_REPETITION_LOOPS,
        "candidate_loops": loops,
        "threshold": MAX_REPETITION_LOOPS,
    }

    all_passed = bool(gates) and all(g["passed"] for g in gates.values())
    return {
        "baseline_model": baseline.get("model"),
        "candidate_model": candidate.get("model"),
        "gates": gates,
        "all_gates_passed": all_passed,
    }


def _fmt_pct(rate: float | None) -> str:
    if rate is None:
        return "n/a"
    return f"{rate * 100.0:.1f}%"


def render_markdown_report(
    report: dict[str, Any],
    comparison: dict[str, Any] | None = None,
) -> str:
    """Render a concise Markdown summary report (standalone or baseline vs. candidate)."""
    cfg = report.get("config") or {}
    summary = report.get("summary") or {}
    lines = [
        f"# Quality Evaluation Report: `{report.get('model')}`",
        "",
        f"- **Timestamp (UTC)**: `{report.get('timestamp_utc', 'n/a')}`",
        f"- **enable_thinking**: `{cfg.get('enable_thinking')}`",
        f"- **max_tokens**: `{cfg.get('max_tokens')}`",
        f"- **Repetition loops**: `{summary.get('total_loops', 0)}`",
        "",
        "## Suite Results",
        "",
        "| Suite | Passed | Total | Rate | Loops |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in ("coding", "tool_call", "math", "retrieval", "math_and_retrieval"):
        entry = summary.get(name)
        if not entry:
            continue
        extra = ""
        if name == "tool_call" and entry.get("schema_valid_rate") is not None:
            extra = f" (schema {_fmt_pct(entry.get('schema_valid_rate'))})"
        lines.append(
            f"| `{name}` | {entry.get('passed', 0)} | {entry.get('total', 0)} "
            f"| {_fmt_pct(entry.get('pass_rate'))}{extra} | {entry.get('loops', '-')} |"
        )

    if comparison is not None:
        verdict = "PASS" if comparison.get("all_gates_passed") else "FAIL"
        lines.extend([
            "",
            f"## Spec #274 Comparison Gate: **{verdict}**",
            "",
            f"Baseline: `{comparison.get('baseline_model')}` vs. Candidate: `{comparison.get('candidate_model')}`",
            "",
            "| Gate | Status | Detail |",
            "| --- | --- | --- |",
        ])
        for gname, g in (comparison.get("gates") or {}).items():
            status = "PASS" if g.get("passed") else "FAIL"
            if "drop" in g:
                detail = f"drop {_fmt_pct(g['drop'])} (max {_fmt_pct(g['threshold'])})"
            elif "candidate_loops" in g:
                detail = f"{g['candidate_loops']} loops (max {g['threshold']})"
            else:
                detail = f"{_fmt_pct(g.get('candidate_rate'))} (req {_fmt_pct(g.get('threshold'))})"
            lines.append(f"| `{gname}` | **{status}** | {detail} |")
    lines.append("")
    return "\n".join(lines)


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="enable_thinking-aware coding, tool-call, math, and 4K-context quality harness (#310)."
    )
    p.add_argument("--base-url", default="http://127.0.0.1:8080", help="OpenAI-compatible server base URL")
    p.add_argument("--model", default="default", help="Model name/alias to send in requests")
    p.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="Per-request HTTP timeout (seconds)")
    p.add_argument("--code-timeout", type=float, default=DEFAULT_CODE_TIMEOUT_S, help="Per-task code execution timeout (seconds)")
    p.add_argument("--enable-thinking", default="false", help="true|false (default: false; see #263)")
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="max_tokens per request (must be >= 1024 if thinking enabled)")
    p.add_argument("--allow-low-thinking-tokens", action="store_true", help="Warn instead of erroring when enable_thinking=true and max_tokens < 1024")
    p.add_argument("--suites", default=",".join(ALL_SUITES), help=f"Comma-separated suites ({','.join(ALL_SUITES)})")
    p.add_argument("--limit", type=int, default=None, help="Optional max tasks per suite for smoke checks")
    p.add_argument("--compare-baseline", default=None, help="Path to baseline JSON report for Spec #274 gate comparison")
    p.add_argument("--out-json", default=None, help="Write JSON report to this path")
    p.add_argument("--out-md", default=None, help="Write Markdown summary report to this path")
    p.add_argument("--dry-run", action="store_true", help="Validate config and print suite plan without calling the server")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    try:
        enable_thinking = parse_bool(args.enable_thinking)
        cfg = validate_eval_config(
            enable_thinking=enable_thinking,
            max_tokens=args.max_tokens,
            allow_low_thinking_tokens=args.allow_low_thinking_tokens,
        )
        suites = tuple(s.strip() for s in args.suites.split(",") if s.strip())
        unknown = [s for s in suites if s not in ALL_SUITES]
        if unknown:
            raise ValueError(f"unknown suite(s) {unknown}; choose from {ALL_SUITES}")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    for w in cfg["warnings"]:
        print(f"warning: {w}", file=sys.stderr)

    if args.dry_run:
        counts = {
            "coding": len(CODING_TASKS),
            "tool_call": len(TOOL_CALL_TASKS),
            "math": len(MATH_TASKS),
            "retrieval": len(RETRIEVAL_TASKS),
        }
        plan = {
            "base_url": args.base_url,
            "model": args.model,
            "enable_thinking": cfg["enable_thinking"],
            "max_tokens": cfg["max_tokens"],
            "suites": {s: min(counts[s], args.limit) if args.limit is not None else counts[s] for s in suites},
        }
        print(json.dumps(plan, indent=2))
        return 0

    complete_fn = make_http_completer(args.base_url, timeout_s=args.timeout)
    report = evaluate_suite(
        model=args.model,
        complete_fn=complete_fn,
        enable_thinking=cfg["enable_thinking"],
        max_tokens=cfg["max_tokens"],
        allow_low_thinking_tokens=args.allow_low_thinking_tokens,
        suites=suites,
        limit=args.limit,
        code_timeout_s=args.code_timeout,
    )

    comparison = None
    if args.compare_baseline:
        with open(args.compare_baseline, encoding="utf-8") as f:
            baseline = json.load(f)
        comparison = compare_reports(baseline, report)
        report["comparison"] = comparison

    md = render_markdown_report(report, comparison)
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    if args.out_md:
        with open(args.out_md, "w", encoding="utf-8") as f:
            f.write(md)
    print(md)

    if comparison is not None and not comparison["all_gates_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
