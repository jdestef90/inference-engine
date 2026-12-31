#!/usr/bin/env python3
"""Reproducible Quiet-Run prefill benchmark, stage waterfall, and parity harness.

Runs Qwen4-35B-A3B and/or Qwen3.6-35B-A3B strictly sequentially through
``m1infer serve`` at pinned 128K context (``--ctx-size 131072``):

1. Pass A (unprofiled Quiet Run):
   - Cold Prefill across T ~= 64, 256, 1024, 4096 (unique prefixes -> cache_n=0)
   - Warm Prefix Turn suffixes of T ~= 64 and 256 over a ~1024-token cached prefix
   - Greedy 32-token continuation text + SHA-256 hash per case for parity gating
   - Memory Ledger peak bytes, host vm.swapusage delta, per-process swap delta,
     and clean POST /unload (reserved_bytes == 0)
2. Pass B (stage-profiled waterfall, ``M1INFER_STAGE_PROFILE=1``):
   - Isolated fresh server per Cold Prefill T (max_tokens=1) so every stage
     table attributes 100% of recorded ms to that single prefill length
   - Raw [stage] lines, grouped waterfall buckets, dispatch counters, and clean
     POST /unload before SIGTERM

3. Pass C (optional real-world OpenCode run, ``--opencode``):
   - Isolated fresh ``m1infer serve`` + isolated ``OPENCODE_CONFIG`` /
     ``OPENCODE_DB`` running ``opencode --standalone --auto --prompt ...``
   - Extracts per-turn real-world TTFT, cold/warm prefill tok/s, decode tok/s,
     cache reuse ratio, tool-call/error counts, and wall/timeout status
   - Host swap delta and clean POST /unload audit

Supports ``--compare-parity <baseline.json>`` for downstream gate verification
(ticket #370).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import signal
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, TextIO

DEFAULT_BINARY = "/Users/justin/repos/inference-engine/build/src/cli/m1infer"
DEFAULT_PORT = 10099
DEFAULT_CTX_SIZE = 131072
DEFAULT_OPENCODE_BIN = os.path.expanduser("~/.opencode/bin/opencode")
DEFAULT_OPENCODE_TIMEOUT_S = 300
DEFAULT_OPENCODE_PROMPT = (
    "Read src/core/include/m1infer/core/expert_streamed.hpp and report the "
    "value of kModeBMaxTokens and what it controls. Do not edit any files."
)

MODEL_CONFIGS: dict[str, dict[str, str]] = {
    "qwen4": {
        "display_name": "Qwen4-35B-A3B",
        "model_path": (
            "/Users/justin/models/gguf/Qwen4-35B-A3B-UD-IQ4_NL/"
            "Qwen4-35B-A3B-UD-IQ4_NL.m1pack"
        ),
        "preload": "Qwen4-35B-A3B-UD-IQ4_NL",
        "draft_model": (
            "/Users/justin/models/dflash2/"
            "Qwen4-35B-A3B-DFlash2-q8_0.m1pack"
        ),
    },
    "qwen36": {
        "display_name": "Qwen3.6-35B-A3B",
        "model_path": (
            "/Users/justin/models/gguf/Qwen3.6-35B-A3B-IQ4_XS/"
            "Qwen_Qwen3.6-35B-A3B-IQ4_XS.m1pack"
        ),
        "preload": "Qwen_Qwen3.6-35B-A3B-IQ4_XS",
        "draft_model": (
            "/Users/justin/models/dflash2/"
            "Qwen3.6-35B-A3B-DFlash2-q8_0.m1pack"
        ),
    },
}

# Diverse systems-engineering vocabulary for realistic MoE expert routing.
_SUBSYSTEMS = [
    "scheduler", "allocator", "ringbuffer", "dispatcher", "compactor",
    "serializer", "verifier", "prefill", "indexer", "router",
    "quantizer", "streamer", "cache", "pipeline", "coordinator",
    "transport", "watchdog", "ledger", "profiler", "checkpoint",
]
_METRICS = [
    "latency", "throughput", "bandwidth", "residency", "occupancy",
    "fragmentation", "staleness", "contention", "headroom", "utilization",
    "backpressure", "jitter", "divergence", "alignment", "granularity",
    "saturation", "locality", "overhead", "coalescing", "imbalance",
]
_STRUCTURES = [
    "page table", "command buffer", "staging ring", "prefix pool",
    "expert cache", "radix tree", "descriptor slab", "shared event",
    "threadgroup tile", "state tensor", "bitmask index", "block header",
    "work queue", "memory arena", "slot directory", "offset ledger",
]
_ACTIONS = [
    "evicts", "merges", "validates", "streams", "repacks", "commits",
    "schedules", "bounds", "flushes", "batches", "isolates", "pins",
    "rotates", "tracks", "compresses", "dispatches", "resolves", "guards",
]
_DOMAINS = [
    "unified memory", "NVMe queue", "Metal compute", "sparse attention",
    "linear recurrence", "expert routing", "paged context", "token batching",
    "speculative verification", "prefix restoration", "layer embedding",
    "residual mixing",
]

SWAP_USED_RE = re.compile(r"used\s*=\s*([0-9.]+)([KMGTP]?)")
STAGE_LINE_RE = re.compile(
    r"\[stage\]\s+(\S+)\s+([0-9.]+)\s+ms\s+([0-9.]+)%\s+n=(\d+)\s+avg=([0-9.]+)\s+ms"
)
STAGE_TOTAL_RE = re.compile(r"\[stage\]\s+profile\s+\(total\s+([0-9.]+)\s+ms\)")
DISPATCH_LINE_RE = re.compile(
    r"\[stage\]\s+dispatch\s+waits=(\d+)\s+encoders=(\d+)\s+tokens=(\d+)"
)
SERVER_REQ_LINE_RE = re.compile(
    r"request\s+method=(\S+)\s+path=(\S+)\s+model=(\S+)\s+"
    r"prompt_tokens=(\d+)\s+prompt_n=(\d+)\s+cache_n=(\d+)\s+"
    r"prompt_ms=([0-9.]+)\s+prefix_restore_ms=([0-9.]+)\s+"
    r"predicted_n=(\d+)\s+finish=([^\s\"]+)"
)


def parse_server_request_logs(log_text: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Parse per-request Prefix State telemetry logged by ``m1infer serve``."""
    requests: list[dict[str, Any]] = []
    total_prompt_n = 0
    total_cache_n = 0
    warm_count = 0
    aborted_count = 0
    max_cache_n = 0

    for line in log_text.splitlines():
        m = SERVER_REQ_LINE_RE.search(line)
        if not m:
            continue
        (
            method,
            path,
            model,
            prompt_tokens_s,
            prompt_n_s,
            cache_n_s,
            prompt_ms_s,
            restore_ms_s,
            predicted_n_s,
            finish,
        ) = m.groups()
        prompt_tokens = int(prompt_tokens_s)
        prompt_n = int(prompt_n_s)
        cache_n = int(cache_n_s)
        prompt_ms = round(float(prompt_ms_s), 2)
        restore_ms = round(float(restore_ms_s), 2)
        predicted_n = int(predicted_n_s)

        total_prompt_n += prompt_n
        total_cache_n += cache_n
        if cache_n > 0:
            warm_count += 1
        if cache_n > max_cache_n:
            max_cache_n = cache_n
        if finish == "aborted":
            aborted_count += 1

        requests.append(
            {
                "method": method,
                "path": path,
                "model": model,
                "prompt_tokens": prompt_tokens,
                "prompt_n": prompt_n,
                "cache_n": cache_n,
                "prompt_ms": prompt_ms,
                "prefix_restore_ms": restore_ms,
                "predicted_n": predicted_n,
                "finish": finish,
            }
        )

    denom = total_prompt_n + total_cache_n
    summary = {
        "request_count": len(requests),
        "warm_request_count": warm_count,
        "aborted_request_count": aborted_count,
        "total_prompt_n": total_prompt_n,
        "total_cache_n": total_cache_n,
        "max_cache_n": max_cache_n,
        "cache_reuse_ratio": round(total_cache_n / denom, 4) if denom > 0 else 0.0,
    }
    return requests, summary


def parse_size_mib(text: str) -> float | None:
    """Parse a size string like '204.81M', '1.5G', '512K', or '0K' into MiB."""
    m = re.match(r"^\s*([0-9.]+)\s*([KMGTP]?)\s*$", text.strip())
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).upper()
    scale = {
        "": 1.0 / (1024.0 * 1024.0),
        "K": 1.0 / 1024.0,
        "M": 1.0,
        "G": 1024.0,
        "T": 1024.0 * 1024.0,
        "P": 1024.0 * 1024.0 * 1024.0,
    }[unit]
    return val * scale


def parse_swapusage_mib(output: str) -> float | None:
    """Extract used MiB from macOS ``sysctl vm.swapusage`` output."""
    m = SWAP_USED_RE.search(output)
    if not m:
        return None
    return parse_size_mib(m.group(1) + m.group(2))


def read_host_swap_mib() -> float:
    out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True)
    val = parse_swapusage_mib(out)
    if val is None:
        raise RuntimeError(f"Unable to parse vm.swapusage: {out!r}")
    return round(val, 2)


def sample_quiet_state() -> dict[str, Any]:
    """Snapshot host load average and thermal throttling state (GLOSSARY Quiet Run)."""
    load_1m = round(os.getloadavg()[0], 2)
    therm_out = ""
    throttled = False
    try:
        therm_out = subprocess.check_output(
            ["pmset", "-g", "therm"], text=True, stderr=subprocess.DEVNULL, timeout=5
        )
        m = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", therm_out)
        if m and int(m.group(1)) < 100:
            throttled = True
    except Exception:
        pass
    return {
        "load_avg_1m": load_1m,
        "thermal_throttled": throttled,
        "contended": load_1m >= 4.0 or throttled,
    }


def _build_diverse_words(seed: int, word_count: int) -> str:
    """Generate deterministic, diverse systems-engineering prose of ~word_count words."""
    rng = random.Random(seed)
    words: list[str] = []
    idx = 0
    while len(words) < word_count:
        sub = _SUBSYSTEMS[rng.randrange(len(_SUBSYSTEMS))]
        met = _METRICS[rng.randrange(len(_METRICS))]
        st = _STRUCTURES[rng.randrange(len(_STRUCTURES))]
        act = _ACTIONS[rng.randrange(len(_ACTIONS))]
        dom = _DOMAINS[rng.randrange(len(_DOMAINS))]
        num_a = rng.randrange(16, 4096)
        num_b = rng.randrange(1, 64)
        sentence = (
            f"Note {idx} on {dom}: the {sub} {act} each {st} "
            f"every {num_a} cycles across {num_b} lanes to stabilize {met}."
        )
        words.extend(sentence.split())
        idx += 1
    return " ".join(words[:word_count])


def build_prompt_suite() -> dict[str, dict[str, Any]]:
    """Build deterministic Cold Prefill and Warm Prefix Turn prompts.

    Cold Prefill cases use raw ``/v1/completions`` so ``system_prefix_len == 0``
    and every prompt runs as a single pure ``cache_n == 0`` chunk (word counts
    tuned for Qwen-family BPE so T lands cleanly at >= 64, >= 256, >= 1024,
    and <= 4096). Warm Prefix Turn cases use ``/v1/chat/completions`` with a
    shared ~1024-token system message and distinct 64/256-token user suffixes.
    """
    cases: dict[str, dict[str, Any]] = {}

    cold_specs = [
        ("cold_64", 64, 101, 29),
        ("cold_256", 256, 202, 155),
        ("cold_1024", 1024, 303, 653),
        ("cold_4096", 4096, 404, 2620),
    ]
    for name, target_t, seed, words in cold_specs:
        body = _build_diverse_words(seed, words)
        prompt = (
            f"BENCH_SPEC_357 CASE {name.upper()}:\n"
            f"{body}\n"
            f"Two concise engineering takeaways:\n1."
        )
        cases[name] = {
            "kind": "cold",
            "endpoint": "completions",
            "target_t": target_t,
            "prompt": prompt,
        }

    warm_base_body = _build_diverse_words(505, 658)
    warm_system = f"BENCH_SPEC_357 CASE WARM_BASE_1024:\n{warm_base_body}"
    cases["warm_base_1024"] = {
        "kind": "warm_base",
        "endpoint": "chat",
        "target_t": 1024,
        "messages": [
            {"role": "system", "content": warm_system},
            {"role": "user", "content": "Acknowledge receipt briefly."},
        ],
    }

    warm_suffix_specs = [
        ("warm_suffix_64", 64, 606, 30),
        ("warm_suffix_256", 256, 707, 156),
    ]
    for name, target_t, seed, words in warm_suffix_specs:
        suffix_body = _build_diverse_words(seed, words)
        user_content = (
            f"BRANCH {name.upper()}:\n"
            f"{suffix_body}\n"
            f"State two concise engineering conclusions."
        )
        cases[name] = {
            "kind": "warm_suffix",
            "endpoint": "chat",
            "target_t": target_t,
            "messages": [
                {"role": "system", "content": warm_system},
                {"role": "user", "content": user_content},
            ],
        }

    return cases


def bucket_stage(stage: str) -> str:
    """Fold a raw StageProfiler stage label into a #357 waterfall bucket."""
    s = stage
    if s.startswith("prefill."):
        s = s[len("prefill."):]
    elif s.startswith("decode."):
        return "decode_other"

    if s in (
        "ssm.io_wait",
        "ssm.expert_prepare",
        "moe.io_wait",
        "moe.expert_prepare",
        "moe.prefill_wave_io_wait",
        "moe.host_slot_table",
        "moe.host_lookup",
        "moe.host_insert",
    ):
        return "nvme_expert_wait"

    if s.startswith("moe.L"):
        suf = s.split(".")[-1]
        if suf == "event_wait":
            return "nvme_expert_wait"
        if suf in ("attn", "joined_attn"):
            return "gdn_attn_and_dense"
        if suf == "joined_gap":
            return "other"
        return "moe_gather_gemm_ffn"

    if s in (
        "ssm.moe_gpu",
        "attn.layer2_gpu",
        "moe.prefill_moe_gpu",
        "moe.deferred",
        "ssm.moe_encode",
    ) or s.startswith("moe.shexp_") or s.startswith("ssm.shexp_") or s in (
        "moe.experts_encode",
        "moe.residual_encode",
        "ffn.hc_mix_encode",
        "ffn.hc_update_encode",
        "ssm.hc_update_ffn_encode",
    ):
        return "moe_gather_gemm_ffn"

    if s in ("ssm.attn_gpu",) or (
        s.startswith("ssm.") and "router" not in s
    ):
        return "gdn_ssm_and_dense"

    if s in ("attn.layer1_gpu",) or s.startswith("attn."):
        return "attn_indexer_and_dense"

    if s == "moe.prefill_attn_gpu":
        return "gdn_attn_and_dense"

    if "router" in s:
        return "router"

    if s.startswith("ple"):
        return "ple"

    if (
        s in ("embed", "moe.embed", "moe.tail", "moe.lm_head", "output_head")
        or s.startswith("output_head.")
    ):
        return "embed_tail_lm_head"

    return "other"


def bucket_raw_stages(raw_stages: list[dict[str, Any]]) -> dict[str, float]:
    """Aggregate raw StageProfiler entries into non-overlapping waterfall buckets.

    When JoinedPhaseSampler splits a joined command buffer into ``joined_moe`` +
    ``joined_attn`` + ``joined_gap``, the parent ``moe.L*.moe_deferred`` entry
    equals their sum and is excluded from bucket totals to prevent double
    counting.
    """
    has_joined_split = any(
        r["stage"].startswith("moe.L") and r["stage"].endswith(".joined_moe")
        for r in raw_stages
    )
    buckets: dict[str, float] = {}
    for entry in raw_stages:
        stage = entry["stage"]
        if has_joined_split and stage.startswith("moe.L") and stage.endswith(".moe_deferred"):
            entry["bucket"] = "joined_parent_total"
            continue
        b = bucket_stage(stage)
        entry["bucket"] = b
        buckets[b] = round(buckets.get(b, 0.0) + float(entry["ms"]), 3)
    return buckets


def parse_stage_profile(stderr_text: str) -> dict[str, Any]:
    """Parse ``M1INFER_STAGE_PROFILE=1`` stderr output into raw & grouped stats."""
    raw_stages: list[dict[str, Any]] = []
    total_ms: float | None = None
    dispatch: dict[str, int] | None = None

    for line in stderr_text.splitlines():
        m = STAGE_LINE_RE.search(line)
        if m:
            name, ms_s, pct_s, n_s, avg_s = m.groups()
            ms = float(ms_s)
            raw_stages.append({
                "stage": name,
                "ms": round(ms, 3),
                "pct": round(float(pct_s), 2),
                "n": int(n_s),
                "avg_ms": round(float(avg_s), 3),
                "bucket": bucket_stage(name),
            })
            continue

        m = STAGE_TOTAL_RE.search(line)
        if m:
            total_ms = round(float(m.group(1)), 3)
            continue

        m = DISPATCH_LINE_RE.search(line)
        if m:
            dispatch = {
                "waits": int(m.group(1)),
                "encoders": int(m.group(2)),
                "tokens": int(m.group(3)),
            }

    buckets = bucket_raw_stages(raw_stages)
    return {
        "profile_total_ms": total_ms,
        "buckets_total_ms": round(sum(buckets.values()), 3),
        "buckets_ms": buckets,
        "raw_stages": raw_stages,
        "dispatch": dispatch,
    }


def compare_parity(
    baseline: dict[str, Any], candidate: dict[str, Any]
) -> tuple[bool, list[str]]:
    """Compare greedy continuation outputs between baseline and candidate JSON."""
    mismatches: list[str] = []
    base_models = baseline.get("models", {})
    cand_models = candidate.get("models", {})
    for model_key, base_m in base_models.items():
        if model_key not in cand_models:
            mismatches.append(f"missing model {model_key} in candidate")
            continue
        base_cases = base_m.get("unprofiled_cases", {})
        cand_cases = cand_models[model_key].get("unprofiled_cases", {})
        for case_name, base_c in base_cases.items():
            if not base_c.get("parity_sha256"):
                continue
            if case_name not in cand_cases:
                mismatches.append(f"{model_key}/{case_name}: missing in candidate")
                continue
            cand_c = cand_cases[case_name]
            if base_c["parity_sha256"] != cand_c.get("parity_sha256"):
                mismatches.append(
                    f"{model_key}/{case_name}: sha256 mismatch "
                    f"(base={base_c['parity_sha256'][:12]} "
                    f"cand={str(cand_c.get('parity_sha256'))[:12]})"
                )
    return (len(mismatches) == 0), mismatches


def _http_json(
    url: str, payload: dict[str, Any] | None = None, timeout: float = 600.0
) -> dict[str, Any]:
    data = None
    headers = {}
    method = "GET"
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
        method = "POST"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_empty(url: str, timeout: float = 60.0) -> dict[str, Any]:
    req = urllib.request.Request(url, data=b"", method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8").strip()
        return json.loads(body) if body else {}


def _wait_ready(base_url: str, proc: subprocess.Popen[str], timeout_s: float = 180.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"m1infer exited early with rc={proc.returncode}")
        try:
            st = _http_json(f"{base_url}/status", timeout=5.0)
            if st.get("status") == "ok" and st.get("active_model"):
                return st
        except Exception:
            pass
        time.sleep(0.25)
    raise TimeoutError(f"Server at {base_url} did not become ready within {timeout_s}s")


@dataclass
class _ServerHandle:
    proc: subprocess.Popen[str]
    log_file: TextIO
    log_path: str
    draft_model_active: str | None


def _start_server(
    binary: str,
    model_cfg: dict[str, str],
    port: int,
    ctx_size: int,
    stage_profile: bool,
    log_path: str,
    isolated_home: str,
) -> _ServerHandle:
    cmd = [
        binary,
        "serve",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--model",
        model_cfg["model_path"],
        "--preload",
        model_cfg["preload"],
        "--ctx-size",
        str(ctx_size),
    ]
    draft_active: str | None = None
    if model_cfg.get("draft_model") and os.path.exists(model_cfg["draft_model"]):
        draft_active = model_cfg["draft_model"]
        cmd.extend(["--draft-model", draft_active])

    os.makedirs(isolated_home, exist_ok=True)
    env = os.environ.copy()
    env["HOME"] = isolated_home
    if stage_profile:
        env["M1INFER_STAGE_PROFILE"] = "1"
    else:
        env.pop("M1INFER_STAGE_PROFILE", None)

    log_file = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        env=env,
        text=True,
    )
    return _ServerHandle(
        proc=proc,
        log_file=log_file,
        log_path=log_path,
        draft_model_active=draft_active,
    )


def _unload_and_stop(
    base_url: str, handle: _ServerHandle
) -> tuple[dict[str, Any], str]:
    unload_status: dict[str, Any] = {}
    try:
        _http_post_empty(f"{base_url}/unload", timeout=60.0)
        time.sleep(0.5)
        unload_status = _http_json(f"{base_url}/status", timeout=10.0)
    except Exception as exc:
        unload_status = {"error": str(exc)}

    if handle.proc.poll() is None:
        handle.proc.send_signal(signal.SIGTERM)
        try:
            handle.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            handle.proc.kill()
            handle.proc.wait(timeout=10)

    handle.log_file.close()
    with open(handle.log_path, encoding="utf-8", errors="replace") as f:
        log_text = f.read()
    return unload_status, log_text


def _run_case(
    base_url: str,
    model_id: str,
    case: dict[str, Any],
    max_tokens: int,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model_id,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
    }
    if case["endpoint"] == "completions":
        url = f"{base_url}/v1/completions"
        payload["prompt"] = case["prompt"]
    else:
        url = f"{base_url}/v1/chat/completions"
        payload["messages"] = case["messages"]
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    t0 = time.perf_counter()
    resp = _http_json(url, payload=payload, timeout=600.0)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    choice = resp["choices"][0]
    text = (
        choice.get("text") or ""
        if case["endpoint"] == "completions"
        else choice.get("message", {}).get("content") or ""
    )
    timings = resp.get("timings", {})
    return {
        "prompt_n": timings.get("prompt_n"),
        "cache_n": timings.get("cache_n"),
        "prompt_ms": timings.get("prompt_ms"),
        "prompt_per_second": timings.get("prompt_per_second"),
        "predicted_n": timings.get("predicted_n"),
        "predicted_ms": timings.get("predicted_ms"),
        "predicted_per_second": timings.get("predicted_per_second"),
        "prefix_restore_ms": timings.get("prefix_restore_ms"),
        "wall_ms": round(wall_ms, 2),
        "finish_reason": choice.get("finish_reason"),
        "text": text,
        "parity_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def resolve_opencode_bin(explicit: str | None = None) -> str | None:
    """Return an executable OpenCode CLI path, or None if unavailable."""
    if explicit:
        return explicit if os.path.isfile(explicit) and os.access(explicit, os.X_OK) else None
    found = shutil.which("opencode")
    if found:
        return found
    if os.path.isfile(DEFAULT_OPENCODE_BIN) and os.access(DEFAULT_OPENCODE_BIN, os.X_OK):
        return DEFAULT_OPENCODE_BIN
    return None


def build_opencode_config(
    base_url: str,
    model_key: str,
    ctx_size: int = DEFAULT_CTX_SIZE,
) -> dict[str, Any]:
    """Build an isolated OpenCode config pointing directly at m1infer serve."""
    cfg = MODEL_CONFIGS[model_key]
    return {
        "$schema": "https://opencode.ai/config.json",
        "model": f"local/{model_key}",
        "permissions": [
            {"action": "subagent", "resource": "*", "effect": "deny"},
        ],
        "policies": [
            {"action": "tool.use", "resource": "subagent:*", "effect": "deny"},
        ],
        "providers": {
            "local": {
                "name": "Local m1infer (Quiet Run)",
                "package": "@opencode/ai/providers/openai-compatible",
                "settings": {
                    "baseURL": f"{base_url.rstrip('/')}/v1",
                    "apiKey": "local",
                    "timeout": False,
                    "headerTimeout": False,
                    "chunkTimeout": False,
                },
                "models": {
                    model_key: {
                        "modelID": cfg["preload"],
                        "name": f"{cfg['display_name']} (Quiet Run)",
                        "limit": {
                            "context": ctx_size,
                            "output": 16384,
                        },
                        "compatibility": {
                            "reasoningField": "reasoning_content",
                        },
                        "capabilities": {
                            "tools": True,
                            "input": ["text"],
                            "output": ["text"],
                            "reasoning": {"supported": True},
                        },
                    }
                },
            }
        },
    }


def extract_opencode_metrics(
    db_path: str,
    session_id: str | None = None,
) -> dict[str, Any]:
    """Extract per-turn TTFT, prefill/decode tok/s, and cache reuse from opencode.db."""
    if not os.path.exists(db_path):
        return {"session_id": session_id, "status": "missing_db", "turns": [], "summary": {}}

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        conn.row_factory = sqlite3.Row
        if session_id:
            sess = conn.execute(
                "SELECT id, title, tokens_input, tokens_output, tokens_reasoning, "
                "tokens_cache_read, time_created, time_updated, idle_outcome "
                "FROM session_v2 WHERE id = ?",
                (session_id,),
            ).fetchone()
        else:
            sess = conn.execute(
                "SELECT id, title, tokens_input, tokens_output, tokens_reasoning, "
                "tokens_cache_read, time_created, time_updated, idle_outcome "
                "FROM session_v2 ORDER BY time_updated DESC LIMIT 1"
            ).fetchone()
        if sess is None:
            return {"session_id": session_id, "status": "no_session", "turns": [], "summary": {}}

        sid = sess["id"]
        rows = conn.execute(
            "SELECT seq, data FROM session_message "
            "WHERE session_id = ? AND type = 'assistant' ORDER BY seq ASC",
            (sid,),
        ).fetchall()
    finally:
        conn.close()

    turns: list[dict[str, Any]] = []
    cold_prefill_rates: list[float] = []
    warm_prefill_rates: list[float] = []
    decode_rates: list[float] = []
    ttfts_ms: list[float] = []
    total_input = 0
    total_cache_read = 0
    total_output = 0
    tool_call_turns = 0
    error_turns = 0

    for row in rows:
        data = json.loads(row["data"])
        tinfo = data.get("time") or {}
        t_created = tinfo.get("created")
        t_first = tinfo.get("firstToken")
        t_completed = tinfo.get("completed")
        ttft_ms = (
            float(t_first - t_created)
            if t_created is not None and t_first is not None and t_first >= t_created
            else None
        )
        gen_ms = (
            float(t_completed - t_first)
            if t_first is not None and t_completed is not None and t_completed >= t_first
            else None
        )
        tokens = data.get("tokens") or {}
        tok_in = int(tokens.get("input") or 0)
        tok_out = int(tokens.get("output") or 0)
        tok_reason = int(tokens.get("reasoning") or 0)
        tok_cache = int((tokens.get("cache") or {}).get("read") or 0)
        finish = data.get("finish")

        prefill_tps = (
            round(tok_in / (ttft_ms / 1000.0), 3)
            if ttft_ms and ttft_ms > 0 and tok_in > 0
            else None
        )
        decode_tps = (
            round(tok_out / (gen_ms / 1000.0), 3)
            if gen_ms and gen_ms > 0 and tok_out > 0
            else None
        )

        if finish == "tool-calls":
            tool_call_turns += 1
        elif finish == "error":
            error_turns += 1
        total_input += tok_in
        total_cache_read += tok_cache
        total_output += tok_out
        if ttft_ms is not None:
            ttfts_ms.append(ttft_ms)
        if prefill_tps is not None:
            if tok_cache == 0:
                cold_prefill_rates.append(prefill_tps)
            else:
                warm_prefill_rates.append(prefill_tps)
        if decode_tps is not None:
            decode_rates.append(decode_tps)

        turns.append(
            {
                "seq": row["seq"],
                "input_tokens": tok_in,
                "cache_read_tokens": tok_cache,
                "output_tokens": tok_out,
                "reasoning_tokens": tok_reason,
                "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
                "gen_ms": round(gen_ms, 2) if gen_ms is not None else None,
                "prefill_tps": prefill_tps,
                "decode_tps": decode_tps,
                "finish": finish,
            }
        )

    denom = total_input + total_cache_read
    summary = {
        "turn_count": len(turns),
        "tool_call_turns": tool_call_turns,
        "error_turns": error_turns,
        "total_input_tokens": total_input,
        "total_cache_read_tokens": total_cache_read,
        "total_output_tokens": total_output,
        "cache_reuse_ratio": round(total_cache_read / denom, 4) if denom > 0 else 0.0,
        "cold_prefill_tps": cold_prefill_rates[0] if cold_prefill_rates else None,
        "warm_prefill_tps_median": (
            round(statistics.median(warm_prefill_rates), 3) if warm_prefill_rates else None
        ),
        "decode_tps_median": (
            round(statistics.median(decode_rates), 3) if decode_rates else None
        ),
        "ttft_ms_p50": round(statistics.median(ttfts_ms), 2) if ttfts_ms else None,
        "ttft_ms_max": round(max(ttfts_ms), 2) if ttfts_ms else None,
    }
    return {
        "session_id": sid,
        "title": sess["title"],
        "status": sess["idle_outcome"] or "completed",
        "turns": turns,
        "summary": summary,
    }


def run_opencode_pass(
    model_key: str,
    binary: str,
    port: int,
    ctx_size: int,
    tmp_dir: str,
    opencode_bin: str,
    timeout_s: int,
    prompt: str,
    cwd: str,
) -> dict[str, Any]:
    """Run an isolated real-world OpenCode task against m1infer serve and record metrics."""
    cfg = MODEL_CONFIGS[model_key]
    base_url = f"http://127.0.0.1:{port}"
    log_path = os.path.join(tmp_dir, f"{model_key}_opencode_server.log")
    home_dir = os.path.join(tmp_dir, f"home_{model_key}_opencode")
    oc_cfg_path = os.path.join(tmp_dir, f"{model_key}_opencode.json")
    oc_db_path = os.path.join(tmp_dir, f"{model_key}_opencode.db")

    with open(oc_cfg_path, "w", encoding="utf-8") as f:
        json.dump(build_opencode_config(base_url, model_key, ctx_size), f, indent=2)

    swap0 = read_host_swap_mib()
    handle = _start_server(
        binary,
        cfg,
        port,
        ctx_size,
        stage_profile=False,
        log_path=log_path,
        isolated_home=home_dir,
    )
    timed_out = False
    exit_code: int | None = None
    t0 = time.monotonic()
    unload_status: dict[str, Any] = {}
    stderr_tail = ""
    try:
        _wait_ready(base_url, handle.proc)
        env = os.environ.copy()
        env["OPENCODE_CONFIG"] = oc_cfg_path
        env["OPENCODE_DB"] = oc_db_path
        cmd = [
            opencode_bin,
            "--standalone",
            "--auto",
            "--prompt",
            prompt,
            cwd,
        ]
        try:
            proc = subprocess.run(
                cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout_s,
            )
            exit_code = proc.returncode
            stderr_tail = proc.stderr[-1500:]
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            exit_code = -1
            if isinstance(exc.stderr, bytes):
                stderr_tail = exc.stderr.decode("utf-8", errors="replace")[-1500:]
            elif isinstance(exc.stderr, str):
                stderr_tail = exc.stderr[-1500:]
    finally:
        wall_ms = round((time.monotonic() - t0) * 1000.0, 2)
        unload_status, server_log_text = _unload_and_stop(base_url, handle)

    swap1 = read_host_swap_mib()
    metrics = extract_opencode_metrics(oc_db_path)
    server_requests, server_summary = parse_server_request_logs(server_log_text)
    if timed_out:
        metrics["status"] = "timeout"
    metrics.update(
        {
            "prompt": prompt,
            "cwd": cwd,
            "timeout_s": timeout_s,
            "timed_out": timed_out,
            "exit_code": exit_code,
            "wall_ms": wall_ms,
            "host_swap_delta_mib": round(max(0.0, swap1 - swap0), 2),
            "unload_reserved_bytes": unload_status.get("memory_ledger", {}).get(
                "reserved_bytes"
            ),
            "server_requests": server_requests,
            "server_summary": server_summary,
        }
    )
    if stderr_tail and (timed_out or (exit_code not in (0, None))):
        metrics["stderr_tail"] = stderr_tail
    return metrics


def run_model_benchmark(
    model_key: str,
    binary: str,
    port: int,
    ctx_size: int,
    parity_tokens: int,
    skip_profile: bool,
    tmp_dir: str,
    opencode_opts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = MODEL_CONFIGS[model_key]
    base_url = f"http://127.0.0.1:{port}"
    suite = build_prompt_suite()

    print(
        f"\n=== [{cfg['display_name']}] Pass A: Unprofiled Quiet Run (ctx={ctx_size}) ===",
        flush=True,
    )
    unprofiled_cases: dict[str, Any] = {}
    swap_before = read_host_swap_mib()
    peak_reserved = 0
    peak_phys = 0
    subpasses = [
        (
            "cold",
            [
                ("cold_64", parity_tokens),
                ("cold_256", parity_tokens),
                ("cold_1024", parity_tokens),
                ("cold_4096", parity_tokens),
            ],
        ),
        (
            "warm",
            [
                ("warm_base_1024", 1),
                ("warm_suffix_64", parity_tokens),
                ("warm_suffix_256", parity_tokens),
            ],
        ),
    ]
    subpass_audits: dict[str, Any] = {}
    loaded_status: dict[str, Any] = {}
    final_status: dict[str, Any] = {}
    unload_status: dict[str, Any] = {}
    draft_active: str | None = None
    quiet_before = sample_quiet_state()

    for sub_name, case_list in subpasses:
        sub_swap0 = read_host_swap_mib()
        log_a = os.path.join(tmp_dir, f"{model_key}_pass_a_{sub_name}.log")
        home_a = os.path.join(tmp_dir, f"home_{model_key}_pass_a_{sub_name}")
        handle = _start_server(
            binary,
            cfg,
            port,
            ctx_size,
            stage_profile=False,
            log_path=log_a,
            isolated_home=home_a,
        )
        draft_active = handle.draft_model_active
        try:
            sub_loaded = _wait_ready(base_url, handle.proc)
            if not loaded_status:
                loaded_status = sub_loaded
            peak_reserved = max(
                peak_reserved,
                sub_loaded.get("memory_ledger", {}).get("reserved_bytes", 0),
            )
            peak_phys = max(
                peak_phys,
                sub_loaded.get("memory_pressure", {}).get("phys_footprint_bytes", 0),
            )
            for case_name, max_tok in case_list:
                c = suite[case_name]
                res = _run_case(base_url, cfg["preload"], c, max_tok)
                st = _http_json(f"{base_url}/status", timeout=10.0)
                peak_reserved = max(
                    peak_reserved,
                    st.get("memory_ledger", {}).get("reserved_bytes", 0),
                )
                peak_phys = max(
                    peak_phys,
                    st.get("memory_pressure", {}).get("phys_footprint_bytes", 0),
                )
                res["kind"] = c["kind"]
                res["target_t"] = c["target_t"]
                if case_name == "warm_base_1024":
                    res["parity_sha256"] = None
                unprofiled_cases[case_name] = res
                print(
                    f"  {case_name:16s} prompt_n={res['prompt_n']:4} cache_n={res['cache_n']:4} "
                    f"prompt_ms={res['prompt_ms']:8.1f} prompt_tps={res['prompt_per_second']:6.1f} "
                    f"pred_n={res['predicted_n']:2} pred_tps={res['predicted_per_second']:5.2f}",
                    flush=True,
                )
            final_status = _http_json(f"{base_url}/status", timeout=10.0)
        finally:
            unload_status, _ = _unload_and_stop(base_url, handle)

        sub_swap1 = read_host_swap_mib()
        subpass_audits[sub_name] = {
            "host_swap_before_mib": sub_swap0,
            "host_swap_after_mib": sub_swap1,
            "host_swap_delta_mib": round(max(0.0, sub_swap1 - sub_swap0), 2),
            "unload_reserved_bytes": unload_status.get("memory_ledger", {}).get(
                "reserved_bytes"
            ),
        }

    swap_after_a = read_host_swap_mib()
    quiet_after = sample_quiet_state()
    host_swap_delta_a = round(max(0.0, swap_after_a - swap_before), 2)
    unload_reserved = unload_status.get("memory_ledger", {}).get("reserved_bytes")
    print(
        f"  [Pass A audit] host_swap_delta={host_swap_delta_a:.2f} MiB "
        f"peak_reserved={peak_reserved / (1024**3):.2f} GiB "
        f"unload_reserved={unload_reserved} "
        f"contended={quiet_before['contended'] or quiet_after['contended']}",
        flush=True,
    )

    profiled_cases: dict[str, Any] = {}
    if not skip_profile:
        print(
            f"=== [{cfg['display_name']}] Pass B: Stage-Profiled Waterfall (M1INFER_STAGE_PROFILE=1) ===",
            flush=True,
        )
        for case_name in ("cold_64", "cold_256", "cold_1024", "cold_4096"):
            swap_p0 = read_host_swap_mib()
            log_p = os.path.join(tmp_dir, f"{model_key}_prof_{case_name}.log")
            home_p = os.path.join(tmp_dir, f"home_{model_key}_prof_{case_name}")
            p_handle = _start_server(
                binary,
                cfg,
                port,
                ctx_size,
                stage_profile=True,
                log_path=log_p,
                isolated_home=home_p,
            )
            try:
                _wait_ready(base_url, p_handle.proc)
                res = _run_case(
                    base_url, cfg["preload"], suite[case_name], max_tokens=1
                )
            finally:
                p_unload, log_text = _unload_and_stop(base_url, p_handle)

            swap_p1 = read_host_swap_mib()
            parsed = parse_stage_profile(log_text)
            profiled_cases[case_name] = {
                "prompt_n": res["prompt_n"],
                "cache_n": res["cache_n"],
                "prompt_ms": res["prompt_ms"],
                "prompt_per_second": res["prompt_per_second"],
                "host_swap_delta_mib": round(max(0.0, swap_p1 - swap_p0), 2),
                "unload_reserved_bytes": p_unload.get("memory_ledger", {}).get(
                    "reserved_bytes"
                ),
                "stage_profile": parsed,
            }
            print(
                f"  {case_name:12s} prompt_n={res['prompt_n']:4} "
                f"prompt_ms={res['prompt_ms']:8.1f} "
                f"buckets_total={parsed['buckets_total_ms']} ms "
                f"buckets={parsed['buckets_ms']}",
                flush=True,
            )

    opencode_result: dict[str, Any] | None = None
    if opencode_opts:
        print(
            f"=== [{cfg['display_name']}] Pass C: Real-World OpenCode Run ===",
            flush=True,
        )
        opencode_result = run_opencode_pass(
            model_key=model_key,
            binary=binary,
            port=port,
            ctx_size=ctx_size,
            tmp_dir=tmp_dir,
            opencode_bin=opencode_opts["bin"],
            timeout_s=opencode_opts["timeout_s"],
            prompt=opencode_opts["prompt"],
            cwd=opencode_opts["cwd"],
        )
        s = opencode_result.get("summary") or {}
        ss = opencode_result.get("server_summary") or {}
        print(
            f"  [opencode] status={opencode_result['status']} wall_ms={opencode_result['wall_ms']:.1f} "
            f"turns={s.get('turn_count', 0)} tools={s.get('tool_call_turns', 0)} "
            f"errors={s.get('error_turns', 0)} cold_tps={s.get('cold_prefill_tps')} "
            f"warm_tps={s.get('warm_prefill_tps_median')} decode_tps={s.get('decode_tps_median')} "
            f"cache_reuse={s.get('cache_reuse_ratio', 0.0):.2%} "
            f"srv_cache_reuse={ss.get('cache_reuse_ratio', 0.0):.2%} "
            f"(srv_reqs={ss.get('request_count', 0)} srv_warm={ss.get('warm_request_count', 0)})",
            flush=True,
        )

    result = {
        "display_name": cfg["display_name"],
        "model_path": cfg["model_path"],
        "draft_model": draft_active,
        "ctx_size": ctx_size,
        "quiet_check": {
            "before": quiet_before,
            "after": quiet_after,
            "contended": (
                quiet_before["contended"]
                or quiet_after["contended"]
                or host_swap_delta_a > 0.0
            ),
        },
        "memory_audit": {
            "host_swap_before_mib": swap_before,
            "host_swap_after_pass_a_mib": swap_after_a,
            "host_swap_delta_pass_a_mib": host_swap_delta_a,
            "subpass_audits": subpass_audits,
            "loaded_ledger": loaded_status.get("memory_ledger"),
            "final_ledger": final_status.get("memory_ledger"),
            "peak_reserved_bytes": peak_reserved,
            "peak_phys_footprint_bytes": peak_phys,
            "unload_reserved_bytes": unload_reserved,
            "unload_coordinator_state": unload_status.get("coordinator_state"),
        },
        "unprofiled_cases": unprofiled_cases,
        "profiled_cases": profiled_cases,
    }
    if opencode_result is not None:
        result["opencode"] = opencode_result
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--models",
        default="qwen4,qwen36",
        help="Comma-separated model keys to run sequentially (qwen4, qwen36)",
    )
    parser.add_argument("--binary", default=DEFAULT_BINARY)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--ctx-size", type=int, default=DEFAULT_CTX_SIZE)
    parser.add_argument("--parity-tokens", type=int, default=32)
    parser.add_argument("--skip-profile", action="store_true")
    parser.add_argument(
        "--opencode",
        action="store_true",
        help="Run Pass C: isolated real-world OpenCode benchmark against m1infer serve",
    )
    parser.add_argument(
        "--opencode-bin",
        default=None,
        help="Path to opencode CLI binary (defaults to PATH or ~/.opencode/bin/opencode)",
    )
    parser.add_argument(
        "--opencode-timeout",
        type=int,
        default=DEFAULT_OPENCODE_TIMEOUT_S,
        help="External timeout in seconds for each OpenCode run (default: 300)",
    )
    parser.add_argument(
        "--opencode-prompt",
        default=DEFAULT_OPENCODE_PROMPT,
        help="Prompt passed to OpenCode --prompt for Pass C",
    )
    parser.add_argument(
        "--opencode-cwd",
        default=os.getcwd(),
        help="Workspace directory passed to OpenCode for Pass C (default: cwd)",
    )
    parser.add_argument("--out", required=True, help="Output JSON path")
    parser.add_argument(
        "--compare-parity",
        help="Optional baseline JSON to verify exact greedy continuation parity",
    )
    args = parser.parse_args(argv)

    model_keys = [m.strip() for m in args.models.split(",") if m.strip()]
    for k in model_keys:
        if k not in MODEL_CONFIGS:
            parser.error(f"Unknown model key {k!r}; choose from {sorted(MODEL_CONFIGS)}")

    opencode_opts: dict[str, Any] | None = None
    if args.opencode:
        oc_bin = resolve_opencode_bin(args.opencode_bin)
        if not oc_bin:
            parser.error(
                "OpenCode CLI not found (install opencode or pass --opencode-bin)"
            )
        opencode_opts = {
            "bin": oc_bin,
            "timeout_s": args.opencode_timeout,
            "prompt": args.opencode_prompt,
            "cwd": os.path.abspath(args.opencode_cwd),
        }

    git_sha = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], text=True
    ).strip()

    report: dict[str, Any] = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha,
        "ctx_size": args.ctx_size,
        "parity_tokens": args.parity_tokens,
        "models": {},
    }

    with tempfile.TemporaryDirectory(prefix="m1infer_prefill_qr_") as tmp_dir:
        for k in model_keys:
            report["models"][k] = run_model_benchmark(
                model_key=k,
                binary=args.binary,
                port=args.port,
                ctx_size=args.ctx_size,
                parity_tokens=args.parity_tokens,
                skip_profile=args.skip_profile,
                tmp_dir=tmp_dir,
                opencode_opts=opencode_opts,
            )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(f"\nWrote report to {args.out}", flush=True)

    if args.compare_parity:
        with open(args.compare_parity, encoding="utf-8") as f:
            baseline = json.load(f)
        ok, mismatches = compare_parity(baseline, report)
        if ok:
            print("PARITY CHECK: PASS (all greedy continuations match exactly)")
            return 0
        print("PARITY CHECK: FAIL")
        for m in mismatches:
            print(f"  - {m}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
