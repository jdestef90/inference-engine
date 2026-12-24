#!/usr/bin/env python3
"""Tier-2 release-gate benchmark suite for m1infer (issue #32).

Zero-dependency stdlib Python 3. Gates m1infer against
``docs/benchmarks/m1-16gb-baseline.json`` and the quantitative release gates
in ``docs/ARCHITECTURE.md`` across the v1 models plus ``qwen4exp``:

  parity        greedy temp=0 top-1 + 32-token exact match and logit cosine
                >= 0.999 (>= 0.9999 with the F16 KV toggle) vs a llama-server
                oracle, on Cold Prefills and branched Warm Prefix Turns.
                Logits: ``m1infer bench --dump-logits`` (raw f32) vs the
                oracle's full-vocab logprobs (n_predict=1, n_probs=vocab).
                Both sides are compared as log-probabilities (m1infer logits
                through log-softmax), so the cosine is invariant to any
                constant added to the raw logits (see normalize_logits).
  performance   >= 2x TTFT improvement on branched Warm Prefix Turns (target
                >= 10x on hybrid-SSM, reported but not the hard gate),
                >= 2x Model-Swap return TTFT, < 5 s MoE cold loads,
                >= 1.0x dense Cold Prefill vs baseline, decode floors
                (Qwen3.5-4B >= 16.0, Gemma-4-12b+MTP >= 9.6,
                Gemma-4-26B-A4B >= 8.5, Qwen3.6-35B-A3B >= 10.5,
                Qwen4-35B-A3B >= 7.8 tok/s; MoE also >= 90% Expert Cache
                hits).
  pingpong      Multi-Session Ping-Pong on Qwen3.5-4B / Qwen3.6-35B-A3B:
                ~64K main + ~16K subagent + ~2K stray, then return to main:
                > 90% prefix reuse (cache_n), < 2 s return TTFT,
                0.00 MiB serve-process swap growth (host vm.swapusage is
                reported alongside as a diagnostic).
  memory        full Model-Swap rotation (all discovered models, Qwen4
                included) at the 13.5 GiB ceiling: 0.00 MiB serve-process
                swap growth, < 50 MiB phys_footprint within 2 s of
                synchronous POST /unload.
  subagent      Sub-agent handoff (#95, qwen35 dense bench path): spill an
                ~8K main prefix to the Prefix Store, run one sub-agent turn
                on a separate prompt, restore the main prefix, then one warm
                main turn. Reports whether the restored turn evaluated only
                the suffix (not a full re-prefill), TTFT before/after,
                spill/restore time and bytes and the swap delta. This is a
                REPORTED METRIC, NOT A GATE YET: it is opt-in (--gates
                subagent), never FAILs the gate, and is promoted to a hard
                gate only after two stable baseline runs. Other bench paths
                are explicitly unwired (reported with the reason).

Per-process swap is the SWAPPED column of `vmmap -summary <pid>` on the
serve process and is what the Model-Swap / Ping-Pong gates attribute;
host-wide `vm.swapusage` is noisy from unrelated processes and is used only
by the quiet-check contention sampler.

Honest SKIP policy (explicit, never silent): a hard gate that cannot run
(missing model file, missing/unusable oracle, bench mode not wired for the
architecture) is reported as SKIP with the reason and makes the process exit
non-zero, exactly like a FAIL. ``--allow-skip`` downgrades hard-gate SKIPs
to warnings (exit 0 if nothing FAILed) for subset/smoke runs; gates not
selected with ``--gates`` are not executed and do not affect the exit code.
Warm Prefix parity runs for all four models: Dense models use the dense
``bench --warm-prefix`` path and the MoE models (qwen35moe/gemma4moe) the
wired MoE warm path (same PrefixPool/PrefixStore APIs as serve). The
deterministic ``--prefix-store-evict-test`` / ``--prefix-store-64k-bench``
sub-modes remain explicitly unwired for MoE (bench exits 2, never silently
cold). Scaled-down ping-pong runs
(``--pingpong-*`` overrides) are labeled with the token counts actually used
and are smoke runs, not the full gate.

Workload Tiers (``--tier``) set the generated-token budget of the decode
measurements: ``short`` 256, ``medium`` 1024, ``long`` 4096. The gating
default is the medium tier (1024 generated tokens); ``--decode-tokens N``
overrides the tier. Prompt length is independent and unchanged (1024 cold /
4096 warm prefix). Per-tier wall-clock cost is printed (and available in
``--dry-run``) before a run so the long tier's price is visible: qwen4exp at
~2.5 tok/s spends about 27 minutes generating 4096 tokens.

Quiet-machine protocol (#94): the Cold Prefill turn is repeated N times
(``--repetitions``, default 3) and gated on the median while every sample is
kept. ``--quiet-check`` records the 1-minute load average, the vm.swapusage
delta and the ``pmset -g therm`` thermal/power state around each repetition
(and the full sample set is attached to every gate result derived from that
measurement, MoE included); a contended run is labelled (not failed) unless
the explicit ``--quiet-abort`` hard-abort flag is given (it implies
``--quiet-check``).

Usage: bench_suite.py --m1infer PATH [--gates parity,performance,...]
       [--models-dir DIR] [--model NAME=PATH ...] [--out results.json]
       [--tier short|medium|long] [--decode-tokens N]
       [--allow-skip] [--no-f16-parity] [--dry-run]
"""

import argparse
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

# --------------------------------------------------------------------------
# Model specs (canonical v1 names from docs/ARCHITECTURE.md / ADR-0003)
# --------------------------------------------------------------------------
MODEL_SPECS = {
    "Qwen3.5-4B": {
        "candidates": ["Qwen3.5-4B-UD-Q4_K_XL.gguf"],
        "draft_candidates": [],
        "kind": "dense",          # qwen35 RAM-Resident
        "moe": False,
        "decode_gate_tps": 16.0,
    },
    "Gemma-4-12b": {
        "candidates": ["gemma-4-12b-it-UD-Q5_K_XL.gguf"],
        "draft_candidates": ["mtp-gemma-4-12b-it.gguf"],
        "kind": "dense",          # gemma4 RAM-Resident, + MTP draft
        "moe": False,
        "decode_gate_tps": 9.6,
    },
    "Qwen3.6-35B-A3B": {
        "candidates": [
            "Qwen3.6-35B-A3B-IQ4_XS/Qwen_Qwen3.6-35B-A3B-IQ4_XS.gguf",
            "Qwen3.6-35B-A3B-IQ4_XS.gguf",
        ],
        "draft_candidates": [],
        "kind": "moe",            # qwen35moe Expert-Streamed
        "moe": True,
        "decode_gate_tps": 10.5,
    },
    "Gemma-4-26B-A4B": {
        "candidates": ["gemma-4-26B-A4B-it-UD-IQ4_NL.gguf"],
        "draft_candidates": [],
        "kind": "moe",            # gemma4 (is_moe) Expert-Streamed
        "moe": True,
        "decode_gate_tps": 8.5,
    },
    "Qwen4-35B-A3B": {
        # Split GGUF: the first shard is the entry point (the second is opened
        # through it). ~11 GiB of the file is the NVMe-streamed PLE table.
        "candidates": ["Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf"],
        "draft_candidates": [],
        "kind": "moe",            # qwen4exp Expert-Streamed
        "moe": True,
        # 0.95x of the measured 8.2 tg t/s baseline floor.
        "decode_gate_tps": 7.8,
    },
    "Qwen3-Next-80B-A3B": {
        "candidates": [
            "Qwen3-Next-80B-A3B-Instruct-IQ4_XS/Qwen_Qwen3-Next-80B-A3B-Instruct-IQ4_XS.gguf",
            "Qwen_Qwen3-Next-80B-A3B-Instruct-IQ4_XS.gguf",
        ],
        "draft_candidates": [],
        "kind": "moe",            # qwen3next Expert-Streamed
        "moe": True,
        # 0.95x of matched-memory bmoe decode reference (9.158 tok/s at 10 GiB cache).
        # Default 4 GiB bmoe cache (6.607 tok/s) is tracked alongside it in
        # workload_tiers.bmoe_decode_references.
        "decode_gate_tps": 8.7,
    },
}
HYBRID_SSM_MODELS = ["Qwen3.5-4B", "Qwen3.6-35B-A3B"]
# Open-ended enumeration prompt: reaches the full 32 generated tokens on
# both qwen35 and gemma4 (gemma4 emits <turn|> early on short-QA prompts,
# which would truncate the 32-token exact-match comparison).
DEFAULT_COLD_PROMPT = "Count from one to one hundred, separating each number with a comma: 1, 2, 3,"
# Branch suffix for the Warm Prefix parity gate. It continues the counting
# pattern of DEFAULT_COLD_PROMPT so the next-token distribution is decisive:
# the oracle's top-1/top-2 margin at the branch tip is several nats, which
# makes a 32-token greedy-chain comparison meaningful. The previous
# open-ended suffix (" And then briefly continue.") ended mid-sentence and
# left the distribution nearly flat (oracle top-1/top-2 margin 0.14 nats on
# Qwen3.6-35B-A3B, 0.08 on Gemma-4-26B-A4B), so the greedy chains diverged on
# the first coin-flip token and the check said nothing about the branch.
# See notes/t56.md.
BRANCH_SUFFIX = " 4, 5, 6,"
COSINE_GATE_Q8 = 0.999
COSINE_GATE_F16 = 0.9999
TTFT_IMPROVEMENT_GATE = 2.0
TTFT_TARGET_HYBRID = 10.0
MOE_COLD_LOAD_GATE_S = 5.0
MOE_EXPERT_HIT_GATE = 0.90
# Decode length used when measuring the MoE Expert Cache hit rate. The hit
# rate is a warm/steady-state property: a 64-token run from cold is dominated
# by compulsory first-touch misses (on these two models even an *infinite*
# cache scores only ~0.81/0.86 there), so the 0.90 gate cannot say anything
# about the cache policy at that length. Measure over at least the Mode-B
# decode boundary (256 tokens) instead; the 0.90 threshold itself is unchanged.
MOE_WARM_DECODE_TOKENS = 256
PINGPONG_REUSE_GATE = 0.90
PINGPONG_TTFT_GATE_MS = 2000.0
MEMORY_CEILING_GIB = 13.5
UNLOAD_FOOTPRINT_GATE_MIB = 50.0
UNLOAD_FOOTPRINT_WINDOW_S = 2.0
# A restored main turn may evaluate the suffix plus the new turn's tokens; a
# little slack covers BOS/template tokens, but it must never re-prefill the
# whole main prefix. Mirrors `kSubagentSuffixSlack` in src/cli/main.cpp; a
# unit test pins the two values together.
SUBAGENT_SUFFIX_SLACK = 2
# Decode floors were recorded from 64-token decode runs. At any other
# generated length the floor comparison is REPORTED (re-baseline required),
# not gated, until the measurement phase records new values.
DECODE_FLOOR_REFERENCE_TOKENS = 64
# Quiet-machine measurement protocol (#94).
DEFAULT_REPETITIONS = 3
QUIET_LOAD_AVG_MAX = 2.0
QUIET_SWAP_DELTA_MAX_MIB = 0.0
QUIET_CPU_LIMIT_MIN = 100
COLD_PREFILL_METRIC_KEYS = ("prompt_per_second", "prefill_ms",
                           "predicted_per_second", "load_ms")


# --------------------------------------------------------------------------
# Workload tiers: generated-token budgets for decode measurements. These are
# independent of prompt length (the suite keeps its 1024 cold / 4096 warm
# prefix). The gating default is the medium tier (1024 generated tokens);
# short (256) and long (4096) are opt-in.
#
# AUTHORITY: this table is the single source of truth. It is mirrored in
# src/cli/main.cpp (--tier parsing), docs/benchmarks/m1-16gb-baseline.json
# (workload_tiers.tiers), docs/benchmarks/BENCH_SUITE.md and GLOSSARY.md;
# tests pin the C++ chain and the baseline JSON back to these values.
# --------------------------------------------------------------------------
WORKLOAD_TIERS = {"short": 256, "medium": 1024, "long": 4096}
DEFAULT_GENERATED_TOKENS = WORKLOAD_TIERS["medium"]

# Reference decode rates (tok/s) for cost estimates only -- NOT gates. The
# qwen4exp figure is the planning number quoted in #93 (its PLE table streams
# from NVMe); the others are the current decode gate floors.
TIER_REFERENCE_TPS = {
    "Qwen3.5-4B": 16.0,
    "Gemma-4-12b": 9.6,
    "Qwen3.6-35B-A3B": 10.5,
    "Gemma-4-26B-A4B": 8.5,
    "Qwen4-35B-A3B": 2.5,
    "Qwen3-Next-80B-A3B": 5.38,
}


# --------------------------------------------------------------------------
# Pure helpers (unit-tested in test_bench_suite.py)
# --------------------------------------------------------------------------
def moe_decode_tokens(requested):
    """Decode length used for the MoE Expert Cache hit-rate measurement.

    Never shorter than MOE_WARM_DECODE_TOKENS so the rate reflects a warm
    cache; a caller asking for a longer run keeps its length.
    """
    return max(int(requested), MOE_WARM_DECODE_TOKENS)


def cosine(a, b):
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    dot = na = nb = 0.0
    for i in range(n):
        x, y = float(a[i]), float(b[i])
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))


def argmax(vec):
    best_i, best_v = 0, None
    for i, v in enumerate(vec):
        if best_v is None or v > best_v:
            best_i, best_v = i, v
    return best_i


def logsumexp(vec):
    m = max(vec)
    return m + math.log(sum(math.exp(v - m) for v in vec))


def normalize_logits(logits):
    """Map raw logits to log-probabilities for a shift-invariant comparison.

    Cosine similarity is not invariant to adding a constant to one vector.
    The previous alignment shifted the oracle logprobs by LSE(m1infer logits)
    to put them on the m1infer logit scale, which makes the score depend on
    the arbitrary additive constant of m1infer's logits: a near-perfect match
    could score far below 1 (e.g. 0.9905) just because the two distributions'
    partition functions differed slightly.

    Normalizing both sides to log-softmax removes that constant:

        cos(logsoftmax(m1), oracle_logprobs)

    equals ``cos(m1 - LSE(m1), oracle)`` and is unchanged by any constant
    added to ``m1`` (log-softmax subtracts it). The oracle logprobs are
    already log-softmax (LSE == 0), so they are used as returned."""
    if not logits:
        return []
    shift = logsumexp(logits)
    return [v - shift for v in logits]


def parse_bench_output(text):
    """Parse `m1infer bench` stdout: key=value summary lines, token-id
    lists, generated_text, and the warm-mode `parity cosine=...` line."""
    out = {}
    if not text:
        return out
    for line in text.splitlines():
        if line.startswith("generated_text="):
            out["generated_text"] = line[len("generated_text="):]
            continue
        m = re.match(r"prompt_token_ids=\[(.*)\]\s*$", line.strip())
        if m:
            out["prompt_token_ids"] = [int(x) for x in m.group(1).split(",") if x.strip()]
            continue
        m = re.match(r"generated_token_ids=\[(.*)\]\s*$", line.strip())
        if m:
            out["generated_token_ids"] = [int(x) for x in m.group(1).split(",") if x.strip()]
            continue
        m = re.match(r"warm_branch_token_ids=\[(.*)\]\s*$", line.strip())
        if m:
            out["warm_branch_token_ids"] = [int(x) for x in m.group(1).split(",") if x.strip()]
            continue
        if line.startswith("subagent_handoff "):
            # Sub-agent handoff scenario summary (Issue #95). Prefix every field
            # so it cannot collide with the plain bench summary keys.
            for tok in line.split()[1:]:
                if "=" not in tok:
                    continue
                k, _, v = tok.partition("=")
                try:
                    out["handoff_" + k] = int(v)
                except ValueError:
                    try:
                        out["handoff_" + k] = float(v)
                    except ValueError:
                        out["handoff_" + k] = v
            continue
        if "turn3_branched_warm" in line and "cache_n=" in line:
            for tok in line.split():
                if tok.startswith("cache_n="):
                    try:
                        out["warm_turn3_cache_n"] = int(tok[len("cache_n="):])
                    except ValueError:
                        pass
            continue
        if line.startswith("parity "):
            for tok in line.split():
                if tok.startswith("branch_cosine="):
                    try:
                        out["parity_cosine"] = float(tok[len("branch_cosine="):])
                    except ValueError:
                        pass
                elif tok.startswith("cosine="):
                    try:
                        out["parity_cosine"] = float(tok[len("cosine="):])
                    except ValueError:
                        pass
                elif tok.startswith("token_match="):
                    a, _, b = tok[len("token_match="):].partition("/")
                    try:
                        out["parity_token_match"] = (int(a), int(b))
                    except ValueError:
                        pass
                elif tok.startswith("cache_n="):
                    try:
                        out["cache_n"] = int(tok[len("cache_n="):])
                    except ValueError:
                        pass
                elif tok.startswith("scenario="):
                    out["warm_scenario"] = tok[len("scenario="):]
            continue
        if "=" in line and ("model=" in line or "prompt_n=" in line or "prefix_store" in line):
            for tok in line.split():
                if "=" not in tok or tok.startswith("model="):
                    continue
                k, _, v = tok.partition("=")
                try:
                    out[k] = int(v)
                except ValueError:
                    try:
                        out[k] = float(v)
                    except ValueError:
                        out[k] = v
    return out


def _num(entry, *keys):
    cur = entry
    for k in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    return cur if isinstance(cur, (int, float)) else None


def bmoe_decode_references(data):
    """Extract matched-memory (~9-10 GiB) and default (4 GiB) bmoe decode refs."""
    wt = data.get("workload_tiers") or {}
    refs = {}
    raw = wt.get("bmoe_decode_references") or {}
    for name, entry in raw.items():
        if not isinstance(entry, dict):
            continue
        refs[name] = {
            "cache_4gib_default_tps": entry.get("cache_4gib_default_tps"),
            "cache_matched_tps": entry.get("cache_matched_tps"),
            "matched_cache_mib": entry.get("matched_cache_mib"),
            "source": entry.get("source"),
        }
    return refs


def baseline_summary(data):
    """Extract per-model reference numbers from m1-16gb-baseline.json."""
    summary = {}
    wt = data.get("workload_tiers") or {}
    bench_prefill = wt.get("cold_prefill_tps") or {}
    bmoe_refs = bmoe_decode_references(data)
    models = data.get("models") or {}
    all_names = list(dict.fromkeys(list(models) + list(bench_prefill) + list(bmoe_refs)))
    for name in all_names:
        m = models.get(name) or {}
        cold_sweep = m.get("cold_sweep") or {}
        prefill_tps = None
        for plen in ("1024", "4096", "8192", "16384"):
            v = _num(cold_sweep.get(plen, {}), "timings", "prompt_per_second")
            if v is not None:
                prefill_tps = v
                break
        tier_entries = bench_prefill.get(name) if isinstance(bench_prefill.get(name), dict) else {}
        bench_by_tier = {}
        for tier_name, tv in tier_entries.items():
            if isinstance(tv, dict) and isinstance(tv.get("median_tps"), (int, float)):
                bench_by_tier[tier_name] = float(tv["median_tps"])
            elif isinstance(tv, (int, float)):
                bench_by_tier[tier_name] = float(tv)
        bench_prefill_tps = None
        for tier_name in ("medium", "short", "long"):
            if tier_name in bench_by_tier:
                bench_prefill_tps = bench_by_tier[tier_name]
                break
        cold_load_ms = _num(m.get("cold_load", {}), "total_wall_ms")
        entry = {
            "cold_load_s": (cold_load_ms / 1000.0) if cold_load_ms is not None else None,
            # Legacy key: serve-path cold_sweep measurement.
            "cold_prefill_tps": prefill_tps,
            "cold_prefill_serve_tps": prefill_tps,
            # Bench-path cold prefill median from workload_tiers.cold_prefill_tps.
            # Never falls back to serve-path cold_sweep.
            "cold_prefill_bench_tps": bench_prefill_tps,
            "cold_prefill_bench_by_tier": bench_by_tier,
            "cold_prefill_1024_tps": _num(cold_sweep.get("1024", {}), "timings", "prompt_per_second"),
            "warm_branched_ttft_ms": _num(
                (m.get("warm_prefix") or {}).get("turn3_branched_warm", {}),
                "ttft_first_token_ms"),
            "warm_turn1_ttft_ms": _num(
                (m.get("warm_prefix") or {}).get("turn1_cold", {}),
                "ttft_first_token_ms"),
        }
        if name in bmoe_refs:
            entry["bmoe_decode_reference"] = bmoe_refs[name]
        summary[name] = entry
    return summary


def baseline_swap_returns(data):
    """model -> baseline swap-return TTFT (ms) from swaps.swap_back_* entries."""
    out = {}
    for pair in (data.get("swaps") or {}).values():
        if not isinstance(pair, dict):
            continue
        for key, entry in pair.items():
            if key.startswith("swap_back") and isinstance(entry, dict):
                model = entry.get("model")
                ttft = entry.get("ttft_first_token_ms")
                if model and isinstance(ttft, (int, float)):
                    out[model] = float(ttft)
    return out


def parse_swap_used_mib(raw):
    if not raw:
        return None
    m = re.search(r"used\s*=\s*([\d.]+)M", raw)
    return float(m.group(1)) if m else None


def swap_delta_mib(before, after):
    if before is None or after is None:
        return None
    return round(after - before, 2)


def parse_vmmap_swapped_mib(text):
    """SWAPPED column of `vmmap -summary`'s TOTAL row, in MiB.

    The TOTAL row is: VIRTUAL RESIDENT DIRTY SWAPPED VOLATILE NONVOL EMPTY
    REGION_COUNT, with size suffixes K/M/G. This is the only per-process swap
    figure macOS exposes, so it is what the memory gates attribute.
    """
    if not text:
        return None
    m = re.search(r"^TOTAL\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)", text, re.MULTILINE)
    if not m:
        return None
    raw = m.group(4)
    try:
        if raw[-1].isalpha():
            val, unit = float(raw[:-1]), raw[-1]
        else:
            val, unit = float(raw), "B"
    except ValueError:
        return None
    if unit == "K":
        return val / 1024.0
    if unit == "G":
        return val * 1024.0
    if unit == "B":
        return val / (1024.0 * 1024.0)
    return val  # M


def parse_footprint_mib(text):
    if not text:
        return None
    m = re.search(r"Footprint:\s*([\d.]+)\s*(KB|MB|GB|B)\b", text)
    if not m:
        return None
    val, unit = float(m.group(1)), m.group(2)
    if unit == "KB":
        return val / 1024.0
    if unit == "GB":
        return val * 1024.0
    if unit == "B":
        return val / (1024.0 * 1024.0)
    return val


def ttft_improvement(baseline_ms, measured_ms):
    if baseline_ms is None or measured_ms is None or measured_ms <= 0:
        return None
    return baseline_ms / measured_ms


def resolve_workload_tokens(tier=None, decode_tokens=None):
    """Generated-token budget for a run: explicit --decode-tokens wins, then
    --tier, then the gating default."""
    if decode_tokens is not None:
        return int(decode_tokens)
    if tier:
        if tier not in WORKLOAD_TIERS:
            raise ValueError(f"unknown workload tier {tier!r}; "
                             f"choose from {sorted(WORKLOAD_TIERS)}")
        return WORKLOAD_TIERS[tier]
    return DEFAULT_GENERATED_TOKENS


def workload_source(tier=None, decode_tokens=None):
    """Which flag actually decided the generated-token budget."""
    if decode_tokens is not None:
        return "--decode-tokens"
    if tier:
        return "--tier"
    return "default"


def effective_quiet_check(quiet_check, quiet_abort):
    """--quiet-abort is only meaningful with quiet sampling, so it implies
    --quiet-check rather than being silently inert."""
    return bool(quiet_check or quiet_abort)


def estimate_runtime_s(generated_tokens, tps):
    """Rough decode wall-clock (s) for `generated_tokens` at `tps` tok/s."""
    if not tps or tps <= 0 or generated_tokens is None:
        return None
    return float(generated_tokens) / float(tps)


def tier_cost_table(models=None, reference_tps=None):
    """tier -> {model: estimated decode seconds}. Planning estimates only."""
    tps = reference_tps or TIER_REFERENCE_TPS
    names = list(models) if models else list(MODEL_SPECS)
    table = {}
    for tier, tokens in WORKLOAD_TIERS.items():
        table[tier] = {n: estimate_runtime_s(tokens, tps.get(n)) for n in names}
    return table


def _fmt_duration(seconds):
    if seconds is None:
        return "n/a"
    if seconds < 90:
        return f"{seconds:.0f}s"
    return f"{seconds / 60.0:.1f}min"


def format_tier_cost_table(models=None, reference_tps=None):
    """Human-readable per-tier cost lines (printed before a run/dry-run)."""
    table = tier_cost_table(models, reference_tps)
    names = list(models) if models else list(MODEL_SPECS)
    lines = ["per-tier decode cost (planning estimates, reference tok/s):"]
    for tier, tokens in WORKLOAD_TIERS.items():
        default = " [gate default]" if tokens == DEFAULT_GENERATED_TOKENS else ""
        cells = ", ".join(f"{n}={_fmt_duration(table[tier].get(n))}" for n in names)
        lines.append(f"  {tier} ({tokens} generated tokens){default}: {cells}")
    return lines


def baseline_workload_tiers(data):
    """Tier -> generated tokens recorded in the baseline file (or {})."""
    tiers = ((data or {}).get("workload_tiers") or {}).get("tiers")
    if not isinstance(tiers, dict):
        return {}
    return {k: v for k, v in tiers.items() if isinstance(v, int)}


def baseline_tier_mismatches(data):
    """Tier discrepancies between the baseline file and WORKLOAD_TIERS.

    Returns [(tier, recorded, expected)]; expected is None for a tier the
    harness no longer knows. Used to warn about drift instead of letting the
    baseline silently disagree with the harness.
    """
    recorded = baseline_workload_tiers(data)
    out = []
    for tier, tokens in WORKLOAD_TIERS.items():
        if tier in recorded and recorded[tier] != tokens:
            out.append((tier, recorded[tier], tokens))
    for tier, tokens in recorded.items():
        if tier not in WORKLOAD_TIERS:
            out.append((tier, tokens, None))
    return out


def assess_subagent_handoff(parsed, swap_before_mib=None, swap_after_mib=None):
    """Judge a parsed ``bench --warm-prefix --subagent-handoff`` run (#95).

    The restored main turn must reuse the spilled prefix: the evaluated token
    count is the suffix plus the new turn, never a full re-prefill. Spill and
    restore bytes must be reported, and the swap delta must be 0.00 MiB on a
    quiet machine. TTFT before vs after is reported, not gated yet (new
    scenarios become hard gates only after stable baselines).
    """
    h = {k[len("handoff_"):]: v
         for k, v in parsed.items() if k.startswith("handoff_")}
    prefix_n = h.get("main_prefix_n")
    suffix_n = h.get("suffix_n")
    after_prompt = h.get("main_after_prompt_n")
    after_cache = h.get("main_after_cache_n")
    restored = h.get("restored")
    evaluated_ok = (
        isinstance(prefix_n, int) and isinstance(suffix_n, int)
        and isinstance(after_prompt, int) and isinstance(after_cache, int)
        and restored == 1
        and after_cache >= prefix_n
        and after_prompt <= suffix_n + SUBAGENT_SUFFIX_SLACK
        and after_prompt < prefix_n)
    spill = h.get("spill_bytes")
    restore = h.get("restore_bytes")
    bytes_ok = (isinstance(spill, int) and spill > 0
                and isinstance(restore, int) and restore > 0)
    delta = swap_delta_mib(swap_before_mib, swap_after_mib)
    swap_ok = delta == 0.0
    return {"ok": bool(evaluated_ok and bytes_ok and swap_ok),
            "evaluated_ok": evaluated_ok, "bytes_ok": bytes_ok,
            "swap_ok": swap_ok, "swap_delta_mib": delta, "handoff": h}
# --------------------------------------------------------------------------
# Quiet-machine measurement protocol (#94)
# --------------------------------------------------------------------------
def parse_loadavg(raw):
    """1-minute load average from `sysctl -n vm.loadavg` (`{ 1.2 2.3 3.4 }`)
    or any plain `a b c` triplet. None when no number is present."""
    if not raw:
        return None
    nums = re.findall(r"-?\d+(?:\.\d+)?", raw)
    return float(nums[0]) if nums else None


def _norm_therm_key(key):
    key = re.sub(r"[^a-z0-9]+", "_", key.strip().lower()).strip("_")
    # `Current CPU_Speed_Limit` and `CPU_Speed_Limit` mean the same thing.
    if key.startswith("current_"):
        key = key[len("current_"):]
    return key


def _parse_scalar(value):
    value = value.strip()
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def parse_pmset_therm(text):
    """Parse `pmset -g therm` into {cpu_speed_limit, cpu_scheduler_limit,
    cpu_available_cpus, cpu_power_status, notes, ...}. Keys are normalized to
    snake_case; `Note:` lines are collected under `notes`. Empty dict when the
    command is unavailable or prints nothing useful."""
    if not text:
        return {}
    out, notes = {}, []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.lower().startswith("note:"):
            notes.append(line[len("note:"):].strip())
            continue
        if "=" in line:
            k, _, v = line.partition("=")
        elif ":" in line:
            k, _, v = line.partition(":")
        else:
            continue
        out[_norm_therm_key(k)] = _parse_scalar(v)
    if notes:
        out["notes"] = notes
    return out


def quiet_signals(load_avg, swap_before_mib, swap_after_mib, therm=None):
    """The three quiet-check signals for one run, plus derived fields."""
    therm = therm or {}
    return {
        "load_avg_1m": load_avg,
        "swap_before_mib": swap_before_mib,
        "swap_after_mib": swap_after_mib,
        "swap_delta_mib": swap_delta_mib(swap_before_mib, swap_after_mib),
        "cpu_speed_limit": therm.get("cpu_speed_limit"),
        "cpu_scheduler_limit": therm.get("cpu_scheduler_limit"),
        "cpu_available_cpus": therm.get("cpu_available_cpus"),
        "cpu_power_status": therm.get("cpu_power_status"),
        "thermal_notes": therm.get("notes", []),
        "thermal": therm,
    }


def contention_reasons(signals, load_max=QUIET_LOAD_AVG_MAX,
                       swap_max_mib=QUIET_SWAP_DELTA_MAX_MIB,
                       cpu_limit_min=QUIET_CPU_LIMIT_MIN):
    """Why a run looks contended (empty list = quiet). Missing signals are
    never treated as contention."""
    reasons = []
    load = signals.get("load_avg_1m")
    if load is not None and load > load_max:
        reasons.append(f"load_avg_1m={load:.2f}>{load_max:g}")
    delta = signals.get("swap_delta_mib")
    if delta is not None and delta > swap_max_mib:
        reasons.append(f"swap_delta_mib={delta:.2f}>{swap_max_mib:g}")
    for key in ("cpu_speed_limit", "cpu_scheduler_limit"):
        value = signals.get(key)
        if value is not None and value < cpu_limit_min:
            reasons.append(f"{key}={value}<{cpu_limit_min}")
    return reasons


def median(values):
    """Median of the numeric values (non-numeric entries ignored)."""
    vals = sorted(float(v) for v in values if isinstance(v, (int, float)))
    if not vals:
        return None
    mid = len(vals) // 2
    if len(vals) % 2:
        return vals[mid]
    return (vals[mid - 1] + vals[mid]) / 2.0


def numeric_stats(values):
    """All samples behind a median: n, median, min, max and the raw list."""
    vals = [v for v in values if isinstance(v, (int, float))]
    if not vals:
        return {"n": 0, "median": None, "min": None, "max": None, "samples": []}
    return {"n": len(vals), "median": median(vals), "min": min(vals),
            "max": max(vals), "samples": vals}


class ProtocolConfig:
    """The tuning knobs of one quiet-protocol measurement, bundled so
    measure_with_protocol takes one object instead of seven parameters."""

    def __init__(self, repetitions=DEFAULT_REPETITIONS, sampler=None,
                 hard_abort=False, load_max=QUIET_LOAD_AVG_MAX,
                 swap_max_mib=QUIET_SWAP_DELTA_MAX_MIB, metric_keys=()):
        self.repetitions = repetitions
        self.sampler = sampler
        self.hard_abort = hard_abort
        self.load_max = load_max
        self.swap_max_mib = swap_max_mib
        self.metric_keys = tuple(metric_keys)


def measure_with_protocol(run_once, config=None):
    """Run `run_once` N times, keeping every sample and (when a sampler is
    configured) the quiet signals around each run.

    A contended sample is labelled, never failed: `contended` is reported and
    the samples still count. `hard_abort` stops after the first contended
    sample and sets `aborted` (the caller decides how to fail the gate).
    """
    cfg = config or ProtocolConfig()
    n = max(1, int(cfg.repetitions or 1))
    samples, quiet_samples, aborted = [], [], False
    for _ in range(n):
        if cfg.sampler is None:
            result, signals = run_once(), {}
        else:
            result, signals = cfg.sampler.sample(run_once)
        samples.append(result)
        if signals:
            reasons = contention_reasons(signals, cfg.load_max, cfg.swap_max_mib)
            entry = dict(signals)
            entry["contended"] = bool(reasons)
            entry["contention_reasons"] = reasons
            quiet_samples.append(entry)
            if reasons and cfg.hard_abort:
                aborted = True
                break
    reasons = sorted({r for s in quiet_samples
                      for r in s.get("contention_reasons", [])})
    metrics = {key: numeric_stats([s.get(key) for s in samples if isinstance(s, dict)])
               for key in cfg.metric_keys}
    return {"samples": samples, "n": len(samples), "requested_n": n,
            "metrics": metrics, "quiet_samples": quiet_samples,
            "contended": bool(reasons), "contention_reasons": reasons,
            "aborted": aborted}


def oracle_token_ids(completion_obj):
    probs = completion_obj.get("completion_probabilities") or []
    return [int(p["id"]) for p in probs if isinstance(p, dict) and "id" in p]


def top1_margin(top_logprobs):
    """Gap between the best and second-best candidate logprob (nats).

    A small margin means the greedy token is a coin flip between numerically
    close implementations, so a diverging 32-token chain is not evidence of a
    real difference. Returns None when there is nothing to compare."""
    if not top_logprobs or len(top_logprobs) < 2:
        return None
    try:
        return float(top_logprobs[0]["logprob"]) - float(top_logprobs[1]["logprob"])
    except (KeyError, TypeError, ValueError):
        return None


def oracle_full_logprob_vector(completion_obj, vocab_size):
    """First completion_probabilities entry's top_logprobs -> dense vector
    indexed by token id (logprob scale; compare via normalize_logits).

    Token ids the oracle did not return are imputed by spreading the remaining
    probability mass uniformly over them (the maximum-entropy completion of the
    distribution), not left at 0.0. 0.0 is a log-probability of 1, so the old
    fill claimed every omitted token was certain and could dominate the cosine
    norm whenever a response was truncated. With full coverage the result is
    unchanged. Use oracle_logprob_coverage to see whether a response was
    truncated at all."""
    vec = [None] * vocab_size
    probs = completion_obj.get("completion_probabilities") or []
    if not probs or vocab_size <= 0:
        return [0.0] * max(vocab_size, 0)
    for e in probs[0].get("top_logprobs") or []:
        try:
            tid = int(e["id"])
            logprob = float(e["logprob"])
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= tid < vocab_size:
            vec[tid] = logprob
    present = [v for v in vec if v is not None]
    missing = vocab_size - len(present)
    if missing == 0:
        return [float(v) for v in vec]
    if not present:
        return [0.0] * vocab_size
    mass = sum(math.exp(v) for v in present)
    remaining = 1.0 - mass
    fill = math.log(remaining / missing) if remaining > 0.0 else min(present)
    return [fill if v is None else float(v) for v in vec]


def oracle_logprob_coverage(completion_obj, vocab_size):
    """Fraction of the vocabulary present in the oracle's first
    completion_probabilities entry. 1.0 means the vector is exact; less means
    oracle_full_logprob_vector had to impute the rest."""
    if vocab_size <= 0:
        return 0.0
    probs = completion_obj.get("completion_probabilities") or []
    if not probs:
        return 0.0
    seen = set()
    for e in probs[0].get("top_logprobs") or []:
        try:
            tid = int(e["id"])
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= tid < vocab_size:
            seen.add(tid)
    return len(seen) / float(vocab_size)


class GateResult:
    # REPORT is a measured-but-not-gated result: it never affects the exit
    # code (new scenarios are report-only until they have stable baselines).
    STATUSES = ("PASS", "FAIL", "SKIP", "REPORT")

    def __init__(self, name, status, detail="", measured=None):
        if status not in self.STATUSES:
            raise ValueError(f"invalid gate status {status!r}")
        self.name = name
        self.status = status
        self.detail = detail
        self.measured = measured or {}

    def to_dict(self):
        return {"gate": self.name, "status": self.status,
                "detail": self.detail, "measured": self.measured}

    def __str__(self):
        return f"[{self.status}] {self.name}: {self.detail}"


def aggregate_status(results):
    sts = [r.status for r in results]
    if "FAIL" in sts:
        return "FAIL"
    if "SKIP" in sts:
        return "SKIP"
    if sts and all(s == "REPORT" for s in sts):
        return "REPORT"
    return "PASS"


def exit_code(results, lenient_skip=False):
    """0 iff every executed hard gate PASSes. SKIP fails (1) unless lenient."""
    for r in results:
        if r.status == "FAIL":
            return 1
        if r.status == "SKIP" and not lenient_skip:
            return 1
    return 0


# Deterministic prompt text (same generator family as benchmark_baseline.py)
_TOPICS = ["scheduler", "allocator", "residency", "dispatch", "pipeline", "tokenizer",
           "quantizer", "prefill", "attention", "softmax", "matvec", "gemm",
           "bandwidth", "latency", "throughput", "pagefile", "nvme", "semaphore",
           "descriptor", "command_buffer", "threadgroup", "simdgroup", "register",
           "cacheline", "histogram", "telemetry", "checkpoint", "radix_trie", "eviction",
           "compaction", "mmap_region", "residency_set", "unified_mem", "page_table"]
_VERBS = ["schedules", "validates", "transforms", "partitions", "streams", "aligns",
          "coalesces", "quantizes", "dequantizes", "reclaims", "tracks", "indexes",
          "dispatches", "synchronizes", "accumulates", "normalizes", "projects", "routes"]
_ADJS = ["contiguous", "aligned", "asynchronous", "deterministic", "bounded", "sparse",
         "resident", "evictable", "pinned", "ephemeral", "pipelined", "monolithic",
         "granular", "compressed", "hierarchical", "zero_copy", "lock_free", "strided"]


def make_text(target_tokens, seed_offset=0):
    """~target_tokens of varied deterministic prose (~0.72 words/token)."""
    target_words = max(16, int(target_tokens * 0.72))
    words, idx = [], seed_offset
    while len(words) < target_words:
        t1 = _TOPICS[(idx * 7 + 3) % len(_TOPICS)]
        t2 = _TOPICS[(idx * 13 + 5) % len(_TOPICS)]
        t3 = _TOPICS[(idx * 17 + 11) % len(_TOPICS)]
        v1 = _VERBS[(idx * 11 + 2) % len(_VERBS)]
        v2 = _VERBS[(idx * 19 + 7) % len(_VERBS)]
        a1 = _ADJS[(idx * 5 + 1) % len(_ADJS)]
        a2 = _ADJS[(idx * 23 + 9) % len(_ADJS)]
        tag = f"seg_{idx:04d}_{((idx * 2654435761) & 0xFFFF):04x}"
        sent = (f"In {tag}, the {a1} {t1} subsystem {v1} each {a2} {t2} block "
                f"across lane {idx % 8} before {t3} {v2} offset {(idx * 64) % 4096} "
                f"with stride {(idx % 15) + 1} and checksum {((idx * 97) % 8999) + 1000}.")
        words.extend(sent.split())
        idx += 1
    return " ".join(words[:target_words])


def discover_models(models_dir, overrides=None):
    """name -> {path, draft_path, ...spec}; path is None when not found."""
    overrides = overrides or {}
    by_basename = {}
    if models_dir and os.path.isdir(models_dir):
        for root, _dirs, files in os.walk(models_dir):
            for f in files:
                by_basename.setdefault(f, os.path.join(root, f))
    found = {}
    for name, spec in MODEL_SPECS.items():
        path = overrides.get(name)
        if path is None:
            for cand in spec["candidates"]:
                direct = os.path.join(models_dir, cand) if models_dir else cand
                if models_dir and os.path.isfile(direct):
                    path = direct
                    break
                hit = by_basename.get(os.path.basename(cand))
                if hit:
                    path = hit
                    break
        draft = None
        for cand in spec["draft_candidates"]:
            direct = os.path.join(models_dir, cand) if models_dir else cand
            if models_dir and os.path.isfile(direct):
                draft = direct
                break
            hit = by_basename.get(os.path.basename(cand))
            if hit:
                draft = hit
                break
        entry = dict(spec)
        entry["path"] = path
        entry["draft_path"] = draft
        found[name] = entry
    return found


# --------------------------------------------------------------------------
# System memory (macOS)
# --------------------------------------------------------------------------
def get_swap_used_mib():
    try:
        raw = subprocess.check_output(["sysctl", "-n", "vm.swapusage"],
                                      text=True, timeout=10).strip()
        return parse_swap_used_mib(raw)
    except Exception:
        return None


def get_footprint_mib(pid):
    try:
        out = subprocess.check_output(["footprint", "-p", str(pid)], text=True,
                                      stderr=subprocess.STDOUT, timeout=15)
        return parse_footprint_mib(out)
    except Exception:
        return None


def get_load_avg_1m():
    """1-minute load average (os.getloadavg, else sysctl vm.loadavg)."""
    try:
        return round(os.getloadavg()[0], 2)
    except (OSError, AttributeError):
        rc, out, _ = run_cmd(["sysctl", "-n", "vm.loadavg"], timeout=10)
        return parse_loadavg(out) if rc == 0 else None


def get_pmset_therm():
    """Thermal/power state from `pmset -g therm` ({}) where unavailable."""
    if sys.platform != "darwin":
        return {}
    rc, out, _ = run_cmd(["pmset", "-g", "therm"], timeout=10)
    return parse_pmset_therm(out) if rc == 0 else {}


def get_process_swap_mib(pid):
    """Swap attributable to one process (macOS `vmmap -summary`)."""
    try:
        out = subprocess.check_output(["vmmap", "-summary", str(pid)], text=True,
                                      stderr=subprocess.STDOUT, timeout=60)
        return parse_vmmap_swapped_mib(out)
    except Exception:
        return None


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def http_json(method, url, payload=None, timeout=30.0):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip() else {}


def run_cmd(cmd, timeout=1800.0):
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              encoding="utf-8", errors="replace", timeout=timeout)
        return proc.returncode, proc.stdout or "", time.perf_counter() - t0
    except subprocess.TimeoutExpired as e:
        return 124, (e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")), \
            time.perf_counter() - t0
    except Exception as e:  # noqa: BLE001
        return 127, repr(e), time.perf_counter() - t0


class QuietSampler:
    """Collects the quiet-check signals around one run. Command readers are
    injectable so the protocol is unit-testable without a real run."""

    def __init__(self, load_fn=None, swap_fn=None, therm_fn=None):
        self.load_fn = load_fn or get_load_avg_1m
        self.swap_fn = swap_fn or get_swap_used_mib
        self.therm_fn = therm_fn or get_pmset_therm

    def sample(self, run_once):
        load = self.load_fn()
        swap_before = self.swap_fn()
        t0 = time.perf_counter()
        result = run_once()
        wall = time.perf_counter() - t0
        swap_after = self.swap_fn()
        signals = quiet_signals(load, swap_before, swap_after, self.therm_fn())
        signals["wall_s"] = round(wall, 3)
        return result, signals


# --------------------------------------------------------------------------
# m1infer bench runner
# --------------------------------------------------------------------------
class BenchRunner:
    def __init__(self, m1infer, timeout=1800.0):
        self.m1infer = m1infer
        self.timeout = timeout

    def bench(self, model_path, prompt=None, prompt_tokens=0,
              max_tokens=DEFAULT_GENERATED_TOKENS,
              kv_f16=False, dump_logits=None, warm_prefix=False, extra=()):
        cmd = [self.m1infer, "bench", "--model", model_path,
               "--temperature", "0", "--max-tokens", str(max_tokens)]
        if prompt is not None:
            cmd += ["--prompt", prompt]
        if prompt_tokens:
            cmd += ["--prompt-tokens", str(prompt_tokens)]
        if kv_f16:
            cmd += ["--kv-f16"]
        if dump_logits:
            cmd += ["--dump-logits", dump_logits]
        if warm_prefix:
            cmd += ["--warm-prefix", "--branch-suffix", BRANCH_SUFFIX]
        cmd += list(extra)
        rc, out, wall = run_cmd(cmd, timeout=self.timeout)
        parsed = parse_bench_output(out)
        parsed["_rc"] = rc
        parsed["_wall_s"] = round(wall, 3)
        parsed["_stdout_tail"] = out[-2000:]
        return parsed

    @staticmethod
    def read_logits(path):
        with open(path, "rb") as f:
            raw = f.read()
        import struct
        return list(struct.unpack("<%df" % (len(raw) // 4), raw))


# --------------------------------------------------------------------------
# Oracle (llama-server). bmoe-server is not driven here: its CLI/API for a
# full-vocab logprob dump is not exposed in this environment, so MoE parity
# falls back to llama-server with all experts on CPU (-ncmoe) and is a SKIP
# if that oracle cannot load.
# --------------------------------------------------------------------------
def find_oracle():
    env = os.environ.get("LLAMA_SERVER_BIN")
    cands = [env, os.path.expanduser("~/llama-nightly/llama-server"),
             shutil.which("llama-server")]
    for c in cands:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


class OracleServer:
    def __init__(self, binary, model_path, moe=False, kv_q8=False, ctx=8192,
                 load_timeout=900.0):
        self.binary = binary
        self.model_path = model_path
        self.moe = moe
        self.kv_q8 = kv_q8
        self.ctx = ctx
        self.load_timeout = load_timeout
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.proc = None
        self.log_path = None

    def __enter__(self):
        cmd = [self.binary, "-m", self.model_path, "--port", str(self.port),
               "-c", str(self.ctx), "-ngl", "99"]
        if self.moe:
            cmd += ["--n-cpu-moe", "999"]
        if self.kv_q8:
            cmd += ["-ctk", "q8_0", "-ctv", "q8_0"]
        self.log_path = f"/tmp/bench-oracle-{self.port}.log"
        lf = open(self.log_path, "w")
        self._logf = lf
        self.proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + self.load_timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"oracle exited rc={self.proc.returncode}; log {self.log_path}")
            try:
                with urllib.request.urlopen(self.base + "/health", timeout=5) as r:
                    if r.status == 200:
                        return self
            except Exception:
                pass
            time.sleep(2)
        raise RuntimeError(f"oracle not healthy within {self.load_timeout:.0f}s; log {self.log_path}")

    def __exit__(self, *exc):
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except Exception:
                self.proc.kill()
        try:
            self._logf.close()
        except Exception:
            pass
        return False

    def completion(self, prompt, n_predict, n_probs=0, timeout=1800.0):
        payload = {"prompt": prompt, "n_predict": n_predict, "temperature": 0,
                   "top_k": 1, "top_p": 1.0, "ignore_eos": True,
                   "cache_prompt": True}
        if n_probs:
            payload["logprobs"] = True
            payload["n_probs"] = n_probs
        return http_json("POST", self.base + "/completions", payload, timeout=timeout)


# --------------------------------------------------------------------------
# m1infer serve client
# --------------------------------------------------------------------------
class ServeServer:
    def __init__(self, m1infer, port=None, config=None, model=None, draft=None,
                 max_memory_gib=None, prefix_store_dir=None):
        self.m1infer = m1infer
        self.port = port or free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.config = config
        self.model = model
        self.draft = draft
        self.max_memory_gib = max_memory_gib
        self.prefix_store_dir = prefix_store_dir
        self.proc = None

    def __enter__(self):
        cmd = [self.m1infer, "--max-memory-gib", str(self.max_memory_gib or MEMORY_CEILING_GIB),
               "serve", "--host", "127.0.0.1", "--port", str(self.port)]
        if self.config:
            cmd += ["--config", self.config]
        if self.model:
            cmd += ["--model", self.model]
        if self.draft:
            cmd += ["--draft-model", self.draft]
        if self.prefix_store_dir:
            cmd += ["--prefix-store-dir", self.prefix_store_dir]
        self.log_path = f"/tmp/bench-serve-{self.port}.log"
        self._logf = open(self.log_path, "w")
        self.proc = subprocess.Popen(cmd, stdout=self._logf, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"serve exited rc={self.proc.returncode}; log {self.log_path}")
            try:
                with urllib.request.urlopen(self.base + "/health", timeout=5) as r:
                    if r.status == 200:
                        return self
            except Exception:
                pass
            time.sleep(0.5)
        raise RuntimeError(f"serve not healthy; log {self.log_path}")

    def __exit__(self, *exc):
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except Exception:
                self.proc.kill()
        try:
            self._logf.close()
        except Exception:
            pass
        return False

    @property
    def pid(self):
        return self.proc.pid if self.proc else None

    def status(self, timeout=30.0):
        return http_json("GET", self.base + "/status", timeout=timeout)

    def unload(self, timeout=120.0):
        return http_json("POST", self.base + "/unload", {}, timeout=timeout)

    def chat(self, model, messages, max_tokens=32, timeout=1800.0):
        """Streaming chat; returns ttft_ms (first delta), timings, text."""
        payload = {"model": model, "messages": messages, "max_tokens": max_tokens,
                   "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
        body = json.dumps(payload).encode()
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=body,
                                     method="POST", headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        ttft = None
        timings, usage, text_parts, err = None, None, [], None
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data: "):
                        continue
                    data = line[6:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        obj = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if obj.get("timings"):
                        timings = obj["timings"]
                    if obj.get("usage"):
                        usage = obj["usage"]
                    for ch in obj.get("choices") or []:
                        delta = ch.get("delta") or {}
                        piece = delta.get("content") or delta.get("reasoning_content") or ""
                        if piece:
                            if ttft is None:
                                ttft = (time.perf_counter() - t0) * 1000.0
                            text_parts.append(piece)
        except Exception as e:  # noqa: BLE001
            err = repr(e)
        wall = (time.perf_counter() - t0) * 1000.0
        return {"ttft_ms": ttft, "wall_ms": wall, "timings": timings or {},
                "usage": usage or {}, "text": "".join(text_parts), "error": err}


def write_models_json(path, entries):
    """entries: {id: path}; returns path. Same shape as models.json registry."""
    doc = {"models": {mid: {"path": p} for mid, p in entries.items()}}
    with open(path, "w") as f:
        json.dump(doc, f, indent=2)
    return path


# --------------------------------------------------------------------------
# Gates
# --------------------------------------------------------------------------
def _refuse(results, gate, cfg):
    """Append SKIP results for models whose files are missing."""
    for name, info in cfg.models.items():
        if not info["path"]:
            results.append(GateResult(f"{gate}/{name}", "SKIP",
                                      f"model file not found under {cfg.models_dir}"))


def filter_models(found, names):
    """Restrict discovery to `names` (comma list or None = all). Unknown
    names are kept as missing entries so the SKIP is explicit."""
    if not names:
        return found
    wanted = [n.strip() for n in names.split(",") if n.strip()]
    out = {}
    for n in wanted:
        if n in found:
            out[n] = found[n]
        else:
            entry = dict(MODEL_SPECS.get(n, {"candidates": [], "draft_candidates": [],
                                            "kind": "unknown", "moe": False,
                                            "decode_gate_tps": 0.0}))
            entry["path"] = None
            entry["draft_path"] = None
            out[n] = entry
    return out


class Cfg:
    def __init__(self, args):
        self.args = args
        self.m1infer = args.m1infer
        self.models_dir = args.models_dir
        self.models = filter_models(
            discover_models(args.models_dir, args.model_overrides),
            getattr(args, "models", None))
        self.baseline = {}
        self.baseline_swaps = {}
        self.baseline_tiers = {}
        if args.baseline and os.path.isfile(args.baseline):
            with open(args.baseline) as f:
                raw_baseline = json.load(f)
            self.baseline = baseline_summary(raw_baseline)
            self.baseline_swaps = baseline_swap_returns(raw_baseline)
            self.baseline_tiers = baseline_workload_tiers(raw_baseline)
            self.baseline_tier_mismatches = baseline_tier_mismatches(raw_baseline)
        else:
            self.baseline_tier_mismatches = []
        self.bench = BenchRunner(args.m1infer, timeout=args.timeout)
        self.quiet_sampler = QuietSampler() if args.quiet_check else None
        self.oracle_bin = find_oracle()
        self.tmpdir = args.tmpdir
        os.makedirs(self.tmpdir, exist_ok=True)


def _token_match(a, b):
    n = min(len(a), len(b))
    return sum(1 for i in range(n) if a[i] == b[i]), n


# The warm-branch oracle chain asks llama-server for the same 32 greedy tokens.
# Fewer than that is an unusable reference (an empty or truncated response
# would otherwise read as a 0/32 branch mismatch).
WARM_ORACLE_MIN_TOKENS = 32


def classify_warm_oracle_chain(oracle_ids, warm_ids, margin=None):
    """Describe the branched oracle chain for the warm-prefix gate.

    The warm-branch gate itself is m1 warm-vs-cold self-parity: the oracle
    cold run carries no branch state, so a mismatch here is a cross-engine
    diagnostic, not a verdict on the branch. Returns
    ``(verdict, match, n_cmp, note)`` with verdict ``inconclusive`` (oracle
    returned too few tokens), ``match`` or ``diverge``."""
    match, n_cmp = _token_match(warm_ids, oracle_ids)
    margin_note = "" if margin is None else f" branch_tip_margin={margin:.3f}nats"
    if not warm_ids:
        return ("inconclusive", 0, 0,
                f"warm bench printed no branch continuation ids - chain inconclusive{margin_note}")
    if n_cmp < WARM_ORACLE_MIN_TOKENS:
        return ("inconclusive", match, n_cmp,
                f"oracle branched cold returned {n_cmp} tokens "
                f"(<{WARM_ORACLE_MIN_TOKENS}) - chain inconclusive{margin_note}")
    if match == n_cmp:
        return ("match", match, n_cmp,
                f"oracle branched cold tokens={match}/{n_cmp}{margin_note}")
    return ("diverge", match, n_cmp,
            f"oracle branched cold tokens={match}/{n_cmp} "
            f"(diagnostic, not a branch verdict){margin_note}")


def gate_parity(cfg):
    results = []
    _refuse(results, "parity", cfg)
    prompt = cfg.args.prompt
    oracle_bin = cfg.oracle_bin
    for name, info in cfg.models.items():
        if not info["path"]:
            continue
        # --- Cold, Q8_0 KV -------------------------------------------------
        if oracle_bin is None:
            results.append(GateResult(f"parity/{name} cold Q8_0", "SKIP",
                                      "no oracle: set LLAMA_SERVER_BIN or install llama-server "
                                      "(~/llama-nightly/llama-server)"))
        else:
            results.append(_parity_cold(cfg, name, info, kv_f16=False))
            results.append(_parity_cold_oracle16(cfg, name, info))
        # --- Warm branched -------------------------------------------------
        # All architectures wire --warm-prefix (dense and MoE paths in
        # cli/main.cpp); _parity_warm chains the internal warm-vs-cold
        # self-parity to an oracle branched cold run.
        results.append(_parity_warm(cfg, name, info))
    return results


def _parity_cold_oracle16(cfg, name, info):
    if not cfg.args.f16_parity:
        return GateResult(f"parity/{name} cold F16", "SKIP",
                          "F16 parity pass disabled (--no-f16-parity); not evaluated")
    return _parity_cold(cfg, name, info, kv_f16=True)


def _parity_cold(cfg, name, info, kv_f16):
    label = f"parity/{name} cold {'F16' if kv_f16 else 'Q8_0'}"
    gate_cos = COSINE_GATE_F16 if kv_f16 else COSINE_GATE_Q8
    dump = os.path.join(cfg.tmpdir, f"{name}-{'f16' if kv_f16 else 'q8'}-logits.bin")
    try:
        m1 = cfg.bench.bench(info["path"], prompt=cfg.args.prompt, max_tokens=32,
                             kv_f16=kv_f16, dump_logits=dump)
    except Exception as e:  # noqa: BLE001
        return GateResult(label, "FAIL", f"m1infer bench failed: {e!r}")
    m1_tokens = m1.get("generated_token_ids") or []
    if m1.get("_rc") != 0 or len(m1_tokens) < 32 or not os.path.isfile(dump):
        return GateResult(label, "FAIL",
                          f"bench rc={m1.get('_rc')} tokens={len(m1_tokens)} dump={os.path.isfile(dump)}; "
                          f"tail={m1.get('_stdout_tail', '')[-300:]}",
                          measured={"rc": m1.get("_rc"), "n_tokens": len(m1_tokens)})
    m1_logits = cfg.bench.read_logits(dump)
    try:
        with OracleServer(cfg.oracle_bin, info["path"], moe=info["moe"],
                          kv_q8=not kv_f16, ctx=cfg.args.oracle_ctx,
                          load_timeout=cfg.args.oracle_load_timeout) as oracle:
            tok_obj = oracle.completion(cfg.args.prompt, 32, n_probs=5)
            full_obj = oracle.completion(cfg.args.prompt, 1, n_probs=len(m1_logits))
    except Exception as e:  # noqa: BLE001
        return GateResult(label, "SKIP", f"oracle unavailable: {e}",
                          measured={"kv": "F16" if kv_f16 else "Q8_0"})
    oracle_tokens = oracle_token_ids(tok_obj)
    if len(oracle_tokens) < 32:
        return GateResult(label, "FAIL", f"oracle returned {len(oracle_tokens)} tokens (<32)",
                          measured={"oracle_tokens": oracle_tokens})
    match, n_cmp = _token_match(m1_tokens, oracle_tokens)
    top1 = m1_tokens[:1] == oracle_tokens[:1] and argmax(m1_logits) == oracle_tokens[0]
    o_vec = oracle_full_logprob_vector(full_obj, len(m1_logits))
    o_coverage = oracle_logprob_coverage(full_obj, len(m1_logits))
    # Shift-invariant: both sides are log-probabilities (the oracle already
    # is; m1infer's raw logits are normalized by log-softmax).
    cos = cosine(normalize_logits(m1_logits), o_vec)
    measured = {"cosine": round(cos, 6), "cosine_gate": gate_cos,
                "oracle_coverage": round(o_coverage, 6),
                "token_match": f"{match}/{n_cmp}", "top1": top1,
                "m1_first_tokens": m1_tokens[:8], "oracle_first_tokens": oracle_tokens[:8]}
    ok = top1 and match == n_cmp == 32 and cos >= gate_cos
    detail = (f"cosine={cos:.6f} (gate >={gate_cos}) tokens={match}/{n_cmp} top1={top1}"
              f" oracle_coverage={o_coverage:.4f}"
              + ("" if ok else " -- BELOW GATE"))
    return GateResult(label, "PASS" if ok else "FAIL", detail, measured)


def _parity_warm(cfg, name, info):
    label = f"parity/{name} warm-branched"
    branched_prompt = cfg.args.prompt + BRANCH_SUFFIX
    # Internal warm-vs-cold self-parity from `bench --warm-prefix` (wired for
    # dense qwen35/gemma4 and for qwen35moe/gemma4moe alike)
    try:
        warm = cfg.bench.bench(info["path"], prompt=cfg.args.prompt, max_tokens=32,
                               warm_prefix=True)
    except Exception as e:  # noqa: BLE001
        return GateResult(label, "FAIL", f"bench --warm-prefix failed: {e!r}")
    cos = warm.get("parity_cosine")
    tm = warm.get("parity_token_match")
    # Prefer the branched turn's own cache_n: on the Qwen3.5 warm scenario the
    # generic key is turn 2's (turn 3's is printed as warm_turn3_cache_n).
    cache_n = warm.get("warm_turn3_cache_n") or warm.get("cache_n")
    measured = {"warm_vs_cold_cosine": cos, "warm_vs_cold_token_match": tm,
                "cache_n": cache_n, "prompt_n": warm.get("prompt_n"),
                "bench_rc": warm.get("_rc")}
    self_ok = (cos is not None and cos >= COSINE_GATE_Q8 and tm is not None
               and tm[0] == tm[1] and tm[1] > 0 and cache_n)
    detail = f"bench --warm-prefix: cosine={cos} token_match={tm} cache_n={cache_n}"
    # Chain to oracle: the warm-branch continuation vs the oracle cold run on
    # the same branched prompt. It is a cross-engine diagnostic, not part of
    # the branch verdict: the oracle cold run has no branch state, so when the
    # warm turn equals the cold turn exactly (self_ok) a chain mismatch cannot
    # be attributed to the branch. A short/empty oracle response is reported
    # as inconclusive rather than as a 0/32 failure.
    oracle_note = "oracle chain not run"
    scenario = warm.get("warm_scenario")
    if scenario == "synthetic_system_prefix":
        oracle_note = ("oracle chain skipped: the warm scenario builds a synthetic "
                       "system prefix, so its continuation is not the CLI prompt's")
    elif cfg.oracle_bin is not None:
        try:
            with OracleServer(cfg.oracle_bin, info["path"], moe=info["moe"], kv_q8=True,
                              ctx=cfg.args.oracle_ctx,
                              load_timeout=cfg.args.oracle_load_timeout) as oracle:
                o_obj = oracle.completion(branched_prompt, 32, n_probs=5)
            ot = oracle_token_ids(o_obj)
            o_probs = o_obj.get("completion_probabilities") or []
            margin = top1_margin(o_probs[0].get("top_logprobs") if o_probs else None)
            if margin is not None:
                measured["oracle_branch_tip_top1_margin"] = round(margin, 4)
            # The branch continuation, not the first turn's: the dense warm
            # paths used to print only turn 1 under generated_token_ids.
            mtok = warm.get("warm_branch_token_ids") or []
            verdict, match, n_cmp, oracle_note = classify_warm_oracle_chain(ot, mtok, margin)
            measured["oracle_branched_token_match"] = f"{match}/{n_cmp}"
            measured["oracle_chain_verdict"] = verdict
        except Exception as e:  # noqa: BLE001
            oracle_note = f"oracle chain unavailable: {e}"
    measured["oracle_chain"] = oracle_note
    detail += f"; {oracle_note}"
    if cos is None:
        return GateResult(label, "SKIP",
                          "bench --warm-prefix produced no parity line for this architecture",
                          measured)
    return GateResult(label, "PASS" if self_ok else "FAIL", detail, measured)


def gate_performance(cfg):
    results = []
    _refuse(results, "performance", cfg)
    for name, info in cfg.models.items():
        if not info["path"]:
            continue
        results.extend(_perf_model(cfg, name, info))
    return results


def _perf_model(cfg, name, info):
    out = []
    base = cfg.baseline.get(name, {})
    # Cold-prefill turn (synthetic ~cold_prompt_tokens, few decoded tokens),
    # measured under the quiet protocol: median of N runs, every sample kept.
    cold = measure_with_protocol(
        lambda: cfg.bench.bench(info["path"], prompt_tokens=cfg.args.cold_prompt_tokens,
                                max_tokens=8),
        config=ProtocolConfig(
            repetitions=getattr(cfg.args, "repetitions", DEFAULT_REPETITIONS),
            sampler=cfg.quiet_sampler,
            hard_abort=getattr(cfg.args, "quiet_abort", False),
            load_max=getattr(cfg.args, "quiet_load_max", QUIET_LOAD_AVG_MAX),
            swap_max_mib=getattr(cfg.args, "quiet_swap_max_mib", QUIET_SWAP_DELTA_MAX_MIB),
            metric_keys=COLD_PREFILL_METRIC_KEYS))
    cold_samples = cold["samples"]
    bench = cold_samples[0] if cold_samples else {}
    cold_medians = {k: v.get("median") for k, v in cold["metrics"].items()}
    quiet_measured = {"repetitions": cold["requested_n"],
                      "cold_prefill_samples": cold["metrics"],
                      "contended": cold["contended"],
                      "contention_reasons": cold["contention_reasons"],
                      "quiet_samples": cold["quiet_samples"]}
    contended_tag = " [CONTENDED]" if cold["contended"] else ""
    if cold["aborted"]:
        out.append(GateResult(
            f"performance/{name} bench-cold", "FAIL",
            f"quiet-check hard abort after {cold['n']} sample(s): "
            f"{cold['contention_reasons']}", quiet_measured))
        return out
    bad = next((s for s in cold_samples
                if s.get("_rc") != 0 or "prompt_per_second" not in s), None)
    if bad is not None:
        out.append(GateResult(
            f"performance/{name} bench-cold", "FAIL",
            f"bench rc={bad.get('_rc')} tail={bad.get('_stdout_tail', '')[-300:]}",
            quiet_measured))
        return out
    # Decode run (short prompt, so long-context attention does not skew tok/s).
    # MoE runs are extended to the Mode-B boundary so the Expert Cache hit-rate
    # gate measures a warm cache; see MOE_WARM_DECODE_TOKENS.
    decode_tokens = moe_decode_tokens(cfg.args.decode_tokens) if info["moe"] \
        else cfg.args.decode_tokens
    bench_decode = cfg.bench.bench(info["path"], prompt="Explain why unified memory helps.",
                                   max_tokens=decode_tokens)
    if bench_decode.get("_rc") != 0:
        out.append(GateResult(f"performance/{name} bench-decode", "FAIL",
                              f"bench rc={bench_decode.get('_rc')} tail={bench_decode.get('_stdout_tail', '')[-300:]}"))
        return out
    if "predicted_per_second" not in bench_decode and not (
            name == "Gemma-4-12b" and info.get("draft_path")):
        # gemma4-dense bench summary omits decode tok/s; for Gemma-4-12b the
        # serve+MTP measurement below is the decode source instead.
        out.append(GateResult(f"performance/{name} bench-decode", "FAIL",
                              f"bench output lacks predicted_per_second; tail={bench_decode.get('_stdout_tail', '')[-300:]}"))
        return out
    load_ms = cold_medians.get("load_ms")
    if load_ms is None:
        load_ms = bench.get("load_ms")
    load_s = (load_ms or 0) / 1000.0
    if info["moe"]:
        ok = load_s < MOE_COLD_LOAD_GATE_S
        out.append(GateResult(
            f"performance/{name} moe-cold-load", "PASS" if ok else "FAIL",
            f"load={load_s:.2f}s (gate <{MOE_COLD_LOAD_GATE_S}s; baseline={base.get('cold_load_s')})"
            f"{contended_tag}",
            dict(quiet_measured,
                 load_s=round(load_s, 3),
                 baseline_cold_load_s=base.get("cold_load_s"))))
    # Decode (short-prompt bench rate; Gemma-4-12b+MTP re-measured via serve below)
    tps = bench_decode.get("predicted_per_second")
    measured = dict(quiet_measured,
                    decode_tps_bench=tps, gate_tps=info["decode_gate_tps"],
                    decode_prompt="short",
                    cold_prefill_prompt_tokens=cfg.args.cold_prompt_tokens,
                    cold_prefill_tps_bench=cold_medians.get("prompt_per_second"),
                    workload_tier=cfg.args.tier or "default",
                    generated_tokens=cfg.args.decode_tokens,
                    decode_wall_s=bench_decode.get("_wall_s"))
    if info["moe"]:
        measured["expert_cache_hit_rate"] = bench_decode.get("expert_cache_hit_rate")
        measured["expert_cache_decode_tokens"] = decode_tokens
        if "bmoe_decode_reference" in base:
            measured["bmoe_decode_reference"] = base["bmoe_decode_reference"]
    if name == "Gemma-4-12b" and info.get("draft_path"):
        serve_tps, serve_note = _serve_decode_tps(cfg, name, info)
        measured["decode_tps_serve_mtp"] = serve_tps
        measured["serve_note"] = serve_note
        if serve_tps is not None:
            tps = serve_tps
    floor_ok = tps is not None and tps >= info["decode_gate_tps"]
    # The floors were recorded at 64 generated tokens. At any other tier the
    # comparison is reported, not gated, until the measurement phase records
    # fresh values (see workload_tiers.gate_impact in the baseline JSON).
    rebaseline = cfg.args.decode_tokens != DECODE_FLOOR_REFERENCE_TOKENS
    measured["decode_floor_ok"] = floor_ok
    measured["decode_floor_rebaseline_required"] = rebaseline
    detail = (f"decode={tps} tok/s (floor >={info['decode_gate_tps']}) "
              f"gen_tokens={cfg.args.decode_tokens} wall={bench_decode.get('_wall_s')}s")
    ok = floor_ok
    if info["moe"]:
        hr = bench_decode.get("expert_cache_hit_rate")
        hit_ok = hr is not None and hr >= MOE_EXPERT_HIT_GATE
        measured["expert_hit_ok"] = hit_ok
        detail += f" expert_hit={hr} (gate >={MOE_EXPERT_HIT_GATE})"
        ok = ok and hit_ok
        if hr is None:
            detail += " [no expert-cache stats in bench output]"
    if rebaseline:
        status = "REPORT"
        detail = (f"re-baseline required: floor was set at "
                  f"{DECODE_FLOOR_REFERENCE_TOKENS} generated tokens -- " + detail)
    else:
        status = "PASS" if ok else "FAIL"
    out.append(GateResult(f"performance/{name} decode", status,
                          detail + contended_tag, measured))
    # Dense cold-prefill vs baseline (>=1.0x hard gate, dense only).
    # Like-for-like: compares the bench-path measurement against the bench-path
    # baseline in workload_tiers.cold_prefill_tps, never the serve-path row.
    # Prompt length is tier-independent (1024 tokens), so falling back to
    # cold_prefill_bench_tps (medium-tier median) when a tier key is absent is safe.
    if not info["moe"]:
        active_tier = getattr(cfg.args, "tier", None) or "medium"
        by_tier = base.get("cold_prefill_bench_by_tier") or {}
        base_tps = by_tier.get(active_tier)
        if base_tps is None:
            base_tps = base.get("cold_prefill_bench_tps")
        serve_base_tps = base.get("cold_prefill_serve_tps", base.get("cold_prefill_tps"))
        meas_tps = cold_medians.get("prompt_per_second")
        if base_tps is None:
            status, ratio = "SKIP", None
            detail = (f"no bench-path cold prefill baseline recorded for {name} "
                      f"(serve-path baseline={serve_base_tps} tok/s not comparable){contended_tag}")
        else:
            ratio = (meas_tps / base_tps) if (meas_tps and base_tps) else None
            status = "PASS" if (ratio is not None and ratio >= 1.0) else "FAIL"
            detail = (f"prefill={meas_tps} tok/s (median of {cold['n']}) vs bench baseline={base_tps} "
                      f"tok/s ratio={ratio}{contended_tag}")
        out.append(GateResult(
            f"performance/{name} dense-cold-prefill", status, detail,
            dict(quiet_measured,
                 measured_tps=meas_tps, baseline_tps=base_tps,
                 baseline_path="bench", serve_baseline_tps=serve_base_tps,
                 ratio=ratio, prefill_samples=cold["metrics"].get("prompt_per_second"))))
    # Warm branched TTFT via serve (>=2x hard; >=10x hybrid target reported)
    out.append(_perf_warm_ttft(cfg, name, info, base))
    return out


def _serve_decode_tps(cfg, name, info):
    try:
        with ServeServer(cfg.m1infer, model=info["path"], draft=info["draft_path"],
                         max_memory_gib=cfg.args.max_memory_gib) as serve:
            r = serve.chat(_serve_model_id(info["path"]),
                           [{"role": "user", "content": "Explain why unified memory helps.",
                             }], max_tokens=cfg.args.decode_tokens)
            tps = (r.get("timings") or {}).get("predicted_per_second")
            return tps, f"serve+MTP predicted_per_second={tps} err={r.get('error')}"
    except Exception as e:  # noqa: BLE001
        return None, f"serve MTP decode unavailable: {e}"


def _serve_model_id(path):
    return os.path.splitext(os.path.basename(path))[0]


def _perf_warm_ttft(cfg, name, info, base):
    label = f"performance/{name} warm-branched-ttft"
    prefix = make_text(cfg.args.warm_prefix_tokens, seed_offset=50000)
    try:
        with ServeServer(cfg.m1infer, model=info["path"],
                         max_memory_gib=cfg.args.max_memory_gib) as serve:
            mid = _serve_model_id(info["path"])
            t1 = [{"role": "system", "content": prefix},
                  {"role": "user", "content": "Which subsystem handles seg_0001?"}]
            r1 = serve.chat(mid, t1, max_tokens=16, timeout=cfg.args.timeout)
            t2 = [{"role": "system", "content": prefix},
                  {"role": "user", "content": "Instead, describe eviction in seg_0010."}]
            r2 = serve.chat(mid, t2, max_tokens=16, timeout=cfg.args.timeout)
    except Exception as e:  # noqa: BLE001
        return GateResult(label, "SKIP", f"serve warm TTFT unavailable: {e}")
    if r1.get("error") or r2.get("error"):
        return GateResult(label, "FAIL",
                          f"serve chat errors: turn1={r1.get('error')} turn2={r2.get('error')}",
                          {"turn1": r1.get("timings"), "turn2": r2.get("timings")})
    base_ttft = base.get("warm_branched_ttft_ms")
    meas = r2.get("ttft_ms")
    ratio = ttft_improvement(base_ttft, meas)
    cache_n = (r2.get("timings") or {}).get("cache_n")
    ok = ratio is not None and ratio >= TTFT_IMPROVEMENT_GATE and bool(cache_n)
    target = ""
    if name in HYBRID_SSM_MODELS:
        target = f" hybrid_target_10x={'MET' if (ratio or 0) >= TTFT_TARGET_HYBRID else 'not met'}"
    return GateResult(
        label, "PASS" if ok else "FAIL",
        f"branched TTFT={meas}ms vs baseline={base_ttft}ms improvement={ratio}x "
        f"(gate >={TTFT_IMPROVEMENT_GATE}x) cache_n={cache_n}{target}",
        {"measured_ttft_ms": meas, "baseline_ttft_ms": base_ttft,
         "improvement": ratio, "cache_n": cache_n,
         "turn1_ttft_ms": r1.get("ttft_ms"), "turn1_cache_n": (r1.get("timings") or {}).get("cache_n")})


def gate_pingpong(cfg):
    results = []
    for name in HYBRID_SSM_MODELS:
        if name not in cfg.models:
            continue
        info = cfg.models[name]
        if not info["path"]:
            results.append(GateResult(f"pingpong/{name}", "SKIP",
                                      f"model file not found under {cfg.models_dir}"))
            continue
        results.append(_pingpong_model(cfg, name, info))
    return results


def _pingpong_model(cfg, name, info):
    label = f"pingpong/{name}"
    main_tokens = cfg.args.pingpong_main_tokens
    sub_tokens = cfg.args.pingpong_sub_tokens
    stray_tokens = cfg.args.pingpong_stray_tokens
    main_sys = make_text(main_tokens, seed_offset=100000)
    sub_sys = make_text(sub_tokens, seed_offset=200000)
    stray_sys = make_text(stray_tokens, seed_offset=300000)
    swap_before = get_swap_used_mib()
    try:
        with ServeServer(cfg.m1infer, model=info["path"],
                         max_memory_gib=cfg.args.max_memory_gib) as serve:
            mid = _serve_model_id(info["path"])
            proc_swap_before = get_process_swap_mib(serve.pid)
            def turn(sys_text, q):
                return serve.chat(mid, [{"role": "system", "content": sys_text},
                                        {"role": "user", "content": q}],
                                  max_tokens=8, timeout=cfg.args.timeout)
            r_main = turn(main_sys, "Summarize seg_0002 in one sentence.")
            r_sub = turn(sub_sys, "Summarize seg_0100 in one sentence.")
            r_stray = turn(stray_sys, "Reply ok.")
            r_ret = turn(main_sys, "Now summarize seg_0500 in one sentence.")
            proc_swap_after = get_process_swap_mib(serve.pid)
    except Exception as e:  # noqa: BLE001
        return GateResult(label, "SKIP", f"serve ping-pong unavailable: {e}",
                          {"main_tokens": main_tokens, "sub_tokens": sub_tokens})
    swap_after = get_swap_used_mib()
    delta = swap_delta_mib(swap_before, swap_after)
    # Host-wide vm.swapusage moves with unrelated processes, so the gate
    # attributes swap to the serve process itself (vmmap -summary). Strict
    # zero growth, same as before; the host delta is reported alongside.
    proc_delta = swap_delta_mib(proc_swap_before, proc_swap_after)
    t_ret = r_ret.get("timings") or {}
    total_prompt = (t_ret.get("prompt_n") or 0) + (t_ret.get("cache_n") or 0)
    reuse = ((t_ret.get("cache_n") or 0) / total_prompt) if total_prompt else None
    ttft = r_ret.get("ttft_ms")
    errs = [r.get("error") for r in (r_main, r_sub, r_stray, r_ret)]
    measured = {"main_tokens": main_tokens, "sub_tokens": sub_tokens,
                "stray_tokens": stray_tokens, "return_cache_n": t_ret.get("cache_n"),
                "return_prompt_n": t_ret.get("prompt_n"), "reuse": reuse,
                "return_ttft_ms": ttft,
                # Return-turn split: Prefix Store restore vs suffix prefill vs
                # LM head/first-token overhead (#185).
                "return_prompt_ms": t_ret.get("prompt_ms"),
                "return_prefix_restore_ms": t_ret.get("prefix_restore_ms"),
                "return_predicted_ms": t_ret.get("predicted_ms"),
                "swap_before_mib": swap_before,
                "swap_after_mib": swap_after, "swap_delta_mib": delta,
                "process_swap_before_mib": proc_swap_before,
                "process_swap_after_mib": proc_swap_after,
                "process_swap_delta_mib": proc_delta,
                "turn_ttfts_ms": [r.get("ttft_ms") for r in (r_main, r_sub, r_stray, r_ret)],
                "errors": errs}
    if any(errs):
        return GateResult(label, "FAIL", f"ping-pong turn errors: {errs}", measured)
    ok = (reuse is not None and reuse > PINGPONG_REUSE_GATE
          and ttft is not None and ttft < PINGPONG_TTFT_GATE_MS
          and proc_delta == 0.0)
    return GateResult(label, "PASS" if ok else "FAIL",
                      f"reuse={reuse} (gate >{PINGPONG_REUSE_GATE}) return_TTFT={ttft}ms "
                      f"(gate <{PINGPONG_TTFT_GATE_MS}ms) process_swap_delta={proc_delta}MiB "
                      f"(host_swap_delta={delta}MiB) "
                      f"(main={main_tokens} sub={sub_tokens} stray={stray_tokens} tokens)",
                      measured)


def gate_memory(cfg):
    results = []
    present = {n: i for n, i in cfg.models.items() if i["path"]}
    missing = [n for n, i in cfg.models.items() if not i["path"]]
    for n in missing:
        results.append(GateResult(f"memory/{n}", "SKIP",
                                  f"model file not found under {cfg.models_dir}"))
    if len(present) < len(cfg.models):
        results.append(GateResult("memory/rotation", "SKIP",
                                  f"full model rotation needs all models; present={sorted(present)}"))
        return results
    cfg_path = os.path.join(cfg.tmpdir, "bench-models.json")
    write_models_json(cfg_path, {n: i["path"] for n, i in present.items()})
    swap_before = get_swap_used_mib()
    rotation = []
    unload_detail = {}
    swap_return = None
    try:
        with ServeServer(cfg.m1infer, config=cfg_path,
                         max_memory_gib=cfg.args.max_memory_gib) as serve:
            st = serve.status()
            ceiling = ((st.get("memory_ledger") or {}).get("ceiling_bytes") or 0) / (1024 ** 3)
            unload_detail["ledger_ceiling_gib"] = ceiling
            proc_swap_before = get_process_swap_mib(serve.pid)
            q = "Reply with one word: ok."
            first = None
            for name in MODEL_SPECS:
                r = serve.chat(name, [{"role": "user", "content": q}], max_tokens=4,
                               timeout=cfg.args.timeout)
                st = serve.status()
                rotation.append({"model": name, "ttft_ms": r.get("ttft_ms"),
                                 "active_model": st.get("active_model"),
                                 "error": r.get("error")})
                if first is None:
                    first = name
            # Return to first model with a warm prefix: Model-Swap Turn.
            prefix = make_text(cfg.args.warm_prefix_tokens, seed_offset=70000)
            # seed prefix on first model was not sent in rotation; send now twice:
            r_seed = serve.chat(first, [{"role": "system", "content": prefix},
                                        {"role": "user", "content": "Summarize seg_0002."}],
                                max_tokens=8, timeout=cfg.args.timeout)
            mid_model = [n for n in MODEL_SPECS if n != first][0]
            r_away = serve.chat(mid_model, [{"role": "user", "content": q}], max_tokens=4,
                                timeout=cfg.args.timeout)
            r_back = serve.chat(first, [{"role": "system", "content": prefix},
                                        {"role": "user", "content": "Now summarize seg_0004."}],
                               max_tokens=8, timeout=cfg.args.timeout)
            swap_return = {"model": first, "ttft_ms": r_back.get("ttft_ms"),
                           "cache_n": (r_back.get("timings") or {}).get("cache_n"),
                           "seed_ttft_ms": r_seed.get("ttft_ms"),
                           "away_ttft_ms": r_away.get("ttft_ms"),
                           "error": r_back.get("error")}
            # Synchronous unload + footprint within window.
            t0 = time.perf_counter()
            unload_resp = serve.unload(timeout=120.0)
            unload_wall = time.perf_counter() - t0
            unload_detail["unload_resp"] = unload_resp
            unload_detail["unload_wall_s"] = round(unload_wall, 3)
            best_fp, deadline = None, time.monotonic() + UNLOAD_FOOTPRINT_WINDOW_S
            while time.monotonic() < deadline:
                fp = get_footprint_mib(serve.pid)
                if fp is not None:
                    best_fp = fp if best_fp is None else min(best_fp, fp)
                if best_fp is not None and best_fp < UNLOAD_FOOTPRINT_GATE_MIB:
                    break
                time.sleep(0.25)
            unload_detail["min_phys_footprint_mib_within_2s"] = best_fp
            unload_detail["status_after_unload"] = serve.status()
            proc_swap_after = get_process_swap_mib(serve.pid)
    except Exception as e:  # noqa: BLE001
        results.append(GateResult("memory/rotation", "SKIP", f"serve rotation unavailable: {e}",
                                  {"rotation": rotation}))
        return results
    swap_after = get_swap_used_mib()
    delta = swap_delta_mib(swap_before, swap_after)
    # Gate on the serve process's own swap (vmmap -summary), not host-wide
    # vm.swapusage, which moves with unrelated processes. Still strict zero.
    proc_delta = swap_delta_mib(proc_swap_before, proc_swap_after)
    measured = {"rotation": rotation, "swap_before_mib": swap_before,
                "swap_after_mib": swap_after, "swap_delta_mib": delta,
                "process_swap_before_mib": proc_swap_before,
                "process_swap_after_mib": proc_swap_after,
                "process_swap_delta_mib": proc_delta,
                "unload": unload_detail, "swap_return": swap_return}
    rot_ok = all(r["error"] is None and r["active_model"] == r["model"] for r in rotation)
    ceil_ok = abs((unload_detail.get("ledger_ceiling_gib") or -1) - cfg.args.max_memory_gib) < 0.01
    fp = unload_detail.get("min_phys_footprint_mib_within_2s")
    fp_ok = fp is not None and fp < UNLOAD_FOOTPRINT_GATE_MIB
    unload_ok = bool(unload_detail.get("unload_resp", {}).get("unloaded"))
    ok = rot_ok and ceil_ok and fp_ok and unload_ok and proc_delta == 0.0
    results.append(GateResult(
        "memory/rotation", "PASS" if ok else "FAIL",
        f"rotation_ok={rot_ok} ceiling_gib={unload_detail.get('ledger_ceiling_gib')} "
        f"(want {cfg.args.max_memory_gib}) process_swap_delta={proc_delta}MiB "
        f"(host_swap_delta={delta}MiB) unload={unload_detail.get('unload_resp')} "
        f"footprint_within_2s={fp}MiB (gate <{UNLOAD_FOOTPRINT_GATE_MIB}MiB)",
        measured))
    # Model-Swap return TTFT improvement (>=2x vs baseline swap_back)
    if swap_return and swap_return.get("ttft_ms"):
        base_ttft = cfg.baseline_swaps.get(swap_return["model"])
        ratio = ttft_improvement(base_ttft, swap_return["ttft_ms"])
        if base_ttft is None:
            results.append(GateResult("performance/model-swap-return-ttft", "SKIP",
                                      f"no baseline swap-back TTFT for {swap_return['model']}",
                                      {"swap_return": swap_return}))
        else:
            ok2 = ratio is not None and ratio >= TTFT_IMPROVEMENT_GATE
            results.append(GateResult(
                "performance/model-swap-return-ttft", "PASS" if ok2 else "FAIL",
                f"return TTFT={swap_return['ttft_ms']}ms vs baseline={base_ttft}ms "
                f"improvement={ratio}x (gate >={TTFT_IMPROVEMENT_GATE}x) cache_n={swap_return.get('cache_n')}",
                {"measured_ttft_ms": swap_return["ttft_ms"], "baseline_ttft_ms": base_ttft,
                 "improvement": ratio, "cache_n": swap_return.get("cache_n")}))
    return results


REPORT_ONLY_NOTE = "reported metric, not a gate yet"


def gate_subagent(cfg):
    """Sub-agent handoff scenario (#95): main prefix -> Prefix Store ->
    one sub-agent turn -> restore main prefix -> warm main turn.

    REPORT-ONLY: this gate is opt-in and never FAILs. New scenarios record
    baselines first; they become hard gates only after two stable runs.
    """
    results = []
    for name, info in cfg.models.items():
        if not info["path"]:
            results.append(GateResult(
                f"subagent/{name}", "REPORT",
                f"{REPORT_ONLY_NOTE}: not measured (model file not found under "
                f"{cfg.models_dir})"))
            continue
        results.append(_subagent_model(cfg, name, info))
    return results


def _subagent_model(cfg, name, info):
    label = f"subagent/{name}"
    store = os.path.join(cfg.tmpdir, f"subagent-prefix-store-{name.replace('/', '_')}")
    shutil.rmtree(store, ignore_errors=True)
    swap_before = get_swap_used_mib()
    extra = ["--subagent-handoff",
             "--subagent-main-tokens", str(cfg.args.subagent_main_tokens),
             "--subagent-sub-tokens", str(cfg.args.subagent_sub_tokens),
             "--prefix-store-dir", store,
             "--prefix-store-gib", "2"]
    try:
        r = cfg.bench.bench(info["path"], warm_prefix=True, max_tokens=8, extra=extra)
    except Exception as e:  # noqa: BLE001
        return GateResult(label, "REPORT", f"{REPORT_ONLY_NOTE}: bench unavailable: {e!r}")
    swap_after = get_swap_used_mib()
    tail = (r.get("_stdout_tail") or "").strip().splitlines()
    if r.get("_rc") == 2:
        # qwen4exp and the MoE bench paths do not own a PrefixPool for warm /
        # prefix-store modes; that is documented, not a silent cold run.
        return GateResult(label, "REPORT",
                          f"{REPORT_ONLY_NOTE}: sub-agent handoff not wired for this "
                          "architecture" + (f": {tail[-1]}" if tail else ""),
                          {"main_tokens": cfg.args.subagent_main_tokens,
                           "sub_tokens": cfg.args.subagent_sub_tokens})
    if r.get("_rc") != 0 or not any(k.startswith("handoff_") for k in r):
        return GateResult(
            label, "REPORT",
            f"{REPORT_ONLY_NOTE}: bench rc={r.get('_rc')} "
            f"tail={(r.get('_stdout_tail') or '')[-300:]}")
    a = assess_subagent_handoff(r, swap_before, swap_after)
    h = a["handoff"]
    measured = {
        "main_prefix_n": h.get("main_prefix_n"),
        "suffix_n": h.get("suffix_n"),
        "main_before_ttft_ms": h.get("main_before_ttft_ms"),
        "main_after_ttft_ms": h.get("main_after_ttft_ms"),
        "main_after_prompt_n": h.get("main_after_prompt_n"),
        "main_after_cache_n": h.get("main_after_cache_n"),
        "prefix_spill_ms": h.get("prefix_spill_ms"),
        "prefix_restore_ms": h.get("prefix_restore_ms"),
        "sub_prompt_n": h.get("sub_prompt_n"),
        "sub_ttft_ms": h.get("sub_ttft_ms"),
        "spill_bytes": h.get("spill_bytes"),
        "restore_bytes": h.get("restore_bytes"),
        "store_segments": h.get("store_segments"),
        "swap_before_mib": swap_before, "swap_after_mib": swap_after,
        "swap_delta_mib": a["swap_delta_mib"],
        "evaluated_ok": a["evaluated_ok"], "bytes_ok": a["bytes_ok"],
        "swap_ok": a["swap_ok"],
        # What the eventual hard gate would decide, recorded but not enforced.
        "would_gate_pass": a["ok"],
    }
    detail = (f"{REPORT_ONLY_NOTE}: main TTFT "
              f"{h.get('main_before_ttft_ms')}->{h.get('main_after_ttft_ms')} ms; "
              f"restored turn prompt_n={h.get('main_after_prompt_n')} "
              f"cache_n={h.get('main_after_cache_n')} (prefix={h.get('main_prefix_n')}, "
              f"suffix={h.get('suffix_n')}); spill_ms={h.get('prefix_spill_ms')} "
              f"restore_ms={h.get('prefix_restore_ms')}; "
              f"spill={h.get('spill_bytes')}B restore={h.get('restore_bytes')}B; "
              f"swap_delta={a['swap_delta_mib']}MiB; would_gate_pass={a['ok']}")
    return GateResult(label, "REPORT", detail, measured)


GATES = {"parity": gate_parity, "performance": gate_performance,
         "pingpong": gate_pingpong, "memory": gate_memory,
         "subagent": gate_subagent}
# `subagent` is report-only and opt-in until it has two stable baseline runs.
DEFAULT_GATES = ("parity", "performance", "pingpong", "memory")


def parse_overrides(items):
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--model expects NAME=PATH, got {it!r}")
        k, _, v = it.partition("=")
        out[k.strip()] = v.strip()
    return out


def find_m1infer(explicit):
    cands = [explicit, os.environ.get("M1INFER_BIN"),
             os.path.join(os.getcwd(), "build/src/cli/m1infer"),
             os.path.join(os.getcwd(), "build-ticket32/src/cli/m1infer"),
             shutil.which("m1infer")]
    for c in cands:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def main(argv=None):
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--m1infer", default=None, help="path to m1infer binary")
    p.add_argument("--baseline", default=os.path.join(repo, "docs/benchmarks/m1-16gb-baseline.json"))
    p.add_argument("--models-dir", default=os.environ.get("M1INFER_MODELS_DIR",
                                                          os.path.expanduser("~/models/gguf")))
    p.add_argument("--model", dest="model_overrides", action="append", default=[],
                   metavar="NAME=PATH", help="explicit model path override (repeatable)")
    p.add_argument("--gates", default=",".join(DEFAULT_GATES),
                   help="comma list: parity,performance,pingpong,memory,"
                        "subagent (subagent is report-only and opt-in)")
    p.add_argument("--models", default=None,
                   help="comma list of canonical model names to run (default: all discovered)")
    p.add_argument("--prompt", default=DEFAULT_COLD_PROMPT)
    p.add_argument("--cold-prompt-tokens", type=int, default=1024)
    p.add_argument("--tier", choices=sorted(WORKLOAD_TIERS), default=None,
                   help="generated-token workload tier: short=256, medium=1024, long=4096")
    p.add_argument("--decode-tokens", type=int, default=None,
                   help="explicit generated-token budget (overrides --tier; "
                        f"default {DEFAULT_GENERATED_TOKENS})")
    p.add_argument("--repetitions", type=int, default=DEFAULT_REPETITIONS,
                   help="cold-prefill samples per turn; the gate uses the median "
                        f"(default {DEFAULT_REPETITIONS})")
    p.add_argument("--quiet-check", action="store_true",
                   help="record load average, vm.swapusage delta and pmset thermal "
                        "state for every measured run")
    p.add_argument("--quiet-abort", action="store_true",
                   help="hard-abort on the first contended run instead of labelling it")
    p.add_argument("--quiet-load-max", type=float, default=QUIET_LOAD_AVG_MAX,
                   help="1-minute load average above which a run is contended "
                        f"(default {QUIET_LOAD_AVG_MAX})")
    p.add_argument("--quiet-swap-max-mib", type=float, default=QUIET_SWAP_DELTA_MAX_MIB,
                   help="vm.swapusage growth in MiB above which a run is contended "
                        f"(default {QUIET_SWAP_DELTA_MAX_MIB})")
    p.add_argument("--warm-prefix-tokens", type=int, default=4096)
    p.add_argument("--subagent-main-tokens", type=int, default=8192,
                   help="sub-agent handoff: main-agent prefix tokens (~8K)")
    p.add_argument("--subagent-sub-tokens", type=int, default=2048,
                   help="sub-agent handoff: sub-agent prompt tokens")
    p.add_argument("--pingpong-main-tokens", type=int, default=64000)
    p.add_argument("--pingpong-sub-tokens", type=int, default=16000)
    p.add_argument("--pingpong-stray-tokens", type=int, default=2000)
    p.add_argument("--oracle-ctx", type=int, default=8192)
    p.add_argument("--oracle-load-timeout", type=float, default=900.0)
    p.add_argument("--timeout", type=float, default=1800.0, help="per-run/request timeout s")
    p.add_argument("--max-memory-gib", type=float, default=MEMORY_CEILING_GIB)
    p.add_argument("--no-f16-parity", dest="f16_parity", action="store_false",
                   help="skip the F16 KV parity pass (its gate is then SKIP, see --allow-skip)")
    p.add_argument("--f16-parity", dest="f16_parity", action="store_true", default=True)
    p.add_argument("--allow-skip", action="store_true",
                   help="downgrade hard-gate SKIPs to warnings (subset/smoke runs)")
    p.add_argument("--out", default=None, help="JSON results path (default: ./bench-results.json)")
    p.add_argument("--tmpdir", default="/tmp/bench-suite-tmp")
    p.add_argument("--dry-run", action="store_true",
                   help="print discovery/plan only; executes nothing; exit 0")
    args = p.parse_args(argv)
    args.model_overrides = parse_overrides(args.model_overrides)
    # --quiet-abort needs quiet sampling to have anything to abort on.
    args.quiet_check = effective_quiet_check(args.quiet_check, args.quiet_abort)
    tier_src = workload_source(args.tier, args.decode_tokens)
    try:
        args.decode_tokens = resolve_workload_tokens(args.tier, args.decode_tokens)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    args.m1infer = find_m1infer(args.m1infer)
    if args.m1infer is None and not args.dry_run:
        print("error: m1infer binary not found (--m1infer, $M1INFER_BIN, ./build/src/cli/m1infer)",
              file=sys.stderr)
        return 2
    cfg = Cfg(args)
    gates = [g.strip() for g in args.gates.split(",") if g.strip()]
    unknown = [g for g in gates if g not in GATES]
    if unknown:
        print(f"error: unknown gate(s) {unknown}; choose from {sorted(GATES)}", file=sys.stderr)
        return 2
    print(f"bench_suite: m1infer={args.m1infer} oracle={cfg.oracle_bin} "
          f"baseline={args.baseline} models_dir={args.models_dir}")
    for tier, recorded, expected in cfg.baseline_tier_mismatches:
        print(f"warning: baseline workload tier {tier}={recorded} disagrees with the "
              f"harness ({expected}); scripts/bench_suite.py WORKLOAD_TIERS is authoritative",
              file=sys.stderr)
    print(f"workload tier: {args.tier or 'default'} -> {args.decode_tokens} generated tokens "
          f"({tier_src}; tiers: {WORKLOAD_TIERS})")
    for line in format_tier_cost_table(list(cfg.models)):
        print(line)
    for name, info in cfg.models.items():
        print(f"  model {name}: path={info['path']} draft={info['draft_path']} kind={info['kind']}")
    if args.dry_run:
        print(f"dry-run plan: gates={gates} tier={args.tier or 'default'}"
              f" generated_tokens={args.decode_tokens} pingpong(main={args.pingpong_main_tokens},"
              f"sub={args.pingpong_sub_tokens},stray={args.pingpong_stray_tokens}) "
              f"subagent(main={args.subagent_main_tokens},sub={args.subagent_sub_tokens}) "
              f"f16_parity={args.f16_parity} allow_skip={args.allow_skip} "
              f"repetitions={args.repetitions} quiet_check={args.quiet_check} "
              f"quiet_abort={args.quiet_abort}")
        print("dry-run: nothing executed")
        return 0
    results = []
    for g in gates:
        print(f"\n=== gate: {g} ===", flush=True)
        try:
            sub = GATES[g](cfg)
        except Exception as e:  # noqa: BLE001
            sub = [GateResult(g, "FAIL", f"gate crashed: {e!r}")]
        for r in sub:
            print(f"  {r}", flush=True)
        results.extend(sub)
    print("\n=== summary ===")
    for g in gates:
        sub = [r for r in results if r.name.split("/")[0] == g or r.name.startswith(g)]
        # performance gate also receives the model-swap subresult from memory
        if sub and all(r.status == "REPORT" for r in sub):
            print(f"  {g}: REPORT ({REPORT_ONLY_NOTE})")
        else:
            print(f"  {g}: {aggregate_status(sub) if sub else 'SKIP (no subresults)'}")
    overall = aggregate_status(results) if results else "SKIP"
    code = exit_code(results, lenient_skip=args.allow_skip)
    contended = [r.name for r in results if (r.measured or {}).get("contended")]
    if contended:
        print(f"  warning: CONTENDED run(s) {contended} -- the numbers are labelled, "
              f"not failed; re-measure on a quiet machine before recording a baseline")
    print(f"  OVERALL: {overall} (exit={code}; allow_skip={args.allow_skip}; "
          f"hard-gate SKIP {'warns only' if args.allow_skip else 'fails'})")
    out_path = args.out or os.path.join(os.getcwd(), "bench-results.json")
    try:
        with open(out_path, "w") as f:
            json.dump({"timestamp_utc": datetime.now(timezone.utc).isoformat(),
                       "m1infer": args.m1infer, "oracle": cfg.oracle_bin,
                       "workload": {"tier": args.tier, "generated_tokens": args.decode_tokens,
                                    "source": tier_src, "tiers": WORKLOAD_TIERS,
                                    "baseline_tiers": cfg.baseline_tiers},
                       "gates_selected": gates, "allow_skip": args.allow_skip,
                       "repetitions": args.repetitions,
                       "quiet_check": args.quiet_check,
                       "quiet_abort": args.quiet_abort,
                       "quiet_contended": bool(contended),
                       "overall": overall, "exit_code": code,
                       "results": [r.to_dict() for r in results]}, f, indent=2)
        print(f"  results written to {out_path}")
    except Exception as e:  # noqa: BLE001
        print(f"  warning: could not write {out_path}: {e}", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
