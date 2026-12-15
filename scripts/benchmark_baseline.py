#!/usr/bin/env python3
"""Reproducible M1 16 GB baseline benchmark suite for llama-swap + llama-server + bmoe-server."""

import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone

BASE_URL = os.environ.get("M1INFER_BASE_URL", "http://127.0.0.1:8080")
LOG_PATH = "/Users/justin/Library/Logs/llama-swap.log"
OUT_JSON = os.environ.get(
    "BENCH_OUT_JSON",
    "/Users/justin/.gemini/antigravity-cli/brain/a8b1e3ad-3b7d-4b78-8629-18ecff5ad113/scratch/m1-16gb-baseline.json",
)

MODELS = [
    "Qwen3.5-4B",
    "Gemma-4-12b",
    "Gemma-4-26B-A4B",
    "Qwen3.6-35B-A3B",
    "Qwen4-35B-A3B",
]

# ~13-15 words/tokens per paragraph with varied deterministic identifiers (no repetition, avoids ngram-mod inflation)
TOPICS = [
    "scheduler", "allocator", "residency", "dispatch", "pipeline", "tokenizer",
    "quantizer", "prefill", "attention", "softmax", "matvec", "gemm",
    "bandwidth", "latency", "throughput", "pagefile", "nvme", "semaphore",
    "descriptor", "command_buffer", "threadgroup", "simdgroup", "register",
    "cacheline", "histogram", "telemetry", "checkpoint", "radix_trie", "eviction",
    "compaction", "mmap_region", "residency_set", "unified_mem", "page_table",
]
VERBS = [
    "schedules", "validates", "transforms", "partitions", "streams", "aligns",
    "coalesces", "quantizes", "dequantizes", "reclaims", "tracks", "indexes",
    "dispatches", "synchronizes", "accumulates", "normalizes", "projects", "routes",
]
ADJS = [
    "contiguous", "aligned", "asynchronous", "deterministic", "bounded", "sparse",
    "resident", "evictable", "pinned", "ephemeral", "pipelined", "monolithic",
    "granular", "compressed", "hierarchical", "zero_copy", "lock_free", "strided",
]


def make_non_repetitive_text(target_tokens: int, seed_offset: int = 0) -> str:
    """Generate varied technical prose+code calibrated to ~target_tokens (~1.3 tokens/word)."""
    # ~18-22 tokens per sentence; aim for ~target_tokens * 0.72 words
    target_words = max(16, int(target_tokens * 0.72))
    words = []
    idx = seed_offset
    while len(words) < target_words:
        t1 = TOPICS[(idx * 7 + 3) % len(TOPICS)]
        t2 = TOPICS[(idx * 13 + 5) % len(TOPICS)]
        t3 = TOPICS[(idx * 17 + 11) % len(TOPICS)]
        v1 = VERBS[(idx * 11 + 2) % len(VERBS)]
        v2 = VERBS[(idx * 19 + 7) % len(VERBS)]
        a1 = ADJS[(idx * 5 + 1) % len(ADJS)]
        a2 = ADJS[(idx * 23 + 9) % len(ADJS)]
        tag = f"seg_{idx:04d}_{((idx * 2654435761) & 0xFFFF):04x}"
        sent = (
            f"In {tag}, the {a1} {t1} subsystem {v1} each {a2} {t2} block "
            f"across lane {idx % 8} before {t3} {v2} offset {(idx * 64) % 4096} "
            f"with stride {(idx % 15) + 1} and checksum {((idx * 97) % 8999) + 1000}."
        )
        words.extend(sent.split())
        idx += 1
    return " ".join(words[:target_words])


def http_get_json(path: str, timeout: float = 15.0):
    req = urllib.request.Request(BASE_URL + path, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip() else {}


def http_post_json(path: str, payload=None, timeout: float = 60.0):
    body = json.dumps(payload or {}).encode("utf-8")
    req = urllib.request.Request(
        BASE_URL + path, data=body, method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip() else {}


def unload_all(wait_s: float = 2.0):
    # m1infer serve: synchronous POST /unload (legacy llama-swap used
    # GET /unload); completion is signalled by GET /status active_model=null
    # (legacy llama-swap used GET /running).
    http_post_json("/unload", {}, timeout=120.0)
    deadline = time.monotonic() + 60.0
    while time.monotonic() < deadline:
        try:
            status = http_get_json("/status")
        except Exception:
            status = {}
        if status.get("active_model") is None:
            time.sleep(wait_s)
            return True
        time.sleep(0.5)
    return False


def get_system_memory():
    out = {}
    try:
        swap_str = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()
        out["swap_raw"] = swap_str
        m = re.search(r"used\s*=\s*([\d.]+)M", swap_str)
        out["swap_used_mib"] = float(m.group(1)) if m else None
    except Exception as e:
        out["swap_err"] = str(e)
    try:
        mp = subprocess.check_output(["memory_pressure", "-Q"], text=True, stderr=subprocess.STDOUT)
        m = re.search(r"free percentage:\s*(\d+)%", mp)
        out["mem_free_pct"] = int(m.group(1)) if m else None
    except Exception as e:
        out["mp_err"] = str(e)
    try:
        vm = subprocess.check_output(["vm_stat"], text=True)
        def grab(pat):
            mm = re.search(pat, vm)
            return int(mm.group(1)) if mm else None
        ps = 16384
        wired = grab(r"Pages wired down:\s*(\d+)\.")
        comp = grab(r"Pages occupied by compressor:\s*(\d+)\.")
        pageouts = grab(r"Pageouts:\s*(\d+)\.")
        swapins = grab(r"Swapins:\s*(\d+)\.")
        swapouts = grab(r"Swapouts:\s*(\d+)\.")
        out["wired_mib"] = round(wired * ps / (1024 * 1024), 1) if wired is not None else None
        out["compressed_mib"] = round(comp * ps / (1024 * 1024), 1) if comp is not None else None
        out["pageouts"] = pageouts
        out["swapins"] = swapins
        out["swapouts"] = swapouts
    except Exception as e:
        out["vm_stat_err"] = str(e)
    return out


def find_inference_pids():
    pids = []
    try:
        ps_out = subprocess.check_output(["ps", "-axo", "pid=,rss=,vsz=,comm="], text=True)
        for line in ps_out.splitlines():
            parts = line.strip().split(None, 3)
            if len(parts) == 4:
                pid, rss_kb, vsz_kb, comm = parts
                if "llama-server" in comm or "bmoe-server" in comm or "m1infer" in comm:
                    pids.append({
                        "pid": int(pid),
                        "rss_mib": round(int(rss_kb) / 1024.0, 1),
                        "vsz_mib": round(int(vsz_kb) / 1024.0, 1),
                        "comm": os.path.basename(comm),
                    })
    except Exception:
        pass
    return pids


def get_footprint_mib(pid: int):
    try:
        out = subprocess.check_output(["footprint", "-p", str(pid)], text=True, stderr=subprocess.STDOUT)
        m = re.search(r"Footprint:\s*([\d.]+)\s*(KB|MB|GB|B)", out)
        if m:
            val = float(m.group(1))
            unit = m.group(2)
            if unit == "KB":
                return round(val / 1024.0, 1)
            if unit == "MB":
                return round(val, 1)
            if unit == "GB":
                return round(val * 1024.0, 1)
            return round(val / (1024.0 * 1024.0), 1)
    except Exception:
        return None
    return None


class MemorySampler:
    def __init__(self, interval_s: float = 0.5):
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread = None
        self.peak_rss_mib = 0.0
        self.peak_swap_used_mib = 0.0
        self.min_mem_free_pct = 100
        self.peak_compressed_mib = 0.0
        self.peak_wired_mib = 0.0
        self.samples = 0
        self.last_pids = []

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            pids = find_inference_pids()
            if pids:
                self.last_pids = pids
                tot_rss = sum(p["rss_mib"] for p in pids)
                if tot_rss > self.peak_rss_mib:
                    self.peak_rss_mib = tot_rss
            sys_mem = get_system_memory()
            if sys_mem.get("swap_used_mib") is not None:
                self.peak_swap_used_mib = max(self.peak_swap_used_mib, sys_mem["swap_used_mib"])
            if sys_mem.get("mem_free_pct") is not None:
                self.min_mem_free_pct = min(self.min_mem_free_pct, sys_mem["mem_free_pct"])
            if sys_mem.get("compressed_mib") is not None:
                self.peak_compressed_mib = max(self.peak_compressed_mib, sys_mem["compressed_mib"])
            if sys_mem.get("wired_mib") is not None:
                self.peak_wired_mib = max(self.peak_wired_mib, sys_mem["wired_mib"])
            self.samples += 1
            self._stop.wait(self.interval_s)

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        footprints = []
        for p in self.last_pids:
            fp = get_footprint_mib(p["pid"])
            footprints.append({"pid": p["pid"], "comm": p["comm"], "rss_mib": p["rss_mib"], "footprint_mib": fp})
        return {
            "samples": self.samples,
            "peak_rss_mib": round(self.peak_rss_mib, 1),
            "peak_swap_used_mib": round(self.peak_swap_used_mib, 1),
            "min_mem_free_pct": self.min_mem_free_pct,
            "peak_compressed_mib": round(self.peak_compressed_mib, 1),
            "peak_wired_mib": round(self.peak_wired_mib, 1),
            "post_processes": footprints,
        }


def parse_new_log_lines(start_offset: int):
    try:
        with open(LOG_PATH, "r", errors="replace") as f:
            f.seek(start_offset)
            data = f.read()
            end_offset = f.tell()
        return data, end_offset
    except Exception:
        return "", start_offset


def run_chat_stream(model: str, messages: list, max_tokens: int = 64, timeout_s: float = 360.0):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        BASE_URL + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    mem_before = get_system_memory()
    log_offset = os.path.getsize(LOG_PATH) if os.path.exists(LOG_PATH) else 0
    sampler = MemorySampler(0.5)
    sampler.start()

    t_start = time.perf_counter()
    t_first_token = None
    t_first_content = None
    content_parts = []
    reasoning_parts = []
    timings = None
    bmoe_summary = None
    usage = None
    chunk_count = 0
    err = None

    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    obj = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                now = time.perf_counter()
                if obj.get("timings"):
                    timings = obj["timings"]
                if obj.get("bmoe") and obj["bmoe"].get("summary"):
                    bmoe_summary = obj["bmoe"]["summary"]
                if obj.get("usage"):
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    rc = delta.get("reasoning_content")
                    cc = delta.get("content")
                    if rc:
                        if t_first_token is None:
                            t_first_token = now
                        reasoning_parts.append(rc)
                        chunk_count += 1
                    if cc:
                        if t_first_token is None:
                            t_first_token = now
                        if t_first_content is None:
                            t_first_content = now
                        content_parts.append(cc)
                        chunk_count += 1
    except Exception as e:
        err = repr(e)

    t_end = time.perf_counter()
    mem_stats = sampler.stop()
    mem_after = get_system_memory()
    log_text, _ = parse_new_log_lines(log_offset)

    total_ms = (t_end - t_start) * 1000.0
    ttft_first_token_ms = (t_first_token - t_start) * 1000.0 if t_first_token else None
    ttft_first_content_ms = (t_first_content - t_start) * 1000.0 if t_first_content else None

    comp_tokens = None
    if usage and usage.get("completion_tokens") is not None:
        comp_tokens = usage["completion_tokens"]
    elif timings and timings.get("predicted_n") is not None:
        comp_tokens = timings["predicted_n"]

    client_decode_tok_s = None
    if comp_tokens and comp_tokens > 1 and t_first_token is not None:
        gen_s = t_end - t_first_token
        if gen_s > 0:
            client_decode_tok_s = round((comp_tokens - 1) / gen_s, 2)

    health_ms = None
    if log_text:
        m_load = re.search(r"(\d{4}-\d{2}-\d{2}T[\d:.+-]+).*Health check passed", log_text)
        if m_load:
            health_ms = m_load.group(1)

    return {
        "model": model,
        "error": err,
        "total_wall_ms": round(total_ms, 2),
        "ttft_first_token_ms": round(ttft_first_token_ms, 2) if ttft_first_token_ms is not None else None,
        "ttft_first_content_ms": round(ttft_first_content_ms, 2) if ttft_first_content_ms is not None else None,
        "client_decode_tok_s": client_decode_tok_s,
        "chunk_count": chunk_count,
        "usage": usage,
        "timings": timings,
        "bmoe_summary": bmoe_summary,
        "mem_before": mem_before,
        "mem_after": mem_after,
        "mem_stats": mem_stats,
        "swap_delta_mib": round(
            (mem_after.get("swap_used_mib") or 0) - (mem_before.get("swap_used_mib") or 0), 2
        ),
        "health_log_ts": health_ms,
        "assistant_text": "".join(content_parts),
        "reasoning_preview": "".join(reasoning_parts)[:120],
    }


def save_results(results: dict):
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)


def main():
    results = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "initial_unload": unload_all(),
        "initial_system_memory": get_system_memory(),
        "models": {},
        "swaps": {},
    }
    save_results(results)

    # Pre-generate deterministic prompt texts
    prompts_by_len = {
        1024: make_non_repetitive_text(980, seed_offset=100),
        4096: make_non_repetitive_text(4050, seed_offset=2000),
        8192: make_non_repetitive_text(8140, seed_offset=8000),
        16384: make_non_repetitive_text(16320, seed_offset=20000),
    }

    for model in MODELS:
        print(f"\n=== Benchmarking {model} ===", flush=True)
        unload_all()
        mres = {"cold_load": None, "cold_sweep": {}, "warm_prefix": {}}

        # 1. Cold-load latency
        t0_iso = datetime.now().astimezone().isoformat()
        cold_load = run_chat_stream(
            model,
            [{"role": "user", "content": f"[{uuid.uuid4().hex[:8]}] Reply with one word: ready."}],
            max_tokens=4,
            timeout_s=180.0,
        )
        cold_load["request_start_iso"] = t0_iso
        mres["cold_load"] = cold_load
        print(
            f"  cold_load: wall={cold_load['total_wall_ms']}ms ttft={cold_load['ttft_first_token_ms']}ms "
            f"rss={cold_load['mem_stats']['peak_rss_mib']}MiB swap_delta={cold_load['swap_delta_mib']}MiB err={cold_load['error']}",
            flush=True,
        )

        # 2. Cold-prompt prefill & decode sweep
        abort_longer = False
        for plen in [1024, 4096, 8192, 16384]:
            if abort_longer:
                mres["cold_sweep"][str(plen)] = {"skipped": "Previous length exceeded safety threshold"}
                continue
            max_tok = 128 if plen == 1024 else 64
            nonce = uuid.uuid4().hex[:10]
            msg = (
                f"[Run {nonce}] Summarize the core subsystem pattern in the following trace in 2 sentences:\n\n"
                + prompts_by_len[plen]
            )
            r = run_chat_stream(model, [{"role": "user", "content": msg}], max_tokens=max_tok, timeout_s=360.0)
            mres["cold_sweep"][str(plen)] = r
            ptps = (r.get("timings") or {}).get("prompt_per_second")
            dtps = (r.get("timings") or {}).get("predicted_per_second")
            pn = (r.get("timings") or {}).get("prompt_n")
            print(
                f"  cold_{plen}: prompt_n={pn} ttft={r['ttft_first_token_ms']}ms pp={ptps} tg={dtps} "
                f"rss={r['mem_stats']['peak_rss_mib']}MiB swap_d={r['swap_delta_mib']}MiB free%={r['mem_stats']['min_mem_free_pct']} err={r['error']}",
                flush=True,
            )
            if r["error"] or (r["total_wall_ms"] > 220000 and plen >= 8192):
                abort_longer = True
            if r["mem_stats"]["min_mem_free_pct"] < 15 and plen >= 8192:
                abort_longer = True

        # 3. Warm-prefix / multi-turn (same model, no swap)
        sys_prefix = (
            f"[Session {uuid.uuid4().hex[:8]}] You are an Apple Silicon systems engineer. "
            "Use the following architecture specification to answer questions concisely.\n\n"
            + make_non_repetitive_text(3980, seed_offset=50000)
        )
        t1_msgs = [
            {"role": "system", "content": sys_prefix},
            {"role": "user", "content": "Which subsystem handles aligned block partitioning in seg_0001?"},
        ]
        turn1 = run_chat_stream(model, t1_msgs, max_tokens=64, timeout_s=240.0)
        mres["warm_prefix"]["turn1_cold"] = turn1
        asst1 = turn1.get("assistant_text") or "The scheduler subsystem handles aligned block partitioning."

        t2_msgs = t1_msgs + [
            {"role": "assistant", "content": asst1},
            {"role": "user", "content": "Now explain how checksum verification interacts with lane 3 in seg_0005 and what bounds its latency."},
        ]
        turn2 = run_chat_stream(model, t2_msgs, max_tokens=64, timeout_s=240.0)
        mres["warm_prefix"]["turn2_linear_warm"] = turn2

        t3_msgs = [
            {"role": "system", "content": sys_prefix},
            {"role": "user", "content": "Instead of seg_0001, describe the eviction and compaction interactions in seg_0010 across 4 lanes."},
        ]
        turn3 = run_chat_stream(model, t3_msgs, max_tokens=64, timeout_s=240.0)
        mres["warm_prefix"]["turn3_branched_warm"] = turn3
        print(
            f"  warm: t1={turn1['ttft_first_token_ms']}ms(cache={(turn1.get('timings') or {}).get('cache_n')}) "
            f"t2={turn2['ttft_first_token_ms']}ms(cache={(turn2.get('timings') or {}).get('cache_n')}) "
            f"t3={turn3['ttft_first_token_ms']}ms(cache={(turn3.get('timings') or {}).get('cache_n')})",
            flush=True,
        )

        results["models"][model] = mres
        save_results(results)

    # 4. Model-swap & Post-Swap Warm-Prefix Latency
    print("\n=== Benchmarking Model Swaps ===", flush=True)
    swap_prefix_a = (
        f"[SwapPairA {uuid.uuid4().hex[:8]}] Architecture reference:\n\n"
        + make_non_repetitive_text(3980, seed_offset=70000)
    )
    swap_prefix_b = (
        f"[SwapPairB {uuid.uuid4().hex[:8]}] Architecture reference:\n\n"
        + make_non_repetitive_text(3980, seed_offset=85000)
    )

    # Pair A: Dense <-> Dense (Qwen3.5-4B <-> Gemma-4-12b)
    unload_all()
    a_seed = run_chat_stream(
        "Qwen3.5-4B",
        [{"role": "system", "content": swap_prefix_a}, {"role": "user", "content": "Summarize seg_0002 in one sentence."}],
        max_tokens=32,
        timeout_s=180.0,
    )
    a_to_b = run_chat_stream(
        "Gemma-4-12b",
        [{"role": "user", "content": "Reply with one word: ok."}],
        max_tokens=4,
        timeout_s=180.0,
    )
    b_to_a_warm = run_chat_stream(
        "Qwen3.5-4B",
        [{"role": "system", "content": swap_prefix_a}, {"role": "user", "content": "Now summarize seg_0004 in one sentence."}],
        max_tokens=32,
        timeout_s=180.0,
    )
    results["swaps"]["pair_a_dense_dense"] = {
        "qwen35_4b_seed": a_seed,
        "swap_to_gemma4_12b": a_to_b,
        "swap_back_qwen35_4b_4k_prefix": b_to_a_warm,
    }
    print(
        f"  Pair A: Qwen->Gemma12b={a_to_b['ttft_first_token_ms']}ms, "
        f"Gemma12b->Qwen(4k)={b_to_a_warm['ttft_first_token_ms']}ms (cache={(b_to_a_warm.get('timings') or {}).get('cache_n')})",
        flush=True,
    )
    save_results(results)

    # Pair B: MoE <-> Dense (Gemma-4-26B-A4B <-> Qwen3.5-4B)
    unload_all()
    b_seed = run_chat_stream(
        "Gemma-4-26B-A4B",
        [{"role": "system", "content": swap_prefix_b}, {"role": "user", "content": "Summarize seg_0002 in one sentence."}],
        max_tokens=32,
        timeout_s=240.0,
    )
    moe_to_dense = run_chat_stream(
        "Qwen3.5-4B",
        [{"role": "user", "content": "Reply with one word: ok."}],
        max_tokens=4,
        timeout_s=180.0,
    )
    dense_to_moe_warm = run_chat_stream(
        "Gemma-4-26B-A4B",
        [{"role": "system", "content": swap_prefix_b}, {"role": "user", "content": "Now summarize seg_0004 in one sentence."}],
        max_tokens=32,
        timeout_s=240.0,
    )
    results["swaps"]["pair_b_moe_dense"] = {
        "gemma4_26b_seed": b_seed,
        "swap_to_qwen35_4b": moe_to_dense,
        "swap_back_gemma4_26b_4k_prefix": dense_to_moe_warm,
    }
    print(
        f"  Pair B: Gemma26B->Qwen4B={moe_to_dense['ttft_first_token_ms']}ms, "
        f"Qwen4B->Gemma26B(4k)={dense_to_moe_warm['ttft_first_token_ms']}ms (cache={(dense_to_moe_warm.get('timings') or {}).get('cache_n')})",
        flush=True,
    )
    save_results(results)

    # Pair C: MoE <-> MoE (Qwen3.6-35B-A3B -> Gemma-4-26B-A4B)
    unload_all()
    c_seed = run_chat_stream(
        "Qwen3.6-35B-A3B",
        [{"role": "user", "content": "Reply with one word: ready."}],
        max_tokens=4,
        timeout_s=240.0,
    )
    c_to_gemma = run_chat_stream(
        "Gemma-4-26B-A4B",
        [{"role": "user", "content": "Reply with one word: ready."}],
        max_tokens=4,
        timeout_s=240.0,
    )
    results["swaps"]["pair_c_moe_moe"] = {
        "qwen36_35b_seed": c_seed,
        "swap_to_gemma4_26b": c_to_gemma,
    }
    print(
        f"  Pair C: Qwen3.6->Gemma26B={c_to_gemma['ttft_first_token_ms']}ms",
        flush=True,
    )

    results["final_unload"] = unload_all()
    results["final_system_memory"] = get_system_memory()
    save_results(results)
    print("\n=== Benchmark Complete ===", flush=True)


if __name__ == "__main__":
    main()
