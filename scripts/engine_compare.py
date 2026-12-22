#!/usr/bin/env python3
"""Cross-engine comparison: bmoe (m1infer) vs llama.cpp on one model and prompt set.

Zero-dependency stdlib Python 3. Runs the *same* deterministic prompts through
both engines and prints a side-by-side table (plus JSON via ``--out``):

  turns   HTTP turns against each engine's OpenAI ``/v1/completions`` endpoint
          (streaming, so TTFT is measured client-side and the server's
          ``timings`` give prompt/predicted tok/s). One server instance per
          engine serves the whole turn list, so the warm turn pair measures
          prefix reuse (``cache_n``) on the shared prefix.
  bench   optional (``--with-bench``): ``m1infer bench`` vs ``llama-bench`` for
          clean prefill/decode tok/s without HTTP overhead.

Prompts come from ``bench_suite.make_text`` (varied deterministic prose with
per-sentence identifiers), which avoids n-gram repetition inflating either
engine's speculative decode.

Both engines run sequentially, never at the same time, so their memory
footprints do not contend.

Usage:
  python3 scripts/engine_compare.py --model /path/to/Qwen4-35B-A3B-00001-of-00002.gguf
  python3 scripts/engine_compare.py --model model.gguf --with-bench \
      --llama-spec ngram-mod --out compare.json
  python3 scripts/engine_compare.py --model model.gguf --dry-run
"""

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone

try:  # sibling module when run as scripts/engine_compare.py
    from bench_suite import make_text, parse_bench_output
except ImportError:  # run as a module from the repo root
    from scripts.bench_suite import make_text, parse_bench_output

MEMORY_CEILING_GIB = 13.5
DEFAULT_PREFILL_LENGTHS = "1024,4096,8192"
DEFAULT_DECODE_TOKENS = 128
DEFAULT_WARM_TOKENS = 4096
NGRAM_MOD_ARGS = ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-match", "24",
                  "--spec-ngram-mod-n-min", "48", "--spec-ngram-mod-n-max", "64"]


# --------------------------------------------------------------------------
# Pure helpers (dry-run / table shape is stable without any model)
# --------------------------------------------------------------------------
def parse_csv_ints(text):
    return [int(x) for x in str(text).split(",") if x.strip()]


def build_turns(prefill_lengths, decode_tokens, warm_tokens):
    """Deterministic turn list shared by every engine arm.

    Warm turns reuse an identical prefix in the same server instance, so the
    second turn exposes prefix-cache reuse (``cache_n``) and warm TTFT.
    """
    turns = []
    for n in prefill_lengths:
        turns.append({"id": f"prefill_{n}", "prompt": make_text(n, seed_offset=n * 10),
                      "max_tokens": 8})
    turns.append({"id": f"decode_{decode_tokens}",
                  "prompt": "Explain why unified memory helps.",
                  "max_tokens": decode_tokens})
    prefix = make_text(warm_tokens, seed_offset=50000)
    turns.append({"id": "warm_turn1",
                  "prompt": prefix + "\n\nWhich subsystem handles seg_0001?",
                  "max_tokens": 16})
    turns.append({"id": "warm_turn2",
                  "prompt": prefix + "\n\nInstead, describe eviction in seg_0010.",
                  "max_tokens": 16})
    return turns


def measurement_specs(turns, decode_tokens):
    """(workload, unit, better, turn id, metric getter) for the turn table."""
    specs = []
    for t in turns:
        tid = t["id"]
        if tid.startswith("prefill_"):
            n = tid.split("_", 1)[1]
            specs.append({"workload": f"prefill {n}", "unit": "tok/s",
                          "better": "higher", "turn": tid,
                          "metric": lambda r: (r.get("timings") or {}).get("prompt_per_second")})
            specs.append({"workload": f"ttft {n}", "unit": "ms",
                          "better": "lower", "turn": tid,
                          "metric": lambda r: r.get("ttft_ms")})
        elif tid.startswith("decode_"):
            specs.append({"workload": f"decode {decode_tokens}", "unit": "tok/s",
                          "better": "higher", "turn": tid,
                          "metric": lambda r: (r.get("timings") or {}).get("predicted_per_second")})
        elif tid == "warm_turn2":
            specs.append({"workload": "warm turn2 TTFT", "unit": "ms",
                          "better": "lower", "turn": tid,
                          "metric": lambda r: r.get("ttft_ms")})
            specs.append({"workload": "warm turn2 cache_n", "unit": "tokens",
                          "better": "higher", "turn": tid,
                          "metric": lambda r: (r.get("timings") or {}).get("cache_n")})
    return specs


def measurement_rows(arm, specs):
    rows = []
    for spec in specs:
        r = (arm.get("turns") or {}).get(spec["turn"])
        v = spec["metric"](r) if r else None
        rows.append({"workload": spec["workload"], "unit": spec["unit"],
                     "better": spec["better"],
                     "values": {arm["label"]: float(v)} if isinstance(v, (int, float)) else {}})
    return rows


def merge_rows(rows):
    """Merge per-arm row lists by (workload, unit, better), keeping order."""
    merged, index = [], {}
    for row in rows:
        key = (row["workload"], row["unit"], row["better"])
        if key not in index:
            index[key] = len(merged)
            merged.append({"workload": row["workload"], "unit": row["unit"],
                           "better": row["better"], "values": {}})
        merged[index[key]]["values"].update(row["values"])
    return merged


def bench_rows(bench, decode_tokens):
    """Rows from {arm label: {ppN|tgN: tok/s}} bench dicts."""
    rows = {}
    for label, results in bench.items():
        for key, value in results.items():
            if key.startswith("_") or not isinstance(value, (int, float)):
                continue
            if key.startswith("tg"):
                workload, unit, better = f"bench decode {decode_tokens}", "tok/s", "higher"
            else:
                workload, unit, better = f"bench {key}", "tok/s", "higher"
            row = rows.setdefault((workload, unit, better),
                                  {"workload": workload, "unit": unit,
                                   "better": better, "values": {}})
            row["values"][label] = float(value)
    return list(rows.values())


def format_value(value, unit):
    if unit == "ms":
        return f"{value:.0f}"
    if unit == "tok/s":
        return f"{value:.1f}"
    if unit == "tokens":
        return f"{value:.0f}"
    return f"{value:.2f}"


def best_arm(row, arms):
    vals = [(a, row["values"][a]) for a in arms if a in row["values"]]
    if not vals:
        return "-"
    pick = max if row["better"] == "higher" else min
    best = pick(v for _, v in vals)
    winners = [a for a, v in vals if v == best]
    return winners[0] if len(winners) == 1 else "tie"


def format_table(rows, arms):
    headers = ["workload", "unit"] + list(arms) + ["best"]
    body = []
    for row in rows:
        cells = [row["workload"], row["unit"]]
        for a in arms:
            v = row["values"].get(a)
            cells.append("-" if v is None else format_value(v, row["unit"]))
        cells.append(best_arm(row, arms))
        body.append(cells)
    widths = [max(len(str(r[i])) for r in [headers] + body) for i in range(len(headers))]
    lines = ["  ".join(str(c).ljust(w) for c, w in zip(headers, widths)).rstrip(),
             "  ".join("-" * w for w in widths)]
    for r in body:
        lines.append("  ".join(str(c).ljust(w) for c, w in zip(r, widths)).rstrip())
    return "\n".join(lines)


def parse_llama_bench_json(text):
    """llama-bench -o json -> {test: avg_ts} (e.g. {'pp1024': 106.4, 'tg128': 9.2})."""
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return {}
    if isinstance(data, dict):
        data = [data]
    out = {}
    for entry in data if isinstance(data, list) else []:
        if not isinstance(entry, dict):
            continue
        ts = entry.get("avg_ts")
        if not isinstance(ts, (int, float)):
            continue
        test = entry.get("test")
        if not test:
            test = f"pp{entry.get('n_prompt', 0)}" if not entry.get("n_gen") else f"tg{entry.get('n_gen')}"
        out[test] = float(ts)
    return out


# --------------------------------------------------------------------------
# Process / HTTP plumbing
# --------------------------------------------------------------------------
def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def run_cmd(cmd, timeout=3600.0):
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, timeout=timeout)
        return proc.returncode, proc.stdout or "", time.perf_counter() - t0
    except subprocess.TimeoutExpired as e:
        return 124, (e.stdout or ""), time.perf_counter() - t0
    except Exception as e:  # noqa: BLE001
        return 127, repr(e), time.perf_counter() - t0


def http_get_json(url, timeout=15.0):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    return json.loads(raw) if raw.strip() else {}


def stream_completion(base, model, prompt, max_tokens, timeout=3600.0):
    """OpenAI /v1/completions, streamed: client TTFT + server timings."""
    payload = {"model": model, "prompt": prompt, "max_tokens": max_tokens,
               "temperature": 0, "ignore_eos": True, "stream": True,
               "cache_prompt": True,
               "stream_options": {"include_usage": True}}
    req = urllib.request.Request(base + "/v1/completions",
                                 data=json.dumps(payload).encode(),
                                 method="POST",
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft, timings, parts, err = None, {}, [], None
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
                for ch in obj.get("choices") or []:
                    piece = ch.get("text") or ""
                    if piece:
                        if ttft is None:
                            ttft = (time.perf_counter() - t0) * 1000.0
                        parts.append(piece)
    except Exception as e:  # noqa: BLE001
        err = repr(e)
    return {"ttft_ms": None if ttft is None else round(ttft, 2),
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "timings": timings, "text": "".join(parts)[:400], "error": err}


class ServerProc:
    """Launch an inference server, wait for /health, and tear it down."""

    def __init__(self, cmd, base, log_path, load_timeout=900.0,
                 health_paths=("/health",)):
        self.cmd = cmd
        self.base = base
        self.log_path = log_path
        self.load_timeout = load_timeout
        self.health_paths = health_paths
        self.proc = None
        self._log = None

    def __enter__(self):
        self._log = open(self.log_path, "w")
        self.proc = subprocess.Popen(self.cmd, stdout=self._log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + self.load_timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited rc={self.proc.returncode}; log {self.log_path}")
            for path in self.health_paths:
                try:
                    with urllib.request.urlopen(self.base + path, timeout=5) as r:
                        if r.status == 200:
                            return self
                except Exception:  # noqa: BLE001
                    pass
            time.sleep(1.0)
        raise RuntimeError(f"server not healthy within {self.load_timeout:.0f}s; log {self.log_path}")

    def __exit__(self, *exc):
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except Exception:  # noqa: BLE001
                self.proc.kill()
        if self._log:
            self._log.close()
        return False


# --------------------------------------------------------------------------
# Engine arms
# --------------------------------------------------------------------------
def find_binary(env_var, names, nightly_dir="~/llama-nightly"):
    cands = [os.environ.get(env_var)]
    cands += [os.path.join(os.path.expanduser(nightly_dir), n) for n in names]
    cands += [shutil.which(n) for n in names]
    for c in cands:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def model_id(path):
    return os.path.splitext(os.path.basename(path))[0]


def bmoe_serve_cmd(args, port):
    """bmoe-server takes engine flags directly; m1infer wraps them in `serve`."""
    if args.bmoe_server:
        cmd = [args.bmoe_server, "-m", args.model, "--host", "127.0.0.1",
               "--port", str(port), "-c", str(args.ctx),
               "-ctk", args.kv, "-ctv", args.kv]
        if args.moe_stream:
            cmd += ["--moe-stream"]
        if args.auto:
            cmd += ["--auto"]
        return cmd + list(args.bmoe_extra)
    cmd = [args.m1infer, "--max-memory-gib", str(args.max_memory_gib),
           "serve", "--host", "127.0.0.1", "--port", str(port),
           "--model", args.model]
    if args.draft:
        cmd += ["--draft-model", args.draft]
    if args.kv == "f16":
        cmd += ["--kv-f16"]
    return cmd + list(args.m1infer_extra)


def llama_serve_cmd(args, port, extra=()):
    cmd = [args.llama_server, "-m", args.model, "--port", str(port),
           "-c", str(args.ctx), "-ngl", "99", "-np", "1",
           "-b", "2048", "-ub", "1024",
           "-ctk", args.kv, "-ctv", args.kv]
    if args.llama_n_cpu_moe is not None:
        cmd += ["--n-cpu-moe", str(args.llama_n_cpu_moe)]
    if args.llama_moe_cache_mib is not None:
        cmd += ["--moe-cache-mib", str(args.llama_moe_cache_mib)]
    return cmd + list(extra) + list(args.llama_server_extra)


def run_turn_arm(label, cmd, model, turns, timeout):
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    log_path = f"/tmp/engine-compare-{label.replace('/', '_').replace('+', '_')}-{port}.log"
    arm = {"label": label, "turns": {}, "skips": [], "cmd": cmd, "log": log_path}
    try:
        with ServerProc(cmd, base, log_path, load_timeout=timeout,
                        health_paths=("/health", "/v1/models", "/status")):
            for turn in turns:
                r = stream_completion(base, model, turn["prompt"], turn["max_tokens"], timeout)
                arm["turns"][turn["id"]] = r
                if r["error"]:
                    arm["skips"].append(f"{label}/{turn['id']}: {r['error']}")
                elif not r["timings"]:
                    arm["skips"].append(f"{label}/{turn['id']}: no server timings (TTFT only)")
            try:  # bmoe serve exposes cache stats on /status; harmless if absent
                arm["status"] = http_get_json(base + "/status")
            except Exception:  # noqa: BLE001
                pass
    except Exception as e:  # noqa: BLE001
        arm["skips"].append(f"{label}: server unavailable: {e}")
    return arm


def run_llama_bench(binary, model, lengths, decode_tokens, extra, timeout):
    results = {}
    runs = [([binary, "-m", model, "-p", ",".join(map(str, lengths)),
              "-n", "0", "-r", "3", "-o", "json"] + list(extra), "pp"),
            ([binary, "-m", model, "-n", str(decode_tokens),
              "-r", "3", "-o", "json"] + list(extra), "tg")]
    for cmd, kind in runs:
        rc, out, _ = run_cmd(cmd, timeout=timeout)
        if rc != 0:
            results[f"_skip_{kind}"] = out[-400:]
            continue
        results.update(parse_llama_bench_json(out))
    return results


def run_m1infer_bench(m1infer, model, lengths, decode_tokens, timeout):
    results = {}
    for n in lengths:
        rc, out, _ = run_cmd([m1infer, "bench", "--model", model,
                             "--prompt-tokens", str(n), "--temperature", "0",
                             "--max-tokens", "8"], timeout=timeout)
        parsed = parse_bench_output(out)
        if rc == 0 and "prompt_per_second" in parsed:
            results[f"pp{n}"] = parsed["prompt_per_second"]
        else:
            results[f"_skip_pp{n}"] = (parsed.get("_stdout_tail") or out)[-400:]
    rc, out, _ = run_cmd([m1infer, "bench", "--model", model,
                         "--prompt", "Explain why unified memory helps.",
                         "--temperature", "0", "--max-tokens", str(decode_tokens)],
                        timeout=timeout)
    parsed = parse_bench_output(out)
    if rc == 0 and "predicted_per_second" in parsed:
        results[f"tg{decode_tokens}"] = parsed["predicted_per_second"]
    else:
        results[f"_skip_tg{decode_tokens}"] = (parsed.get("_stdout_tail") or out)[-400:]
    return results


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_args(argv):
    ap = argparse.ArgumentParser(
        description="Side-by-side bmoe (m1infer) vs llama.cpp comparison on one model.")
    ap.add_argument("--model", required=True, help="GGUF path (first shard for split models)")
    ap.add_argument("--draft", help="draft/MTP model path for the bmoe arm")
    ap.add_argument("--bmoe-server", help="bmoe-server binary (default: bmoe-server on PATH; "
                                          "takes engine flags directly)")
    ap.add_argument("--m1infer", help="m1infer binary (the repo CLI: `m1infer serve ...`; "
                                      "used when --bmoe-server is absent)")
    ap.add_argument("--llama-server", help="llama-server binary (default: $LLAMA_SERVER_BIN, "
                                          "~/llama-nightly, PATH)")
    ap.add_argument("--llama-bench", help="llama-bench binary (default: $LLAMA_BENCH_BIN, "
                                         "~/llama-nightly, PATH)")
    ap.add_argument("--engines", default="bmoe,llama",
                    help="comma list of arms to run: bmoe,llama (default both)")
    ap.add_argument("--llama-spec", help="extra llama.cpp arm with --spec-type TYPE "
                                        "(e.g. ngram-mod)")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--kv", choices=("q8_0", "f16"), default="q8_0")
    ap.add_argument("--auto", action="store_true", default=True,
                    help="bmoe-server --auto planning (default on)")
    ap.add_argument("--no-auto", dest="auto", action="store_false",
                    help="turn bmoe-server's planner off (keep its flags as given)")
    ap.add_argument("--moe-stream", action="store_true",
                    help="force bmoe-server --moe-stream (default: let --auto plan it; "
                         "dense models must not stream)")
    ap.add_argument("--llama-n-cpu-moe", type=int,
                    help="llama.cpp --n-cpu-moe N (keep MoE experts of the first N layers on "
                         "the CPU; 999 keeps them all there, as the repo's oracle does)")
    ap.add_argument("--llama-moe-cache-mib", type=int,
                    help="llama.cpp --moe-cache-mib N (GPU cache for CPU-resident experts)")
    ap.add_argument("--prefill-lengths", default=DEFAULT_PREFILL_LENGTHS)
    ap.add_argument("--decode-tokens", type=int, default=DEFAULT_DECODE_TOKENS)
    ap.add_argument("--warm-tokens", type=int, default=DEFAULT_WARM_TOKENS)
    ap.add_argument("--max-memory-gib", type=float, default=MEMORY_CEILING_GIB,
                    help="m1infer Memory Ledger ceiling (m1infer arm only)")
    ap.add_argument("--with-bench", action="store_true",
                    help="also compare m1infer bench vs llama-bench tok/s")
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--bmoe-extra", nargs=argparse.REMAINDER, default=[],
                    help="extra args appended to the bmoe-server command")
    ap.add_argument("--m1infer-extra", nargs=argparse.REMAINDER, default=[],
                    help="extra args appended to the m1infer serve command")
    ap.add_argument("--llama-server-extra", nargs=argparse.REMAINDER, default=[],
                    help="extra args appended to the llama-server command")
    ap.add_argument("--llama-bench-extra", nargs=argparse.REMAINDER, default=[],
                    help="extra args appended to llama-bench")
    ap.add_argument("--out", default="engine-compare.json")
    ap.add_argument("--allow-skip", action="store_true",
                    help="exit 0 when arms were skipped (subset/smoke runs)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the commands and prompt set, run nothing")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    args.bmoe_server = args.bmoe_server or shutil.which("bmoe-server")
    args.m1infer = args.m1infer or shutil.which("m1infer")
    args.llama_server = args.llama_server or find_binary("LLAMA_SERVER_BIN", ["llama-server"])
    args.llama_bench = args.llama_bench or find_binary("LLAMA_BENCH_BIN", ["llama-bench"])
    lengths = parse_csv_ints(args.prefill_lengths)
    turns = build_turns(lengths, args.decode_tokens, args.warm_tokens)
    engines = [e.strip() for e in args.engines.split(",") if e.strip()]

    # Arm plan: (label, kind, server extra).
    plan = []
    if "bmoe" in engines:
        plan.append({"label": "bmoe", "kind": "bmoe", "extra": []})
    if "llama" in engines:
        plan.append({"label": "llama.cpp", "kind": "llama", "extra": []})
        if args.llama_spec:
            plan.append({"label": f"llama.cpp+{args.llama_spec}", "kind": "llama",
                         "extra": ["--spec-type", args.llama_spec]})

    skips = []
    bmoe_bin = args.bmoe_server or args.m1infer
    if any(a["kind"] == "bmoe" for a in plan) and not bmoe_bin:
        skips.append("bmoe arm: no bmoe-server or m1infer binary found")
    if any(a["kind"] == "llama" for a in plan) and not args.llama_server:
        skips.append("llama.cpp arm: llama-server not found (--llama-server)")
    if args.with_bench and "llama" in engines and not args.llama_bench:
        skips.append("llama-bench arm: llama-bench not found (--llama-bench)")

    if args.dry_run:
        print(f"model: {args.model}")
        print(f"turn set ({sum(t['max_tokens'] for t in turns)} max generated tokens):")
        for t in turns:
            print(f"  {t['id']:<14} prompt_chars={len(t['prompt']):<7} max_tokens={t['max_tokens']}")
        print()
        for arm in plan:
            port = free_port()
            if arm["kind"] == "bmoe":
                cmd = bmoe_serve_cmd(args, port)
            else:
                cmd = llama_serve_cmd(args, port, arm["extra"])
            print(f"[{arm['label']}] " + " ".join(cmd))
            if arm["kind"] == "llama" and args.llama_bench:
                print(f"[{arm['label']} bench] {args.llama_bench} -m {args.model} "
                      f"-p {args.prefill_lengths} -n 0 -r 3 -o json")
                print(f"[{arm['label']} bench] {args.llama_bench} -m {args.model} "
                      f"-n {args.decode_tokens} -r 3 -o json")
            if arm["kind"] == "bmoe" and args.m1infer:
                print(f"[{arm['label']} bench] {args.m1infer} bench --model {args.model} "
                      f"--prompt-tokens N --temperature 0 --max-tokens 8")
        return 0

    for s in skips:
        print(f"[SKIP] {s}", file=sys.stderr)

    arms = []
    for arm in plan:
        if arm["kind"] == "bmoe":
            if not bmoe_bin:
                continue
            port = free_port()
            cmd = bmoe_serve_cmd(args, port)
        else:
            if not args.llama_server:
                continue
            port = free_port()
            cmd = llama_serve_cmd(args, port, arm["extra"])
        print(f"running {arm['label']} ...", file=sys.stderr, flush=True)
        arms.append(run_turn_arm(arm["label"], cmd, model_id(args.model), turns, args.timeout))

    bench = {}
    if args.with_bench:
        if args.m1infer and any(a["kind"] == "bmoe" for a in plan):
            print("running bmoe bench ...", file=sys.stderr, flush=True)
            bench["bmoe"] = run_m1infer_bench(args.m1infer, args.model, lengths,
                                             args.decode_tokens, args.timeout)
        elif any(a["kind"] == "bmoe" for a in plan):
            skips.append("bmoe bench: needs the m1infer CLI (bmoe-server has no bench mode)")
        if args.llama_bench and any(a["kind"] == "llama" for a in plan):
            print("running llama-bench ...", file=sys.stderr, flush=True)
            bench["llama.cpp"] = run_llama_bench(args.llama_bench, args.model, lengths,
                                                args.decode_tokens,
                                                args.llama_bench_extra, args.timeout)

    labels = [a["label"] for a in arms]
    specs = measurement_specs(turns, args.decode_tokens)
    rows = merge_rows([row for a in arms for row in measurement_rows(a, specs)]) + \
        bench_rows(bench, args.decode_tokens)

    for a in arms:
        skips.extend(a.get("skips") or [])
    for label, results in bench.items():
        for key, value in results.items():
            if key.startswith("_skip_"):
                skips.append(f"{label} bench {key[6:]}: {value.strip()[-200:]}")

    doc = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
           "model": args.model,
           "config": {"ctx": args.ctx, "kv": args.kv, "prefill_lengths": lengths,
                      "decode_tokens": args.decode_tokens,
                      "warm_tokens": args.warm_tokens,
                      "max_memory_gib": args.max_memory_gib,
                      "llama_spec": args.llama_spec},
           "arms": arms, "bench": bench, "rows": rows, "skips": skips}
    with open(args.out, "w") as f:
        json.dump(doc, f, indent=2)

    print()
    if rows:
        print(format_table(rows, labels))
    else:
        print("no measurements collected")
    if skips:
        print("\nskips:")
        for s in skips:
            print(f"  - {s}")
    print(f"\nresults: {args.out}")
    return 0 if (not skips or args.allow_skip) else 1


if __name__ == "__main__":
    sys.exit(main())
