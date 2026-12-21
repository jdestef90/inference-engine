#!/usr/bin/env python3
"""MoE oracle sanitation and attribution (issue #111, part of spec #107).

The parity gate compares m1infer against a llama-server oracle whose MoE
experts run on the CPU (``--n-cpu-moe 999``). That is a different arithmetic
path from m1infer's GPU gather-GEMM, so a MoE residual cannot be blamed on
the engine until the oracle paths are separated.

This script has two halves:

``plan``
    Print the exact, reproducible commands that produce one artifact per
    arithmetic path for a given model: the CPU-MoE oracle, a GPU-MoE oracle
    (when the model is small enough to keep experts on GPU), and m1infer's
    Metal path plus its CPU tracer where one exists (qwen4exp only).

``compare``
    Read those artifacts and classify the residual. Given full-vocabulary
    next-token distributions for each path it reports pairwise cosine /
    top-1 / coverage and a verdict: ``pass``, ``engine-bug``,
    ``oracle-artifact``, ``oracle-ambiguous`` or ``insufficient-evidence``.
    Optional per-layer reports from ``scripts/layer_diff.py`` name the first
    diverging layer.

``plan`` and ``compare`` never load a model. Running the printed commands is
the real-model validation phase; this script deliberately does not execute
them.

Usage:
    python3 scripts/moe_oracle_attribution.py plan \
        --arch qwen35moe --model M.gguf --m1infer build/src/cli/m1infer \
        [--oracle llama-server] [--outdir /tmp/moe-attr] [--prompt "..."] \
        [--gpu-moe-ok] [--json]

    python3 scripts/moe_oracle_attribution.py compare --dir /tmp/moe-attr
    python3 scripts/moe_oracle_attribution.py compare \
        --vector oracle-cpu-moe=/tmp/moe-attr/oracle-cpu-moe.first.json \
        --vector m1-metal=/tmp/moe-attr/m1-metal.logits.f32 \
        [--tokens NAME=PATH] [--layer NAME=PATH] [--json]

Artifact layout written by the plan (OUTDIR):
    <path>.first.json    llama-server /completions, n_predict=1, n_probs=VOCAB
    <path>.tokens.json   llama-server /completions, n_predict=32, n_probs=5
    m1-metal.logits.f32  m1infer bench --dump-logits (first-token logits)
    m1-metal.log          m1infer bench stdout/stderr (generated_token_ids)
    m1-cpu-tracer.*      same for qwen4exp's CPU tracer (--cpu-oracle)
    <path>.layer.json    scripts/layer_diff.py --json per-layer evidence
"""
import argparse
import json
import math
import os
import re
import shlex
import struct
import sys

# The arithmetic paths this harness can compare. Names double as artifact
# stems: <path>.first.json, <path>.logits.f32, ...
ORACLE_CPU = "oracle-cpu-moe"   # llama-server --n-cpu-moe 999
ORACLE_GPU = "oracle-gpu-moe"   # llama-server, experts on the Metal backend
M1_METAL = "m1-metal"           # m1infer GPU gather-GEMM
M1_TRACER = "m1-cpu-tracer"     # m1infer CPU tracer (qwen4exp only)

# Defaults are the existing parity gate (0.999 for Q8_0 KV) plus a stricter
# same-codebase oracle-agreement bar. Nothing here changes a release gate:
# these only decide how a residual is *attributed*.
ENGINE_GATE = 0.999
ORACLE_AGREEMENT = 0.9999
ATTRIBUTION_MARGIN = 0.002

_TOKEN_IDS_RE = re.compile(r"generated_token_ids=\[([^\]]*)\]")


class AttributionError(Exception):
    """An artifact or argument does not describe a usable comparison."""


# ---------------------------------------------------------------------------
# Vector I/O
# ---------------------------------------------------------------------------
def read_f32(path):
    """Read a headerless little-endian float32 file (trailing bytes ignored)."""
    with open(path, "rb") as f:
        raw = f.read()
    vals = struct.unpack("<%df" % (len(raw) // 4), raw[: (len(raw) // 4) * 4])
    return [float(v) for v in vals]


def load_vector(path):
    """Read a float vector from a .f32 dump or a JSON list/logprobs object."""
    if path.lower().endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, list):
            return [float(v) for v in obj]
        if isinstance(obj, dict):
            for key in ("logprobs", "logits", "values"):
                if key in obj:
                    return [float(v) for v in obj[key]]
        raise AttributionError("JSON vector %s has no logprobs/logits list" % path)
    return read_f32(path)


def oracle_logprob_map(completion_obj):
    """First completion position's full-vocab logprobs as {token_id: logprob}.

    Only the first position is used because m1infer's ``--dump-logits`` writes
    the first-token logits. Unlike the bench suite's dense zero-filled vector,
    this keeps the set of returned ids so comparisons can be restricted to
    covered tokens instead of treating a missing id as probability 1.
    """
    probs = (completion_obj or {}).get("completion_probabilities") or []
    if not probs or not isinstance(probs[0], dict):
        return {}
    out = {}
    for entry in probs[0].get("top_logprobs") or []:
        try:
            out[int(entry["id"])] = float(entry["logprob"])
        except (KeyError, TypeError, ValueError):
            continue
    return out


def oracle_token_ids(completion_obj):
    """Greedy token ids from a llama-server completion response."""
    probs = (completion_obj or {}).get("completion_probabilities") or []
    return [int(p["id"]) for p in probs if isinstance(p, dict) and "id" in p]


def parse_generated_token_ids(text):
    """Extract ``generated_token_ids=[...]`` from ``m1infer bench`` output."""
    m = _TOKEN_IDS_RE.search(text or "")
    if not m:
        return []
    body = m.group(1).strip()
    if not body:
        return []
    try:
        return [int(part) for part in body.split(",") if part.strip()]
    except ValueError:
        return []


# ---------------------------------------------------------------------------
# Math and comparison
# ---------------------------------------------------------------------------
def logsumexp(vec):
    m = max(vec)
    return m + math.log(sum(math.exp(v - m) for v in vec))


def normalize_logits(logits):
    """Raw logits -> log-probabilities (shift invariant before cosine)."""
    if not logits:
        return []
    shift = logsumexp(logits)
    return [float(v) - shift for v in logits]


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
    """Index of the largest value; ties break toward the smaller index."""
    if isinstance(vec, dict):
        best = None
        for key in sorted(vec, key=lambda k: int(k)):
            if best is None or vec[key] > vec[best]:
                best = key
        return int(best) if best is not None else None
    if not vec:
        return None
    best = 0
    for i, v in enumerate(vec):
        if v > vec[best]:
            best = i
    return best


def top1_margin(top_logprobs):
    """Best-minus-second logprob (nats), or None when unavailable."""
    if not top_logprobs or len(top_logprobs) < 2:
        return None
    try:
        return float(top_logprobs[0]["logprob"]) - float(top_logprobs[1]["logprob"])
    except (KeyError, TypeError, ValueError):
        return None


def _as_map(vec):
    if isinstance(vec, dict):
        out = {}
        for k, v in vec.items():
            try:
                out[int(k)] = float(v)
            except (TypeError, ValueError):
                continue
        return out
    return {i: float(v) for i, v in enumerate(vec)}


def compare_vectors(a, b):
    """Compare two vectors over their common token ids.

    Either side may be a dense sequence or a {token_id: value} mapping. The
    intersection keeps a partial oracle dump from being scored against
    zero-filled missing tokens; ``coverage_*`` says how much of each side
    participated.
    """
    ma, mb = _as_map(a), _as_map(b)
    keys = sorted(set(ma) & set(mb))
    top1_a, top1_b = argmax(ma), argmax(mb)
    if not keys:
        return {"count": 0, "cosine": 0.0, "top1_a": top1_a, "top1_b": top1_b,
                "top1_agree": top1_a == top1_b, "max_abs": 0.0, "mean_abs": 0.0,
                "rms": 0.0, "coverage_a": 0.0, "coverage_b": 0.0}
    xs = [ma[k] for k in keys]
    ys = [mb[k] for k in keys]
    diffs = [x - y for x, y in zip(xs, ys)]
    return {
        "count": len(keys),
        "cosine": cosine(xs, ys),
        "top1_a": top1_a,
        "top1_b": top1_b,
        "top1_agree": top1_a == top1_b,
        "max_abs": max(abs(d) for d in diffs),
        "mean_abs": sum(abs(d) for d in diffs) / len(diffs),
        "rms": math.sqrt(sum(d * d for d in diffs) / len(diffs)),
        "coverage_a": len(keys) / len(ma) if ma else 0.0,
        "coverage_b": len(keys) / len(mb) if mb else 0.0,
    }


def pairwise(vectors):
    """All unordered pairs of named vectors, in sorted name order."""
    names = sorted(vectors)
    out = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            row = compare_vectors(vectors[a], vectors[b])
            row.update({"a": a, "b": b})
            out.append(row)
    return out


def _pair_metric(pairs, a, b):
    for row in pairs:
        if {row["a"], row["b"]} == {a, b}:
            return row
    return None


def _token_pairs(tokens):
    names = sorted(tokens)
    out = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ta, tb = tokens[a], tokens[b]
            n = min(len(ta), len(tb))
            match = sum(1 for j in range(n) if ta[j] == tb[j])
            first = next((j for j in range(n) if ta[j] != tb[j]), None)
            out.append({"a": a, "b": b, "match": match, "n": n,
                        "first_divergence": first})
    return out


def classify(vectors, tokens=None, layers=None, engine_gate=ENGINE_GATE,
             oracle_agreement=ORACLE_AGREEMENT, margin=ATTRIBUTION_MARGIN):
    """Attribute a MoE residual to an oracle path or to the engine.

    ``vectors`` maps path name -> dense vector or {token_id: logprob}. Both
    oracle paths and at least one m1infer path are required. The verdict is a
    statement about the *first-token* distribution; ``layers`` (parsed from
    ``layer_diff.py --json``) localizes an engine verdict to the first
    diverging layer.
    """
    names = set(vectors)
    pairs = pairwise(vectors)
    token_rows = _token_pairs(tokens or {})
    result = {
        "verdict": None,
        "reason": "",
        "chosen_m1": None,
        "outlier_oracle": None,
        "stage_hint": None,
        "engine_gate": engine_gate,
        "oracle_agreement": oracle_agreement,
        "margin": margin,
        "pairs": pairs,
        "token_pairs": token_rows,
        "layers": layers or {},
        "pending": [],
    }

    def finish(verdict, reason):
        result["verdict"] = verdict
        result["reason"] = reason
        return result

    def stage_hint(default):
        for name in sorted(layers or {}):
            info = layers[name] or {}
            layer = info.get("first_diverging")
            if layer is not None:
                return "layer L%d" % layer
        return default

    missing = [p for p in (ORACLE_CPU, ORACLE_GPU) if p not in names]
    if missing:
        return finish("insufficient-evidence",
                      "need both oracle paths; missing " + ", ".join(missing))
    chosen = M1_METAL if M1_METAL in names else (M1_TRACER if M1_TRACER in names else None)
    if chosen is None:
        return finish("insufficient-evidence",
                      "need an m1infer path (%s or %s)" % (M1_METAL, M1_TRACER))
    result["chosen_m1"] = chosen

    oc = _pair_metric(pairs, ORACLE_CPU, ORACLE_GPU)["cosine"]
    mc = _pair_metric(pairs, chosen, ORACLE_CPU)["cosine"]
    mg = _pair_metric(pairs, chosen, ORACLE_GPU)["cosine"]
    best = max(mc, mg)
    worst = min(mc, mg)

    if worst >= engine_gate:
        return finish("pass",
                      "m1 matches both oracle paths (cpu=%.6f gpu=%.6f >= %.4f)"
                      % (mc, mg, engine_gate))
    if oc >= oracle_agreement and best < engine_gate:
        result["stage_hint"] = stage_hint("unlocalized (run scripts/layer_diff.py)")
        return finish("engine-bug",
                      "oracle paths agree (%.6f) but m1 matches neither "
                      "(cpu=%.6f gpu=%.6f < %.4f)" % (oc, mc, mg, engine_gate))
    if oc < oracle_agreement and best >= engine_gate and worst < engine_gate - margin:
        outlier = ORACLE_CPU if mc < mg else ORACLE_GPU
        result["outlier_oracle"] = outlier
        result["stage_hint"] = "oracle path %s" % outlier
        return finish("oracle-artifact",
                      "oracle paths disagree (%.6f); m1 matches %s (%.6f) and "
                      "misses %s (%.6f) by more than %.3f"
                      % (oc, ORACLE_GPU if outlier == ORACLE_CPU else ORACLE_CPU,
                         best, outlier, worst, margin))
    if oc < oracle_agreement and best < engine_gate and oc > best + margin:
        result["stage_hint"] = stage_hint("unlocalized (run scripts/layer_diff.py)")
        return finish("engine-bug",
                      "two oracle paths agree with each other (%.6f) better than "
                      "either agrees with m1 (best %.6f)" % (oc, best))
    if best >= engine_gate:
        return finish("pass",
                      "m1 matches one oracle path at the gate (%.6f); the other "
                      "path (%.6f) is within the disagreement margin" % (best, worst))
    return finish("oracle-ambiguous",
                  "oracle paths disagree (%.6f) and m1 is not clearly closer to "
                  "either (cpu=%.6f gpu=%.6f); cannot attribute the residual"
                  % (oc, mc, mg))


# ---------------------------------------------------------------------------
# Plan (exact commands, never executed here)
# ---------------------------------------------------------------------------
def _oracle_request(port, prompt, out, n_predict, n_probs):
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0,
        "top_k": 1,
        "top_p": 1.0,
        "ignore_eos": True,
        "cache_prompt": True,
        "logprobs": True,
        "n_probs": n_probs,
    }
    body = json.dumps(payload)
    return ("curl -s http://127.0.0.1:%s/completions "
            "-H 'Content-Type: application/json' -d '%s' > %s" % (port, body, out))


def _m1_bench_command(m1infer, model, prompt, outdir, path, max_tokens,
                      extra=()):
    cmd = [m1infer, "bench", "--model", model, "--prompt", prompt,
           "--temperature", "0", "--max-tokens", str(max_tokens),
           "--dump-logits", os.path.join(outdir, path + ".logits.f32")]
    cmd += list(extra)
    return shlex.join(cmd) + " > %s 2>&1" % os.path.join(outdir, path + ".log")


def build_plan(arch, model, m1infer, oracle, prompt, outdir, gpu_moe_ok=False,
               vocab="<VOCAB>", ctx=8192, max_tokens=32):
    """Return the ordered list of path plans with exact commands.

    Each entry: {path, available, reason, commands}. ``gpu_moe_ok`` is the
    operator's assertion that the model is small enough for experts to stay
    on the GPU; without it the GPU oracle is planned but marked unavailable
    rather than silently attempted on a 16 GiB machine.
    """
    port = "<PORT>"
    plan = []

    def oracle_step(path, extra):
        commands = []
        if oracle:
            server = [oracle, "-m", model, "--port", port, "-c", str(ctx),
                      "-ngl", "99"] + extra + ["-ctk", "q8_0", "-ctv", "q8_0"]
            commands.append(shlex.join(server).replace("'<PORT>'", port))
            commands.append(_oracle_request(
                port, prompt, os.path.join(outdir, path + ".first.json"),
                1, vocab))
            commands.append(_oracle_request(
                port, prompt, os.path.join(outdir, path + ".tokens.json"),
                max_tokens, 5))
        plan.append({"path": path, "available": bool(oracle),
                     "reason": "" if oracle else "no llama-server binary",
                     "commands": commands})

    oracle_step(ORACLE_CPU, ["--n-cpu-moe", "999"])
    oracle_step(ORACLE_GPU, [])
    if not gpu_moe_ok:
        plan[-1]["available"] = False
        plan[-1]["reason"] = ("needs a model small enough to keep experts on GPU; "
                              "pass --gpu-moe-ok once one is chosen (16 GiB host)")

    plan.append({
        "path": M1_METAL,
        "available": bool(m1infer),
        "reason": "" if m1infer else "no m1infer binary",
        "commands": [_m1_bench_command(m1infer or "m1infer", model, prompt,
                                       outdir, M1_METAL, max_tokens)],
    })

    tracer_ok = bool(m1infer) and arch == "qwen4exp"
    if arch == "qwen4exp":
        tracer_reason = "" if m1infer else "no m1infer binary"
    else:
        tracer_reason = ("no CPU tracer in m1infer for %s (only qwen4exp has "
                         "one: bench --cpu-oracle)" % arch)
    plan.append({
        "path": M1_TRACER,
        "available": tracer_ok,
        "reason": tracer_reason,
        "commands": ([_m1_bench_command(m1infer, model, prompt, outdir,
                                        M1_TRACER, max_tokens,
                                        extra=["--cpu-oracle"])]
                     if tracer_ok else []),
    })
    return plan


def format_plan(plan):
    lines = ["MoE oracle attribution plan"]
    for step in plan:
        status = "AVAILABLE" if step["available"] else "UNAVAILABLE: " + step["reason"]
        lines.append("  %-16s %s" % (step["path"], status))
        for cmd in step["commands"]:
            lines.append("      " + cmd)
    lines.append("PENDING: real-model runs are not executed by this script; "
                 "run the commands above on a quiet host, then `compare --dir`.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Artifact discovery and report
# ---------------------------------------------------------------------------
def _load_named_artifact(path):
    """Return (vector_or_None, token_ids) for a saved artifact."""
    if path.lower().endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, dict) and "completion_probabilities" in obj:
            return oracle_logprob_map(obj), oracle_token_ids(obj)
        if isinstance(obj, list):
            return [float(v) for v in obj], []
        if isinstance(obj, dict) and "logprobs" in obj:
            return [float(v) for v in obj["logprobs"]], []
        raise AttributionError("unrecognised JSON artifact %s" % path)
    return read_f32(path), []


def discover_artifacts(directory):
    """Read the plan's artifact layout from a directory."""
    vectors, tokens, layers = {}, {}, {}
    if not os.path.isdir(directory):
        raise AttributionError("not a directory: %s" % directory)
    for name in sorted(os.listdir(directory)):
        path = os.path.join(directory, name)
        stem, dot, ext = name.partition(".")
        if not dot:
            continue
        if name.endswith(".first.json"):
            vec, _ = _load_named_artifact(path)
            if vec is not None:
                vectors[stem] = vec
        elif name.endswith(".tokens.json"):
            _, toks = _load_named_artifact(path)
            tokens[stem] = toks
        elif name.endswith(".logits.f32"):
            vectors[stem] = read_f32(path)
        elif name.endswith(".log"):
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                toks = parse_generated_token_ids(f.read())
            if toks:
                tokens[stem] = toks
        elif name.endswith(".layer.json"):
            with open(path, "r", encoding="utf-8") as f:
                obj = json.load(f)
            layers[stem] = {
                "first_diverging": obj.get("first_diverging"),
                "peak_incremental": obj.get("peak_incremental"),
            }
    return vectors, tokens, layers


def _parse_named(spec):
    if "=" not in spec:
        raise AttributionError("expected NAME=PATH, got %r" % spec)
    name, path = spec.split("=", 1)
    if not name or not path:
        raise AttributionError("expected NAME=PATH, got %r" % spec)
    return name, path


def format_report(report):
    lines = ["moe_oracle_attribution: verdict=%s" % report["verdict"]]
    lines.append("  %s" % report["reason"])
    lines.append("  paths:")
    for row in report["pairs"]:
        lines.append(
            "    %-16s vs %-16s cos=%.6f top1=%s/%s%s"
            % (row["a"], row["b"], row["cosine"], row["top1_a"], row["top1_b"],
               "" if row["top1_agree"] else " (top1 differs)"))
    for row in report.get("token_pairs") or []:
        lines.append("    tokens %-16s vs %-16s %d/%d%s"
                     % (row["a"], row["b"], row["match"], row["n"],
                        "" if row["first_divergence"] is None
                        else " first divergence at %d" % row["first_divergence"]))
    if report.get("stage_hint"):
        lines.append("  stage hint: %s" % report["stage_hint"])
    if report.get("pending"):
        lines.append("  pending: " + "; ".join(report["pending"]))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _cmd_plan(args):
    plan = build_plan(arch=args.arch, model=args.model, m1infer=args.m1infer,
                      oracle=args.oracle, prompt=args.prompt, outdir=args.outdir,
                      gpu_moe_ok=args.gpu_moe_ok,
                      vocab=args.vocab if args.vocab is not None else "<VOCAB>",
                      ctx=args.ctx, max_tokens=args.max_tokens)
    if args.json:
        print(json.dumps(plan, indent=2))
    else:
        print(format_plan(plan))
    return 0


def _cmd_compare(args):
    vectors, tokens, layers = {}, {}, {}
    try:
        if args.dir:
            dvec, dtok, dlay = discover_artifacts(args.dir)
            vectors.update(dvec)
            tokens.update(dtok)
            layers.update(dlay)
        for spec in args.vector or []:
            name, path = _parse_named(spec)
            vec, _ = _load_named_artifact(path)
            if vec is not None:
                vectors[name] = vec
        for spec in args.tokens or []:
            name, path = _parse_named(spec)
            if path.lower().endswith(".json"):
                _, toks = _load_named_artifact(path)
            else:
                with open(path, "r", encoding="utf-8", errors="replace") as f:
                    text = f.read()
                toks = parse_generated_token_ids(text)
                if not toks:
                    toks = [int(p) for p in re.findall(r"-?\d+", text)]
            tokens[name] = toks
        for spec in args.layer or []:
            name, path = _parse_named(spec)
            with open(path, "r", encoding="utf-8") as f:
                obj = json.load(f)
            layers[name] = {"first_diverging": obj.get("first_diverging"),
                            "peak_incremental": obj.get("peak_incremental")}
    except (AttributionError, OSError, ValueError) as e:
        print("moe_oracle_attribution: %s" % e, file=sys.stderr)
        return 2
    if not vectors:
        print("moe_oracle_attribution: no vectors to compare", file=sys.stderr)
        return 2
    report = classify(vectors, tokens=tokens, layers=layers,
                      engine_gate=args.engine_gate,
                      oracle_agreement=args.oracle_agreement)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_report(report))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="MoE oracle sanitation and attribution (#111)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("plan", help="print exact commands per arithmetic path")
    p.add_argument("--arch", required=True,
                   help="model architecture, e.g. qwen35moe, gemma4, qwen4exp")
    p.add_argument("--model", required=True)
    p.add_argument("--m1infer", default="m1infer")
    p.add_argument("--oracle", default="llama-server")
    p.add_argument("--prompt", default="Count from one to one hundred, "
                                      "separating each number with a comma: 1, 2, 3,")
    p.add_argument("--outdir", default="/tmp/moe-oracle-attribution")
    p.add_argument("--gpu-moe-ok", action="store_true",
                   help="the model is small enough to keep experts on GPU")
    p.add_argument("--vocab", type=int, default=None,
                   help="vocabulary size for n_probs (default: placeholder)")
    p.add_argument("--ctx", type=int, default=8192)
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_plan)

    c = sub.add_parser("compare", help="classify saved artifacts")
    c.add_argument("--dir", help="directory written by the plan commands")
    c.add_argument("--vector", action="append", metavar="NAME=PATH")
    c.add_argument("--tokens", action="append", metavar="NAME=PATH")
    c.add_argument("--layer", action="append", metavar="NAME=PATH",
                   help="layer_diff.py --json output")
    c.add_argument("--engine-gate", type=float, default=ENGINE_GATE)
    c.add_argument("--oracle-agreement", type=float, default=ORACLE_AGREEMENT)
    c.add_argument("--json", action="store_true")
    c.set_defaults(func=_cmd_compare)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
