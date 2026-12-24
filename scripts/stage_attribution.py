#!/usr/bin/env python3
"""Aggregate M1INFER_STAGE_PROFILE output into per-model attribution families.

Usage:
    M1INFER_STAGE_PROFILE=1 m1infer bench --model M.gguf ... 2> run.log
    python3 scripts/stage_attribution.py run.log [more.log ...] [--json]

The stage profiler prints one line per recorded GPU stage (total ms, share of
the recorded time, lap count, average). Per-layer stage names are many and
model-specific, so this script folds them into comparable families:

    prefill.gdn / prefill.attn / decode.gdn / decode.attn   dense Qwen layers
    moe.layer.<part>                                        Expert-Streamed MoE
    {prefill,decode}.ssm.gpu / .attn.gpu / .io_wait ...     qwen4exp runners
    {prefill,decode}.io_wait / .encode / .router / .ple
    embed, output_head

It also reads the trailing ``model=... prefill_ms=... decode_ms=...`` summary
line when present. Shares are of the profile total, i.e. of the time the
profiler recorded, which is not always the full wall time: stages that are not
instrumented (for example the dense Gemma runner's prefill) are simply absent.
"""
import argparse
import json
import os
import re
import sys

STAGE_RE = re.compile(
    r"\[stage\] (\S+)\s+([0-9.]+) ms\s+([0-9.]+)%\s+n=(\d+)\s+avg=([0-9.]+) ms")
TOTAL_RE = re.compile(r"\[stage\] profile \(total ([0-9.]+) ms\)")
SUMMARY_RE = re.compile(
    r"^model=(\S+) .*?prompt_n=(\d+) predicted_n=(\d+) prefill_ms=([0-9.]+) "
    r"prompt_per_second=([0-9.]+) decode_ms=([0-9.]+) "
    r"predicted_per_second=([0-9.]+)(.*)$")
HIT_RATE_RE = re.compile(r"expert_cache_hit_rate=([0-9.]+)")


def _p(phase, name):
    """Join a phase prefix and a family name, e.g. ('decode', 'io_wait')."""
    return f"{phase}.{name}" if phase else name


def family(stage):
    """Fold a per-layer stage name into a comparable attribution family."""
    s = stage
    phase = ""
    for prefix in ("prefill.", "decode."):
        if s.startswith(prefix):
            phase, s = prefix[:-1], s[len(prefix):]
            break
    if s.startswith("ssm."):
        kind = s[len("ssm."):]
        if kind == "io_wait":
            return _p(phase, "io_wait")
        if kind in ("attn_gpu", "moe_gpu"):
            return _p(phase, "ssm.gpu")
        return _p(phase, "encode")
    if s.startswith("attn."):
        return _p(phase, "attn.gpu") if "gpu" in s else _p(phase, "encode")
    if s.startswith("moe."):
        if s == "moe.io_wait":
            return _p(phase, "io_wait")
        if s.startswith("moe.router"):
            return _p(phase, "router")
        if s.startswith("moe.L"):
            return "moe.layer." + s.split(".")[-1]
        return s
    if s.startswith("ple"):
        return _p(phase, "ple")
    if s.startswith("embed"):
        return "embed"
    if s.startswith("output_head") or s.startswith("lm_head"):
        return "output_head"
    if s.startswith("L") and "." in s:
        suffix = s.split(".")[-1]
        if suffix in ("attn", "gdn"):
            return _p(phase, suffix)
        # Gemma slides a window on some layers; keep the raw name's distinction
        # in the log but fold both attention variants into one family.
        if suffix == "attn_swa":
            return _p(phase, "attn")
    if s.startswith("mtp.verify.L"):
        return "mtp.verify.attn" if "attn" in s.split(".")[-1] else "mtp.verify.other"
    if s == "gpu":
        return _p(phase, "gpu")
    return _p(phase, "other") if phase else s


def parse_log(path):
    """Return (families, total_ms, summary) for one profiler log."""
    families = {}
    total_ms = None
    summary = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = STAGE_RE.search(line)
            if m:
                stage, ms, _pct, n, avg = m.groups()
                fam = family(stage)
                agg = families.setdefault(fam, {"total_ms": 0.0, "n": 0})
                agg["total_ms"] += float(ms)
                agg["n"] += int(n)
                continue
            m = TOTAL_RE.search(line)
            if m:
                total_ms = float(m.group(1))
                continue
            m = SUMMARY_RE.search(line.strip())
            if m:
                model, pn, dn, pms, pps, dms, dps, extra = m.groups()
                hits = HIT_RATE_RE.search(extra)
                summary = {
                    "model": model,
                    "prompt_n": int(pn),
                    "predicted_n": int(dn),
                    "prefill_ms": float(pms),
                    "prompt_tps": float(pps),
                    "decode_ms": float(dms),
                    "decode_tps": float(dps),
                }
                if hits:
                    summary["expert_cache_hit_rate"] = float(hits.group(1))
    return families, total_ms, summary


def build_report(path):
    families, total_ms, summary = parse_log(path)
    rows = []
    for fam, agg in sorted(families.items(), key=lambda kv: -kv[1]["total_ms"]):
        rows.append({
            "family": fam,
            "total_ms": round(agg["total_ms"], 1),
            "share_pct": round(100.0 * agg["total_ms"] / total_ms, 1)
            if total_ms else None,
            "n": agg["n"],
        })
    return {
        "name": os.path.basename(path).removesuffix(".log"),
        "profile_total_ms": total_ms,
        "summary": summary,
        "families": rows,
    }


def render_markdown(report):
    out = [f"\n### {report['name']}\n"]
    s = report["summary"]
    if s:
        out.append(f"- Prompt tokens: **{s['prompt_n']}**, generated: "
                   f"**{s['predicted_n']}**")
        out.append(f"- Cold Prefill: **{s['prefill_ms']:.0f} ms** "
                   f"({s['prompt_tps']:.1f} tok/s)")
        out.append(f"- Decode: **{s['decode_ms']:.0f} ms** "
                   f"({s['decode_tps']:.2f} tok/s)")
        if "expert_cache_hit_rate" in s:
            out.append("- Expert Cache hit rate: "
                       f"**{s['expert_cache_hit_rate'] * 100:.1f}%**")
    if report["profile_total_ms"]:
        out.append(f"- Profile total: **{report['profile_total_ms']:.1f} ms**")
    out.append("")
    out.append("| family | total ms | share of profile | n |")
    out.append("| --- | ---: | ---: | ---: |")
    for r in report["families"]:
        share = "-" if r["share_pct"] is None else f"{r['share_pct']:.1f}%"
        out.append(f"| {r['family']} | {r['total_ms']:.1f} | {share} | {r['n']} |")
    return "\n".join(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("logs", nargs="+", help="profiler log files (stderr capture)")
    p.add_argument("--json", action="store_true", help="emit JSON instead of markdown")
    args = p.parse_args(argv)
    reports = [build_report(path) for path in args.logs]
    if args.json:
        json.dump(reports, sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        for report in reports:
            print(render_markdown(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
