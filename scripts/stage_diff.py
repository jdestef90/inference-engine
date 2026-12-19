#!/usr/bin/env python3
"""Diff two raw float32 stage dumps written by M1INFER_STAGE_DUMP.

Usage:
    python3 scripts/stage_diff.py A.f32 B.f32 [--top N] [--json]

Prints vector length, cosine similarity, max/mean absolute difference, RMS
difference and the worst offending indices with their values on both sides.
Exit code 0 on a successful comparison, 1 if a file cannot be read.
"""
import argparse
import json
import math
import struct
import sys


def read_f32(path):
    """Read a headerless little-endian float32 file into a list of floats."""
    with open(path, "rb") as f:
        raw = f.read()
    n = len(raw) // 4
    return list(struct.unpack("<%df" % n, raw[: n * 4]))


def _cosine(a, b):
    dot = na = nb = 0.0
    for x, y in zip(a, b):
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))


def diff_stats(a, b, top=8):
    """Compare two float vectors over their common prefix."""
    n = min(len(a), len(b))
    diffs = [abs(a[i] - b[i]) for i in range(n)]
    finite = [d for d in diffs if math.isfinite(d)]
    max_abs = max(finite) if finite else float("nan")
    mean_abs = (sum(finite) / len(finite)) if finite else float("nan")
    rms = math.sqrt(sum(d * d for d in finite) / len(finite)) if finite else float("nan")
    order = sorted(range(n), key=lambda i: (-diffs[i] if math.isfinite(diffs[i]) else 0.0, i))
    worst = [(i, a[i], b[i], diffs[i]) for i in order[: max(0, top)]]
    return {
        "count": n,
        "len_a": len(a),
        "len_b": len(b),
        "cosine": _cosine(a, b),
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "rms": rms,
        "worst": worst,
    }


def _print_report(path_a, path_b, st, top):
    print(f"stage_diff: {path_a} vs {path_b}")
    if st["len_a"] != st["len_b"]:
        print(f"  WARNING length mismatch: {st['len_a']} vs {st['len_b']} "
              f"(comparing {st['count']})")
    print(f"  count={st['count']}")
    print(f"  cosine={st['cosine']:.8f}")
    print(f"  max_abs={st['max_abs']:.8g}")
    print(f"  mean_abs={st['mean_abs']:.8g}")
    print(f"  rms={st['rms']:.8g}")
    if top:
        print("  worst:")
        for i, av, bv, d in st["worst"]:
            print(f"    [{i}] a={av:.8g} b={bv:.8g} |d|={d:.8g}")


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Diff two raw float32 stage dumps (see M1INFER_STAGE_DUMP).")
    p.add_argument("a", help="reference dump (.f32)")
    p.add_argument("b", help="candidate dump (.f32)")
    p.add_argument("--top", type=int, default=8, help="worst-index entries to show (0 = none)")
    p.add_argument("--json", action="store_true", help="emit the stats as JSON")
    args = p.parse_args(argv)
    try:
        a = read_f32(args.a)
        b = read_f32(args.b)
    except OSError as e:
        print(f"stage_diff: {e}", file=sys.stderr)
        return 1
    st = diff_stats(a, b, top=args.top)
    if args.json:
        print(json.dumps(st))
    else:
        _print_report(args.a, args.b, st, args.top)
    return 0


if __name__ == "__main__":
    sys.exit(main())
