#!/usr/bin/env python3
"""Router-decision diff for parity localization (issue #91).

Compares the ``router`` stage dumps of two runs of the same model, typically
the Metal runner against the CPU oracle:

    M1INFER_STAGE_DUMP=router,router_ids,router_weights \
    M1INFER_STAGE_DUMP_DIR=/tmp/dumps/metal \
        build/tests/verify_live_qwen4exp_forward <model> ids.txt metal.bin
    # ... same with no Q4EXP_METAL for the CPU oracle ...
    python3 scripts/router_diff.py --metal /tmp/dumps/metal --cpu /tmp/dumps/cpu

The qwen4exp runners dump one router row per token, tagged
``chunk1_pos<P>_L<L>`` (see STAGE_DIAGNOSTICS.md). For every (pos, layer) the
report has, in nats:

  metal_margin  k-th selected logit minus the first rejected logit, Metal
  cpu_margin    the same on the CPU oracle side
  max|dlogit|   largest per-expert logit difference between the two sides
  setdiff       experts selected on exactly one side

A selection differs only when the margin is smaller than the logit
difference; that is a near-tied router flipping on a rounding difference, not
a tie-break rule. ``top12`` is the top-1 minus top-2 margin, for scale.

Usage:
    python3 scripts/router_diff.py --metal M --cpu C [--top-k K]
                                  [--pos P] [--layer-min A] [--layer-max B]
                                  [--json]

Exit codes: 0 on a successful comparison, 1 on an unreadable/mismatched dump.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from layer_diff import DumpError, read_f32  # noqa: E402

import glob  # noqa: E402
import re  # noqa: E402

_TAG_RE = re.compile(r"^chunk(\d+)_pos(\d+)_L(\d+)$")


def discover_stage(directory, stage):
    """Map (chunk, pos, layer) -> path for one dump stage in a directory."""
    found = {}
    for path in sorted(glob.glob(os.path.join(directory, stage + "__*.f32"))):
        name = os.path.basename(path)
        tag = _TAG_RE.match(name[len(stage) + 2:-len(".f32")])
        if tag is not None:
            found[(int(tag.group(1)), int(tag.group(2)), int(tag.group(3)))] = path
    if not found:
        raise DumpError("no %s stage dumps in %s" % (stage, directory))
    return found


def top_k(logits, k):
    """Selected expert ids, descending logit, lower id first on a tie.

    Matches ``compute_router_topk`` (src/core/expert_streamed.cpp): the
    softmax is monotone, so selecting on logits is the same selection.
    """
    order = sorted(range(len(logits)), key=lambda i: (-logits[i], i))
    return order[:k]


def margin(logits, k):
    """k-th selected logit minus the first rejected logit, in nats."""
    ordered = sorted(logits, reverse=True)
    if k >= len(ordered):
        return float("inf")
    return ordered[k - 1] - ordered[k]


def compare_row(metal, cpu, k):
    """Diff one router row: margins, logit delta and the selected sets."""
    m_ids = top_k(metal, k)
    c_ids = top_k(cpu, k)
    m_sorted = sorted(metal, reverse=True)
    c_sorted = sorted(cpu, reverse=True)
    return {
        "metal_ids": m_ids,
        "cpu_ids": c_ids,
        "metal_margin": margin(metal, k),
        "cpu_margin": margin(cpu, k),
        "metal_top12": m_sorted[0] - m_sorted[1],
        "cpu_top12": c_sorted[0] - c_sorted[1],
        "max_abs_dlogit": max(abs(a - b) for a, b in zip(metal, cpu)),
        "only_metal": sorted(set(m_ids) - set(c_ids)),
        "only_cpu": sorted(set(c_ids) - set(m_ids)),
    }


def compare_dirs(metal_dir, cpu_dir, top_k=None, pos=None, layer_min=None,
                 layer_max=None):
    """Compare every matching (chunk, pos, layer) router row. Returns rows."""
    metal = discover_stage(metal_dir, "router")
    cpu = discover_stage(cpu_dir, "router")
    keys = sorted(set(metal) & set(cpu))
    if not keys:
        raise DumpError("the two directories share no router dump tags")
    if top_k is None:
        ids = discover_stage(metal_dir, "router_ids")
        top_k = len(read_f32(ids[keys[0]]))
    rows = []
    for key in keys:
        chunk, p, layer = key
        if pos is not None and p != pos:
            continue
        if layer_min is not None and layer < layer_min:
            continue
        if layer_max is not None and layer > layer_max:
            continue
        metal_logits = read_f32(metal[key])
        cpu_logits = read_f32(cpu[key])
        if len(metal_logits) != len(cpu_logits):
            raise DumpError("expert count differs at %s: %d vs %d"
                            % (key, len(metal_logits), len(cpu_logits)))
        row = {"chunk": chunk, "pos": p, "layer": layer}
        row.update(compare_row(metal_logits, cpu_logits, top_k))
        rows.append(row)
    return rows, top_k


def _print_table(rows, top_k):
    print("top_k=%d, compared %d router rows" % (top_k, len(rows)))
    print("\npos  layer  metal_margin  cpu_margin  metal_top12  cpu_top12"
          "   max|dlogit|  setdiff")
    for r in rows:
        n = len(set(r["only_metal"]) | set(r["only_cpu"]))
        print("p%-3d L%-4d %11.6f  %10.6f  %11.6f  %10.6f  %11.6f  %d"
              % (r["pos"], r["layer"], r["metal_margin"], r["cpu_margin"],
                 r["metal_top12"], r["cpu_top12"], r["max_abs_dlogit"], n))
    flips = [r for r in rows if r["only_metal"] or r["only_cpu"]]
    print("\n%d/%d rows select a different expert set" % (len(flips), len(rows)))
    for r in flips:
        print("  p%d L%d: metal-only %s, cpu-only %s "
              "(margin metal %.6f / cpu %.6f, max|dlogit| %.6f)"
              % (r["pos"], r["layer"], r["only_metal"], r["only_cpu"],
                 r["metal_margin"], r["cpu_margin"], r["max_abs_dlogit"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metal", required=True, help="Metal runner dump directory")
    ap.add_argument("--cpu", required=True, help="CPU oracle dump directory")
    ap.add_argument("--top-k", type=int, default=None,
                    help="experts selected (default: length of a router_ids dump)")
    ap.add_argument("--pos", type=int, default=None, help="only this token position")
    ap.add_argument("--layer-min", type=int, default=None)
    ap.add_argument("--layer-max", type=int, default=None)
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args(argv)
    try:
        rows, top_k = compare_dirs(args.metal, args.cpu, args.top_k, args.pos,
                                   args.layer_min, args.layer_max)
    except (DumpError, OSError) as exc:
        print("router_diff: %s" % exc, file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps({"top_k": top_k, "rows": rows}))
    else:
        _print_table(rows, top_k)
    return 0


if __name__ == "__main__":
    sys.exit(main())
