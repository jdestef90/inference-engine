#!/usr/bin/env python3
"""Per-layer oracle diff for parity localization (issue #109).

Aligns llama.cpp's per-layer input embeddings with m1infer's ``hidden`` stage
dumps (``M1INFER_STAGE_DUMP=hidden`` + ``M1INFER_STAGE_DUMP_DIR``) and reports,
per layer, the accumulated cosine and the incremental (per-layer) error, then
names the first layer whose incremental error crosses a threshold.

Usage:
    python3 scripts/layer_diff.py --oracle ORACLE_DIR --m1 DUMP_DIR
                                 [--oracle-offset 1] [--chunk N] [--pos P]
                                 [--threshold 0.01] [--json]
                                 [--fail-on-divergence]

Oracle dump format: a directory of headerless little-endian f32 files named
``layer_<L>.f32`` (zero padding allowed), one per layer input. ``layer_0`` is
the embedding input to layer 0 and ``layer_L`` is the input to transformer
layer L. m1infer's ``hidden`` dump for layer L is the activation *after* layer
L, so by default oracle layer L+1 is compared with m1 layer L
(``--oracle-offset 1``); use ``--oracle-offset 0`` for an oracle dump of layer
outputs. Files may instead be supplied with repeated ``--oracle-layer L=PATH``.
An oracle directory of m1infer-style ``hidden__<tag>.f32`` stage dumps is also
accepted (e.g. from the CPU tracer); those are layer outputs, so the offset
defaults to 0.

Both sides are compared as flat vectors over their common prefix; dumps are
row-major [tokens, d_model] but the metrics are element-wise, so no shape
metadata is needed.

Definitions (m = m1infer state after layer L, o = aligned oracle layer input):
  accum_cos  cosine(m, o)                      -- total accumulated agreement
  accum_rel  ||m - o|| / ||o||                 -- total accumulated error
  incr_cos   cosine(m_L - m_{L-1}, o_L - o_{L-1})
  incr_rel   ||(m_L - m_{L-1}) - (o_L - o_{L-1})|| / ||o_L - o_{L-1}||
The incremental columns isolate the error a layer itself introduces: a layer
that merely propagates an upstream error has incr_rel near zero, while the
layer that first computes something different spikes. The first layer with
incr_rel above ``--threshold`` is the first diverging layer.

Exit codes: 0 on a successful comparison, 1 on an unreadable/invalid dump,
2 when ``--fail-on-divergence`` is set and a layer crossed the threshold.
"""
import argparse
import array
import glob
import json
import math
import os
import re
import sys

_TAG_RE = re.compile(r"^chunk(\d+)_pos(\d+)_L(\d+)$")
_ORACLE_RE = re.compile(r"^layer[_-]?(\d+)\.f32$", re.IGNORECASE)


class DumpError(Exception):
    """A dump directory or argument does not describe a usable comparison."""


def read_f32(path):
    """Read a headerless little-endian float32 file into an array('f')."""
    with open(path, "rb") as f:
        raw = f.read()
    vals = array.array("f")
    vals.frombytes(raw[: (len(raw) // 4) * 4])
    if sys.byteorder != "little":
        vals.byteswap()
    return vals


def parse_stage_tag(tag):
    """Parse ``chunk<N>_pos<P>_L<L>`` into a dict, or None."""
    m = _TAG_RE.match(tag or "")
    if not m:
        return None
    return {"chunk": int(m.group(1)), "pos": int(m.group(2)),
            "layer": int(m.group(3))}


def parse_manifest(path):
    """Parse StageProfiler's manifest.txt into dicts (empty when absent)."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except OSError:
        return []
    rows = []
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        row = {"path": parts[0]}
        for field in parts[1:]:
            if "=" not in field:
                continue
            key, value = field.split("=", 1)
            if key == "count" and value.isdigit():
                row[key] = int(value)
            else:
                row[key] = value
        rows.append(row)
    return rows


def _resolve(directory, raw):
    """Resolve a manifest path that may be absolute, cwd-relative or stale."""
    if os.path.isabs(raw):
        return raw if os.path.exists(raw) else None
    for cand in (raw, os.path.join(directory, raw),
                 os.path.join(directory, os.path.basename(raw))):
        if os.path.exists(cand):
            return cand
    return None


def discover_m1_dumps(directory, chunk=None, pos=None):
    """Map layer -> hidden dump path for one (chunk, pos) from a dump dir."""
    found = {}  # (chunk, pos, layer) -> path
    manifest = os.path.join(directory, "manifest.txt")
    for row in parse_manifest(manifest):
        if row.get("stage") != "hidden":
            continue
        tag = parse_stage_tag(row.get("tag"))
        if tag is None:
            continue
        path = _resolve(directory, row["path"])
        if path is None:
            continue
        found[(tag["chunk"], tag["pos"], tag["layer"])] = path
    for path in sorted(glob.glob(os.path.join(directory, "hidden__*.f32"))):
        name = os.path.basename(path)
        tag = parse_stage_tag(name[len("hidden__"):-len(".f32")])
        if tag is None:
            continue
        found.setdefault((tag["chunk"], tag["pos"], tag["layer"]), path)
    if not found:
        raise DumpError("no hidden stage dumps in %s" % directory)

    pairs = sorted({(c, p) for c, p, _ in found})
    selected = pairs
    if chunk is not None:
        selected = [x for x in selected if x[0] == chunk]
    if pos is not None:
        selected = [x for x in selected if x[1] == pos]
    if len(selected) != 1:
        options = ", ".join("chunk%d_pos%d" % x for x in pairs)
        raise DumpError(
            "expected exactly one (chunk, pos) hidden dump in %s, matched %d; "
            "available: %s; pass --chunk/--pos" % (directory, len(selected), options))
    c, p = selected[0]
    return {layer: path for (cc, pp, layer), path in sorted(found.items())
            if cc == c and pp == p}


def discover_oracle_layers(directory, explicit=None, chunk=None, pos=None):
    """Map layer index -> oracle dump path.

    The oracle directory holds either ``layer_<L>.f32`` files (layer *inputs*,
    align with ``--oracle-offset 1``) or m1infer-style ``hidden__*.f32`` stage
    dumps (activations *after* each layer, align with ``--oracle-offset 0``).
    For hidden dumps, ``chunk``/``pos`` select one (chunk, pos) run when the
    directory holds several.
    """
    layers = {}
    hidden = {}
    if os.path.isdir(directory):
        for path in sorted(glob.glob(os.path.join(directory, "*.f32"))):
            name = os.path.basename(path)
            m = _ORACLE_RE.match(name)
            if m:
                layers[int(m.group(1))] = path
                continue
            if name.startswith("hidden__"):
                tag = parse_stage_tag(name[len("hidden__"):-len(".f32")])
                if tag is not None:
                    hidden[(tag["chunk"], tag["pos"], tag["layer"])] = path
    if not layers and hidden:
        pairs = sorted({(c, p) for c, p, _ in hidden})
        selected = pairs
        if chunk is not None:
            selected = [x for x in selected if x[0] == chunk]
        if pos is not None:
            selected = [x for x in selected if x[1] == pos]
        if len(selected) != 1:
            options = ", ".join("chunk%d_pos%d" % x for x in pairs)
            raise DumpError(
                "expected exactly one (chunk, pos) hidden dump in %s, matched %d; "
                "available: %s; pass --chunk/--pos" % (directory, len(selected), options))
        c, p = selected[0]
        layers = {layer: path for (cc, pp, layer), path in sorted(hidden.items())
                  if cc == c and pp == p}
    for spec in explicit or []:
        if "=" not in spec:
            raise DumpError("--oracle-layer expects L=PATH, got %r" % spec)
        key, path = spec.split("=", 1)
        try:
            layer = int(key)
        except ValueError:
            raise DumpError("--oracle-layer expects an integer layer, got %r" % key)
        if not os.path.exists(path):
            raise DumpError("--oracle-layer %d: no such file %s" % (layer, path))
        layers[layer] = path
    if not layers:
        raise DumpError(
            "no oracle layer dumps in %s (expected layer_<L>.f32, hidden__*.f32 or "
            "--oracle-layer L=PATH)" % directory)
    return layers


def cosine(a, b):
    """Cosine over the common prefix, ignoring non-finite pairs."""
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


def rel_error(a, b):
    """||a - b|| / ||b|| over the common prefix (b is the reference)."""
    num = den = 0.0
    for x, y in zip(a, b):
        d = x - y
        num += d * d
        den += y * y
    if den <= 0.0:
        return 0.0 if num <= 0.0 else float("inf")
    return math.sqrt(num / den)


def _update_metrics(m_prev, m, o_prev, o):
    """cosine and relative error of the layer update (delta) on both sides."""
    dot = dm2 = do2 = 0.0
    for i in range(min(len(m_prev), len(m), len(o_prev), len(o))):
        dm = m[i] - m_prev[i]
        do = o[i] - o_prev[i]
        dot += dm * do
        dm2 += dm * dm
        do2 += do * do
    cos = dot / (math.sqrt(dm2) * math.sqrt(do2)) if dm2 > 0.0 and do2 > 0.0 else 0.0
    if do2 <= 0.0:
        rel = 0.0 if dm2 <= 0.0 else float("inf")
    else:
        rel = math.sqrt(max(0.0, dm2 - 2.0 * dot + do2) / do2)
    return cos, rel


def compare_series(m1, oracle, offset=1, threshold=0.01):
    """Compare aligned per-layer state vectors.

    ``m1`` and ``oracle`` map layer index -> sequence of floats. m1 layer L is
    aligned with oracle layer ``L + offset``.
    """
    if not m1:
        raise DumpError("no m1 hidden dumps to compare")
    if not oracle:
        raise DumpError("no oracle layer dumps to compare")

    rows, skipped, warnings = [], [], []
    prev = None
    for layer in sorted(m1):
        oracle_layer = layer + offset
        if oracle_layer not in oracle:
            skipped.append({"layer": layer, "oracle_layer": oracle_layer,
                            "reason": "missing oracle layer"})
            prev = None
            continue
        m, o = m1[layer], oracle[oracle_layer]
        count = min(len(m), len(o))
        if len(m) != len(o):
            warnings.append(
                "layer %d: length mismatch m1=%d oracle=%d (comparing %d)"
                % (layer, len(m), len(o), count))
        row = {
            "layer": layer,
            "oracle_layer": oracle_layer,
            "count": count,
            "accum_cos": cosine(m, o),
            "accum_rel": rel_error(m, o),
            "incr_cos": None,
            "incr_rel": None,
        }
        if prev is not None:
            row["incr_cos"], row["incr_rel"] = _update_metrics(prev[0], m, prev[1], o)
        rows.append(row)
        prev = (m, o)

    if not rows:
        raise DumpError("no m1 layer aligned with an oracle layer "
                        "(offset %d); check --oracle-offset" % offset)

    first = None
    peak = None
    for row in rows:
        incr = row["incr_rel"]
        if incr is None or not math.isfinite(incr):
            continue
        if first is None and incr > threshold:
            first = row["layer"]
        if peak is None or incr > peak["incr_rel"]:
            peak = {"layer": row["layer"], "incr_rel": incr}
    return {
        "offset": offset,
        "threshold": threshold,
        "rows": rows,
        "skipped": skipped,
        "warnings": warnings,
        "first_diverging": first,
        "peak_incremental": peak,
    }


def _fmt(value, width=10):
    if value is None:
        return " " * (width - 2) + "--"
    if not math.isfinite(value):
        return " " * (width - 3) + ("inf" if value > 0 else "-inf")
    return ("%*.6g" % (width, value))


def format_report(res):
    lines = [
        "layer_diff: offset=%d threshold=%g"
        % (res["offset"], res["threshold"]),
        "  layer  oracle     count   accum_cos   accum_rel    incr_cos    incr_rel",
    ]
    for row in res["rows"]:
        lines.append(
            "  %5d  %6d  %8d  %s  %s  %s  %s"
            % (row["layer"], row["oracle_layer"], row["count"],
               _fmt(row["accum_cos"], 11), _fmt(row["accum_rel"], 11),
               _fmt(row["incr_cos"], 10), _fmt(row["incr_rel"], 10)))
    for skip in res["skipped"]:
        lines.append("  %5d  %6d  -- skipped: %s"
                     % (skip["layer"], skip["oracle_layer"], skip["reason"]))
    for warning in res["warnings"]:
        lines.append("  WARNING: " + warning)
    if res["first_diverging"] is None:
        lines.append("first diverging layer: none (no incremental error above "
                     "threshold %g)" % res["threshold"])
    else:
        row = next(r for r in res["rows"] if r["layer"] == res["first_diverging"])
        lines.append("first diverging layer: L%d (incr_rel=%g > threshold %g)"
                     % (row["layer"], row["incr_rel"], res["threshold"]))
    peak = res["peak_incremental"]
    if peak is not None:
        lines.append("peak incremental error: L%d (incr_rel=%g)"
                     % (peak["layer"], peak["incr_rel"]))
    return "\n".join(lines)


def _json_safe(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Per-layer diff of llama.cpp oracle layer inputs against "
                    "m1infer hidden stage dumps (see M1INFER_STAGE_DUMP).")
    p.add_argument("--oracle", required=True,
                   help="oracle dump directory (layer_<L>.f32 layer inputs, or "
                        "hidden__*.f32 stage dumps)")
    p.add_argument("--m1", required=True,
                   help="m1infer M1INFER_STAGE_DUMP_DIR containing hidden dumps")
    p.add_argument("--oracle-offset", type=int, default=None,
                   help="oracle layer = m1 layer + offset (default 1 for "
                        "layer_<L>.f32 inputs, 0 for hidden stage dumps)")
    p.add_argument("--chunk", type=int, help="dump chunk size to select (both sides)")
    p.add_argument("--pos", type=int, help="dump start position to select (both sides)")
    p.add_argument("--threshold", type=float, default=0.01,
                   help="incr_rel above which a layer counts as diverging")
    p.add_argument("--oracle-layer", action="append", metavar="L=PATH",
                   help="explicit oracle layer file (repeatable, overrides discovery)")
    p.add_argument("--json", action="store_true", help="emit the result as JSON")
    p.add_argument("--fail-on-divergence", action="store_true",
                   help="exit 2 when a layer crosses the threshold")
    args = p.parse_args(argv)
    if args.threshold < 0:
        p.error("--threshold must be >= 0")

    try:
        oracle_paths = discover_oracle_layers(args.oracle, args.oracle_layer,
                                              args.chunk, args.pos)
        m1_paths = discover_m1_dumps(args.m1, args.chunk, args.pos)
        oracle = {layer: read_f32(path) for layer, path in oracle_paths.items()}
        m1 = {layer: read_f32(path) for layer, path in m1_paths.items()}
        if args.oracle_offset is not None:
            offset = args.oracle_offset
        else:
            # layer_<L>.f32 is a layer *input*, hidden dumps are layer *outputs*.
            hidden_oracle = any(os.path.basename(path).startswith("hidden__")
                                for path in oracle_paths.values())
            offset = 0 if hidden_oracle else 1
        res = compare_series(m1, oracle, offset=offset,
                             threshold=args.threshold)
    except (OSError, DumpError) as e:
        print("layer_diff: %s" % e, file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(_json_safe(res)))
    else:
        print(format_report(res))
    if args.fail_on_divergence and res["first_diverging"] is not None:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
