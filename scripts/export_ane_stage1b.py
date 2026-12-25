"""Stage 1b disposable 4-bit ANE exporter and go/no-go gate for Qwen3.5-4B layer 0 (ticket #244).

Isolated under scripts/ with zero Python dependency in CMake or m1infer (ADR-0010).

Reuses Stage 1a's GGUF loader, fp16 layer-0 graph builders, and saved fixture under
tests/fixtures/ane_stage1a_qwen35_l0/. Evaluates CoreML 4-bit compression schemes
against the #244 go/no-go criteria:
  1. All matmul ops execute on MLNeuralEngineComputeDevice (MLComputePlan).
  2. Parity vs fp16 Stage 1a reference: overall cosine >= 0.999 AND exact greedy top-1.
  3. Reports exported weight.bin footprint vs fp16 (225,777,280 bytes).

Saves the best 4-bit ANE-placed multifunction package (palettize 4-bit k-means,
per_grouped_channel, group_size=32) to /tmp/ane-stage1b/qwen35_4b_l0_m64_4bit.mlpackage
and prints the exact wire-level metadata (specificationVersion, opset, op names,
attribute keys, weight.bin header, Manifest.json) for Stage 2a-i (#235).

Run with a Python 3.12 venv containing coremltools 9.0 + numpy + scikit-learn:
  /tmp/ane-spike/bin/python scripts/export_ane_stage1b.py
"""
import argparse
import json
import os
import shutil
import struct
import sys
import tempfile
import time
from pathlib import Path

import coremltools as ct
import coremltools.optimize.coreml as cto
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import export_ane_stage1a as s1a

DEFAULT_MODEL = s1a.DEFAULT_MODEL
DEFAULT_FIXTURE = s1a.DEFAULT_FIXTURE_OUT
DEFAULT_PKG_OUT = "/tmp/ane-stage1b/qwen35_4b_l0_m64_4bit.mlpackage"
COSINE_THRESHOLD = 0.999


def make_compressor(scheme):
    if scheme == "palettize4_kmeans":
        cfg = cto.OptimizationConfig(
            global_config=cto.OpPalettizerConfig(
                nbits=4,
                mode="kmeans",
                granularity="per_grouped_channel",
                group_size=32,
            )
        )
        return lambda m: cto.palettize_weights(m, cfg)
    if scheme == "linear_u4_per_channel":
        cfg = cto.OptimizationConfig(
            global_config=cto.OpLinearQuantizerConfig(
                mode="linear",
                dtype="uint4",
                granularity="per_channel",
            )
        )
        return lambda m: cto.linear_quantize_weights(m, cfg)
    if scheme == "linear_u4_per_block32":
        cfg = cto.OptimizationConfig(
            global_config=cto.OpLinearQuantizerConfig(
                mode="linear",
                dtype="uint4",
                granularity="per_block",
                block_size=32,
            )
        )
        return lambda m: cto.linear_quantize_weights(m, cfg)
    if scheme == "linear_u8_per_channel":
        cfg = cto.OptimizationConfig(
            global_config=cto.OpLinearQuantizerConfig(
                mode="linear",
                dtype="uint8",
                granularity="per_channel",
            )
        )
        return lambda m: cto.linear_quantize_weights(m, cfg)
    raise ValueError(f"Unknown scheme: {scheme}")


def weight_bin_size(mlpkg_path):
    wb = Path(mlpkg_path) / "Data" / "com.apple.CoreML" / "weights" / "weight.bin"
    return wb.stat().st_size if wb.exists() else 0


def parity_metrics(ref, test, M):
    r = ref.astype(np.float32).reshape(M, -1)
    t = test.astype(np.float32).reshape(M, -1)
    rf, tf = r.reshape(-1), t.reshape(-1)
    cos_all = float(np.dot(rf, tf) / (np.linalg.norm(rf) * np.linalg.norm(tf) + 1e-12))
    row_cos = np.sum(r * t, axis=1) / (
        np.linalg.norm(r, axis=1) * np.linalg.norm(t, axis=1) + 1e-12
    )
    min_row_cos = float(np.min(row_cos))
    top1_match = int(np.sum(np.argmax(r, axis=1) == np.argmax(t, axis=1)))
    rmse = float(np.sqrt(np.mean((rf - tf) ** 2)))
    max_abs = float(np.max(np.abs(rf - tf)))
    return {
        "cos": cos_all,
        "min_row_cos": min_row_cos,
        "top1_match": top1_match,
        "top1_total": M,
        "rmse": rmse,
        "max_abs": max_abs,
    }


def inspect_wire_layout(mlpkg_path):
    """Extract specificationVersion, MIL opset/op names/attributes, weight.bin header, and Manifest.json."""
    pkg = Path(mlpkg_path)
    manifest = json.loads((pkg / "Manifest.json").read_text())
    model = ct.models.MLModel(str(pkg), skip_model_load=True)
    spec = model.get_spec()
    prog = spec.mlProgram

    funcs_info = {}
    for fn_name, fn in prog.functions.items():
        opset = fn.opset
        blk = fn.block_specializations[opset]
        ops_summary = []
        for op in blk.operations:
            attrs = {}
            for ak, av in op.attributes.items():
                if av.HasField("immediateValue"):
                    attrs[ak] = "immediateValue"
                elif av.HasField("blobFileValue"):
                    bfv = av.blobFileValue
                    attrs[ak] = f"blobFileValue(file={bfv.fileName}, offset={bfv.offset})"
                else:
                    attrs[ak] = "other"
            out_names = [o.name for o in op.outputs]
            ops_summary.append(
                {
                    "type": op.type,
                    "outputs": out_names,
                    "attrs": attrs,
                    "inputs": {ik: [arg.name for arg in iv.arguments if arg.name] for ik, iv in op.inputs.items()},
                }
            )
        funcs_info[fn_name] = {
            "opset": opset,
            "num_ops": len(blk.operations),
            "ops": ops_summary,
        }

    wb_path = pkg / "Data" / "com.apple.CoreML" / "weights" / "weight.bin"
    wb_info = {}
    if wb_path.exists():
        with open(wb_path, "rb") as f:
            hdr = f.read(64)
            # CoreML blob storage header: uint32 count, uint32 version (64-byte header)
            count, version = struct.unpack("<II", hdr[:8])
            # First blob metadata header starts at offset 64
            first_meta = f.read(64)
            (
                sentinel,
                mil_dtype,
                size_bytes,
                data_offset,
            ) = struct.unpack("<IIQQ", first_meta[:24])
            wb_info = {
                "size_bytes": wb_path.stat().st_size,
                "storage_header": {"count": count, "version": version},
                "first_blob_meta": {
                    "sentinel_hex": f"0x{sentinel:08x}",
                    "mil_dtype": mil_dtype,
                    "size_in_bytes": size_bytes,
                    "offset": data_offset,
                },
            }

    return {
        "specificationVersion": spec.specificationVersion,
        "mlProgram_version": prog.version,
        "manifest": manifest,
        "functions": funcs_info,
        "weight_bin": wb_info,
    }


def evaluate_scheme(
    scheme,
    m_pre_fp16,
    m_post_fp16,
    x_norm,
    gdn_out,
    x_in,
    fp16_pre_out,
    fp16_post_out,
    M,
    save_pkg_path=None,
):
    print(f"\n=== Scheme: {scheme} ===")
    compress = make_compressor(scheme)
    t0 = time.time()
    m_pre_q = compress(m_pre_fp16)
    m_post_q = compress(m_post_fp16)
    elapsed = time.time() - t0

    with tempfile.TemporaryDirectory(prefix=f"ane_s1b_{scheme}_") as td:
        pre_path = os.path.join(td, "pre_gdn.mlpackage")
        post_path = os.path.join(td, "post_gdn.mlpackage")
        m_pre_q.save(pre_path)
        m_post_q.save(post_path)

        wb_pre = weight_bin_size(pre_path)
        wb_post = weight_bin_size(post_path)

        # Inspect compute plan on individual functions (MLComputePlan only populates
        # preferred devices for the default entrypoint of a multifunction package).
        pre_devs, pre_mm = s1a.inspect_compute_plan(m_pre_q.get_compiled_model_path(), "main")
        post_devs, post_mm = s1a.inspect_compute_plan(m_post_q.get_compiled_model_path(), "main")
        all_ane = bool(pre_mm) and bool(post_mm) and all(
            d == "MLNeuralEngineComputeDevice"
            for d in list(pre_mm.values()) + list(post_mm.values())
        )

        # Save merged multifunction package if requested.
        wb_merged = wb_pre + wb_post
        if save_pkg_path is not None:
            pkg = Path(save_pkg_path)
            pkg.parent.mkdir(parents=True, exist_ok=True)
            if pkg.exists():
                shutil.rmtree(pkg)
            desc = ct.utils.MultiFunctionDescriptor()
            desc.add_function(pre_path, src_function_name="main", target_function_name="pre_gdn")
            desc.add_function(post_path, src_function_name="main", target_function_name="post_gdn")
            desc.default_function_name = "pre_gdn"
            ct.utils.save_multifunction(desc, str(pkg))
            wb_merged = weight_bin_size(pkg)

    out_pre = m_pre_q.predict({"x_norm": x_norm[None, :, :]})
    out_post = m_post_q.predict({"gdn_out": gdn_out[None, :, :], "x_in": x_in[None, :, :]})

    metrics = {}
    for k in ("qkv", "gate", "alpha", "beta"):
        metrics[f"pre.{k}"] = parity_metrics(fp16_pre_out[k], out_pre[k], M)
    metrics["post.x_out"] = parity_metrics(fp16_post_out["x_out"], out_post["x_out"], M)

    cos_ok = all(m["cos"] >= COSINE_THRESHOLD for m in metrics.values())
    top1_ok = all(m["top1_match"] == m["top1_total"] for m in metrics.values())
    verdict = "GO" if (all_ane and cos_ok and top1_ok) else "NO-GO"

    print(f"  compress_time: {elapsed:.2f}s")
    print(
        f"  weight.bin: pre={wb_pre:,} B ({wb_pre/1e6:.2f} MB), "
        f"post={wb_post:,} B ({wb_post/1e6:.2f} MB), "
        f"merged={wb_merged:,} B ({wb_merged/1e6:.2f} MB)"
    )
    print(f"  pre_gdn  devices: {pre_devs}, matmuls: {pre_mm}")
    print(f"  post_gdn devices: {post_devs}, matmuls: {post_mm}")
    print(f"  all_matmuls_on_ane: {all_ane}")
    for name, m in metrics.items():
        print(
            f"  {name:10s}: cos={m['cos']:.6f} min_row={m['min_row_cos']:.6f} "
            f"top1={m['top1_match']}/{m['top1_total']} rmse={m['rmse']:.6f} max_abs={m['max_abs']:.6f}"
        )
    print(f"  verdict: {verdict} (ane={all_ane}, cos>={COSINE_THRESHOLD}={cos_ok}, exact_top1={top1_ok})")

    return {
        "scheme": scheme,
        "compress_time_s": elapsed,
        "weight_bin_bytes": {"pre": wb_pre, "post": wb_post, "merged": wb_merged},
        "compute_plan": {
            "pre_gdn": {"device_counts": pre_devs, "matmul_devices": pre_mm},
            "post_gdn": {"device_counts": post_devs, "matmul_devices": post_mm},
            "all_matmuls_on_ane": all_ane,
        },
        "metrics": metrics,
        "gates": {"all_ane": all_ane, "cos_ok": cos_ok, "top1_ok": top1_ok},
        "verdict": verdict,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--fixture", default=DEFAULT_FIXTURE)
    ap.add_argument("--bucket", type=int, default=64)
    ap.add_argument(
        "--scheme",
        default="palettize4_kmeans",
        choices=[
            "palettize4_kmeans",
            "linear_u4_per_channel",
            "linear_u4_per_block32",
            "linear_u8_per_channel",
            "all",
        ],
    )
    ap.add_argument("--pkg-out", default=DEFAULT_PKG_OUT)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    M = args.bucket
    fix_dir = Path(args.fixture)
    x_in = np.fromfile(fix_dir / "x_in.f16.bin", dtype=np.float16).reshape(M, s1a.D_MODEL)
    x_norm = np.fromfile(fix_dir / "x_norm_ref.f16.bin", dtype=np.float16).reshape(M, s1a.D_MODEL)
    gdn_out = np.fromfile(fix_dir / "gdn_out.f16.bin", dtype=np.float16).reshape(M, s1a.GATE_DIM)

    print(f"Loading blk.0.* from {args.model}...")
    weights = s1a.load_gguf_tensors(args.model, prefix="blk.0.")
    print("Building fp16 reference models...")
    m_pre_fp16 = s1a.build_pre_gdn(weights, M)
    m_post_fp16 = s1a.build_post_gdn(weights, M)

    with tempfile.TemporaryDirectory(prefix="ane_s1b_fp16_") as td:
        p_pre = os.path.join(td, "pre.mlpackage")
        p_post = os.path.join(td, "post.mlpackage")
        m_pre_fp16.save(p_pre)
        m_post_fp16.save(p_post)
        fp16_wb_pre = weight_bin_size(p_pre)
        fp16_wb_post = weight_bin_size(p_post)
    fp16_wb_total = fp16_wb_pre + fp16_wb_post
    print(f"fp16 weight.bin total: {fp16_wb_total:,} B ({fp16_wb_total/1e6:.2f} MB)")

    fp16_pre_out = m_pre_fp16.predict({"x_norm": x_norm[None, :, :]})
    fp16_post_out = m_post_fp16.predict({"gdn_out": gdn_out[None, :, :], "x_in": x_in[None, :, :]})

    schemes = (
        ["palettize4_kmeans", "linear_u4_per_channel", "linear_u4_per_block32", "linear_u8_per_channel"]
        if args.scheme == "all"
        else [args.scheme]
    )

    results = {}
    for s in schemes:
        save_p = args.pkg_out if s == "palettize4_kmeans" or len(schemes) == 1 else None
        results[s] = evaluate_scheme(
            s,
            m_pre_fp16,
            m_post_fp16,
            x_norm,
            gdn_out,
            x_in,
            fp16_pre_out,
            fp16_post_out,
            M,
            save_pkg_path=save_p,
        )

    wire = inspect_wire_layout(args.pkg_out) if Path(args.pkg_out).exists() else None
    summary = {
        "fp16_weight_bin_bytes": {"pre": fp16_wb_pre, "post": fp16_wb_post, "total": fp16_wb_total},
        "golden_mlpackage": args.pkg_out if Path(args.pkg_out).exists() else None,
        "results": results,
        "wire_layout": wire,
    }
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2) + "\n")
        print(f"\nWrote summary JSON to {args.json_out}")

    if wire:
        print(f"\n=== Golden package wire layout: {args.pkg_out} ===")
        print(f"  specificationVersion: {wire['specificationVersion']}")
        print(f"  mlProgram.version:    {wire['mlProgram_version']}")
        for fn_name, fi in wire["functions"].items():
            print(f"  function '{fn_name}': opset={fi['opset']}, num_ops={fi['num_ops']}")
        print(f"  weight.bin: {wire['weight_bin']}")


if __name__ == "__main__":
    main()
