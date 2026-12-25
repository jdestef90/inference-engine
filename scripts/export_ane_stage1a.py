"""Stage 1a disposable fp16 ANE exporter for Qwen3.5-4B layer 0 (ticket #234).

Isolated under scripts/ with zero Python dependency in CMake or m1infer (ADR-0010).

Reads real blk.0.* weights from Qwen3.5-4B-UD-Q4_K_XL.gguf, dequantizes to fp16,
exports a single multi-function CoreML .mlpackage with two functions:
  - pre_gdn(x_norm: (1, M, 2560) fp16) -> (qkv, gate, alpha, beta)
  - post_gdn(gdn_out: (1, M, 4096) fp16, x_in: (1, M, 2560) fp16) -> x_out
Inspects MLComputePlan for both functions to confirm matmuls execute on
MLNeuralEngineComputeDevice, and saves a small deterministic activation fixture
(x_in.f16.bin, gdn_out.f16.bin, pre_gdn_*.f16.bin, x_out_ref.f16.bin, meta.json)
for reuse by #234, #244, and #235.

Run with a Python 3.12 venv containing coremltools 9.0 + numpy:
  /tmp/ane-spike/bin/python scripts/export_ane_stage1a.py
"""
import argparse
import json
import os
import struct
import tempfile
from pathlib import Path

import coremltools as ct
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

DEFAULT_MODEL = "/Users/justin/models/gguf/Qwen3.5-4B-UD-Q4_K_XL.gguf"
DEFAULT_PKG_OUT = "/tmp/ane-stage1a/qwen35_4b_l0_m64_fp16.mlpackage"
DEFAULT_FIXTURE_OUT = "tests/fixtures/ane_stage1a_qwen35_l0"

D_MODEL = 2560
D_FF = 9216
QKV_DIM = 8192
GATE_DIM = 4096
SSM_HEADS = 32
RMS_NORM_EPS = 1e-6


def _read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def _skip_val(f, t):
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if t in sizes:
        f.read(sizes[t])
    elif t == 8:
        _read_str(f)
    elif t == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        for _ in range(cnt):
            _skip_val(f, et)
    else:
        raise ValueError(f"Unsupported GGUF metadata type {t}")


def load_gguf_tensors(path, prefix="blk.0."):
    with open(path, "rb") as f:
        magic, _ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")
        alignment = 32
        for _ in range(n_kv):
            key = _read_str(f)
            t = struct.unpack("<I", f.read(4))[0]
            if key == "general.alignment" and t in (4, 5):
                alignment = struct.unpack("<I", f.read(4))[0]
            else:
                _skip_val(f, t)
        infos = []
        for _ in range(n_tensors):
            name = _read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            qtype, offset = struct.unpack("<IQ", f.read(12))
            if name.startswith(prefix):
                infos.append((name, dims, qtype, offset))
        pos = f.tell()
        data_start = (pos + alignment - 1) & ~(alignment - 1)

        out = {}
        for name, dims, qtype, offset in infos:
            n_elem = int(np.prod(dims))
            n_bytes = tensor_byte_size(qtype, n_elem)
            f.seek(data_start + offset)
            raw = f.read(n_bytes)
            arr = dequantize_tensor(raw, qtype, dims)
            out[name] = arr
        return out


def tensor_byte_size(qtype, n_elem):
    if qtype == 0:
        return n_elem * 4
    if qtype == 1:
        return n_elem * 2
    if qtype == 8:
        return (n_elem // 32) * 34
    if qtype == 12:
        return (n_elem // 256) * 144
    if qtype == 13:
        return (n_elem // 256) * 176
    if qtype == 14:
        return (n_elem // 256) * 210
    raise ValueError(f"Unsupported GGUF qtype {qtype}")


def _get_scale_min_k4(j, scales):
    if j < 4:
        d = scales[:, j] & 63
        m = scales[:, j + 4] & 63
    else:
        d = (scales[:, j + 4] & 0x0F) | ((scales[:, j - 4] >> 6) << 4)
        m = (scales[:, j + 4] >> 4) | ((scales[:, j] >> 6) << 4)
    return d.astype(np.float32), m.astype(np.float32)


def dequantize_q8_0(raw, n_elem):
    nb = n_elem // 32
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 34)
    d = b[:, :2].copy().view(np.float16).astype(np.float32)
    qs = b[:, 2:].view(np.int8).astype(np.float32)
    return (qs * d).reshape(-1)


def dequantize_q4_k(raw, n_elem):
    nb = n_elem // 256
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 144)
    d = b[:, 0:2].copy().view(np.float16).astype(np.float32)
    dmin = b[:, 2:4].copy().view(np.float16).astype(np.float32)
    scales = b[:, 4:16]
    qs = b[:, 16:144]
    out = np.empty((nb, 256), dtype=np.float32)
    is_idx = 0
    for j in range(0, 256, 64):
        sc0, m0 = _get_scale_min_k4(is_idx, scales)
        sc1, m1 = _get_scale_min_k4(is_idx + 1, scales)
        d1 = (d[:, 0] * sc0)[:, None]
        dm1 = (dmin[:, 0] * m0)[:, None]
        d2 = (d[:, 0] * sc1)[:, None]
        dm2 = (dmin[:, 0] * m1)[:, None]
        qslice = qs[:, j // 2 : j // 2 + 32]
        out[:, j : j + 32] = d1 * (qslice & 0x0F).astype(np.float32) - dm1
        out[:, j + 32 : j + 64] = d2 * (qslice >> 4).astype(np.float32) - dm2
        is_idx += 2
    return out.reshape(-1)


def dequantize_q5_k(raw, n_elem):
    nb = n_elem // 256
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 176)
    d = b[:, 0:2].copy().view(np.float16).astype(np.float32)
    dmin = b[:, 2:4].copy().view(np.float16).astype(np.float32)
    scales = b[:, 4:16]
    qh = b[:, 16:48]
    qs = b[:, 48:176]
    out = np.empty((nb, 256), dtype=np.float32)
    is_idx = 0
    u1 = 1
    u2 = 2
    for j in range(0, 256, 64):
        sc0, m0 = _get_scale_min_k4(is_idx, scales)
        sc1, m1 = _get_scale_min_k4(is_idx + 1, scales)
        d1 = (d[:, 0] * sc0)[:, None]
        dm1 = (dmin[:, 0] * m0)[:, None]
        d2 = (d[:, 0] * sc1)[:, None]
        dm2 = (dmin[:, 0] * m1)[:, None]
        qslice = qs[:, j // 2 : j // 2 + 32]
        h1 = np.where((qh & u1) != 0, 16, 0).astype(np.float32)
        h2 = np.where((qh & u2) != 0, 16, 0).astype(np.float32)
        out[:, j : j + 32] = d1 * ((qslice & 0x0F).astype(np.float32) + h1) - dm1
        out[:, j + 32 : j + 64] = d2 * ((qslice >> 4).astype(np.float32) + h2) - dm2
        is_idx += 2
        u1 <<= 2
        u2 <<= 2
    return out.reshape(-1)


def dequantize_q6_k(raw, n_elem):
    nb = n_elem // 256
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 210)
    ql = b[:, 0:128]
    qh = b[:, 128:192]
    sc = b[:, 192:208].view(np.int8).astype(np.float32)
    d = b[:, 208:210].copy().view(np.float16).astype(np.float32)
    out = np.empty((nb, 256), dtype=np.float32)
    for half_idx in range(2):
        ql_s = ql[:, half_idx * 64 : half_idx * 64 + 64]
        qh_s = qh[:, half_idx * 32 : half_idx * 32 + 32]
        sc_s = sc[:, half_idx * 8 : half_idx * 8 + 8]
        base = half_idx * 128
        for l_grp in range(2):
            l0 = l_grp * 16
            l1 = l0 + 16
            q1 = ((ql_s[:, l0:l1] & 0x0F) | (((qh_s[:, l0:l1] >> 0) & 3) << 4)).astype(np.int16) - 32
            q2 = ((ql_s[:, 32 + l0 : 32 + l1] & 0x0F) | (((qh_s[:, l0:l1] >> 2) & 3) << 4)).astype(np.int16) - 32
            q3 = ((ql_s[:, l0:l1] >> 4) | (((qh_s[:, l0:l1] >> 4) & 3) << 4)).astype(np.int16) - 32
            q4 = ((ql_s[:, 32 + l0 : 32 + l1] >> 4) | (((qh_s[:, l0:l1] >> 6) & 3) << 4)).astype(np.int16) - 32
            out[:, base + l0 : base + l1] = d * sc_s[:, l_grp + 0 : l_grp + 1] * q1.astype(np.float32)
            out[:, base + 32 + l0 : base + 32 + l1] = d * sc_s[:, l_grp + 2 : l_grp + 3] * q2.astype(np.float32)
            out[:, base + 64 + l0 : base + 64 + l1] = d * sc_s[:, l_grp + 4 : l_grp + 5] * q3.astype(np.float32)
            out[:, base + 96 + l0 : base + 96 + l1] = d * sc_s[:, l_grp + 6 : l_grp + 7] * q4.astype(np.float32)
    return out.reshape(-1)


def dequantize_tensor(raw, qtype, dims):
    n_elem = int(np.prod(dims))
    if qtype == 0:
        flat = np.frombuffer(raw, dtype=np.float32).copy()
    elif qtype == 1:
        flat = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    elif qtype == 8:
        flat = dequantize_q8_0(raw, n_elem)
    elif qtype == 12:
        flat = dequantize_q4_k(raw, n_elem)
    elif qtype == 13:
        flat = dequantize_q5_k(raw, n_elem)
    elif qtype == 14:
        flat = dequantize_q6_k(raw, n_elem)
    else:
        raise ValueError(f"Unsupported GGUF qtype {qtype}")
    # GGUF dims are reversed relative to numpy row-major order: dims=(K, N) -> shape (N, K).
    return flat.reshape(tuple(reversed(dims)))


def build_pre_gdn(weights, M):
    w_qkv = np.ascontiguousarray(weights["blk.0.attn_qkv.weight"].T, dtype=np.float16)
    w_gate = np.ascontiguousarray(weights["blk.0.attn_gate.weight"].T, dtype=np.float16)
    w_alpha = np.ascontiguousarray(weights["blk.0.ssm_alpha.weight"].T, dtype=np.float16)
    w_beta = np.ascontiguousarray(weights["blk.0.ssm_beta.weight"].T, dtype=np.float16)

    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, M, D_MODEL), dtype=types.fp16)],
        opset_version=ct.target.macOS15,
    )
    def prog(x_norm):
        qkv = mb.matmul(x=x_norm, y=mb.const(val=w_qkv, name="w_qkv"), name="qkv")
        gate = mb.matmul(x=x_norm, y=mb.const(val=w_gate, name="w_gate"), name="gate")
        alpha = mb.matmul(x=x_norm, y=mb.const(val=w_alpha, name="w_alpha"), name="alpha")
        beta = mb.matmul(x=x_norm, y=mb.const(val=w_beta, name="w_beta"), name="beta")
        return qkv, gate, alpha, beta

    return ct.convert(
        prog,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS15,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        compute_precision=ct.precision.FLOAT16,
    )


def build_post_gdn(weights, M):
    w_ssm_out = np.ascontiguousarray(weights["blk.0.ssm_out.weight"].T, dtype=np.float16)
    w_post_norm = np.ascontiguousarray(weights["blk.0.post_attention_norm.weight"], dtype=np.float32)
    w_ffn_gate = np.ascontiguousarray(weights["blk.0.ffn_gate.weight"].T, dtype=np.float16)
    w_ffn_up = np.ascontiguousarray(weights["blk.0.ffn_up.weight"].T, dtype=np.float16)
    w_ffn_down = np.ascontiguousarray(weights["blk.0.ffn_down.weight"].T, dtype=np.float16)

    @mb.program(
        input_specs=[
            mb.TensorSpec(shape=(1, M, GATE_DIM), dtype=types.fp16),
            mb.TensorSpec(shape=(1, M, D_MODEL), dtype=types.fp16),
        ],
        opset_version=ct.target.macOS15,
    )
    def prog(gdn_out, x_in):
        ssm_out = mb.matmul(x=gdn_out, y=mb.const(val=w_ssm_out, name="w_ssm_out"), name="ssm_out")
        h = mb.add(x=x_in, y=ssm_out, name="resid_attn")

        # RMSNorm in fp32 to avoid fp16 variance overflow, then cast back to fp16 for ANE matmuls.
        h_f32 = mb.cast(x=h, dtype="fp32", name="h_f32")
        sq = mb.mul(x=h_f32, y=h_f32, name="h_sq")
        mean_sq = mb.reduce_mean(x=sq, axes=[-1], keep_dims=True, name="h_mean_sq")
        inv_rms = mb.rsqrt(x=mb.add(x=mean_sq, y=np.float32(RMS_NORM_EPS)), name="h_inv_rms")
        h_norm_f32 = mb.mul(
            x=mb.mul(x=h_f32, y=inv_rms),
            y=mb.const(val=w_post_norm.reshape(1, 1, D_MODEL), name="w_post_norm"),
            name="h_norm_f32",
        )
        h_norm = mb.cast(x=h_norm_f32, dtype="fp16", name="h_norm")

        g = mb.matmul(x=h_norm, y=mb.const(val=w_ffn_gate, name="w_ffn_gate"), name="ffn_gate")
        u = mb.matmul(x=h_norm, y=mb.const(val=w_ffn_up, name="w_ffn_up"), name="ffn_up")
        sw = mb.mul(x=mb.sigmoid(x=g), y=g, name="silu")
        act = mb.mul(x=sw, y=u, name="swiglu")
        down = mb.matmul(x=act, y=mb.const(val=w_ffn_down, name="w_ffn_down"), name="ffn_down")
        return mb.add(x=h, y=down, name="x_out")

    return ct.convert(
        prog,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS15,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        compute_precision=ct.precision.FLOAT16,
    )


def inspect_compute_plan(model_path, function_name):
    plan = ct.models.compute_plan.MLComputePlan.load_from_path(
        model_path,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )
    fn = plan.model_structure.program.functions[function_name]
    dev_counts = {}
    matmul_devices = {}
    for op in fn.block.operations:
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        if usage is None:
            continue
        dev = type(usage.preferred_compute_device).__name__
        dev_counts[dev] = dev_counts.get(dev, 0) + 1
        if "matmul" in op.operator_name:
            out_name = op.outputs[0].name if op.outputs else "<unnamed>"
            matmul_devices[out_name] = dev
    return dev_counts, matmul_devices


def rmsnorm_np(x, w, eps=RMS_NORM_EPS):
    xf = x.astype(np.float32)
    rms = np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return ((xf / rms) * w.astype(np.float32)).astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--bucket", type=int, default=64)
    ap.add_argument("--pkg-out", default=DEFAULT_PKG_OUT)
    ap.add_argument("--fixture-out", default=DEFAULT_FIXTURE_OUT)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    M = args.bucket
    print(f"Loading blk.0.* from {args.model}...")
    weights = load_gguf_tensors(args.model, prefix="blk.0.")
    print(f"Loaded {len(weights)} tensors.")

    pkg_path = Path(args.pkg_out)
    pkg_path.parent.mkdir(parents=True, exist_ok=True)
    if pkg_path.exists():
        import shutil
        shutil.rmtree(pkg_path)

    with tempfile.TemporaryDirectory(prefix="ane_s1a_") as td:
        pre_path = os.path.join(td, "pre_gdn.mlpackage")
        post_path = os.path.join(td, "post_gdn.mlpackage")

        print(f"Converting pre_gdn (M={M}, fp16)...")
        m_pre = build_pre_gdn(weights, M)
        m_pre.save(pre_path)

        print(f"Converting post_gdn (M={M}, fp16)...")
        m_post = build_post_gdn(weights, M)
        m_post.save(post_path)

        print(f"Merging into multifunction package {pkg_path}...")
        desc = ct.utils.MultiFunctionDescriptor()
        desc.add_function(pre_path, src_function_name="main", target_function_name="pre_gdn")
        desc.add_function(post_path, src_function_name="main", target_function_name="post_gdn")
        desc.default_function_name = "pre_gdn"
        ct.utils.save_multifunction(desc, str(pkg_path))

        # Inspect compute plans individually on pre_gdn and post_gdn (MLComputePlan
        # only populates device usage for the default entrypoint of a multifunction package).
        print("\n=== MLComputePlan inspection ===")
        report = {}
        all_matmuls_on_ane = True
        for fn_name, m_fn in (("pre_gdn", m_pre), ("post_gdn", m_post)):
            compiled = m_fn.get_compiled_model_path()
            dev_counts, matmul_devs = inspect_compute_plan(compiled, "main")
            report[fn_name] = {"device_counts": dev_counts, "matmul_devices": matmul_devs}
            print(f"Function '{fn_name}':")
            print(f"  device_counts:  {dev_counts}")
            print(f"  matmul_devices: {matmul_devs}")
            if not matmul_devs:
                all_matmuls_on_ane = False
                print(f"  WARNING: no matmul ops found in '{fn_name}'")
            for op_name, dev in matmul_devs.items():
                if dev != "MLNeuralEngineComputeDevice":
                    all_matmuls_on_ane = False
                    print(f"  WARNING: matmul '{op_name}' placed on {dev} (expected MLNeuralEngineComputeDevice)")
        if not all_matmuls_on_ane:
            raise RuntimeError("Not all matmuls executed on MLNeuralEngineComputeDevice!")
        print("OK: ALL matmuls in pre_gdn and post_gdn placed on MLNeuralEngineComputeDevice.")

    # Generate small deterministic activation fixture and fp32 reference outputs.
    rng = np.random.default_rng(args.seed)
    x_in = (rng.standard_normal((M, D_MODEL)) * 0.25).astype(np.float16)
    w_attn_norm = weights["blk.0.attn_norm.weight"].astype(np.float32)
    x_norm = rmsnorm_np(x_in, w_attn_norm)

    def mm_f32(a_f16, w_f32):
        return (a_f16.astype(np.float32) @ w_f32.T).astype(np.float16)

    qkv_ref = mm_f32(x_norm, weights["blk.0.attn_qkv.weight"])
    gate_ref = mm_f32(x_norm, weights["blk.0.attn_gate.weight"])
    alpha_ref = mm_f32(x_norm, weights["blk.0.ssm_alpha.weight"])
    beta_ref = mm_f32(x_norm, weights["blk.0.ssm_beta.weight"])

    # Synthetic deterministic gdn_out for standalone post_gdn / #244/#235 checks.
    gdn_out = (rng.standard_normal((M, GATE_DIM)) * 0.25).astype(np.float16)
    ssm_out = gdn_out.astype(np.float32) @ weights["blk.0.ssm_out.weight"].T
    h = x_in.astype(np.float32) + ssm_out
    h_norm = rmsnorm_np(h, weights["blk.0.post_attention_norm.weight"]).astype(np.float32)
    ffn_g = h_norm @ weights["blk.0.ffn_gate.weight"].T
    ffn_u = h_norm @ weights["blk.0.ffn_up.weight"].T
    sig = 1.0 / (1.0 + np.exp(-np.clip(ffn_g, -50.0, 50.0)))
    sw = (ffn_g * sig) * ffn_u
    ffn_down = sw @ weights["blk.0.ffn_down.weight"].T
    x_out_ref = (h + ffn_down).astype(np.float16)

    fix_dir = Path(args.fixture_out)
    fix_dir.mkdir(parents=True, exist_ok=True)
    x_in.tofile(fix_dir / "x_in.f16.bin")
    x_norm.tofile(fix_dir / "x_norm_ref.f16.bin")
    gdn_out.tofile(fix_dir / "gdn_out.f16.bin")
    x_out_ref.tofile(fix_dir / "x_out_ref.f16.bin")

    meta = {
        "model": Path(args.model).name,
        "layer_idx": 0,
        "bucket_tokens": M,
        "d_model": D_MODEL,
        "d_ff": D_FF,
        "qkv_dim": QKV_DIM,
        "gate_dim": GATE_DIM,
        "ssm_heads": SSM_HEADS,
        "rms_norm_eps": RMS_NORM_EPS,
        "seed": args.seed,
        "mlpackage_path": str(pkg_path),
        "compute_plan": report,
        "files": {
            "x_in": "x_in.f16.bin",
            "x_norm_ref": "x_norm_ref.f16.bin",
            "gdn_out": "gdn_out.f16.bin",
            "x_out_ref": "x_out_ref.f16.bin",
        },
        "ref_stats": {
            "qkv_norm": float(np.linalg.norm(qkv_ref.astype(np.float32))),
            "gate_norm": float(np.linalg.norm(gate_ref.astype(np.float32))),
            "alpha_norm": float(np.linalg.norm(alpha_ref.astype(np.float32))),
            "beta_norm": float(np.linalg.norm(beta_ref.astype(np.float32))),
            "x_out_norm": float(np.linalg.norm(x_out_ref.astype(np.float32))),
        },
    }
    (fix_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"\nSaved fixture to {fix_dir}/")


if __name__ == "__main__":
    main()
