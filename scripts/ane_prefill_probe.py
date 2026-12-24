"""ANE prefill probe for Qwen3.5-4B (ticket #214).

Builds CoreML matmul graphs with the model's real per-layer GEMM shapes and
times them on the Neural Engine (compute unit CPU_AND_NE; the compute plan
reports the matmul ops on MLNeuralEngineComputeDevice). Weights are random
fp16 constants of the right shape: throughput depends on shapes, not values.

Run with a Python that has a working coremltools native runtime, e.g.
  uv venv --python 3.12 /tmp/ane && uv pip install --python /tmp/ane/bin/python coremltools numpy
  /tmp/ane/bin/python scripts/ane_prefill_probe.py
"""
import time
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

D_MODEL = 2560
D_FF = 9216
QKV = 8192          # (2*16 + 32) * 128
GATE = 4096         # 32 * 128
KV = 1024           # 4 * 256
Q_OUT = 4096        # 16 * 256

def const(shape):
    return (np.random.randn(*shape).astype(np.float16) * 0.02).astype(np.float16)

def gdn_layer(x):
    qkv = mb.matmul(x=x, y=const((D_MODEL, QKV)), name="qkv")
    gate = mb.matmul(x=x, y=const((D_MODEL, GATE)), name="gate")
    alpha = mb.matmul(x=x, y=const((D_MODEL, 32)), name="alpha")
    beta = mb.matmul(x=x, y=const((D_MODEL, 32)), name="beta")
    out = mb.matmul(x=gate, y=const((GATE, D_MODEL)), name="ssm_out")
    ab = mb.add(x=alpha, y=beta, name="alpha_beta")
    abp = mb.matmul(x=ab, y=const((32, D_MODEL)), name="ab_proj")
    g = mb.matmul(x=x, y=const((D_MODEL, D_FF)), name="ffn_gate")
    u = mb.matmul(x=x, y=const((D_MODEL, D_FF)), name="ffn_up")
    sw = mb.mul(x=mb.sigmoid(x=g), y=g, name="silu")
    h = mb.mul(x=sw, y=u, name="swiglu")
    d = mb.matmul(x=h, y=const((D_FF, D_MODEL)), name="ffn_down")
    return mb.add(x=mb.add(x=out, y=d), y=abp)


def attn_layer(x):
    q = mb.matmul(x=x, y=const((D_MODEL, Q_OUT)), name="q")
    k = mb.matmul(x=x, y=const((D_MODEL, KV)), name="k")
    v = mb.matmul(x=x, y=const((D_MODEL, KV)), name="v")
    o = mb.matmul(x=q, y=const((Q_OUT, D_MODEL)), name="o")
    kv = mb.matmul(x=mb.add(x=k, y=v), y=const((KV, D_MODEL)), name="kv_proj")
    g = mb.matmul(x=x, y=const((D_MODEL, D_FF)), name="ffn_gate")
    u = mb.matmul(x=x, y=const((D_MODEL, D_FF)), name="ffn_up")
    sw = mb.mul(x=mb.sigmoid(x=g), y=g, name="silu")
    h = mb.mul(x=sw, y=u, name="swiglu")
    d = mb.matmul(x=h, y=const((D_FF, D_MODEL)), name="ffn_down")
    return mb.add(x=mb.add(x=o, y=d), y=kv)


def build(fn, M, units=ct.ComputeUnit.CPU_AND_NE):
    @mb.program(input_specs=[mb.TensorSpec(shape=(1, M, D_MODEL), dtype=types.fp16)])
    def prog(x):
        return fn(x)
    return ct.convert(
        prog, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
        compute_units=units, compute_precision=ct.precision.FLOAT16)


def bench(m, M, reps=7):
    x = np.random.randn(1, M, D_MODEL).astype(np.float16)
    for _ in range(3):
        m.predict({"x": x})
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        m.predict({"x": x})
        ts.append(time.perf_counter() - t)
    return sorted(ts)[len(ts) // 2]


def flops_gdn():
    macs = (D_MODEL * (QKV + GATE + 32 + 32 + D_FF + D_FF) + GATE * D_MODEL + D_FF * D_MODEL)
    return 2 * macs


def flops_attn():
    macs = D_MODEL * (Q_OUT + KV + KV + D_FF + D_FF) + Q_OUT * D_MODEL + KV * D_MODEL + D_FF * D_MODEL
    return 2 * macs


if __name__ == "__main__":
    for M in (1024, 2048):
        for name, fn, fl in (("gdn", gdn_layer, flops_gdn()), ("attn", attn_layer, flops_attn())):
            m = build(fn, M)
            t = bench(m, M)
            mc = build(fn, M, ct.ComputeUnit.CPU_ONLY)
            tc = bench(mc, M)
            print(f"M={M:5d} {name:4s} layer ANE {t*1e3:8.3f} ms {fl*M/t/1e12:6.3f} TFLOPS "
                  f"| CPU {tc*1e3:8.3f} ms {fl*M/tc/1e12:6.3f} TFLOPS "
                  f"| x32 layers ANE -> {t*32:6.3f} s", flush=True)
            if M == 1024 and name == "gdn":
                print("last predict ms", m.last_predict_duration_in_nano_seconds / 1e6)
                plan = ct.models.compute_plan.MLComputePlan.load_from_path(
                    m.get_compiled_model_path(), compute_units=ct.ComputeUnit.CPU_AND_NE)
                fn = plan.model_structure.program.functions["main"]
                counts = {}
                for op in fn.block.operations:
                    usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
                    if usage is None:
                        continue
                    dev = type(usage.preferred_compute_device).__name__
                    counts[dev] = counts.get(dev, 0) + 1
                print("preferred device op counts:", counts)
