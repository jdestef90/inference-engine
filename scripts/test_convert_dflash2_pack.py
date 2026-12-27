#!/usr/bin/env python3
"""Unit tests for scripts/convert_dflash2_pack.py."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import convert_dflash2_pack as conv  # noqa: E402

PAGE_SIZE = 16384

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30

HEADER_FMT = "<4sIIIQ32sIIQQQQQQQQQQQQQQQQ"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
DENSE_ENTRY_FMT = "<128sII4QQQ"
DENSE_ENTRY_SIZE = struct.calcsize(DENSE_ENTRY_FMT)


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    u32 = arr.astype("<f4").view(np.uint32)
    # Round-to-nearest-even to BF16
    rounding = ((u32 >> 16) & 1) + 0x7FFF
    bf16 = ((u32 + rounding) >> 16).astype("<u2")
    return bf16.tobytes()


def write_safetensors(path: Path, tensors: Dict[str, Tuple[str, np.ndarray]]) -> None:
    """Write a minimal valid .safetensors file.

    tensors maps name -> (dtype_str, float32_numpy_array) where dtype_str in {'BF16', 'F16', 'F32'}.
    """
    header = {}
    chunks: List[bytes] = []
    offset = 0
    for name, (dtype_str, arr) in tensors.items():
        if dtype_str == "BF16":
            raw = f32_to_bf16_bytes(arr)
        elif dtype_str == "F16":
            raw = arr.astype("<f2").tobytes()
        elif dtype_str == "F32":
            raw = arr.astype("<f4").tobytes()
        else:
            raise ValueError(f"Unsupported test dtype: {dtype_str}")
        header[name] = {
            "dtype": dtype_str,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for c in chunks:
            f.write(c)


def parse_gguf_kv(blob: bytes, kv_count: int) -> Dict[str, object]:
    """Independent GGUF v3 KV blob parser matching src/weights/gguf.cpp."""
    pos = 0

    def read_u8() -> int:
        nonlocal pos
        v = blob[pos]
        pos += 1
        return v

    def read_u32() -> int:
        nonlocal pos
        (v,) = struct.unpack_from("<I", blob, pos)
        pos += 4
        return v

    def read_i32() -> int:
        nonlocal pos
        (v,) = struct.unpack_from("<i", blob, pos)
        pos += 4
        return v

    def read_u64() -> int:
        nonlocal pos
        (v,) = struct.unpack_from("<Q", blob, pos)
        pos += 8
        return v

    def read_f32() -> float:
        nonlocal pos
        (v,) = struct.unpack_from("<f", blob, pos)
        pos += 4
        return v

    def read_str() -> str:
        nonlocal pos
        n = read_u64()
        s = blob[pos : pos + n].decode("utf-8")
        pos += n
        return s

    def read_val(t: int):
        if t == 4:
            return read_u32()
        if t == 5:
            return read_i32()
        if t == 6:
            return read_f32()
        if t == 7:
            return bool(read_u8())
        if t == 8:
            return read_str()
        if t == 9:
            elem_t = read_u32()
            count = read_u64()
            return [read_val(elem_t) for _ in range(count)]
        if t == 10:
            return read_u64()
        raise ValueError(f"Unsupported GGUF KV type {t}")

    out: Dict[str, object] = {}
    for _ in range(kv_count):
        k = read_str()
        t = read_u32()
        out[k] = read_val(t)
    if pos != len(blob):
        raise AssertionError(f"Trailing bytes in KV blob: {len(blob) - pos}")
    return out


def parse_m1pack(path: Path):
    data = path.read_bytes()
    assert len(data) >= PAGE_SIZE
    hdr_fields = struct.unpack_from(HEADER_FMT, data, 0)
    hdr = {
        "magic": hdr_fields[0],
        "format_version": hdr_fields[1],
        "flags": hdr_fields[2],
        "reserved0": hdr_fields[3],
        "checksum": hdr_fields[4],
        "architecture": hdr_fields[5].split(b"\x00", 1)[0].decode("utf-8"),
        "layer_count": hdr_fields[6],
        "expert_count": hdr_fields[7],
        "kv_count": hdr_fields[8],
        "kv_blob_offset": hdr_fields[9],
        "kv_blob_size": hdr_fields[10],
        "dense_table_offset": hdr_fields[11],
        "dense_tensor_count": hdr_fields[12],
        "expert_table_offset": hdr_fields[13],
        "expert_extent_count": hdr_fields[14],
        "dense_region_offset": hdr_fields[15],
        "dense_region_size": hdr_fields[16],
        "expert_region_offset": hdr_fields[17],
        "expert_region_size": hdr_fields[18],
        "ple_table_offset": hdr_fields[19],
        "ple_extent_count": hdr_fields[20],
        "ple_region_offset": hdr_fields[21],
        "ple_region_size": hdr_fields[22],
        "file_size": hdr_fields[23],
    }
    kv_blob = data[hdr["kv_blob_offset"] : hdr["kv_blob_offset"] + hdr["kv_blob_size"]]
    kv = parse_gguf_kv(kv_blob, hdr["kv_count"])
    dense = {}
    for i in range(hdr["dense_tensor_count"]):
        off = hdr["dense_table_offset"] + i * DENSE_ENTRY_SIZE
        raw = struct.unpack_from(DENSE_ENTRY_FMT, data, off)
        name = raw[0].split(b"\x00", 1)[0].decode("utf-8")
        n_dims = raw[1]
        dtype = raw[2]
        dims = list(raw[3:7])
        region_offset = raw[7]
        byte_size = raw[8]
        abs_off = hdr["dense_region_offset"] + region_offset
        payload = data[abs_off : abs_off + byte_size]
        dense[name] = {
            "n_dims": n_dims,
            "type": dtype,
            "dims": dims,
            "region_offset": region_offset,
            "byte_size": byte_size,
            "payload": payload,
        }
    return hdr, kv, dense, data


def make_synthetic_checkpoint(
    root: Path,
    *,
    num_layers: int = 2,
    hidden: int = 64,
    intermediate: int = 128,
    dtype: str = "BF16",
    nested_dflash_config: bool = False,
) -> Tuple[Path, Dict[str, np.ndarray]]:
    rng = np.random.default_rng(42)
    cfg = {
        "model_type": "qwen3",
        "architectures": ["DFlash2DraftModel"],
        "num_hidden_layers": num_layers,
        "hidden_size": hidden,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": hidden // 4,
        "intermediate_size": intermediate,
        "vocab_size": 248320,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
    }
    dflash_meta = {
        "block_size": 8,
        "mask_token_id": 248077,
        "target_layer_ids": [1, 6, 11, 16, 22, 27, 32, 37],
        "conv_kernel_size": 2,
        "selector_top_k": 16,
        "selector_rank": 256,
    }
    if nested_dflash_config:
        cfg["dflash_config"] = dflash_meta
    else:
        cfg.update(dflash_meta)

    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    raw_f32: Dict[str, np.ndarray] = {}
    st_tensors: Dict[str, Tuple[str, np.ndarray]] = {}

    def add(name: str, shape: Tuple[int, ...], dt: str = dtype) -> None:
        arr = (rng.standard_normal(shape) * 0.05).astype(np.float32)
        raw_f32[name] = arr
        st_tensors[name] = (dt, arr)

    add("fc.weight", (hidden, hidden * 2))
    add("hidden_norm.weight", (hidden,))
    add("norm.weight", (hidden,))
    add("selector.A", (hidden, 32))
    add("selector.B", (hidden, 32))
    add("selector.H", (hidden, hidden))

    for i in range(num_layers):
        p = f"layers.{i}"
        add(f"{p}.input_layernorm.weight", (hidden,))
        add(f"{p}.post_attention_layernorm.weight", (hidden,))
        add(f"{p}.self_attn.q_proj.weight", (hidden, hidden))
        add(f"{p}.self_attn.k_proj.weight", (hidden // 2, hidden))
        add(f"{p}.self_attn.v_proj.weight", (hidden // 2, hidden))
        add(f"{p}.self_attn.o_proj.weight", (hidden, hidden))
        add(f"{p}.self_attn.q_norm.weight", (hidden // 4,))
        add(f"{p}.self_attn.k_norm.weight", (hidden // 4,))
        add(f"{p}.self_attn.dyn_conv.kernel", (4, 2))
        add(f"{p}.mlp.gate_proj.weight", (intermediate, hidden))
        add(f"{p}.mlp.up_proj.weight", (intermediate, hidden))
        add(f"{p}.mlp.down_proj.weight", (hidden, intermediate))
        add(f"{p}.mlp.conv_gate.weight", (hidden, 2))

    write_safetensors(root / "model.safetensors", st_tensors)
    return root, raw_f32


class TestConvertDFlash2Pack(unittest.TestCase):
    def test_f16_metadata_and_header_integrity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "ckpt"
            ckpt.mkdir()
            make_synthetic_checkpoint(ckpt)
            out = Path(td) / "dflash2-f16.m1pack"

            conv.convert_checkpoint(ckpt, out, quant="f16")
            hdr, kv, dense, data = parse_m1pack(out)

            self.assertEqual(hdr["magic"], b"M1PK")
            self.assertEqual(hdr["format_version"], 2)
            self.assertEqual(hdr["architecture"], "dflash2")
            self.assertEqual(hdr["layer_count"], 2)
            self.assertEqual(hdr["expert_count"], 0)
            self.assertEqual(hdr["expert_extent_count"], 0)
            self.assertEqual(hdr["ple_extent_count"], 0)
            self.assertEqual(hdr["file_size"], len(data))
            self.assertEqual(hdr["kv_blob_offset"] % PAGE_SIZE, 0)
            self.assertEqual(hdr["dense_table_offset"] % PAGE_SIZE, 0)
            self.assertEqual(hdr["dense_region_offset"] % PAGE_SIZE, 0)
            self.assertEqual(hdr["dense_region_size"] % PAGE_SIZE, 0)

            self.assertEqual(kv["general.architecture"], "dflash2")
            self.assertEqual(kv["dflash2.model_type"], "qwen3")
            self.assertEqual(kv["dflash2.block_size"], 8)
            self.assertEqual(kv["dflash2.mask_token_id"], 248077)
            self.assertEqual(
                kv["dflash2.target_layer_ids"], [1, 6, 11, 16, 22, 27, 32, 37]
            )
            self.assertEqual(kv["dflash2.conv_kernel_size"], 2)
            self.assertEqual(kv["dflash2.selector_top_k"], 16)
            self.assertEqual(kv["dflash2.selector_rank"], 256)
            self.assertEqual(kv["dflash2.block_count"], 2)
            self.assertEqual(kv["dflash2.embedding_length"], 64)
            self.assertEqual(kv["dflash2.attention.head_count"], 4)
            self.assertEqual(kv["dflash2.attention.head_count_kv"], 2)
            self.assertEqual(kv["dflash2.quantization"], "f16")

            self.assertIn("fc.weight", dense)
            self.assertIn("selector.A", dense)
            self.assertIn("layers.0.self_attn.q_proj.weight", dense)
            # GGML dims are reversed from safetensors shape (out=64, in=128) -> [128, 64, 1, 1]
            self.assertEqual(dense["fc.weight"]["dims"], [128, 64, 1, 1])

    def test_q8_0_precision_rules_and_fidelity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "ckpt"
            ckpt.mkdir()
            _, raw_f32 = make_synthetic_checkpoint(ckpt, dtype="BF16")
            out = Path(td) / "dflash2-q8.m1pack"

            summary = conv.convert_checkpoint(ckpt, out, quant="q8_0")
            hdr, kv, dense, data = parse_m1pack(out)

            self.assertEqual(kv["dflash2.quantization"], "q8_0")
            self.assertEqual(hdr["checksum"], conv.xxhash64(
                data[:16] + b"\x00" * 8 + data[24:192]
                + data[hdr["dense_table_offset"] : hdr["dense_table_offset"] + hdr["dense_tensor_count"] * DENSE_ENTRY_SIZE],
                seed=0,
            ))

            quantized_names = {
                "layers.0.self_attn.q_proj.weight",
                "layers.0.self_attn.k_proj.weight",
                "layers.0.self_attn.v_proj.weight",
                "layers.0.self_attn.o_proj.weight",
                "layers.0.mlp.gate_proj.weight",
                "layers.0.mlp.up_proj.weight",
                "layers.0.mlp.down_proj.weight",
                "layers.1.self_attn.q_proj.weight",
                "layers.1.self_attn.k_proj.weight",
                "layers.1.self_attn.v_proj.weight",
                "layers.1.self_attn.o_proj.weight",
                "layers.1.mlp.gate_proj.weight",
                "layers.1.mlp.up_proj.weight",
                "layers.1.mlp.down_proj.weight",
            }
            self.assertEqual(summary["quantized_count"], len(quantized_names))

            for name, entry in dense.items():
                self.assertEqual(entry["region_offset"] % 32, 0, f"{name} unaligned")
                if name in quantized_names:
                    self.assertEqual(entry["type"], GGML_TYPE_Q8_0, f"{name} should be Q8_0")
                    orig = raw_f32[name]
                    recon = conv.dequantize_q8_0(entry["payload"], orig.shape)
                    rmse = float(np.sqrt(np.mean((recon - orig) ** 2)))
                    self.assertLess(rmse, 0.002, f"Q8_0 RMSE too high for {name}: {rmse}")
                else:
                    self.assertEqual(entry["type"], GGML_TYPE_BF16, f"{name} must stay BF16")

    def test_q4_0_precision_rules_and_fidelity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "ckpt"
            ckpt.mkdir()
            _, raw_f32 = make_synthetic_checkpoint(ckpt, dtype="BF16")
            out_q8 = Path(td) / "dflash2-q8.m1pack"
            out_q4 = Path(td) / "dflash2-q4.m1pack"

            conv.convert_checkpoint(ckpt, out_q8, quant="q8_0")
            conv.convert_checkpoint(ckpt, out_q4, quant="q4_0")
            _, kv, dense, _ = parse_m1pack(out_q4)
            _, _, dense_q8, _ = parse_m1pack(out_q8)

            self.assertEqual(kv["dflash2.quantization"], "q4_0")
            q_name = "layers.0.self_attn.q_proj.weight"
            self.assertEqual(dense[q_name]["type"], GGML_TYPE_Q4_0)
            self.assertLess(dense[q_name]["byte_size"], dense_q8[q_name]["byte_size"])

            orig = raw_f32[q_name]
            recon = conv.dequantize_q4_0(dense[q_name]["payload"], orig.shape)
            rmse = float(np.sqrt(np.mean((recon - orig) ** 2)))
            self.assertLess(rmse, 0.02, f"Q4_0 RMSE too high for {q_name}: {rmse}")

            for sensitive in (
                "fc.weight",
                "hidden_norm.weight",
                "norm.weight",
                "selector.A",
                "selector.B",
                "selector.H",
                "layers.0.self_attn.q_norm.weight",
                "layers.0.self_attn.k_norm.weight",
                "layers.0.self_attn.dyn_conv.kernel",
                "layers.0.mlp.conv_gate.weight",
            ):
                self.assertEqual(dense[sensitive]["type"], GGML_TYPE_BF16, sensitive)

    def test_sharded_checkpoint_and_nested_dflash_config(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "sharded"
            ckpt.mkdir()
            make_synthetic_checkpoint(ckpt, nested_dflash_config=True)

            # Split single model.safetensors into two shards with index json
            single = ckpt / "model.safetensors"
            raw = single.read_bytes()
            (hdr_len,) = struct.unpack_from("<Q", raw, 0)
            hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
            base = 8 + hdr_len
            names = sorted(hdr.keys())
            mid = len(names) // 2

            weight_map = {}
            for shard_idx, subset in enumerate((names[:mid], names[mid:])):
                shard_name = f"model-0000{shard_idx + 1}-of-00002.safetensors"
                sub_tensors = {}
                for n in subset:
                    m = hdr[n]
                    blob = raw[base + m["data_offsets"][0] : base + m["data_offsets"][1]]
                    if m["dtype"] == "BF16":
                        arr = conv.bf16_bytes_to_f32(blob, m["shape"])
                    elif m["dtype"] == "F16":
                        arr = np.frombuffer(blob, dtype="<f2").reshape(m["shape"]).astype(np.float32)
                    else:
                        arr = np.frombuffer(blob, dtype="<f4").reshape(m["shape"])
                    sub_tensors[n] = (m["dtype"], arr)
                    weight_map[n] = shard_name
                write_safetensors(ckpt / shard_name, sub_tensors)
            single.unlink()
            (ckpt / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
            )

            out = Path(td) / "sharded-q8.m1pack"
            summary = conv.convert_checkpoint(ckpt, out, quant="q8_0")
            _, kv, dense, _ = parse_m1pack(out)

            self.assertEqual(summary["tensor_count"], len(names))
            self.assertEqual(len(dense), len(names))
            self.assertEqual(kv["dflash2.block_size"], 8)
            self.assertEqual(kv["dflash2.mask_token_id"], 248077)
            self.assertEqual(kv["dflash2.conv_kernel_size"], 2)
            self.assertEqual(kv["dflash2.selector_top_k"], 16)
            self.assertEqual(kv["dflash2.selector_rank"], 256)

    def test_f32_sensitive_tensor_casts_to_f16(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "f32_ckpt"
            ckpt.mkdir()
            make_synthetic_checkpoint(ckpt, dtype="F32")
            out = Path(td) / "dflash2-f32-to-q8.m1pack"
            conv.convert_checkpoint(ckpt, out, quant="q8_0")
            _, _, dense, _ = parse_m1pack(out)
            self.assertEqual(dense["fc.weight"]["type"], GGML_TYPE_F16)
            self.assertEqual(dense["layers.0.self_attn.q_proj.weight"]["type"], GGML_TYPE_Q8_0)

    def test_cli_invocation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "ckpt"
            ckpt.mkdir()
            make_synthetic_checkpoint(ckpt)
            out = Path(td) / "cli.m1pack"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_DIR / "convert_dflash2_pack.py"),
                    "--input",
                    str(ckpt),
                    "--output",
                    str(out),
                    "--quant",
                    "q8_0",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            info = json.loads(proc.stdout)
            self.assertEqual(info["quant"], "q8_0")
            self.assertTrue(out.exists())
            hdr, _, _, _ = parse_m1pack(out)
            self.assertEqual(hdr["magic"], b"M1PK")

    def test_xxhash64_empty_and_known_vector(self) -> None:
        # Official xxHash64 reference vectors (seed=0)
        self.assertEqual(conv.xxhash64(b"", 0), 0xEF46DB3751D8E999)
        self.assertEqual(
            conv.xxhash64(b"Nobody inspects the spammish repetition", 0),
            0xFBCEA83C8A378BF1,
        )


if __name__ == "__main__":
    unittest.main()
