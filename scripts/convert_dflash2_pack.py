#!/usr/bin/env python3
"""Convert Hugging Face DFlash 2 safetensors checkpoints into .m1pack v2 files.

Zero external dependencies beyond Python stdlib and NumPy.
Supports:
  - incoai/Qwen3.6-35B-A3B-DFlash2
  - incoai/Qwen4-35B-A3B-DFlash2 / RadixArk/Qwen4-35B-A3B-Dflash2
  - Single-file model.safetensors or sharded model.safetensors.index.json

Quantization policy (--quant q8_0|q4_0|f16):
  - Only dense 2D attention (q/k/v/o/qkv) and MLP (gate/up/down/gate_up)
    projections are quantized to Q8_0 or Q4_0.
  - Dynamic-conv kernels, norms, fc projections, selector matrices (A, B, H),
    and 1D/other tensors remain in FP16/BF16 (preserving source BF16 when
    available).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# .m1pack v2 constants (must match src/weights/weight_pack.hpp/.cpp)
# ---------------------------------------------------------------------------
M1PACK_MAGIC = b"M1PK"
M1PACK_FORMAT_VERSION = 2
M1PACK_PAGE_SIZE = 16384
DENSE_TENSOR_ALIGNMENT = 32

M1PACK_HEADER_FMT = "<4sIIIQ32sIIQQQQQQQQQQQQQQQQ"
M1PACK_DENSE_ENTRY_FMT = "<128sII4QQQ"
assert struct.calcsize(M1PACK_HEADER_FMT) == 192
assert struct.calcsize(M1PACK_DENSE_ENTRY_FMT) == 184

# GgmlType enum values (src/weights/include/m1infer/weights/gguf.hpp)
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30

# GgufKvType enum values
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10

VALID_QUANTS = ("q8_0", "q4_0", "f16")

# ---------------------------------------------------------------------------
# xxHash64 (exact mirror of src/weights/xxhash64.cpp)
# ---------------------------------------------------------------------------
_MASK64 = 0xFFFFFFFFFFFFFFFF
_PRIME1 = 0x9E3779B185EBCA87
_PRIME2 = 0xC2B2AE3D27D4EB4F
_PRIME3 = 0x165667B19E3779F9
_PRIME4 = 0x85EBCA77C2B2AE63
_PRIME5 = 0x27D4EB2F165667C5


def _rotl64(x: int, r: int) -> int:
    x &= _MASK64
    return ((x << r) | (x >> (64 - r))) & _MASK64


def _xxh_round(acc: int, inp: int) -> int:
    acc = (acc + inp * _PRIME2) & _MASK64
    acc = _rotl64(acc, 31)
    return (acc * _PRIME1) & _MASK64


def _xxh_merge_round(acc: int, val: int) -> int:
    val = _xxh_round(0, val)
    acc ^= val
    return (acc * _PRIME1 + _PRIME4) & _MASK64


def _xxh_avalanche(h: int) -> int:
    h &= _MASK64
    h ^= h >> 33
    h = (h * _PRIME2) & _MASK64
    h ^= h >> 29
    h = (h * _PRIME3) & _MASK64
    h ^= h >> 32
    return h


def xxhash64(data: bytes, seed: int = 0) -> int:
    length = len(data)
    pos = 0
    if length >= 32:
        v1 = (seed + _PRIME1 + _PRIME2) & _MASK64
        v2 = (seed + _PRIME2) & _MASK64
        v3 = seed & _MASK64
        v4 = (seed - _PRIME1) & _MASK64
        limit = length - 32
        while pos <= limit:
            a, b, c, d = struct.unpack_from("<4Q", data, pos)
            v1 = _xxh_round(v1, a)
            v2 = _xxh_round(v2, b)
            v3 = _xxh_round(v3, c)
            v4 = _xxh_round(v4, d)
            pos += 32
        h = (
            _rotl64(v1, 1)
            + _rotl64(v2, 7)
            + _rotl64(v3, 12)
            + _rotl64(v4, 18)
        ) & _MASK64
        h = _xxh_merge_round(h, v1)
        h = _xxh_merge_round(h, v2)
        h = _xxh_merge_round(h, v3)
        h = _xxh_merge_round(h, v4)
    else:
        h = (seed + _PRIME5) & _MASK64

    h = (h + length) & _MASK64

    while pos + 8 <= length:
        (k1,) = struct.unpack_from("<Q", data, pos)
        h ^= _xxh_round(0, k1)
        h = (_rotl64(h, 27) * _PRIME1 + _PRIME4) & _MASK64
        pos += 8

    if pos + 4 <= length:
        (k1,) = struct.unpack_from("<I", data, pos)
        h ^= (k1 * _PRIME1) & _MASK64
        h = (_rotl64(h, 23) * _PRIME2 + _PRIME3) & _MASK64
        pos += 4

    while pos < length:
        h ^= (data[pos] * _PRIME5) & _MASK64
        h = (_rotl64(h, 11) * _PRIME1) & _MASK64
        pos += 1

    return _xxh_avalanche(h)


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


# ---------------------------------------------------------------------------
# GGUF v3 KV blob encoding
# ---------------------------------------------------------------------------
def _encode_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _encode_kv_entry(key: str, kv_type: int, value: Any) -> bytes:
    out = bytearray(_encode_gguf_str(key))
    out.extend(struct.pack("<I", kv_type))
    if kv_type == GGUF_TYPE_UINT32:
        out.extend(struct.pack("<I", int(value)))
    elif kv_type == GGUF_TYPE_INT32:
        out.extend(struct.pack("<i", int(value)))
    elif kv_type == GGUF_TYPE_FLOAT32:
        out.extend(struct.pack("<f", float(value)))
    elif kv_type == GGUF_TYPE_BOOL:
        out.extend(struct.pack("<B", 1 if value else 0))
    elif kv_type == GGUF_TYPE_STRING:
        out.extend(_encode_gguf_str(str(value)))
    elif kv_type == GGUF_TYPE_UINT64:
        out.extend(struct.pack("<Q", int(value)))
    elif kv_type == GGUF_TYPE_ARRAY:
        elem_type, items = value
        out.extend(struct.pack("<IQ", elem_type, len(items)))
        for item in items:
            if elem_type == GGUF_TYPE_UINT32:
                out.extend(struct.pack("<I", int(item)))
            elif elem_type == GGUF_TYPE_INT32:
                out.extend(struct.pack("<i", int(item)))
            elif elem_type == GGUF_TYPE_FLOAT32:
                out.extend(struct.pack("<f", float(item)))
            elif elem_type == GGUF_TYPE_STRING:
                out.extend(_encode_gguf_str(str(item)))
            else:
                raise ValueError(f"Unsupported GGUF array element type: {elem_type}")
    else:
        raise ValueError(f"Unsupported GGUF KV type: {kv_type}")
    return bytes(out)


def encode_kv_blob(entries: Sequence[Tuple[str, int, Any]]) -> bytes:
    return b"".join(_encode_kv_entry(k, t, v) for k, t, v in entries)


# ---------------------------------------------------------------------------
# Dtype conversion & GGML quantization
# ---------------------------------------------------------------------------
def bf16_bytes_to_f32(raw: bytes, shape: Sequence[int]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << 16
    return u32.view("<f4").reshape(shape)


def decode_safetensors_to_f32(raw: bytes, dtype_str: str, shape: Sequence[int]) -> np.ndarray:
    if dtype_str == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).astype(np.float32, copy=False)
    if dtype_str == "F16":
        return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
    if dtype_str == "BF16":
        return bf16_bytes_to_f32(raw, shape)
    raise ValueError(f"Unsupported safetensors dtype: {dtype_str}")


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    u32 = np.ascontiguousarray(arr, dtype="<f4").view(np.uint32)
    rounding = ((u32 >> 16) & 1) + 0x7FFF
    bf16 = ((u32 + rounding) >> 16).astype("<u2")
    return bf16.tobytes()


def quantize_q8_0(arr_f32: np.ndarray) -> bytes:
    """Quantize a float32 array to GGML block_q8_0 (block=32, 34 bytes/block)."""
    flat = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(-1)
    if flat.size % 32 != 0:
        raise ValueError(f"Q8_0 requires element count divisible by 32, got {flat.size}")
    blocks = flat.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    scales = (amax / 127.0).astype("<f2")
    scales_f32 = scales.astype(np.float32)
    inv_scales = np.where(scales_f32 != 0.0, 1.0 / scales_f32, 0.0)
    qs = np.rint(blocks * inv_scales[:, None])
    qs = np.clip(qs, -127, 127).astype(np.int8)

    n_blocks = blocks.shape[0]
    out = np.empty((n_blocks, 34), dtype=np.uint8)
    out[:, :2] = scales.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def dequantize_q8_0(raw: bytes, shape: Sequence[int]) -> np.ndarray:
    """Dequantize GGML block_q8_0 bytes back to float32."""
    n_blocks = len(raw) // 34
    if n_blocks * 34 != len(raw):
        raise ValueError(f"Q8_0 byte size {len(raw)} not divisible by 34")
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 34)
    scales = np.ascontiguousarray(buf[:, :2]).view("<f2").reshape(n_blocks, 1).astype(np.float32)
    qs = buf[:, 2:].view(np.int8).astype(np.float32)
    return (qs * scales).reshape(shape)


def quantize_q4_0(arr_f32: np.ndarray) -> bytes:
    """Quantize a float32 array to GGML block_q4_0 (block=32, 18 bytes/block).

    Layout: half scale (2 bytes LE) + 16 packed bytes where byte i holds:
      low nibble  = q[i]      + 8  (for i in 0..15)
      high nibble = q[i + 16] + 8  (for i in 0..15)
    """
    flat = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(-1)
    if flat.size % 32 != 0:
        raise ValueError(f"Q4_0 requires element count divisible by 32, got {flat.size}")
    blocks = flat.reshape(-1, 32)
    # Match llama.cpp Q4_0 signed max convention: d = max_abs_signed / -8
    idx_max = np.argmax(np.abs(blocks), axis=1)
    max_signed = blocks[np.arange(blocks.shape[0]), idx_max]
    d_f32 = max_signed / -8.0
    scales = d_f32.astype("<f2")
    scales_f32 = scales.astype(np.float32)
    inv_d = np.where(scales_f32 != 0.0, 1.0 / scales_f32, 0.0)
    # Map x * inv_d + 8.5 -> uint8 clamped to [0, 15]
    q = np.floor(blocks * inv_d[:, None] + 8.5)
    q = np.clip(q, 0, 15).astype(np.uint8)
    packed = (q[:, :16] | (q[:, 16:] << 4)).astype(np.uint8)

    n_blocks = blocks.shape[0]
    out = np.empty((n_blocks, 18), dtype=np.uint8)
    out[:, :2] = scales.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:] = packed
    return out.tobytes()


def dequantize_q4_0(raw: bytes, shape: Sequence[int]) -> np.ndarray:
    """Dequantize GGML block_q4_0 bytes back to float32."""
    n_blocks = len(raw) // 18
    if n_blocks * 18 != len(raw):
        raise ValueError(f"Q4_0 byte size {len(raw)} not divisible by 18")
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 18)
    scales = np.ascontiguousarray(buf[:, :2]).view("<f2").reshape(n_blocks, 1).astype(np.float32)
    packed = buf[:, 2:]
    lo = (packed & 0x0F).astype(np.float32) - 8.0
    hi = ((packed >> 4) & 0x0F).astype(np.float32) - 8.0
    vals = np.concatenate([lo, hi], axis=1)
    return (vals * scales).reshape(shape)


# ---------------------------------------------------------------------------
# Tensor precision classification
# ---------------------------------------------------------------------------
_QUANTIZABLE_RE = re.compile(
    r"(?:^|\.)(?:self_attn|attn|attention)\.(?:q_proj|k_proj|v_proj|o_proj|qkv_proj)\.weight$"
    r"|(?:^|\.)(?:mlp|feed_forward|ffn)\.(?:gate_proj|up_proj|down_proj|gate_up_proj)\.weight$"
    r"|(?:^|\.)(?:attn_q|attn_k|attn_v|attn_output|ffn_gate|ffn_up|ffn_down)\.weight$"
)

_NEVER_QUANTIZE_RE = re.compile(
    r"(?:^|[._])(?:conv|kernel|norm|ln|fc|selector|codebook|pair|path|hidden_proj|embed|lm_head)(?:$|[._])",
    re.IGNORECASE,
)


def should_quantize_tensor(name: str, shape: Sequence[int], quant: str) -> bool:
    """Return True only for dense 2D attention/MLP projection weights."""
    if quant == "f16":
        return False
    if len(shape) != 2:
        return False
    n_elem = int(shape[0]) * int(shape[1])
    if n_elem == 0 or n_elem % 32 != 0:
        return False
    if _NEVER_QUANTIZE_RE.search(name):
        return False
    return bool(_QUANTIZABLE_RE.search(name))


# ---------------------------------------------------------------------------
# Safetensors loading (single file or sharded index)
# ---------------------------------------------------------------------------
def _open_safetensors_manifest(checkpoint_dir: Path) -> List[Tuple[str, Path, Dict[str, Any]]]:
    """Return list of (tensor_name, shard_path, meta_dict_with_data_offset)."""
    index_path = checkpoint_dir / "model.safetensors.index.json"
    if index_path.exists():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map: Dict[str, str] = index_data["weight_map"]
        shard_names = sorted(set(weight_map.values()))
        shard_paths = [checkpoint_dir / s for s in shard_names]
    else:
        single = checkpoint_dir / "model.safetensors"
        if single.exists():
            shard_paths = [single]
        else:
            candidates = sorted(checkpoint_dir.glob("*.safetensors"))
            if not candidates:
                raise FileNotFoundError(f"No .safetensors files found in {checkpoint_dir}")
            shard_paths = candidates

    entries: List[Tuple[str, Path, Dict[str, Any]]] = []
    for sp in shard_paths:
        with open(sp, "rb") as f:
            (hdr_len,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(hdr_len).decode("utf-8"))
        base_offset = 8 + hdr_len
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            entries.append(
                (
                    name,
                    sp,
                    {
                        "dtype": meta["dtype"],
                        "shape": [int(d) for d in meta["shape"]],
                        "abs_start": base_offset + int(meta["data_offsets"][0]),
                        "abs_end": base_offset + int(meta["data_offsets"][1]),
                    },
                )
            )
    entries.sort(key=lambda item: item[0])
    return entries


# ---------------------------------------------------------------------------
# Metadata extraction from config.json
# ---------------------------------------------------------------------------
def _lookup_meta(cfg: Dict[str, Any], key: str, default: Any = None) -> Any:
    if key in cfg:
        return cfg[key]
    nested = cfg.get("dflash_config")
    if isinstance(nested, dict) and key in nested:
        return nested[key]
    return default


def build_metadata_kv(cfg: Dict[str, Any], arch: str, quant: str) -> List[Tuple[str, int, Any]]:
    kv: List[Tuple[str, int, Any]] = [
        ("general.architecture", GGUF_TYPE_STRING, arch),
        ("dflash2.quantization", GGUF_TYPE_STRING, quant),
    ]

    model_type = cfg.get("model_type")
    if model_type is not None:
        kv.append(("dflash2.model_type", GGUF_TYPE_STRING, str(model_type)))

    u32_keys = [
        ("block_size", "dflash2.block_size", None),
        ("mask_token_id", "dflash2.mask_token_id", None),
        ("conv_kernel_size", "dflash2.conv_kernel_size", 2),
        ("selector_top_k", "dflash2.selector_top_k", 16),
        ("selector_rank", "dflash2.selector_rank", 256),
        ("num_hidden_layers", "dflash2.block_count", None),
        ("hidden_size", "dflash2.embedding_length", None),
        ("num_attention_heads", "dflash2.attention.head_count", None),
        ("num_key_value_heads", "dflash2.attention.head_count_kv", None),
        ("intermediate_size", "dflash2.feed_forward_length", None),
        ("vocab_size", "dflash2.vocab_size", None),
        ("sliding_window", "dflash2.sliding_window", None),
    ]
    for src_key, dst_key, default in u32_keys:
        val = _lookup_meta(cfg, src_key, default)
        if val is not None:
            kv.append((dst_key, GGUF_TYPE_UINT32, int(val)))

    # head_dim: explicit or derived from hidden_size / num_attention_heads
    head_dim = _lookup_meta(cfg, "head_dim", None)
    if head_dim is None:
        hidden = _lookup_meta(cfg, "hidden_size", None)
        n_heads = _lookup_meta(cfg, "num_attention_heads", None)
        if hidden is not None and n_heads:
            head_dim = int(hidden) // int(n_heads)
    if head_dim is not None:
        kv.append(("dflash2.attention.key_length", GGUF_TYPE_UINT32, int(head_dim)))

    target_layer_ids = _lookup_meta(cfg, "target_layer_ids", None)
    if target_layer_ids is not None:
        kv.append(
            (
                "dflash2.target_layer_ids",
                GGUF_TYPE_ARRAY,
                (GGUF_TYPE_UINT32, [int(x) for x in target_layer_ids]),
            )
        )

    f32_keys = [
        ("rms_norm_eps", "dflash2.attention.layer_norm_rms_epsilon"),
        ("rope_theta", "dflash2.rope.freq_base"),
    ]
    for src_key, dst_key in f32_keys:
        val = _lookup_meta(cfg, src_key, None)
        if val is None and src_key == "rope_theta" and isinstance(cfg.get("rope_parameters"), dict):
            val = cfg["rope_parameters"].get("rope_theta")
        if val is not None:
            kv.append((dst_key, GGUF_TYPE_FLOAT32, float(val)))

    is_causal = _lookup_meta(cfg, "is_causal", None)
    if is_causal is not None:
        kv.append(("dflash2.is_causal", GGUF_TYPE_UINT32, 1 if bool(is_causal) else 0))

    return kv


# ---------------------------------------------------------------------------
# Pack writer
# ---------------------------------------------------------------------------
def _ggml_dims(shape: Sequence[int]) -> Tuple[int, List[int]]:
    n_dims = len(shape)
    if n_dims == 0 or n_dims > 4:
        raise ValueError(f"Unsupported tensor rank {n_dims} for shape {shape}")
    # GGML stores innermost dimension first (reversed from PyTorch/safetensors)
    rev = [int(d) for d in reversed(shape)]
    while len(rev) < 4:
        rev.append(1)
    return n_dims, rev


def _encode_tensor_payload(
    name: str,
    raw: bytes,
    src_dtype: str,
    shape: Sequence[int],
    quant: str,
) -> Tuple[int, bytes]:
    if should_quantize_tensor(name, shape, quant):
        arr_f32 = decode_safetensors_to_f32(raw, src_dtype, shape)
        if quant == "q8_0":
            return GGML_TYPE_Q8_0, quantize_q8_0(arr_f32)
        if quant == "q4_0":
            return GGML_TYPE_Q4_0, quantize_q4_0(arr_f32)

    # Non-quantized tensor: preserve BF16/F16; cast F32 to F16.
    if src_dtype == "BF16":
        return GGML_TYPE_BF16, raw
    if src_dtype == "F16":
        return GGML_TYPE_F16, raw
    if src_dtype == "F32":
        arr_f32 = decode_safetensors_to_f32(raw, src_dtype, shape)
        return GGML_TYPE_F16, arr_f32.astype("<f2").tobytes()
    raise ValueError(f"Unsupported tensor dtype '{src_dtype}' for {name}")


def _infer_layer_count(cfg: Dict[str, Any], names: Iterable[str]) -> int:
    val = _lookup_meta(cfg, "num_hidden_layers", None)
    if val is not None:
        return int(val)
    max_layer = -1
    pat = re.compile(r"(?:^|\.)(?:layers|blk)\.(\d+)\.")
    for name in names:
        m = pat.search(name)
        if m:
            max_layer = max(max_layer, int(m.group(1)))
    return max_layer + 1 if max_layer >= 0 else 0


def convert_checkpoint(
    checkpoint_dir: Path,
    output_path: Path,
    *,
    quant: str = "q8_0",
    arch: str = "dflash2",
) -> Dict[str, Any]:
    if quant not in VALID_QUANTS:
        raise ValueError(f"Unsupported quant '{quant}' (expected one of {VALID_QUANTS})")
    arch_bytes = arch.encode("utf-8")
    if len(arch_bytes) >= 32:
        raise ValueError(f"Architecture name exceeds 31 bytes: {arch}")

    cfg_path = checkpoint_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config.json in {checkpoint_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    manifest = _open_safetensors_manifest(checkpoint_dir)
    layer_count = _infer_layer_count(cfg, (name for name, _, _ in manifest))

    kv_entries = build_metadata_kv(cfg, arch=arch, quant=quant)
    kv_blob = encode_kv_blob(kv_entries)

    # Convert tensors and build dense table
    dense_table_bytes = bytearray()
    dense_payload_chunks: List[Tuple[int, bytes]] = []
    dense_cursor = 0
    quantized_count = 0
    preserved_count = 0

    for name, shard_path, meta in manifest:
        name_bytes = name.encode("utf-8")
        if len(name_bytes) >= 128:
            raise ValueError(f"Tensor name exceeds 127 bytes: {name}")

        with open(shard_path, "rb") as f:
            f.seek(meta["abs_start"])
            raw = f.read(meta["abs_end"] - meta["abs_start"])

        ggml_type, payload = _encode_tensor_payload(
            name=name,
            raw=raw,
            src_dtype=meta["dtype"],
            shape=meta["shape"],
            quant=quant,
        )
        if ggml_type in (GGML_TYPE_Q8_0, GGML_TYPE_Q4_0):
            quantized_count += 1
        else:
            preserved_count += 1

        dense_cursor = _align_up(dense_cursor, DENSE_TENSOR_ALIGNMENT)
        region_offset = dense_cursor
        byte_size = len(payload)
        dense_cursor += byte_size

        n_dims, dims = _ggml_dims(meta["shape"])
        padded_name = name_bytes.ljust(128, b"\x00")
        dense_table_bytes.extend(
            struct.pack(
                M1PACK_DENSE_ENTRY_FMT,
                padded_name,
                n_dims,
                ggml_type,
                dims[0],
                dims[1],
                dims[2],
                dims[3],
                region_offset,
                byte_size,
            )
        )
        dense_payload_chunks.append((region_offset, payload))

    # Plan layout offsets matching src/weights/weight_pack.cpp
    kv_blob_offset = M1PACK_PAGE_SIZE
    kv_blob_size = len(kv_blob)
    dense_table_offset = _align_up(kv_blob_offset + kv_blob_size, M1PACK_PAGE_SIZE)
    expert_table_offset = dense_table_offset + len(dense_table_bytes)
    ple_table_offset = expert_table_offset
    dense_region_offset = _align_up(ple_table_offset, M1PACK_PAGE_SIZE)
    dense_region_size = _align_up(dense_cursor, M1PACK_PAGE_SIZE)
    expert_region_offset = _align_up(dense_region_offset + dense_region_size, M1PACK_PAGE_SIZE)
    ple_region_offset = expert_region_offset
    total_file_size = ple_region_offset

    arch_padded = arch_bytes.ljust(32, b"\x00")
    hdr_zero = struct.pack(
        M1PACK_HEADER_FMT,
        M1PACK_MAGIC,
        M1PACK_FORMAT_VERSION,
        0,  # flags
        0,  # reserved0
        0,  # checksum (zeroed for hashing)
        arch_padded,
        layer_count,
        0,  # expert_count
        len(kv_entries),
        kv_blob_offset,
        kv_blob_size,
        dense_table_offset,
        len(manifest),
        expert_table_offset,
        0,  # expert_extent_count
        dense_region_offset,
        dense_region_size,
        expert_region_offset,
        0,  # expert_region_size
        ple_table_offset,
        0,  # ple_extent_count
        ple_region_offset,
        0,  # ple_region_size
        total_file_size,
    )
    checksum = xxhash64(hdr_zero + bytes(dense_table_bytes), seed=0)
    hdr = struct.pack(
        M1PACK_HEADER_FMT,
        M1PACK_MAGIC,
        M1PACK_FORMAT_VERSION,
        0,
        0,
        checksum,
        arch_padded,
        layer_count,
        0,
        len(kv_entries),
        kv_blob_offset,
        kv_blob_size,
        dense_table_offset,
        len(manifest),
        expert_table_offset,
        0,
        dense_region_offset,
        dense_region_size,
        expert_region_offset,
        0,
        ple_table_offset,
        0,
        ple_region_offset,
        0,
        total_file_size,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f"{output_path.name}.tmp-{os.getpid()}")
    with open(tmp_path, "wb") as f:
        # 1. Header page
        f.write(hdr)
        f.write(b"\x00" * (M1PACK_PAGE_SIZE - len(hdr)))

        # 2. KV blob + padding to dense_table_offset
        f.write(kv_blob)
        f.write(b"\x00" * (dense_table_offset - (kv_blob_offset + kv_blob_size)))

        # 3. Dense tensor table + padding to dense_region_offset
        f.write(dense_table_bytes)
        f.write(b"\x00" * (dense_region_offset - (ple_table_offset)))

        # 4. Pinned dense region
        written = 0
        for region_offset, payload in dense_payload_chunks:
            if region_offset > written:
                f.write(b"\x00" * (region_offset - written))
                written = region_offset
            f.write(payload)
            written += len(payload)
        if dense_region_size > written:
            f.write(b"\x00" * (dense_region_size - written))

    os.replace(tmp_path, output_path)
    return {
        "output_path": str(output_path),
        "quant": quant,
        "layer_count": layer_count,
        "tensor_count": len(manifest),
        "quantized_count": quantized_count,
        "preserved_count": preserved_count,
        "file_size": total_file_size,
        "checksum": checksum,
    }


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a Hugging Face DFlash 2 safetensors checkpoint to .m1pack v2."
    )
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        required=True,
        help="Path to checkpoint directory containing config.json and *.safetensors.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        required=True,
        help="Output .m1pack file path.",
    )
    parser.add_argument(
        "--quant",
        choices=VALID_QUANTS,
        default="q8_0",
        help="Quantization for dense attention/MLP projections (default: q8_0).",
    )
    parser.add_argument(
        "--arch",
        default="dflash2",
        help="Architecture name stored in .m1pack header (default: dflash2).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    summary = convert_checkpoint(
        args.input,
        args.output,
        quant=args.quant,
        arch=args.arch,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
