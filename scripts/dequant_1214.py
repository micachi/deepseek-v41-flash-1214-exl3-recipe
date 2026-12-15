#!/usr/bin/env python3
"""Lazy, page-cache-dropping dequantizer for DeepSeek-V4.1-Flash-1214 (FP8 [32,32] ue8m0 & MXFP4 [1,32] ue8m0).

Reads individual tensors directly via pread + POSIX_FADV_DONTNEED so 475 GiB of source shards
never bloat Linux page cache on DGX Spark (128 GB unified memory).
"""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Standard OCP E2M1 FP4 lookup table (4-bit signed: bit3=sign, bits2..1=exp, bit0=mant)
_FP4_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)

# Safetensors dtype string -> (torch.dtype or raw uint8, element_size)
_ST_DTYPE_MAP: dict[str, tuple[torch.dtype, int]] = {
    "F32": (torch.float32, 4),
    "F16": (torch.float16, 2),
    "BF16": (torch.bfloat16, 2),
    "I64": (torch.int64, 8),
    "I32": (torch.int32, 4),
    "I16": (torch.int16, 2),
    "I8": (torch.int8, 1),
    "U8": (torch.uint8, 1),
    "F8_E4M3": (torch.float8_e4m3fn, 1),
    "F8_E8M0": (torch.uint8, 1),  # stored as raw u8 exponent (bias 127)
    "F4": (torch.uint8, 1),       # float4_e2m1fn_x2 stored as raw packed u8
}


def _drop_cache(fd: int, offset: int, length: int) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _ue8m0_to_f32(scale_u8: torch.Tensor) -> torch.Tensor:
    """Convert raw uint8 E8M0 (exponent bias 127) to float32 scale: 2^(u8 - 127)."""
    # Exact bit-level conversion into IEEE-754 float32 exponent bits:
    # u8 == 0 -> 2^-127 (subnormal in fp32), u8 == 255 -> NaN; for 1..254: (u8 << 23) as float32!
    s_i32 = scale_u8.to(torch.int32)
    f32_bits = s_i32 << 23
    out = f32_bits.view(torch.float32)
    # Handle u8 == 0 (2^-127) cleanly
    if (s_i32 == 0).any():
        out = torch.where(s_i32 == 0, torch.full_like(out, 2.0**-127), out)
    return out


def dequant_fp8_ue8m0(
    weight_fp8: torch.Tensor,
    scale_u8: torch.Tensor,
    block_size: int = 32,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize FP8 E4M3FN [M, K] with block [32, 32] UE8M0 scale [M//32, K//32]."""
    m, k = weight_fp8.shape
    assert m % block_size == 0 and k % block_size == 0, f"Shape {(m, k)} not divisible by {block_size}"
    w = weight_fp8.to(torch.float32).view(m // block_size, block_size, k // block_size, block_size)
    s = _ue8m0_to_f32(scale_u8).to(w.device)
    assert s.shape == (m // block_size, k // block_size), f"Scale shape {s.shape} != {(m // block_size, k // block_size)}"
    w = (w * s[:, None, :, None]).reshape(m, k)
    return w.to(out_dtype)


def dequant_mxfp4_ue8m0(
    weight_packed_u8: torch.Tensor,
    scale_u8: torch.Tensor,
    block_size: int = 32,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize OCP MXFP4 (float4_e2m1fn_x2) [M, K//2] with [1, 32] UE8M0 scale [M, K//32]."""
    m, k_half = weight_packed_u8.shape
    k = k_half * 2
    assert k % block_size == 0, f"K={k} not divisible by {block_size}"
    dev = weight_packed_u8.device
    lut = _FP4_E2M1_LUT.to(dev)
    lo = (weight_packed_u8 & 0x0F).to(torch.long)
    hi = ((weight_packed_u8 >> 4) & 0x0F).to(torch.long)
    # Interleave: even indices = low nibble, odd indices = high nibble
    unpacked = torch.empty((m, k), dtype=torch.float32, device=dev)
    unpacked[:, 0::2] = lut[lo]
    unpacked[:, 1::2] = lut[hi]
    s = _ue8m0_to_f32(scale_u8).to(dev)
    assert s.shape == (m, k // block_size), f"Scale shape {s.shape} != {(m, k // block_size)}"
    w = (unpacked.view(m, k // block_size, block_size) * s[:, :, None]).reshape(m, k)
    return w.to(out_dtype)


class Src1214Reader:
    """Lazy safetensors reader with POSIX_FADV_DONTNEED and exact FP8/MXFP4 dequantization."""

    def __init__(self, src_dir: str | Path) -> None:
        self.src_dir = Path(src_dir)
        idx = json.loads((self.src_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        self.weight_map: dict[str, str] = idx["weight_map"]
        self.cfg: dict[str, Any] = json.loads((self.src_dir / "config.json").read_text(encoding="utf-8"))
        self._headers: dict[str, tuple[int, dict[str, Any]]] = {}

    def _get_header(self, shard_name: str) -> tuple[int, dict[str, Any]]:
        if shard_name not in self._headers:
            path = self.src_dir / shard_name
            with open(path, "rb") as f:
                hdr_len = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            self._headers[shard_name] = (8 + hdr_len, hdr)
        return self._headers[shard_name]

    def has_key(self, key: str) -> bool:
        return key in self.weight_map

    def read_raw(self, key: str) -> tuple[torch.Tensor, str]:
        """Read a single tensor via pread and immediately drop its page cache."""
        shard_name = self.weight_map[key]
        data_base, hdr = self._get_header(shard_name)
        meta = hdr[key]
        dtype_str = meta["dtype"]
        shape = tuple(meta["shape"])
        start, end = meta["data_offsets"]
        nbytes = end - start

        path = self.src_dir / shard_name
        fd = os.open(str(path), os.O_RDONLY)
        try:
            raw = os.pread(fd, nbytes, data_base + start)
            _drop_cache(fd, data_base + start, nbytes)
        finally:
            os.close(fd)

        if dtype_str not in _ST_DTYPE_MAP:
            raise ValueError(f"Unsupported safetensors dtype {dtype_str!r} for {key}")
        torch_dtype, elem_sz = _ST_DTYPE_MAP[dtype_str]

        # Note: for F4 (float4_e2m1fn_x2), safetensors shape may be [M, K//2] or [M, K];
        # derive exact packed shape from nbytes if needed.
        if dtype_str == "F4":
            buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
            expected_elems = 1
            for d in shape:
                expected_elems *= d
            if buf.numel() == expected_elems:
                t = buf.view(*shape)
            elif buf.numel() * 2 == expected_elems:
                t = buf.view(*shape[:-1], shape[-1] // 2)
            else:
                raise ValueError(f"Unexpected F4 byte count {buf.numel()} for shape {shape} ({key})")
            return t, dtype_str

        buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        t = buf.view(torch_dtype).view(*shape)
        return t, dtype_str

    def load_linear_weight(
        self,
        base_name: str,
        device: str | torch.device = "cpu",
        out_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Load & dequantize a linear weight [out_features, in_features] for EXL3 quantization.

        Handles:
        - Normal FP8 / MXFP4 / BF16 / FP32 weights (`base_name + ".weight"` + optional `".scale"`).
        - Sliced `attn.wo_a.slice.{g}` (slices `attn.wo_a.weight` along output group `g`).
        """
        if ".attn.wo_a.slice." in base_name:
            prefix, slice_idx_str = base_name.rsplit(".slice.", 1)
            g = int(slice_idx_str)
            o_groups = int(self.cfg.get("o_groups", 8))
            full_w = self.load_linear_weight(prefix, device=device, out_dtype=out_dtype)
            assert full_w.shape[0] % o_groups == 0
            per_g = full_w.shape[0] // o_groups
            return full_w[g * per_g : (g + 1) * per_g].contiguous()

        w_key = base_name + ".weight"
        s_key = base_name + ".scale"
        w_raw, w_dtype = self.read_raw(w_key)

        if w_dtype in ("F4", "I8", "U8") and self.has_key(s_key):
            s_raw, _ = self.read_raw(s_key)
            w_u8 = w_raw.view(torch.uint8)
            return dequant_mxfp4_ue8m0(w_u8.to(device), s_raw.to(device), block_size=32, out_dtype=out_dtype)
        elif w_dtype == "F8_E4M3":
            s_raw, _ = self.read_raw(s_key)
            return dequant_fp8_ue8m0(w_raw.to(device), s_raw.to(device), block_size=32, out_dtype=out_dtype)
        else:
            return w_raw.to(device=device, dtype=out_dtype)


if __name__ == "__main__":
    import sys

    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/srv/models/dsv41-1214-src")
    reader = Src1214Reader(src)
    # Test whatever shards are currently present on disk
    present = {p.name for p in src.glob("model-*.safetensors")}
    tested = {"F8_E4M3": 0, "I8": 0, "BF16": 0}
    for k, shard in reader.weight_map.items():
        if shard not in present or not k.endswith(".weight"):
            continue
        base = k[:-7]
        raw, dt = reader.read_raw(k)
        if dt in tested and tested[dt] < 2:
            w = reader.load_linear_weight(base, device="cpu", out_dtype=torch.float32)
            assert torch.isfinite(w).all(), f"Non-finite values in {base}!"
            rms = float(w.pow(2).mean().sqrt())
            print(f"OK {dt:8s} {base:45s} raw={tuple(raw.shape)} -> dequant={tuple(w.shape)} rms={rms:.5f} max={float(w.abs().max()):.4f}")
            tested[dt] += 1
        if all(v >= 2 for v in tested.values()):
            break
    if reader.weight_map.get("layers.0.attn.wo_a.weight") in present:
        w0 = reader.load_linear_weight("layers.0.attn.wo_a.slice.0", device="cpu", out_dtype=torch.float32)
        print(f"OK SLICE    layers.0.attn.wo_a.slice.0                    -> dequant={tuple(w0.shape)} rms={float(w0.pow(2).mean().sqrt()):.5f}")
    print("SELF_TEST_SUMMARY:", tested)
