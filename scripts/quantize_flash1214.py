#!/usr/bin/env python3
"""DeepSeek-V4.1-Flash-1214 EXL3 2.8003 bpw quantizer (matching jayleaton/flash17 dsq-1).

Modes:
- --self-test-roundtrip : 1-tensor (<256 MiB VRAM) EXL3 orientation & reference/exl3.py decode check.
- --dry-run-layer0      : Layer 0 forward on 8 calib sequences + real Hessian capture + sample EXL3 quant (<3 GiB VRAM).
- --pack-native-only    : Pack native.safetensors (906 native tensors) with POSIX_FADV_DONTNEED.
- --run                 : Full resumable 40-layer + head + mtp.0..2 EXL3 quantization (1-GPU or 2-GPU with --remote-worker).
- --finalize-only       : Write model.safetensors.index.json, config.json, tokenizer files, SHA256SUMS.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import gc
import hashlib
import io
import json
import math
import os
import shutil
import socket
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import save_file

WORK_DIR = Path("/srv/models/dsv41-1214-quant-work")
sys.path.insert(0, str(WORK_DIR))
from dequant_1214 import Src1214Reader, _drop_cache  # type: ignore

from exllamav3.modules.quant.exl3_lib.quantize import (  # type: ignore
    quantize_exl3,
    quantize_exl3_batch,
)


def det_seed(name: str) -> int:
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:4], "little") & 0x7FFFFFFF


def make_quant_args(bits: int, device: torch.device, name: str) -> dict[str, Any]:
    return {
        "K": int(bits),
        "devices": [device],
        "mul1": True,
        "apply_out_scales": True,
        "sigma_reg": 0.025,
        "seed": det_seed(name),
    }


def make_h_data(
    H_sum: torch.Tensor | None,
    count: int,
    key: str,
    device: torch.device,
    k_dim: int,
) -> dict[str, Any]:
    if H_sum is None or count <= 0:
        return {
            "H": torch.empty((k_dim, k_dim), device="meta"),
            "count": 0,
            "finalized": False,
            "first_key": key,
            "device": device,
        }
    return {
        "H": H_sum.to(device=device, dtype=torch.float32),
        "count": int(count),
        "finalized": False,
        "first_key": key,
        "device": device,
    }


def condition_h_tuple(
    h_tup: tuple[torch.Tensor | None, int, int],
    rel_ridge: float = 1e-3,
) -> tuple[torch.Tensor | None, int, int]:
    """Normalize and symmetrize an accumulated Hessian in fp64 with a small per-channel relative ridge."""
    h_ten, cnt, k_dim = h_tup
    if h_ten is None or cnt <= 0:
        return (None, 0, k_dim)
    h64 = h_ten.to(torch.float64) / float(cnt)
    h64 = 0.5 * (h64 + h64.T)
    h64.diagonal().mul_(1.0 + rel_ridge)
    return (h64.to(torch.float32).contiguous(), 1, k_dim)


def save_safetensors_atomic(tensors: dict[str, torch.Tensor], dst: Path, metadata: dict[str, str] | None = None) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".safetensors.tmp")
    cpu_tensors = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
    save_file(cpu_tensors, str(tmp), metadata=metadata or {})
    fd = os.open(str(tmp), os.O_RDONLY)
    try:
        os.fdatasync(fd)
        _drop_cache(fd, 0, 0)
    finally:
        os.close(fd)
    os.replace(tmp, dst)


# ---------------------------------------------------------------------------
# Hessian Accumulator + CapturingLinear (plugs directly into reference/model.py)
# ---------------------------------------------------------------------------

class HAccumulator:
    """Accumulates X^T @ X in fp32 for one input activation space (shared across linears with same input)."""

    def __init__(self, k_dim: int, name: str, device: torch.device) -> None:
        self.k_dim = k_dim
        self.name = name
        self.device = device
        self.H: torch.Tensor | None = None
        self.count: int = 0

    def add(self, x: torch.Tensor) -> None:
        x2 = x.reshape(-1, x.shape[-1])
        if x2.shape[0] == 0:
            return
        if self.H is None:
            self.H = torch.zeros((self.k_dim, self.k_dim), dtype=torch.float32, device=self.device)
        xf = x2.to(device=self.device, dtype=torch.float32)
        self.H.addmm_(xf.T, xf)
        self.count += int(x2.shape[0])

    def to_cpu_tuple(self) -> tuple[torch.Tensor | None, int, int]:
        return (self.H.cpu() if self.H is not None else None, self.count, self.k_dim)

    def clear(self) -> None:
        self.H = None
        self.count = 0


class CapturingLinear:
    """Implements reference.ops.Linear: lazily loads dequantized 1214 weight, captures Hessian, runs bf16/f32 matmul."""

    def __init__(
        self,
        base_name: str,
        reader: Src1214Reader,
        device: torch.device,
        h_acc: HAccumulator | None = None,
        record_h: bool = True,
        cache_weight: bool = True,
    ) -> None:
        self.base_name = base_name
        self.reader = reader
        self.device = device
        self.h_acc = h_acc
        self.record_h = record_h
        self.cache_weight = cache_weight
        self._w_bf16: torch.Tensor | None = None

    def _get_w(self) -> torch.Tensor:
        if self._w_bf16 is not None:
            return self._w_bf16
        w = self.reader.load_linear_weight(self.base_name, device=self.device, out_dtype=torch.bfloat16)
        if self.cache_weight:
            self._w_bf16 = w
        return w

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.record_h and self.h_acc is not None:
            self.h_acc.add(x)
        w = self._get_w()
        x_dev = x.to(device=self.device, dtype=torch.bfloat16)
        y = torch.nn.functional.linear(x_dev, w)
        return y.to(dtype=torch.float32)

    def release(self) -> None:
        self._w_bf16 = None


# ---------------------------------------------------------------------------
# Local + Remote Spark-2 TCP Quantization Dispatcher
# ---------------------------------------------------------------------------

def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = conn.recv_into(mv[got:], n - got)
        if r == 0:
            raise EOFError("Remote worker closed connection")
        got += r
    return bytes(buf)


def _send_msg(conn: socket.socket, obj: dict[str, Any]) -> None:
    bio = io.BytesIO()
    torch.save(obj, bio)
    data = bio.getvalue()
    conn.sendall(struct.pack("<Q", len(data)))
    conn.sendall(data)


def _recv_msg(conn: socket.socket) -> dict[str, Any]:
    (length,) = struct.unpack("<Q", _recv_exact(conn, 8))
    return torch.load(io.BytesIO(_recv_exact(conn, length)), map_location="cpu", weights_only=False)


class RemoteWorkerClient:
    def __init__(self, host_port: str) -> None:
        host, port_s = host_port.rsplit(":", 1)
        self.host = host
        self.port = int(port_s)
        self.conn = socket.create_connection((self.host, self.port), timeout=600)
        self.conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        _send_msg(self.conn, {"cmd": "ping"})
        resp = _recv_msg(self.conn)
        assert resp.get("ok"), f"Remote worker ping failed: {resp}"
        print(f"[remote-worker] Connected to {host_port} ({resp.get('gpu')})", flush=True)

    def quant_batch(self, items: list[dict[str, Any]], h_table: dict[int, tuple[torch.Tensor | None, int, int]]) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        _send_msg(self.conn, {"cmd": "quant_batch", "items": items, "h_table": h_table})
        resp = _recv_msg(self.conn)
        if not resp.get("ok"):
            raise RuntimeError(f"Remote worker error: {resp.get('error')}")
        return resp["tensors"], resp["errors"]

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass


def quantize_items_local(
    items: list[dict[str, Any]],
    h_table: dict[int, tuple[torch.Tensor | None, int, int]],
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Quantize a list of items locally on `device`, using quantize_exl3_batch for same-(bits, shape) waves."""
    h_objs: dict[int, dict[str, Any]] = {}
    for hid, (h_ten, cnt, k_dim) in h_table.items():
        h_objs[hid] = make_h_data(h_ten, cnt, f"hid_{hid}", device, k_dim)

    out_tensors: dict[str, torch.Tensor] = {}
    errors: dict[str, float] = {}

    by_bits_shape: dict[tuple[int, tuple[int, int]], list[dict[str, Any]]] = collections.defaultdict(list)
    for it in items:
        by_bits_shape[(int(it["bits"]), tuple(it["w_kn"].shape))].append(it)

    for (bits, _shp), grp in by_bits_shape.items():
        for i in range(0, len(grp), 16):
            chunk = grp[i : i + 16]
            if len(chunk) == 1:
                it = chunk[0]
                nm = it["name"]
                qa = make_quant_args(bits, device, nm)
                _, err, ot = quantize_exl3(it["w_kn"].float().to(device), h_objs[it["h_id"]], qa, return_weight_q=False)
                errors[nm] = float(err)
                for suf, ten in ot.items():
                    out_tensors[f"{nm}.{suf}"] = ten.cpu()
            else:
                uniq_h = len({it["h_id"] for it in chunk})
                if uniq_h in (1, len(chunk)):
                    res = quantize_exl3_batch(
                        [it["w_kn"].float() for it in chunk],
                        [h_objs[it["h_id"]] for it in chunk],
                        [make_quant_args(bits, device, it["name"]) for it in chunk],
                    )
                    for it, (err, ot) in zip(chunk, res):
                        errors[it["name"]] = float(err)
                        for suf, ten in ot.items():
                            out_tensors[f"{it['name']}.{suf}"] = ten.cpu()
                else:
                    # Split into all-distinct-H waves for ldlq_batched
                    waves: list[list[dict[str, Any]]] = []
                    seen_per_wave: list[set[int]] = []
                    for it in chunk:
                        placed = False
                        for w_list, w_seen in zip(waves, seen_per_wave):
                            if it["h_id"] not in w_seen:
                                w_list.append(it)
                                w_seen.add(it["h_id"])
                                placed = True
                                break
                        if not placed:
                            waves.append([it])
                            seen_per_wave.append({it["h_id"]})
                    for wave in waves:
                        if len(wave) == 1:
                            it = wave[0]
                            qa = make_quant_args(bits, device, it["name"])
                            _, err, ot = quantize_exl3(it["w_kn"].float().to(device), h_objs[it["h_id"]], qa, return_weight_q=False)
                            errors[it["name"]] = float(err)
                            for suf, ten in ot.items():
                                out_tensors[f"{it['name']}.{suf}"] = ten.cpu()
                        else:
                            res = quantize_exl3_batch(
                                [it["w_kn"].float() for it in wave],
                                [h_objs[it["h_id"]] for it in wave],
                                [make_quant_args(bits, device, it["name"]) for it in wave],
                            )
                            for it, (err, ot) in zip(wave, res):
                                errors[it["name"]] = float(err)
                                for suf, ten in ot.items():
                                    out_tensors[f"{it['name']}.{suf}"] = ten.cpu()

    del h_objs
    torch.cuda.empty_cache()
    return out_tensors, errors


def quantize_items_2gpu(
    items: list[dict[str, Any]],
    h_table: dict[int, tuple[torch.Tensor | None, int, int]],
    device: torch.device,
    remote: RemoteWorkerClient | None,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    if remote is None or len(items) < 2:
        return quantize_items_local(items, h_table, device)

    # Split by unique h_id so shared-H pairs stay together on the same GPU
    by_hid: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for it in items:
        by_hid[it["h_id"]].append(it)
    # Greedy balanced partition of h_id groups by total parameter count -> exact 50/50 FLOP split
    # (prevents all w1+w3 from landing on Spark-1 and all w2 on Spark-2!)
    groups = sorted(by_hid.values(), key=lambda g: sum(it["w_kn"].numel() for it in g), reverse=True)
    if len(groups) < 2:
        mid = len(items) // 2
        local_items, remote_items = items[:mid], items[mid:]
    else:
        local_items, remote_items = [], []
        loc_elems, rem_elems = 0, 0
        for g in groups:
            ge = sum(it["w_kn"].numel() for it in g)
            if loc_elems <= rem_elems:
                local_items.extend(g)
                loc_elems += ge
            else:
                remote_items.extend(g)
                rem_elems += ge

    local_h = {it["h_id"]: h_table[it["h_id"]] for it in local_items}
    remote_h = {it["h_id"]: h_table[it["h_id"]] for it in remote_items}

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(remote.quant_batch, remote_items, remote_h)
        loc_t, loc_e = quantize_items_local(local_items, local_h, device)
        rem_t, rem_e = fut.result()

    loc_t.update(rem_t)
    loc_e.update(rem_e)
    return loc_t, loc_e


# ---------------------------------------------------------------------------
# Compact Bit-Exact Packing + Optional 3rd-GPU Aux Work-Stealing Server (Tailscale)
# ---------------------------------------------------------------------------

_TRIL_CPU_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def pack_h_tril(h_entry: tuple[torch.Tensor | None, int, int]) -> tuple:
    h_ten, cnt, k_dim = h_entry
    if h_ten is None or cnt <= 0:
        return ("none", int(cnt), int(k_dim))
    if k_dim not in _TRIL_CPU_CACHE:
        _TRIL_CPU_CACHE[k_dim] = torch.tril_indices(k_dim, k_dim)
    r, c = _TRIL_CPU_CACHE[k_dim]
    return ("tril", h_ten[r, c].contiguous(), int(cnt), int(k_dim))


def pack_w_compact(reader: Src1214Reader, name: str, w_kn_fallback: torch.Tensor) -> tuple:
    w_key = name + ".weight"
    s_key = name + ".scale"
    if reader.has_key(w_key) and reader.has_key(s_key):
        w_raw, w_dt = reader.read_raw(w_key)
        if w_dt in ("F4", "I8", "U8"):
            s_raw, _ = reader.read_raw(s_key)
            return ("mxfp4", w_raw.view(torch.uint8).contiguous(), s_raw.view(torch.uint8).contiguous())
    return ("f32", w_kn_fallback)


class ExpertWorkPool:
    """Thread-safe work-stealing pool for 1 group of experts across Spark-1, Spark-2, and optional Aux GPU."""

    def __init__(
        self,
        w2_units: list[dict[str, Any]],
        w13_units: list[dict[str, Any]],
        grp_h: dict[int, tuple[torch.Tensor | None, int, int]],
        reader: Src1214Reader,
    ) -> None:
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        # w2_units: each is {"items": [w2_item], "h_ids": [hid_mid]}
        # w13_units: each is {"items": [w1_item, w3_item], "h_ids": [hid_in]}
        self.w2_units = list(w2_units)
        self.w13_units = list(w13_units)
        self.grp_h = grp_h
        self.reader = reader
        self.total_units = len(w2_units) + len(w13_units)
        self.done_units = 0
        self.in_flight = 0
        self.out_tensors: dict[str, torch.Tensor] = {}
        self.errors: dict[str, float] = {}
        self.counts = {"s1": 0, "s2": 0, "aux": 0}

    def take_for_gb10(self, max_w13: int = 8, max_w2: int = 8) -> tuple[str, list[dict[str, Any]]]:
        with self.lock:
            if self.w13_units:
                taken = self.w13_units[:max_w13]
                del self.w13_units[:len(taken)]
                self.in_flight += len(taken)
                return "w13", taken
            if self.w2_units:
                taken = self.w2_units[:max_w2]
                del self.w2_units[:len(taken)]
                self.in_flight += len(taken)
                return "w2", taken
            return "", []

    def take_for_aux(self, max_w2: int = 4, max_w13: int = 1) -> tuple[str, list[dict[str, Any]]]:
        with self.lock:
            if self.w2_units:
                # Prefer same-bits w2 batch up to max_w2 for fast batched LDLQ on 4070 Ti
                b0 = self.w2_units[0]["items"][0]["bits"]
                same = [u for u in self.w2_units if u["items"][0]["bits"] == b0][:max_w2]
                for u in same:
                    self.w2_units.remove(u)
                self.in_flight += len(same)
                return "w2", same
            if self.w13_units:
                taken = self.w13_units[:max_w13]
                del self.w13_units[:len(taken)]
                self.in_flight += len(taken)
                return "w13", taken
            return "", []

    def complete(self, worker: str, n_units: int, tensors: dict[str, torch.Tensor], errors: dict[str, float]) -> None:
        with self.lock:
            self.out_tensors.update(tensors)
            self.errors.update(errors)
            self.done_units += n_units
            self.in_flight -= n_units
            self.counts[worker] += len(errors)
            self.cond.notify_all()

    def requeue(self, kind: str, units: list[dict[str, Any]]) -> None:
        with self.lock:
            if kind == "w2":
                self.w2_units = list(units) + self.w2_units
            else:
                self.w13_units = list(units) + self.w13_units
            self.in_flight -= len(units)
            self.cond.notify_all()

    def is_finished(self) -> bool:
        with self.lock:
            return self.done_units >= self.total_units

    def wait_for_work_or_done(self, timeout: float = 0.5) -> bool:
        with self.lock:
            if self.done_units >= self.total_units:
                return True
            if self.w13_units or self.w2_units:
                return False
            self.cond.wait(timeout=timeout)
            return self.done_units >= self.total_units


class AuxWorkServer:
    """Reverse-connect TCP server on Spark-1 (Tailscale) for optional RTX 4070 Ti worker."""

    def __init__(self, bind_host_port: str) -> None:
        host, port_s = bind_host_port.rsplit(":", 1)
        self.host = host
        self.port = int(port_s)
        self._lock = threading.Lock()
        self._pool: ExpertWorkPool | None = None
        self._pool_cond = threading.Condition(self._lock)
        self._stop = False
        self._job_seq = 0
        self.connected = False

        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind((self.host, self.port))
        self._srv.listen(8)
        self._srv.settimeout(1.0)
        self._connected_count = 0
        self._prog: dict[str, Any] = {
            "layer": 0,
            "total_layers": 40,
            "phase": "Init",
            "exp_base": 0,
            "exp_group": 0,
            "n_exp": 384,
            "layer_t0": time.time(),
            "avg_3gpu_s": 1950.0,
            "avg_2gpu_s": 2520.0,
            "counts": {"s1": 0, "s2": 0, "aux": 0},
        }
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()
        print(f"[aux-server] Listening for optional 3rd GPU worker on {self.host}:{self.port}", flush=True)

    def update_progress(self, **kw: Any) -> None:
        with self._lock:
            self._prog.update(kw)

    def get_prog_snapshot(self, pool: ExpertWorkPool | None) -> dict[str, Any]:
        with self._lock:
            snap = dict(self._prog)
            base_counts = dict(snap.get("counts", {"s1": 0, "s2": 0, "aux": 0}))
        if pool is not None:
            with pool.lock:
                frac = pool.done_units / max(1, pool.total_units)
                exp_done = snap["exp_base"] + int(round(snap["exp_group"] * frac))
                live_counts = {k: base_counts.get(k, 0) + pool.counts.get(k, 0) for k in ("s1", "s2", "aux")}
            snap["exp_done"] = min(snap["n_exp"], exp_done)
            snap["counts"] = live_counts
        else:
            snap["exp_done"] = snap["exp_base"]
            snap["counts"] = base_counts
        snap["layer_elapsed_s"] = max(0.0, time.time() - snap["layer_t0"])
        return snap

    def set_pool(self, pool: ExpertWorkPool | None) -> None:
        with self._lock:
            self._pool = pool
            self._pool_cond.notify_all()

    def shutdown(self) -> None:
        self._stop = True
        with self._lock:
            self._pool = None
            self._pool_cond.notify_all()
        try:
            self._srv.close()
        except Exception:
            pass

    def _accept_loop(self) -> None:
        while not self._stop:
            try:
                conn, addr = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_client, args=(conn, addr), daemon=True).start()

    def _handle_client(self, conn: socket.socket, addr: Any) -> None:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.settimeout(300)
        in_flight: tuple[ExpertWorkPool, str, list[dict[str, Any]]] | None = None
        pipe_id = -1
        try:
            hello = _recv_msg(conn)
            gpu = hello.get("gpu", "unknown")
            pipe_id = int(hello.get("pipe", 0))
            with self._lock:
                self._connected_count += 1
                self.connected = True
            print(f"[aux-worker] Connected from {addr[0]} ({gpu}, pipe={pipe_id}, active={self._connected_count})", flush=True)

            while not self._stop:
                req = _recv_msg(conn)
                cmd = req.get("cmd")
                if cmd == "bye":
                    print(f"[aux-worker] Graceful bye ({req.get('reason', '')}); continuing on Spark-1 + Spark-2.", flush=True)
                    break
                if cmd != "pull":
                    continue

                # Grab a unit from active pool if available
                with self._lock:
                    pool = self._pool
                if pool is None:
                    _send_msg(conn, {"cmd": "wait", "sec": 2.0, "prog": self.get_prog_snapshot(None)})
                    continue

                kind, units = pool.take_for_aux(max_w2=4, max_w13=1)
                if not units:
                    _send_msg(conn, {"cmd": "wait", "sec": 0.5, "prog": self.get_prog_snapshot(pool)})
                    continue

                in_flight = (pool, kind, units)
                with self._lock:
                    self._job_seq += 1
                    job_id = self._job_seq

                # Build compact bit-exact payload (raw MXFP4 + lower-triangle H)
                wire_items = []
                wire_h: dict[int, tuple] = {}
                for u in units:
                    for it in u["items"]:
                        hid = it["h_id"]
                        if hid not in wire_h:
                            wire_h[hid] = pack_h_tril(pool.grp_h[hid])
                        wire_items.append({
                            "name": it["name"],
                            "bits": it["bits"],
                            "h_id": hid,
                            "w_payload": pack_w_compact(pool.reader, it["name"], it["w_kn"]),
                        })

                _send_msg(
                    conn,
                    {
                        "cmd": "job",
                        "job_id": job_id,
                        "items": wire_items,
                        "h_table": wire_h,
                        "prog": self.get_prog_snapshot(pool),
                    },
                )
                resp = _recv_msg(conn)
                if not resp.get("ok"):
                    raise RuntimeError(f"Aux worker job failed: {resp.get('error')}")
                pool.complete("aux", len(units), resp["tensors"], resp["errors"])
                in_flight = None

        except Exception as e:
            print(f"[aux-worker] Disconnected ({e}); any in-flight units re-queued to Spark-1 + Spark-2.", flush=True)
        finally:
            if in_flight is not None:
                p_ref, k_ref, u_ref = in_flight
                p_ref.requeue(k_ref, u_ref)
            with self._lock:
                self._connected_count = max(0, self._connected_count - 1)
                self.connected = self._connected_count > 0
            try:
                conn.close()
            except Exception:
                pass


def quantize_experts_3gpu(
    w2_units: list[dict[str, Any]],
    w13_units: list[dict[str, Any]],
    grp_h: dict[int, tuple[torch.Tensor | None, int, int]],
    reader: Src1214Reader,
    device: torch.device,
    remote: RemoteWorkerClient | None,
    aux_server: AuxWorkServer | None,
) -> tuple[dict[str, torch.Tensor], dict[str, float], dict[str, int]]:
    pool = ExpertWorkPool(w2_units, w13_units, grp_h, reader)
    if aux_server is not None:
        aux_server.set_pool(pool)

    def run_gb10_worker(worker_name: str, is_remote: bool) -> None:
        while True:
            kind, units = pool.take_for_gb10(max_w13=8, max_w2=8)
            if not units:
                if pool.wait_for_work_or_done(timeout=0.5):
                    return
                continue
            items = [it for u in units for it in u["items"]]
            h_sub = {it["h_id"]: grp_h[it["h_id"]] for it in items}
            if is_remote:
                assert remote is not None
                qt, qe = remote.quant_batch(items, h_sub)
            else:
                qt, qe = quantize_items_local(items, h_sub, device)
            pool.complete(worker_name, len(units), qt, qe)

    try:
        if remote is not None:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                fut = ex.submit(run_gb10_worker, "s2", True)
                run_gb10_worker("s1", False)
                fut.result()
        else:
            run_gb10_worker("s1", False)
    finally:
        if aux_server is not None:
            aux_server.set_pool(None)

    return pool.out_tensors, pool.errors, pool.counts


# ---------------------------------------------------------------------------
# Reference-compatible Layer Builder for 1214 Source Checkpoints
# ---------------------------------------------------------------------------

def build_layer_for_capture(
    L: int,
    cfg: Any,
    reader: Src1214Reader,
    engram_src: Any | None,
    device: torch.device,
    is_mtp: bool = False,
) -> tuple[Any, dict[str, HAccumulator], list[CapturingLinear]]:
    """Build reference LayerWeights for layer L (or mtp.(L-40)) with shared HAccumulators."""
    from reference.attention import AttnWeights, CompressorWeights, IndexerWeights  # type: ignore
    from reference.engram import EngramWeights  # type: ignore
    from reference.hc import HcParams  # type: ignore
    from reference.loader import FileRows  # type: ignore
    from reference.model import LayerWeights  # type: ignore
    from reference.moe import ExpertWeights, MoEWeights  # type: ignore
    from reference.ops import DenseLinear, bf16  # type: ignore

    p = f"mtp.{L - cfg.num_hidden_layers}" if is_mtp else f"layers.{L}"
    h_accs: dict[str, HAccumulator] = {}
    reg: list[CapturingLinear] = []

    def native_t(key: str, as_bf16: bool = False) -> torch.Tensor:
        raw, _ = reader.read_raw(key)
        t = raw.to(dtype=torch.float32, device=device)
        return bf16(t) if as_bf16 else t

    def get_acc(bucket_name: str, k_dim: int) -> HAccumulator:
        if bucket_name not in h_accs:
            h_accs[bucket_name] = HAccumulator(k_dim, bucket_name, device)
        return h_accs[bucket_name]

    def cap_lin(base: str, bucket: str, k_dim: int, record_h: bool = True) -> CapturingLinear:
        acc = get_acc(bucket, k_dim)
        lin = CapturingLinear(base, reader, device, h_acc=acc, record_h=record_h, cache_weight=True)
        reg.append(lin)
        return lin

    # Attention
    ap = f"{p}.attn"
    comp = ix = None
    if not is_mtp and cfg.is_kv_source(L):
        comp_wgate = None
        if reader.has_key(f"{ap}.compressor.wgate.weight"):
            comp_wgate = cap_lin(f"{ap}.compressor.wgate", "attn_in", cfg.hidden_size, record_h=False)
        comp = CompressorWeights(
            cap_lin(f"{ap}.compressor.wkv", "attn_in", cfg.hidden_size, record_h=False),
            comp_wgate,
            native_t(f"{ap}.compressor.norm.weight"),
        )
    if not is_mtp and cfg.is_index_source(L):
        own = cfg.is_kv_source(L)
        ix = IndexerWeights(
            cap_lin(f"{ap}.indexer.wq_b", "qr", cfg.q_lora_rank, record_h=False),
            DenseLinear(native_t(f"{ap}.indexer.weights_proj.weight", as_bf16=True)),
            cap_lin(f"{ap}.indexer.wk", "kv_idx", cfg.head_dim, record_h=True) if own else None,
            native_t(f"{ap}.indexer.k_norm.weight") if own else None,
        )

    wo_a_in = (cfg.num_attention_heads // cfg.o_groups) * cfg.head_dim
    wo_b_in = cfg.o_groups * cfg.o_lora_rank
    attn = AttnWeights(
        wq_a=cap_lin(f"{ap}.wq_a", "attn_in", cfg.hidden_size, record_h=True),
        wkv=cap_lin(f"{ap}.wkv", "attn_in", cfg.hidden_size, record_h=False),
        wq_b=cap_lin(f"{ap}.wq_b", "qr", cfg.q_lora_rank, record_h=True),
        wo_a=[cap_lin(f"{ap}.wo_a.slice.{g}", f"wo_a.{g}", wo_a_in, record_h=True) for g in range(cfg.o_groups)],
        wo_b=cap_lin(f"{ap}.wo_b", "wo_b", wo_b_in, record_h=True),
        q_norm=native_t(f"{ap}.q_norm.weight"),
        kv_norm=native_t(f"{ap}.kv_norm.weight"),
        attn_sink=native_t(f"{ap}.attn_sink"),
        compressor=comp,
        indexer=ix,
    )

    # Engram (layers 1 & 14)
    eng = None
    if not is_mtp and L in cfg.engram_layer_ids and engram_src is not None:
        ep = f"{p}.engram"
        table = FileRows(engram_src, f"{ep}.embed.weight", f"{ep}.embed.scale")
        # engram.wkv input dim is engram_num_heads * engram_head_dim (6144) or hidden_size; infer from weight shape
        raw_w, _ = reader.read_raw(f"{ep}.wkv.weight")
        eng_in = raw_w.shape[1]
        eng = EngramWeights(
            cap_lin(f"{ep}.wkv", "engram_in", eng_in, record_h=True),
            native_t(f"{ep}.q_weight"),
            native_t(f"{ep}.k_weight"),
            table,
        )

    # MoE (shared expert captured here; routed experts handled explicitly in layer loop for low RAM + 2-GPU overlap)
    mp = f"{p}.ffn"
    shared = None
    if reader.has_key(f"{mp}.shared_experts.w1.weight"):
        shared = ExpertWeights(
            cap_lin(f"{mp}.shared_experts.w1", "ffn_in", cfg.hidden_size, record_h=True),
            cap_lin(f"{mp}.shared_experts.w2", "shared_mid", cfg.moe_intermediate_size, record_h=True),
            cap_lin(f"{mp}.shared_experts.w3", "ffn_in", cfg.hidden_size, record_h=False),
        )

    def dummy_expert(e: int) -> ExpertWeights:
        raise RuntimeError("Routed experts are executed directly in the streaming MoE loop")

    moe = MoEWeights(
        gate=native_t(f"{mp}.gate.weight", as_bf16=True),
        bias=native_t(f"{mp}.gate.bias"),
        experts=dummy_expert,
        shared=shared,
    )

    hc_attn = HcParams(native_t(f"{p}.hc_attn_fn"), native_t(f"{p}.hc_attn_base"), native_t(f"{p}.hc_attn_scale"))
    hc_ffn = HcParams(native_t(f"{p}.hc_ffn_fn"), native_t(f"{p}.hc_ffn_base"), native_t(f"{p}.hc_ffn_scale"))

    lw = LayerWeights(
        attn_norm=native_t(f"{p}.attn_norm.weight"),
        ffn_norm=native_t(f"{p}.ffn_norm.weight"),
        hc_attn=hc_attn,
        hc_ffn=hc_ffn,
        attn=attn,
        moe=moe,
        engram=eng,
    )
    return lw, h_accs, reg


def dense_name_to_bucket(base: str) -> str:
    if base.endswith((".attn.wq_a", ".attn.wkv", ".attn.compressor.wkv", ".attn.compressor.wgate")):
        return "attn_in"
    if base.endswith((".attn.wq_b", ".attn.indexer.wq_b")):
        return "qr"
    if base.endswith(".attn.indexer.wk"):
        return "kv_idx"
    if ".attn.wo_a.slice." in base:
        g = base.rsplit(".", 1)[1]
        return f"wo_a.{g}"
    if base.endswith(".attn.wo_b"):
        return "wo_b"
    if base.endswith(".engram.wkv"):
        return "engram_in"
    if base.endswith((".ffn.shared_experts.w1", ".ffn.shared_experts.w3")):
        return "ffn_in"
    if base.endswith(".ffn.shared_experts.w2"):
        return "shared_mid"
    raise ValueError(f"Unmapped dense tensor {base}")


# ---------------------------------------------------------------------------
# Ping-pong NVMe streams storage (keeps peak RAM < 25 GiB + instant resume)
# ---------------------------------------------------------------------------

def write_streams_file(path: Path, streams_list: list[torch.Tensor]) -> list[int]:
    """Write list of [T_i, hc, D] bf16 tensors sequentially with POSIX_FADV_DONTNEED. Returns lengths."""
    tmp = Path(str(path) + ".tmp")
    lengths = [int(s.shape[0]) for s in streams_list]
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        written = 0
        for s in streams_list:
            raw = s.detach().cpu().to(torch.bfloat16).contiguous().view(torch.uint8).numpy().tobytes()
            mv = memoryview(raw)
            while mv:
                n = os.write(fd, mv)
                mv = mv[n:]
            written += len(raw)
            if written >= 64 * 1024 * 1024:
                os.fdatasync(fd)
                _drop_cache(fd, 0, 0)
                written = 0
        os.fdatasync(fd)
        _drop_cache(fd, 0, 0)
    finally:
        os.close(fd)
    os.replace(tmp, path)
    return lengths


def iter_streams_file(path: Path, lengths: list[int], hc_mult: int, hidden: int):
    """Stream [T_i, hc, D] bf16 tensors from disk dropping page cache behind reads."""
    row_bytes = hc_mult * hidden * 2
    fd = os.open(str(path), os.O_RDONLY)
    try:
        offset = 0
        for t in lengths:
            nbytes = t * row_bytes
            raw = os.pread(fd, nbytes, offset)
            _drop_cache(fd, offset, nbytes)
            offset += nbytes
            arr = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).view(t, hc_mult, hidden)
            yield arr
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# Modes: --self-test-roundtrip, --dry-run-layer0, --pack-native-only, --run
# ---------------------------------------------------------------------------

def run_self_test_roundtrip(src_dir: Path, ref_dir: Path, tensor_name: str = "layers.0.attn.wq_a", bits: int = 5) -> int:
    sys.path.insert(0, str(ref_dir))
    import exl3 as ref_exl3  # type: ignore

    dev = torch.device("cuda:0")
    reader = Src1214Reader(src_dir)
    print(f"[roundtrip] Loading {tensor_name} from {src_dir}...", flush=True)
    w_out_in = reader.load_linear_weight(tensor_name, device="cpu", out_dtype=torch.float32)
    out_f, in_f = w_out_in.shape
    w_kn = w_out_in.T.contiguous()
    print(f"[roundtrip] Source shape [out, in]=({out_f}, {in_f}) -> [K, N]=({in_f}, {out_f})", flush=True)

    torch.manual_seed(42)
    n_calib = max(8192, in_f * 2)
    x_calib = torch.randn((n_calib, in_f), device=dev, dtype=torch.float32) * 0.1
    H_sum = x_calib.T @ x_calib
    del x_calib
    H_data = make_h_data(H_sum, n_calib, tensor_name, dev, in_f)
    qa = make_quant_args(bits, dev, tensor_name)

    t0 = time.time()
    weight_q, proxy_err, out_tensors = quantize_exl3(
        w_kn.to(dev), H_data, qa, return_weight_q=True, progress_str=None, verbose=False
    )
    dt = time.time() - t0
    print(f"[roundtrip] quantize_exl3 done in {dt:.2f}s, proxy_err={proxy_err:.6f}", flush=True)

    trellis = out_tensors["trellis"].cpu()
    suh = out_tensors["suh"].cpu()
    svh = out_tensors["svh"].cpu()
    mul1_val = int(out_tensors["mul1"].cpu().view(torch.uint32).item())

    exp_trellis_shape = (in_f // 16, out_f // 16, 16 * bits)
    assert tuple(trellis.shape) == exp_trellis_shape
    assert trellis.dtype == torch.int16
    assert mul1_val == 0x83DCD12D

    w_ref = ref_exl3.dequantize(trellis.to(dev), suh.to(dev), svh.to(dev), bits, "mul1").float()
    wq_f32 = weight_q.to(dev).float()
    w_orig = w_kn.to(dev).float()
    rel_vs_wq = float((w_ref - wq_f32).norm() / wq_f32.norm().clamp_min(1e-12))
    rel_w = float((w_ref - w_orig).norm() / w_orig.norm().clamp_min(1e-12))

    x_test = torch.randn((64, in_f), device=dev, dtype=torch.float32)
    y_orig = x_test @ w_orig
    y_ref = x_test @ w_ref
    rel_y = float((y_ref - y_orig).norm() / y_orig.norm().clamp_min(1e-12))

    print(
        f"[roundtrip] trellis={tuple(trellis.shape)} mul1={hex(mul1_val)} "
        f"rel_vs_wq={rel_vs_wq:.6f} rel_W={rel_w:.6f} rel_Y={rel_y:.6f}",
        flush=True,
    )
    assert rel_vs_wq < 1e-2
    assert rel_y < 0.05
    print("ROUNDTRIP_TEST_PASS", flush=True)
    return 0


def run_dry_run_layer0(src_dir: Path, engine_dir: Path, plan_path: Path, calib_path: Path) -> int:
    """Verify full Layer 0 forward + real Hessian capture + sample EXL3 quant on 8 sequences (<3 GiB VRAM)."""
    sys.path.insert(0, str(engine_dir))
    scripts_dir = engine_dir.parent / "scripts"
    if scripts_dir.exists():
        sys.path.insert(0, str(scripts_dir))
    from reference.attention import CsaState  # type: ignore
    from reference.config import Config  # type: ignore
    from reference.hc import hc_post  # type: ignore
    from reference.model import Block  # type: ignore
    from reference.moe import route  # type: ignore
    from reference.ops import Numerics, bf16, swiglu_clamp  # type: ignore

    dev = torch.device("cuda:0")
    cfg = Config.from_file(src_dir / "config.json")
    reader = Src1214Reader(src_dir)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    calib = torch.load(calib_path, map_location="cpu", weights_only=False)
    seqs = calib["sequences"][:8]
    print(f"[dry-run] Loaded {len(seqs)} sequences ({sum(len(s) for s in seqs)} tokens)", flush=True)

    # Embed 8 sequences via lazy row read
    emb_raw, _ = reader.read_raw("embed.weight")
    lw, h_accs, reg = build_layer_for_capture(0, cfg, reader, None, dev, is_mtp=False)
    blk = Block(cfg, 0, lw, Numerics())

    xs_ffn = []
    for ids in seqs:
        ids_i64 = ids.to(torch.int64)
        h = bf16(emb_raw[ids_i64].to(device=dev, dtype=torch.float32))
        st = h.unsqueeze(1).expand(-1, cfg.hc_mult, -1).contiguous()
        pos = torch.arange(ids_i64.numel(), device=dev)
        state = CsaState()
        post_a, comb_a, x_a, pre_a = blk._pre(st, lw.hc_attn, None, lw.attn_norm)
        st = hc_post(blk.attn(x_a, pos, state), st, post_a, comb_a)
        post_f, comb_f, x_f, pre_f = blk._pre(st, lw.hc_ffn, pre_a, lw.ffn_norm)
        xs_ffn.append(x_f.to(torch.bfloat16).cpu())
        # Also run shared expert to populate ffn_in + shared_mid Hessians
        _ = blk.moe.shared(x_f)
    del emb_raw

    # Check captured dense Hessians
    for bname, acc in sorted(h_accs.items()):
        assert acc.count > 0 and acc.H is not None and torch.isfinite(acc.H).all(), f"Bad Hessian {bname}"
        print(f"[dry-run] Captured H[{bname:12s}]: shape={tuple(acc.H.shape)} count={acc.count}", flush=True)

    # Test routing + 4 sample routed experts (forward + Hessian + batched quantize_exl3_batch)
    x_all = torch.cat(xs_ffn, dim=0).to(device=dev, dtype=torch.float32)
    weights, ids = route(x_all, lw.moe.gate, lw.moe.bias, cfg.num_experts_per_tok, cfg.routed_scaling_factor, cfg.norm_topk_prob)
    unique_e = torch.unique(ids).tolist()[:4]
    print(f"[dry-run] Routed to {len(torch.unique(ids))} unique experts; testing 4 sample experts: {unique_e}", flush=True)

    # Free attention weights before quantizing
    for lin in reg:
        lin.release()
    torch.cuda.empty_cache()

    # Quantize 3 dense projections (wq_a, wo_a.slice.0, shared_experts.w1)
    exl3_spec = plan["exl3_tensors"]
    dense_test = ["layers.0.attn.wq_a", "layers.0.attn.wo_a.slice.0", "layers.0.ffn.shared_experts.w1"]
    items = []
    h_table: dict[int, tuple[torch.Tensor | None, int, int]] = {}
    for idx_i, nm in enumerate(dense_test):
        bkt = dense_name_to_bucket(nm)
        h_table[idx_i] = h_accs[bkt].to_cpu_tuple()
        w_kn = reader.load_linear_weight(nm, device="cpu", out_dtype=torch.float32).T.contiguous()
        items.append({"name": nm, "bits": exl3_spec[nm]["bits"], "w_kn": w_kn, "h_id": idx_i})
    out_d, err_d = quantize_items_local(items, h_table, dev)
    for nm in dense_test:
        tr = out_d[f"{nm}.trellis"]
        assert tuple(tr.shape) == tuple(exl3_spec[nm]["trellis_shape"]), f"Shape mismatch {nm}: {tr.shape}"
        print(f"[dry-run] Quantized {nm:35s} K={exl3_spec[nm]['bits']} shape={tuple(tr.shape)} proxy_err={err_d[nm]:.6f}", flush=True)

    # Quantize 4 routed experts (w1, w3, w2) with real routed Hessians
    exp_items = []
    exp_h: dict[int, tuple[torch.Tensor | None, int, int]] = {}
    hid = 0
    for e in unique_e:
        tok, _slot = (ids == e).nonzero(as_tuple=True)
        h_x = x_all.index_select(0, tok)
        H_in = (h_x.T @ h_x).cpu()
        cnt = int(h_x.shape[0])
        w1 = reader.load_linear_weight(f"layers.0.ffn.experts.{e}.w1", device=dev, out_dtype=torch.bfloat16)
        w3 = reader.load_linear_weight(f"layers.0.ffn.experts.{e}.w3", device=dev, out_dtype=torch.bfloat16)
        w2 = reader.load_linear_weight(f"layers.0.ffn.experts.{e}.w2", device="cpu", out_dtype=torch.float32)
        g = torch.nn.functional.linear(h_x.to(torch.bfloat16), w1).float()
        u = torch.nn.functional.linear(h_x.to(torch.bfloat16), w3).float()
        act = swiglu_clamp(g, u, cfg.swiglu_limit)
        H_mid = (act.T @ act).cpu()

        hid_in = hid
        exp_h[hid_in] = (H_in, cnt, cfg.hidden_size)
        hid += 1
        hid_mid = hid
        exp_h[hid_mid] = (H_mid, cnt, cfg.moe_intermediate_size)
        hid += 1

        for suf, w_ten, h_ref in [
            ("w1", w1.float().cpu().T.contiguous(), hid_in),
            ("w3", w3.float().cpu().T.contiguous(), hid_in),
            ("w2", w2.T.contiguous(), hid_mid),
        ]:
            nm = f"layers.0.ffn.experts.{e}.{suf}"
            exp_items.append({"name": nm, "bits": exl3_spec[nm]["bits"], "w_kn": w_ten, "h_id": h_ref})
        del w1, w3, w2, g, u, act

    out_e, err_e = quantize_items_local(exp_items, exp_h, dev)
    for it in exp_items:
        nm = it["name"]
        tr = out_e[f"{nm}.trellis"]
        assert tuple(tr.shape) == tuple(exl3_spec[nm]["trellis_shape"]), f"Shape mismatch {nm}: {tr.shape}"
    print(f"[dry-run] Quantized {len(exp_items)} expert tensors; mean proxy_err={sum(err_e.values())/len(err_e):.6f}", flush=True)
    print("DRY_RUN_LAYER0_PASS", flush=True)
    return 0


def pack_native_shard(reader: Src1214Reader, plan: dict[str, Any], out_dir: Path) -> None:
    dst = out_dir / "native.safetensors"
    if dst.exists():
        print(f"[native] {dst} already exists, skipping.", flush=True)
        return
    native_spec = plan["native_tensors"]
    keys = sorted(k for k, info in native_spec.items() if info["shard"] == "native.safetensors")
    print(f"[native] Packing {len(keys)} native tensors -> {dst}", flush=True)
    tensors: dict[str, torch.Tensor] = {}
    for k in keys:
        t, _ = reader.read_raw(k)
        tensors[k] = t
    save_safetensors_atomic(tensors, dst)
    print(f"[native] DONE {dst} ({dst.stat().st_size / (1024**2):.1f} MiB)", flush=True)


def run_full_quantization(
    src_dir: Path,
    engine_dir: Path,
    plan_path: Path,
    calib_path: Path,
    out_dir: Path,
    remote_worker: str | None,
    expert_group: int = 16,
    aux_listen: str | None = None,
) -> int:
    """Full resumable 40-layer + head + mtp.0..2 EXL3 quantization (1-GPU or 2-GPU with Spark-2)."""
    sys.path.insert(0, str(engine_dir))
    scripts_dir = engine_dir.parent / "scripts"
    if scripts_dir.exists():
        sys.path.insert(0, str(scripts_dir))
    from reference.attention import CsaState, attend  # type: ignore
    from reference.config import Config  # type: ignore
    from reference.engram import NgramHasher, build_compressed_token_map  # type: ignore
    from reference.hc import hc_collapse, hc_post  # type: ignore
    from reference.loader import SafetensorsDir  # type: ignore
    from reference.model import Block  # type: ignore
    from reference.moe import route  # type: ignore
    from reference.ops import Numerics, bf16, linear_out, rms_norm, swiglu_clamp  # type: ignore

    t_all = time.time()
    dev = torch.device("cuda:0")
    torch.linalg.cholesky(torch.eye(16, device=dev))

    out_dir.mkdir(parents=True, exist_ok=True)
    state_dir = WORK_DIR / "run_state"
    state_dir.mkdir(parents=True, exist_ok=True)

    cfg = Config.from_file(src_dir / "config.json")
    reader = Src1214Reader(src_dir)
    engram_src = SafetensorsDir(src_dir)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    exl3_spec = plan["exl3_tensors"]
    native_spec = plan["native_tensors"]

    # 1. Pack native.safetensors first
    pack_native_shard(reader, plan, out_dir)

    # 2. Load calibration sequences & build Engram NgramHasher
    calib = torch.load(calib_path, map_location="cpu", weights_only=False)
    seqs: list[torch.Tensor] = calib["sequences"]
    lengths = [int(s.numel()) for s in seqs]
    total_tokens = sum(lengths)
    print(f"[run] Loaded calib: {len(seqs)} seqs, {total_tokens:,} tokens", flush=True)

    lookup, n_comp = build_compressed_token_map(str(src_dir / "tokenizer.json"))
    assert n_comp == cfg.engram_compressed_vocab_size
    hasher = NgramHasher(cfg, lookup)
    seq_hashes = [hasher(s.to(torch.int64).cpu()) for s in seqs]
    print(f"[run] Computed Engram n-gram hashes for {len(seqs)} seqs", flush=True)

    # Connect to Spark-2 worker if specified, and start optional Aux GPU server (e.g. RTX 4070 Ti)
    remote = RemoteWorkerClient(remote_worker) if remote_worker else None
    aux_server = AuxWorkServer(aux_listen) if aux_listen else None

    # 3. Determine resume layer (search downward for highest saved streams_L{L}.bin + meta_L{L}.pt)
    resume_L = 0
    for L in range(cfg.num_hidden_layers, 0, -1):
        if (state_dir / f"streams_L{L}.bin").exists() and (state_dir / f"meta_L{L}.pt").exists():
            if all((out_dir / f"layer-{j:02d}.safetensors").exists() for j in range(L)):
                resume_L = L
                break
    print(f"[run] Resuming from layer {resume_L} / {cfg.num_hidden_layers}", flush=True)

    # Initialize streams_L0.bin if starting from 0
    streams_0 = state_dir / "streams_L0.bin"
    if resume_L == 0 and not streams_0.exists():
        print("[run] Initializing streams_L0.bin from embed.weight...", flush=True)
        emb_raw, _ = reader.read_raw("embed.weight")
        init_streams = []
        for s in seqs:
            h = bf16(emb_raw[s.to(torch.int64)].to(torch.float32)).to(torch.bfloat16)
            init_streams.append(h.unsqueeze(1).expand(-1, cfg.hc_mult, -1).contiguous())
        write_streams_file(streams_0, init_streams)
        del emb_raw, init_streams
        gc.collect()

    # Load or initialize per-sequence pre_mix, CsaState, and aux taps
    meta_ckpt = state_dir / f"meta_L{resume_L}.pt"
    if resume_L > 0 and meta_ckpt.exists():
        st_meta = torch.load(meta_ckpt, map_location="cpu", weights_only=False)
        pre_list: list[torch.Tensor | None] = st_meta["pre_list"]
        csa_states: list[CsaState] = st_meta["csa_states"]
        aux_taps: dict[int, list[torch.Tensor]] = st_meta["aux_taps"]
    else:
        pre_list = [None] * len(seqs)
        csa_states = [CsaState() for _ in seqs]
        aux_taps = {}

    save_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    pending_save: concurrent.futures.Future | None = None

    def _bg_save_layer(
        layer_idx: int,
        out_tensors_ref: dict[str, torch.Tensor],
        dst_path: Path,
        meta_obj: dict[str, Any],
        st_dir: Path,
    ) -> None:
        t_sv = time.time()
        save_safetensors_atomic(out_tensors_ref, dst_path)
        sz_gib = dst_path.stat().st_size / (1024**3)
        out_tensors_ref.clear()
        meta_tmp = st_dir / f"meta_L{layer_idx + 1}.pt.tmp"
        meta_dst = st_dir / f"meta_L{layer_idx + 1}.pt"
        torch.save(meta_obj, meta_tmp)
        os.replace(meta_tmp, meta_dst)
        meta_obj.clear()
        (st_dir / f"streams_L{layer_idx}.bin").unlink(missing_ok=True)
        (st_dir / f"meta_L{layer_idx}.pt").unlink(missing_ok=True)
        print(
            f"[L{layer_idx:02d}] SAVED {dst_path} ({sz_gib:.2f} GiB) + meta_L{layer_idx + 1}.pt "
            f"in {time.time() - t_sv:.1f}s [async]",
            flush=True,
        )

    try:
        completed_3gpu_secs: list[float] = []
        # 4. Layer-by-layer forward + 2-GPU EXL3 quantization (layers 0 .. 39)
        for L in range(resume_L, cfg.num_hidden_layers):
            t_layer = time.time()
            layer_dst = out_dir / f"layer-{L:02d}.safetensors"
            print(f"\n================ LAYER {L:02d} / {cfg.num_hidden_layers - 1} ================", flush=True)
            if aux_server is not None:
                avg_3g = sum(completed_3gpu_secs[-5:]) / len(completed_3gpu_secs[-5:]) if completed_3gpu_secs else 1950.0
                aux_server.update_progress(
                    layer=L,
                    phase="Engram+Attention" if L in cfg.engram_layer_ids else "Attention",
                    exp_base=0,
                    exp_group=0,
                    n_exp=cfg.n_routed_experts,
                    layer_t0=t_layer,
                    avg_3gpu_s=avg_3g,
                    counts={"s1": 0, "s2": 0, "aux": 0},
                )

            lw, h_accs, reg = build_layer_for_capture(L, cfg, reader, engram_src, dev, is_mtp=False)
            blk = Block(cfg, L, lw, Numerics())

            # Pass 1: Engram + Attention + Shared Expert over all sequences (streams read from disk)
            t_attn = time.time()
            x_ffn_all = torch.empty((total_tokens, cfg.hidden_size), dtype=torch.bfloat16)
            post_f_list: list[torch.Tensor] = []
            comb_f_list: list[torch.Tensor] = []
            new_pre_list: list[torch.Tensor] = []

            # Write post-attn streams to temporary file so we don't hold 50 GiB in RAM
            post_attn_path = state_dir / f"streams_L{L}_mid.bin"
            fd_mid = os.open(str(post_attn_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            tok_cursor = 0
            written_mid = 0
            try:
                for i, st_cpu in enumerate(iter_streams_file(state_dir / f"streams_L{L}.bin", lengths, cfg.hc_mult, cfg.hidden_size)):
                    t_i = st_cpu.shape[0]
                    st = st_cpu.to(device=dev, dtype=torch.float32)
                    pre_i = None if pre_list[i] is None else pre_list[i].to(device=dev, dtype=torch.float32)
                    pos = torch.arange(t_i, device=dev)
                    # Move CsaState tensors to GPU only for this sequence
                    csa = csa_states[i]
                    csa_gpu = CsaState(
                        ckv={k: v.to(device=dev, dtype=torch.float32) for k, v in csa.ckv.items()},
                        ikey={k: v.to(device=dev, dtype=torch.float32) for k, v in csa.ikey.items()},
                        topk=csa.topk.to(dev) if csa.topk is not None else None,
                        candidates=csa.candidates.to(dev) if csa.candidates is not None else None,
                    )

                    if blk.engram is not None:
                        st = blk.engram(st, seq_hashes[i], None)
                    post_a, comb_a, x_a, pre_a = blk._pre(st, lw.hc_attn, pre_i, lw.attn_norm)
                    st = hc_post(blk.attn(x_a, pos, csa_gpu), st, post_a, comb_a)
                    post_f, comb_f, x_f, pre_f = blk._pre(st, lw.hc_ffn, pre_a, lw.ffn_norm)

                    # Save updated CsaState back to CPU
                    csa_states[i] = CsaState(
                        ckv={k: v.to(dtype=torch.bfloat16, device="cpu") for k, v in csa_gpu.ckv.items()},
                        ikey={k: v.to(dtype=torch.bfloat16, device="cpu") for k, v in csa_gpu.ikey.items()},
                        topk=csa_gpu.topk.cpu() if csa_gpu.topk is not None else None,
                        candidates=csa_gpu.candidates.cpu() if csa_gpu.candidates is not None else None,
                    )

                    x_ffn_all[tok_cursor : tok_cursor + t_i] = x_f.to(torch.bfloat16).cpu()
                    tok_cursor += t_i
                    post_f_list.append(post_f.to(torch.bfloat16).cpu())
                    comb_f_list.append(comb_f.to(torch.bfloat16).cpu())
                    new_pre_list.append(pre_f.to(torch.bfloat16).cpu())

                    raw_st = st.to(torch.bfloat16).cpu().contiguous().view(torch.uint8).numpy().tobytes()
                    mv = memoryview(raw_st)
                    while mv:
                        nw = os.write(fd_mid, mv)
                        mv = mv[nw:]
                    written_mid += len(raw_st)
                    if written_mid >= 64 * 1024 * 1024:
                        os.fdatasync(fd_mid)
                        _drop_cache(fd_mid, 0, 0)
                        written_mid = 0
                os.fdatasync(fd_mid)
                _drop_cache(fd_mid, 0, 0)
            finally:
                os.close(fd_mid)
            print(f"[L{L:02d}] Attention+Engram pass done in {time.time() - t_attn:.1f}s", flush=True)

            # Pass 2: Shared expert + Router over x_ffn_all (chunked on GPU)
            t_moe = time.time()
            y_moe_all = torch.zeros((total_tokens, cfg.hidden_size), dtype=torch.bfloat16)
            all_weights = torch.empty((total_tokens, cfg.num_experts_per_tok), dtype=torch.float32)
            all_ids = torch.empty((total_tokens, cfg.num_experts_per_tok), dtype=torch.int32)
            chunk_tok = 65536
            for a in range(0, total_tokens, chunk_tok):
                b = min(a + chunk_tok, total_tokens)
                xc = x_ffn_all[a:b].to(device=dev, dtype=torch.float32)
                w_c, id_c = route(xc, lw.moe.gate, lw.moe.bias, cfg.num_experts_per_tok, cfg.routed_scaling_factor, cfg.norm_topk_prob)
                all_weights[a:b] = w_c.cpu()
                all_ids[a:b] = id_c.to(torch.int32).cpu()
                if lw.moe.shared is not None:
                    y_sh = blk.moe.shared(xc)
                    y_moe_all[a:b] = y_sh.to(torch.bfloat16).cpu()
                del xc, w_c, id_c

            # Free attention & shared-expert bf16 weights before quantization
            for lin in reg:
                lin.release()
            torch.cuda.empty_cache()

            # Quantize all non-expert EXL3 tensors of layer L right now!
            layer_out_tensors: dict[str, torch.Tensor] = {}
            shard_name = f"layer-{L:02d}.safetensors"
            layer_exl3_names = sorted(k for k, info in exl3_spec.items() if info["shard"] == shard_name)
            dense_names = [k for k in layer_exl3_names if ".experts." not in k]
            expert_names = [k for k in layer_exl3_names if ".experts." in k]

            # Build dense quantization items
            bkt_to_hid: dict[str, int] = {}
            dense_h_table: dict[int, tuple[torch.Tensor | None, int, int]] = {}
            dense_items: list[dict[str, Any]] = []
            for nm in dense_names:
                bkt = dense_name_to_bucket(nm)
                if bkt not in bkt_to_hid:
                    hid = len(bkt_to_hid)
                    bkt_to_hid[bkt] = hid
                    dense_h_table[hid] = h_accs[bkt].to_cpu_tuple()
                w_kn = reader.load_linear_weight(nm, device="cpu", out_dtype=torch.float32).T.contiguous()
                dense_items.append({"name": nm, "bits": exl3_spec[nm]["bits"], "w_kn": w_kn, "h_id": bkt_to_hid[bkt]})

            t_qd = time.time()
            if aux_server is not None:
                aux_server.update_progress(phase="Dense EXL3")
            qd_tensors, qd_errs = quantize_items_2gpu(dense_items, dense_h_table, dev, remote)
            layer_out_tensors.update(qd_tensors)
            del dense_items, dense_h_table, qd_tensors
            for acc in h_accs.values():
                acc.clear()
            torch.cuda.empty_cache()
            print(
                f"[L{L:02d}] Dense EXL3 ({len(dense_names)} tensors) done in {time.time() - t_qd:.1f}s "
                f"(mean err={sum(qd_errs.values())/max(1, len(qd_errs)):.5f})",
                flush=True,
            )

            # Pass 3: Streaming Routed Experts in groups of `expert_group` (forward + immediate 2-GPU EXL3 quant!)
            # Pre-index token lists per expert on CPU (fast O(T*k) sort!)
            flat_ids = all_ids.reshape(-1)
            order = torch.argsort(flat_ids, stable=True)
            sorted_ids = flat_ids[order]
            counts = torch.bincount(sorted_ids, minlength=cfg.n_routed_experts)
            offsets = torch.zeros(cfg.n_routed_experts + 1, dtype=torch.int64)
            offsets[1:] = torch.cumsum(counts, dim=0)
            tok_idx_sorted = (order // cfg.num_experts_per_tok).to(torch.int64)
            w_sorted = all_weights.reshape(-1)[order]

            t_exp_all = time.time()
            exp_errs_sum = 0.0
            exp_errs_cnt = 0
            layer_worker_counts = {"s1": 0, "s2": 0, "aux": 0}
            n_exp = cfg.n_routed_experts
            for e0 in range(0, n_exp, expert_group):
                e1 = min(e0 + expert_group, n_exp)
                w2_units: list[dict[str, Any]] = []
                w13_units: list[dict[str, Any]] = []
                grp_h: dict[int, tuple[torch.Tensor | None, int, int]] = {}
                hid_cur = 0

                for e in range(e0, e1):
                    s_off = int(offsets[e].item())
                    e_off = int(offsets[e + 1].item())
                    cnt = e_off - s_off
                    w1_f32 = reader.load_linear_weight(f"layers.{L}.ffn.experts.{e}.w1", device="cpu", out_dtype=torch.float32)
                    w3_f32 = reader.load_linear_weight(f"layers.{L}.ffn.experts.{e}.w3", device="cpu", out_dtype=torch.float32)
                    w2_f32 = reader.load_linear_weight(f"layers.{L}.ffn.experts.{e}.w2", device="cpu", out_dtype=torch.float32)

                    if cnt > 0:
                        t_idx = tok_idx_sorted[s_off:e_off]
                        w_sel = w_sorted[s_off:e_off]
                        w1_gpu = w1_f32.to(device=dev, dtype=torch.bfloat16)
                        w3_gpu = w3_f32.to(device=dev, dtype=torch.bfloat16)
                        w2_gpu = w2_f32.to(device=dev, dtype=torch.bfloat16)

                        H_in = torch.zeros((cfg.hidden_size, cfg.hidden_size), dtype=torch.float32, device=dev)
                        H_mid = torch.zeros((cfg.moe_intermediate_size, cfg.moe_intermediate_size), dtype=torch.float32, device=dev)
                        # Process expert tokens in sub-chunks of 32768 to keep VRAM low
                        for c0 in range(0, cnt, 32768):
                            c1 = min(c0 + 32768, cnt)
                            ti_c = t_idx[c0:c1]
                            hx = x_ffn_all[ti_c].to(device=dev, dtype=torch.float32)
                            H_in.addmm_(hx.T, hx)
                            hx_bf = hx.to(torch.bfloat16)
                            g = torch.nn.functional.linear(hx_bf, w1_gpu).float()
                            u = torch.nn.functional.linear(hx_bf, w3_gpu).float()
                            act = swiglu_clamp(g, u, cfg.swiglu_limit)
                            H_mid.addmm_(act.T, act)
                            down = torch.nn.functional.linear(act.to(torch.bfloat16), w2_gpu).float()
                            weighted = (down * w_sel[c0:c1].to(dev).unsqueeze(-1)).to(torch.bfloat16).cpu()
                            y_moe_all.index_add_(0, ti_c, weighted)
                            del hx, hx_bf, g, u, act, down, weighted

                        H_in_cpu = H_in.cpu()
                        H_mid_cpu = H_mid.cpu()
                        del w1_gpu, w3_gpu, w2_gpu, H_in, H_mid
                    else:
                        H_in_cpu = None
                        H_mid_cpu = None

                    hid_in = hid_cur
                    grp_h[hid_in] = (H_in_cpu, cnt, cfg.hidden_size)
                    hid_cur += 1
                    hid_mid = hid_cur
                    grp_h[hid_mid] = (H_mid_cpu, cnt, cfg.moe_intermediate_size)
                    hid_cur += 1

                    nm1 = f"layers.{L}.ffn.experts.{e}.w1"
                    nm3 = f"layers.{L}.ffn.experts.{e}.w3"
                    nm2 = f"layers.{L}.ffn.experts.{e}.w2"
                    w13_units.append({
                        "items": [
                            {"name": nm1, "bits": exl3_spec[nm1]["bits"], "w_kn": w1_f32.T.contiguous(), "h_id": hid_in},
                            {"name": nm3, "bits": exl3_spec[nm3]["bits"], "w_kn": w3_f32.T.contiguous(), "h_id": hid_in},
                        ],
                    })
                    w2_units.append({
                        "items": [
                            {"name": nm2, "bits": exl3_spec[nm2]["bits"], "w_kn": w2_f32.T.contiguous(), "h_id": hid_mid},
                        ],
                    })
                    del w1_f32, w3_f32, w2_f32

                # Quantize this group across Spark-1 + Spark-2 + optional RTX 4070 Ti (work-stealing!)
                if aux_server is not None:
                    aux_server.update_progress(
                        phase="Experts",
                        exp_base=e0,
                        exp_group=(e1 - e0),
                        counts=dict(layer_worker_counts),
                    )
                qt, qe, wc = quantize_experts_3gpu(w2_units, w13_units, grp_h, reader, dev, remote, aux_server)
                layer_out_tensors.update(qt)
                exp_errs_sum += sum(qe.values())
                exp_errs_cnt += len(qe)
                for wk in layer_worker_counts:
                    layer_worker_counts[wk] += wc[wk]
                if aux_server is not None:
                    aux_server.update_progress(
                        phase="Experts",
                        exp_base=e1,
                        exp_group=0,
                        counts=dict(layer_worker_counts),
                    )
                del w2_units, w13_units, grp_h, qt, qe
                torch.cuda.empty_cache()
                print(
                    f"[L{L:02d}] experts {e1}/{n_exp} ({time.time() - t_exp_all:.1f}s) "
                    f"[s1={layer_worker_counts['s1']} s2={layer_worker_counts['s2']} aux={layer_worker_counts['aux']}]",
                    flush=True,
                )

            print(
                f"[L{L:02d}] Routed experts ({n_exp}x3={len(expert_names)} tensors) done in {time.time() - t_exp_all:.1f}s "
                f"(mean err={exp_errs_sum/max(1, exp_errs_cnt):.5f})",
                flush=True,
            )

            # Copy any native tensors that belong to layer-XX.safetensors (if any)
            for nk, ninfo in native_spec.items():
                if ninfo["shard"] == shard_name:
                    t_nat, _ = reader.read_raw(nk)
                    layer_out_tensors[nk] = t_nat

            # Ensure previous layer's async save completed before starting next save
            if pending_save is not None:
                pending_save.result()
                pending_save = None

            # Pass 4: Apply hc_post(y_moe) on GPU and write streams_L{L+1}.bin + aux taps
            if aux_server is not None:
                aux_server.update_progress(phase="Saving", exp_base=n_exp, exp_group=0, counts=dict(layer_worker_counts))
            next_streams_path = state_dir / f"streams_L{L+1}.bin"
            fd_nxt = os.open(str(next_streams_path) + ".tmp", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            tok_cursor = 0
            written_nxt = 0
            want_aux = (L + 1) in cfg.aux_layer_ids
            if want_aux:
                aux_taps[L + 1] = []
            try:
                for i, st_mid in enumerate(iter_streams_file(post_attn_path, lengths, cfg.hc_mult, cfg.hidden_size)):
                    t_i = st_mid.shape[0]
                    y_i = y_moe_all[tok_cursor : tok_cursor + t_i].to(device=dev, dtype=torch.float32)
                    tok_cursor += t_i
                    st_out = hc_post(
                        y_i,
                        st_mid.to(device=dev, dtype=torch.float32),
                        post_f_list[i].to(device=dev, dtype=torch.float32),
                        comb_f_list[i].to(device=dev, dtype=torch.float32),
                    )
                    if want_aux:
                        aux_taps[L + 1].append(bf16(st_out.mean(dim=1)).to(torch.bfloat16).cpu())
                    raw_out = st_out.to(torch.bfloat16).cpu().contiguous().view(torch.uint8).numpy().tobytes()
                    del y_i, st_out
                    mv = memoryview(raw_out)
                    while mv:
                        nw = os.write(fd_nxt, mv)
                        mv = mv[nw:]
                    written_nxt += len(raw_out)
                    if written_nxt >= 64 * 1024 * 1024:
                        os.fdatasync(fd_nxt)
                        _drop_cache(fd_nxt, 0, 0)
                        written_nxt = 0
                os.fdatasync(fd_nxt)
                _drop_cache(fd_nxt, 0, 0)
            finally:
                os.close(fd_nxt)
            os.replace(str(next_streams_path) + ".tmp", next_streams_path)
            post_attn_path.unlink(missing_ok=True)

            pre_list = new_pre_list
            meta_snapshot = {
                "pre_list": list(pre_list),
                "csa_states": list(csa_states),
                "aux_taps": {k: list(v) for k, v in aux_taps.items()},
            }
            # Overlap layer-XX.safetensors + meta_L{L+1}.pt save with Layer L+1 Attention pass!
            pending_save = save_pool.submit(
                _bg_save_layer, L, layer_out_tensors, layer_dst, meta_snapshot, state_dir
            )
            del layer_out_tensors, meta_snapshot

            del x_ffn_all, y_moe_all, all_weights, all_ids, post_f_list, comb_f_list
            gc.collect()
            torch.cuda.empty_cache()
            layer_dt = time.time() - t_layer
            if L not in cfg.engram_layer_ids and layer_worker_counts["aux"] > 0:
                completed_3gpu_secs.append(layer_dt)
            print(f"[L{L:02d}] TOTAL layer time: {layer_dt:.1f}s (elapsed {(time.time() - t_all)/60:.1f}m)", flush=True)

        # Wait for final layer-39 async save before head+mtp
        if pending_save is not None:
            pending_save.result()
            pending_save = None

        # 5. Quantize head (6-bit) + mtp.0..2 (4-bit) -> head-mtp.safetensors
        head_mtp_dst = out_dir / "head-mtp.safetensors"
        if not head_mtp_dst.exists():
            print("\n================ HEAD + MTP (DSpark) ================", flush=True)
            torch.backends.cuda.matmul.allow_tf32 = False
            hm_tensors: dict[str, torch.Tensor] = {}

            # 5a. Head (6-bit): compute H_head from rms_norm(hc_collapse(streams_L40, pre_list), norm.weight)
            norm_w, _ = reader.read_raw("norm.weight")
            norm_w = norm_w.to(device=dev, dtype=torch.float32)
            H_head = torch.zeros((cfg.hidden_size, cfg.hidden_size), dtype=torch.float32, device=dev)
            head_cnt = 0
            for i, st_cpu in enumerate(iter_streams_file(state_dir / f"streams_L{cfg.num_hidden_layers}.bin", lengths, cfg.hc_mult, cfg.hidden_size)):
                st_g = st_cpu.to(device=dev, dtype=torch.float32)
                pre_g = pre_list[i].to(device=dev, dtype=torch.float32)
                hid = hc_collapse(st_g, pre_g)
                xh = bf16(rms_norm(hid, norm_w, cfg.rms_norm_eps)).float()
                H_head.addmm_(xh.T, xh)
                head_cnt += int(xh.shape[0])
            w_head_kn = reader.load_linear_weight("head", device="cpu", out_dtype=torch.float32).T.contiguous()
            qt_h, qe_h = quantize_items_local(
                [{"name": "head", "bits": exl3_spec["head"]["bits"], "w_kn": w_head_kn, "h_id": 0}],
                {0: (H_head.cpu(), head_cnt, cfg.hidden_size)},
                dev,
            )
            hm_tensors.update(qt_h)
            print(f"[head] Quantized head (K={exl3_spec['head']['bits']}) err={qe_h['head']:.6f}", flush=True)
            del H_head, w_head_kn, qt_h
            torch.cuda.empty_cache()

            # 5b. DSpark (mtp.0..2): capture Hessians for main_proj and mtp.0..2 blocks
            # Build main_x per sequence from aux_taps
            mp_w = reader.load_linear_weight("mtp.0.main_proj", device=dev, out_dtype=torch.bfloat16)
            mn_raw, _ = reader.read_raw("mtp.0.main_norm.weight")
            mn_w = mn_raw.to(device=dev, dtype=torch.float32)
            mp_in_dim = int(mp_w.shape[1])
            main_xs: list[torch.Tensor] = []
            # Sample up to 256 sequences for MTP draft calibration (fast & plenty of tokens)
            mtp_seq_indices = list(range(0, len(seqs), max(1, len(seqs) // 256)))[:256]
            mp_cnt = sum(int(aux_taps[cfg.aux_layer_ids[0]][si].shape[0]) for si in mtp_seq_indices)
            mp_scale = 1.0 / math.sqrt(max(1, mp_cnt))
            H_mp64 = torch.zeros((mp_in_dim, mp_in_dim), dtype=torch.float64, device=dev)
            for b0 in range(0, len(mtp_seq_indices), 16):
                batch_si = mtp_seq_indices[b0 : b0 + 16]
                xs_chunk = []
                for si in batch_si:
                    aux_cat = torch.cat([aux_taps[tap_L][si] for tap_L in cfg.aux_layer_ids], dim=-1).to(device=dev, dtype=torch.float32)
                    mx = bf16(rms_norm(torch.nn.functional.linear(aux_cat.to(torch.bfloat16), mp_w).float(), mn_w, cfg.rms_norm_eps))
                    main_xs.append(mx.to(torch.bfloat16).cpu())
                    xs_chunk.append(aux_cat)
                xb = torch.cat(xs_chunk, dim=0)
                xb.mul_(mp_scale)
                H_mp64.add_((xb.T @ xb).to(torch.float64))
                del xs_chunk, xb
            H_mp64 = 0.5 * (H_mp64 + H_mp64.T)
            H_mp64.diagonal().mul_(1.0 + 1e-3)
            H_mp_cpu = H_mp64.to(torch.float32).cpu().contiguous()
            del H_mp64
            torch.cuda.empty_cache()
            qt_mp, qe_mp = quantize_items_local(
                [{"name": "mtp.0.main_proj", "bits": exl3_spec["mtp.0.main_proj"]["bits"], "w_kn": mp_w.float().cpu().T.contiguous(), "h_id": 0}],
                {0: (H_mp_cpu, 1, mp_in_dim)},
                dev,
            )
            hm_tensors.update(qt_mp)
            print(f"[mtp] Quantized mtp.0.main_proj err={qe_mp['mtp.0.main_proj']:.6f}", flush=True)
            del mp_w, H_mp_cpu, qt_mp
            torch.cuda.empty_cache()

            # Build initial draft streams for sampled anchor positions (8 anchors per sampled seq -> ~2048 draft blocks x 16 = ~32K tokens)
            emb_raw, _ = reader.read_raw("embed.weight")
            n_draft = cfg.dspark_block_size
            draft_jobs: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []  # (seq_idx_in_main_xs, p_pos, streams, pre=None)
            for j_idx, si in enumerate(mtp_seq_indices):
                s = seqs[si]
                t_len = int(s.numel())
                if t_len < 32:
                    continue
                anchors = np.linspace(16, t_len - 1, num=min(8, t_len - 16), dtype=int).tolist()
                for p_pos in anchors:
                    anchor_tok = int(s[p_pos - 1].item())
                    d_ids = torch.tensor([anchor_tok] + [cfg.dspark_noise_token_id] * (n_draft - 1), dtype=torch.int64)
                    h = bf16(emb_raw[d_ids].to(torch.float32)).to(torch.bfloat16)
                    st = h.unsqueeze(1).expand(-1, cfg.hc_mult, -1).contiguous()
                    draft_jobs.append((j_idx, p_pos, st, None))
            del emb_raw

            # Run mtp.0, mtp.1, mtp.2 layer-major!
            for mi in range(cfg.num_nextn_predict_layers):
                L_mtp = cfg.num_hidden_layers + mi
                lw_m, h_accs_m, reg_m = build_layer_for_capture(L_mtp, cfg, reader, None, dev, is_mtp=True)
                blk_m = Block(cfg, L_mtp, lw_m, Numerics())
                xs_m: list[torch.Tensor] = []
                pf_m, cf_m, npre_m, mid_st_m = [], [], [], []

                for j_idx, p_pos, st_cpu, pre_cpu in draft_jobs:
                    st = st_cpu.to(device=dev, dtype=torch.float32)
                    pre_i = None if pre_cpu is None else pre_cpu.to(device=dev, dtype=torch.float32)
                    lo = max(0, p_pos - cfg.sliding_window)
                    ctx_pos = torch.arange(lo, p_pos, device=dev)
                    q_pos = torch.arange(p_pos, p_pos + n_draft, device=dev)
                    mx_slice = main_xs[j_idx][lo:p_pos].to(device=dev, dtype=torch.float32)

                    attn = blk_m.attn
                    ctx_kv = bf16(rms_norm(linear_out(attn.w.wkv, mx_slice), attn.w.kv_norm, cfg.rms_norm_eps))
                    ctx_k = attn.kv_rows(ctx_kv, ctx_pos)

                    def _draft_attn(x: torch.Tensor) -> torch.Tensor:
                        q, k_q, _ = attn.project(x, q_pos)
                        keys = torch.cat([ctx_k, k_q], dim=0)
                        visible = torch.ones((n_draft, keys.shape[0]), dtype=torch.bool, device=dev)
                        return attn.output(attend(q, keys, visible, attn.w.attn_sink), q_pos)

                    post_a, comb_a, x_a, pre_a = blk_m._pre(st, lw_m.hc_attn, pre_i, lw_m.attn_norm)
                    st = hc_post(_draft_attn(x_a), st, post_a, comb_a)
                    post_f, comb_f, x_f, pre_f = blk_m._pre(st, lw_m.hc_ffn, pre_a, lw_m.ffn_norm)
                    xs_m.append(x_f.to(torch.bfloat16).cpu())
                    pf_m.append(post_f.to(torch.bfloat16).cpu())
                    cf_m.append(comb_f.to(torch.bfloat16).cpu())
                    npre_m.append(pre_f.to(torch.bfloat16).cpu())
                    mid_st_m.append(st.to(torch.bfloat16).cpu())

                # MoE for mtp.mi
                n_exp_m, topk_m = cfg.experts_of(L_mtp)
                x_all_m = torch.cat(xs_m, dim=0)
                y_all_m = torch.zeros_like(x_all_m)
                w_m, id_m = route(x_all_m.to(device=dev, dtype=torch.float32), lw_m.moe.gate, lw_m.moe.bias, topk_m, cfg.routed_scaling_factor, cfg.norm_topk_prob)
                if lw_m.moe.shared is not None:
                    y_all_m = blk_m.moe.shared(x_all_m.to(device=dev, dtype=torch.float32)).to(torch.bfloat16).cpu()
                w_m_cpu, id_m_cpu = w_m.cpu(), id_m.cpu()
                for lin in reg_m:
                    lin.release()
                torch.cuda.empty_cache()

                # Quantize dense mtp.mi tensors
                mtp_prefix = f"mtp.{mi}."
                mtp_dense = sorted(k for k in exl3_spec if k.startswith(mtp_prefix) and ".experts." not in k and k != "mtp.0.main_proj")
                bkt_map_m: dict[str, int] = {}
                ht_m: dict[int, tuple[torch.Tensor | None, int, int]] = {}
                it_m: list[dict[str, Any]] = []
                for nm in mtp_dense:
                    bkt = dense_name_to_bucket(nm)
                    if bkt not in bkt_map_m:
                        bkt_map_m[bkt] = len(bkt_map_m)
                        ht_m[bkt_map_m[bkt]] = condition_h_tuple(h_accs_m[bkt].to_cpu_tuple())
                    w_kn = reader.load_linear_weight(nm, device="cpu", out_dtype=torch.float32).T.contiguous()
                    it_m.append({"name": nm, "bits": exl3_spec[nm]["bits"], "w_kn": w_kn, "h_id": bkt_map_m[bkt]})
                qt_md, _ = quantize_items_2gpu(it_m, ht_m, dev, remote)
                hm_tensors.update(qt_md)

                # Routed experts for mtp.mi (128 experts)
                for e0 in range(0, n_exp_m, expert_group):
                    e1 = min(e0 + expert_group, n_exp_m)
                    g_it, g_h, hc = [], {}, 0
                    for e in range(e0, e1):
                        tok, slot = (id_m_cpu == e).nonzero(as_tuple=True)
                        cnt = int(tok.numel())
                        w1_f = reader.load_linear_weight(f"mtp.{mi}.ffn.experts.{e}.w1", device="cpu", out_dtype=torch.float32)
                        w3_f = reader.load_linear_weight(f"mtp.{mi}.ffn.experts.{e}.w3", device="cpu", out_dtype=torch.float32)
                        w2_f = reader.load_linear_weight(f"mtp.{mi}.ffn.experts.{e}.w2", device="cpu", out_dtype=torch.float32)
                        if cnt > 0:
                            hx = x_all_m[tok].to(device=dev, dtype=torch.float32)
                            H_in = (hx.T @ hx).cpu()
                            g = torch.nn.functional.linear(hx.to(torch.bfloat16), w1_f.to(dev, torch.bfloat16)).float()
                            u = torch.nn.functional.linear(hx.to(torch.bfloat16), w3_f.to(dev, torch.bfloat16)).float()
                            act = swiglu_clamp(g, u, cfg.swiglu_limit)
                            H_mid = (act.T @ act).cpu()
                            down = torch.nn.functional.linear(act.to(torch.bfloat16), w2_f.to(dev, torch.bfloat16)).float()
                            y_all_m.index_add_(0, tok, (down * w_m_cpu[tok, slot].to(dev).unsqueeze(-1)).to(torch.bfloat16).cpu())
                        else:
                            H_in = H_mid = None
                        hid_in, hid_mid = hc, hc + 1
                        g_h[hid_in] = condition_h_tuple((H_in, cnt, cfg.hidden_size))
                        g_h[hid_mid] = condition_h_tuple((H_mid, cnt, cfg.moe_intermediate_size))
                        hc += 2
                        for suf, wt, hr in [("w1", w1_f.T.contiguous(), hid_in), ("w3", w3_f.T.contiguous(), hid_in), ("w2", w2_f.T.contiguous(), hid_mid)]:
                            nm = f"mtp.{mi}.ffn.experts.{e}.{suf}"
                            g_it.append({"name": nm, "bits": exl3_spec[nm]["bits"], "w_kn": wt, "h_id": hr})
                    qt_me, _ = quantize_items_2gpu(g_it, g_h, dev, remote)
                    hm_tensors.update(qt_me)

                # Update draft_jobs streams for next MTP block
                new_jobs = []
                cur = 0
                for idx_j, (j_idx, p_pos, _st, _pr) in enumerate(draft_jobs):
                    y_j = y_all_m[cur : cur + n_draft].to(torch.float32)
                    cur += n_draft
                    st_out = hc_post(y_j, mid_st_m[idx_j].to(torch.float32), pf_m[idx_j].to(torch.float32), cf_m[idx_j].to(torch.float32))
                    new_jobs.append((j_idx, p_pos, st_out.to(torch.bfloat16), npre_m[idx_j]))
                draft_jobs = new_jobs
                print(f"[mtp.{mi}] Done ({len(mtp_dense)} dense + {n_exp_m}x3 experts)", flush=True)

            # Copy any native tensors belonging to head-mtp.safetensors
            for nk, ninfo in native_spec.items():
                if ninfo["shard"] == "head-mtp.safetensors":
                    t_nat, _ = reader.read_raw(nk)
                    hm_tensors[nk] = t_nat

            save_safetensors_atomic(hm_tensors, head_mtp_dst)
            print(f"[head-mtp] SAVED {head_mtp_dst} ({head_mtp_dst.stat().st_size / (1024**3):.2f} GiB)", flush=True)

        # Clean up last streams_L40.bin
        (state_dir / f"streams_L{cfg.num_hidden_layers}.bin").unlink(missing_ok=True)
        (state_dir / f"meta_L{cfg.num_hidden_layers}.pt").unlink(missing_ok=True)

        # 6. Finalize index, config.json, tokenizer, SHA256SUMS
        finalize_checkpoint_meta(src_dir, plan, calib_path, out_dir)
        print(f"ALL_QUANTIZATION_COMPLETE in {(time.time() - t_all)/60:.1f} min", flush=True)
        return 0
    finally:
        if pending_save is not None:
            try:
                pending_save.result()
            except Exception as e:
                print(f"[bg-save] Warning during shutdown: {e}", flush=True)
        save_pool.shutdown(wait=True)
        if aux_server is not None:
            aux_server.shutdown()
        if remote is not None:
            remote.close()


def finalize_checkpoint_meta(src_dir: Path, plan: dict[str, Any], calib_path: Path, out_dir: Path) -> None:
    weight_map: dict[str, str] = {}
    total_size = 0
    for st in sorted(out_dir.glob("*.safetensors")):
        total_size += st.stat().st_size
        with open(st, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n).decode("utf-8"))
        hdr.pop("__metadata__", None)
        for k in hdr:
            weight_map[k] = st.name

    index = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")

    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    orig_qcfg = cfg.get("quantization_config", {})
    calib_meta = {}
    if calib_path.exists():
        c = torch.load(calib_path, map_location="cpu", weights_only=False)
        calib_meta = {
            "name": c.get("name", "calib-v4-1214"),
            "sequences": c.get("num_sequences", 0),
            "tokens": c.get("total_tokens", 0),
            "sha256": c.get("sha256", ""),
        }
    rev = (src_dir / "REVISION").read_text(encoding="utf-8").strip() if (src_dir / "REVISION").exists() else ""
    cfg["quantization_config"] = {
        "quant_method": "exl3",
        "version": "dsq-1 (exllamav3 1.5.4 quantize_exl3)",
        "avg_bits": 2.8003,
        "head_bits": 6.0,
        "mtp_bits": 4.0,
        "codebook": "mul1",
        "out_scales": "always",
        "source_model": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "source_revision": rev,
        "calibration": calib_meta,
        "original_quantization_config": orig_qcfg,
        "plan": "flash17",
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    for fname in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "LICENSE"):
        sp = src_dir / fname
        if sp.exists():
            shutil.copy2(sp, out_dir / fname)

    lines = []
    for p in sorted(out_dir.iterdir()):
        if not p.is_file() or p.name == "SHA256SUMS":
            continue
        h = hashlib.sha256()
        fd = os.open(str(p), os.O_RDONLY)
        try:
            off = 0
            while True:
                buf = os.read(fd, 16 * 1024 * 1024)
                if not buf:
                    break
                h.update(buf)
                _drop_cache(fd, off, len(buf))
                off += len(buf)
        finally:
            os.close(fd)
        lines.append(f"{h.hexdigest()}  {p.name}")
    (out_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[finalize] Wrote index ({len(weight_map)} keys), config.json, SHA256SUMS to {out_dir}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test-roundtrip", action="store_true")
    ap.add_argument("--dry-run-layer0", action="store_true")
    ap.add_argument("--pack-native-only", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--finalize-only", action="store_true")
    ap.add_argument("--src", type=Path, default=Path("/srv/models/dsv41-1214-src"))
    ap.add_argument("--engine", type=Path, default=Path("/engine"))
    ap.add_argument("--ref", type=Path, default=Path("/engine/reference"))
    ap.add_argument("--plan", type=Path, default=WORK_DIR / "flash17_plan.json")
    ap.add_argument("--calib", type=Path, default=WORK_DIR / "calib_v4_1214.pt")
    ap.add_argument("--out", type=Path, default=Path("/srv/models/flash1214"))
    ap.add_argument("--remote-worker", type=str, default=None, help="host:port of Spark-2 quant_worker_s2.py")
    ap.add_argument("--aux-listen", type=str, default=None, help="host:port to listen for optional 3rd GPU worker (e.g. <spark1-host>:29601)")
    ap.add_argument("--expert-group", type=int, default=16)
    args = ap.parse_args()

    if args.self_test_roundtrip:
        return run_self_test_roundtrip(args.src, args.ref)
    if args.dry_run_layer0:
        return run_dry_run_layer0(args.src, args.engine, args.plan, args.calib)

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    reader = Src1214Reader(args.src)

    if args.pack_native_only:
        pack_native_shard(reader, plan, args.out)
        return 0
    if args.finalize_only:
        finalize_checkpoint_meta(args.src, plan, args.calib, args.out)
        return 0
    if args.run:
        return run_full_quantization(
            args.src, args.engine, args.plan, args.calib, args.out, args.remote_worker, args.expert_group, args.aux_listen
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
