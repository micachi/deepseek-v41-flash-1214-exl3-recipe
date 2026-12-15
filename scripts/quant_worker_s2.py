#!/usr/bin/env python3
"""Persistent TCP GPU quantization worker for Spark-2 (rank 1).

Listens on --host 0.0.0.0 --port 29600 inside dsv41-exl3-quant:154 (--gpus all --network host).
Receives batched EXL3 quantization jobs from Spark-1 over 200GbE LAN, runs exllamav3 1.5.4
quantize_exl3 / quantize_exl3_batch on local cuda:0, and returns packed {suh, svh, trellis, mul1}.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import socket
import struct
import sys
import time
from typing import Any

import torch
from exllamav3.modules.quant.exl3_lib.quantize import (  # type: ignore
    quantize_exl3,
    quantize_exl3_batch,
)


def det_seed(name: str) -> int:
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:4], "little") & 0x7FFFFFFF


def recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = conn.recv_into(mv[got:], n - got)
        if r == 0:
            raise EOFError("Socket closed mid-message")
        got += r
    return bytes(buf)


def recv_msg(conn: socket.socket) -> dict[str, Any]:
    hdr = recv_exact(conn, 8)
    (length,) = struct.unpack("<Q", hdr)
    payload = recv_exact(conn, length)
    return torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)


def send_msg(conn: socket.socket, obj: dict[str, Any]) -> None:
    bio = io.BytesIO()
    torch.save(obj, bio)
    data = bio.getvalue()
    conn.sendall(struct.pack("<Q", len(data)))
    conn.sendall(data)


def make_qa(bits: int, device: torch.device, name: str) -> dict[str, Any]:
    return {
        "K": int(bits),
        "devices": [device],
        "mul1": True,
        "apply_out_scales": True,
        "sigma_reg": 0.025,
        "seed": det_seed(name),
    }


def make_h(H_sum: torch.Tensor | None, count: int, name: str, device: torch.device, k_dim: int) -> dict[str, Any]:
    if H_sum is None or count <= 0:
        return {
            "H": torch.empty((k_dim, k_dim), device="meta"),
            "count": 0,
            "finalized": False,
            "first_key": name,
            "device": device,
        }
    return {
        "H": H_sum.to(device=device, dtype=torch.float32),
        "count": int(count),
        "finalized": False,
        "first_key": name,
        "device": device,
    }


def handle_quant_batch(req: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Quantize a list of items: each item is dict(name, bits, w_kn, H_id, count) with shared H_table."""
    t0 = time.time()
    h_table_raw: dict[int, tuple[torch.Tensor | None, int, int]] = req["h_table"]
    items: list[dict[str, Any]] = req["items"]

    # Build H_data objects keyed by h_id (preserving shared H_data identity!)
    h_objs: dict[int, dict[str, Any]] = {}
    for hid, (h_ten, cnt, k_dim) in h_table_raw.items():
        h_objs[hid] = make_h(h_ten, cnt, f"hid_{hid}", device, k_dim)

    out_tensors: dict[str, torch.Tensor] = {}
    errors: dict[str, float] = {}

    # Group by (bits, shape, shared_h_group) for optimal quantize_exl3_batch
    # Separate items into:
    # 1) Groups sharing the exact same h_id and same bits (e.g. w1 + w3 of expert e)
    # 2) Same-bits, same-shape distinct-H items (e.g. experts.*.w2)
    by_bits_shape: dict[tuple[int, tuple[int, int]], list[dict[str, Any]]] = {}
    for it in items:
        key = (int(it["bits"]), tuple(it["w_kn"].shape))
        by_bits_shape.setdefault(key, []).append(it)

    for (bits, _shp), grp in by_bits_shape.items():
        # Sub-batch up to 16 tensors at a time
        for i in range(0, len(grp), 16):
            chunk = grp[i : i + 16]
            if len(chunk) == 1:
                it = chunk[0]
                nm = it["name"]
                qa = make_qa(bits, device, nm)
                _, err, ot = quantize_exl3(it["w_kn"].float().to(device), h_objs[it["h_id"]], qa, return_weight_q=False)
                errors[nm] = float(err)
                for suf, ten in ot.items():
                    out_tensors[f"{nm}.{suf}"] = ten.cpu()
            else:
                # Check if all share same h_id or all distinct; quantize_exl3_batch handles both!
                ws = [it["w_kn"].float() for it in chunk]
                hds = [h_objs[it["h_id"]] for it in chunk]
                qas = [make_qa(bits, device, it["name"]) for it in chunk]
                # Ensure if partially shared, split by shared vs distinct
                if len({it["h_id"] for it in chunk}) in (1, len(chunk)):
                    res = quantize_exl3_batch(ws, hds, qas)
                    for it, (err, ot) in zip(chunk, res):
                        errors[it["name"]] = float(err)
                        for suf, ten in ot.items():
                            out_tensors[f"{it['name']}.{suf}"] = ten.cpu()
                else:
                    # Mixed shared H_ids (e.g. pairs of w1+w3 from 8 experts -> 8 distinct H_ids, 2 each):
                    # Split into wave 0 (first occurrence of each h_id) and wave 1 (second occurrence)
                    # so each wave has all-distinct H_ids -> full ldlq_batched speed!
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
                            qa = make_qa(bits, device, it["name"])
                            _, err, ot = quantize_exl3(it["w_kn"].float().to(device), h_objs[it["h_id"]], qa, return_weight_q=False)
                            errors[it["name"]] = float(err)
                            for suf, ten in ot.items():
                                out_tensors[f"{it['name']}.{suf}"] = ten.cpu()
                        else:
                            res = quantize_exl3_batch(
                                [it["w_kn"].float() for it in wave],
                                [h_objs[it["h_id"]] for it in wave],
                                [make_qa(bits, device, it["name"]) for it in wave],
                            )
                            for it, (err, ot) in zip(wave, res):
                                errors[it["name"]] = float(err)
                                for suf, ten in ot.items():
                                    out_tensors[f"{it['name']}.{suf}"] = ten.cpu()

    del h_objs
    torch.cuda.empty_cache()
    dt = time.time() - t0
    return {"ok": True, "tensors": out_tensors, "errors": errors, "elapsed_s": dt}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=29600)
    args = ap.parse_args()

    device = torch.device("cuda:0")
    # Warm CUDA linalg once
    torch.linalg.cholesky(torch.eye(16, device=device))

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(4)
    print(f"[worker-s2] Listening on {args.host}:{args.port} ({torch.cuda.get_device_name(0)})", flush=True)

    while True:
        conn, addr = srv.accept()
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            while True:
                try:
                    req = recv_msg(conn)
                except EOFError:
                    break
                cmd = req.get("cmd")
                if cmd == "ping":
                    send_msg(conn, {"ok": True, "gpu": torch.cuda.get_device_name(0)})
                elif cmd == "shutdown":
                    send_msg(conn, {"ok": True})
                    print("[worker-s2] Shutdown requested, exiting.", flush=True)
                    return 0
                elif cmd == "quant_batch":
                    resp = handle_quant_batch(req, device)
                    send_msg(conn, resp)
                else:
                    send_msg(conn, {"ok": False, "error": f"Unknown cmd {cmd!r}"})
        except Exception as e:
            print(f"[worker-s2] Error handling {addr}: {e}", flush=True)
            try:
                send_msg(conn, {"ok": False, "error": str(e)})
            except Exception:
                pass
        finally:
            conn.close()


if __name__ == "__main__":
    sys.exit(main())
