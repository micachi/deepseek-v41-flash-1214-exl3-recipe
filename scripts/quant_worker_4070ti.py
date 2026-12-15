#!/usr/bin/env python3
"""Windows RTX 4070 Ti auxiliary EXL3 quantization worker (reverse-connects to Spark-1 over Tailscale).

Features:
- Connects outbound to Spark-1 (e.g. <spark1-host>:29601) — zero Windows Firewall prompts needed.
- Auto-reconnects cleanly while Spark-1 is between layers (Attention/save phases).
- --stop-at HH:MM (local time, default 19:20): finishes in-flight batch, sends {"cmd": "bye"},
  releases 100% VRAM, and exits 0 cleanly well before 19:30 JST.
- Bit-exact compact wire unpacking:
    * ("mxfp4", w_u8, s_u8) -> exact OCP E2M1 + UE8M0 dequant on GPU -> [K, N] float32 (6.27 MB vs 47.2 MB)
    * ("tril", h_tril_1d, k_dim) -> exact symmetric [k_dim, k_dim] float32 (10.6 MB for w2 vs 21.2 MB)
- VRAM-safe micro-batching (max_batch_w2=4, max_batch_w13=2, empty_cache after each batch -> <3 GiB peak).
"""

from __future__ import annotations

import argparse
import collections
import ctypes
import datetime
import hashlib
import io
import os
import socket
import struct
import sys
import threading
import time
from typing import Any

import torch
from exllamav3.modules.quant.exl3_lib.quantize import (  # type: ignore
    quantize_exl3,
    quantize_exl3_batch,
)

_FP4_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
_TRIL_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
_MONO_LOCK = threading.Lock()
_MONO_STATE: dict[str, Any] = {
    "layer": -1,
    "exp_done": 0,
    "counts": {"s1": 0, "s2": 0, "aux": 0},
}


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [worker-4070ti] {msg}", flush=True)


def det_seed(name: str) -> int:
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:4], "little") & 0x7FFFFFFF


def past_deadline(stop_hm: tuple[int, int] | None) -> bool:
    if stop_hm is None:
        return False
    now = datetime.datetime.now()
    return (now.hour, now.minute) >= stop_hm


def format_prog_eta(prog: dict[str, Any] | None, stop_hm: tuple[int, int] | None) -> tuple[str, str]:
    """Return (header_str, eta_str) in Japanese with piecewise 3-GPU -> 2-GPU ETA."""
    if not prog:
        return "[進捗取得中]", ""
    L = int(prog.get("layer", 0))
    total_L = int(prog.get("total_layers", 40))
    phase = str(prog.get("phase", ""))
    exp_done = int(prog.get("exp_done", 0))
    n_exp = max(1, int(prog.get("n_exp", 384)))
    elapsed_s = float(prog.get("layer_elapsed_s", 0.0))
    avg_3g = float(prog.get("avg_3gpu_s", 1950.0))
    avg_2g = float(prog.get("avg_2gpu_s", 2520.0))
    raw_cnts = prog.get("counts") or {}

    with _MONO_LOCK:
        if L != _MONO_STATE["layer"]:
            _MONO_STATE["layer"] = L
            _MONO_STATE["exp_done"] = 0
            _MONO_STATE["counts"] = {"s1": 0, "s2": 0, "aux": 0}
        if phase in ("Experts", "Saving"):
            exp_done = max(exp_done, _MONO_STATE["exp_done"])
            _MONO_STATE["exp_done"] = exp_done
        cnts = {}
        for k in ("s1", "s2", "aux"):
            v = max(int(raw_cnts.get(k, 0)), _MONO_STATE["counts"][k])
            _MONO_STATE["counts"][k] = v
            cnts[k] = v

    engram_extra = 2100.0 if L == 14 else 0.0
    est_this_s = avg_3g + engram_extra

    if phase in ("Attention", "Engram+Attention", "Dense EXL3"):
        attn_est = 2650.0 if L == 14 else 520.0
        frac = min(0.22, 0.22 * (elapsed_s / max(1.0, attn_est)))
        phase_str = f"{phase} (経過 {elapsed_s / 60.0:.1f}分)"
    elif phase == "Experts":
        frac = 0.22 + 0.73 * (exp_done / n_exp)
        phase_str = f"Experts {exp_done}/{n_exp}"
    elif phase == "Saving":
        frac = 0.97
        phase_str = "保存/ストリーム書出"
    else:
        frac = 0.0
        phase_str = phase

    pct = min(99.9, (L + frac) / (total_L + 1.0) * 100.0)
    header = f"[全体 {pct:4.1f}% | L{L:02d}/{total_L - 1} {phase_str}]"

    # Remaining time in current layer
    if phase == "Experts" and exp_done > 0:
        # Estimate remaining experts time smoothly from avg_3g - ~620s non-expert
        exp_budget = max(900.0, avg_3g - 620.0)
        rem_cur_s = max(60.0, exp_budget * (1.0 - exp_done / n_exp) + 120.0)
    else:
        rem_cur_s = max(60.0, est_this_s - elapsed_s)

    # Piecewise remaining time for layers L+1 .. total_L-1 + head-mtp (1500s)
    now = datetime.datetime.now()
    if stop_hm is None:
        rem_3gpu_window_s = float("inf")
    else:
        rem_3gpu_window_s = 0.0
        stop_dt = now.replace(hour=stop_hm[0], minute=stop_hm[1], second=0, microsecond=0)
        if stop_dt > now:
            rem_3gpu_window_s = (stop_dt - now).total_seconds()

    rem_total_s = rem_cur_s
    rem_3g_left = max(0.0, rem_3gpu_window_s - rem_cur_s)
    proj_L_at_stop = L + (1 if rem_cur_s <= rem_3gpu_window_s else 0)

    for nxt in range(L + 1, total_L):
        extra = 2100.0 if nxt == 14 else 0.0
        if rem_3g_left >= avg_3g + extra:
            rem_total_s += avg_3g + extra
            rem_3g_left -= (avg_3g + extra)
            proj_L_at_stop = nxt + 1
        elif rem_3g_left > 0.0:
            # Partial layer in 3-GPU, remainder in 2-GPU
            ratio_3g = rem_3g_left / (avg_3g + extra)
            rem_total_s += rem_3g_left + (1.0 - ratio_3g) * (avg_2g + extra)
            rem_3g_left = 0.0
            proj_L_at_stop = nxt
        else:
            rem_total_s += avg_2g + extra

    rem_total_s += 1500.0  # head + mtp.0..2
    eta_dt = now + datetime.timedelta(seconds=rem_total_s)
    eta_hm = eta_dt.strftime("%m/%d %H:%M") if eta_dt.date() != now.date() else eta_dt.strftime("%H:%M")

    split_str = f"s1:{cnts.get('s1', 0)} s2:{cnts.get('s2', 0)} 4070Ti:{cnts.get('aux', 0)}"
    stop_tag = f" / {stop_hm[0]:02d}:{stop_hm[1]:02d}時点~L{min(total_L, proj_L_at_stop):02d}" if stop_hm else ""
    eta_str = f"{split_str} | 層残~{rem_cur_s / 60.0:.0f}分 | 完了予想 {eta_hm} (残{rem_total_s / 3600.0:.1f}h{stop_tag})"
    return header, eta_str


def recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = conn.recv_into(mv[got:], n - got)
        if r == 0:
            raise EOFError("Socket closed")
        got += r
    return bytes(buf)


def recv_msg(conn: socket.socket) -> dict[str, Any]:
    (length,) = struct.unpack("<Q", recv_exact(conn, 8))
    return torch.load(io.BytesIO(recv_exact(conn, length)), map_location="cpu", weights_only=False)


def send_msg(conn: socket.socket, obj: dict[str, Any]) -> None:
    bio = io.BytesIO()
    torch.save(obj, bio)
    data = bio.getvalue()
    conn.sendall(struct.pack("<Q", len(data)))
    conn.sendall(data)


def _ue8m0_to_f32(scale_u8: torch.Tensor) -> torch.Tensor:
    s_i32 = scale_u8.to(torch.int32)
    out = (s_i32 << 23).view(torch.float32)
    if (s_i32 == 0).any():
        out = torch.where(s_i32 == 0, torch.full_like(out, 2.0**-127), out)
    return out


def unpack_weight_kn(payload: tuple, device: torch.device) -> torch.Tensor:
    kind = payload[0]
    if kind == "mxfp4":
        _, w_u8, s_u8 = payload
        w_u8 = w_u8.to(device)
        s_u8 = s_u8.to(device)
        m, k_half = w_u8.shape
        k = k_half * 2
        lut = _FP4_E2M1_LUT.to(device)
        lo = (w_u8 & 0x0F).to(torch.long)
        hi = ((w_u8 >> 4) & 0x0F).to(torch.long)
        unpacked = torch.empty((m, k), dtype=torch.float32, device=device)
        unpacked[:, 0::2] = lut[lo]
        unpacked[:, 1::2] = lut[hi]
        s = _ue8m0_to_f32(s_u8)
        w_out_in = (unpacked.view(m, k // 32, 32) * s[:, :, None]).reshape(m, k)
        # Return [K, N] = [in_features, out_features] on CPU for stager or GPU
        return w_out_in.T.contiguous()
    elif kind == "f32":
        return payload[1].to(device=device, dtype=torch.float32).contiguous()
    else:
        raise ValueError(f"Unknown weight payload kind {kind!r}")


def unpack_hessian(h_entry: tuple, device: torch.device) -> tuple[torch.Tensor | None, int, int]:
    kind = h_entry[0]
    if kind == "none":
        _, cnt, k_dim = h_entry
        return None, int(cnt), int(k_dim)
    elif kind == "tril":
        _, h_tril, cnt, k_dim = h_entry
        k_dim = int(k_dim)
        if k_dim not in _TRIL_CACHE:
            r, c = torch.tril_indices(k_dim, k_dim, device=device)
            _TRIL_CACHE[k_dim] = (r, c)
        r, c = _TRIL_CACHE[k_dim]
        v = h_tril.to(device=device, dtype=torch.float32)
        H = torch.empty((k_dim, k_dim), dtype=torch.float32, device=device)
        H[r, c] = v
        H[c, r] = v
        return H, int(cnt), k_dim
    elif kind == "full":
        _, h_full, cnt, k_dim = h_entry
        return h_full.to(device=device, dtype=torch.float32), int(cnt), int(k_dim)
    else:
        raise ValueError(f"Unknown H payload kind {kind!r}")


def make_qa(bits: int, device: torch.device, name: str) -> dict[str, Any]:
    return {
        "K": int(bits),
        "devices": [device],
        "mul1": True,
        "apply_out_scales": True,
        "sigma_reg": 0.025,
        "seed": det_seed(name),
    }


def make_h_data(H_sum: torch.Tensor | None, count: int, name: str, device: torch.device, k_dim: int) -> dict[str, Any]:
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


def run_job(job: dict[str, Any], device: torch.device, max_batch_w2: int, max_batch_w13: int) -> dict[str, Any]:
    t0 = time.time()
    h_table_raw = job["h_table"]
    items = job["items"]

    # Unpack Hessians on CPU/GPU lazily per micro-batch to keep peak VRAM < 3 GiB
    h_objs: dict[int, dict[str, Any]] = {}
    for hid, h_entry in h_table_raw.items():
        H_ten, cnt, k_dim = unpack_hessian(h_entry, device)
        h_objs[hid] = make_h_data(H_ten, cnt, f"aux_h_{hid}", device, k_dim)
        del H_ten

    out_tensors: dict[str, torch.Tensor] = {}
    errors: dict[str, float] = {}

    # Unpack weights & group by (bits, shape)
    unpacked: list[dict[str, Any]] = []
    for it in items:
        w_kn = unpack_weight_kn(it["w_payload"], device).cpu()
        unpacked.append({"name": it["name"], "bits": int(it["bits"]), "w_kn": w_kn, "h_id": it["h_id"]})

    by_bits_shape: dict[tuple[int, tuple[int, int]], list[dict[str, Any]]] = collections.defaultdict(list)
    for it in unpacked:
        by_bits_shape[(it["bits"], tuple(it["w_kn"].shape))].append(it)

    for (bits, shp), grp in by_bits_shape.items():
        # Conservative batch cap for 12 GB card with ~5.5 GB free
        cap = max_batch_w2 if shp[0] <= 2560 else max_batch_w13
        for i in range(0, len(grp), cap):
            chunk = grp[i : i + cap]
            if len(chunk) == 1:
                it = chunk[0]
                qa = make_qa(bits, device, it["name"])
                _, err, ot = quantize_exl3(it["w_kn"].float().to(device), h_objs[it["h_id"]], qa, return_weight_q=False)
                errors[it["name"]] = float(err)
                for suf, ten in ot.items():
                    out_tensors[f"{it['name']}.{suf}"] = ten.cpu()
            else:
                uniq_h = len({it["h_id"] for it in chunk})
                if uniq_h in (1, len(chunk)):
                    res = quantize_exl3_batch(
                        [it["w_kn"].float() for it in chunk],
                        [h_objs[it["h_id"]] for it in chunk],
                        [make_qa(bits, device, it["name"]) for it in chunk],
                    )
                    for it, (err, ot) in zip(chunk, res):
                        errors[it["name"]] = float(err)
                        for suf, ten in ot.items():
                            out_tensors[f"{it['name']}.{suf}"] = ten.cpu()
                else:
                    waves: list[list[dict[str, Any]]] = []
                    seen: list[set[int]] = []
                    for it in chunk:
                        placed = False
                        for wl, ws in zip(waves, seen):
                            if it["h_id"] not in ws:
                                wl.append(it)
                                ws.add(it["h_id"])
                                placed = True
                                break
                        if not placed:
                            waves.append([it])
                            seen.append({it["h_id"]})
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
            torch.cuda.empty_cache()

    del h_objs, unpacked
    torch.cuda.empty_cache()
    dt = time.time() - t0
    return {"cmd": "result", "job_id": job["job_id"], "ok": True, "tensors": out_tensors, "errors": errors, "elapsed_s": dt}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True, help="Spark-1 aux listener host:port, e.g. <spark1-host>:29601")
    ap.add_argument("--stop-at", default="19:20", help="Local HH:MM deadline to gracefully exit (empty to disable)")
    ap.add_argument("--pipelines", type=int, default=2, help="Concurrent TCP/prefetch pipelines sharing 1 GPU lock")
    ap.add_argument("--max-batch-w2", type=int, default=4)
    ap.add_argument("--max-batch-w13", type=int, default=2)
    args = ap.parse_args()

    if os.name == "nt":
        try:
            # BELOW_NORMAL_PRIORITY_CLASS keeps web browsing & video playback silky smooth
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
        except Exception:
            pass

    stop_hm: tuple[int, int] | None = None
    if args.stop_at:
        hh, mm = args.stop_at.split(":")
        stop_hm = (int(hh), int(mm))

    host, port_s = args.server.rsplit(":", 1)
    port = int(port_s)
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    torch.linalg.cholesky(torch.eye(16, device=device))
    log(f"Started on {gpu_name}, target={host}:{port}, pipelines={args.pipelines}, stop_at={args.stop_at or 'none (full run)'}")

    gpu_lock = threading.Lock()
    stat_lock = threading.Lock()
    stop_evt = threading.Event()
    total_done = [0]
    last_wait_log = [0.0]

    def pipe_loop(pipe_id: int) -> None:
        while not stop_evt.is_set():
            if past_deadline(stop_hm):
                stop_evt.set()
                return

            conn = None
            try:
                conn = socket.create_connection((host, port), timeout=30)
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                conn.settimeout(600)
                send_msg(conn, {"cmd": "hello", "gpu": gpu_name, "pipe": pipe_id})
                log(f"Connected (pipe={pipe_id}) to {host}:{port}")

                while not stop_evt.is_set():
                    if past_deadline(stop_hm):
                        send_msg(conn, {"cmd": "bye", "reason": "deadline", "pipe": pipe_id})
                        log(f"Sent bye (pipe={pipe_id}) at deadline {args.stop_at} (total={total_done[0]})")
                        stop_evt.set()
                        return

                    send_msg(conn, {"cmd": "pull"})
                    msg = recv_msg(conn)
                    cmd = msg.get("cmd")
                    if cmd == "wait":
                        if pipe_id == 0:
                            now_t = time.time()
                            if now_t - last_wait_log[0] >= 20.0:
                                last_wait_log[0] = now_t
                                hdr, eta = format_prog_eta(msg.get("prog"), stop_hm)
                                log(f"{hdr} Spark-1計算待機中 | {eta}")
                        time.sleep(float(msg.get("sec", 1.5)))
                        continue
                    elif cmd == "shutdown":
                        log(f"Coordinator requested shutdown (pipe={pipe_id}, total={total_done[0]})")
                        stop_evt.set()
                        return
                    elif cmd == "job":
                        # Network download already completed into CPU RAM!
                        # Acquire GPU lock so only 1 pipeline allocates VRAM at a time (peak VRAM unchanged!).
                        t_gpu_wait = time.time()
                        with gpu_lock:
                            t_gpu_start = time.time()
                            resp = run_job(msg, device, args.max_batch_w2, args.max_batch_w13)
                            peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
                            torch.cuda.reset_peak_memory_stats(device)
                        # Send result outside gpu_lock so the other pipeline enters GPU immediately!
                        send_msg(conn, resp)
                        n_it = len(msg["items"])
                        with stat_lock:
                            total_done[0] += n_it
                            cur_total = total_done[0]
                        hdr, eta = format_prog_eta(msg.get("prog"), stop_hm)
                        log(
                            f"{hdr} p{pipe_id} n={n_it} gpu={resp['elapsed_s']:.1f}s "
                            f"VRAM={peak_gb:.2f}GiB | {eta}"
                        )
                    else:
                        time.sleep(1.5)
            except Exception as e:
                if not stop_evt.is_set():
                    log(f"Disconnected (pipe={pipe_id}, {e}); retrying in 5s...")
                    time.sleep(5.0)
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass

    threads = [threading.Thread(target=pipe_loop, args=(i,), daemon=True) for i in range(max(1, args.pipelines))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    with gpu_lock:
        torch.cuda.empty_cache()
    log(f"All pipelines exited cleanly (total tensors={total_done[0]}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
