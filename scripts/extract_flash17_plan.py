#!/usr/bin/env python3
"""Extract exact per-tensor EXL3 bit-width & shard layout from /srv/models/flash17
and cross-check 100% against /srv/models/dsv41-1214-src/model.safetensors.index.json.
"""

from __future__ import annotations

import argparse
import collections
import json
import struct
from pathlib import Path


def read_st_header(path: Path) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n).decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract per-tensor EXL3 bit-width plan from flash17 and verify against 1214.")
    ap.add_argument("--flash17", type=Path, default=Path("/srv/models/flash17"), help="Path to jayleaton/DeepSeek-V4.1-Flash-1017-EXL3-2.8bpw")
    ap.add_argument("--src", type=Path, default=Path("/srv/models/dsv41-1214-src"), help="Path to deepseek-ai/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--out", type=Path, default=Path("flash17_plan.json"), help="Output JSON path")
    args = ap.parse_args()

    flash17_dir = args.flash17
    src1214_dir = args.src
    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    shards = sorted(flash17_dir.glob("*.safetensors"))
    print(f"Found {len(shards)} safetensors shards in {flash17_dir}")

    plan: dict = {
        "source_reference": str(flash17_dir),
        "shards": {},
        "exl3_tensors": {},
        "native_tensors": {},
        "metadata_by_shard": {},
    }

    bit_counts = collections.Counter()
    exl3_suffixes = collections.Counter()
    group_bits: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)

    for shard in shards:
        hdr = read_st_header(shard)
        meta = hdr.pop("__metadata__", {})
        plan["metadata_by_shard"][shard.name] = meta
        shard_tensors = {}

        # Group by base weight name for EXL3 (.trellis, .suh, .svh, .mcg, .mul1, .out_scales, etc.)
        by_prefix: dict[str, dict] = collections.defaultdict(dict)
        for k, v in hdr.items():
            shard_tensors[k] = {"dtype": v["dtype"], "shape": v["shape"]}
            if k.endswith((".trellis", ".suh", ".svh", ".mcg", ".mul1", ".out_scales")):
                base, suf = k.rsplit(".", 1)
                by_prefix[base][suf] = {"dtype": v["dtype"], "shape": v["shape"]}
                exl3_suffixes[suf] += 1
            else:
                plan["native_tensors"][k] = {
                    "shard": shard.name,
                    "dtype": v["dtype"],
                    "shape": v["shape"],
                }

        for base, parts in sorted(by_prefix.items()):
            tr = parts.get("trellis")
            if tr is None:
                continue
            shape = tr["shape"]
            # EXL3 trellis shape is [K/16, N/16, 16*bits] (uint16)
            assert len(shape) == 3 and shape[2] % 16 == 0, f"Unexpected trellis shape for {base}: {shape}"
            bits = shape[2] // 16
            k_dim = shape[0] * 16
            n_dim = shape[1] * 16
            has_out_scales = "out_scales" in parts
            has_mul1 = "mul1" in parts
            has_mcg = "mcg" in parts
            plan["exl3_tensors"][base] = {
                "shard": shard.name,
                "bits": bits,
                "K": k_dim,
                "N": n_dim,
                "trellis_shape": shape,
                "trellis_dtype": tr["dtype"],
                "parts": sorted(parts.keys()),
                "has_out_scales": has_out_scales,
                "has_mul1": has_mul1,
                "has_mcg": has_mcg,
            }
            bit_counts[bits] += 1
            if ".mlp.experts." in base:
                grp = "routed_experts"
            elif ".mlp.shared_experts." in base:
                grp = "shared_experts"
            elif ".self_attn." in base:
                grp = "self_attn"
            elif ".engram." in base:
                grp = "engram"
            elif ".csa" in base or "indexer" in base:
                grp = "csa_indexer"
            elif base.startswith("lm_head"):
                grp = "lm_head"
            elif base.startswith("mtp.") or "mtp" in base:
                grp = "mtp"
            else:
                grp = "other:" + base.split(".")[-1]
            group_bits[grp][bits] += 1

        plan["shards"][shard.name] = {
            "num_keys": len(hdr),
            "num_exl3": len(by_prefix),
        }

    # Cross-check against 1214 index
    idx_1214 = json.loads((src1214_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap_1214 = idx_1214["weight_map"]
    cfg_1214 = json.loads((src1214_dir / "config.json").read_text(encoding="utf-8"))
    cfg_1017 = json.loads((flash17_dir / "config.json").read_text(encoding="utf-8"))

    # Check every EXL3 base in flash17 maps to base + ".weight" in 1214
    missing_exl3_in_1214 = []
    for base in plan["exl3_tensors"]:
        wkey = base + ".weight"
        if wkey not in wmap_1214:
            missing_exl3_in_1214.append(wkey)

    missing_native_in_1214 = []
    for k in plan["native_tensors"]:
        if k not in wmap_1214:
            missing_native_in_1214.append(k)

    # Check if 1214 has any weights not accounted for (excluding scale_inv / engram tables)
    accounted = set(plan["native_tensors"].keys())
    for base in plan["exl3_tensors"]:
        accounted.add(base + ".weight")
        accounted.add(base + ".weight_scale_inv")
    extra_1214 = [
        k for k in wmap_1214
        if k not in accounted and not k.endswith("_scale_inv")
    ]

    summary = {
        "num_exl3_tensors": len(plan["exl3_tensors"]),
        "num_native_tensors": len(plan["native_tensors"]),
        "exl3_suffixes": dict(exl3_suffixes),
        "bit_counts": dict(sorted(bit_counts.items())),
        "group_bits": {g: dict(sorted(c.items())) for g, c in sorted(group_bits.items())},
        "missing_exl3_in_1214": missing_exl3_in_1214[:20],
        "missing_exl3_in_1214_count": len(missing_exl3_in_1214),
        "missing_native_in_1214": missing_native_in_1214[:20],
        "missing_native_in_1214_count": len(missing_native_in_1214),
        "extra_1214_non_scale": extra_1214[:30],
        "extra_1214_non_scale_count": len(extra_1214),
    }
    plan["summary"] = summary

    out_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(json.dumps(summary, indent=2))

    # Print config diff between 1017 (flash17) and 1214
    all_keys = sorted(set(cfg_1017.keys()) | set(cfg_1214.keys()))
    diffs = {}
    for k in all_keys:
        if cfg_1017.get(k) != cfg_1214.get(k):
            diffs[k] = {"flash17": cfg_1017.get(k), "1214": cfg_1214.get(k)}
    print("\nConfig diffs (flash17 vs 1214):")
    print(json.dumps(diffs, indent=2))


if __name__ == "__main__":
    main()
