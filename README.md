# DeepSeek-V4.1-Flash-1214 EXL3 2.8 bpw Quantization Recipe

![DeepSeek-V4.1-Flash-1214 EXL3 2.8 bpw Quantization Recipe](assets/banner.jpg)

Reproducible layer-major EXL3 (`2.8003 bpw`, `dsq-1` format) quantization recipe for
**[deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**
(revision `8108c1f477ea07125394e8be834696f6f9b13cfe`), targeting **2 × NVIDIA DGX Spark (GB10, TP = 2)** on TensorFold's Zig engine.

- **Pre-quantized weights on Hugging Face:** [micachi/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw](https://huggingface.co/micachi/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw)

## Acknowledgements & Credits

This recipe builds directly on the design, architecture, bit-allocation plan, and serving infrastructure created by **jayleaton**:

- **[jayleaton/DeepSeek-V4.1-Flash-1017-EXL3-2.8bpw](https://huggingface.co/jayleaton/DeepSeek-V4.1-Flash-1017-EXL3-2.8bpw)** (`flash17`) — per-expert ragged 2.8003 bpw bit allocation (47,900 EXL3 tensors + 906 native tensors), `dsq-1` checkpoint layout, and domain-weighted calibration recipe
- **[jayleaton/deepseek-v41-tensorfold-spark](https://github.com/jayleaton/deepseek-v41-tensorfold-spark)** — DeepSeek-V4.1 reference forward (`engine/reference/model.py`), Engram shard packer (`scripts/pack_engram.py`), and 2 × DGX Spark TP = 2 TensorFold Zig serving stack
- **[deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** — base checkpoint
- **[turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3)** (`v1.5.4`) — EXL3 LDLQ + trellis quantizer (`mul1`, `apply_out_scales=True`)

Huge thanks to **jayleaton** for pioneering the `flash17` 2.8 bpw layout and making 2 × DGX Spark serving of DeepSeek-V4.1-Flash practical and reproducible.

## Overview

| Item | Value |
| --- | --- |
| Base model | `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`8108c1f477ea07125394e8be834696f6f9b13cfe`) |
| Quantizer | `exllamav3 v1.5.4` (`quantize_exl3`, `mul1`, `apply_out_scales=True`) |
| Bit allocation | `2.8003 bpw` (exact `flash17` per-expert ragged plan: 47,900 EXL3 + 906 native) |
| Final pack size | `203,793,765,028` bytes (`203.79 GB` / `189.80 GiB`: layers `193.38 GB`, `head-mtp` `7.59 GB`, `native` `2.80 GB`) |
| Calibration set | `1,279` sequences / `1,219,780` tokens (24% code, 24% math/science, 30% tool calls, 9% chat, 5% prose, 4% web, 4% multilingual) |
| Distributed setup | 2 × NVIDIA DGX Spark (GB10, 200GbE) + optional 3rd auxiliary GPU (RTX 4070 Ti) |

## Repository Layout

- `Dockerfile` — Builds the `sm_121a` (`spark-pytorch:26.07` + `exllamav3@v1.5.4`) quantization container for DGX Spark.
- `scripts/extract_flash17_plan.py` — Extracts the exact per-tensor EXL3 bit-width and shard plan (`flash17_plan.json`) from `jayleaton/DeepSeek-V4.1-Flash-1017-EXL3-2.8bpw` and cross-checks it against `DeepSeek-V4.1-Flash-1214`.
- `scripts/dequant_1214.py` — Layer-by-layer BF16 / FP8 (`F8_E4M3`) / MXFP4 (`I8` + `F8_E8M0`) dequantizer for `DeepSeek-V4.1-Flash-1214`.
- `scripts/build_calib_v4.py` — Builds the `1.22M`-token calibration tensor (`calib_v4_1214.pt`) matching `flash17`'s domain mix.
- `scripts/quantize_flash1214.py` — Main layer-major Hessian collector & distributed EXL3 coordinator:
  - Runs `jayleaton/deepseek-v41-tensorfold-spark`'s `engine/reference/model.py` layer-by-layer with `POSIX_FADV_DONTNEED` to stay well inside 128 GB unified memory.
  - Supports layer-level checkpoint/resume (`run_state/`), overlapped background `.safetensors` saving with the next layer's Attention quantization, dynamic work-stealing across Spark-1, Spark-2, and an optional 3rd GPU, and IEEE-FP32/FP64 conditioned Hessians for `head` + `mtp.0..2` (`DSpark`).
- `scripts/quant_worker_s2.py` — Spark-2 TCP worker over 200GbE.
- `scripts/quant_worker_4070ti.py` — Optional 3rd-GPU auxiliary worker (reverse-connects to Spark-1, compact MXFP4 + lower-triangle Hessian wire format, 2-pipeline double-buffered prefetch/compute).

## Quick Start: Download Pre-Quantized Pack (Serving Only)

If you only want to serve the finished EXL3 `2.8003 bpw` pack on 2 × DGX Spark without re-running quantization:

```bash
# 1. Download the pre-quantized EXL3 2.8 bpw pack (~204 GB) and verify checksums
hf download micachi/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw --local-dir /srv/models/flash1214
(cd /srv/models/flash1214 && sha256sum -c SHA256SUMS)

# 2. Download only the two 1214 Engram table shards (~95 GiB each) + metadata
#    (no need to download the full 475 GiB base checkpoint)
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --revision 8108c1f477ea07125394e8be834696f6f9b13cfe \
  config.json model.safetensors.index.json \
  model-00047-of-00048.safetensors model-00048-of-00048.safetensors \
  --local-dir /srv/models/dsv41-1214-src
```

Then clone [jayleaton/deepseek-v41-tensorfold-spark](https://github.com/jayleaton/deepseek-v41-tensorfold-spark), run **Step 2 (Pack the 1214 Engram Shards)**, and jump directly to **Step 5 (Serve on 2 × DGX Spark)**.

## Reproduction Steps

### 0. Download Base Checkpoint & Reference Prerequisites

None of the quantization scripts download the base weights automatically (only `scripts/build_calib_v4.py` automatically fetches calibration datasets from Hugging Face Datasets). Prepare the three inputs on Spark-1 first:

```bash
# 1. Clone jayleaton's reference forward & TensorFold Spark serving repo
git clone https://github.com/jayleaton/deepseek-v41-tensorfold-spark.git /flash17-native

# 2. Download the full DeepSeek-V4.1-Flash-1214 base checkpoint (85 files, 475.26 GiB)
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --revision 8108c1f477ea07125394e8be834696f6f9b13cfe \
  --local-dir /srv/models/dsv41-1214-src

# 3. Download jayleaton's flash17 pack (used by scripts/extract_flash17_plan.py to extract flash17_plan.json)
hf download jayleaton/DeepSeek-V4.1-Flash-1017-EXL3-2.8bpw --local-dir /srv/models/flash17
```

### 1. Build the Quantizer Container (Spark-1 & Spark-2)

```bash
DOCKER_BUILDKIT=0 docker build -t dsv41-exl3-quant:154 -f Dockerfile .
```

### 2. Pack the 1214 Engram Shards

Using `scripts/pack_engram.py` from [jayleaton/deepseek-v41-tensorfold-spark](https://github.com/jayleaton/deepseek-v41-tensorfold-spark):

```bash
python3 scripts/pack_engram.py --src /srv/models/dsv41-1214-src --out /srv/models/flash1214-engram-r0 --rank 0 --world 2 --check
python3 scripts/pack_engram.py --src /srv/models/dsv41-1214-src --out /srv/models/flash1214-engram-r1 --rank 1 --world 2 --check
```

### 3. Extract the Bit-Allocation Plan & Build the Calibration Set

```bash
python3 scripts/extract_flash17_plan.py --flash17 /srv/models/flash17 --src /srv/models/dsv41-1214-src --out flash17_plan.json
python3 scripts/build_calib_v4.py --src /srv/models/dsv41-1214-src --out calib_v4_1214.pt
```

### 4. Run Distributed EXL3 Quantization

Start the Spark-2 worker:

```bash
python3 scripts/quant_worker_s2.py --host 0.0.0.0 --port 29600
```

Start the Spark-1 coordinator (optionally exposing `--aux-listen` for a 3rd GPU):

```bash
python3 scripts/quantize_flash1214.py \
  --src /srv/models/dsv41-1214-src \
  --ref /flash17-native/engine/reference \
  --plan flash17_plan.json \
  --calib calib_v4_1214.pt \
  --out /srv/models/flash1214 \
  --remote-worker <spark2-ip>:29600 \
  --aux-listen <spark1-ip>:29601 \
  --expert-group 64 \
  --run
```

Optionally connect a 3rd GPU worker (e.g., desktop RTX 4070 Ti):

```bash
python scripts/quant_worker_4070ti.py --server <spark1-ip>:29601 --stop-at "" --pipelines 2 --max-batch-w2 4 --max-batch-w13 2
```

### 5. Serve on 2 × DGX Spark (TP = 2)

1. Sync `/srv/models/flash1214/` byte-identically to both Sparks.
2. Create fresh `PREPARED_DIR`, `STATE_DIR`, `CACHE_DIR`, and `ASSETS_DIR` folders.
3. Regenerate `engram-token-map.bin` against the 1214 `tokenizer.json` and `config.json` (other assets `aot/`, `rope.bin`, `sigs.json`, `engram-host.bin` can be hardlinked from `flash17`):
   ```bash
   tf-dsv41-token-map \
     --tokenizer /srv/models/flash1214/tokenizer.json \
     --config /srv/models/flash1214/config.json \
     --output /srv/models/flash1214-assets-r0/engram-token-map.bin
   ```
4. Point `MODEL_DIR`, `ENGRAM_DIR`, and `ASSETS_DIR` in `prod-zig.env` to the 1214 directories (with `TF_DSV41_BIAS_VL=/model` and `TF_DSV41_POOL_TOKENS=2100000`), and boot with `scripts/run-zig.sh` from `jayleaton/deepseek-v41-tensorfold-spark`.

### 6. Recommended Lossless Serving & Host Optimizations (2 × DGX Spark)

All settings below are **100% SHA-256 bit-exact** (zero quality degradation) and verified on 2 × DGX Spark (GB10, 200GbE RoCE):

1. **Prefill L2 Residency & RoCE Exchange Overlap (`prod-zig.env` on both nodes):**
   ```bash
   # Keep 4K prefill mhc_pf boundary buffers (~7.5 MB) inside GB10's 24 MB L2 cache (+2–4% prefill)
   TF_DSV41_MHC_SITE_ROWS=256

   # Overlap each prefill layer's two RoCE exchanges in 2 row pieces on the side stream (+3.3–3.8% 40K–80K prefill)
   TF_DSV41_PF_OVERLAP=2
   TF_DSV41_PF_OVERLAP_SITE=1
   ```
2. **NVMe Low-Latency Tuning for Engram Shards (both Sparks):**
   Disabling NVMe APST, locking Power State 0, and setting PCIe ASPM to `performance` eliminates 11–46 ms SSD wakeup latency spikes on Engram reads (`150 ms` idle-gap cold read `10.21 ms → 1.26 ms`, 8.1× faster; `engram-probe` depth-1 p99 `782 µs → 395 µs`, max `1,536 µs → 414 µs`):
   ```bash
   sudo nvme set-feature /dev/nvme0 -f 0x0c -v 0   # Disable APST
   sudo nvme set-feature /dev/nvme0 -f 0x02 -v 0   # Lock PS0
   echo performance | sudo tee /sys/module/pcie_aspm/parameters/policy
   ```
   *(Install a oneshot `systemd` unit to persist across reboots.)*
3. **Recommended Upstream TensorFold `main` Commits:**
   Building TensorFold from recent `ashhart/TensorFold` `main` includes two verified lossless speedups for GB10 TP = 2:
   - **EXL3 L2 eviction hints** (`48d5318d`, PR `#8050`): keeps reused activations in L2 during decode trellis reads.
   - **Bit-exact GPU Split Gumbel-Max for `top_p = 1.0` sampling** (`c79ffc9b`, PR `#9805` / `#9937`): eliminates the CPU full-vocab fallback when OpenAI clients omit `top_p` (`+54%–+107%` decode speedup, 100% SHA-256 exact).

## Measured Results (2 × DGX Spark, TP = 2)

Quantization fidelity highlights:
- Output head (6-bit): proxy error `0.000053`
- `mtp.0.main_proj` (4-bit, IEEE-FP32/FP64 conditioned Hessian): proxy error `0.000026`
- Late decoder layers (`L37..L39`) routed experts mean proxy error: `0.00252–0.00425` (dense: `0.00013–0.00044`)
- 3-GPU throughput (2 × GB10 + RTX 4070 Ti): ~`32 min / layer` (~`1,000 s` experts per layer)

Serving performance on TensorFold Zig (`TF_DSV41_POOL_TOKENS=2100000`, `TF_DSV41_EXPERT_TOPP=0.85`):

| Benchmark cell | Prompt tokens | 1214 median (best) | 1214 ms/rnd | 1214 tok/rnd | 1017 (`flash17`) reference |
| --- | ---: | ---: | ---: | ---: | ---: |
| `greedy_code` | 53 | **102.65 tok/s** (103.24) | 40.14 ms | 4.08 | 101.44 tok/s |
| `ja_chat_t08_nuc` | 74 | **60.89 tok/s** (61.32) | 30.82 ms | 1.87 | 67.48 tok/s |
| `en_prose_t08_nuc` | 39 | **58.16 tok/s** (58.25) | 33.52 ms | 1.94 | 63.11 tok/s |
| `code_t06_nuc` | 50 | **74.75 tok/s** (74.95) | 37.98 ms | 2.81 | 72.32 tok/s |
| `verbatim_edit` | 302 | **164.24 tok/s** (166.59) | 71.04 ms | 11.38 | 158.58 tok/s |
| `long40k_code_dec` | 40,535 | **84.91 tok/s** (86.22) | 40.83 ms | 3.45 | 87.34 tok/s |
| `long40k_think_t08` | 40,658 | **69.59 tok/s** (69.94) | 38.92 ms | 2.69 | 82.86 tok/s |
| `long40k_edit_copy` | 40,793 | **151.61 tok/s** (156.50) | 71.48 ms | 10.39 | 155.93 tok/s |
| `long40k_early_edit` | 40,816 | **166.24 tok/s** (176.24) | 76.02 ms | 12.09 | 145.09 tok/s |
| **9-cell average** | — | **103.67 tok/s** (best avg 105.92) | — | — | **103.79 tok/s** |

Multi-turn session suite (`~12K` codebase + tool outputs + mid-history LCP edit):
- `t1_cold`: TTFT `3.011–3.046 s`, decode `61.6–68.0 tok/s`
- `t2_append`: TTFT `1.246–1.425 s`, decode `69.4–73.6 tok/s`
- `t3_append`: TTFT `1.010–1.058 s`, decode `61.5–69.0 tok/s`
- `t4_lcp_edit`: TTFT `1.195–1.233 s`, decode `81.1–92.0 tok/s`

Long-context prefill throughput (with `TF_DSV41_MHC_SITE_ROWS=256`, `TF_DSV41_PF_OVERLAP=2`, `TF_DSV41_PF_OVERLAP_SITE=1`, and NVMe low-latency tuning; 100% SHA-256 bit-exact):

| Prompt size | Wall time | Prefill throughput |
| ---: | ---: | ---: |
| 4,578 tokens (`~4K`) | `2.03 s` | **2,254 tok/s** |
| 18,210 tokens (`~16K`) | `7.03 s` | **2,592 tok/s** |
| 45,474 tokens (`~40K`) | `17.35 s` | **2,620 tok/s** |
| 90,914 tokens (`~80K`) | `35.34 s` | **2,573 tok/s** |

## License

MIT. See [LICENSE](LICENSE).
