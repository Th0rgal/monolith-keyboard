# Checkpoint C4 — Matched Short-Budget GPU Ablations on DGX Spark

Executed on `dgx-spark` (`NVIDIA GB10`) with fixed `monolith-fr-en-34m-v2` tokenizer, cached zero-leakage document binary shards (`monolith-doc-shards-v1`), BF16 autocast, and identical batch trajectories across arms (`512 updates × 32,768 targets = 16,777,216 targets` per seed-run; seeds `907`, `908`, `909`; `201,326,592` total training targets across 12 runs).

## 1. Environment & Artifact Provenance

- **Host / GPU**: `spark-de79` (`aarch64`) · `NVIDIA GB10` (CC `12.1`)
- **Software Stack**: Python `3.12.3` · PyTorch `2.14.1+cu130` (CUDA `13.0`) · Transformers `5.24.1`
- **Precision & Execution**: `BF16 autocast with FP32 master weights (TF32 matmul enabled)` (`batch_size=32`, `grad_accum=4`, `seq_len=256`, `torch.compile=True`)
- **Frozen v2 Teacher / Tokenizer**: `e6915ab6037b7cd6ed3dc75cb94178bc974396aa136301febbdf054512a9fa63` (tokenizer `8f704c735db3cd85ac7b0832fcb1440e337868c800c2bd0df032973ffbd090a9`)
- **Cached Shard Manifest SHA-256**: `2f3e2d72fc12ebc931a4e8adf3aa038802f47f032fc1f10397e5eba793c962c2` (`format=monolith-doc-shards-v1`, `zero_leakage_verified=True`, train=`23,998,391` tokens / `131,651` docs, held-out val=`1,252,730` tokens / `6,901` docs)

### Cached Shard Digests (`monolith-doc-shards-v1`)

| Split | Shard File | Tokens | Docs | Shard SHA-256 | Doc-Hashes SHA-256 |
|---|---|---:|---:|---|---|
| `train` | `train_shard_0000.bin` | 5,999,816 | 32,738 | `9d4ef9558671c463…` | `a6d4c696e772ad9c…` |
| `train` | `train_shard_0001.bin` | 5,999,788 | 32,905 | `dd84cc9cca1f39e6…` | `94d770c294185d36…` |
| `train` | `train_shard_0002.bin` | 5,999,876 | 33,122 | `6a3a01b829c3d845…` | `cc637af29f248e41…` |
| `train` | `train_shard_0003.bin` | 5,998,911 | 32,886 | `c75a3d080d5da02e…` | `46df2ae485f646e4…` |
| `val` | `val_shard_0000.bin` | 1,252,730 | 6,901 | `a59e1e05212bd50b…` | `f5d29a24d635dc53…` |

### Microbatch & Compilation Pre-Screen (`NVIDIA GB10`, 8L `32,768` targets/update)

| Mode | Microbatch × Grad Accum | Throughput (tok/s) | Peak VRAM (GiB) | Notes |
|---|---|---:|---:|---|
| Eager BF16 | `128 × 1` | 46,267 | 13.78 | High logit memory footprint |
| Eager BF16 | `64 × 2` | 45,987 | 7.34 | Baseline memory reduction |
| Eager BF16 | `32 × 4` | 54,747 | 3.95 | Better L2 cache locality on `(8192, 16384)` logits |
| `torch.compile` BF16 | `32 × 4` | **109,242** | **3.36** | **Selected for C4 ablations (+138% tok/s, −76% VRAM)** |

## 2. Aggregate Results Across Seeds (`907`, `908`, `909`)

*Reference ceiling — frozen 8L `v2` teacher (450M tokens) on identical 524,288-token held-out val split*: `val_loss = 3.4678`, `val_ppl = 32.07`, `sanity_12 = 12/12 (100.0%)`, `holdout_36 = 36/36 (100.0%)`.

| Arm | Params | Held-out Val Loss (mean ± std [95% CI]) | Held-out Val PPL (mean ± std [95% CI]) | Sanity-12 (%) | Holdout-36 (%) | Throughput (tok/s) | Train Wall (s) | Peak VRAM (GiB) |
|---|---:|---|---|---:|---:|---:|---:|---:|
| **Arm 1 · 8L AdamW (control)** | 33,563,136 | `5.3422 ± 0.0082` (`[5.3217, 5.3626]`) | `208.97 ± 1.71` (`[204.71, 213.23]`) | 94.4 ± 4.8 | 100.0 ± 0.0 | 95,719 ± 1,346 | 175.3 ± 2.5 | 3.43 |
| **Arm 2 · 6L AdamW (scratch)** | 27,269,632 | `5.3194 ± 0.0198` (`[5.2703, 5.3685]`) | `204.29 ± 4.06` (`[194.19, 214.38]`) | 97.2 ± 4.8 | 100.0 ± 0.0 | 109,618 ± 1,617 | 153.1 ± 2.2 | 3.02 |
| **Arm 3 · 8L Muon + AdamW** | 33,563,136 | `4.6498 ± 0.0046` (`[4.6384, 4.6612]`) | `104.56 ± 0.48` (`[103.37, 105.76]`) | 91.7 ± 0.0 | 100.0 ± 0.0 | 91,303 ± 4,316 | 184.0 ± 8.9 | 3.33 |
| **Arm 4 · 6L KD from v2 (T=2.0)** | 27,269,632 | `5.2310 ± 0.0129` (`[5.1990, 5.2629]`) | `186.98 ± 2.41` (`[180.98, 192.98]`) | 97.2 ± 4.8 | 100.0 ± 0.0 | 47,213 ± 406 | 355.4 ± 3.1 | 5.27 |

### Paired Seed Differences (`n = 3` paired seeds, two-sided 95% Student-$t$ bounds, `df = 2`)

| Comparison | Δ Val Loss (mean ± std [95% CI]) | Δ Val PPL (mean ± std [95% CI]) | Δ Holdout-36 Acc (pp) |
|---|---|---|---|
| `arm2_6l_adamw_vs_arm1_8l_adamw` | `-0.0228 ± 0.0170` (`[-0.0649, +0.0194]`) | `-4.68 ± 3.48` (`[-13.33, +3.96]`) | `+0.0 ± 0.0 pp` |
| `arm3_8l_muon_vs_arm1_8l_adamw` | `-0.6924 ± 0.0089` (`[-0.7146, -0.6702]`) | `-104.41 ± 1.73` (`[-108.70, -100.12]`) | `+0.0 ± 0.0 pp` |
| `arm4_6l_kd_v2_vs_arm2_6l_adamw` | `-0.0884 ± 0.0264` (`[-0.1541, -0.0228]`) | `-17.31 ± 5.27` (`[-30.40, -4.21]`) | `+0.0 ± 0.0 pp` |
| `arm4_6l_kd_v2_vs_arm1_8l_adamw` | `-0.1112 ± 0.0095` (`[-0.1349, -0.0875]`) | `-21.99 ± 1.80` (`[-26.45, -17.53]`) | `+0.0 ± 0.0 pp` |
| `arm4_6l_kd_v2_vs_arm3_8l_muon` | `+0.5812 ± 0.0095` (`[+0.5575, +0.6048]`) | `+82.42 ± 2.04` (`[+77.35, +87.49]`) | `+0.0 ± 0.0 pp` |

## 3. Per-Seed Final Metrics & Batch-Parity Receipts

| Arm | Seed | Batch Stream SHA-256 | Final Train CE | Val Loss | Val PPL | Sanity-12 | Holdout-36 | tok/s | Train Wall (s) | Peak VRAM (GiB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm1_8l_adamw` | 907 | `814b197bd3f798eb…` | 5.3485 | 5.3462 | 209.81 | 11/12 | 36/36 | 96,182 | 174.4 | 3.43 |
| `arm1_8l_adamw` | 908 | `293357723bb19329…` | 5.3514 | 5.3476 | 210.10 | 11/12 | 36/36 | 96,772 | 173.4 | 3.43 |
| `arm1_8l_adamw` | 909 | `d1332e4008e2c8db…` | 5.3371 | 5.3327 | 207.00 | 12/12 | 36/36 | 94,203 | 178.1 | 3.43 |
| `arm2_6l_adamw` | 907 | `814b197bd3f798eb…` | 5.3103 | 5.3070 | 201.73 | 12/12 | 36/36 | 108,767 | 154.2 | 3.02 |
| `arm2_6l_adamw` | 908 | `293357723bb19329…` | 5.3450 | 5.3422 | 208.97 | 12/12 | 36/36 | 111,483 | 150.5 | 3.02 |
| `arm2_6l_adamw` | 909 | `d1332e4008e2c8db…` | 5.3145 | 5.3090 | 202.16 | 11/12 | 36/36 | 108,604 | 154.5 | 3.02 |
| `arm3_8l_muon` | 907 | `814b197bd3f798eb…` | 4.6579 | 4.6548 | 105.09 | 11/12 | 36/36 | 94,320 | 177.9 | 3.33 |
| `arm3_8l_muon` | 908 | `293357723bb19329…` | 4.6503 | 4.6458 | 104.15 | 11/12 | 36/36 | 93,230 | 180.0 | 3.33 |
| `arm3_8l_muon` | 909 | `d1332e4008e2c8db…` | 4.6549 | 4.6487 | 104.45 | 11/12 | 36/36 | 86,360 | 194.3 | 3.33 |
| `arm4_6l_kd_v2` | 907 | `814b197bd3f798eb…` | 5.2531 | 5.2452 | 189.65 | 12/12 | 36/36 | 46,782 | 358.6 | 5.27 |
| `arm4_6l_kd_v2` | 908 | `293357723bb19329…` | 5.2393 | 5.2276 | 186.34 | 12/12 | 36/36 | 47,268 | 354.9 | 5.27 |
| `arm4_6l_kd_v2` | 909 | `d1332e4008e2c8db…` | 5.2325 | 5.2201 | 184.95 | 11/12 | 36/36 | 47,588 | 352.6 | 5.27 |

## 4. Held-Out Validation Loss Learning Curves (Mean Across 3 Seeds)

| Arm | Step 64 (2.1M) | Step 128 (4.2M) | Step 192 (6.3M) | Step 256 (8.4M) | Step 320 (10.5M) | Step 384 (12.6M) | Step 448 (14.7M) | Step 512 (16.8M) |
|---| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `arm1_8l_adamw` | 7.0736 | 6.3428 | 5.9748 | 5.7258 | 5.5624 | 5.4514 | 5.3822 | 5.3422 |
| `arm2_6l_adamw` | 7.0119 | 6.3103 | 5.9354 | 5.6962 | 5.5352 | 5.4273 | 5.3597 | 5.3194 |
| `arm3_8l_muon` | 6.5714 | 5.7580 | 5.3359 | 5.0752 | 4.9002 | 4.7793 | 4.6995 | 4.6498 |
| `arm4_6l_kd_v2` | 7.0378 | 6.3066 | 5.8969 | 5.6348 | 5.4590 | 5.3484 | 5.2750 | 5.2310 |

## 5. Decision Summary

- **Batch & Split Integrity**: Verified `batch_stream_sha256` equality across all 4 arms for every seed (`907`, `908`, `909`), with zero train/val document or canonical-text overlap.
- **Depth Tradeoff (Arm 2 · 6L vs Arm 1 · 8L AdamW)**: Reducing depth from 8L (`33.56M` params) to 6L (`27.27M` params, `-18.75%` weights, `-25%` layers) shifts held-out val loss by `-0.0228` (95% paired CI `[-0.0649, +0.0194]`; PPL `204.29` vs `208.97`) while increasing training throughput from `95,719` to `109,618` tok/s (`+14.5%`) and reducing on-device CPU decode FLOPs by ~25%.
- **Optimizer A/B (Arm 3 · 8L Muon vs Arm 1 · 8L AdamW)**: Newton-Schulz 5-step Muon on the 56 2D hidden matrices changes held-out val loss by `-0.6924` (95% paired CI `[-0.7146, -0.6702]`; PPL `104.56` vs `208.97`) at `91,303` tok/s.
- **Logit Distillation (Arm 4 · 6L KD vs Arm 2 · 6L Scratch & Arm 1 · 8L Control)**: Distilling the 6L student from the frozen 8L `v2` teacher (`0.5*CE + 0.5*T^2*KL`, `T=2.0`) changes val loss vs 6L scratch by `-0.0884` (95% paired CI `[-0.1541, -0.0228]`) and vs 8L scratch AdamW by `-0.1112` (`PPL 186.98` vs `208.97`, training throughput `47,213` tok/s).
- **Recommended next C4 candidate**: `arm3_8l_muon` achieved the lowest held-out validation loss overall (`4.6498`, PPL `104.56`), while `arm4_6l_kd_v2` (`5.2310`, PPL `186.98`) beat the 8L AdamW scratch control (`5.3422`) with 18.75% fewer parameters and 25% fewer runtime decoder blocks. Per ROADMAP C4, advance **Muon + v2 KD** into a longer multi-seed confirmation (comparing 8L-Muon vs 6L-Muon+KD) and require C2/C3 evaluation + `lean-infer` phone latency gates before any ship decision (note 16.8M-token short screens remain far below the 450M-token frozen `v2` teacher ceiling at val_loss `3.4678`).
