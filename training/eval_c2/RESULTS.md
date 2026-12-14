# Checkpoints C2 & C3 — Frozen 11,200-Case Stratified Benchmark & `[20 → 64 → 16 → 1]` Learned Candidate Ranker

## 1. Frozen C2 Benchmark Splits & Zero-Leakage Audit

Generated deterministically by `training/eval_c2/generate_c2_benchmark.py` against `monolith_lexicon.bin` (`8e2d41942c93a19f58bc2d1613bef543fbf31c1349f8104a5f7ddda7f33dc1b3`) and audited by `training/eval_c2/verify_c2_splits.py`. All 360 template families, sessions, contexts, and `(context, raw_typed)` pairs are partitioned **before** word/touch instantiation across 8 slices (`fr`, `en`, `mix`, `tech`, `accent`, `elision`, `real_word`, `protected`), both Razr displays (`Display #0` inner & `Display #1` cover), and both `QWERTY` and `AZERTY` layouts.

| Split | Total Cases | `keep` | `correct` | `Display #0 / #1` | `QWERTY / AZERTY` | JSONL SHA-256 |
|---|---:|---:|---:|---|---|---|
| `dev` | `3,600` | `1,980` | `1,620` | `1,760 / 1,840` | `2,610 / 990` | `0ea8facdf6daef119b57fd6dea784aa3737919b1560c050e0b9030acf651012e` |
| `sealed_acceptance` | `5,200` | `3,200` | `2,000` | `2,590 / 2,610` | `3,678 / 1,522` | `cbce2d8cdda928fefd121c0bf6997b16da20c42347524c1c2d15b1c61d63adcb` |
| `rotating_confirmation` | `2,400` | `1,320` | `1,080` | `1,236 / 1,164` | `1,713 / 687` | `ec6ca7fb06b3b5c0f17f29ed6625356e7cb1b7e9de9c7dffe35c43e2afa79778` |
| **Total** | **`11,200`** | **`6,500`** | **`4,700`** | **`5,586 / 5,614`** | **`8,001 / 3,199`** | `manifest.json` verified |

- **Verified zero leakage:** `family_overlap = 0`, `session_overlap = 0`, `context_overlap = 0`, `pair_overlap = 0`, `probe_60_overlap = 0` (`cases.txt` retained strictly as historical regression probes), `sanity_12_overlap = 0`, `train_phrase_18_overlap = 0`.

## 2. C3 `[20 → 64 → 16 → 1]` Listwise Ranker & Exact Python-to-C++ Parity

- **Architecture (`engine/src/candidate_ranker.{h,cpp}`):** `[20 → 64 (ReLU) → 16 (ReLU) → 1]` IEEE-754 FP32 listwise MLP with Bayesian spatial/unigram + `lean-infer` v2 HQ8 log-posterior residual skip connections, calibrated per-category log-odds abstention thresholds (`tau_accent_oov = -0.50`, `tau_accent_in_lex = +0.25`, `tau_valid_word = -0.15`, `tau_oov_ed1 = -0.20`, `tau_oov_ed2 = 0.00`), deterministic protections (`shortcuts`, `personal`, `protected_word`, `"i"→"I"`, `"a"→"à"`, `"ca"→"ça"`, `"dont"/"don't"`, elision splitting), and a 17-parameter penultimate personal ranking head hook for C5.
- **Strict Split Hygiene:** Trained (`train_c3_ranker.py` + `tools/train_c3_fast.cpp`, 36 epochs AdamW + 28% LM-dropout) and threshold-calibrated **exclusively on `dev`** (`c3_ranker_weights.json` SHA-256 `703790f711fbb48001c28238f9e9800472d00d2cf0d721d1a3d080c7dbe96202`).
- **Exact Python-to-C++ Parity (`parity_receipt.json` & `monolith_ranker_parity_test` `12/12` PASS):**
  - Evaluated across `500` `dev` cases (`436` non-deterministic ranker groups, `3,972` individual candidate logits):
  - **`max_abs_logit_diff = 0.0`** (zero-ULP bit-exact IEEE-754 float32 parity; gate `< 1e-5`).
  - **`chosen_word_parity = 1.0`** (`500 / 500 = 100.0%` exact `commit_text` and `was_autocorrected` match).

## 3. Sealed Acceptance (`5,200` Cases) & Rotating Confirmation (`2,400` Cases) Results

### `sealed_acceptance` (`N = 5,200`: `3,200` `keep` + `2,000` `correct`)

| Arm | False Changes / 1k (`keep`) | Typo & Context Recovery (`correct`) | `real_word` Recovery | Candidate Recall | Next-Word Top-3 | Warm Commit `p50 / p95 / p99` (ms) |
|---|---:|---:|---:|---:|---:|---|
| `lm_off_rules` | `41.25 / 1k` (`132/3200`) | `81.80%` (`1636/2000`) | `9.82%` (`28/285`) | `98.65%` | `0.62%` | `0.53 / 0.89 / 1.13` |
| `tuned_rules_only` | `41.25 / 1k` (`132/3200`) | `81.80%` (`1636/2000`) | `9.82%` (`28/285`) | `98.65%` | `0.62%` | `0.55 / 0.93 / 1.19` |
| `linfer_v2_hq8_rules` | `53.44 / 1k` (`171/3200`) | `73.75%` (`1475/2000`) | `45.96%` (`131/285`) | `94.65%` | `8.77%` | `7.89 / 28.63 / 29.85` |
| `c3_ranker_lm_off` | `12.50 / 1k` (`40/3200`) | `81.55%` (`1631/2000`) | `9.82%` (`28/285`) | `98.70%` | `0.62%` | `0.53 / 0.90 / 1.11` |
| **`c3_ranker_linfer_v2_hq8`** | **`11.88 / 1k` (`38/3200`)** | **`83.25%` (`1665/2000`)** | **`21.05%` (`60/285`)** | **`99.05%`** | **`8.77%`** | **`3.90 / 7.71 / 9.25`** |

- **By Display (`c3_ranker_linfer_v2_hq8` on `sealed_acceptance`):**
  - `Display #0` (unfolded): false changes `8.83 / 1k` (`14/1586`, down from `40.98 / 1k`), recovery `83.57%` (`839/1004`, up from `82.07%`).
  - `Display #1` (folded cover): false changes `14.87 / 1k` (`24/1614`, down from `41.51 / 1k`), recovery `82.93%` (`826/996`, up from `81.53%`).
  - `protected` slice violations: `0 / 400` (`0.00 / 1k`).

### `rotating_confirmation` (`N = 2,400`: `1,320` `keep` + `1,080` `correct`)

| Arm | False Changes / 1k (`keep`) | Typo & Context Recovery (`correct`) | `real_word` Recovery | Candidate Recall | Next-Word Top-3 | Warm Commit `p50 / p95 / p99` (ms) |
|---|---:|---:|---:|---:|---:|---|
| `lm_off_rules` | `10.61 / 1k` (`14/1320`) | `81.11%` (`876/1080`) | `0.00%` (`0/154`) | `93.70%` | `0.00%` | `0.54 / 0.97 / 1.12` |
| `tuned_rules_only` | `10.61 / 1k` (`14/1320`) | `81.11%` (`876/1080`) | `0.00%` (`0/154`) | `93.70%` | `0.00%` | `0.54 / 0.96 / 1.12` |
| `linfer_v2_hq8_rules` | `13.64 / 1k` (`18/1320`) | `72.78%` (`786/1080`) | `33.12%` (`51/154`) | `89.35%` | `12.67%` | `15.72 / 29.30 / 31.73` |
| `c3_ranker_lm_off` | `3.03 / 1k` (`4/1320`) | `81.76%` (`883/1080`) | `5.19%` (`8/154`) | `93.70%` | `0.00%` | `0.54 / 0.98 / 1.13` |
| **`c3_ranker_linfer_v2_hq8`** | **`5.30 / 1k` (`7/1320`)** | **`82.96%` (`896/1080`)** | **`11.04%` (`17/154`)** | **`94.26%`** | **`12.67%`** | **`3.94 / 8.38 / 12.52`** |

### Paired 95% Bootstrap Confidence Intervals (`5,000` Resamples) & Promotion Gates

| Comparison | Added False Changes / 1k (`95% CI`) | Gate (`≤ +1.0 / 1k`) | Recovery Δ pp (`95% CI`) | Gate (`≥ -1.0 pp` & win) |
|---|---|---|---|---|
| `sealed`: C3 vs `lm_off_rules` | **`-29.38 / 1k`** (`[-35.94, -23.44]`) | **PASS** (`-23.44 ≤ +1.0`) | **`+1.45 pp`** (`[+0.50, +2.35]`) | **PASS** (strictly `> 0`) |
| `sealed`: C3 vs `tuned_rules_only` | **`-29.38 / 1k`** (`[-35.63, -23.13]`) | **PASS** (`-23.13 ≤ +1.0`) | **`+1.45 pp`** (`[+0.50, +2.45]`) | **PASS** (strictly `> 0`) |
| `sealed`: C3 vs `linfer_v2_hq8_rules` | **`-41.56 / 1k`** (`[-48.75, -34.38]`) | **PASS** (`-34.38 ≤ +1.0`) | **`+9.50 pp`** (`[+7.45, +11.55]`) | **PASS** (strictly `> 0`) |
| `confirm`: C3 vs `tuned_rules_only` | **`-5.30 / 1k`** (`[-12.12, +1.52]`) | Confirmation | **`+1.85 pp`** (`[+0.74, +3.06]`) | **PASS** (strictly `> 0`) |

- **Warm Commit Latency Gate (`p95 ≤ 22.0 ms`):** **PASS** (`7.71 ms` on `sealed_acceptance`, `8.38 ms` on `rotating_confirmation`, `5.88 ms` on `probes_60`).
- **Native & Regression Suites:** `monolith_ranker_parity_test` `12/12` PASS, `monolith_engine_test` `86/86` PASS (lexicon-only), `104/104` PASS (`monolith-v2-hq8.linfer`), `104/104` PASS (`monolith-v2-f32.linfer`), `monolith_linfer_parity_test` `33/33` PASS.
