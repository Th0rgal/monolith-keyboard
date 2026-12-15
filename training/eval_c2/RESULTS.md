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

- **Architecture (`engine/src/candidate_ranker.{h,cpp}`):** `[20 → 64 (ReLU) → 16 (ReLU) → 1]` IEEE-754 FP32 listwise MLP with difference-of-monotone-ReLU projection guaranteeing non-decreasing derivatives everywhere in $\mathbb{R}^{20}$ with respect to quality features (`f5` spatial, `f6` prior vs best alt, `f7` unigram, `f8` unigram vs raw, `f18` LM vs raw, `f19` LM vs max), Bayesian spatial/unigram + `lean-infer` v2 HQ8 log-posterior residual skip connections, calibrated per-category log-odds abstention thresholds (`tau_accent_oov = -0.50`, `tau_accent_in_lex = +0.25`, `tau_valid_word = +1.10`, `tau_oov_ed1 = -0.20`, `tau_oov_ed2 = 0.00`), deterministic protections (`shortcuts`, `personal`, `protected_word`, `"i"→"I"`, `"a"→"à"`, `"ca"→"ça"`, `"dont"/"don't"`, elision splitting), and a 17-parameter penultimate personal ranking head hook for C5.
- **Strict Split Hygiene:** Trained (`train_c3_ranker.py` + `tools/train_c3_fast.cpp`, 48 epochs AdamW + 28% LM-dropout + eligible-candidate listwise masking) and threshold-calibrated **exclusively on `dev`** (`c3_ranker_weights.json` SHA-256 `52a9c9013d608ba22e0d84bf7fbe85c569269ee9ae092a43254b70134c2cd752`).
- **Exact Python-to-C++ Parity (`parity_receipt.json` & `monolith_ranker_parity_test` `12/12` PASS):**
  - Evaluated across `500` `dev` cases (`436` non-deterministic ranker groups, `3,972` individual candidate logits):
  - **`max_abs_logit_diff = 0.0`** (zero-ULP bit-exact IEEE-754 float32 parity; gate `< 1e-5`).
  - **`chosen_word_parity = 1.0`** (`500 / 500 = 100.0%` exact `commit_text` and `was_autocorrected` match).

## 3. Sealed Acceptance (`5,200` Cases) & Rotating Confirmation (`2,400` Cases) Results

### `sealed_acceptance` (`N = 5,200`: `3,200` `keep` + `2,000` `correct`)

| Arm | False Changes / 1k (`keep`) | Typo & Context Recovery (`correct`) | `real_word` Recovery | Candidate Recall | Next-Word Top-3 | Warm Commit `p50 / p95 / p99` (ms) |
|---|---:|---:|---:|---:|---:|---|
| `lm_off_rules` | `41.25 / 1k` (`132/3200`) | `81.80%` (`1636/2000`) | `9.82%` (`28/285`) | `98.65%` | `0.62%` | `0.51 / 0.87 / 1.09` |
| `tuned_rules_only` | `41.25 / 1k` (`132/3200`) | `81.80%` (`1636/2000`) | `9.82%` (`28/285`) | `98.65%` | `0.62%` | `0.51 / 0.88 / 1.10` |
| `linfer_v2_hq8_rules` | `53.44 / 1k` (`171/3200`) | `73.75%` (`1475/2000`) | `45.96%` (`131/285`) | `94.65%` | `8.77%` | `3.05 / 6.45 / 7.24` |
| `c3_ranker_lm_off` | `40.94 / 1k` (`131/3200`) | `81.70%` (`1634/2000`) | `9.82%` (`28/285`) | `98.70%` | `0.62%` | `0.53 / 0.89 / 1.11` |
| **`c3_ranker_linfer_v2_hq8`** | **`16.25 / 1k` (`52/3200`)** | **`82.95%` (`1659/2000`)** | **`18.60%` (`53/285`)** | **`99.05%`** | **`8.77%`** | **`3.22 / 6.84 / 8.10`** |

- **By Display (`c3_ranker_linfer_v2_hq8` on `sealed_acceptance`):**
  - `Display #0` (unfolded): false changes `13.87 / 1k` (`22/1586`, down from `40.98 / 1k`), recovery `82.87%` (`832/1004`, up from `82.07%`).
  - `Display #1` (folded cover): false changes `18.59 / 1k` (`30/1614`, down from `41.51 / 1k`), recovery `83.03%` (`827/996`, up from `81.53%`).
  - `protected` slice violations: `0 / 400` (`0.00 / 1k`).

### `rotating_confirmation` (`N = 2,400`: `1,320` `keep` + `1,080` `correct`)

| Arm | False Changes / 1k (`keep`) | Typo & Context Recovery (`correct`) | `real_word` Recovery | Candidate Recall | Next-Word Top-3 | Warm Commit `p50 / p95 / p99` (ms) |
|---|---:|---:|---:|---:|---:|---|
| `lm_off_rules` | `10.61 / 1k` (`14/1320`) | `81.11%` (`876/1080`) | `0.00%` (`0/154`) | `93.70%` | `0.00%` | `0.52 / 0.95 / 1.11` |
| `tuned_rules_only` | `10.61 / 1k` (`14/1320`) | `81.11%` (`876/1080`) | `0.00%` (`0/154`) | `93.70%` | `0.00%` | `0.53 / 0.95 / 1.11` |
| `linfer_v2_hq8_rules` | `13.64 / 1k` (`18/1320`) | `72.78%` (`786/1080`) | `33.12%` (`51/154`) | `89.35%` | `12.67%` | `2.87 / 7.13 / 10.75` |
| `c3_ranker_lm_off` | `9.85 / 1k` (`13/1320`) | `81.02%` (`875/1080`) | `0.00%` (`0/154`) | `93.70%` | `0.00%` | `0.53 / 0.96 / 1.11` |
| **`c3_ranker_linfer_v2_hq8`** | **`6.06 / 1k` (`8/1320`)** | **`80.74%` (`872/1080`)** | **`5.84%` (`9/154`)** | **`94.54%`** | **`12.67%`** | **`3.08 / 7.09 / 10.75`** |

### Paired 95% Bootstrap Confidence Intervals (`5,000` Resamples) & Promotion Gates

| Comparison | Added False Changes / 1k (`95% CI`) | Gate (`≤ +1.0 / 1k`) | Recovery Δ pp (`95% CI`) | Gate (`≥ -1.0 pp` & win) |
|---|---|---|---|---|
| `sealed`: C3 vs `lm_off_rules` | **`-25.00 / 1k`** (`[-31.25, -19.06]`) | **PASS** (`-19.06 ≤ +1.0`) | **`+1.15 pp`** (`[+0.10, +2.15]`) | **PASS** (strictly `> 0`) |
| `sealed`: C3 vs `tuned_rules_only` | **`-25.00 / 1k`** (`[-30.94, -19.06]`) | **PASS** (`-19.06 ≤ +1.0`) | **`+1.15 pp`** (`[+0.10, +2.15]`) | **PASS** (strictly `> 0`) |
| `sealed`: C3 vs `linfer_v2_hq8_rules` | **`-37.19 / 1k`** (`[-44.06, -30.31]`) | **PASS** (`-30.31 ≤ +1.0`) | **`+9.20 pp`** (`[+7.20, +11.15]`) | **PASS** (strictly `> 0`) |
| `confirm`: C3 vs `tuned_rules_only` | **`-4.55 / 1k`** (`[-11.36, +1.52]`) | Confirmation | **`-0.37 pp`** (`[-1.67, +0.93]`) | Confirmation |

- **Warm Commit Latency Gate (`p95 ≤ 22.0 ms`):** **PASS** (`6.84 ms` on `sealed_acceptance`, `7.09 ms` on `rotating_confirmation`, `5.08 ms` on `probes_60`, `9.83 ms` live on Razr 60 Ultra).
- **Native & Regression Suites:** `monolith_ranker_parity_test` `12/12` PASS, `monolith_engine_test` `86/86` PASS (lexicon-only), `104/104` PASS (`monolith-v2-hq8.linfer`), `104/104` PASS (`monolith-v2-f32.linfer`), `monolith_linfer_parity_test` `20/20` PASS, `monolith_personalization_test` `29/29` PASS, `monolith_c6_backend_test` `21/21` PASS.
