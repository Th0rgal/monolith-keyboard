# Monolith Keyboard C1b–C6 Autonomous Roadmap Ledger

## 1. Merged Signed Pull Requests on `Th0rgal/monolith-keyboard` (`main` @ `fe5ca53`)

| Roadmap Stage | PR | Merge Commit (`main`) | Reviewed Head SHA (`verified: true`) | Key Verification Evidence |
|---|---|---|---|---|
| **C1b** · `lean-infer` CPU backend | [PR #4](https://github.com/Th0rgal/monolith-keyboard/pull/4) | `de5e2bb005a73780c79e079a9c5d3c109fdd8bb4` | `de5e2bb...` | Pinned `Th0rgal/lean-infer` (`7ff756ed72b0788fbdba0c1bf02309bdbe13c480`); 8L dense Llama CPU scorer (`512d`, `8Q/4KV` GQA, `1536` SwiGLU, tied `16,384` embeddings, `[1,512]` staged RMSNorms); `540/540` HF token ID parity; `F32` & `HQ8` `.linfer` packs from `e6915ab6...`; fail-closed lexicon fallback. |
| **C2 & C3** · `11.2k` benchmark & `[64, 16]` learned ranker | [PR #5](https://github.com/Th0rgal/monolith-keyboard/pull/5) | `1169f81502d26838eb8a550e2ec0663e810df460` | `09ee3b9de9725d6c79dbd67a3f3957d43ee170f6` | `11,200` zero-leakage stratified cases (`dev=3,600`, `sealed_acceptance=5,200`, `rotating_confirmation=2,400`); Python-to-C++ `max_abs_logit_diff = 0.0` (`500/500`). |
| **C4** · `dgx-spark` training, atomic resume & 6L/Muon ablations | [PR #6](https://github.com/Th0rgal/monolith-keyboard/pull/6) | `ee4cc555832271868b11c3d931bf78e6eb23f6f2` | `9e7dfb9737ed3ad3533b4c6e6d1cc18d83b53b46` | Fixed PyArrow streaming teardown `SIGABRT` (`apache/arrow#45214`) + atomic `--resume-ckpt` (`test_c4_resume.py` `4/4` GPU bit-parity); 4-arm × 3-seed (`907/908/909`) GB10 ablations (`8L Muon` `4.6498 ± 0.0046`, `-0.6924` nats vs `8L AdamW`; `6L KD` `5.2310 ± 0.0129`); `52/52` `monolith_linfer_parity_test` PASS against Transformers `5.24.1` `golden_fp32.json`; retained 450M-token `8L v2 HQ8` (`val_loss = 3.4678`). |
| **C5** · Zero-egress offline local personalization | [PR #7](https://github.com/Th0rgal/monolith-keyboard/pull/7) | `3e58bf30452c0c46c8f98a51529984fa0e4a7cd2` | `e2beeb44734e5ddef11eb22e252302a79bac62c1` | Removed `INTERNET` & `ACCESS_NETWORK_STATE` (`0` network permissions in merged APK); deleted `SparkSyncWorker.kt`; opt-in default `false` idle+charging `JobScheduler` (`NETWORK_TYPE_NONE`); per-display spatial calibration, 14-day decayed vocab, 17-param personal head; abort on unplug/activity/heat; chronological holdout promotion gate & atomic `.last_good` rollback (`29/29` C++ + JUnit tests PASS). |
| **C6** · ARM64 CPU thread/batch tuning & Hexagon lab | [PR #8](https://github.com/Th0rgal/monolith-keyboard/pull/8) | `c1efd4d0e7c0111bcf21ce243334094d37c50031` | `410073cdf2eb65055f2d6d68702be0a16ab72638` | Shared-prefix branch-trie `14.97x` faster `p95` than unbatched (`0.0` score diff); `1T` (`p95 = 10.61 ms`, `14.84 ms` CPU) beats `2T` (`25.63 ms`) & `4T` (`43.91 ms`) with `0.0` logit diff (`200/200` parity); in-process unprivileged `dlopen("libcdsprpc.so")` Hexagon FastRPC probe + `21/21` fallback checks PASS. |
| **UI Rebase** · Warm Paper/Obsidian UI & adaptive keycap icon | [PR #1](https://github.com/Th0rgal/monolith-keyboard/pull/1) | `e7c8c7cd5f3e27f7b1f27e071e8c13f6a09df2b8` | `988db2eb4b06b2cf17c174b0ff71fd0f964dc73b` | Restored v0.2.8 Razr `UiModeManager` dark-mode parity, v0.2.14 floating preview & `KEY_SELECTION_TOOLBAR` toggle, adaptive Light/Dark/Monochrome Fuji-Modernist keycap icon, `lean-infer` status, and C5 offline controls. |
| **Canary Harness** · Zero-wipe side-by-side Razr validation | [PR #9](https://github.com/Th0rgal/monolith-keyboard/pull/9) | `dbe057ae1b045c8564a2cba7ee2a02e6e3d23fd5` | `12b06bbdacbc2210830f2abe648ba7adc79c9208` | `md.th0rgal.monolithkeyboard.canary` buildType + `CanaryValidationActivity` + `tools/validate_razr_canary.sh`; `:app:testDebugUnitTest`, `:app:assembleCanary`, `:app:lintVitalRelease`, `:app:assembleRelease` PASS. |
| **C3 Monotone Fix** · Monotone quality projection & eligible mask | [PR #10](https://github.com/Th0rgal/monolith-keyboard/pull/10) | `fe5ca53...` | `4bb43972e1117f9ad020c3ca86bae55fdd5c2847` | Fixed `n'hesite -> n'hésité` & `echsnhe -> échange` surfaced by live Razr canary (`canary_validation_d0_native.json`); `104/104` `monolith_engine_test` PASS on `v2-hq8` & `v2-f32`; `max_abs_logit_diff = 0.0` (`500/500`); `sealed_acceptance` false changes **`16.25 / 1k`** (`-25.00 / 1k`, 95% CI `[-30.94, -19.06] <= +1.0 / 1k`), recovery **`82.95%`** (`+1.15 pp`, 95% CI `[+0.10, +2.15] > 0`), warm `p95 = 6.84 ms` (host) / `9.83 ms` (live Razr). |

## 2. Artifact SHA-256 Receipts & Signing Key Match

- **Preserved Rollback Baseline (`evidence/installed.apk`):** `4b089b3f910286e800e8dcac6572f00ae652198fb692af54425b463108572787` (`11,167,943` bytes, X.509 v2 cert SHA-256 `aa61934cd79680b8ea168d2be59acdec6abebc315404325b428fd5c9fa169075` — **exact match** to `m2air`'s `~/.android/debug.keystore`, enabling zero-wipe in-place `adb install -r evidence/monolith-release-v2-hq8.apk` upgrade!).
- **Verified Source `v2` `model.safetensors`:** `e6915ab6037b7cd6ed3dc75cb94178bc974396aa136301febbdf054512a9fa63`
- **Verified `v2` `tokenizer.json`:** `8f704c735db3cd85ac7b0832fcb1440e337868c800c2bd0df032973ffbd090a9`
- **Packed `monolith-v2-hq8.linfer` (`34 MiB`):** `e14ea2e8414df81276c2903df1505c81588f315d6490b2eb94153f351dc9759e`
- **Side-by-Side Canary APK (`evidence/monolith-canary-v2-hq8.apk`, `0` network permissions):** `b21ecee392345da3b9290fbdc94f11813d6586ab421cee569dadab4febd6c9cf`
- **Release APK (`evidence/monolith-release-v2-hq8.apk`, `0.2.16` `versionCode=18`, `0` network permissions):** `96a863642efc974044528a89c3486c41a1d89d50a9a9e59722c1cfbe3a6c011e`

## 3. Completed Physical Razr 60 Ultra (`ZY22MPNPWH`) Validation & Zero-Wipe `0.2.16` Rollout

- **Side-by-Side Canary (`evidence/razr-canary/canary_validation_d0_full_d0.json` & `canary_validation_d0_monotone.json`):**
  - **`all_passed = true` (`16/16` native checks, `failed_count = 0`)** under ordinary app UID `10487` on Android 15 (`SDK 35`, `1224×2992` Display #0).
  - **`6/6` synthetic `EditText` IME reopening cycles passed** (`ime_height_px = 880` / `952`, `show_latency_ms = 21.89–65.57 ms`, `text_preserved = true`, `cursor_preserved = true`, `focus_preserved = true`).
  - **Warm commit latency on device:** `p50 = 5.61–8.11 ms`, **`p95 = 9.35–9.83 ms`**, `p99 = 9.61–10.26 ms` (gate `<= 22.0 ms`); cold prefill `p50 = 4.11–6.71 ms`; `VmRSS = 222.1 MiB`; thermal delta `0`, charge delta `0 µAh`.
- **Live Zero-Wipe In-Place Upgrade (`evidence/razr-canary/dumpsys_package_release_0.2.16.txt`):**
  - Upgraded `md.th0rgal.monolithkeyboard` in-place (`0.2.15` `versionCode=17` → **`0.2.16` `versionCode=18`**, `firstInstallTime=2026-12-10 21:01:49` preserved, **61-word personal dictionary & per-display spatial calibrations `d0`/`d1` preserved intact**).
  - Verified **`0` network permissions** (`INTERNET` / `ACCESS_NETWORK_STATE` absent) in OS `PackageManager`.
  - Verified exact live SHA-256s in `/data/user/0/md.th0rgal.monolithkeyboard/files/`:
    - `monolith-v2-hq8.linfer`: `e14ea2e8414df81276c2903df1505c81588f315d6490b2eb94153f351dc9759e`
    - `tokenizer.json`: `8f704c735db3cd85ac7b0832fcb1440e337868c800c2bd0df032973ffbd090a9`
    - `monolith_lexicon.bin`: `8e2d41942c93a19f58bc2d1613bef543fbf31c1349f8104a5f7ddda7f33dc1b3`
  - Removed temporary `md.th0rgal.monolithkeyboard.canary` package and confirmed `md.th0rgal.monolithkeyboard/.ime.MonolithImeService` remains active default IME with `0` crashes in `logcat -b crash`.
