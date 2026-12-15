<p align="center">
  <img src="logo.svg" width="136" alt="monolith-keyboard" />
</p>

<h1 align="center">monolith-keyboard</h1>

<p align="center">
  <strong>Offline bilingual EN/FR Android keyboard powered by in-process neural scoring and overnight personalization.</strong>
</p>

<p align="center">
  Built on <a href="https://github.com/Th0rgal/lean-infer"><b>lean-infer</b></a> ·
  Weights on <a href="https://huggingface.co/th0rgal/monolith-lm-v2-fr-en-34m"><b>Hugging Face</b></a> ·
  <a href="training/"><b>Retrain for your language</b></a> ·
  Zero network permissions
</p>

`monolith-keyboard` lets you type seamlessly in **English**, **French**, or mixed **Franglais** on a single QWERTY layout without switching language modes.

Every word commit is scored locally inside the keyboard process by **[Monolith LM v2](https://huggingface.co/th0rgal/monolith-lm-v2-fr-en-34m)**, a custom **33.6M-parameter bilingual Transformer** (`monolith-v2-hq8.linfer`, **33.0 MiB** HQ8) running on [`lean-infer`](https://github.com/Th0rgal/lean-infer) in **`9.35 ms` `p95`** on a Snapdragon 8 Elite phone. Both `INTERNET` and `ACCESS_NETWORK_STATE` permissions are stripped from the merged Android manifest: **zero bytes of typing data ever leave the device**.

---

## 1. How Typing & Autocorrect Work

Instead of guessing from dictionary edits alone or sending text to a server, Monolith combines finger-landing geometry, a bilingual dictionary, an in-process neural language model, and a calibrated abstention ranker:

```mermaid
flowchart LR
  K1["1. 2D Touch + 74k Lexicon"]:::touch --> K2["2. 33.6M lean-infer HQ8"]:::neural
  K2 --> K3["3. Monotone Ranker"]:::ranker
  K3 -.-> K4["4. Overnight Personalizer"]:::offline

  classDef touch fill:#F1F5F9,stroke:#64748B,stroke-width:1.5px,color:#1E293B
  classDef neural fill:#DCFCE7,stroke:#15803D,stroke-width:2px,color:#14532D
  classDef ranker fill:#FEF3C7,stroke:#D97706,stroke-width:2px,color:#78350F
  classDef offline fill:#EDE9FE,stroke:#6D28D9,stroke-width:1.5px,color:#4C1D95
```

1. **2D Gaussian Touch & 74k Bilingual Lexicon ([`engine/src/spatial_model.cpp`](engine/src/spatial_model.cpp), [`lexicon.cpp`](engine/src/lexicon.cpp)):**
   - Each key press is scored as a continuous `(x, y)` 2D Gaussian over physical key centers rather than discrete character hits.
   - A compact binary trie (`73,963` English, French, elision, accent, and developer terms) proposes nearby spelling, transposition, French elision (`c'est`, `j'ai`, `d'avoir`), accent (`ete -> été`), and missed-spacebar two-word split candidates.
2. **In-Process `lean-infer` Neural Scoring ([`engine/src/linfer_scorer.cpp`](engine/src/linfer_scorer.cpp)):**
   - Runs **[Monolith LM v2](https://huggingface.co/th0rgal/monolith-lm-v2-fr-en-34m)** (`33,563,136` parameters: 8-layer Llama, `512d`, `8Q/4KV` GQA, `1536` SwiGLU, tied `16,384` BPE vocabulary) trained from scratch on **450M bilingual tokens** (`45%` FineWeb-2 French, `45%` FineWeb-Edu English, `10%` OASST2 conversational).
   - Evaluates all candidate words in one pass using a **shared-prefix branch trie** (`14.97x` faster than independent scoring) with `ARMv8.2-A SDOT` 8-bit matrix-vector kernels. If the model bundle is absent or cancelled, scoring falls back atomically to lexicon-only mode.
3. **Monotone `[20 -> 64 -> 16 -> 1]` Ranker & Presets ([`engine/src/candidate_ranker.cpp`](engine/src/candidate_ranker.cpp)):**
   - Combines 20 touch, edit-distance, accent, frequency, language-prior, and `lean-infer` log-probability features with structural monotone constraints ($\partial \text{logit}/\partial x_j \ge 0$ on spatial, frequency, and LM evidence) so stronger evidence never lowers a candidate's score.
   - Three user-selectable presets control abstention thresholds: **Subtle** (high-certainty slips only), **Balanced** (default iOS-style threshold), and **Active** (rescues multi-slip typos, slipped French apostrophes, and missed spaces). Pressing **Backspace** immediately after a spacebar commit restores your exact raw letters in one tap.

---

## 2. Overnight Offline Personalization

When enabled in the **Stats** tab, `LocalPersonalizationJobService` adapts the keyboard to your hands and vocabulary strictly on-device while you sleep:

- **Strict idle + charging + thermal guardrails:** Runs via Android `JobScheduler` (`NETWORK_TYPE_NONE`) only while the phone is **charging**, **idle** (keyboard closed / screen off), and **cool (`< 37.5 °C`)**, and aborts immediately on unplug, user activity, or heat.
- **Sensitive-field exclusion:** Passwords, PINs, OTPs, incognito/private-browsing buffers (`IME_FLAG_NO_PERSONALIZED_LEARNING`), Bitwarden, Google Wallet, and banking apps are excluded at capture time and never touch local storage.
- **Three lightweight adaptations (frozen 33.6M base model):**
  1. **Per-display 2D touch centroids:** Separate `(dx, dy)` key offsets for inner (`Display #0`) and outer (`Display #1`) screens on foldables.
  2. **Time-decayed personal vocabulary:** Words you intentionally keep or restore via Backspace undo (14-day exponential half-life).
  3. **17-parameter personal ranking head:** Fine-tuned on top of the frozen C3 ranker and promoted atomically **only if** a chronological local holdout check passes without adding false corrections on words you kept (with `.last_good` instant rollback and 1-tap full wipe).

---

## 3. Measured Accuracy & On-Device Latency

Evaluated on a sealed `5,200`-case bilingual benchmark ([`training/eval_c2/`](training/eval_c2/)) and measured live under a normal non-root app UID on a **Motorola Razr 60 Ultra** (Android 15, Snapdragon 8 Elite):

| Metric | Result | Target / Baseline |
|---|---|---|
| Unwanted changes on intended words (`sealed_acceptance`, `n = 5,200`) | **`16.25 / 1,000`** | `41.25 / 1,000` rules-only (`-60.6%` fewer false corrections) |
| Protected technical / identifier / acronym violations | **`0 / 400`** | `0` hard gate |
| Bilingual typo & accent recovery (`Balanced` preset) | **`82.95%`** | `75.50%` rules-only |
| Word-commit latency on Razr 60 Ultra (`p50` / `p95`) | **`5.6–8.1 ms` / `9.35 ms`** | `<= 22.0 ms` `p95` budget |
| Model footprint (`monolith-v2-hq8.linfer` / cold load) | **`33.0 MiB` / `291 ms`** | Exact token & layer parity with PyTorch FP32 |
| Network permissions in merged APK manifest | **`0`** | Enforced by automated source & manifest tests |

---

## 4. Pretrained Weights & Retraining for Your Own Language

- **Hugging Face weights & `.linfer` packs:** **[`th0rgal/monolith-lm-v2-fr-en-34m`](https://huggingface.co/th0rgal/monolith-lm-v2-fr-en-34m)** publishes the full FP16 `LlamaForCausalLM` checkpoint (`model.safetensors`), the `16,384`-token BPE `tokenizer.json`, and the pre-packed `monolith-v2-hq8.linfer` (`33.0 MiB`) and `monolith-v2-f32.linfer` (`128.0 MiB`) on-device containers. The original training run receipt and Git LFS checkpoint are also preserved in [`training/runs/monolith-fr-en-34m-v2/`](training/runs/monolith-fr-en-34m-v2/).
- **Train for your own language(s):** See **[`training/`](training/)** ([`training/README.md`](training/README.md)) for the full training recipe (`450M` tokens in ~2.5 hours on a single GPU via [`training/train_bilingual_lm.py`](training/train_bilingual_lm.py)) and step-by-step instructions to train a custom language model from a `.jsonl` corpus, pack it into a `33 MiB` `.linfer` HQ8 container, and build a custom binary dictionary (`monolith_lexicon.bin`).

---

## 5. Repository Layout

```text
monolith-keyboard/
├── engine/      # C++17 core: spatial_model, lexicon, linfer_tokenizer, linfer_scorer,
│                #             candidate_ranker [20->64->16->1], local_personalizer, JNI bridge
├── android/     # Kotlin Android IME, Warm Paper / Obsidian companion app, foldable outer-screen layout,
│                #             LocalPersonalizationJobService, side-by-side .canary buildType
├── training/    # PyTorch 33.6M Llama trainer, custom-language retraining guide, 11,200-case eval suite
└── tools/       # Lexicon builder, lean-infer HQ8/F32 packer, C3 ranker trainer, Razr canary harness
```

---

## 6. Build, Test & Install

```bash
# 1. Build and run C++17 native engine, lean-infer parity, ranker parity, and C5 personalization tests
cmake -S engine -B build-host -DCMAKE_BUILD_TYPE=Release -DMONOLITH_BUILD_TESTS=ON
cmake --build build-host -j
ctest --test-dir build-host --output-on-failure

# 2. Download the pre-packed 33.0 MiB lean-infer HQ8 model + tokenizer from Hugging Face
mkdir -p work/apk-model-assets
curl -fL https://huggingface.co/th0rgal/monolith-lm-v2-fr-en-34m/resolve/main/monolith-v2-hq8.linfer \
  -o work/apk-model-assets/monolith-v2-hq8.linfer
curl -fL https://huggingface.co/th0rgal/monolith-lm-v2-fr-en-34m/resolve/main/tokenizer.json \
  -o work/apk-model-assets/tokenizer.json

# 3. Run JVM privacy/manifest tests and build the ARM64 Android APK
cd android
./gradlew -Pmonolith.bundleModelDir="$PWD/../work/apk-model-assets" \
  :app:testDebugUnitTest :app:lintVitalRelease :app:assembleRelease

# 4. Upgrade an installed device in-place without wiping local personalization state
adb install -r app/build/outputs/apk/release/app-release.apk
```
