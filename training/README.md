# Training & Adapting Monolith for Your Own Language

This folder contains the full pipeline used to train, evaluate, and pack **Monolith LM v2** (`33,563,136` parameters) and the **C3 monotone candidate ranker** (`[20 -> 64 -> 16 -> 1]`) for on-device Android keyboard inference via [`lean-infer`](https://github.com/Th0rgal/lean-infer).

- **Pretrained FR/EN weights on Hugging Face:** [`th0rgal/monolith-lm-v2-fr-en-34m`](https://huggingface.co/th0rgal/monolith-lm-v2-fr-en-34m) (includes `LlamaForCausalLM` FP16 `model.safetensors`, `16,384`-token BPE `tokenizer.json`, and ready-to-bundle `monolith-v2-hq8.linfer` / `monolith-v2-f32.linfer` containers)
- **In-repo training receipt & LFS checkpoint:** [`training/runs/monolith-fr-en-34m-v2/`](runs/monolith-fr-en-34m-v2/)

---

## 1. How Monolith LM v2 (FR/EN 33.6M) Was Trained

Monolith LM v2 was trained **from scratch** (zero personal typing logs) as a compact causal language model sized specifically to score up to 12 keyboard candidate branches in **`< 10 ms` `p95`** on a mobile ARM64 CPU:

| Hyperparameter / Spec | Value |
|---|---|
| Architecture | Dense `LlamaForCausalLM` (tied input/output embeddings, RoPE, RMSNorm, SwiGLU) |
| Parameters | **`33,563,136`** (`8` layers, `d_model = 512`, `8` query heads / `4` KV heads, `d_ff = 1536`) |
| Tokenizer | Byte-level BPE, **`16,384`** vocabulary trained on `80,000` bilingual documents |
| Context window | `256` tokens (keyboard scoring uses the trailing sentence prefix + candidate word) |
| Corpus mix (`450M` tokens) | **`45%` French** (`HuggingFaceFW/fineweb-2`, `fra_Latn`) · **`45%` English** (`HuggingFaceFW/fineweb-edu`) · **`10%` Conversational** (`OpenAssistant/oasst2` FR/EN + bilingual code-switching phrases) |
| Schedule & optimizer | `13,732` steps × `32,768` tokens/step (`batch 16 × accum 8 × seq 256`), AdamW (`lr = 6e-4 -> 6e-5` cosine, `400` warmup steps, BF16 autocast) |
| Hardware & wall time | **2 h 33 min** on a single NVIDIA DGX Spark (`GB10`, `~48,939` tokens/s) |
| On-device `.linfer` size | **`33.0 MiB`** in 8-bit super-tiled HQ8 (`monolith-v2-hq8.linfer`) · `128.0 MiB` in FP32 |

We also ran 3-seed matched-budget ablations in [`c4_ablation.py`](c4_ablation.py) comparing 6-layer (`27.3M`) vs 8-layer (`33.6M`), Muon vs AdamW, and teacher-student distillation; the 8-layer dense checkpoint remained well inside our `22 ms` `p95` latency budget (`9.35 ms` `p95` on Razr 60 Ultra) while preserving stronger rare-word and elision perplexity.

---

## 2. Retrain Monolith for Your Own Language(s)

You can train a custom **monolingual** (e.g. German, Spanish, Italian, Portuguese) or **bilingual** (e.g. Spanish + English) keyboard model on a single GPU in ~2–3 hours and bundle it directly into the Android APK.

### Step 1 — Prepare a JSONL corpus & train the 33.6M Llama model

Create a UTF-8 `.jsonl` file containing natural sentences, messages, and articles in your target language(s), with one `{"text": "..."}` object per line (aim for `100M–500M` tokens, mixing clean prose with casual chat/conversational text so contractions and everyday phrasing are well represented):

```json
{"text": "Hola, ¿cómo estás? Te mando el enlace por mensaje."}
{"text": "Let's merge the pull request after lunch."}
```

Install PyTorch + Hugging Face training dependencies and run [`train_bilingual_lm.py`](train_bilingual_lm.py) with `--shard-source-jsonl` and atomic checkpointing (`--resume-ckpt`):

```bash
pip install torch transformers datasets tokenizers safetensors accelerate

# 1a. Build a fresh 16,384-token byte-level BPE tokenizer + pretokenized binary shards
#     and train the 8-layer 33.6M Llama model for 450M tokens:
TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=4 RAYON_NUM_THREADS=4 \
python3 -u training/train_bilingual_lm.py \
  --out-dir work/my-lang-34m \
  --shard-dir work/my-lang-shards \
  --shard-source-jsonl /path/to/my_language_corpus.jsonl \
  --resume-ckpt work/my-lang-34m/ckpt \
  --vocab-size 16384 \
  --hidden-size 512 \
  --layers 8 \
  --heads 8 \
  --kv-heads 4 \
  --intermediate-size 1536 \
  --seq-len 256 \
  --batch-size 16 \
  --grad-accum 8 \
  --total-tokens 450000000 \
  --save-every 1000
```

> **Note:** Keep `--hidden-size 512`, `--heads 8`, `--kv-heads 4`, `--intermediate-size 1536`, and `--vocab-size 16384` (multiples of `64` matching `engine/src/linfer_scorer.cpp`) so your checkpoint drops straight into the C++ `lean-infer` runtime without changing tensor dimensions. If training is interrupted, rerunning the exact same command resumes bit-accurately from `--resume-ckpt`.

When training finishes, `work/my-lang-34m/hf_final/` contains `config.json`, `model.safetensors`, and `tokenizer.json`.

---

### Step 2 — Pack into a `33 MiB` `lean-infer` HQ8 container

Monolith runs `.linfer` v2 containers in-process (`0` external server dependencies, `ARMv8.2-A SDOT` quantized matvec). Stage the RMSNorm shapes and pack both `HQ8` (for the phone) and `F32` (for parity testing):

```bash
# 2a. Stage safetensors header ([512] -> [1, 512] RMSNorms) and emit packing plans
python3 tools/stage_linfer_v2.py \
  --hf-dir work/my-lang-34m/hf_final \
  --out-dir work/my-lang-linfer \
  --no-verify-v2-sha

# 2b. Compile the standalone C++17 lean-infer packer and pack HQ8 (33.0 MiB) + F32
c++ -O3 -std=c++17 tools/linfer_pack_fast.cpp engine/src/sha256.cpp -o work/linfer_pack_fast

./work/linfer_pack_fast \
  work/my-lang-linfer/hq8Tile.json \
  work/my-lang-linfer/staged.safetensors \
  work/apk-model-assets/monolith-v2-hq8.linfer

cp work/my-lang-34m/hf_final/tokenizer.json work/apk-model-assets/tokenizer.json
```

---

### Step 3 — Build the binary dictionary (`monolith_lexicon.bin`)

The candidate generator reads `android/app/src/main/assets/monolith_lexicon.bin` (`MLK1` binary format, documented at the top of [`tools/build_lexicon.py`](../tools/build_lexicon.py)).

To adapt it to your language:
1. Point `FR_URL` / `EN_URL` (or local `<word> <count>` frequency files from [`FrequencyWords`](https://github.com/hermitdave/FrequencyWords)) to your primary and secondary languages in [`tools/build_lexicon.py`](../tools/build_lexicon.py).
2. Update `CURATED_FR` / `CURATED_EN` with common contractions, apostrophes, or accented forms in your language (for example `¿`/`ñ`/accents in Spanish or umlauts/`ß` in German).
3. Rebuild the binary lexicon:

```bash
python3 tools/build_lexicon.py \
  --out android/app/src/main/assets/monolith_lexicon.bin \
  --max-per-lang 45000
```

> **Keyboard layout tip:** Physical QWERTY key centers live in [`engine/src/spatial_model.cpp`](../engine/src/spatial_model.cpp) and [`android/app/src/main/java/md/th0rgal/monolithkeyboard/ime/QwertyKeyboardView.kt`](../android/app/src/main/java/md/th0rgal/monolithkeyboard/ime/QwertyKeyboardView.kt). If you use AZERTY, QWERTZ, or an extra letter key (such as `ñ`), update both key maps so 2D Gaussian tap likelihoods match your visual keycaps.

---

### Step 4 — Verify native tests (& optionally retrain the C3 ranker)

The default `[20 -> 64 -> 16 -> 1]` monotone ranker weights ([`training/eval_c2/c3_ranker_weights.json`](eval_c2/c3_ranker_weights.json), compiled into `engine/src/c3_ranker_weights_default.inc`) operate on language-agnostic log-probabilities, edit distances, and 2D Gaussian spatial scores, so they work across alphabetic languages immediately.

If you collect a benchmark split in your own language (matching the JSONL schema in [`tools/c2_c3_runner.cpp`](../tools/c2_c3_runner.cpp)), you can retrain the ranker via [`training/eval_c2/train_c3_ranker.py`](eval_c2/train_c3_ranker.py) or [`tools/train_c3_fast.cpp`](../tools/train_c3_fast.cpp).

Run the native C++ test suite against your new lexicon and `.linfer` bundle:

```bash
cmake -S engine -B build-host -DCMAKE_BUILD_TYPE=Release -DMONOLITH_BUILD_TESTS=ON
cmake --build build-host -j
./build-host/monolith_engine_test \
  android/app/src/main/assets/monolith_lexicon.bin \
  work/apk-model-assets/monolith-v2-hq8.linfer
```

---

### Step 5 — Build & install the Android APK with your model bundled

Pass `-Pmonolith.bundleModelDir` pointing to the directory containing `monolith-v2-hq8.linfer` and `tokenizer.json`:

```bash
cd android
./gradlew -Pmonolith.bundleModelDir="$PWD/../work/apk-model-assets" \
  :app:testDebugUnitTest :app:assembleRelease

adb install -r app/build/outputs/apk/release/app-release.apk
```

---

## Directory Contents

- [`train_bilingual_lm.py`](train_bilingual_lm.py) — From-scratch `LlamaForCausalLM` trainer with byte-level BPE training, versioned binary shards (`MLSHRD01`), and atomic RNG/cursor/optimizer checkpoint resume.
- [`c4_ablation.py`](c4_ablation.py) & [`test_c4_resume.py`](test_c4_resume.py) — 3-seed architecture/optimizer/distillation comparisons and interrupted-vs-continuous bit-parity tests.
- [`eval_c2/`](eval_c2/) — `11,200`-case bilingual benchmark suite, `[20 -> 64 -> 16 -> 1]` monotone ranker trainer (`train_c3_ranker.py`), parity goldens, and Motorola Razr 60 Ultra hardware receipts.
- [`runs/monolith-fr-en-34m-v2/`](runs/monolith-fr-en-34m-v2/) — Training log, `SHA256SUMS`, `eval_summary.json`, and Git LFS `hf_final/` checkpoint for the production 33.6M FR/EN model.
