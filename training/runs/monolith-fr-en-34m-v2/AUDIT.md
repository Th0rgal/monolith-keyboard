# Monolith Keyboard — 2026-12-12

Inspected `Th0rgal/monolith-keyboard` at `0c2d0ef6c07c61d54a2491829aa9f25b3d7033f3`. Paths below are relative to the clone. No source changes, private typing data, or deployment.

## Correction path

- Android's system spell checker (`MonolithSpellCheckerService.kt:34`) validates dictionary words and French elisions, then requests suggestions without touches or context. This is separate from IME commit correction.
- The IME (`MonolithImeService.kt:1113`) strips the composing suffix from context, skips mid-word edits, passes touch samples to JNI and keeps an undo record. Unchanged accepted words can update per-display Gaussian key offsets. Reverts can protect the original spelling.
- The C++ engine folds accents and apostrophes, filters length buckets, aligns edits with tap likelihood and ranks by frequency and language affinity (`engine/src/lexicon.cpp:398`). The checked-in MLK1 header declares 73,963 entries. Live typing requests six candidates; commit requests twelve and can rerank with a local LM. Rules handle shortcuts, casing, valid words, accents and unknown words. Llama scores candidate continuations, not arbitrary rewritten sentences.
- The model is optional twice: CMake omits support without a separate llama.cpp checkout (`engine/CMakeLists.txt:18`), and the IME needs a downloaded GGUF or bundled Q8/Q4 (`NativeEngine.kt:76`). Neither dependency is in this clone. An installed APK may differ.

## Findings, highest priority first

1. **Quality is unproven.** `training/train_bilingual_lm.py:279` ranks three options for twelve prompts. Two expected phrases are explicitly injected by the synthetic generator (`github`, `smooth`). It never exercises candidate recall, false corrections, noisy touches, or next-word prediction. Hold out bilingual and mixed-language sessions, report unwanted changes per 1,000 valid words and typo recovery, and compare the same examples with and without the quantized model.
2. **Checkpoints cannot resume pretraining.** `training/train_bilingual_lm.py:386` bypasses pretraining on `--resume-from`; saves near line 491 omit optimizer, step, random state and stream position. A later streaming error can terminate the run. Persist state and test interrupted versus uninterrupted training before relying on recovery.
3. **Runtime scoring differs from evaluation.** `engine/src/llama_reranker.cpp:235` scores up to six additional tokens and substitutes a fixed penalty after the time budget. Later candidates can therefore get different treatment depending on device speed and ordering. The budget does not interrupt an in-flight decode. Benchmark shuffled candidates and p95/p99 commit latency on Android. Next-word suggestions at line 320 are individual BPE pieces, not guaranteed whole words.
4. **Valid-word comparison can fail open.** `engine/src/lexicon.cpp:495` truncates before reranking. If the original is absent, `engine/src/autocorrect_engine.cpp:468` and `:524` compare against −1e9. Also, a loaded reranker can return no scores yet the later checks still use `isLoaded()`. Reserve the raw candidate and require successful scoring before applying LM margins. These are code-path risks, not reproduced user incidents.
5. **Corpus balance and reproducibility.** `training/train_bilingual_lm.py:115` samples by document, not token. Failed streams can silently change the mix; synthetic sequences repeatedly reuse the first 64 examples per language. Pin dataset revisions, record token shares, and validate both languages. The README describes 200M historical tokens, the Python default is 500M and the Colab launcher requests 450M.

## Verification and run

Host CMake build with `MONOLITH_BUILD_TESTS=ON`: 53 checks passed, mean lexicon-only commit 0.414 ms on Spark. No Android or GGUF latency claim. The training job uses the Colab token target, 80,000 tokenizer documents, 16,384 byte-level BPE vocabulary, eight 512-wide layers, eight query/four KV heads, 1,536-wide MLP, tied embeddings and 256-token context. Training predicts the next token, not typo labels.

Spark user service `monolith-ce80e729.service`, workspace `train.log`, output `run/`. CUDA PyTorch 2.9.1+cu130, Transformers 4.57.3, datasets 4.4.1. BF16 autocast, compilation disabled, batch 16 × accumulation 8 = 32,768 targets/update. 13,732 full updates = 449,970,176 targets. Save every 1,000 steps. No personal fine-tuning or GGUF export requested by this invocation. Final outputs expected at `run/hf_final/` and `run/eval_summary.json`. Verify tokenizer parity and run the native suite with the exported GGUF before shipping.
