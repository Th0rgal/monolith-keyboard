# Checkpoint C1b — `lean-infer` v2 Dense Llama CPU Backend & In-Process JNI Bridge

Replaces `llama.cpp` / GGUF (`llama_reranker`) exclusively with a clean-room `lean-infer` v2 (`.linfer`) dense Llama ARM64 CPU backend, declarative Lean 4 architecture plugin (`engine/lean/MonolithLlama.lean`), and in-process JNI scoring contract (`open`, `reset`, `scoreCandidates`, `nextLogits`, `cancel`, `close`).

## Pinned Artifacts & Hashes

- **`Th0rgal/lean-infer` pin:** `7ff756ed72b0788fbdba0c1bf02309bdbe13c480` (Lean `v4.36.0`; zero mutations to `lean-infer`)
- **Verified v2 `model.safetensors`:** `e6915ab6037b7cd6ed3dc75cb94178bc974396aa136301febbdf054512a9fa63` (`74` `F16` tensors, `33,563,136` finite parameters; raw payload SHA-256 `fcc34872b413c34d2f5b9891fbfd3766ce7604fd3d25202ffb4744c9cb2349e0` byte-identical after `[512] -> [1, 512]` RMSNorm header staging via `tools/stage_linfer_v2.py`)
- **Verified v2 `tokenizer.json`:** `8f704c735db3cd85ac7b0832fcb1440e337868c800c2bd0df032973ffbd090a9`
- **Packed `monolith-v2-f32.linfer`:** `4e1b675890deaae208950c037cee95610f4de90112c1e17bd66ad5cb94d6ce87` (`134,266,880` B, `1` VA bank, `74` tensors, `linfer-pack inspect` `payloads verify: true`)
- **Packed `monolith-v2-hq8.linfer`:** `e14ea2e8414df81276c2903df1505c81588f315d6490b2eb94153f351dc9759e` (`34,652,160` B, `1` VA bank, `74` tensors, `linfer-pack inspect` `payloads verify: true`)
- **Differential Lean vs C++ packer check (`tools/linfer_pack_fast.cpp` vs `linfer-pack pack`):** byte-for-byte identical SHA-256 `bfb8429f8c2b35ec936ddaa9ae41d56af2f8b6749ddea162f491c4a819e9ef62`

## Parity, Safety & Performance Verification

1. **Tokenization (`LinferTokenizer`):** `540/540` exact token ID parity against HuggingFace `PreTrainedTokenizerFast` (`528` ordinary bilingual FR/EN/tech strings, `4` NFD-decomposed probes, `8` literal special tokens `<pad>`, `<s>`, `</s>`, `<unk>`).
2. **Layer-by-Layer & Transformers Reference Parity (`monolith_linfer_parity_test`, `33/33` PASS):**
   - `F32` vs independent FP64 `model.safetensors` reference across `embed_tokens`, all 8 decoder blocks (`layers[0..7]`), `model.norm`, and top-16 tied `lm_head` logits: max abs error `4e-6` (hidden states) and `1e-6` (top-16 logits).
   - `F32` vs PyTorch/Transformers `eval_summary.json` (`36` multi-token bilingual continuations): `12/12` top-1 accuracy, `MAE = 0.00116` nats (`max = 0.00366` nats, within CUDA TF32 matmul precision).
   - `HQ8` (`hq8Tile` 64×64 super-tiles + ARMv8.2 `SDOT`) vs `F32`: `12/12` top-1 accuracy, `MAE = 0.0497` nats.
   - Cold full prefill vs 3-step incremental KV-cache decode: `max_diff = 0.000000`.
   - Shared-prefix Branch-Trie multi-candidate scoring (with boundary retokenization across French elisions) vs isolated full sequences: `max_diff = 0.000000`.
3. **Fail-Closed & All-or-Nothing Fallback:**
   - Rejects GGUF magic, corrupt header/directory/payload CRC-32s, stale generations (`ScoreOutcome::Stale`), explicit/concurrent `cancel()` (`ScoreOutcome::Cancelled`), zero/expired budgets, and invalid branches (discarding the entire batch and matching the unloaded lexicon-only engine byte-for-byte).
   - Resets in-RAM prefix KV cache on input field, privacy, locale, and model transitions; protected fields stay outside the scorer.
4. **Regression Suites & Latency:**
   - `monolith_engine_test` (`lexicon-only`): `86/86` PASS (`Etait -> Était`, `n'hesite -> n'hésite`, `ui -> qui`, NFC/NFD, personal words).
   - `monolith_engine_test` (`monolith-v2-f32.linfer` and `monolith-v2-hq8.linfer`): `104/104` PASS on both!
   - `NativeEngine.java` (`-Xcheck:jni`) & `NativeLifecycle.kt` (`-Xcheck:jni`): PASS.
   - ARM64 host warm 12-candidate commit latency (`1` thread `SDOT` + Branch Trie): `p50 = 5.59 ms`, `p95 = 9.88 ms` (`<= 22 ms`).
   - Android Gradle `:app:testDebugUnitTest` & `:app:assembleDebug` (`arm64-v8a` `libmonolith_ime.so`): PASS.
