# Monolith LM v2 — Spark CPU, 2026-12-13

**Q8_0 tied v1 Q8_0 on commits** (same errors), fixing 27/30 vs 22/30 lexicon-only. It hit 13/60 next targets vs 10/60 v1. No clear upgrade on this small fixture. **Not release-ready:** native regressions and incomplete Unicode parity below.

| Engine | Fix /30 | Preserve /30 | Next@3 /60 | Commit mean / p50 / p95 / p99 ms | >22 ms /300 | Next p50 / p95 ms |
|---|---:|---:|---:|---|---:|---|
| Lexicon |22|29|0|0.354 / 0.325 / 0.613 / 0.839|0|<0.001 / <0.001|
| v1 Q8_0 |27|29|10|8.417 / 7.328 / 14.004 / 45.466|13|1.451 / 1.877|
| v1 Q4_K_M |26|29|8|8.337 / 5.735 / 35.492 / 50.393|26|1.244 / 1.713|
| v2 F16 |26|29|12|13.501 / 11.935 / 34.707 / 51.516|24|2.124 / 2.333|
| v2 Q8_0 |27|29|13|8.970 / 7.284 / 14.731 / 49.744|15|1.454 / 1.860|
| v2 Q4_K_M |26|29|12|7.920 / 5.715 / 33.811 / 51.299|20|1.298 / 1.739|

Unmodified `AutocorrectEngine`, bundled binary lexicon, balanced preset, display 0, no touches/personalization, 128-token runtime context, four threads on CPUs 5–8. Separate steady-clock `decideOnCommit` and `predictNextWords` passes; one warm-up sweep then five seed-907 shuffled sweeps per mode, same order across engines, retaining affinity/cache. Quality = exact hits per sweep averaged over five; 60 hand-authored FR/EN/mixed cases, not independent samples or verified holdout. All changed `weekend` to `week-end`; both Q8s missed `thre`, `résmué`, `marche`. Alternative spellings count as errors. Next targets are single references; predictions may be BPE fragments or fallback lists. Sequential host tests exclude loading, Android/JNI and real typing. The 22 ms LM budget cuts off extra subword scoring, not total commit time; tails and decisions may vary with load.

## Validation

- All five models loaded and returned finite native reranker scores. Repository `engine_test.cpp`: lexicon 53/53; first failure (suite stops): v1 Q8 `n'hesite → n'hésité`, v1 Q4 and v2 Q4 `Etait → C'était`, v2 F16 `ui → ui`, v2 Q8 `Etait → Cétait`. See `suite-*.log`.
- Each v2: 528/528 ordinary ID matches vs HF tokenizer.json (264 texts with/without explicit training BOS; no EOS). Decomposed accents 0/4: HF normalizes NFC, llama.cpp does not here. Normalize upstream before use. Literal reserved strings 0/8: engine disables special parsing. No v1 HF tokenizer comparison.
- All models ranked 12/12 saved sanity choices correctly with a separate 10 s scoring budget, not an engine quality test. Absolute log-score error mean/max vs saved v2 HF over 36 candidates: F16 0.00137/0.00350, Q8 0.04288/0.15304, Q4 0.27883/1.07624. `*.scores.txt`, `*.tokens.json`, `*.jsonl` (repeat 0 warm-up), `summary.txt` retain evidence.

## Reproduce

Run `bash reproduce.sh` from this directory. The wrapper recreates the original workspace layout in a temporary directory. The measured engine was at `0c2d0ef6c07c61d54a2491829aa9f25b3d7033f3` on DGX Spark aarch64. Both supplied v1 hashes were verified. Tests print nonzero suite statuses without blocking measurement. Original suite logs, scores, token comparisons and timed rows are archived in `evidence.tar.gz`. The GGUF hashes are in `../gguf/gguf.sha256`.

GCC 13.3.0, CMake 3.28.3, llama.cpp b7406 (archive SHA pinned in build.sh), Release CPU, native/OpenMP/CUDA off. Python 3.12.3, bundled gguf 0.17.1, NumPy 1.26.4, safetensors 0.6.2, tokenizers 0.22.1; isolated pins in `requirements.txt`. Direct GGUF writer for custom GPT-2 ByteLevel merges, explicit BOS, Q/K RoPE permutation, tied embedding, F32 norms; llama_model_quantize from F16 independently. Source config Transformers 4.57.3, 33,563,136 parameters. `monolith-fr-en-34m-v2-{f16,q8_0,q4_k_m}.gguf`: 67,720,352 / 36,263,104 / 22,594,752 bytes respectively. Second conversion byte-identical; hashes in `gguf.sha256`.
