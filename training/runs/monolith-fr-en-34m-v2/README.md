# Monolith LM v2 — FR/EN 34M

Experimental bilingual keyboard reranker and next-token model. Trained from scratch, not fine-tuned from `lm-v1`. This directory is not an Android asset. No personal typing logs were used.

## Retrieve and check

From the repository root with Git LFS installed:

```sh
git lfs pull --include='training/runs/monolith-fr-en-34m-v2/hf_final/model.safetensors'
cd training/runs/monolith-fr-en-34m-v2
sha256sum -c SHA256SUMS
```

Load `hf_final` with `LlamaForCausalLM.from_pretrained` and `PreTrainedTokenizerFast.from_pretrained`. Use this tokenizer, not v1. The tied FP16 weights are for inference or further fine-tuning, not an optimizer checkpoint.

## Run record

- Code: `0c2d0ef6c07c61d54a2491829aa9f25b3d7033f3`. Settings and data mix: [audit](AUDIT.md). Streaming sources were not revision-pinned; this is not a bit-exact replay recipe.
- DGX Spark GB10, 2026-12-12 UTC: log created 17:17:43, summary written 19:51:35 (~2 h 34 min including setup and tokenizer). The training loop averaged 48,939 targets/s (~2 h 33 min). Shutdown handling is excluded.
- 13,732 updates × 32,768 targets = 449,970,176. Final training-window loss 3.2508, perplexity 25.81, not held-out metrics.
- All 14 sanity evaluations scored 12/12. The small test overlaps synthetic training phrases. It does not measure end-to-end correction or phone latency.
- After `[done]`, the process aborted with SIGABRT during shutdown. Cause unresolved. Independent offline CPU reload found no missing or mismatched keys, 33,563,136 finite parameters, a matching 16,384-token vocabulary and the same 12 winners. The process exited and released the GPU.

Equivalent training options from the repo root, writing to a new directory:

```sh
TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=3 RAYON_NUM_THREADS=3 \
python -u training/train_bilingual_lm.py --out-dir work/fresh-run \
  --batch-size 16 --grad-accum 8 --total-tokens 450000000 --save-every 1000
```
