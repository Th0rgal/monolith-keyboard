# C0 weight inventory · 2026-12-13

The [receipt](receipt.json) was computed from the actual bytes of both
tokenizers, all five historical GGUFs and the V2 safetensors checkpoint.
The eight hashes match the frozen release and checkout. The FP16 scan
found 33,563,136 finite values, 57 matrices and 17 vectors. It checks every
shape and the contiguous data offsets against the pinned architecture.

Only 462 of 16,384 vocabulary entries have the same token and ID in both
tokenizers. Of 15,787 shared tokens, 15,325 changed ID. Keep each version
paired with its own tokenizer. This check compares JSON vocabularies. It
does not establish tokenization parity, numerical parity or phone behavior.

## Repeat with materialized weights

Use a separate local directory for the original lm-v1 release. From the
checkout root with Git LFS, GitHub CLI and Python 3.10+ run

```sh
set -eu
run=training/runs/monolith-fr-en-34m-v2
v1=$(mktemp -d)
gh release download lm-v1 --dir "$v1" --pattern '*.gguf' --pattern tokenizer.json
git lfs pull --include="$run/hf_final/model.safetensors,$run/gguf/*.gguf"
python3 -B "$run/benchmark/c0/weights/audit.py" "$v1" "$run" > "$v1/actual.json"
diff -u "$run/benchmark/c0/weights/receipt.json" "$v1/actual.json"
```

The audit accepts equivalent directory trees outside the checkout. The
original run used Git LFS 3.8.1 fetch and fsck with a separate staging
directory. Git LFS pointers are rejected even if their OIDs are correct.
No model runs or weight conversions take place. Ordinary offline checks
exercise the validator and receipt consistency without downloading files.
