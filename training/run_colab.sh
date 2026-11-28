#!/usr/bin/env bash
set -euo pipefail

# Run inside Google Colab A100 managed VM
WORK="${1:-/var/lib/orb-node/work/monolith-lm-run}"
mkdir -p "$WORK"
cd "$WORK"

echo "=== GPU & System Check ==="
nvidia-smi || true
lscpu | head -n 15 || true
df -h .

echo "=== Install Python deps ==="
pip install -q --upgrade pip
pip install -q "transformers>=4.46.0" "datasets>=3.0.0" "tokenizers>=0.20.0" "sentencepiece" "safetensors" "gguf"

echo "=== Clone & build llama.cpp quantizer ==="
if [ ! -d "$WORK/llama.cpp" ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$WORK/llama.cpp"
fi
if [ ! -x "$WORK/llama.cpp/build/bin/llama-quantize" ]; then
  cmake -S "$WORK/llama.cpp" -B "$WORK/llama.cpp/build" -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF
  cmake --build "$WORK/llama.cpp/build" --target llama-quantize -j "$(nproc)"
fi

echo "=== Start Bilingual FR/EN Transformer Training ==="
python3 -u "$WORK/train_bilingual_lm.py" \
  --out-dir "$WORK/out" \
  --vocab-size 16384 \
  --hidden-size 512 \
  --layers 8 \
  --heads 8 \
  --kv-heads 4 \
  --intermediate-size 1536 \
  --seq-len 256 \
  --batch-size 128 \
  --total-tokens 450000000 \
  --tokenizer-docs 80000 \
  --lr 6e-4 \
  --min-lr 6e-5 \
  --warmup-steps 400 \
  --eval-every 1000 \
  --save-every 5000 \
  --llama-cpp-dir "$WORK/llama.cpp"

echo "=== Split GGUF artifacts into <=18 MiB chunks for harvest_managed_file ==="
mkdir -p "$WORK/harvest_parts"
for f in "$WORK/out/gguf/"*.gguf; do
  base="$(basename "$f")"
  split -b 18m -d -a 2 "$f" "$WORK/harvest_parts/${base}.part."
done
cp "$WORK/out/eval_summary.json" "$WORK/harvest_parts/"
cp "$WORK/out/tokenizer/tokenizer.json" "$WORK/harvest_parts/"
(cd "$WORK/out/gguf" && sha256sum *.gguf > "$WORK/harvest_parts/gguf.sha256")
(cd "$WORK/harvest_parts" && sha256sum * > SHA256SUMS.txt)

echo "=== DONE: Artifacts ==="
ls -lh "$WORK/out/gguf"
ls -lh "$WORK/harvest_parts"
cat "$WORK/out/eval_summary.json"
