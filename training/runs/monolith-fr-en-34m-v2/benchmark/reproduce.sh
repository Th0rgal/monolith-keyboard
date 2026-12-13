#!/usr/bin/env bash
set -euo pipefail
source_dir=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$source_dir" rev-parse --show-toplevel)
work=$(mktemp -d)
echo "Benchmark workspace: $work"
ln -s "$repo" "$work/monolith-keyboard"
ln -s "$source_dir/.." "$work/run"
mkdir "$work/conversion"
cp "$source_dir"/*.{cpp,py,sh} "$source_dir"/{requirements,cases}.txt "$work/conversion/"
gh release download lm-v1 --repo Th0rgal/monolith-keyboard --dir "$work/baseline-v1" -p '*.gguf' -p gguf.sha256
cd "$work/conversion"
bash build.sh
bash convert.sh
bash tests.sh
bash bench.sh
