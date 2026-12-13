set -eu
source "$(dirname "$0")/env.sh"
if ! test -x py/bin/python; then
    python3 -m venv py
    py/bin/pip install -r requirements.txt
fi
sha256sum ../run/hf_final/* "$lex" > inputs.sha256
py/bin/python export.py "$name-f16.gguf"
g++ "${flags[@]}" quant.cpp -lllama -o quant
for type in q8_0 q4_k_m; do
    ./quant "$name-f16.gguf" "$name-$type.gguf" "$type" >"$type.log" 2>&1
done
sha256sum "$name"-*.gguf > gguf.sha256
ls -l "$name"-*.gguf
