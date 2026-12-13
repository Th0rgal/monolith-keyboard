set -eu
source "$(dirname "$0")/env.sh"
(cd ../baseline-v1; sha256sum -c gguf.sha256)
sha256sum -c gguf.sha256
g++ "${flags[@]}" -c "$engine"/src/{spatial_model,lexicon,llama_reranker,autocorrect_engine}.cpp
ar rcs core.a spatial_model.o lexicon.o llama_reranker.o autocorrect_engine.o
g++ "${flags[@]}" "$engine/tests/engine_test.cpp" core.a -lllama -licuuc -o suite
failed=0
for model in '' ../baseline-v1/*.gguf "$name"-*.gguf; do
    log="suite-$(basename "${model:-lex}").log"
    status=0
    ./suite "$lex" "$model" >"$log" 2>&1 || status=$?
    echo "$log exit $status"
    if ((status != 0)); then failed=1; fi
    tail -2 "$log"
done
exit "$failed"
