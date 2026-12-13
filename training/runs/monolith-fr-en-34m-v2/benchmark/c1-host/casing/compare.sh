set -euo pipefail
source ./env.sh
echo 'fa3a9c9da452da63e37ac85e93abe395b3ab9386180bec640da5231b01defbfb  cases.txt' | sha256sum -c -
for revision in previous current; do
    src=$engine/src
    if [[ $revision == previous ]]; then src=casing/engine/src; fi
    g++ -I"$src" "${flags[@]}" casing/decisions.cpp "$src"/{spatial_model,lexicon,llama_reranker,autocorrect_engine}.cpp -lllama -licuuc -o "compare-$revision"
done
models=('' ../baseline-v1/*.gguf "$name"-*.gguf)
[[ ${#models[@]} == 6 ]]
for model in "${models[@]}"; do
    previous=$(./compare-previous "$lex" "$model" < cases.txt | sha256sum)
    current=$(./compare-current "$lex" "$model" < cases.txt | sha256sum)
    printf '%s previous=%s current=%s\n' "${model##*/}" "${previous%% *}" "${current%% *}"
    [[ $previous == "$current" ]]
done
