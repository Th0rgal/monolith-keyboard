cd "$(dirname "${BASH_SOURCE[0]}")"
export HOME=$PWD TMPDIR=$PWD/tmp XDG_CACHE_HOME=$PWD/cache CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 CCACHE_DISABLE=1
mkdir -p tmp
if [[ -n ${BENCH_CPUS:-} ]]; then taskset -pc "$BENCH_CPUS" $$ >/dev/null; fi
lex=../monolith-keyboard/android/app/src/main/assets/monolith_lexicon.bin
name=monolith-fr-en-34m-v2
export PYTHONPATH=$PWD/llama.cpp-b7406/gguf-py
engine=../monolith-keyboard/engine
flags=(-std=c++17 -O3 -DMONOLITH_WITH_LLAMA=1 -I$engine/src -Illama.cpp-b7406/include -Illama.cpp-b7406/ggml/include -Lbuild/bin '-Wl,-rpath,$ORIGIN/build/bin')
