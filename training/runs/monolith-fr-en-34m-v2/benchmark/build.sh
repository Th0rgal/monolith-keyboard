set -eu
source "$(dirname "$0")/env.sh"
test -f llama.tar.gz || curl -fLsS https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/b7406 -o llama.tar.gz
echo '2493a856b02453ff0b8a7a6ca26e0f548486e9e7008258b5aeef5dbfd14e66ce  llama.tar.gz' | sha256sum -c -
test -d llama.cpp-b7406 || tar xf llama.tar.gz
cmake -S llama.cpp-b7406 -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_CUDA=OFF -DGGML_OPENMP=OFF -DGGML_CCACHE=OFF -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF
cmake --build build --target llama -j4
