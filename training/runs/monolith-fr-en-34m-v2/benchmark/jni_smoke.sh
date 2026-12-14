set -euo pipefail
source "$(dirname "$0")/env.sh"
headers=${JAVA_HOME:?Set JAVA_HOME to the host JDK}/include
g++ "${flags[@]}" -fPIC -shared -I"$headers" -I"$headers/linux" \
    "$engine"/src/*.cpp -lllama -licuuc -o libmonolith_ime.so
for model in ../baseline-v1/*.gguf "$name"-*.gguf; do
    echo "$(basename "$model")"
    java -Xcheck:jni "$engine/tests/NativeEngine.java" "$PWD/libmonolith_ime.so" "$lex" "$model"
done
