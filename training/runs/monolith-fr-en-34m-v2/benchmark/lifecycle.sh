set -euo pipefail
source "$(dirname "$0")/env.sh"
compiler=${KOTLIN_JARS:?Set KOTLIN_JARS to the Kotlin 2.0.21 compiler dependency directory}
classpath="$compiler/kotlin-stdlib-2.0.21.jar:${ANDROID_JAR:?Set ANDROID_JAR to an Android API stub jar}"
java -cp "$compiler/*" org.jetbrains.kotlin.cli.jvm.K2JVMCompiler -no-stdlib -no-reflect \
    -classpath "$classpath" -d lifecycle.jar \
    "$engine/../android/app/src/main/java/md/th0rgal/monolithkeyboard/engine/NativeEngine.kt" \
    "$engine/tests/NativeLifecycle.kt"
for model in ../baseline-v1/*.gguf "$name"-*.gguf; do
    echo "$(basename "$model")"
    java -Xcheck:jni -Djava.library.path="$PWD" -cp "lifecycle.jar:$classpath" \
        md.th0rgal.monolithkeyboard.engine.NativeLifecycleKt "$model" "$lex"
done
