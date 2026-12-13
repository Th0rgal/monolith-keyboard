set -euo pipefail
source "$(dirname "$0")/env.sh"
compiler=${KOTLIN_JARS:?Set KOTLIN_JARS to the Kotlin and test dependency directory}
src="$engine/../android/app/src"
pkg=java/md/th0rgal/monolithkeyboard
classpath="$compiler/kotlin-stdlib-2.0.21.jar:$compiler/junit-4.13.2.jar:$compiler/hamcrest-core-1.3.jar"
java -cp "$compiler/*" org.jetbrains.kotlin.cli.jvm.K2JVMCompiler -no-stdlib -no-reflect \
    -classpath "$classpath:$compiler/android-all-15-robolectric-12650502.jar" -d policy.jar \
    "$src/main/$pkg/telemetry/PrivacyGuard.kt" \
    "$src/main/$pkg/ime"/{QwertyKeyboardView,HapticFeedback,DisplayProfile,InputFieldPolicy,KeyPreviewOverlay,PreviewHeadroomView,EditBoundary,EditorBoundary}.kt \
    "$src/test/$pkg"/{telemetry/PrivacyGuardTest,ime/InputFieldPolicyTest,ime/EditBoundaryTest}.kt
java -cp "policy.jar:$classpath:$compiler/android-all-9-robolectric-4913185-2.jar" org.junit.runner.JUnitCore \
    md.th0rgal.monolithkeyboard.telemetry.PrivacyGuardTest md.th0rgal.monolithkeyboard.ime.InputFieldPolicyTest \
    md.th0rgal.monolithkeyboard.ime.EditBoundaryTest
