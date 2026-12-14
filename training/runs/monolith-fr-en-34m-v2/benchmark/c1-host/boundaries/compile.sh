set -eu
pkg=../../monolith-keyboard/android/app/src/main/java/md/th0rgal/monolithkeyboard
deps=../kotlin
classpath="$deps/kotlin-stdlib-2.0.21.jar:$deps/android-all-15-robolectric-12650502.jar:$deps/kotlinx-coroutines-core-jvm-1.6.4.jar:autofill-1.1.0.jar:work-runtime-2.10.0.jar"
java -cp "$deps/*" org.jetbrains.kotlin.cli.jvm.K2JVMCompiler -no-stdlib -no-reflect -jvm-target 17 -classpath "$classpath" -d service.jar R.kt "$pkg"/{engine,ime,telemetry}/*.kt
