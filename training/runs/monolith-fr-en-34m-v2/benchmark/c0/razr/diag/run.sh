set -eu
d=$(adb shell 'mktemp -d /data/local/tmp/monolith-c0-XXXXXXXX')
case "$d" in /data/local/tmp/monolith-c0-????????) ;; *) exit 1;; esac
trap 'adb shell "rm -rf $d"' EXIT
adb push evidence/lib*.so evidence/monolith_lexicon.bin diag/{cases,classes.dex,corrupt.gguf} "$d/" >/dev/null
adb shell "cd $d && chmod 444 classes.dex && sha256sum *"
adb shell dumpsys device_state | grep mCommittedState
adb shell "cd $d && CLASSPATH=$d/classes.dex app_process /system/bin md.th0rgal.monolithkeyboard.engine.NativeEngine $d $1" > "evidence/bench-$1.txt"
adb shell dumpsys device_state | grep mCommittedState
head -2 "evidence/bench-$1.txt"; tail -2 "evidence/bench-$1.txt"
