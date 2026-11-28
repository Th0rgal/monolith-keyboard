#!/usr/bin/env bash
set -euo pipefail

# Deploy signed Monolith Keyboard APK + optional personal lexicon/calibration to Motorola Razr 60 Ultra
APK="${1:-android/app/build/outputs/apk/release/app-release.apk}"
PKG="md.th0rgal.monolithkeyboard"
IME="$PKG/.ime.MonolithImeService"

if [ ! -f "$APK" ]; then
  echo "APK not found: $APK" >&2
  exit 1
fi

echo "=== Installing $APK on Razr 60 Ultra ==="
adb install -r "$APK"

echo "=== Enabling and selecting Monolith Keyboard IME ==="
adb shell ime enable "$IME"
adb shell ime set "$IME"

if [ -f "personal_lexicon.tsv" ]; then
  echo "=== Pushing personal_lexicon.tsv ==="
  adb push personal_lexicon.tsv /sdcard/Download/personal_lexicon.tsv
  adb shell su -c "cp /sdcard/Download/personal_lexicon.tsv /data/data/$PKG/files/personal_lexicon.tsv && chown \$(stat -c '%u:%g' /data/data/$PKG/files) /data/data/$PKG/files/personal_lexicon.tsv && rm -f /sdcard/Download/personal_lexicon.tsv"
fi

echo "=== Done! Active IME: ==="
adb shell settings get secure default_input_method
