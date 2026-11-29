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

echo "=== Enabling and selecting Monolith Keyboard IME (Display #0 + Cover Screen Display #1) ==="
adb shell ime enable "$IME"
adb shell ime set "$IME"
adb shell settings put secure default_display_ime "$IME"
adb shell settings put secure desktop_ime_default "$IME"
adb shell settings put secure cli_enabled_input_methods "$IME:com.google.android.inputmethod.latin/com.google.android.inputmethod.latin.LatinIME"
adb shell settings put secure cli_ime_default "$IME"

echo "=== Enabling offline bilingual FR/EN SpellChecker ==="
adb shell settings put secure spell_checker_enabled 1
adb shell settings put secure selected_spell_checker "$PKG/.ime.MonolithSpellCheckerService"
adb shell settings put secure selected_spell_checker_subtype 0

for f in personal_lexicon.tsv shortcuts.tsv spatial_cal_d0.json spatial_cal_d1.json; do
  if [ -f "$f" ]; then
    echo "=== Pushing $f ==="
    adb push "$f" "/sdcard/Download/$f"
    adb shell su -c "cp /sdcard/Download/$f /data/data/$PKG/files/$f && chown \$(stat -c '%u:%g' /data/data/$PKG/files) /data/data/$PKG/files/$f && chmod 600 /data/data/$PKG/files/$f && rm -f /sdcard/Download/$f"
  fi
done

echo "=== Done! Active IME: ==="
adb shell settings get secure default_input_method
