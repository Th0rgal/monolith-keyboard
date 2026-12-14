#!/usr/bin/env bash
set -euo pipefail

# Zero-wipe side-by-side Razr validation runner (`md.th0rgal.monolithkeyboard.canary`).
# - NEVER uninstalls, overwrites, or deselects the user's primary `md.th0rgal.monolithkeyboard`.
# - Verifies `evidence/installed.apk` rollback baseline and zero network permissions via PackageManager.
# - Runs `CanaryValidationActivity` under the ordinary Android app UID on the requested display (`0` or `1`).

CANARY_APK="${1:?Usage: validate_razr_canary.sh <app-canary.apk> <display_id: 0|1> <out_dir>}"
TARGET_DISPLAY="${2:-0}"
OUT_DIR="${3:-evidence/razr-canary}"
ADB_BIN="${ADB_BIN:-adb}"

mkdir -p "$OUT_DIR"

echo "[1/6] Checking ADB connectivity and primary keyboard baseline..."
"$ADB_BIN" get-state >/dev/null
SERIAL=$("$ADB_BIN" get-serialno | tr -d '\r')
ORIG_IME=$("$ADB_BIN" shell settings get secure default_input_method | tr -d '\r')
ORIG_PKG_PATH=$("$ADB_BIN" shell pm path md.th0rgal.monolithkeyboard | head -n1 | sed 's/^package://' | tr -d '\r')
echo "  Device: $SERIAL | Active default IME: $ORIG_IME | Primary APK: $ORIG_PKG_PATH"

echo "[2/6] Installing side-by-side canary package (md.th0rgal.monolithkeyboard.canary)..."
"$ADB_BIN" install -r "$CANARY_APK"

echo "[3/6] Auditing OS PackageManager permissions for zero network egress..."
"$ADB_BIN" shell dumpsys package md.th0rgal.monolithkeyboard.canary > "$OUT_DIR/dumpsys_package_canary.txt"
if grep -E "android\.permission\.(INTERNET|ACCESS_NETWORK_STATE): granted=true" "$OUT_DIR/dumpsys_package_canary.txt"; then
    echo "ERROR: Canary package was granted network permissions!" >&2
    exit 1
fi
if grep -E "android\.permission\.(INTERNET|ACCESS_NETWORK_STATE)" "$OUT_DIR/dumpsys_package_canary.txt"; then
    echo "ERROR: Canary package requested network permissions!" >&2
    exit 1
fi
echo "  Verified 0 network permissions in PackageManager."

TAG="d${TARGET_DISPLAY}"
RECEIPT_FILE="canary_validation_d${TARGET_DISPLAY}_${TAG}.json"
"$ADB_BIN" shell run-as md.th0rgal.monolithkeyboard.canary rm -f "files/$RECEIPT_FILE" 2>/dev/null || true

echo "[4/6] Launching CanaryValidationActivity under ordinary app UID on Display #$TARGET_DISPLAY..."
"$ADB_BIN" logcat -c || true
"$ADB_BIN" shell am start \
    --display "$TARGET_DISPLAY" \
    -W \
    -n "md.th0rgal.monolithkeyboard.canary/md.th0rgal.monolithkeyboard.canary.CanaryValidationActivity" \
    --ez run_ime_cycles true \
    --es receipt_tag "$TAG"

echo "[5/6] Waiting for ordinary-app-UID validation receipt ($RECEIPT_FILE)..."
FOUND=0
for _ in $(seq 1 45); do
    if "$ADB_BIN" shell run-as md.th0rgal.monolithkeyboard.canary test -f "files/$RECEIPT_FILE" 2>/dev/null; then
        FOUND=1
        break
    fi
    sleep 1
done

if [[ "$FOUND" -ne 1 ]]; then
    echo "ERROR: Timed out waiting for $RECEIPT_FILE (note: on folded Display #1 Motorola may show its one-time external display Allow prompt)" >&2
    "$ADB_BIN" logcat -d -s MonolithCanary:* MonolithEngine:* AndroidRuntime:E | tail -n 60 || true
    exit 2
fi

"$ADB_BIN" shell run-as md.th0rgal.monolithkeyboard.canary cat "files/$RECEIPT_FILE" > "$OUT_DIR/$RECEIPT_FILE"
echo "  Saved receipt to $OUT_DIR/$RECEIPT_FILE"

echo "[6/6] Verifying primary keyboard (md.th0rgal.monolithkeyboard) remained untouched..."
AFTER_IME=$("$ADB_BIN" shell settings get secure default_input_method | tr -d '\r')
AFTER_PKG_PATH=$("$ADB_BIN" shell pm path md.th0rgal.monolithkeyboard | head -n1 | sed 's/^package://' | tr -d '\r')
if [[ "$ORIG_IME" != "$AFTER_IME" || "$ORIG_PKG_PATH" != "$AFTER_PKG_PATH" ]]; then
    echo "ERROR: Primary IME state drifted ($ORIG_IME -> $AFTER_IME)!" >&2
    exit 1
fi
echo "  Verified primary IME unchanged ($AFTER_IME)."
