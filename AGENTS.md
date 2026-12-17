# AGENTS.md — Monolith Keyboard (`md.th0rgal.monolithkeyboard`)

Standing architecture, invariants, and verification rules for agents working in `Th0rgal/monolith-keyboard`.

## 1. Architecture & Runtime Invariants

1. **Zero network egress (hard privacy boundary):**
   - `android/app/src/main/AndroidManifest.xml` explicitly strips `android.permission.INTERNET` and `android.permission.ACCESS_NETWORK_STATE` (`tools:node="remove"`).
   - Never add network permissions, cloud sync workers, or IPC keystroke exports. Both neural inference (`lean-infer`) and overnight personalization (`LocalPersonalizationJobService`) run 100% offline in-process.
   - `PrivacyGuard` must exclude passwords, PINs, OTPs, `IME_FLAG_NO_PERSONALIZED_LEARNING` / incognito editors, password managers, wallets, and banking apps before any local telemetry or vocabulary capture.

2. **Neural backend (`lean-infer` only, never `llama.cpp`):**
   - Neural candidate scoring and next-word prediction use `Th0rgal/lean-infer` via `engine/src/linfer_scorer.cpp` (`monolith-v2-hq8.linfer`, `33.0 MiB`, 33.6M-parameter 8-layer Llama [`th0rgal/monolith-lm-v2-fr-en-34m`](https://huggingface.co/th0rgal/monolith-lm-v2-fr-en-34m)).
   - Candidate scoring runs in both `suggestWhileTyping` (live suggestion bar) and `decideOnCommit` using a shared-prefix branch trie (`scoreCandidates`), with atomic all-or-nothing fallback to lexicon-only mode if weights are absent, cancelled, or exceed deadline.

3. **2D keyboard distance & C3 monotone ranker (`[20 -> 64 -> 16 -> 1]`):**
   - `engine/src/lexicon.cpp` scores physical finger landings with per-display 2D Gaussians (`spatial_model.cpp`) capped by physical key distance (`0.95 + 0.85 * d_key^2`), plus an L1-cached `tap_pen[32][26]` continuous keyboard-distance scan with at most `2` reserved tail slots for `ed = 3..4` multi-slip candidates (so primary `ed <= 2` recall never drops).
   - Whenever input feature scales (`f[0..19]`) or candidate pool membership change, re-extract `dev` features with `monolith_c2_c3_runner` and retrain `training/eval_c2/c3_ranker_weights.json` + `engine/src/c3_ranker_weights_default.inc`, then verify `monolith_ranker_parity_test` and `monolith_engine_test`.

4. **Android Jetpack Compose / WebView `InputConnection` boundary (`EditBoundary.kt`, `EditorBoundary.kt`):**
   - Jetpack Compose `BasicTextField` and WebView return `SurroundingText` with `offset == -1`. Never bail out when `offset < 0`; fall back to `getTextBeforeCursor` / `getTextAfterCursor` (`CursorWindow.readRelative` / `readBeforeAfter`) and replace committed words atomically via `beginBatchEdit()` -> `finishComposingText()` -> `deleteSurroundingText()` -> `commitText()` -> `endBatchEdit()`.

5. **Android 15 `libminikin.so` crash-proof typography (`MonolithFonts.kt`):**
   - On Android 15 devices with OEM `/product/fonts/` theme overlays (`Typeface.updateThemeFont`), `"sans-serif"`, `Typeface.DEFAULT`, and the default `"sans-serif"` fallback chain attached by `ResourcesCompat.getFont(...)` can reference `/product/fonts/<ThemeFont>.ttf` paths that return `ENOENT` inside isolated app namespaces (`umount_modules: true` / SUSFS), causing `minikin::Font::prepareFont()` to null-dereference (`SIGSEGV` at `0x0`).
   - Always load typefaces through `MonolithFonts` (`sansRegular`, `sansMedium`, `serifRegular`, `monoRegular`), which builds from APK-bundled `res/font/` assets, appends a verified-readable `/system/fonts/Roboto-Regular.ttf` proportional fallback, and anchors `.setSystemFallback("monospace")`.
   - Keep `<item name="android:typeface">monospace</item>` in `res/values/themes.xml` and `res/values-night/themes.xml`, and call `setSwitchTypeface(...)` on every `android.widget.Switch`.

## 2. Verification Gates Before Merging

Run both native C++17 and Android JVM/Lint/APK gates before merging any change:

```bash
# 1. Native C++17 engine, lean-infer parity, ranker parity, C5 personalization, and C6 backend tests
cmake -S engine -B build-host -DCMAKE_BUILD_TYPE=Release -DMONOLITH_BUILD_TESTS=ON
cmake --build build-host -j
ctest --test-dir build-host --output-on-failure

# 2. Android JVM unit tests, release lint, and ARM64 APK build
cd android
./gradlew -Pmonolith.bundleModelDir="$PWD/../work/apk-model-assets" \
  :app:testDebugUnitTest :app:lintVitalRelease :app:assembleRelease
```

## 3. Safe Physical Device Upgrade (Razr 60 Ultra)

- Always upgrade in-place with `adb install -r` using the matching persistent keystore so `personal_lexicon.tsv`, `learned_personal_lexicon.tsv`, `spatial_cal_d0.json`, `spatial_cal_d1.json`, and `monolith_telemetry.db` are preserved (never `pm clear` or `adb uninstall`).
- If compiled C3 base ranker weights (`c3_ranker_weights_default.inc`) were retrained, remove stale on-device `files/c3_ranker_weights.json` so the updated base ranker activates immediately while preserving spatial calibration and personal vocabulary; `LocalPersonalizationJobService` will re-fit the 17-parameter personal head on the next idle+charging window.
