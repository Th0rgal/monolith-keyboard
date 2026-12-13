# C1 host edit-boundary checks — 2026-12-13

Offline preparation on Spark ARM64, relative to `ef613d8`. Synthetic strings only. No app, real editor, sync, device, model change or deployment. The parent and `outcomes` records are unchanged.

## Findings and changes

- The old suffix helper could delete a shorter, case-insensitive prefix and unconditionally insert a replacement even on mismatch. The prediction path could consume an unrelated trailing word. Replacement now needs a collapsed selection, absolute UTF-16 position, exact suffix and matching nearby context (up to eight units per side). Empty prediction anchors authorize insertion only, never replacement. The label and chip index must still match.
- Instead of deleting first, the adapter requests a composing region and submits one replacement in a batch. It checks the resulting cursor and text before enabling undo or learning from a replacement. A raw commit finishes composition and adds only the delimiter. Ordinary letter input sends only the new input, so it does not replay a whole word if a span disappears. The logical buffer can span multiple input events; the visible composing span may cover only the latest input.
- Reverts use original spelling and delimiter, without normalization. Supplementary code points and combining marks participate in word boundaries; backspace steps by code point, not grapheme cluster. Bulk undo, cut and double-space conversions require a matching location. Selection changes invalidate stale offers.

## Reproduce

Use the isolated `host-c1` scratch layout from the parent, sibling to `monolith-keyboard`. Copy current `benchmark/{policy.sh,env.sh}` into scratch. Check `kotlin/` against `../outcomes/dependencies.sha256` from this evidence directory. From scratch run `KOTLIN_JARS="$PWD/kotlin" bash policy.sh`. `tests.txt` is JUnit output with blank lines omitted. The 13 boundary tests include 80 correction/undo combinations (four prefixes, five raw forms, four delimiters), plus nine existing policy/privacy tests. No Android editor is instantiated.

For the separate source type-check, copy `compile.sh`, `R.kt` and `androidx.sha256` into scratch `boundaries/`. Obtain `androidx.autofill:autofill:1.1.0` and `androidx.work:work-runtime:2.10.0` AARs from Google Maven. In that directory run `for archive in *.aar; do unzip -p "$archive" classes.jar > "${archive%.aar}.jar"; done`, `sha256sum -c androidx.sha256`, then `bash compile.sh`. This compiles engine, IME and telemetry sources with Kotlin 2.0.21, JVM target 17, Android 15 android-all and placeholder resource IDs. It uses compiler-bundled coroutines 1.6.4 rather than the app's 1.9.0. No Gradle resource/link, APK or runtime validation. Verify this record here with `sha256sum -c SHA256SUMS`.

## Limits

The synthetic buffer is synchronous. A batch is not an atomic compare-and-swap. An editor could ignore the region, delay a write, transform text or return a stale snapshot. A failed post-check suppresses dependent actions, not an already applied edit. Matching bounded context cannot detect every edit. Unknown offsets or unavailable snapshots disable region-based features including word deletion; password word deletion is disabled. Callback ordering, composing underline, coverage of editor APIs, IPC latency and real typing remain unmeasured. No acceptance or rollback-on-device claim. Discard this draft change to revert the host preparation.
