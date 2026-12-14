# C1 host — Unicode initial capitals and short words

Spark ARM64, synthetic only, parent `22249a6`. The previous engine counted UTF-8 bytes for short-word rules and recognized only ASCII uppercase initials. In the unloaded probe, `Été` became `été`, `ÀÉ` became `se`, and `œ` became `le`. The native engine now classifies NFC code points, protects multi-capital and single-code-point inputs after the existing explicit exceptions, and uses ICU simple uppercase for candidate initials in live, scoring and commit paths. No-change and undo retain original bytes. This is not grapheme segmentation or locale-specific multi-character case mapping.

## Reproduction

Use the isolated `host-c1` setup from the parent records, with the five checked exports. Copy this directory's `compare.sh` and `decisions.cpp` into scratch `casing/`. Extract `git archive 22249a6 engine/src` into that scratch subdirectory. Follow `../elision` for the two no-llama builds, using the current test source and `casing/engine/src` for the parent. `before.txt` and `after.txt` are filtered to failures, benchmark and totals. Six failures on the parent, 86/86 on the candidate. The new typo probes deliberately use empty context to isolate the lexical path. The current standalone build also used `-Wall -Wextra` without warnings.

From scratch run `BENCH_CPUS=5-8 bash outcomes.sh`, then `bash casing/compare.sh`, `bash jni_smoke.sh` and `bash lifecycle.sh` as in `../outcomes` and `../clipped`. Check `binaries.sha256` in scratch and `SHA256SUMS` here. The comparison script verifies the frozen synthetic fixture digest, then pipes each ordered decision stream directly to SHA-256. The unlabeled first digest pair in `comparison.txt` is unloaded. All six pairs matched: 60 fixed cases in file order per condition, no touches, four threads and a 2,000 ms budget for each loaded export. This checks raw and commit bytes, correction flags, score outcome, confidence and ordered suggestions. It does not show improvement on independent data or guarantee parity at a short deadline.

## Deadline replay

Seed 907, repeated cases, 22 ms: 10 deadlines in 1,680 eligible calls, one lost correction on v2 F16 versus full scoring. All six configurations kept 145/150. Both v2 Q8 configurations fixed 135/150; four threads had 3/280 deadlines and two had 0/280. Other work including the standalone build overlapped part of the shared-host replay. No Android build, on-device timing, promotion or no-new-failures claim. C0 unchanged. Revert this draft change to restore the previous host engine.
