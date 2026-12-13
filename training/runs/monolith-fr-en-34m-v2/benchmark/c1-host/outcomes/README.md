# C1 follow-up: deadline attribution and native ownership

Offline preparation only, Spark ARM64 CPU, 2026-12-13. The parent directory is the unchanged `2895622` record. No device, APK, change to C0 or production rollout. Discard the draft to roll back the host changes. Android rollback remains untested.

## Explicit outcomes

Run `BENCH_CPUS=5-8 bash outcomes.sh` in the same isolated conversion workspace as the parent replay, with the updated benchmark files. The driver checks the C0 fixture digest and uses seed 907, one warmup, five measured permutations, a fresh engine per condition and the same order in every condition. Each row represents 150 correction and 150 keep trials, **not independent examples**. The scorer reports disabled, deadline, complete or failed; the engine also distinguishes no attempt. No production logger or input strings in the trace. The executable fails on an unexpected outcome or if a complete result disagrees with the 2,000 ms control, or a fallback disagrees with a separate unloaded engine. Comparisons include commit, raw, suggestions, flags and confidence (absolute tolerance 0.0001).

`outcomes.txt` is the initial instrumented run, `second.txt` follows native profile reporting, and `packaged.txt` checks the final wrapper. Shared host, no isolation from other work; compilation overlapped part of the last run. No selection of best runs. The five exports use four threads; v2 Q8 also uses two. Each 300-trial condition had 280 eligible scores and 20 skips. Across all three runs, every eligible 2,000 ms score completed, every 0 ms score was disabled and every 1 ms score expired. All actual fallback decisions matched the unloaded control. At 22 ms there were 53 deadline fallbacks across 5,040 eligible calls, losing six correct decisions versus full scoring. All conditions kept 145/150. The deadline rejects late scores; it does not preempt decode.

| v2 Q8 at 22 ms | Deadlines per run | Fixed per run | Commit p95 ms per run |
|---|---|---|---|
| 4 threads | 4 / 2 / 2 | 134 / 135 / 135 | 6.849 / 6.818 / 6.875 |
| 2 threads | 0 / 0 / 0 | 135 / 135 / 135 | 10.443 / 10.469 / 10.569 |

Full Q8 scoring fixes 135/150 versus 110/150 unloaded. The first run reproduced a lost correction due to fallback. This does not retroactively identify the cause of an individual uninstrumented C0 or C1 trial. No threshold, label or Android thread default changed. No-new-failures is still open.

## Host lifecycle and privacy checks

`packaged-tests.txt`: 62/62 without weights, 80/80 for each export. Separately rebuilt without llama.cpp: 62/62. Run `bash jni_smoke.sh` as in the parent directory, then `bash lifecycle.sh` and `bash policy.sh`. Set `KOTLIN_JARS` to a directory containing the Maven Central JARs in `dependencies.sha256` and `ANDROID_JAR` to its `android-4.1.1.4.jar`. The policy runner compiles against Android 15 android-all and executes plain JUnit against Android 9 android-all. Verify artifacts with `sha256sum -c SHA256SUMS` here.

Java JNI and Kotlin wrapper tests both passed on five exports. The Kotlin test holds an operation open, exercises busy fallback and close, then starts another IME before the previous operation drains. It checks bad/missing replacements, status isolation and repeated destruction. The tokenizer profile identifies a compatibility probe, not the weight digest. During contention the wrapper declines interactive work rather than waiting; optional learning events may be dropped. The field guard now also gates calibration and both revert-learning paths. Nine JVM policy tests passed; the tests do not exercise Android service callbacks, settings rendering, actual editors, sync, or the full UI build. No claim that every sensitive field is detectable. Android instrumentation, timing, undo and privacy verification, C0 inventory and quorum remain outstanding.
