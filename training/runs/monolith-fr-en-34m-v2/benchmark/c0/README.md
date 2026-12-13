# C0 baseline — partial, not approved for deployment

2026-12-13, Spark aarch64 CPU only. Owner: Monolith checkpoint C0. Base `b9490dddd382618a31e178bb8b5284f249c9be31`, Android source tree `f05bb0cb17aa4c34f861c54573f96a5c6ee4767c`, engine tree `a7c7a2808034dcdbc6f1ef5fd21f8a58c96ad2f4`. These are **not installed APK or loaded model identities**.

## Replay

From the parent benchmark directory, run `BENCH_CPUS=5-8 nice -n 10 bash reproduce.sh` on Spark. One build; GCC 13.3.0, CMake 3.28.3, Python 3.12.3, pinned requirements and llama.cpp b7406 in `build.sh`. In the resulting `conversion` directory run `sha256sum -c "$BENCH/engine.sha256" -c "$BENCH/inputs.sha256" -c "$BENCH/../gguf/gguf.sha256"` with BENCH set to the absolute source benchmark directory. All checks passed, including byte-identical v2 exports. `lm-v1` hashes:

```
2204d6871e95baf9f8137530a3d6fdb364e65625bef22ef8697a88b503a5f495  monolith-bilingual-fr-en-q8_0.gguf
960b87c6ffcce247e8dd36cadeaa866d19173e8ba32d1ba48caa4b3716e11214  monolith-bilingual-fr-en-q4_k_m.gguf
```

Same 60 synthetic cases, seed 907, one warm-up and five measured sweeps. See `summary.txt`; `spark-evidence.tar.gz` contains native logs, token comparisons, scores and timed synthetic rows. Verify with `sha256sum -c SHA256SUMS` here. No personal data or phone measurements. Both Q8s recovered 135/150 and preserved 145/150; next@3 v1 50/300 vs v2 65/300. These are repeated cases, not independent samples. V2 Q8 commit p50/p95/p99 7.153/14.042/43.648 ms. All v2 variants matched 528/528 ordinary token probes but 0/4 decomposed and 0/8 literal special probes.

## Known red — retain the original tests

Lexicon-only 53/53. All five GGUFs loaded, **all five native suites exited 1**. The wrapper continues on failure. First failures only: v1 Q8 `n'hesite → n'hésité`, both Q4s `Etait → C'était`, v2 F16 and Q8 `ui → ui` in `Ok ceci est ui`. In `conversion`, ten additional invocations of `taskset -c 5-8 ./suite ../monolith-keyboard/android/app/src/main/assets/monolith_lexicon.bin monolith-fr-en-34m-v2-q8_0.gguf` all exited 1 on `ui`. The earlier v2 Q8 `Etait → Cétait` remains open; different first failure is not proof of repair. Cause not isolated.

## Read-only inventory on an authorized ADB workstation

With Python 3.9+, one authorized Razr selected and Monolith already visible in a blank non-sensitive field, run `python3 tools/razr_inventory.py` from the checkout root. The script does not install, switch IMEs, collect text or request root. It hashes installed APKs and attempts to match the private GGUF path and inode against the running process using Android's `run-as`. Only a count of matching mappings leaves the phone, not the memory map. Release builds may prohibit this. Null fields and `unverified` are missing evidence, not proof of lexicon-only operation. A mapping is not proof that the engine actually used the weights. RSS is an instantaneous process sample, not peak memory. Do not send raw ADB logs.

## Outstanding gates

No authorized Razr connection. Still need actual installed APK and loaded model identity, cold/warm timing, memory, energy and fallback measurements on both displays using synthetic input. Do not infer runtime state from asset presence or request private typing logs. No quorum, merge or deployment yet. Target after acceptance: isolated Spark evaluation only. Preserve the previous bundle, verify hashes before activation; rollback by restoring the prior verified selection (or removing only the new selection on first install), then verify the restored state. No phone change for C0.
