# C0 baseline — partial, not approved for deployment

2026-12-13, Spark aarch64 CPU only. Owner: Monolith checkpoint C0. Base `b9490dddd382618a31e178bb8b5284f249c9be31`, Android source tree `f05bb0cb17aa4c34f861c54573f96a5c6ee4767c`, engine tree `a7c7a2808034dcdbc6f1ef5fd21f8a58c96ad2f4`. These are **not installed APK or loaded model identities**.

## Verify existing evidence

Run `sh check.sh` here with Python 3.10+ and GNU coreutils. It performs offline checks on the Spark and [Razr](razr/) receipts, validates the six seed-907 sweeps per mode and engine, and tests rejection of changed data. LFS pointer validation checks only the recorded identity where the payload is absent. A successful integrity check preserves known failures. It does not certify a deployable model.

## Off-device pipeline for a trusted commit

With a full clean clone, Python 3.10+, C++17 and Git, run the following from the repository root. This checks the C0 diff against its base, creates a disposable local clone at the named commit, runs the evidence checks, builds the disabled-backend lexicon tests, and compares four historical engine builds on both logical display IDs with the archived replay. No third-party neural code is built or linked.

```sh
c0=training/runs/monolith-fr-en-34m-v2/benchmark/c0
CXX=g++ python3 -B "$c0/ci.py" "$(git rev-parse HEAD)"
```

For the complete local replay, append all these options to the Python command.

- `--v1 /path/to/lm-v1 --v2 /path/to/monolith-fr-en-34m-v2` requires the [eight materialized files](weights/). The original scan verified 33,563,136 finite FP16 values. Only 462 vocabulary entries have the same ID in both tokenizers.
- `--apk /path/to/original.apk` verifies the retained 0.2.15 APK and packaged components against the frozen physical receipt. Keep the APK outside this repository.
- `--jvm` runs the seven unmodified Android host tests. Set `GRADLE` to an installed Gradle 8.11.1 executable or put it on PATH. Preload all dependencies. The check never runs the wrapper bootstrap. Use JDK 17, Android SDK 35 and optionally set `AAPT2` to an absolute path to a compatible executable. On this AArch64 Linux host, SDK build-tools 36.0.0 AAPT2 ran under qemu-x86_64. The Android Gradle plugin used compile SDK 35.

The [rollback rehearsal](rehearsal/) uses temporary storage. The [physical validator](physical/) has synthetic tests only. A passing local pipeline is neither a hosted CI result nor evidence of end-to-end phone performance. Keep the draft open until all roadmap gates have independent receipts.

The [paired comparison](paired.md) lists all frozen commit misses. V1 and V2 Q8 produced the same 300 committed strings, yet 158 suggestion lists differed. The V2 top-three increase hides three regressions and six gains on the 60 unique fixtures.

## Historical Spark replay

The original invocation from the parent benchmark directory on Spark was `BENCH_CPUS=5-8 nice -n 10 bash reproduce.sh`. This is a historical control. The new inference target is lean-infer. One build; GCC 13.3.0, CMake 3.28.3, Python 3.12.3, pinned requirements and llama.cpp b7406 in `build.sh`. In the resulting `conversion` directory run `sha256sum -c "$BENCH/engine.sha256" -c "$BENCH/inputs.sha256" -c "$BENCH/../gguf/gguf.sha256"` with BENCH set to the absolute source benchmark directory. All checks passed, including byte-identical v2 exports. `lm-v1` hashes:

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

The [unfolded supplement](unfolded/) covers display 0 visible idle memory, warm keyboard appearance, a stricter private inventory and a second isolated JNI run. The temporary blank editor was removed. The installed keyboard remained unchanged.
See [warm keyboard reopening](reopen/) for the separate synthetic editor visibility test.

The original privileged inventory script preserved in `razr/` could mask errors in pipelines. Treat the observed zero counts as inconclusive on their own. The retained APK and the unconditional failure path in its native loader establish the disabled backend independently.

The authorized Razr 60 Ultra runs 0.2.15 with the matching packaged lexicon and a disabled neural loader. See the [physical receipt](razr/README.md) for the distinction between the live IME and the isolated JNI measurements. Missing gates include both-display end-to-end cold and warm timing, peak memory, energy per commit, sustained thermals and failure handling. Do not collect private typing logs. Keep the candidate off the phone.

Quorum, green CI, merge and deployment remain open. After acceptance, target only the isolated Spark evaluation environment. Preserve the previous bundle, verify hashes before activation and restore its verified selection on rollback. On first installation remove only the new selection. Verify the restored state. The [scratch rehearsal on PR #2](https://github.com/Th0rgal/monolith-keyboard/pull/2#issuecomment-7671610220) is not a live receipt.
