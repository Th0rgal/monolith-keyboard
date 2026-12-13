# C0 host replay of historical engines

The APK version is a poor proxy for the installed native code. An earlier engine
reproduces all the Razr **hit flags**. Its exact build provenance remains unknown.
The diagnostic logged only equality with each target, so two misses may have
different outputs. No parity or quality improvement follows from this comparison.

## Repeat offline

From the repository root in a full clone with Git, Python 3.10+ and a C++17
compiler, run

```sh
CXX=g++ python3 -B training/runs/monolith-fr-en-34m-v2/benchmark/c0/razr/history/check.py
```

The script verifies the lexicon, ordered fixtures, phone log and Spark commit
rows by SHA-256. It reads pinned Git blobs into temporary directories and compiles
four CPU-only translation units per revision with `-std=c++17 -O3`. No checkout
switch, model, phone or APK is required. [Output](results.txt) was captured on
Linux AArch64 with GCC 16.2.0. The host driver runs one engine per display ID,
balanced, empty touches, space appended to context, seed 907. No JNI or physical
display behavior is simulated. Both IDs yielded the same counts.

| Source | Git tree for engine/src | Razr hit flags matched /360 | Spark commit and suggestions matched /360 | Keep /150 | Fix /150 |
|---|---|---:|---:|---:|---:|
| dea6a0b | 88d5475546e90aeb97d5c35f48f72c86ef6f5a80 | 357 | 201 | 150 | 113 |
| 6502980 | 2476aa8547a49f18abd97b2470154566cd7c5222 | 360 | 222 | 150 | 110 |
| c2277ea | cdb9c11fd7db1d641a7bcb73d3ae40ba2e56b6ef | 342 | 354 | 145 | 110 |
| 08f17c0 | ef18748adf3096b898c6c17efbd2b67b1ca14ac6 | 342 | 360 | 145 | 110 |

Agreement includes warmup. Keep and fix exclude it. Each of the 60 synthetic
cases repeats five measured times. The three differences between Spark and
Razr recur in all six sweeps. Spark changes `weekend` to `week-end`, accounting
for all five lost keeps. Spark correctly restores `cafe` to `café` and changes
`pausse` to `passé` instead of `pause`. Razr misses the first correction and gets
the second, masking the disagreement in the aggregate. The older engine at
`dea6a0b` diverges from the Razr only on three repetitions of `desgin`.

## Independent binary evidence

The [excerpt](branch.txt) comes from installed libmonolith_ime.so with SHA-256
`5b11f8e1028a97d1835f56475ccacf0d0cc6044eeafe3cd678d8db35e1f40944`.
To inspect the retained library locally, use `llvm-objdump -Cd` at
0x1e0f0–0x1e140 and 0x1e1c4–0x1e204 in decideOnCommit and
`llvm-objdump -s --section=.rodata` at 0x641b, 0x6770 and 0x6b73.
The excerpt omits long internal branch labels. Rechecking this excerpt requires
the original library, excluded from the repository.

The exact-word folded-variant path checks for a loaded model and margin ≥1.5,
then handles `ca` and `dont` / `don't`. This matches the narrow rule at
`6502980:engine/src/autocorrect_engine.cpp` lines 268–290. With the loader
disabled, neither `weekend` nor `cafe` qualifies. The later engine adds a
general French restoration rule that can change both, since folding strips
hyphens as well as accents. The historical replay also changes the ranking for
`pausse`, but does not isolate a single scoring coefficient. The relevant
engine changes are visible with `git diff 6502980 c2277ea -- engine/src`.
The matching historical source is a behavioral reference only. Revisions can
share native sources and the original build inputs are unavailable.
