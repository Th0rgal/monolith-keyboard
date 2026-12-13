# Razr 60 Ultra · 2026-12-13 · C0 remains open

The live IME measurements cover idle memory. Timing comes from a separate shell process.
No end-to-end keyboard latency or model inference was measured.

## Verify offline

From this directory with CPython 3.9+ and the parent benchmark files in place, run

```sh
(cd .. && sha256sum -c SHA256SUMS)
sha256sum -c SHA256SUMS
python3 -B -m unittest -v test_receipt
python3 -B receipt.py | diff -u receipt.json -
```

These commands need no phone. They validate the archived data and recompute the
summary, including a row-by-row join with Spark's lexicon baseline. They cannot
recheck device state or prove which source revision built the installed package.

## Installed release

The reference checkout at capture was `08f17c06bb3039932af2bc89f24f6bbefefab511`
(0.2.16, code 18). The installed default IME was 0.2.15 (17). Its streamed APK
matched the on-device SHA-256. See `receipt.json` for that digest and the three
ZIP entry digests. No APK, library, lexicon, model, device identifier or private
typing data is distributed here.

Ordinary inventory could not use run-as. Its unverified fields remain intact.
A later privileged read-only check (`check-installed.sh`, preserved for review)
found the packaged lexicon hash in private storage, zero GGUF files under files/,
no standard model, and zero matching GGUF mappings or descriptors. One aggregate
transcript is retained. The engine mapping name count was also zero, so these
name checks alone cannot prove what ran. The APK contained no GGUF. Independently,
the installed library's `llvm-objdump -Cd` excerpt in `evidence/loader.txt` shows
loadModel clearing state and returning false at 0x1c508. This build has a disabled
GGUF loader. No active model or tokenizer identity can be reported.

## Live IME memory

Process and posture checks bracketed inventory. Each RSS/PSS pair is from one
dumpsys meminfo sample. Inventory's ps RSS is a separate reading. Times are UTC.

| Posture and display | Input | Time | RSS KiB | PSS KiB |
|---|---|---|---:|---:|
| Open 0 | hidden | 13:18:29 | 174548 | 37192 |
| Folded 1 | hidden | 13:21:39 | 213936 | 72151 |
| Folded 1 | shown | 14:09:12 | 221756 | 79393 |
| Folded 1 | shown, six-reading median | 14:09:30–39 | 214952 | 72593 |

The first visible reading is separate. Sequential observations cannot isolate a
folding effect or establish peak typing memory. Visible open-display data is missing.

## Isolated JNI diagnostic

`diag/` preserves the original Java driver and device runner for inspection.
The runner writes temporary files on a phone and replaces the local timing log.
Keep offline verification separate. The original run used the three verified ZIP
entries, javac --release 8 and D8 --min-api 31 (classes.dex SHA-256
`fc02507a34c41953b36d11950567c747b45b002a8648c28bda502221c3fec0d8`).
The synthetic cases file was `'\n'.join(receipt.fixtures()) + '\n'` in UTF-8.
The truncated fixture contained the 13 ASCII bytes `GGUFtruncated`. The missing
path did not exist. The unprivileged app_process ran folded with argument 1,
balanced preset and empty touch arrays. No live keyboard, UI or personalization
participated.

Library, engine and lexicon initialization took 31.314063 ms once with uncontrolled
caches. Diagnostic process VmHWM was 134136 KiB. Each mode used 60 synthetic cases
shuffled with seed 907, one warm-up sweep and five measured sweeps. Percentiles use
linear interpolation across 300 calls per mode. Repetitions share the same cases.

| JNI call | p50 ms | p95 ms | p99 ms | Hits |
|---|---:|---:|---:|---|
| Commit | 0.4517 | 0.8977 | 1.1688 | fix 110/150, preserve 150/150 |
| Next | 0.0013 | 0.0015 | 0.0025 | top three 0/300 |

Both failed loads returned false. The driver would abort on a changed serialized
decision across the 60 warm-up cases per failure. The archive retains hit flags,
so only those flags can be compared again offline. A functional backend's failure
handling remains untested.

Spark lexicon preserved 145/150 and fixed 110/150. In each measured sweep JNI
preserved `weekend` and corrected `pausse` to `pause`, while Spark missed both.
Spark corrected `cafe` to `café` and JNI missed it. No other hit flags differed.
Spark used display argument 0 and a separate build. [Historical replay](history/README.md) matches the observed hit flags with an older engine on both display IDs. The exact build remains unverified.
The phone log cannot recover actual text on misses.

Outstanding work includes both-display cold and warm end-to-end latency, peak IME
memory, sustained thermals, energy per commit, cancellation, service death and
model-enabled failure tests. This receipt confers no release approval.
