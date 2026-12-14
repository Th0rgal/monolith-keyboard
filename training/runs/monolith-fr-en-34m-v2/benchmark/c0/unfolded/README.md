# C0 unfolded supplement · Razr 60 Ultra · 2026-12-13

Run `sh check.sh` here with Python 3.9+ to verify the three checksum manifests,
run the tests and regenerate `summary.json` for comparison. No device or network
is used. The recorded editor APK digest and two thermal observations below are
capture notes. The offline checks cannot independently establish them.

## Visible idle IME on display 0

With diagnostic permission a separate test-only editor was installed and shown.
Its APK SHA-256 was `db30a7df7f9305050a0c60a272e27e52629e371f09ffea78b739d7774c1abd13`.
The original editor sources are in `diag/editor/`. The local build used
javac --release 8, Android 35, D8 min API 31, aapt2 and debug signing. The local
build script SHA-256 was `041e8209d30a079f8ebf9c09d907d99e0a30702534547abb522bf5eecc0d4bc9`.
Signing configuration and binaries are omitted. The editor requests no manifest
permissions. It requests focus in a blank field with personalized learning
disabled by editor flag. Its window inset callback cannot establish commit latency.

All six OPENED observations from 16:29:46 to 16:29:55 UTC show the default
Monolith IME with input shown on display 0 and the same installed 0.2.15 APK
digest as the [earlier receipt](../razr/README.md). Median meminfo RSS was
217784 KiB and median PSS was 60726 KiB. Inventory ps RSS is a separate reading.
These are idle snapshots. The earlier visible-open evidence gap is now covered.

Ordinary inventory retained unverified private fields. The separate read-only
check in `diag/strict-state.sh` confirmed a matching lexicon, no GGUF under
files/ and zero GGUF name matches in maps or descriptors with stable PID and
user at the endpoints. Only filtered results are archived. These name checks
cannot demonstrate active inference.

## Isolated JNI with display argument 0

Same installed library and lexicon hashes, driver, seed 907 and 60 synthetic
cases as the folded run. After one warm-up, five repeated sweeps yielded

| Call | p50 ms | p95 ms | p99 ms | Hits |
|---|---:|---:|---:|---|
| Commit | 1.5127 | 2.9046 | 3.8376 | fix 110/150, preserve 150/150 |
| Next | 0.0039 | 0.0046 | 0.0071 | top three 0/300 |

Initialization took 86.231980 ms once with uncontrolled caches. Shell process
VmHWM was 135608 KiB. Android thermal status was 0 before and after JNI.
There is no sustained series and these sequential runs cannot isolate a folding
effect. The visible editor did not drive these JNI calls.

All 840 hit flags matched the folded run including warm-up and both 60-case
disabled-loader probes. Hit equality does not imply identical returned strings.
The same Spark disagreements on `weekend`, `pausse` and `cafe` persist with
argument 0 on both platforms. The [historical replay](../razr/history/README.md)
reproduces all 360 commit hit flags with `6502980`. Exact installed build
provenance remains open.

C0 still lacks live cold and warm commit and next-word measurements, peak typing
RSS, matched idle energy, sustained thermal data and live failure coverage
including cancellation and service death. This supplement cannot satisfy the
[physical aggregate contract](../physical/README.md).

## Warm keyboard appearance on display 0

The first editor launch during setup observed 125.187240 ms. A subsequent
six-launch series restarted only the blank editor with the same Monolith PID
at each check. Focus request to first visible nonzero IME inset ranged from
78.280156 to 91.339063 ms with median 85.162865 ms. The callback recorded
880 px and each subsequent poll confirmed a focused empty editor. This
includes editor and window work. It does not time the first rendered key,
fresh service initialization, typing or next-word prediction.

`diag/appear.sh` records the device-side procedure for this specific signed
probe only. It stops only the temporary editor after each observation. The
power-service dump reported broken pipes when grep exited on an awake match.
All six iterations and the final hidden-state check exited successfully.
After the series, the editor hash was rechecked, the editor uninstalled and
its absence confirmed. Monolith remained the default with unchanged APK
digest. No keyboard candidate was installed.
