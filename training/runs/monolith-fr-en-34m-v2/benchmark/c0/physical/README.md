# C0 physical aggregate contract · evidence outstanding

Offline only, Python 3.9+. Run `python3 -B -m unittest -v test_validate` here.
The in-memory fixture is fabricated. No physical result is bundled. To review
an independently collected aggregate, first check the sibling razr/SHA256SUMS
from that directory, then run `python3 -B validate.py RECEIPT.json` here.

Exit 1 indicates missing, malformed, incomplete or unsafe evidence. Exit 0 checks
structure and internal consistency only. A JSON declaration cannot prove hardware,
timing boundaries, controlled conditions or fault injection. Review collection
methods, duration, repetitions and provenance separately. No performance threshold
or C0 approval is implied. Preserve failed trials for review.

## UTF-8 JSON v1

Only the keys below are permitted. No duplicate keys, free text, typed words,
suggestions, logs, serials, identifiers or per-event records. Use synthetic
fixtures exclusively. Numbers are positive signed 64-bit integers except where
zero is explicitly allowed. See `test_validate.fixture` for the precise shape.

- Root requires `schema` = `c0-physical-v1`, `scope` = `razr60ultra-live-ime-e2e`,
  `apk_sha256` matching the installed package in ../razr/receipt.json,
  `synthetic_cases_sha256` matching ../../cases.txt, and two objects named
  `folded` and `unfolded`. Each object requires the following fields.
- `display` is 1 folded or 0 unfolded. Require the active visible installed IME
  and a synthetic editor on that display. Exclude shell JNI, host and emulator runs.
- `cold_load`, `cold_commit`, `warm_commit`, `next` each contain `count`,
  `p50_ns`, `p95_ns`, `p99_ns`. Use ordered percentiles with linear interpolation
  at (count − 1) × q, rounded to integer nanoseconds. Pair each fresh process
  request to keyboard readiness with its first commit. Measure commits from
  separator event to observed editor update. Measure next-word from triggering
  event to displayed suggestion update or observed completion with empty output.
  Missing observations cannot be recorded as zero.
- `peak_rss_kib` covers the IME process during typing. For the sustained warm
  window, `thermal` requires `duration_ms`, `samples` (at least start and end),
  and Android thermal status `start`, `peak`, `end` (0–6).
- `energy` requires `active_ms` and `idle_ms` equal to the warm window duration,
  `commits` equal to warm count, measured `active_uj`, `idle_uj`, and
  `matched_idle` true. Match display, brightness, editor, keyboard visibility,
  power source, initial thermal state and background work. Report signed
  (active − idle) / commits. Investigate nonpositive deltas and measurement noise.
- `fallback` requires `missing`, `corrupt`, `cancellation` and `service_death`.
  Each requires actual `triggered` count, `safe` count (zero allowed but any
  shortfall fails), and `recovery` timing with one observation per trigger.
  Measure fault to usable safe input. Check preserved text, no stale result,
  and working subsequent input. A disabled loader returning false in isolation
  cannot establish live fault coverage. Leave unavailable evidence missing.
