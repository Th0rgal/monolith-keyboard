# C1 synthetic region race — 2026-12-13

Follow the parent host policy and type-check instructions. `race-before.txt` is the first regression run on `e4a5877` production code with the new change-after-region fixture. The first case moved the synthetic cursor to zero when accepting the region. The old implementation still issued a write. The failing assertion stopped the loop; this is not five observed baseline failures.

`race-final.txt` is the expanded suite after rechecking the target between region and commit. Cursor movement, changed suffix, changed right context, normalization drift and an unavailable second read all leave the simulated editor text and cursor as changed externally, with zero commits and no active region. A throwing read also releases the region and propagates the exception. Unpaired surrogate halves at word boundaries now prevent correction and double-space substitution. JUnit blank lines omitted. `typecheck.txt` records the separate host source compile with placeholder resources.

This adds one surrounding-text read per accepted region. No Android IPC, editor, timing or device safety inference: a change after that read or a silently ignored composing region is still possible. No C0 changes or deployment. Revert this draft commit for the previous host code. Verify files with `sha256sum -c SHA256SUMS`.
