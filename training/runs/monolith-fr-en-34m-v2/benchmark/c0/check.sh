#!/bin/sh
# Offline C0 evidence checks only. No ADB, runtime builds, or downloads.
set -eu
cd "$(dirname "$0")"
sha256sum -c SHA256SUMS
python3 -B verify.py
python3 -B paired.py | diff -u paired.md -
python3 -B -m unittest -v test_verify test_inventory test_paired test_ci
(cd weights && python3 -B -m unittest -v test_audit)
(cd physical && python3 -B -m unittest -v test_validate)
(cd rehearsal && python3 -B -m unittest -v test_rehearsal && python3 -B rehearsal.py)
sh unfolded/check.sh
(cd reopen && sha256sum -c SHA256SUMS && python3 -B -m unittest -v test_reopen)
cd razr
sha256sum -c SHA256SUMS
python3 -B -m unittest -v test_receipt
python3 -B receipt.py | diff -u receipt.json -
