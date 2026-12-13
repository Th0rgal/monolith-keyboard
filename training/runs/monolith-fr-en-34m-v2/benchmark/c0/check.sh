#!/bin/sh
# Offline C0 evidence checks only. No ADB, runtime builds, or downloads.
set -eu
cd "$(dirname "$0")"
sha256sum -c SHA256SUMS
python3 -B verify.py
python3 -B -m unittest -v test_verify
cd razr
sha256sum -c SHA256SUMS
python3 -B -m unittest -v test_receipt
python3 -B receipt.py | diff -u receipt.json -
