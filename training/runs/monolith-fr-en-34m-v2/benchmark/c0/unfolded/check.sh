#!/bin/sh
set -eu
cd "$(dirname "$0")"
(cd .. && sha256sum -c SHA256SUMS)
(cd ../razr && sha256sum -c SHA256SUMS)
sha256sum -c SHA256SUMS
python3 -B -m unittest -v test_unfolded
python3 -B verify_unfolded.py | diff -u summary.json -
