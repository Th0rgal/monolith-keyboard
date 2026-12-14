# C0 rollback rehearsal

From this directory on Linux with Python 3.10+ run

```sh
python3 -B -m unittest -v test_rehearsal
python3 -B rehearsal.py
```

Each run uses a private temporary directory and takes no target path. It copies the C0 Spark archive, summary and SHA256SUMS. The prior fixture uses the parent benchmark's evidence.tar.gz and summary.txt with a manifest generated from pinned hashes. Neither archive is extracted or executed.

Each bundle ID is the SHA-256 of its manifest. The rehearsal verifies all bytes before publishing a read-only directory under its ID. It never overwrites a bundle. It atomically replaces a relative current symlink and verifies the selection. First-install rollback unlinks only that selection. Upgrade rollback rechecks the previous bundle before switching back. The temporary directory is discarded on exit.

This is single-writer local evidence only. Tests cover failed copies and pointer swaps, corruption and stale selection. They do not prove power-loss durability, live Spark deployment or model readiness.
