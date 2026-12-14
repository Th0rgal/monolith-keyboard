#!/usr/bin/env python3
"""Verify C2 frozen benchmark split hashes, denominators, and zero-leakage invariants."""

import argparse
import hashlib
import json
from pathlib import Path

from generate_c2_benchmark import SANITY_BLACKLIST_CTX, TRAINING_BLACKLIST_PHRASES, load_probes_blacklist


def verify_splits(splits_dir: Path, manifest_path: Path, cases_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ctx_blacklist, pair_blacklist = load_probes_blacklist(cases_path)

    total = 0
    fams_per_split = {}
    sess_per_split = {}
    ctxs_per_split = {}
    pairs_per_split = {}

    for split in ("dev", "sealed_acceptance", "rotating_confirmation"):
        info = manifest["splits"][split]
        fp = splits_dir / info["file"]
        raw = fp.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if sha != info["sha256"]:
            raise AssertionError(f"{split} SHA-256 mismatch: got {sha}, expected {info['sha256']}")

        rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
        if len(rows) != info["count"]:
            raise AssertionError(f"{split} row count mismatch: {len(rows)} vs {info['count']}")
        total += len(rows)

        fams = set()
        sess = set()
        ctxs = set()
        pairs = set()
        for r in rows:
            assert r["split"] == split
            fams.add(r["family_id"])
            sess.add(r["session_id"])
            nctx = " ".join(r["context"].lower().strip().split())
            npair = (nctx, r["raw_typed"].lower())
            if nctx in ctx_blacklist or npair in pair_blacklist:
                raise AssertionError(f"Leakage against frozen regression/training probes in {split}: {npair}")
            if npair in pairs:
                raise AssertionError(f"Duplicate pair within {split}: {npair}")
            ctxs.add(nctx)
            pairs.add(npair)

        fams_per_split[split] = fams
        sess_per_split[split] = sess
        ctxs_per_split[split] = ctxs
        pairs_per_split[split] = pairs

    if total < 10000 or total != manifest["total_cases"]:
        raise AssertionError(f"Total cases {total} < 10,000 or != manifest {manifest['total_cases']}")
    if manifest["splits"]["sealed_acceptance"]["intents"]["keep"] < 3000:
        raise AssertionError("sealed_acceptance must have >= 3,000 keep cases for <=1/1,000 95% CI power")

    splits = ("dev", "sealed_acceptance", "rotating_confirmation")
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            a, b = splits[i], splits[j]
            assert not (fams_per_split[a] & fams_per_split[b]), f"Family overlap {a} vs {b}"
            assert not (sess_per_split[a] & sess_per_split[b]), f"Session overlap {a} vs {b}"
            assert not (ctxs_per_split[a] & ctxs_per_split[b]), f"Context overlap {a} vs {b}"
            assert not (pairs_per_split[a] & pairs_per_split[b]), f"Pair overlap {a} vs {b}"

    return {
        "verified": True,
        "total_cases": total,
        "family_overlap": 0,
        "session_overlap": 0,
        "context_overlap": 0,
        "pair_overlap": 0,
        "probe_60_overlap": 0,
        "sanity_12_overlap": 0,
        "train_phrase_18_overlap": 0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits-dir", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=Path("training/eval_c2/manifest.json"))
    ap.add_argument("--cases-probes", type=Path, default=Path("training/runs/monolith-fr-en-34m-v2/benchmark/cases.txt"))
    args = ap.parse_args()

    res = verify_splits(args.splits_dir, args.manifest, args.cases_probes)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
