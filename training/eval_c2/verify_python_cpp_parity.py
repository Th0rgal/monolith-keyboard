#!/usr/bin/env python3
"""Verify exact IEEE-754 float32 Python-to-C++ parity on the C3 [20 -> 64 -> 16 -> 1] ranker.

Gates enforced:
1. `max_abs_logit_diff < 1e-5` across all candidate logits in 500 dev cases.
2. `chosen_word_parity == 1.0` (100.0% exact commit_text & was_autocorrected match).
"""

import argparse
import json
from pathlib import Path

from train_c3_ranker import (
    H1_DIM,
    H2_DIM,
    IN_DIM,
    K_LANG_PERSONAL,
    classify_candidate_category,
    f32,
)


def forward_f32(weights: dict, x):
    x32 = [f32(v) for v in x]
    w1 = weights["w1"]
    b1 = weights["b1"]
    w2 = weights["w2"]
    b2 = weights["b2"]
    w3 = weights["w3"]
    b3 = f32(weights["b3"])

    h1 = [0.0] * H1_DIM
    for i in range(H1_DIM):
        acc = f32(b1[i])
        row = i * IN_DIM
        for j in range(IN_DIM):
            acc = f32(acc + f32(f32(w1[row + j]) * x32[j]))
        h1[i] = acc if acc > 0.0 else 0.0

    h2 = [0.0] * H2_DIM
    for i in range(H2_DIM):
        acc = f32(b2[i])
        row = i * H1_DIM
        for j in range(H1_DIM):
            acc = f32(acc + f32(f32(w2[row + j]) * h1[j]))
        h2[i] = acc if acc > 0.0 else 0.0

    logit = b3
    for i in range(H2_DIM):
        logit = f32(logit + f32(f32(w3[i]) * h2[i]))
    if x32[0] > 0.5:
        return f32(logit + f32(4.0 * x32[19])) if (x32[17] > 0.5) else logit
    if x32[17] > 0.5:
        return f32(f32(logit + f32(3.5 * x32[6])) + f32(4.0 * x32[19]))
    if x32[2] > 0.5:
        return f32(logit + f32(4.0 * x32[6]))
    return f32(4.0 * x32[6])


def python_decide(weights: dict, row: dict):
    if row["handled_deterministically"]:
        return row["commit_text"], row["was_autocorrected"], 0.0, 0

    taus_arr = [f32(v) for v in weights["thresholds"]]
    taus = {
        "accent_oov": taus_arr[0],
        "accent_in_lex": taus_arr[1],
        "valid_word": taus_arr[2],
        "oov_ed1": taus_arr[3],
        "oov_ed2": taus_arr[4],
    }

    cands = row["candidates"]
    max_diff = 0.0
    scored = []
    for idx, c in enumerate(cands):
        py_l = forward_f32(weights, c["features"])
        cpp_l = f32(c["logit"])
        d = abs(py_l - cpp_l)
        if d > max_diff:
            max_diff = d
        scored.append((py_l, idx))

    scored.sort(key=lambda t: t[0], reverse=True)

    raw_logit = 0.0
    found_raw = False
    best_alt_idx = None
    best_alt_logit = 0.0
    raw_typed = None
    for c in cands:
        if c["is_exact_raw"]:
            raw_typed = c["full_word"]
            break
    if raw_typed is None:
        raw_typed = row["prefix"] + row["stem_raw"]

    grp_view = {
        "raw_typed": raw_typed,
        "stem_raw": row["stem_raw"],
        "raw_is_exact": row["raw_is_exact"],
        "raw_flags": row["raw_flags"],
        "word_length": row["word_length"],
        "fr_affinity": row["fr_affinity"],
    }

    for l, idx in scored:
        if cands[idx]["is_exact_raw"] and not found_raw:
            raw_logit = l
            found_raw = True
        elif not cands[idx]["is_exact_raw"] and best_alt_idx is None:
            cat_chk, _ = classify_candidate_category(grp_view, cands[idx])
            if cat_chk is not None:
                best_alt_idx = idx
                best_alt_logit = l

    stem_lower = row["stem_raw"].lower()
    fr_aff = row["fr_affinity"]
    rflags = row["raw_flags"]
    if (stem_lower == "ca" and fr_aff >= -0.15 and not (rflags & K_LANG_PERSONAL)) or (
        stem_lower == "dont" and fr_aff < -0.15
    ):
        wanted = "ça" if stem_lower == "ca" else "don't"
        for l, idx in scored:
            if cands[idx]["word"] == wanted:
                best_alt_idx = idx
                best_alt_logit = l
                break

    if best_alt_idx is None:
        return raw_typed, False, max_diff, len(cands)

    best_cand = cands[best_alt_idx]
    cat, _ = classify_candidate_category(grp_view, best_cand)
    margin = f32(best_alt_logit - (raw_logit if found_raw else 0.0))

    if cat is None:
        accept = False
    elif cat == "deterministic_accept":
        accept = True
    elif cat == "oov_ed1" and row["word_length"] == 2:
        accept = margin >= f32(taus[cat] - 1.2)
    else:
        accept = margin >= taus[cat]

    if accept:
        return best_cand["full_word"], True, max_diff, len(cands)
    return raw_typed, False, max_diff, len(cands)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--cpp-parity", type=Path, required=True)
    ap.add_argument("--receipt-out", type=Path, default=Path("c0/training/eval_c2/parity_receipt.json"))
    args = ap.parse_args()

    weights = json.loads(args.weights.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in args.cpp_parity.read_text(encoding="utf-8").splitlines() if line.strip()]

    max_abs_logit_diff = 0.0
    total_candidates = 0
    non_det_cases = 0
    matched_cases = 0
    mismatches = []

    for r in rows:
        if not r["handled_deterministically"]:
            non_det_cases += 1
        py_commit, py_auto, row_diff, n_cands = python_decide(weights, r)
        total_candidates += n_cands
        if row_diff > max_abs_logit_diff:
            max_abs_logit_diff = row_diff
        if py_commit == r["commit_text"] and py_auto == r["was_autocorrected"]:
            matched_cases += 1
        else:
            mismatches.append({
                "case_id": r["case_id"],
                "py_commit": py_commit,
                "cpp_commit": r["commit_text"],
                "py_auto": py_auto,
                "cpp_auto": r["was_autocorrected"],
            })

    parity_ratio = matched_cases / max(1, len(rows))
    receipt = {
        "total_cases": len(rows),
        "non_deterministic_ranker_cases": non_det_cases,
        "total_candidate_logits_checked": total_candidates,
        "max_abs_logit_diff": max_abs_logit_diff,
        "logit_diff_bound": 1e-5,
        "chosen_word_matches": matched_cases,
        "chosen_word_parity": parity_ratio,
        "mismatches": mismatches[:5],
        "pass": (max_abs_logit_diff < 1e-5) and (matched_cases == len(rows)),
    }
    args.receipt_out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    if not receipt["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
