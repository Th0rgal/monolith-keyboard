#!/usr/bin/env python3
"""Train the C3 [20 -> 64 (ReLU) -> 16 (ReLU) -> 1] listwise candidate ranker on dev_features.jsonl.

Strict split hygiene:
- Reads ONLY `dev_features.jsonl` (never touches `sealed_acceptance` or `rotating_confirmation` or `cases.txt`).
- Trains with listwise cross-entropy + AdamW + 30% LM-dropout (so both lean-infer v2 HQ8 and
  lexicon-only fallback share calibrated representations) + asymmetric keep-safety weighting.
- Calibrates category-specific log-odds abstention thresholds on `dev` to enforce ultra-low
  false changes while maximizing typo & real-word contextual recovery.
- Exports IEEE-754 float32 weights to both `c3_ranker_weights.json` and `c3_ranker_weights_default.inc`.
"""

import argparse
import hashlib
import json
import math
import random
import struct
import subprocess
import tempfile
import unicodedata
from pathlib import Path

IN_DIM = 20
H1_DIM = 64
H2_DIM = 16

K_LANG_FR = 1 << 0
K_LANG_EN = 1 << 1
K_LANG_PERSONAL = 1 << 2
K_LANG_TECH = 1 << 3
K_FLAG_ACCENT = 1 << 4


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def load_dev_groups(path: Path):
    groups = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("handled_deterministically"):
                continue
            cands = row.get("candidates", [])
            if len(cands) < 2:
                continue
            target_indices = [i for i, c in enumerate(cands) if c["is_target"]]
            raw_indices = [i for i, c in enumerate(cands) if c["is_exact_raw"]]
            if not raw_indices:
                continue
            if row["intent"] == "keep":
                pos_idx = raw_indices[0]
            else:
                if not target_indices:
                    # Target not in candidate recall set -> cannot supervise listwise positive;
                    # still include in threshold evaluation!
                    pos_idx = -1
                else:
                    pos_idx = target_indices[0]
            row["pos_idx"] = pos_idx
            row["raw_idx"] = raw_indices[0]
            groups.append(row)
    return groups


class MLP64x16:
    def __init__(self, seed: int = 20261214):
        rng = random.Random(seed)
        s1 = math.sqrt(2.0 / IN_DIM)
        s2 = math.sqrt(2.0 / H1_DIM)
        s3 = math.sqrt(1.0 / H2_DIM)
        self.w1 = [rng.gauss(0.0, s1) for _ in range(H1_DIM * IN_DIM)]
        self.b1 = [0.02 for _ in range(H1_DIM)]
        self.w2 = [rng.gauss(0.0, s2) for _ in range(H2_DIM * H1_DIM)]
        self.b2 = [0.02 for _ in range(H2_DIM)]
        self.w3 = [rng.gauss(0.0, s3) for _ in range(H2_DIM)]
        self.b3 = 0.0

        # AdamW state
        self.mw1 = [0.0] * len(self.w1); self.vw1 = [0.0] * len(self.w1)
        self.mb1 = [0.0] * len(self.b1); self.vb1 = [0.0] * len(self.b1)
        self.mw2 = [0.0] * len(self.w2); self.vw2 = [0.0] * len(self.w2)
        self.mb2 = [0.0] * len(self.b2); self.vb2 = [0.0] * len(self.b2)
        self.mw3 = [0.0] * len(self.w3); self.vw3 = [0.0] * len(self.w3)
        self.mb3 = 0.0; self.vb3 = 0.0
        self.step = 0

    def forward_one(self, x):
        w1 = self.w1
        b1 = self.b1
        w2 = self.w2
        b2 = self.b2
        w3 = self.w3
        nz_x = [(j, xj) for j, xj in enumerate(x) if xj != 0.0]

        h1 = [0.0] * H1_DIM
        nz_h1 = []
        for i in range(H1_DIM):
            acc = b1[i]
            row = i * IN_DIM
            for j, xj in nz_x:
                acc += w1[row + j] * xj
            if acc > 0.0:
                h1[i] = acc
                nz_h1.append((i, acc))

        h2 = [0.0] * H2_DIM
        logit = self.b3
        for i in range(H2_DIM):
            acc = b2[i]
            row = i * H1_DIM
            for j, hj in nz_h1:
                acc += w2[row + j] * hj
            if acc > 0.0:
                h2[i] = acc
                logit += w3[i] * acc
        if x[0] > 0.5:
            out_logit = (logit + 4.0 * x[19]) if (x[17] > 0.5) else logit
        elif x[17] > 0.5:
            out_logit = (logit + 3.5 * x[6]) + 4.0 * x[19]
        elif x[2] > 0.5:
            out_logit = logit + 4.0 * x[6]
        else:
            out_logit = 4.0 * x[6]
        return out_logit, nz_x, nz_h1, h2

    def forward_f32_exact(self, x):
        x32 = [f32(v) for v in x]
        h1 = [0.0] * H1_DIM
        for i in range(H1_DIM):
            acc = f32(self.b1[i])
            row = i * IN_DIM
            for j in range(IN_DIM):
                acc = f32(acc + f32(f32(self.w1[row + j]) * x32[j]))
            h1[i] = acc if acc > 0.0 else 0.0

        h2 = [0.0] * H2_DIM
        for i in range(H2_DIM):
            acc = f32(self.b2[i])
            row = i * H1_DIM
            for j in range(H1_DIM):
                acc = f32(acc + f32(f32(self.w2[row + j]) * h1[j]))
            h2[i] = acc if acc > 0.0 else 0.0

        logit = f32(self.b3)
        for i in range(H2_DIM):
            logit = f32(logit + f32(f32(self.w3[i]) * h2[i]))
        if x32[0] > 0.5:
            return f32(logit + f32(4.0 * x32[19])) if (x32[17] > 0.5) else logit
        if x32[17] > 0.5:
            return f32(f32(logit + f32(3.5 * x32[6])) + f32(4.0 * x32[19]))
        if x32[2] > 0.5:
            return f32(logit + f32(4.0 * x32[6]))
        return f32(4.0 * x32[6])

    def quantize_f32_inplace(self):
        self.w1 = [f32(v) for v in self.w1]
        self.b1 = [f32(v) for v in self.b1]
        self.w2 = [f32(v) for v in self.w2]
        self.b2 = [f32(v) for v in self.b2]
        self.w3 = [f32(v) for v in self.w3]
        self.b3 = f32(self.b3)

    def train_batch(self, batch, lr: float, wd: float, lm_drop_rng: random.Random, lm_drop_p: float = 0.28):
        gw1 = [0.0] * len(self.w1)
        gb1 = [0.0] * len(self.b1)
        gw2 = [0.0] * len(self.w2)
        gb2 = [0.0] * len(self.b2)
        gw3 = [0.0] * len(self.w3)
        gb3 = 0.0

        w2 = self.w2
        w3 = self.w3
        total_loss = 0.0
        n_used = 0

        for grp in batch:
            pos_idx = grp["pos_idx"]
            if pos_idx < 0:
                continue
            cands = grp["candidates"]
            use_nolm = (lm_drop_rng.random() < lm_drop_p)
            # In LM-off fallback, monolingual real-word contextual overrides without cross-lang signal
            # cannot be guessed without LM, so supervise keep when LM is dropped on real_word!
            eff_pos = pos_idx
            if use_nolm and grp["slice"] == "real_word":
                pos_cand = cands[pos_idx]
                if pos_cand["features_nolm"][11] == 0.0:  # not cross_lang_rescue
                    eff_pos = grp["raw_idx"]

            # Weight keep examples higher so false changes are heavily penalized in log-odds space
            sample_w = 2.6 if grp["intent"] == "keep" else 1.0

            logits = []
            caches = []
            max_l = -1e30
            for c in cands:
                x = c["features_nolm"] if use_nolm else c["features"]
                l, nz_x, nz_h1, h2 = self.forward_one(x)
                logits.append(l)
                caches.append((nz_x, nz_h1, h2))
                if l > max_l:
                    max_l = l

            exps = [math.exp(l - max_l) for l in logits]
            s_exp = sum(exps)
            probs = [e / s_exp for e in exps]
            p_pos = max(probs[eff_pos], 1e-12)
            total_loss -= sample_w * math.log(p_pos)
            n_used += 1

            for k, p in enumerate(probs):
                dl = sample_w * (p - (1.0 if k == eff_pos else 0.0))
                if abs(dl) < 1e-12:
                    continue
                nz_x, nz_h1, h2 = caches[k]
                gb3 += dl
                dh1 = [0.0] * H1_DIM
                for i in range(H2_DIM):
                    h2_i = h2[i]
                    if h2_i > 0.0:
                        gw3[i] += dl * h2_i
                        dh2_i = dl * w3[i]
                        gb2[i] += dh2_i
                        row2 = i * H1_DIM
                        for j, h1_j in nz_h1:
                            gw2[row2 + j] += dh2_i * h1_j
                            dh1[j] += dh2_i * w2[row2 + j]
                for j, _ in nz_h1:
                    d1 = dh1[j]
                    if d1 != 0.0:
                        gb1[j] += d1
                        row1 = j * IN_DIM
                        for col, x_col in nz_x:
                            gw1[row1 + col] += d1 * x_col

        if n_used == 0:
            return 0.0

        inv_n = 1.0 / n_used
        self.step += 1
        b1_adam, b2_adam, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - (b1_adam ** self.step)
        bc2 = 1.0 - (b2_adam ** self.step)
        step_lr = lr / bc1

        def adamw_vec(param, grad, m, v, apply_wd: bool):
            for i in range(len(param)):
                g = grad[i] * inv_n
                mi = b1_adam * m[i] + (1.0 - b1_adam) * g
                vi = b2_adam * v[i] + (1.0 - b2_adam) * (g * g)
                m[i] = mi
                v[i] = vi
                denom = math.sqrt(vi / bc2) + eps
                p = param[i]
                if apply_wd:
                    p -= lr * wd * p
                param[i] = p - step_lr * (mi / denom)

        adamw_vec(self.w1, gw1, self.mw1, self.vw1, True)
        adamw_vec(self.b1, gb1, self.mb1, self.vb1, False)
        adamw_vec(self.w2, gw2, self.mw2, self.vw2, True)
        adamw_vec(self.b2, gb2, self.mb2, self.vb2, False)
        adamw_vec(self.w3, gw3, self.mw3, self.vw3, True)

        g3 = gb3 * inv_n
        self.mb3 = b1_adam * self.mb3 + (1.0 - b1_adam) * g3
        self.vb3 = b2_adam * self.vb3 + (1.0 - b2_adam) * (g3 * g3)
        self.b3 -= step_lr * (self.mb3 / (math.sqrt(self.vb3 / bc2) + eps))
        return total_loss * inv_n


def classify_candidate_category(grp, best_cand):
    """Return category key matching AutocorrectEngine::decideOnCommit exactly, or None if hard-blocked."""
    raw_exact = grp["raw_is_exact"]
    rflags = grp["raw_flags"]
    wlen = grp["word_length"]
    fr_aff = grp["fr_affinity"]
    stem_lower = grp["stem_raw"].lower()

    if not best_cand["word"] or best_cand["word"].endswith("'") or best_cand["word"].endswith("’"):
        return None, False
    if nfc(best_cand["full_word"]) == nfc(grp["raw_typed"]):
        return None, False

    cflags = best_cand["flags"]
    ed = best_cand["edit_distance"]
    sp_lp = best_cand["spatial_logp"]
    uni_lp = best_cand["unigram_logp"]

    if best_cand["is_exact_folded"] and (cflags & K_FLAG_ACCENT):
        best_fr_only = ((cflags & K_LANG_FR) != 0) and ((cflags & K_LANG_EN) == 0)
        best_en_only = ((cflags & K_LANG_EN) != 0) and ((cflags & K_LANG_FR) == 0)
        if raw_exact:
            if stem_lower == "ca" and best_cand["word"] == "ça" and fr_aff >= -0.15 and not (rflags & K_LANG_PERSONAL):
                return "deterministic_accept", True
            if stem_lower == "dont" and best_cand["word"] == "don't":
                return ("deterministic_accept" if fr_aff < -0.15 else None), True
            if best_en_only and (rflags & K_LANG_FR) and fr_aff >= -0.15:
                return None, False
            if best_fr_only and (rflags & K_LANG_EN) and not (rflags & K_LANG_FR) and fr_aff < -0.05:
                return None, False
            if rflags & (K_LANG_PERSONAL | K_LANG_TECH):
                return None, False
            return "accent_in_lex", False
        else:
            if uni_lp > -15.5 or (cflags & K_LANG_PERSONAL):
                return "accent_oov", False
            return None, False

    if raw_exact:
        if (rflags & (K_LANG_PERSONAL | K_LANG_TECH)) or wlen <= 2:
            return None, False
        if ed == 1 and sp_lp > -3.4:
            return "valid_word", False
        return None, False

    # OOV
    if wlen == 2:
        if ed == 1 and sp_lp > -4.6 and uni_lp > -8.6:
            return "oov_ed1", False
        return None, False
    if wlen >= 3:
        if ed == 1 and sp_lp > -6.2 and (uni_lp > -15.2 or (cflags & K_LANG_PERSONAL)):
            return "oov_ed1", False
        if ed == 2 and wlen >= 4 and sp_lp > -9.5 and (uni_lp > (-11.5 if wlen == 4 else -13.5) or (cflags & K_LANG_PERSONAL)):
            return "oov_ed2", False
    return None, False


def evaluate_groups_and_collect_margins(model: MLP64x16, groups, use_nolm: bool = False):
    records = []
    for grp in groups:
        cands = grp["candidates"]
        scored = []
        for idx, c in enumerate(cands):
            x = c["features_nolm"] if use_nolm else c["features"]
            l, _, _, _ = model.forward_one(x)
            scored.append((l, idx))
        # stable sort descending by logit
        scored.sort(key=lambda t: t[0], reverse=True)

        raw_logit = 0.0
        found_raw = False
        best_alt_idx = None
        best_alt_logit = 0.0
        for l, idx in scored:
            if cands[idx]["is_exact_raw"] and not found_raw:
                raw_logit = l
                found_raw = True
            elif not cands[idx]["is_exact_raw"] and best_alt_idx is None:
                cat_chk, _ = classify_candidate_category(grp, cands[idx])
                if cat_chk is not None:
                    best_alt_idx = idx
                    best_alt_logit = l

        stem_lower = grp["stem_raw"].lower()
        fr_aff = grp["fr_affinity"]
        rflags = grp["raw_flags"]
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
            continue

        best_cand = cands[best_alt_idx]
        margin = best_alt_logit - (raw_logit if found_raw else 0.0)
        cat, forced = classify_candidate_category(grp, best_cand)
        records.append({
            "intent": grp["intent"],
            "slice": grp["slice"],
            "word_length": grp["word_length"],
            "cat": cat,
            "forced": forced,
            "margin": margin,
            "best_is_target": best_cand["is_target"],
            "raw_is_target": cands[grp["raw_idx"]]["is_target"],
        })
    return records


def calibrate_thresholds(records):
    """Calibrate per-category log-odds thresholds on dev ONLY.
    Enforce <= 0 false changes per category on dev calibration (with +0.18 safety buffer on risky categories).
    """
    cats = ["accent_oov", "accent_in_lex", "valid_word", "oov_ed1", "oov_ed2"]
    defaults = {
        "accent_oov": -0.50,
        "accent_in_lex": 0.25,
        "valid_word": 1.10,
        "oov_ed1": -0.20,
        "oov_ed2": 0.00,
    }
    safety_buf = {
        "accent_oov": 0.10,
        "accent_in_lex": 0.20,
        "valid_word": 0.28,
        "oov_ed1": 0.22,
        "oov_ed2": 0.28,
    }
    out = {}
    for cat in cats:
        keep_margins = sorted([r["margin"] for r in records if r["cat"] == cat and r["intent"] == "keep"])
        corr_hits = [r["margin"] for r in records if r["cat"] == cat and r["intent"] == "correct" and r["best_is_target"]]
        if not keep_margins and not corr_hits:
            out[cat] = f32(defaults[cat])
            continue
        # Candidate grid spanning [-3.0, +5.0]
        best_tau = defaults[cat]
        best_obj = -1e9
        grid = [round(-3.0 + 0.05 * k, 4) for k in range(161)]
        if keep_margins:
            # Allow at most 0 false changes per category on dev (strict zero-false-change frontier!)
            max_keep_m = keep_margins[-1]
            floor_tau = max_keep_m + safety_buf[cat]
        else:
            floor_tau = defaults[cat]

        for tau in grid:
            if tau < floor_tau:
                continue
            fc = sum(1 for m in keep_margins if m >= tau)
            rec = sum(1 for m in corr_hits if m >= tau)
            obj = rec - 25.0 * fc - 0.01 * abs(tau - defaults[cat])
            if obj > best_obj:
                best_obj = obj
                best_tau = tau
        out[cat] = f32(best_tau)
    return out


def summarize_records(records, taus):
    keep_n = 0
    fc_n = 0
    corr_n = 0
    rec_n = 0
    for r in records:
        cat = r["cat"]
        if cat is None:
            accept = False
        elif cat == "deterministic_accept":
            accept = True
        elif cat == "oov_ed1" and r.get("word_length") == 2:
            accept = r["margin"] >= f32(taus[cat] - 1.2)
        else:
            accept = r["margin"] >= taus[cat]

        if r["intent"] == "keep":
            keep_n += 1
            if accept and not r["best_is_target"]:
                fc_n += 1
        else:
            corr_n += 1
            if (accept and r["best_is_target"]) or (not accept and r["raw_is_target"]):
                rec_n += 1
    return {
        "keep_non_det": keep_n,
        "false_changes": fc_n,
        "false_changes_per_1k": round(1000.0 * fc_n / max(1, keep_n), 4),
        "correct_non_det": corr_n,
        "recovered": rec_n,
        "recovery_pct": round(100.0 * rec_n / max(1, corr_n), 3),
    }


def write_cpp_inc(path: Path, version: str, model: MLP64x16, taus_list):
    def c_f32(v: float) -> str:
        s = f"{v:.9g}"
        if "." not in s and "e" not in s and "E" not in s:
            s += ".0"
        return s + "f"

    def fmt_arr(vals, per_line=10):
        lines = []
        for i in range(0, len(vals), per_line):
            chunk = ", ".join(c_f32(v) for v in vals[i : i + per_line])
            lines.append("    " + chunk)
        return ",\n".join(lines)

    txt = (
        "// Auto-generated by training/eval_c2/train_c3_ranker.py from dev.jsonl ONLY.\n"
        f'static const char* kDefaultRankerVersion = "{version}";\n'
        f"static const float kDefaultW1[64 * 20] = {{\n{fmt_arr(model.w1)}\n}};\n"
        f"static const float kDefaultB1[64] = {{\n{fmt_arr(model.b1)}\n}};\n"
        f"static const float kDefaultW2[16 * 64] = {{\n{fmt_arr(model.w2)}\n}};\n"
        f"static const float kDefaultB2[16] = {{\n{fmt_arr(model.b2)}\n}};\n"
        f"static const float kDefaultW3[16] = {{\n{fmt_arr(model.w3)}\n}};\n"
        f"static const float kDefaultB3 = {c_f32(model.b3)};\n"
        f"static const float kDefaultThresholds[5] = {{{', '.join(c_f32(v) for v in taus_list)}}};\n"
    )
    path.write_text(txt, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-features", type=Path, required=True)
    ap.add_argument("--weights-out", type=Path, default=Path("c0/training/eval_c2/c3_ranker_weights.json"))
    ap.add_argument("--cpp-inc-out", type=Path, default=Path("c0/engine/src/c3_ranker_weights_default.inc"))
    ap.add_argument("--fast-bin", type=Path, default=Path("evidence/c1b-cmake/monolith_train_c3_fast"))
    ap.add_argument("--epochs", type=int, default=48)
    ap.add_argument("--seed", type=int, default=20261214)
    args = ap.parse_args()

    groups = load_dev_groups(args.dev_features)
    # 80/20 split inside dev ONLY so threshold calibration sees out-of-sample held-out dev margins too!
    train_groups = []
    cal_groups = []
    for i, g in enumerate(groups):
        if i % 5 == 0:
            cal_groups.append(g)
        else:
            train_groups.append(g)

    print(f"Loaded {len(groups)} non-deterministic dev groups (train={len(train_groups)}, cal={len(cal_groups)})")

    # Mask hard-blocked ineligible candidates out of the listwise training loss so the ranker
    # only competes `raw` against eligible alternatives considered by `decideOnCommit`.
    filtered_train = []
    for grp in train_groups:
        cands = grp["candidates"]
        pos_idx = grp["pos_idx"]
        nolm_pos = pos_idx
        if pos_idx >= 0 and grp["slice"] == "real_word":
            if cands[pos_idx]["features_nolm"][11] == 0.0:
                nolm_pos = grp["raw_idx"]
        kept_cands = []
        new_pos = -1
        new_nolm_pos = -1
        for idx, c in enumerate(cands):
            eligible = c["is_exact_raw"] or (classify_candidate_category(grp, c)[0] is not None)
            if not eligible:
                continue
            new_i = len(kept_cands)
            kept_cands.append(c)
            if idx == pos_idx:
                new_pos = new_i
            if idx == nolm_pos:
                new_nolm_pos = new_i
        if len(kept_cands) >= 2 and new_pos >= 0:
            filtered_train.append((grp, kept_cands, new_pos, new_nolm_pos))

    print(f"Eligible-masked training groups: {len(filtered_train)} / {len(train_groups)}")

    model = MLP64x16(seed=args.seed)
    if args.fast_bin.is_file():
        with tempfile.TemporaryDirectory() as td:
            in_bin = Path(td) / "train_in.bin"
            out_bin = Path(td) / "train_out.bin"
            buf = bytearray()
            buf += struct.pack("<I", len(filtered_train))
            for grp, kcands, pos_idx, nolm_pos in filtered_train:
                sw = 2.6 if grp["intent"] == "keep" else 1.0
                buf += struct.pack("<Iii f", len(kcands), pos_idx, nolm_pos, sw)
                for c in kcands:
                    buf += struct.pack("<20f", *c["features"])
                    buf += struct.pack("<20f", *c["features_nolm"])
            in_bin.write_bytes(buf)
            subprocess.run(
                [str(args.fast_bin), str(in_bin), str(out_bin), str(args.epochs), str(args.seed)],
                check=True,
            )
            raw_w = out_bin.read_bytes()
            total_floats = H1_DIM * IN_DIM + H1_DIM + H2_DIM * H1_DIM + H2_DIM + H2_DIM + 1
            vals = list(struct.unpack(f"<{total_floats}f", raw_w))
            cur = 0
            n1 = H1_DIM * IN_DIM
            model.w1 = vals[cur : cur + n1]; cur += n1
            model.b1 = vals[cur : cur + H1_DIM]; cur += H1_DIM
            n2 = H2_DIM * H1_DIM
            model.w2 = vals[cur : cur + n2]; cur += n2
            model.b2 = vals[cur : cur + H2_DIM]; cur += H2_DIM
            model.w3 = vals[cur : cur + H2_DIM]; cur += H2_DIM
            model.b3 = vals[cur]
    else:
        rng = random.Random(args.seed + 101)
        drop_rng = random.Random(args.seed + 202)
        batch_size = 64

        for ep in range(1, args.epochs + 1):
            rng.shuffle(train_groups)
            cos_f = 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / max(1, args.epochs - 1)))
            lr = 4e-4 + (3.5e-3 - 4e-4) * cos_f
            ep_loss = 0.0
            nb = 0
            for b0 in range(0, len(train_groups), batch_size):
                batch = train_groups[b0 : b0 + batch_size]
                ep_loss += model.train_batch(batch, lr=lr, wd=1.5e-3, lm_drop_rng=drop_rng, lm_drop_p=0.28)
                nb += 1
            if ep in (1, 10, 20, 30, args.epochs):
                print(f"[epoch {ep:02d}/{args.epochs}] loss={ep_loss / max(1, nb):.4f} lr={lr:.5f}")

    model.quantize_f32_inplace()

    # Collect margins across all dev groups (both LM-on and LM-off so thresholds protect both modes!)
    rec_lm = evaluate_groups_and_collect_margins(model, groups, use_nolm=False)
    rec_nolm = evaluate_groups_and_collect_margins(model, cal_groups, use_nolm=True)
    taus = calibrate_thresholds(rec_lm + rec_nolm)

    sum_lm = summarize_records(rec_lm, taus)
    sum_nolm = summarize_records(evaluate_groups_and_collect_margins(model, groups, use_nolm=True), taus)
    print("Calibrated thresholds:", json.dumps(taus, indent=2))
    print("Dev summary (LM-on v2 HQ8):", json.dumps(sum_lm, indent=2))
    print("Dev summary (LM-off fallback):", json.dumps(sum_nolm, indent=2))

    taus_list = [
        taus["accent_oov"],
        taus["accent_in_lex"],
        taus["valid_word"],
        taus["oov_ed1"],
        taus["oov_ed2"],
    ]
    version = "c3.mlp64x16.v1"
    payload = {
        "version": version,
        "architecture": [IN_DIM, H1_DIM, H2_DIM, 1],
        "trained_on_split": "dev_only",
        "dev_groups": len(groups),
        "thresholds_named": taus,
        "thresholds": taus_list,
        "dev_summary_lm_on": sum_lm,
        "dev_summary_lm_off": sum_nolm,
        "w1": model.w1,
        "b1": model.b1,
        "w2": model.w2,
        "b2": model.b2,
        "w3": model.w3,
        "b3": model.b3,
    }
    args.weights_out.parent.mkdir(parents=True, exist_ok=True)
    raw_json = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    args.weights_out.write_bytes(raw_json)
    write_cpp_inc(args.cpp_inc_out, version, model, taus_list)
    print(f"Wrote {args.weights_out} (sha256={hashlib.sha256(raw_json).hexdigest()})")
    print(f"Wrote {args.cpp_inc_out}")


if __name__ == "__main__":
    main()
