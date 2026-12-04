#!/usr/bin/env python3
"""
Analyze Thomas's exported private Monolith Keyboard telemetry (`touch_events.jsonl` and
`correction_events.jsonl`), fit personalized per-display 2D Gaussian hitboxes
(`spatial_cal_d0.json`, `spatial_cal_d1.json`), extract OOV words to protect, and generate
a clean JSONL preference dataset for Colab LoRA/fine-tuning.
"""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

ROW0 = "qwertyuiop"
ROW1 = "asdfghjkl"
ROW2 = "zxcvbnm"

KEY_CENTERS: Dict[str, Tuple[float, float]] = {}
for i, ch in enumerate(ROW0):
    KEY_CENTERS[ch] = ((i + 0.5) / 10.0, 1.0 / 6.0)
for i, ch in enumerate(ROW1):
    KEY_CENTERS[ch] = ((i + 0.5) / 10.0, 3.0 / 6.0)
for i, ch in enumerate(ROW2):
    KEY_CENTERS[ch] = ((i + 2.0) / 10.0, 5.0 / 6.0)


def fit_display_gaussians(touches_path: Path, display_id: int) -> Dict[str, List[float]]:
    samples: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    if touches_path.exists():
        for line in touches_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ev = json.loads(line)
            if ev.get("display_id", 0) != display_id:
                continue
            ch = str(ev.get("committed_char", "")).lower()
            if ch not in KEY_CENTERS:
                continue
            cx, cy = KEY_CENTERS[ch]
            ox = float(ev["norm_x"]) - cx
            oy = float(ev["norm_y"]) - cy
            # Reject gross outliers (> 0.9 key width)
            if abs(ox) <= 0.09 and abs(oy) <= 0.25:
                samples[ch].append((ox, oy))

    cal: Dict[str, List[float]] = {}
    for ch in sorted(KEY_CENTERS.keys()):
        pts = samples.get(ch, [])
        if len(pts) < 8:
            cal[ch] = [0.0, 0.0, 0.052, 0.150, 0.0]
            continue
        n = len(pts)
        # Shrinkage toward default prior so small sample counts stay stable
        prior_w = 8.0
        mx = sum(p[0] for p in pts) / (n + prior_w)
        my = sum(p[1] for p in pts) / (n + prior_w)
        vx = (sum((p[0] - mx) ** 2 for p in pts) + prior_w * (0.052 ** 2)) / (n + prior_w)
        vy = (sum((p[1] - my) ** 2 for p in pts) + prior_w * (0.150 ** 2)) / (n + prior_w)
        cov = sum((p[0] - mx) * (p[1] - my) for p in pts) / (n + prior_w)
        sx = max(0.048, min(0.085, math.sqrt(vx)))
        sy = max(0.135, min(0.220, math.sqrt(vy)))
        rho = max(-0.65, min(0.65, cov / (sx * sy)))
        cal[ch] = [round(mx, 5), round(my, 5), round(sx, 5), round(sy, 5), round(rho, 4)]
    return cal


def analyze_corrections(corr_path: Path, out_dir: Path):
    if not corr_path.exists():
        print("[calibrate] No correction_events.jsonl found yet.")
        return
    outcomes = Counter()
    reverted_pairs = Counter()
    accepted_pairs = Counter()
    finetune_lines = []

    for line in corr_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        oc = ev.get("outcome", "unknown")
        outcomes[oc] += 1
        raw = ev.get("raw_typed", "")
        prop = ev.get("proposed", "")
        final = ev.get("final_word", "")
        ctx = ev.get("context_prev", "")
        if oc in ("reverted_backspace", "tap_raw"):
            reverted_pairs[(raw, prop)] += 1
        elif oc in ("accepted", "tap_suggestion"):
            accepted_pairs[(raw, final)] += 1
        if ctx and final:
            finetune_lines.append({"text": f"{ctx}{final}", "outcome": oc, "raw": raw, "final": final})

    total_auto = outcomes["accepted"] + outcomes["reverted_backspace"] + outcomes["tap_raw"]
    revert_rate = (outcomes["reverted_backspace"] + outcomes["tap_raw"]) / max(1, total_auto)

    print("=== Monolith Personal Typing Report ===")
    print(f"Outcomes: {dict(outcomes)}")
    print(f"Autocorrect revert rate: {revert_rate * 100:.1f}% (target < 5%)")
    if reverted_pairs:
        print("Top reverted over-corrections (candidates to protect / tune):")
        for (raw, prop), cnt in reverted_pairs.most_common(15):
            print(f"  {cnt:3d}x  {raw}  !->  {prop}")
    if accepted_pairs:
        print("Top helpful corrections:")
        for (raw, final), cnt in accepted_pairs.most_common(15):
            print(f"  {cnt:3d}x  {raw}  -->  {final}")

    ft_path = out_dir / "personal_finetune.jsonl"
    with ft_path.open("w", encoding="utf-8") as f:
        for item in finetune_lines:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"[calibrate] Wrote {len(finetune_lines)} personal fine-tuning samples -> {ft_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", type=Path, required=True, help="Directory containing touch_events.jsonl & correction_events.jsonl")
    ap.add_argument("--out-dir", type=Path, default=Path("calibrated"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for d_id in (0, 1):
        cal = fit_display_gaussians(args.in_dir / "touch_events.jsonl", d_id)
        out_f = args.out_dir / f"spatial_cal_d{d_id}.json"
        out_f.write_text(json.dumps(cal, separators=(",", ":")), encoding="utf-8")
        print(f"[calibrate] Fitted Display #{d_id} 2D Gaussians -> {out_f}")

    analyze_corrections(args.in_dir / "correction_events.jsonl", args.out_dir)


if __name__ == "__main__":
    main()
