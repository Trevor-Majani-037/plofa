"""Read a rung-2 gate run: does arming the preference blend make individuals?

The gate (tools/ops/gate_brain_dir.py) plays the SAME brain set twice, w = 0
vs w = 0.10, and dumps a pass-level stream per seed.  This script turns it into
the four rows the plan pre-registered:

    difference rate   passes where the blend actually changed the receiver
                      (15-40 % of blend-eligible passes is the target; under
                      15 % w is too small to transfer, over 60 % the matrix
                      is being ignored)
    completion        passes_ok / passes, per arm (must not be worse)
    xG / goals        per arm (must not be lower)
    share             the largest player's share of his team's completed
                      passes (must stay under 24 % - the cap that is NOT
                      implemented, so this row is the cap's test)
    signature         split-half receiver-profile correlation, RAW and
                      ROLE-RESIDUAL (the metric rung 2 lives or dies on:
                      raw is already 0.67 by position alone; the baseline
                      residual median is 0.281)

Run:
    .venv\\Scripts\\python.exe tools/diag/_diag_rung2_gate.py
    .venv\\Scripts\\python.exe tools/diag/_diag_rung2_gate.py --gate-dir ... --arms blend0,blend10
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools", "diag"))

from _diag_signature_stability import N_BINS, _bin  # noqa: E402


def _profiles(rows, min_passes):
    """player -> [half0 profile, half1 profile] over the arm's seeds."""
    seeds = sorted(rows)
    cut = seeds[len(seeds) // 2 - 1] if len(seeds) > 1 else seeds[0]
    halves = defaultdict(lambda: [np.zeros(N_BINS), np.zeros(N_BINS)])
    positions = {}
    for seed in seeds:
        row = rows[seed]
        positions.update(row.get("positions") or {})
        for _team, passer, _recv, dx, ey, dist in row.get("passes") or []:
            halves[passer][0 if seed <= cut else 1][_bin(dx, ey, dist)] += 1.0
    out = {}
    for name, (h0, h1) in halves.items():
        if h0.sum() < min_passes or h1.sum() < min_passes:
            continue
        out[name] = (h0 / h0.sum(), h1 / h1.sum())
    return out, positions


def _stability(profiles, positions):
    raw, res = [], []
    pos_half = defaultdict(lambda: [np.zeros(N_BINS), np.zeros(N_BINS)])
    for name, (p0, p1) in profiles.items():
        pos_half[positions.get(name, "?")][0] += p0
        pos_half[positions.get(name, "?")][1] += p1
    for pos, (m0, m1) in pos_half.items():
        pos_half[pos] = [m0 / max(1e-12, m0.sum()), m1 / max(1e-12, m1.sum())]
    for name, (p0, p1) in profiles.items():
        if p0.std() > 1e-9 and p1.std() > 1e-9:
            raw.append(float(np.corrcoef(p0, p1)[0, 1]))
        m0, m1 = pos_half[positions.get(name, "?")]
        r0, r1 = p0 - m0, p1 - m1
        if r0.std() > 1e-9 and r1.std() > 1e-9:
            res.append(float(np.corrcoef(r0, r1)[0, 1]))
    return np.array(raw), np.array(res)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate-dir", default=os.path.join(
        ROOT, "brains_v9", "_gate_rung2_w010"))
    ap.add_argument("--arms", default="blend0,blend10")
    ap.add_argument("--min-passes", type=int, default=20)
    args = ap.parse_args()

    print(f"gate dir: {args.gate_dir}")
    for arm in args.arms.split(","):
        rows = {}
        for path in glob.glob(os.path.join(args.gate_dir, f"_{arm}_*.json")):
            with open(path, encoding="utf-8") as fh:
                row = json.load(fh)
            rows[int(row["seed"])] = row
        if not rows:
            print(f"\n== {arm}: no dumps")
            continue
        n = len(rows)
        blend_n = sum((r.get("blend") or {}).get("n", 0) for r in rows.values())
        blend_app = sum((r.get("blend") or {}).get("applied", 0) for r in rows.values())
        p_ok = sum(r["home"].get("passes_ok", 0) + r["away"].get("passes_ok", 0)
                   for r in rows.values())
        p_all = sum(r["home"].get("passes", 0) + r["away"].get("passes", 0)
                    for r in rows.values())
        xg = np.mean([r["home"].get("xg", 0) + r["away"].get("xg", 0)
                      for r in rows.values()])
        goals = np.mean([r["home_goals"] + r["away_goals"] for r in rows.values()])
        share = defaultdict(lambda: defaultdict(float))
        for r in rows.values():
            for team, passer, *_ in r.get("passes") or []:
                share[team][passer] += 1.0
        top_share = 0.0
        for team, counts in share.items():
            tot = sum(counts.values()) or 1.0
            top_share = max(top_share, max(counts.values()) / tot)
        profiles, positions = _profiles(rows, args.min_passes)
        raw, res = _stability(profiles, positions)
        print(f"\n== {arm}: {n} matches, {len(profiles)} players scored")
        print(f"   blend eligible {blend_n}  applied {blend_app}"
              f"  ({100.0 * blend_app / max(1, blend_n):.1f} % change rate)")
        needed = sorted(x for r in rows.values()
                        for x in (r.get("blend") or {}).get("needed_w") or [])
        if needed:
            arr = np.array(needed)
            print(f"   needed w: p10 {np.percentile(arr, 10):.2f}"
                  f"  p50 {np.median(arr):.2f}  p90 {np.percentile(arr, 90):.2f}"
                  f"  (cap 1.6)")
            for w in (0.1, 0.3, 0.6, 1.0, 1.6):
                print(f"     would win at w = {w:.1f}: "
                      f"{100.0 * (arr <= w).mean():5.1f} % of eligible passes")
        print(f"   completion     {100.0 * p_ok / max(1, p_all):.2f} %"
              f"   xG/match {xg:.2f}   goals/match {goals:.2f}")
        print(f"   top passer share (both teams) {100.0 * top_share:.1f} %"
              f"   (cap 24 %)")
        if len(raw):
            print(f"   signature raw       median {np.median(raw):.3f}"
                  f"  share>0.4 {100.0 * (raw > 0.4).mean():.0f} %")
            print(f"   signature RESIDUAL  median {np.median(res):.3f}"
                  f"  share>0.4 {100.0 * (res > 0.4).mean():.0f} %"
                  f"   (baseline 0.281)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
