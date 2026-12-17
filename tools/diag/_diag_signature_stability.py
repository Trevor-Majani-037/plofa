"""The signature-stability BASELINE - is a player's receiver choice a style?

WHY (docs/HUMAN_LAYER_PLAN_2026-12-14.md, rung 2)
------------------------------------------------
Rung 2 lets a player's own preference name the receiver.  The plan makes its
gate a stability test, and says to baseline it BEFORE any preference exists:

    "For each player, build a receiver-choice profile ... and correlate his
     profile in the first half of a season against the second half.  A human
     has a stable style; a sampler does not."

If the baseline is already high, the "humanization" is coming from somewhere
else and must be found.  If it is near zero, any rung-2 gain is real.

WHAT IS MEASURED (per completed open-play pass, from the stored feeds)
---------------------------------------------------------------------
A profile over 18 bins = direction x lateral x distance:

    direction   back / level / forward      (in the passer's attack frame)
    lateral     central / wide             (|y - 34| <= 10)
    distance    < 10 m / 10-20 m / >= 20 m

The fourth dimension the plan lists (to-higher-rated vs to-lower-rated
team-mate) is only included when the export carries a rating field; the
stored feeds do not, so it is reported as absent rather than faked.

For each player with enough passes in BOTH halves of the season (by his own
matchday median), the two normalized profiles are compared with Pearson r.

Run:
    .venv\\Scripts\\python.exe tools/diag/_diag_signature_stability.py
    .venv\\Scripts\\python.exe tools/diag/_diag_signature_stability.py --min-passes 30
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

WIDE_Y = 10.0          # |y - 34| > 10 is wide (the engine's own definition)
DIST_BANDS = (10.0, 20.0)
N_BINS = 3 * 2 * 3     # direction x lateral x distance


def _bin(dx_attack: float, y_end: float, dist: float) -> int:
    d = 0 if dx_attack < -1.0 else (1 if dx_attack <= 1.0 else 2)   # back/level/fwd
    lat = 1 if abs(y_end - 34.0) > WIDE_Y else 0
    band = 0 if dist < DIST_BANDS[0] else (1 if dist < DIST_BANDS[1] else 2)
    return (d * 2 + lat) * 3 + band


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-passes", type=int, default=20,
                    help="passes required in EACH half for a player to score")
    ap.add_argument("--root", default=os.path.join(ROOT, "plofa_output"))
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.root, "*", "*.json")))
    files = [f for f in files if "player_dashboards" not in f]
    # profile[player][bin] counts, and the matchdays a player appeared on
    prof = defaultdict(lambda: np.zeros(N_BINS))
    mds = defaultdict(set)
    rating_seen = False
    n_matches = 0
    n_passes = 0
    for path in files:
        try:
            with open(path, encoding="utf-8") as fh:
                d = json.load(fh)
        except Exception:
            continue
        match = d.get("match") or {}
        if not match.get("home_team") or "timeline" not in d:
            continue
        home = match["home_team"]
        md = int(match.get("matchday") or 0)
        n_matches += 1
        for rec in (d.get("players") or {}).values():
            if isinstance(rec, dict) and ("overall" in rec or "rating" in rec):
                rating_seen = True
        for e in d["timeline"]:
            if e.get("type") != "PASS" or not e.get("outcome"):
                continue
            passer = e.get("player")
            recv = e.get("secondary_player")
            if not passer or not recv:
                continue
            x, y = float(e.get("x") or 0), float(e.get("y") or 0)
            ex, ey = float(e.get("end_x") or 0), float(e.get("end_y") or 0)
            attacks_right = (e.get("team") == home)
            dx = (ex - x) if attacks_right else (x - ex)
            dist = float(np.hypot(ex - x, ey - y))
            # Only the PASSER's choice is profiled: the receiver is the one
            # being chosen, and his own choices are counted on his passes.
            prof[passer][_bin(dx, ey, dist)] += 1.0
            mds[passer].add(md)
            n_passes += 1

    # The receiver's own perspective is a different event (he is the one
    # ARRIVING, not passing), so only the passer's choice is profiled above.
    rows = []
    for name, counts in prof.items():
        total = counts.sum()
        if total < 2 * args.min_passes or len(mds[name]) < 4:
            continue
        mds_sorted = sorted(mds[name])
        cut = mds_sorted[len(mds_sorted) // 2]
        # split his PASSES by the half of the season they happened in: we
        # need per-pass matchday, so re-derive from the counts is impossible -
        # hence the profile is rebuilt per half inside the loop below.
        rows.append(name)

    # Second pass, per player and per half (needed for the split, so the
    # per-pass matchday is kept this time).
    halves = defaultdict(lambda: [np.zeros(N_BINS), np.zeros(N_BINS)])
    positions = {}
    cut_md = {name: sorted(mds[name])[len(mds[name]) // 2] for name in rows}
    for path in files:
        try:
            with open(path, encoding="utf-8") as fh:
                d = json.load(fh)
        except Exception:
            continue
        match = d.get("match") or {}
        if not match.get("home_team") or "timeline" not in d:
            continue
        home = match["home_team"]
        md = int(match.get("matchday") or 0)
        for name, rec in (d.get("players") or {}).items():
            if name in cut_md and isinstance(rec, dict) and rec.get("position"):
                positions[name] = rec["position"].rstrip("0123456789")
        for e in d["timeline"]:
            if e.get("type") != "PASS" or not e.get("outcome"):
                continue
            passer = e.get("player")
            if passer not in cut_md:
                continue
            x, y = float(e.get("x") or 0), float(e.get("y") or 0)
            ex, ey = float(e.get("end_x") or 0), float(e.get("end_y") or 0)
            dx = (ex - x) if (e.get("team") == home) else (x - ex)
            b = _bin(dx, ey, float(np.hypot(ex - x, ey - y)))
            halves[passer][0 if md <= cut_md[passer] else 1][b] += 1.0

    rs = []
    usable = []
    for name in rows:
        h0, h1 = halves[name]
        if h0.sum() < args.min_passes or h1.sum() < args.min_passes:
            continue
        p0, p1 = h0 / h0.sum(), h1 / h1.sum()
        if p0.std() < 1e-9 or p1.std() < 1e-9:
            continue
        usable.append(name)
        rs.append((name, float(np.corrcoef(p0, p1)[0, 1])))

    # ROLE-RESIDUAL stability.  The raw correlation is confounded: a CB and a
    # striker differ in their bins for structural reasons, so a sampler would
    # also look "stable" at the season split.  The individual claim needs the
    # part that is NOT the position's mean profile: subtract the position's
    # half-specific mean and correlate what remains.
    pos_half = defaultdict(lambda: [np.zeros(N_BINS), np.zeros(N_BINS)])
    for name in usable:
        pos = positions.get(name, "?")
        h0, h1 = halves[name]
        pos_half[pos][0] += h0 / max(1.0, h0.sum())
        pos_half[pos][1] += h1 / max(1.0, h1.sum())
    for pos, (m0, m1) in pos_half.items():
        pos_half[pos] = [m0 / max(1e-12, m0.sum()), m1 / max(1e-12, m1.sum())]
    rs_res = []
    for name in usable:
        pos = positions.get(name, "?")
        m0, m1 = pos_half[pos]
        h0, h1 = halves[name]
        r0 = h0 / h0.sum() - m0
        r1 = h1 / h1.sum() - m1
        if r0.std() < 1e-9 or r1.std() < 1e-9:
            continue
        rs_res.append((name, float(np.corrcoef(r0, r1)[0, 1])))

    print(f"matches read            {n_matches}")
    print(f"completed passes        {n_passes}")
    print(f"players profiled        {len(rows)}")
    print(f"players scored          {len(rs)}  (>= {args.min_passes} passes each half)")
    print(f"rating dimension        {'present' if rating_seen else 'ABSENT in the stored feeds - 3 of 4 dims used'}")
    if rs:
        vals = np.array([r for _n, r in rs])
        print(f"Pearson r: mean {vals.mean():.3f}  median {np.median(vals):.3f}"
              f"  p10 {np.percentile(vals, 10):.3f}  p90 {np.percentile(vals, 90):.3f}")
        print(f"share with r > 0.4 (the rung-2 gate bar): "
              f"{100.0 * (vals > 0.4).mean():.1f} %")
        best = sorted(rs, key=lambda kv: -kv[1])[:8]
        print("most stable:  " + ", ".join(f"{n} {r:.2f}" for n, r in best))
        worst = sorted(rs, key=lambda kv: kv[1])[:8]
        print("least stable: " + ", ".join(f"{n} {r:.2f}" for n, r in worst))
    if rs_res:
        vals = np.array([r for _n, r in rs_res])
        print()
        print("ROLE-RESIDUAL (profile minus the position's mean profile):")
        print(f"Pearson r: mean {vals.mean():.3f}  median {np.median(vals):.3f}"
              f"  p10 {np.percentile(vals, 10):.3f}  p90 {np.percentile(vals, 90):.3f}")
        print(f"share with r > 0.4: {100.0 * (vals > 0.4).mean():.1f} %")
        best = sorted(rs_res, key=lambda kv: -kv[1])[:8]
        print("most stable:  " + ", ".join(f"{n} {r:.2f}" for n, r in best))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
