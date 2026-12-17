"""Census a fitted surrogate against the §6 requirements of the v9 retrain plan.

WHY THIS EXISTS
---------------
The retrain plan (docs/RETRAIN_PLAN_2026-12-14.md, §6 phase 3) requires three
things of a surrogate before it may label a distillation corpus:

  * every signature situation has >= 8 real samples;
  * the top-two intent margin is not degenerate: fewer than 60 % of decisions
    sit inside 0.001 raw units of each other (the v5 pilot read 60.8 %, which
    makes the gap between #1 and #2 meaningless);
  * SHOT has positive value in the striker's clear-chance cell.

`surrogate_rebuild.main()` prints the first of these only as a side effect of
COLLECTING, and neither of the other two at all.  A surrogate can therefore be
saved, shipped into a distillation, and only be caught as degenerate after the
weights are trained -- which is the failure mode this probe exists to prevent.

Usage:
    python tools/diag/_diag_surrogate_census.py \
        --surrogate brains_v9/surrogate_pos_v9_situational.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from surrogate_collect import FitnessSurrogate            # noqa: E402
from surrogate_rebuild import (                            # noqa: E402
    ALL_POSITIONS, SIGNATURE, audit_position, _clear_chance_buckets,
)

#: v5 pilot failure mode; above this share the top-two gap is noise.
MARGIN_DEGENERATE_SHARE = 0.60
#: "positive" means clearly positive, not 1e-9 above zero.
SHOT_POSITIVE_FLOOR = 1e-6


def _top_two_gaps(sur: FitnessSurrogate) -> dict:
    """Per position: how often the best two intents are within 1e-3."""
    out = {}
    for pos in ALL_POSITIONS:
        counts = sur.counts.get(pos, {})
        near = 0
        total = 0
        for bucket, intents in counts.items():
            vals = sorted(intents.values(), reverse=True)
            if len(vals) < 2 or sum(intents.values()) <= 0:
                continue
            total += 1
            if (vals[0] - vals[1]) < 1e-3:
                near += 1
        out[pos] = {
            "buckets": total,
            "degenerate": near,
            "share": (near / total) if total else 0.0,
        }
    return out


def _shot_in_clear_chance(sur: FitnessSurrogate) -> dict:
    """Is SHOOT priced positively where a striker is actually clear?"""
    _, reachable = _clear_chance_buckets()
    out = {}
    for pos in ("ST", "CF"):
        counts = sur.counts.get(pos, {})
        cells = []
        for bucket in sorted(reachable):
            n = counts.get(bucket, {}).get("SHOOT", 0)
            v = (sur.table.get(pos, {})
                 .get(bucket, {})
                 .get("SHOOT", None))
            cells.append((bucket, n, v))
        priced = [c for c in cells if c[2] is not None]
        positive = [c for c in priced if c[2] > SHOT_POSITIVE_FLOOR]
        best = max((c[2] for c in priced), default=None)
        out[pos] = {
            "cells": cells,
            "priced_cells": len(priced),
            "positive_cells": len(positive),
            "best_value": best,
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--surrogate",
                    default="brains_v9/surrogate_pos_v9_situational.json")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    sur = FitnessSurrogate.load(args.surrogate)
    # `reward` is a description block written to the file, not an attribute
    # of the loaded object (see FitnessSurrogate.save) — read it from the JSON.
    with open(args.surrogate, encoding="utf-8") as fh:
        meta = json.load(fh)
    reward = meta.get("reward") or {}
    print(f"surrogate: {args.surrogate}")
    print(f"  positions: {sorted(k for k in sur.counts if k)}")
    print(f"  reward:    {reward.get('reward')}  "
          f"(stakes_mode={meta.get('stakes_mode')}, "
          f"stakes_applied={meta.get('stakes_applied')})")
    print(f"  bins:      {len(sur.table.get('', {}))} global buckets, "
          f"{sum(len(v) for v in sur.table.values())} position-buckets")

    # ---- 1. signature situations ------------------------------------------
    print("\n=== 1. signature situations (>= 8 real samples) ===")
    rows = [audit_position(sur, pos) for pos in ALL_POSITIONS]
    thin = []
    for a in rows:
        mark = "PASS" if a["clear_chance_samples"] >= 8 else "THIN"
        if mark == "THIN":
            thin.append(a["position"])
        print(f"{a['position']:>3}: {mark}  samples={a['clear_chance_samples']:5d}"
              f"  (strict={a['clear_chance_strict']:3d})"
              f"  buckets={a['n_buckets']:3d}"
              f"  fewest={a['fewest']['bucket']}(n={a['fewest']['n']})")

    # ---- 2. top-two margin ------------------------------------------------
    print(f"\n=== 2. top-two intent margin "
          f"(< {MARGIN_DEGENERATE_SHARE:.0%} inside 1e-3) ===")
    gaps = _top_two_gaps(sur)
    hottest = []
    for pos in ALL_POSITIONS:
        g = gaps[pos]
        mark = "PASS" if g["share"] < MARGIN_DEGENERATE_SHARE else "FAIL"
        if mark == "FAIL":
            hottest.append(pos)
        print(f"{pos:>3}: {mark}  {g['degenerate']:3d}/{g['buckets']:3d} buckets "
              f"degenerate ({g['share']:.1%})")

    # ---- 3. SHOT in the clear-chance cell ---------------------------------
    print("\n=== 3. SHOOT priced positively in the clear-chance cell ===")
    shots = _shot_in_clear_chance(sur)
    shot_fail = []
    for pos, info in shots.items():
        mark = "PASS" if info["positive_cells"] > 0 else "FAIL"
        if mark == "FAIL":
            shot_fail.append(pos)
        print(f"{pos:>3}: {mark}  {info['positive_cells']}/{info['priced_cells']} "
              f"priced cells positive  best={info['best_value']}")
        for bucket, n, v in info["cells"]:
            if v is None:
                continue
            flag = "+" if v > SHOT_POSITIVE_FLOOR else " "
            print(f"      {flag} {bucket}  n={n:3d}  value={v:+.5f}")

    ok = not thin and not hottest and not shot_fail
    print("\n" + ("CENSUS PASSES." if ok else "CENSUS FAILS."))
    if not ok:
        print(f"  thin signature situations : {thin or 'none'}")
        print(f"  degenerate margin         : {hottest or 'none'}")
        print(f"  no positive SHOOT priced  : {shot_fail or 'none'}")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({
                "surrogate": args.surrogate,
                "thin": thin,
                "degenerate_margin": hottest,
                "no_positive_shot": shot_fail,
                "gaps": gaps,
                "shot": {p: {k: v for k, v in i.items() if k != "cells"}
                         for p, i in shots.items()},
                "passes": ok,
            }, fh, indent=2)
        print(f"report -> {args.json}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
