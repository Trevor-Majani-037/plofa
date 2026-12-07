#!/usr/bin/env python
"""How many crossing opportunities does the engine actually create?

The cross-weight gate showed that raising `w_cross_option` does NOT raise
cross volume, so the attacking-matrix cross option is not the generator. The
engine's own cross roll lives in `event_chain.py:3904`:

    cross_zone = x > 80                       (attacking direction)
    cross_prob = 0.07                         (0.25 / 0.04 for LW/RW)
    if wide player and in zone: (policy_cross or random() < cross_prob)

That branch now counts its own funnel into `event_chain._CROSS_PROBE`:

    zone    wide-role touch inside the byline corridor (a real opportunity)
    policy  the brain/matrix selected PlayerIntent.CROSS  (always delivers)
    roll    the role fallback's random roll passed
    emit    CROSS_ATTEMPT generated

The funnel answers the only question that matters for volume:

  * if `zone` is ~5/match, penetration is the cap and no probability helps;
  * if `zone` is ~30/match but `emit` is ~1, eagerness (cross_prob) is the cap
    and raising it is the whole game.

A geometric census of wide-role touches is printed alongside for context, but
it is direction-blind (a full-back in his OWN corner is not a cross), so the
engine funnel is the number to trust.

Run: .venv\\Scripts\\python.exe tools/diag/_diag_cross_zone_touches.py --seeds 123 223 323
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import event_chain as EC                          # noqa: E402
from match_engine import EventType                 # noqa: E402
from duel_audit import build_match, HOME, AWAY     # noqa: E402

WIDE = ("LW", "RW", "LB", "RB")


def run_one(seed: int) -> dict:
    for k in EC._CROSS_PROBE:
        EC._CROSS_PROBE[k] = 0
    engine, squads = build_match(seed)
    result = engine.simulate()
    tl = list(result.timeline)

    pos_of = {}
    for team, sq in squads.items():
        for p in list(sq.get("starters", [])) + list(sq.get("substitutes", [])):
            pos_of[p.name] = p.position

    crosses = Counter()
    corners = Counter()
    wide_touch = Counter()
    for e in tl:
        if e.event_type == EventType.CROSS_ATTEMPT:
            crosses[e.team] += 1
        if e.event_type == EventType.CORNER_WON:
            corners[e.team] += 1
        if e.event_type.name in ("PASS", "PROGRESSIVE_PASS", "CARRY",
                                 "DRIBBLE_ATTEMPT", "DRIBBLE_SUCCESS"):
            if pos_of.get(e.player) in WIDE:
                wide_touch[e.team] += 1

    print(f"  seed {seed}: {result.home_goals}-{result.away_goals}  "
          f"poss {result.home_possession_pct:.1f}%  "
          f"funnel {dict(EC._CROSS_PROBE)}", flush=True)
    for team in (HOME, AWAY):
        print(f"    {team:9s} wide_touch {wide_touch[team]:3d} | "
              f"crosses {crosses[team]:2d} | corners {corners[team]:2d}",
              flush=True)
    return {
        "probe": dict(EC._CROSS_PROBE),
        "wide_touch": wide_touch, "crosses": crosses, "corners": corners,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[123, 223, 323])
    args = ap.parse_args()

    agg = Counter()
    for seed in args.seeds:
        r = run_one(seed)
        for k, v in r["probe"].items():
            agg[k] += v
        for team in (HOME, AWAY):
            agg["wide_touch"] += r["wide_touch"][team]
            agg["crosses"] += r["crosses"][team]
            agg["corners"] += r["corners"][team]
        agg["n"] += 1

    n = max(1, agg["n"])
    print("\n  --- per MATCH (both teams) ---", flush=True)
    for k in ("zone", "policy", "roll", "emit"):
        print(f"  {k:8s} {agg[k]/n:6.2f}", flush=True)
    print("  depth of wide-role touches (attack frame):", flush=True)
    for k, lbl in (("w80", "x>80"), ("w72", "x>72"), ("w65", "x>65")):
        print(f"    {lbl:5s} {agg[k]/n:6.2f}", flush=True)
    print("  depth of ALL touches (attack frame):", flush=True)
    for k, lbl in (("any80", "x>80"), ("any72", "x>72"), ("any65", "x>65")):
        print(f"    {lbl:5s} {agg[k]/n:6.2f}", flush=True)
    print(f"  wide_touch {agg['wide_touch']/n:6.1f} | "
          f"crosses {agg['crosses']/n:5.2f} | corners {agg['corners']/n:5.2f}",
          flush=True)
    if agg["zone"]:
        print(f"\n  conversion zone -> emit : {100*agg['emit']/agg['zone']:.1f}%"
              f"  (policy {100*agg['policy']/agg['zone']:.1f}%, "
              f"roll {100*agg['roll']/agg['zone']:.1f}%)", flush=True)
        print(f"  at 0.07 a zone touch converts 7%; at 0.25, 25%; at 0.40, 40%.",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
