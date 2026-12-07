#!/usr/bin/env python
"""Does raising the cross-option weight buy CLEARANCE volume?

The measured fit across 107 stored matches is

    clearances ~= 1.11 x corners + 1.53 x crosses + 12

so cross volume is the only attacking behaviour in the model that predicts
team clearance volume. The cross option currently ships at weight 1.0 and
produces 2.7 crosses/match (real: ~15-20/team). This gate varies ONLY that
weight, with every other lever at its shipped default, and reports whether
clearance volume follows.

Arms: w = 0.0 (option off), 1.0 (shipped), 2.5, 4.0.

Run: python tools/diag/_gate_cross_weight.py --seeds 123 223 323
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import attacking_matrix as AM                     # noqa: E402
from match_engine import EventType                # noqa: E402
from duel_audit import build_match, HOME, AWAY    # noqa: E402

ARMS = [0.0, 1.0, 2.5, 4.0]

#: Everything except the cross weight stays at the shipped default.
os.environ.setdefault("PLOFA_CLEAR_CONC", "1")
os.environ.setdefault("PLOFA_SECOND_BALL", "1")
os.environ.setdefault("PLOFA_BOX_OCCUPY", "1")


def run_one(seed: int) -> dict:
    engine, squads = build_match(seed)
    result = engine.simulate()
    tl = list(result.timeline)

    pos_of, team_of = {}, {}
    for team, sq in squads.items():
        for p in list(sq.get("starters", [])) + list(sq.get("substitutes", [])):
            pos_of[p.name] = p.position
            team_of[p.name] = team

    ev = Counter()
    per_player = Counter()
    per_team = Counter()
    per_pos = defaultdict(Counter)
    for e in tl:
        ev[e.event_type.name] += 1
        if e.event_type == EventType.CLEARANCE:
            per_player[e.player] += 1
            per_team[e.team] += 1
            per_pos[e.team][pos_of.get(e.player, "?")] += 1

    rows = {}
    for team in (HOME, AWAY):
        men = sorted(((n, c) for n, c in per_player.items()
                      if team_of.get(n) == team), key=lambda kv: -kv[1])
        tot = per_team[team]
        rows[team] = {
            "team": tot,
            "top": men[0][1] if men else 0,
            "top_name": men[0][0] if men else "",
            "top_share": (men[0][1] / tot) if men and tot else 0.0,
            "pos": dict(per_pos[team]),
        }

    return {
        "goals": (int(result.home_goals), int(result.away_goals)),
        "xg": (round(float(result.home_xg), 2), round(float(result.away_xg), 2)),
        "poss": round(float(result.home_possession_pct), 1),
        "shots": (ev["SHOT_ON_TARGET"] + ev["SHOT_OFF_TARGET"]
                  + ev["SHOT_BLOCKED"] + ev["GOAL"]),
        "cross": ev["CROSS_ATTEMPT"],
        "corner": ev["CORNER_WON"],
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[123, 223, 323])
    args = ap.parse_args()

    agg = {w: Counter() for w in ARMS}
    for seed in args.seeds:
        for w in ARMS:
            AM.MATRIX_WEIGHTS["w_cross_option"] = w
            r = run_one(seed)
            a = agg[w]
            a["n"] += 1
            a["clear"] += sum(x["team"] for x in r["rows"].values())
            a["top"] += max((x["top"] for x in r["rows"].values()), default=0)
            a["share"] += max((x["top_share"] for x in r["rows"].values()),
                              default=0.0)
            a["cross"] += r["cross"]
            a["corner"] += r["corner"]
            a["shots"] += r["shots"]
            a["gf"] += r["goals"][0]
            a["ga"] += r["goals"][1]
            a["cb"] += sum(x["pos"].get("CB", 0) for x in r["rows"].values())
            print(f"  [w={w:3.1f}] seed {seed}: {r['goals'][0]}-{r['goals'][1]}"
                  f"  xg {r['xg']}  poss {r['poss']}%  shots {r['shots']}"
                  f"  crosses {r['cross']}  corners {r['corner']}", flush=True)
            for t, x in r["rows"].items():
                print(f"        {t:9s} clear {x['team']:2d}  "
                      f"top {x['top_name'] or '-':16s} {x['top']:2d}"
                      f" = {x['top_share']*100:4.0f}%  pos {x['pos']}",
                      flush=True)

    print("\n  --- means per match over the paired seeds ---", flush=True)
    for w in ARMS:
        a = agg[w]
        n = max(1, a["n"])
        tot = max(1, a["clear"])
        print(f"  w={w:3.1f}: clear/team {a['clear']/(2*n):5.2f} | "
              f"CB share {100*a['cb']/tot:4.1f}% | "
              f"top man {a['top']/n:5.2f} | top share {100*a['share']/n:5.1f}% | "
              f"crosses {a['cross']/n:5.1f} | corners {a['corner']/n:4.1f} | "
              f"shots {a['shots']/n:5.1f} | goals {a['gf']}-{a['ga']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
