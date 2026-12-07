#!/usr/bin/env python
"""Does valuing high-and-wide receivers move the ball into the final third?

Volume is capped by PENETRATION (`_diag_cross_zone_touches.py`): a wide player
gets only ~15 final-third touches per team-match, so even a saturated cross
rate yields ~7 crosses/team. `w_wide_push` (attacking_matrix) rewards a
receiver who is both wide and high and ahead of the carrier.

Arms: PLOFA_WIDE_PUSH-equivalent weights 0.0 (shipped), 0.15, 0.30, 0.50.
Cross knobs stay at their shipped default (zone 80, rate 1.0), so any change
in crosses is attributable to penetration, not eagerness.

Reports the engine funnel (`event_chain._CROSS_PROBE`) plus the clearance
outcome. 3 seeds, `tests/duel_audit.build_match`.

Run: .venv\\Scripts\\python.exe tools/diag/_gate_wide_push.py --seeds 123 223 323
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
import event_chain as EC                          # noqa: E402
from match_engine import EventType                # noqa: E402
from duel_audit import build_match, HOME, AWAY    # noqa: E402

ARMS = [0.0, 0.15, 0.30, 0.50]

#: Everything except the penetration weight stays at the shipped default.
os.environ.setdefault("PLOFA_CLEAR_CONC", "1")
os.environ.setdefault("PLOFA_SECOND_BALL", "1")
os.environ.setdefault("PLOFA_BOX_OCCUPY", "1")
os.environ.setdefault("PLOFA_CROSS_OPTION", "1")
os.environ.setdefault("PLOFA_CROSS_RATE", "1")
os.environ.setdefault("PLOFA_CROSS_ZONE_X", "80")


def run_one(seed: int) -> dict:
    for k in EC._CROSS_PROBE:
        EC._CROSS_PROBE[k] = 0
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
        "aerial": ev["AERIAL_DUEL"],
        "funnel": dict(EC._CROSS_PROBE),
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[123, 223, 323])
    args = ap.parse_args()

    agg = {w: Counter() for w in ARMS}
    for seed in args.seeds:
        for w in ARMS:
            AM.MATRIX_WEIGHTS["w_wide_push"] = w
            r = run_one(seed)
            a = agg[w]
            a["n"] += 1
            a["clear"] += sum(x["team"] for x in r["rows"].values())
            a["top"] += max((x["top"] for x in r["rows"].values()), default=0)
            a["share"] += max((x["top_share"] for x in r["rows"].values()),
                              default=0.0)
            a["cross"] += r["cross"]
            a["corner"] += r["corner"]
            a["aerial"] += r["aerial"]
            a["shots"] += r["shots"]
            a["gf"] += r["goals"][0]
            a["ga"] += r["goals"][1]
            a["xg"] += r["xg"][0] + r["xg"][1]
            a["cb"] += sum(x["pos"].get("CB", 0) for x in r["rows"].values())
            for k in ("wide", "w65", "w72", "w80", "any65", "any72", "any80",
                      "zone", "policy", "roll", "emit"):
                a[k] += r["funnel"].get(k, 0)
            print(f"  [push {w:4.2f}] seed {seed}: {r['goals'][0]}-{r['goals'][1]}"
                  f"  xg {r['xg']}  poss {r['poss']}%  shots {r['shots']}"
                  f"  crosses {r['cross']}  corners {r['corner']}"
                  f"  aerials {r['aerial']}"
                  f"  wide>65 {r['funnel'].get('w65', 0)}", flush=True)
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
        print(f"  push {w:4.2f}: wide>65 {a['w65']/n:6.1f} | wide>80 {a['w80']/n:5.1f} | "
              f"crosses {a['cross']/n:5.1f} | clear/team {a['clear']/(2*n):5.2f} | "
              f"CB {100*a['cb']/tot:4.1f}% | top man {a['top']/n:5.2f} | "
              f"share {100*a['share']/n:5.1f}% | aerials {a['aerial']/n:5.1f} | "
              f"shots {a['shots']/n:5.1f} | goals {a['gf']}-{a['ga']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
