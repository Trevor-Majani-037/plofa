#!/usr/bin/env python
"""Does cross VOLUME buy clearance volume? (the 107-match fit, tested directly)

Measured funnel on the shipped config (`_diag_cross_zone_touches.py`):

    zone 8.67/match   -> ~4.3 wide-role touches at x>80 per team
    policy 0.00       -> the brain never selects CROSS at the byline
    roll 0.00         -> the 7% fallback roll never passed
    emit 0.00         -> zero crosses

So crosses are capped by (a) how deep the wide player gets, (b) the 7%
fallback, and (c) a corridor that only starts 25 m from goal. This gate varies
the two cheap knobs -- corridor width (`PLOFA_CROSS_ZONE_X`) and delivery rate
(`PLOFA_CROSS_RATE`) -- with the clearance-concentration stack ON, and asks
whether team clearances follow. That is the direct test of

    clearances ~= 1.53 x crosses + 1.11 x corners + 12

Arms:
    base    zone 80, rate 1.0   (shipped)
    z72r2   zone 72, rate 2.0
    z72r4   zone 72, rate 4.0
    z65r4   zone 65, rate 4.0

Run: .venv\\Scripts\\python.exe tools/diag/_gate_cross_volume.py --seeds 123 223 323
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from match_engine import EventType                       # noqa: E402
from duel_audit import build_match, HOME, AWAY            # noqa: E402

#: Every arm runs with the clearance stack at its shipped default.
STACK = {"PLOFA_CLEAR_CONC": "1", "PLOFA_SECOND_BALL": "1",
         "PLOFA_BOX_OCCUPY": "1", "PLOFA_CROSS_OPTION": "1"}

#: base -> near-ceiling. At r16 the fallback probability saturates (0.07*16=1.0,
#: winger instinct already 1.0, carry-on 0.64), i.e. "cross on nearly every
#: wide final-third touch". That upper bound is a diagnostic, not a proposal:
#: if clearances still do not follow, the fit is dead and crossing cannot be
#: the volume lever.
ARMS = {
    "base":   {**STACK, "PLOFA_CROSS_ZONE_X": "80", "PLOFA_CROSS_RATE": "1"},
    "z72r4":  {**STACK, "PLOFA_CROSS_ZONE_X": "72", "PLOFA_CROSS_RATE": "4"},
    "z65r8":  {**STACK, "PLOFA_CROSS_ZONE_X": "65", "PLOFA_CROSS_RATE": "8"},
    "z65r16": {**STACK, "PLOFA_CROSS_ZONE_X": "65", "PLOFA_CROSS_RATE": "16"},
}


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
        "aerial": ev["AERIAL_DUEL"],
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[123, 223, 323])
    args = ap.parse_args()

    agg = {a: Counter() for a in ARMS}
    for seed in args.seeds:
        for arm, env in ARMS.items():
            for k, v in env.items():
                os.environ[k] = v
            r = run_one(seed)
            a = agg[arm]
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
            print(f"  [{arm:6s}] seed {seed}: {r['goals'][0]}-{r['goals'][1]}"
                  f"  xg {r['xg']}  poss {r['poss']}%  shots {r['shots']}"
                  f"  crosses {r['cross']}  corners {r['corner']}"
                  f"  aerials {r['aerial']}", flush=True)
            for t, x in r["rows"].items():
                print(f"        {t:9s} clear {x['team']:2d}  "
                      f"top {x['top_name'] or '-':16s} {x['top']:2d}"
                      f" = {x['top_share']*100:4.0f}%  pos {x['pos']}",
                      flush=True)

    print("\n  --- means per match over the paired seeds ---", flush=True)
    for arm in ARMS:
        a = agg[arm]
        n = max(1, a["n"])
        tot = max(1, a["clear"])
        print(f"  {arm:6s}: clear/team {a['clear']/(2*n):5.2f} | "
              f"CB share {100*a['cb']/tot:4.1f}% | "
              f"top man {a['top']/n:5.2f} | top share {100*a['share']/n:5.1f}% | "
              f"crosses {a['cross']/n:5.1f} | corners {a['corner']/n:4.1f} | "
              f"aerials {a['aerial']/n:5.1f} | shots {a['shots']/n:5.1f} | "
              f"goals {a['gf']}-{a['ga']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
