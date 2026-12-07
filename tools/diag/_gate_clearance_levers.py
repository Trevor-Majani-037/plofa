#!/usr/bin/env python
"""Paired gate for the three clearance levers.

Arms (set inside this process, so one run covers all of them):

    base    all levers off                    (pre-change behaviour)
    conc    concentration only
    ball    concentration + second-ball site
    box     box occupation only
    ship    all three on                       (shipped default)

Per seed it reports the things the levers are supposed to move WITHOUT
changing match flow: team clearances (and where they came from), the top
man, his share of the team's clearances, crosses, corners, goals, shots,
xG. Uses tests/duel_audit build_match so the wiring is the real one (not a
bare MatchEngine probe).

Run:  python tools/diag/_gate_clearance_levers.py --seeds 123 223 323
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

OFF = {"PLOFA_CLEAR_CONC": "0", "PLOFA_SECOND_BALL": "0",
       "PLOFA_BOX_OCCUPY": "0", "PLOFA_CROSS_OPTION": "0"}
ON = {"PLOFA_CLEAR_CONC": "1", "PLOFA_SECOND_BALL": "1",
      "PLOFA_BOX_OCCUPY": "1", "PLOFA_CROSS_OPTION": "1"}

ARMS = {
    "base": dict(OFF),
    "conc": {**OFF, "PLOFA_CLEAR_CONC": "1"},
    "ball": {**OFF, "PLOFA_CLEAR_CONC": "1", "PLOFA_SECOND_BALL": "1"},
    "box": {**OFF, "PLOFA_BOX_OCCUPY": "1", "PLOFA_CROSS_OPTION": "1"},
    "ship": dict(ON),
}


def _set(arm: dict) -> None:
    for k, v in arm.items():
        os.environ[k] = v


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
    per_site = defaultdict(Counter)
    for e in tl:
        ev[e.event_type.name] += 1
        if e.event_type == EventType.CLEARANCE:
            per_player[e.player] += 1
            per_team[e.team] += 1
            per_pos[e.team][pos_of.get(e.player, "?")] += 1
            md = e.metadata if isinstance(e.metadata, dict) else {}
            per_site[e.team][str(md.get("site", "?"))] += 1

    rows = {}
    for team in (HOME, AWAY):
        men = sorted(((n, c) for n, c in per_player.items()
                      if team_of.get(n) == team), key=lambda kv: -kv[1])
        tot = per_team[team]
        rows[team] = {
            "team": tot,
            "top": men[0] if men else ("", 0),
            "rank2": men[1] if len(men) > 1 else ("", 0),
            "top_share": (men[0][1] / tot) if men and tot else 0.0,
            "top_pos": pos_of.get(men[0][0], "") if men else "",
            "pos": dict(per_pos[team]),
            "site": dict(per_site[team]),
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
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    args = ap.parse_args()

    agg = {a: Counter() for a in args.arms}
    for seed in args.seeds:
        for arm in args.arms:
            _set(ARMS[arm])
            r = run_one(seed)
            a = agg[arm]
            a["n"] += 1
            a["clear"] += sum(x["team"] for x in r["rows"].values())
            a["top"] += max((x["top"][1] for x in r["rows"].values()),
                            default=0)
            a["share"] += max((x["top_share"] for x in r["rows"].values()),
                              default=0.0)
            a["cross"] += r["cross"]
            a["corner"] += r["corner"]
            a["shots"] += r["shots"]
            a["gf"] += r["goals"][0]
            a["ga"] += r["goals"][1]
            for x in r["rows"].values():
                a["cb"] += x["pos"].get("CB", 0)
                a["fb"] += x["pos"].get("LB", 0) + x["pos"].get("RB", 0)
                a["cdm"] += x["pos"].get("CDM", 0)
                a["other"] += sum(v for k, v in x["pos"].items()
                                  if k not in ("CB", "LB", "RB", "CDM"))
                for k, v in x["site"].items():
                    a[f"site_{k}"] += v
            print(f"  [{arm:4s}] seed {seed}: {r['goals'][0]}-{r['goals'][1]}"
                  f"  xg {r['xg']}  poss {r['poss']}%  shots {r['shots']}"
                  f"  crosses {r['cross']}  corners {r['corner']}", flush=True)
            for t, x in r["rows"].items():
                print(f"        {t:9s} clear {x['team']:2d}  "
                      f"top {x['top'][0] or '-':16s} ({x['top_pos']:3s}) "
                      f"{x['top'][1]:2d} = {x['top_share']*100:4.0f}%  "
                      f"2nd {x['rank2'][1]:2d}  pos {x['pos']}  "
                      f"site {x['site']}", flush=True)

    print("\n  --- means per match over the paired seeds ---", flush=True)
    for arm in args.arms:
        a = agg[arm]
        n = max(1, a["n"])
        tot = max(1, a["clear"])
        print(f"  {arm:5s}: clear/team {a['clear']/(2*n):5.2f} | "
              f"top man {a['top']/n:5.2f} | "
              f"top share {100*a['share']/n:5.1f}% | "
              f"CB/FB/CDM/other {100*a['cb']/tot:4.1f}/{100*a['fb']/tot:4.1f}/"
              f"{100*a['cdm']/tot:4.1f}/{100*a['other']/tot:4.1f}% | "
              f"crosses {a['cross']/n:4.1f} | corners {a['corner']/n:4.1f} | "
              f"shots {a['shots']/n:5.1f} | goals {a['gf']}-{a['ga']}", flush=True)
        sites = {k[5:]: v for k, v in a.items() if k.startswith("site_")}
        if sites:
            print(f"         sites: {sites}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
