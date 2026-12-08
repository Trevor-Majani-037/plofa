#!/usr/bin/env python
"""Gate: does a transition RUN make the wingers arrive? (D2.1, 2026-12-08)

The penetration census found the attacking team's wingers at attack-frame x
49 against a home post of 82 — 33 m behind the play — because the movement
ladder jogs a 33 m recovery (18-60 s) through a possession that lasts 10-15 s.
`PLOFA_TRANSITION_RUN` gives a run-speed floor while the team has the ball,
the winger is still short of the final third, and the ball has moved beyond
him (same shape as the box-run floor).

Arms (default-preserving: off is today's code, byte for byte):
    off   PLOFA_TRANSITION_RUN=0
    on    PLOFA_TRANSITION_RUN=1

The decisive numbers are the PENETRATION counters, not the cross count:
`w65` / `w72` / `w80` are wide-role touches at those depths, and `any65` is
every touch there. If those do not move, a clearance change is noise.

Also watch DISTANCE: a run-speed floor raises off-ball distance covered, so
GPS totals must not blow past the real ~11.5-12.5 km/90 for wide roles.

Run: .venv\\Scripts\\python.exe tools/diag/_gate_transition_run.py --seeds 123 223
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import event_chain as EC                                # noqa: E402
import match_engine as ME                               # noqa: E402
from match_engine import EventType                      # noqa: E402
from duel_audit import build_match, HOME, AWAY          # noqa: E402

STACK = {"PLOFA_CLEAR_CONC": "1", "PLOFA_SECOND_BALL": "1",
         "PLOFA_BOX_OCCUPY": "1", "PLOFA_CROSS_OPTION": "1",
         "PLOFA_CROSS_ANY_STEP": "0"}

ARMS = {"off": False, "on": True}
PROBE_KEYS = ("wide", "w65", "w72", "w80", "any65", "any72", "any80",
              "zone", "policy", "roll", "emit")


def _probe() -> dict:
    return {k: EC._CROSS_PROBE.get(k, 0) for k in PROBE_KEYS}


def run_one(seed: int, on: bool) -> dict:
    ME.PLOFA_TRANSITION_RUN = on
    before = _probe()
    before_tr = dict(ME._TRANSITION_PROBE)

    engine, squads = build_match(seed)
    result = engine.simulate()
    tl = list(result.timeline)
    probe = {k: _probe()[k] - before[k] for k in PROBE_KEYS}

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

    # Distance: the GPS guard. Each 1-minute frame in `position_log` carries
    # the REAL per-player `distance_total`; summing frames gives match metres.
    # Wide-role km/90 is the number the involvement gate exists to protect
    # (real ~11.5-12.5), and a run-speed floor is exactly what could break it.
    dist_by_player = Counter()
    for frame in (result.position_log or []):
        for side in ("home", "away"):
            for r in frame.get(side, []) or []:
                dist_by_player[r.get("player", "")] += float(
                    r.get("distance_total", 0.0) or 0.0)
    dist = sum(dist_by_player.values())
    wide_km = [dist_by_player.get(n, 0.0) for n in dist_by_player
               if pos_of.get(n) in ("LW", "RW")]
    wide_km = [d / 1000.0 for d in wide_km if d > 0.0]
    tr_fires = ME._TRANSITION_PROBE["fires"] - before_tr["fires"]
    tr_metres = ME._TRANSITION_PROBE["metres"] - before_tr["metres"]

    return {
        "goals": (int(result.home_goals), int(result.away_goals)),
        "xg": (round(float(result.home_xg), 2), round(float(result.away_xg), 2)),
        "poss": round(float(result.home_possession_pct), 1),
        "shots": (ev["SHOT_ON_TARGET"] + ev["SHOT_OFF_TARGET"]
                  + ev["SHOT_BLOCKED"] + ev["GOAL"]),
        "cross": ev["CROSS_ATTEMPT"],
        "corner": ev["CORNER_WON"],
        "aerial": ev["AERIAL_DUEL"],
        "dist_m": round(dist, 0),
        "dist_km": round(dist / 1000.0, 3),
        "wide_km": (round(sum(wide_km) / len(wide_km), 2) if wide_km else 0.0),
        "wide_n": len(wide_km),
        "tr_fires": tr_fires,
        "tr_mean_m": round(tr_metres / tr_fires, 1) if tr_fires else 0.0,
        "probe": probe,
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[123, 223])
    ap.add_argument("--arms", nargs="+", default=["off", "on"],
                    choices=sorted(ARMS))
    args = ap.parse_args()

    for k, v in STACK.items():
        os.environ.setdefault(k, v)

    agg = {a: Counter() for a in args.arms}
    probe_agg = {a: Counter() for a in args.arms}
    for seed in args.seeds:
        for arm in args.arms:
            r = run_one(seed, ARMS[arm])
            a, p = agg[arm], probe_agg[arm]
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
            a["dist"] += r["dist_km"]
            a["wide"] += r["wide_km"]
            a["cb"] += sum(x["pos"].get("CB", 0) for x in r["rows"].values())
            for k, v in r["probe"].items():
                p[k] += v
            print(f"  [{arm:3s}] seed {seed}: {r['goals'][0]}-{r['goals'][1]}"
                  f"  xg {r['xg']}  shots {r['shots']}"
                  f"  crosses {r['cross']}  dist {r['dist_km']}km"
                  f"  wide {r['wide_km']}km/90 (n={r['wide_n']})"
                  f"  TR fires {r['tr_fires']} mean {r['tr_mean_m']}m"
                  f"  probe w65 {r['probe']['w65']} w72 {r['probe']['w72']}"
                  f" w80 {r['probe']['w80']} any65 {r['probe']['any65']}",
                  flush=True)
            for t, x in r["rows"].items():
                print(f"        {t:9s} clear {x['team']:2d}  "
                      f"top {x['top_name'] or '-':16s} {x['top']:2d}"
                      f" = {x['top_share']*100:4.0f}%", flush=True)

    print("\n  --- means per match over the paired seeds ---", flush=True)
    for arm in args.arms:
        a, p = agg[arm], probe_agg[arm]
        n = max(1, a["n"])
        tot = max(1, a["clear"])
        print(f"  {arm:3s}: w65 {p['w65']/n:5.1f} | w72 {p['w72']/n:5.1f} | "
              f"w80 {p['w80']/n:4.1f} | any65 {p['any65']/n:5.1f} | "
              f"crosses {a['cross']/n:4.1f} | clear/team {a['clear']/(2*n):5.2f} | "
              f"CB {100*a['cb']/tot:4.1f}% | top man {a['top']/n:5.2f} | "
              f"share {100*a['share']/n:5.1f}% | aerials {a['aerial']/n:5.1f} | "
              f"shots {a['shots']/n:5.1f} | xG {a['xg']/n:5.2f} | "
              f"dist {a['dist']/n:5.1f}km | wide {a['wide']/n:5.2f}km/90 | "
              f"goals {a['gf']}-{a['ga']}",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
