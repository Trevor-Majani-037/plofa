#!/usr/bin/env python
"""Gate: does the CROSS STEP RULE revive the cross trigger? (Package A)

`PLOFA_CROSS_RATE` is saturated at 16x (`_gate_cross_volume.py`) because the
attack gives a wide player only ~15.5 final-third touches. The other end of
the funnel is DEAD: `_CROSS_PROBE` read `policy 0.00` -- a sampled
`PlayerIntent.CROSS` was never honoured, because the branch only accepted a
cross inside the byline corridor (x > 80) and the intent was sampled
elsewhere. Package A mirrors `PLOFA_TB_ANY_STEP`: a sampled CROSS may be
delivered from the wide attacking third (x > 65), once per possession.

Arms (default-preserving: off is today's code, byte for byte):
    off   PLOFA_CROSS_ANY_STEP=0
    on    PLOFA_CROSS_ANY_STEP=1

Success (§5.3): policy > 0, crosses >= 3/team, clearances >= 10/team, shots
not down > ~10%, goals not materially worse. Abort: policy stays 0.

Run: .venv\\Scripts\\python.exe tools/diag/_gate_cross_intent.py --seeds 123 223 --arms off on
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
from match_engine import EventType                      # noqa: E402
from duel_audit import build_match, HOME, AWAY          # noqa: E402

#: Every arm runs with the clearance stack at its shipped default.
STACK = {"PLOFA_CLEAR_CONC": "1", "PLOFA_SECOND_BALL": "1",
         "PLOFA_BOX_OCCUPY": "1", "PLOFA_CROSS_OPTION": "1"}

ARMS = {"off": False, "on": True}

PROBE_KEYS = ("zone", "intent", "policy", "roll", "emit", "wide", "w80", "w65")


def _probe_snapshot() -> dict:
    return {k: EC._CROSS_PROBE.get(k, 0) for k in PROBE_KEYS}


def run_one(seed: int, any_step: bool) -> dict:
    # The flag is read once at import; switch it per arm rather than paying a
    # process start (and a squad reload) for every cell.
    EC.PLOFA_CROSS_ANY_STEP = any_step
    before = _probe_snapshot()

    engine, squads = build_match(seed)
    result = engine.simulate()
    tl = list(result.timeline)

    probe = {k: _probe_snapshot()[k] - before[k] for k in PROBE_KEYS}

    pos_of, team_of = {}, {}
    for team, sq in squads.items():
        for p in list(sq.get("starters", [])) + list(sq.get("substitutes", [])):
            pos_of[p.name] = p.position
            team_of[p.name] = team

    ev = Counter()
    per_player = Counter()
    per_team = Counter()
    per_pos = defaultdict(Counter)
    crosses = Counter()
    genuine = Counter()
    for e in tl:
        ev[e.event_type.name] += 1
        if e.event_type == EventType.CLEARANCE:
            per_player[e.player] += 1
            per_team[e.team] += 1
            per_pos[e.team][pos_of.get(e.player, "?")] += 1
        elif e.event_type == EventType.CROSS_ATTEMPT:
            crosses[e.team] += 1
            if (e.metadata or {}).get("cross"):
                genuine[e.team] += 1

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
            "cross": crosses[team],
            "genuine": genuine[team],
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
            a = agg[arm]
            a["n"] += 1
            a["clear"] += sum(x["team"] for x in r["rows"].values())
            a["top"] += max((x["top"] for x in r["rows"].values()), default=0)
            a["share"] += max((x["top_share"] for x in r["rows"].values()),
                              default=0.0)
            a["cross"] += r["cross"]
            a["genuine"] += sum(x["genuine"] for x in r["rows"].values())
            a["corner"] += r["corner"]
            a["aerial"] += r["aerial"]
            a["shots"] += r["shots"]
            a["gf"] += r["goals"][0]
            a["ga"] += r["goals"][1]
            a["xg"] += r["xg"][0] + r["xg"][1]
            a["cb"] += sum(x["pos"].get("CB", 0) for x in r["rows"].values())
            for k, v in r["probe"].items():
                probe_agg[arm][k] += v
            print(f"  [{arm:3s}] seed {seed}: {r['goals'][0]}-{r['goals'][1]}"
                  f"  xg {r['xg']}  poss {r['poss']}%  shots {r['shots']}"
                  f"  crosses {r['cross']} (genuine "
                  f"{sum(x['genuine'] for x in r['rows'].values())})"
                  f"  corners {r['corner']}  aerials {r['aerial']}"
                  f"  probe {r['probe']}", flush=True)
            for t, x in r["rows"].items():
                print(f"        {t:9s} clear {x['team']:2d}  "
                      f"top {x['top_name'] or '-':16s} {x['top']:2d}"
                      f" = {x['top_share']*100:4.0f}%  "
                      f"cross {x['cross']:2d}  pos {x['pos']}", flush=True)

    print("\n  --- means per match over the paired seeds ---", flush=True)
    for arm in args.arms:
        a = agg[arm]
        n = max(1, a["n"])
        tot = max(1, a["clear"])
        p = probe_agg[arm]
        print(f"  {arm:3s}: clear/team {a['clear']/(2*n):5.2f} | "
              f"CB share {100*a['cb']/tot:4.1f}% | "
              f"top man {a['top']/n:5.2f} | top share {100*a['share']/n:5.1f}% | "
              f"crosses {a['cross']/n:5.1f} (genuine {a['genuine']/n:4.1f}) | "
              f"corners {a['corner']/n:4.1f} | aerials {a['aerial']/n:5.1f} | "
              f"shots {a['shots']/n:5.1f} | xG {a['xg']/n:5.2f} | "
              f"goals {a['gf']}-{a['ga']}", flush=True)
        print(f"        probe zone {p['zone']} / intent {p['intent']} / "
              f"policy {p['policy']} / roll {p['roll']} / emit {p['emit']}"
              f"  (wide {p['wide']}, w80 {p['w80']}, w65 {p['w65']})",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
