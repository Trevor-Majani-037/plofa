#!/usr/bin/env python
"""One-match runner for the defensive-ownership / contain gate.

ONE MATCH PER PROCESS (the determinism rule).  Arms:

    base      PLOFA_DEF_OWNERSHIP=0 PLOFA_DEF_CONTAIN=0   (legacy)
    own       PLOFA_DEF_OWNERSHIP=1 PLOFA_DEF_CONTAIN=0   (actor-owned)
    contain   PLOFA_DEF_OWNERSHIP=1 PLOFA_DEF_CONTAIN=1   (actor-owned + jockey)

Prints one JSON line: score, xG, shots, event census, ownership probe,
ownership metadata census, and the zero-sum duel ledger check.

Run:
    .venv\\Scripts\\python.exe tools/diag/_gate_def_ownership.py --arm base --seed 123
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

ARMS = {
    "base": {"PLOFA_DEF_OWNERSHIP": "0", "PLOFA_DEF_CONTAIN": "0"},
    "own": {"PLOFA_DEF_OWNERSHIP": "1", "PLOFA_DEF_CONTAIN": "0"},
    "contain": {"PLOFA_DEF_OWNERSHIP": "1", "PLOFA_DEF_CONTAIN": "1"},
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=tuple(ARMS), default="base")
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    for k, v in ARMS[args.arm].items():
        os.environ[k] = v

    from match_engine import EventType
    from duel_audit import build_match, HOME, AWAY
    from exporter import StatAccumulator
    import defensive_ownership as do

    do.reset_probe()
    engine, squads = build_match(args.seed)
    # Silence the engine's live commentary so stdout is a single JSON line.
    with contextlib.redirect_stdout(io.StringIO()):
        res = engine.simulate()
    tl = list(res.timeline)

    ev = Counter()
    own_events = 0
    own_resolved = 0
    own_mismatch = 0
    own_mismatch_by_type = Counter()
    own_by_type = Counter()
    # Events where the primary actor is the ATTACKER reacting to the defender
    # (a won foul, a successful dribble past him, a lost tackle): the owner is
    # stamped legitimately even though e.player is the attacker.
    attacker_side_types = {"FOUL_WON", "DRIBBLE_SUCCESS", "TACKLE_LOST",
                           "CORNER_WON"}
    contain_meta = 0
    for e in tl:
        ev[e.event_type.name] += 1
        md = e.metadata if isinstance(e.metadata, dict) else {}
        if "def_owner" in md:
            own_events += 1
            own_by_type[e.event_type.name] += 1
            if md.get("def_owner_resolved"):
                own_resolved += 1
            if (md.get("def_owner") and e.player != md.get("def_owner")
                    and e.event_type.name not in attacker_side_types):
                own_mismatch += 1
                own_mismatch_by_type[e.event_type.name] += 1
        if md.get("def_action") == "contain":
            contain_meta += 1

    acc = StatAccumulator(res, squads)
    duel = {}
    for team in (HOME, AWAY):
        g_att = g_won = a_att = a_won = 0
        for s in acc.stats.values():
            if s.get("team") != team:
                continue
            g_att += s.get("ground_duels_att", 0)
            g_won += s.get("ground_duels_won", 0)
            a_att += s.get("aerial_duels_att", 0)
            a_won += s.get("aerial_duels_won", 0)
        duel[team] = {
            "ground_att": g_att, "ground_won": g_won,
            "aerial_att": a_att, "aerial_won": a_won,
        }
    hg, ag = duel[HOME], duel[AWAY]
    zero_sum = {
        "ground_home_delta": hg["ground_won"] - (ag["ground_att"] - ag["ground_won"]),
        "ground_away_delta": ag["ground_won"] - (hg["ground_att"] - hg["ground_won"]),
        "aerial_home_delta": hg["aerial_won"] - (ag["aerial_att"] - ag["aerial_won"]),
        "aerial_away_delta": ag["aerial_won"] - (hg["aerial_att"] - hg["aerial_won"]),
    }

    out = {
        "arm": args.arm,
        "seed": args.seed,
        "score": [int(res.home_goals), int(res.away_goals)],
        "xg": [round(float(res.home_xg), 2), round(float(res.away_xg), 2)],
        "shots": (ev["SHOT_ON_TARGET"] + ev["SHOT_OFF_TARGET"]
                  + ev["SHOT_BLOCKED"] + ev["GOAL"]),
        "possession": round(float(res.home_possession_pct), 1),
        "events": {
            "PRESS": ev["PRESS"],
            "TACKLE_WON": ev["TACKLE_WON"],
            "TACKLE_LOST": ev["TACKLE_LOST"],
            "INTERCEPTION": ev["INTERCEPTION"],
            "CLEARANCE": ev["CLEARANCE"],
            "BLOCK": ev["BLOCK"],
            "FOUL_COMMITTED": ev["FOUL_COMMITTED"],
            "THROW_IN": ev["THROW_IN"],
            "CORNER_WON": ev["CORNER_WON"],
            "SAVE": ev["SAVE"],
            "GOAL": ev["GOAL"],
            "OWN_GOAL": ev["OWN_GOAL"],
            "PASS": ev["PASS"],
            "DISPOSSESSED": ev["DISPOSSESSED"],
            "GROUND_DUEL": ev["GROUND_DUEL"],
            "AERIAL_DUEL": ev["AERIAL_DUEL"],
            "BALL_RECOVERY": ev["BALL_RECOVERY"],
        },
        "ownership": {
            "probe": do.probe_snapshot(),
            "events_with_owner": own_events,
            "owner_resolved": own_resolved,
            "owner_mismatch": own_mismatch,
            "owner_mismatch_by_type": dict(own_mismatch_by_type),
            "by_type": dict(own_by_type),
            "contain_meta": contain_meta,
        },
        "duel": duel,
        "zero_sum": zero_sum,
    }
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
