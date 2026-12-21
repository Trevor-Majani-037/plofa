#!/usr/bin/env python
"""One-match probe for the defensive-vision / clearance-zone work.

Runs ONE match in this process (one process per match, per the determinism
rule) through tests/duel_audit.build_match and prints a compact JSON summary:
goals, xG, shots, throw-ins, corners, clearances (dest / body / site /
outcome distribution), GKs, and disposal counts.

Run:
    .venv\\Scripts\\python.exe tools\\diag\\_diag_def_vision_probe.py --seed 123
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from match_engine import EventType                       # noqa: E402
from duel_audit import build_match, HOME, AWAY            # noqa: E402
import perception                                        # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    engine, squads = build_match(args.seed)
    res = engine.simulate()
    tl = list(res.timeline)

    pos_of, team_of = {}, {}
    for team, sq in squads.items():
        for p in list(sq.get("starters", [])) + list(sq.get("substitutes", [])):
            pos_of[p.name] = p.position
            team_of[p.name] = team

    ev = Counter()
    dest = Counter()
    body = Counter()
    site = Counter()
    outcome = Counter()
    clear_by_pos = Counter()
    clear_by_player = Counter()
    meta_keys = Counter()
    zone_target = Counter()
    danger_vals = []
    for e in tl:
        ev[e.event_type.name] += 1
        if e.event_type == EventType.CLEARANCE:
            md = e.metadata if isinstance(e.metadata, dict) else {}
            dest[str(md.get("dest", "?"))] += 1
            body[str(md.get("clearance_type", md.get("body_part", "?")))] += 1
            site[str(md.get("site", "?"))] += 1
            outcome[str(e.outcome)] += 1
            zone_target[str(md.get("zone_target", "-"))] += 1
            try:
                danger_vals.append(float(md.get("def_danger")))
            except (TypeError, ValueError):
                pass
            clear_by_pos[pos_of.get(e.player, "?")] += 1
            clear_by_player[e.player] += 1
            for k in md:
                meta_keys[k] += 1

    per_team = {}
    for team in (HOME, AWAY):
        per_team[team] = {
            "clearances": sum(1 for e in tl if e.event_type == EventType.CLEARANCE
                              and e.team == team),
            "throw_ins": sum(1 for e in tl if e.event_type == EventType.THROW_IN
                             and e.team == team),
            "top_clearer": (
                lambda: (max(((n, c) for n, c in clear_by_player.items()
                              if team_of.get(n) == team), key=lambda kv: kv[1])
                         if any(team_of.get(n) == team for n in clear_by_player)
                         else (None, 0))
            )(),
        }

    out = {
        "seed": args.seed,
        "score": [int(res.home_goals), int(res.away_goals)],
        "xg": [round(float(res.home_xg), 2), round(float(res.away_xg), 2)],
        "shots": ev["SHOT_ON_TARGET"] + ev["SHOT_OFF_TARGET"] + ev["SHOT_BLOCKED"] + ev["GOAL"],
        "possession": round(float(res.home_possession_pct), 1),
        "events": {
            "CLEARANCE": ev["CLEARANCE"],
            "THROW_IN": ev["THROW_IN"],
            "CORNER_WON": ev["CORNER_WON"],
            "TACKLE_WON": ev["TACKLE_WON"],
            "TACKLE_LOST": ev["TACKLE_LOST"],
            "PRESS": ev["PRESS"],
            "PRESS_SUCCESS": ev["PRESS_SUCCESS"],
            "INTERCEPTION": ev["INTERCEPTION"],
            "BLOCK": ev["BLOCK"],
            "SAVE": ev["SAVE"],
            "GOAL": ev["GOAL"],
            "OWN_GOAL": ev["OWN_GOAL"],
            "PASS": ev["PASS"],
            "DISPOSSESSED": ev["DISPOSSESSED"],
        },
        "clearance_dest": dict(dest),
        "clearance_body": dict(body),
        "clearance_site": dict(site),
        "clearance_outcome": dict(outcome),
        "clear_by_pos": dict(clear_by_pos),
        "zone_target": dict(zone_target),
        "def_danger_mean": (round(sum(danger_vals) / len(danger_vals), 1)
                            if danger_vals else None),
        "actor_memory": dict(perception.ACTOR_MEMORY_PROBE),
        "per_team": per_team,
    }
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
