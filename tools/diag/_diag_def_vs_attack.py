#!/usr/bin/env python
"""One-match probe: a very defensive team against a very attacking one.

Forces the profiles rather than trusting the club catalog:

    HOME  Oxton     PARK_THE_BUS    (low block, deep line, minimal press)
    AWAY  Natrican  ULTRA_ATTACKING (high line, high press, high tempo)

Runs ONE match in this process (one process per match, per the determinism
rule) and prints a compact JSON summary focused on the DEFENSIVE team's day:
goals conceded, shots/xG faced, saves, blocks, clearances (dest / zone
target), throw-ins, and the top clearer.

Run (A/B is the env gate, one process each):
    $env:PLOFA_DEF_VISION="1"; .venv\\Scripts\\python.exe tools\\diag\\_diag_def_vs_attack.py --seed 123
    $env:PLOFA_DEF_VISION="0"; .venv\\Scripts\\python.exe tools\\diag\\_diag_def_vs_attack.py --seed 123
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np                                        # noqa: E402
import random                                             # noqa: E402

import auto_run_match                                    # noqa: E402
from player_dna import SquadBuilder                        # noqa: E402
from match_engine import (MatchEngine, MatchState, MatchPhase, MatchConfig,
                          TeamProfile, TeamStyle, PlayingStyle, Intensity,
                          EventType)                          # noqa: E402

HOME, AWAY = "Oxton", "Natrican"
DEFENSIVE, ATTACKING = HOME, AWAY


def build_match(seed):
    random.seed(seed)
    np.random.seed(seed)
    loader = auto_run_match.get_loader()
    home_raw = loader.build_matchday_squad(HOME, availability=None)
    away_raw = loader.build_matchday_squad(AWAY, availability=None)
    home_squad = SquadBuilder.build(
        team_name=HOME, starters=home_raw["starters"],
        substitutes=home_raw["substitutes"],
        team_superstars=home_raw["superstars"],
        set_piece_takers=home_raw["sp_takers"],
        soul_assignments=auto_run_match.SOUL_PLAYERS)
    away_squad = SquadBuilder.build(
        team_name=AWAY, starters=away_raw["starters"],
        substitutes=away_raw["substitutes"],
        team_superstars=away_raw["superstars"],
        set_piece_takers=away_raw["sp_takers"],
        soul_assignments=auto_run_match.SOUL_PLAYERS)
    # Forced identities: a bus-parking low block vs a full-send attacking side.
    home_profile = TeamProfile(
        name=HOME, style=TeamStyle.PARK_THE_BUS,
        playing_style=PlayingStyle.LOW_BLOCK, intensity=Intensity.LOW)
    away_profile = TeamProfile(
        name=AWAY, style=TeamStyle.ULTRA_ATTACKING,
        playing_style=PlayingStyle.HIGH_PRESS, intensity=Intensity.VERY_HIGH)
    config = MatchConfig(home_team=HOME, away_team=AWAY,
                         match_date=date(2026, 9, 6), matchday=3,
                         season="26/27")
    state = MatchState()
    state.phase = MatchPhase.OPENING
    state.minute = 0
    state.match_clock_s = 0.0
    engine = MatchEngine(config, home_profile, away_profile)
    engine.state = state
    engine.set_squad(HOME, home_squad["starters"], home_squad["substitutes"])
    engine.set_squad(AWAY, away_squad["starters"], away_squad["substitutes"])
    return engine, {HOME: home_squad, AWAY: away_squad}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    engine, squads = build_match(args.seed)
    res = engine.simulate()
    tl = list(res.timeline)

    team_of = {}
    for team, sq in squads.items():
        for p in list(sq.get("starters", [])) + list(sq.get("substitutes", [])):
            team_of[p.name] = team

    ev = Counter()
    clear_by_player = Counter()
    clearance_dest = Counter()
    zone_target = Counter()
    danger_vals = []
    per_team = {HOME: Counter(), AWAY: Counter()}
    for e in tl:
        ev[e.event_type.name] += 1
        if e.team in per_team:
            per_team[e.team][e.event_type.name] += 1
        if e.event_type == EventType.CLEARANCE:
            md = e.metadata if isinstance(e.metadata, dict) else {}
            clearance_dest[str(md.get("dest", "?"))] += 1
            zone_target[str(md.get("zone_target", "-"))] += 1
            try:
                danger_vals.append(float(md.get("def_danger")))
            except (TypeError, ValueError):
                pass
            clear_by_player[e.player] += 1

    def top(team):
        best = ((n, c) for n, c in clear_by_player.items() if team_of.get(n) == team)
        pair = max(best, key=lambda kv: kv[1], default=(None, 0))
        return list(pair)

    out = {
        "seed": args.seed,
        "def_vision": os.environ.get("PLOFA_DEF_VISION", "1"),
        "score": [int(res.home_goals), int(res.away_goals)],
        "xg": [round(float(res.home_xg), 2), round(float(res.away_xg), 2)],
        "shots": ev["SHOT_ON_TARGET"] + ev["SHOT_OFF_TARGET"] + ev["SHOT_BLOCKED"] + ev["GOAL"],
        "possession": round(float(res.home_possession_pct), 1),
        "events": {
            "CLEARANCE": ev["CLEARANCE"],
            "THROW_IN": ev["THROW_IN"],
            "CORNER_WON": ev["CORNER_WON"],
            "BLOCK": ev["BLOCK"],
            "SAVE": ev["SAVE"],
            "INTERCEPTION": ev["INTERCEPTION"],
            "TACKLE_WON": ev["TACKLE_WON"],
            "GOAL": ev["GOAL"],
            "OWN_GOAL": ev["OWN_GOAL"],
        },
        "defensive_team": DEFENSIVE,
        "def_team_day": {
            "goals_conceded": int(res.away_goals),
            "shots_faced": per_team[ATTACKING]["SHOT_ON_TARGET"]
                          + per_team[ATTACKING]["SHOT_OFF_TARGET"]
                          + per_team[ATTACKING]["SHOT_BLOCKED"]
                          + per_team[ATTACKING]["GOAL"],
            "xg_faced": round(float(res.away_xg), 2),
            "saves": per_team[DEFENSIVE]["SAVE"],
            "blocks": per_team[DEFENSIVE]["BLOCK"],
            "clearances": per_team[DEFENSIVE]["CLEARANCE"],
            "throw_ins_won": per_team[ATTACKING]["THROW_IN"],
            "interceptions": per_team[DEFENSIVE]["INTERCEPTION"],
            "tackles_won": per_team[DEFENSIVE]["TACKLE_WON"],
            "top_clearer": top(DEFENSIVE),
        },
        "att_team_day": {
            "goals": int(res.away_goals),
            "shots": per_team[ATTACKING]["SHOT_ON_TARGET"]
                     + per_team[ATTACKING]["SHOT_OFF_TARGET"]
                     + per_team[ATTACKING]["SHOT_BLOCKED"]
                     + per_team[ATTACKING]["GOAL"],
            "xg": round(float(res.away_xg), 2),
            "corners": per_team[ATTACKING]["CORNER_WON"],
            "blocks_against": per_team[ATTACKING]["SHOT_BLOCKED"],
        },
        "clearance_dest": dict(clearance_dest),
        "zone_target": dict(zone_target),
        "def_danger_mean": (round(sum(danger_vals) / len(danger_vals), 1)
                            if danger_vals else None),
    }
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
