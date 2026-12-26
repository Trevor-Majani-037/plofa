"""GATE: does the creator identity change Danso's creation output?

One match per process (the determinism rule: a second match in one process is
not reproducible).  Same seed, same squads, two arms:

    --arm off   Danso plays with the shared brains/CAM.json (today's season)
    --arm on    wire_danso() before kickoff (brains/danso_v9.json + mind)

Reports Danso's shipped-exporter line (``exporter.StatAccumulator``): passes,
progressive passes, through balls, switches, final-third passes, chances
created, shot assists, xA, shots and goals, plus the match score.

Run (one process per row, never two matches in one process)::

    .venv\\Scripts\\python.exe tools/diag/_gate_danso_creator.py --arm off --seed 123
    .venv\\Scripts\\python.exe tools/diag/_gate_danso_creator.py --arm on  --seed 123
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import date

import numpy as np

sys.path.insert(0, ".")

from exporter import StatAccumulator
from match_engine import MatchConfig, MatchEngine
from player_dna import SquadBuilder

import auto_run_match

DANSO = "Danso Potwemi"
HOME, AWAY = "Oxton", "Natrican"   # Danso is Natrican in 26/27


def build_match(seed: int, home: str = HOME, away: str = AWAY):
    """Oxton v Natrican with production souls, no season state."""
    random.seed(seed)
    np.random.seed(seed)
    loader = auto_run_match.get_loader()
    home_raw = loader.build_matchday_squad(home, availability=None)
    away_raw = loader.build_matchday_squad(away, availability=None)
    home_squad = SquadBuilder.build(
        team_name=home, starters=home_raw["starters"],
        substitutes=home_raw["substitutes"],
        team_superstars=home_raw["superstars"],
        set_piece_takers=home_raw["sp_takers"],
        soul_assignments=auto_run_match.SOUL_PLAYERS)
    away_squad = SquadBuilder.build(
        team_name=away, starters=away_raw["starters"],
        substitutes=away_raw["substitutes"],
        team_superstars=away_raw["superstars"],
        set_piece_takers=away_raw["sp_takers"],
        soul_assignments=auto_run_match.SOUL_PLAYERS)
    home_style = auto_run_match._resolve_team_profile(
        home, home_raw["formation"], True, None, "fluid_counter")
    away_style = auto_run_match._resolve_team_profile(
        away, away_raw["formation"], False, None, "attacking")
    config = MatchConfig(home_team=home, away_team=away,
                         match_date=date(2026, 9, 6), matchday=3,
                         season="26/27")
    engine = MatchEngine(config, home_style, away_style)
    engine.set_squad(home, home_squad["starters"], home_squad["substitutes"])
    engine.set_squad(away, away_squad["starters"], away_squad["substitutes"])
    return engine, {home: home_squad, away: away_squad}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("off", "on"), default="off")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--home", default=HOME)
    ap.add_argument("--away", default=AWAY)
    args = ap.parse_args()

    engine, squads = build_match(args.seed, args.home, args.away)
    flat = [p for sq in squads.values()
            for p in sq["starters"] + sq["substitutes"]]
    danso = next((p for p in flat if p.name in (DANSO, "Danso")), None)
    if danso is None:
        raise SystemExit(f"{DANSO} is not in the {args.home} v {args.away} squads")

    if args.arm == "on":
        from danso_the_chosen import wire_danso
        wire_danso(player=danso, train_if_missing=False)

    # Probe the through-ball branch: how often was it reached with a receiver,
    # and how often did the lane opportunity come out zero?  (The brain can
    # only attempt when tb_opportunity > 0.)
    tb_probe = {"calls": 0, "zero": 0, "sum": 0.0}
    pkr_probe = {"tb_calls": 0, "tb_none": 0}
    try:
        from event_chain import PossessionChain
        _orig_tbo = PossessionChain._through_ball_opportunity

        def _probe_tbo(*a, **kw):
            val = _orig_tbo(*a, **kw)
            tb_probe["calls"] += 1
            tb_probe["sum"] += float(val)
            if float(val) <= 0.0:
                tb_probe["zero"] += 1
            return val

        PossessionChain._through_ball_opportunity = staticmethod(_probe_tbo)

        _orig_pkr = PossessionChain._pick_receiver

        def _probe_pkr(*a, **kw):
            out = _orig_pkr(*a, **kw)
            if kw.get("preferred_positions"):
                pkr_probe["tb_calls"] += 1
                if out is None:
                    pkr_probe["tb_none"] += 1
            return out

        PossessionChain._pick_receiver = staticmethod(_probe_pkr)
    except Exception as exc:  # a probe must never fail the match
        print(f"tb probe unavailable: {exc}")

    result = engine.simulate()
    acc = StatAccumulator(result, squads)
    s = acc.stats.get(DANSO) or acc.stats.get(danso.name)
    if s is None:
        raise SystemExit(f"no exporter line for {DANSO}")

    intent_mix = {}
    intent_fate = {}
    intent_x = {}
    intent_receipt_x = {}
    tl = result.timeline
    for idx, ev in enumerate(tl):
        if getattr(ev, "player", "") not in (DANSO, danso.name):
            continue
        brain = (getattr(ev, "metadata", None) or {}).get("active_brain")
        if brain and brain.get("intent"):
            name = brain["intent"]
            intent_mix[name] = intent_mix.get(name, 0) + 1
            fate = intent_fate.setdefault(name, {})
            et = ev.event_type.name
            fate[et] = fate.get(et, 0) + 1
            ix = getattr(ev, "location_x", None)
            if ix is not None:
                intent_x.setdefault(name, []).append(round(float(ix), 1))
            # where the ball was received (the x the through-ball section
            # would act at), if this pass was completed
            for nxt in tl[idx + 1: idx + 4]:
                if nxt.event_type.name == "BALL_RECEIPT":
                    intent_receipt_x.setdefault(name, []).append(
                        round(float(nxt.location_x or 0.0), 1))
                    break

    keys = ("passes_attempted", "passes_completed", "progressive_passes",
            "through_balls_att", "through_balls_comp", "switches_of_play",
            "crosses_att", "passes_final_third", "passes_opp_box",
            "chances_created", "big_chances_created", "shot_assists", "xa",
            "shots_on_target", "shots_off_target", "shots_blocked_att",
            "goals", "assists", "touches", "turnovers")
    line = {k: s.get(k, 0) for k in keys}
    line["shots"] = (s.get("shots_on_target", 0) + s.get("shots_off_target", 0)
                     + s.get("shots_blocked_att", 0))
    out = {
        "arm": args.arm, "seed": args.seed,
        "score": f"{result.home_goals}-{result.away_goals}",
        "minute": s.get("minutes_played", 0),
        "intent_mix": intent_mix,
        "intent_fate": intent_fate,
        "intent_x": {k: {"n": len(v), "min": min(v), "median": sorted(v)[len(v) // 2],
                         "max": max(v)} for k, v in intent_x.items()},
        "intent_receipt_x": {k: {"n": len(v), "median": sorted(v)[len(v) // 2],
                                "gt50": sum(1 for q in v if q > 50)}
                             for k, v in intent_receipt_x.items()},
        "tb_probe": tb_probe,
        "pkr_probe": pkr_probe,
        "danso": line,
    }
    print("RESULT " + json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    main()
