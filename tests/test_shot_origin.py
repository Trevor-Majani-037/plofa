"""PLOFA_SHOT_ORIGIN_V2 - a shot starts where the shooter stands.

THE DEFECT THIS FILE EXISTS FOR
-------------------------------
`AttackChain.generate()` computes the shot origin from the shooter's live
tracked position (the "state-bound origin"), then a hard-coded 30 % branch
("range settlement") overwrites it with a synthetic point 20-28 m from goal
and FORCES `"shoot"` - so `_select_action_from_position`, the geometry gate
that is supposed to decide whether a shot from there is even allowed, never
sees those shots. Measured consequence in the shot table: too many long
shots, too few box shots, low xG per shot.

WHAT IS PINNED
--------------
* the flag is OFF by default;
* with the flag OFF the settlement still happens (a shot origin in the
  synthetic 77-85 m band appears in a seed sweep) - so the ON assertion
  below is not vacuous;
* with the flag ON a tracked shooter's shot origin is never in that band:
  it is his position plus the small strike pocket.
"""
from __future__ import annotations

import os
import random
from datetime import date

from event_chain import ChainDispatcher
from match_engine import (
    EventType, MatchConfig, MatchEngine, SituationType,
    TeamProfile, TeamStyle, PlayingStyle, Intensity,
)
from player_dna import SquadBuilder

SHOT_TYPES = (
    EventType.SHOT_ON_TARGET, EventType.SHOT_OFF_TARGET,
    EventType.SHOT_BLOCKED, EventType.HIT_WOODWORK, EventType.GOAL,
)


def _build_engine(home_name="Home"):
    home = SquadBuilder.build(home_name, [
        ("GK", "GK", []), ("CB1", "CB", []), ("CB2", "CB", []), ("LB", "LB", []),
        ("RB", "RB", []), ("CDM", "CDM", ["anchor_man"]), ("CM1", "CM", []),
        ("CM2", "CM", []), ("LW", "LW", ["dribbler"]), ("ST", "ST", []),
        ("RW", "RW", ["grand_dribbler"]),
    ])
    away = SquadBuilder.build("Away", [
        ("AGK", "GK", []), ("A0", "CB", []), ("A1", "CB", []), ("A2", "CB", []),
        ("A3", "CB", []), ("A4", "CB", []), ("A5", "CM", []), ("A6", "CM", []),
        ("A7", "CM", []), ("A8", "ST", []), ("A9", "ST", []),
    ])
    cfg = MatchConfig(home_team=home_name, away_team="Away",
                      match_date=date(2026, 8, 16), matchday=1)
    hp = TeamProfile(home_name, TeamStyle.ROUTE_ONE, PlayingStyle.DIRECT,
                     Intensity.HIGH)
    ap = TeamProfile("Away", TeamStyle.TIKI_TAKA, PlayingStyle.POSSESSION,
                     Intensity.MEDIUM)
    eng = MatchEngine(cfg, hp, ap)
    eng.set_squad(home_name, home["starters"])
    eng.set_squad("Away", away["starters"])
    return eng


def _attack_shots(seed: int, flag, shooter_x: float = 90.0):
    """One direct AttackChain for the ST at `shooter_x`; returns (type, x)."""
    if flag is None:
        os.environ.pop("PLOFA_SHOT_ORIGIN_V2", None)
    else:
        os.environ["PLOFA_SHOT_ORIGIN_V2"] = flag
    try:
        random.seed(seed)
        eng = _build_engine()
        pe = eng.position_engine
        st = next(p for p in eng.active_players["Home"] if p.position == "ST")
        # Exact placement (the same trick as test_attacking_matrix._place):
        # record_touch would leave him near his home spot, and this test needs
        # a KNOWN tracked origin.
        state = pe.states.get(st.name)
        state.current_x, state.current_y = shooter_x, 34.0
        res = ChainDispatcher.attack(
            30, "Home", "Away",
            eng.active_players["Home"], eng.active_players["Away"],
            eng.home_profile, eng.away_profile,
            eng.state, SituationType.OPEN_PLAY,
            context_x=None, context_y=None,
            position_engine=pe, attacks_right=True,
            shooter_name="ST", assister_name="",
        )
        return [(e.event_type, round(float(e.location_x), 1))
                for e in res.events
                if e.event_type in SHOT_TYPES and e.player == "ST"]
    finally:
        os.environ.pop("PLOFA_SHOT_ORIGIN_V2", None)


def test_shot_origin_v2_is_off_by_default(monkeypatch):
    from event_chain import _shot_origin_v2_on
    monkeypatch.delenv("PLOFA_SHOT_ORIGIN_V2", raising=False)
    assert not _shot_origin_v2_on()
    monkeypatch.setenv("PLOFA_SHOT_ORIGIN_V2", "1")
    assert _shot_origin_v2_on()


def test_a_tracked_shooter_is_never_teleported_back_to_range():
    off, on = [], []
    for seed in range(25):
        off += _attack_shots(seed, None)
        on += _attack_shots(seed, "1")
    off_x = [x for _t, x in off]
    on_x = [x for _t, x in on]

    # Non-vacuity: the legacy arm really does settle shots at 20-28 m
    # (origin 77-85) even though the shooter stands at 90.
    assert any(x <= 86.0 for x in off_x), (
        f"no range-settled shot in the sweep - the test proves nothing: "
        f"{sorted(off_x)}")
    assert on_x, "the ON arm produced no shot at all"
    # The ON arm never leaves the shooter's real position (+ pocket).
    assert all(x >= 88.0 for x in on_x), sorted(on_x)
