"""Clearance concentration + second-ball + box occupation + cross option.

Four levers, four pins:

1. `_pick_defender` for a clearance concentrates on the defensive unit and
   weights the aerial/clearance attributes and the ball's channel — it does
   NOT let the nearest attacker win by default.
2. A clearance pick falls back to the nearest man when NO defensive-unit
   player is within reach (nobody else to do it).
3. `PositionEngine.box_occupation` puts the striker/wingers in the box BEFORE
   a delivery (the cross detector needs a body to aim at).
4. A box target is valued on the DELIVERY lane, not the ground corridor: a
   cross is lofted over the men in the lane.
"""
from __future__ import annotations

import math
import random
from types import SimpleNamespace

import pytest

import attacking_matrix as AM
from event_chain import DefensiveChain
from match_engine import (
    TeamProfile, TeamStyle, PlayingStyle, Intensity,
)
from player_dna import SquadBuilder
from position_engine import PositionEngine


ROLES = [
    ("GK", ["sweeper_keeper"]),
    ("CB", ["stopper_defender"]),
    ("CB", ["ball_playing_cb"]),
    ("LB", ["aggressive_fullback"]),
    ("RB", ["overlapping_fullback"]),
    ("CDM", ["anchor_man"]),
    ("CM", ["engine"]),
    ("CAM", ["creator"]),
    ("LW", ["winger"]),
    ("RW", ["winger"]),
    ("ST", ["fox_in_box"]),
]


def _squad(team="Home FC"):
    starters = [(f"{team[:3]} {pos} {i}", pos, specs, 26)
                for i, (pos, specs) in enumerate(ROLES)]
    return SquadBuilder.build(team, starters)["starters"]


def _engine(team="Home FC", attacks_right=True):
    pe = PositionEngine()
    profile = TeamProfile(name=team, style=TeamStyle.BALANCED,
                          playing_style=PlayingStyle.MIXED,
                          intensity=Intensity.MEDIUM)
    squad = _squad(team)
    pe.initialize_team(team, squad, profile, attacks_right=attacks_right)
    return pe, squad


def _at(pe, squad, pos, x, y):
    """Place one player of `pos` at (x, y); return his name."""
    p = next(p for p in squad if p.position == pos)
    st = pe.states[p.name]
    st.current_x, st.current_y = x, y
    return p.name


def test_clearance_weight_prefers_the_defensive_unit():
    squad = _squad()
    cb = next(p for p in squad if p.position == "CB")
    fb = next(p for p in squad if p.position == "LB")
    cdm = next(p for p in squad if p.position == "CDM")
    st = next(p for p in squad if p.position == "ST")

    w_cb = DefensiveChain._clearance_pick_weight(cb, 34.0)
    w_cdm = DefensiveChain._clearance_pick_weight(cdm, 34.0)
    w_fb = DefensiveChain._clearance_pick_weight(fb, 34.0)
    w_st = DefensiveChain._clearance_pick_weight(st, 34.0)
    assert w_cb > w_cdm > w_fb > w_st
    # The unit is not a rounding error: an attacker must not be a coin flip.
    assert w_cb > 5.0 * w_st


def test_clearance_weight_responds_to_aerial_and_clearances():
    squad = _squad()
    good = next(p for p in squad if p.position == "CB")
    poor = next(p for p in squad if p.position == "CB" and p is not good)
    for p, val in ((good, 99.0), (poor, 10.0)):
        p.dna.physical.jumping = val
        p.dna.technical.heading = val
        p.dna.mental.bravery = val
        p.dna.defending.clearances = val
    assert (DefensiveChain._clearance_pick_weight(good, 34.0)
            > 2.0 * DefensiveChain._clearance_pick_weight(poor, 34.0))


def test_clearance_weight_is_zonal():
    """Central balls favour the CBs; flank balls favour the full-backs."""
    squad = _squad()
    cb = next(p for p in squad if p.position == "CB")
    fb = next(p for p in squad if p.position == "LB")
    central = (DefensiveChain._clearance_pick_weight(cb, 34.0)
               / DefensiveChain._clearance_pick_weight(fb, 34.0))
    flank = (DefensiveChain._clearance_pick_weight(cb, 4.0)
             / DefensiveChain._clearance_pick_weight(fb, 4.0))
    assert central > flank


def test_clearance_pick_never_hands_it_to_a_nearer_attacker():
    pe, squad = _engine()
    # A CB in reach (5 m) and a striker standing ON the ball (0.5 m).
    _at(pe, squad, "CB", 90.0, 34.0)
    st_name = _at(pe, squad, "ST", 90.5, 34.5)
    random.seed(7)
    winners = set()
    for _ in range(200):
        d = DefensiveChain._pick_defender(
            squad, "clearance", position_engine=pe, x=90.0, y=34.0)
        winners.add(d.name)
    assert st_name not in winners, (
        "the striker took a clearance while a CB was in reach")
    assert all(any(p.name == w and p.position == "CB" for p in squad)
               for w in winners)


def test_clearance_pick_falls_back_to_the_nearest_man_when_the_unit_is_absent():
    pe, squad = _engine()
    # Nobody in the defensive unit is anywhere near the ball.
    for p in squad:
        st = pe.states[p.name]
        st.current_x, st.current_y = 30.0, 34.0
    st_name = _at(pe, squad, "ST", 91.0, 34.0)
    random.seed(7)
    winners = {DefensiveChain._pick_defender(
        squad, "clearance", position_engine=pe, x=90.0, y=34.0).name
        for _ in range(100)}
    assert winners == {st_name}


def test_clearance_concentration_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("PLOFA_CLEAR_CONC", "0")
    pe, squad = _engine()
    _at(pe, squad, "CB", 90.0, 34.0)
    st_name = _at(pe, squad, "ST", 90.5, 34.5)
    random.seed(7)
    winners = {DefensiveChain._pick_defender(
        squad, "clearance", position_engine=pe, x=90.0, y=34.0).name
        for _ in range(200)}
    # The old flat 3.5/0.8 pick lets the nearer man win sometimes.
    assert st_name in winners


# ── SECOND-BALL CLEARANCE SITE ───────────────────────────────────────────

def _minimal_engine():
    from datetime import date
    from match_engine import MatchEngine, MatchConfig
    config = MatchConfig(home_team="Home FC", away_team="Away FC",
                         match_date=date(2026, 9, 6))
    home = TeamProfile(name="Home FC", style=TeamStyle.BALANCED,
                       playing_style=PlayingStyle.MIXED,
                       intensity=Intensity.MEDIUM)
    away = TeamProfile(name="Away FC", style=TeamStyle.BALANCED,
                       playing_style=PlayingStyle.MIXED,
                       intensity=Intensity.MEDIUM)
    eng = MatchEngine(config, home, away)
    eng.set_squad("Home FC", _squad("Home FC"))
    eng.set_squad("Away FC", _squad("Away FC"))
    return eng


def test_second_ball_fires_only_when_the_defence_wins_it_in_the_box(monkeypatch):
    monkeypatch.setenv("PLOFA_SECOND_BALL", "1")
    monkeypatch.setenv("PLOFA_BOX_OCCUPY", "0")
    import match_engine as _me
    monkeypatch.setattr(_me.random, "random", lambda: 0.0)   # always fire
    eng = _minimal_engine()
    calls = []
    monkeypatch.setattr(eng, "_defensive_act_at",
                        lambda *a, **k: calls.append((a, k)) or False)

    # Away defends the right-hand goal (attacks_right=True means the ATTACKER
    # attacks right, so the defender's own box is high x).
    # Defence won it inside its own box -> the site fires.
    assert eng._maybe_second_ball_clearance(
        10, 95.0, 34.0, "Away FC", "Home FC", "Away FC", [], [], True) is False
    assert len(calls) == 1
    assert calls[0][1]["site"] == "second_ball"
    assert calls[0][1]["fallback"] == "clearance"

    # Attacker won the loose ball -> no clearance.
    assert eng._maybe_second_ball_clearance(
        11, 95.0, 34.0, "Home FC", "Home FC", "Away FC", [], [], True) is False
    assert len(calls) == 1

    # Defence won it, but in midfield -> no clearance.
    assert eng._maybe_second_ball_clearance(
        12, 55.0, 34.0, "Away FC", "Home FC", "Away FC", [], [], True) is False
    assert len(calls) == 1

    # A long-range shot saved at the goal mouth is NOT a box scramble.
    assert eng._maybe_second_ball_clearance(
        13, 100.0, 34.0, "Away FC", "Home FC", "Away FC", [], [], True,
        shot_from_box=False) is False
    assert len(calls) == 1


def test_second_ball_site_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("PLOFA_SECOND_BALL", "0")
    eng = _minimal_engine()
    calls = []
    monkeypatch.setattr(eng, "_defensive_act_at",
                        lambda *a, **k: calls.append(a) or False)
    eng._maybe_second_ball_clearance(
        10, 95.0, 34.0, "Away FC", "Home FC", "Away FC", [], [], True)
    assert calls == []


# ── BOX OCCUPATION ───────────────────────────────────────────────────────

def _box(attacks_right=True):
    return (83.0, 105.0) if attacks_right else (0.0, 22.0)


def test_box_occupation_puts_striker_and_wingers_in_the_box():
    pe, squad = _engine(attacks_right=True)
    targets = pe.box_occupation("Home FC", ball_x=80.0, ball_y=8.0,
                                has_ball=True, attacks_right=True)
    assert targets, "wide final third must produce box targets"
    lo, hi = _box(True)
    for pos in ("ST", "LW", "RW"):
        name = next(p.name for p in squad if p.position == pos)
        assert name in targets, f"{pos} did not crash the box"
        _, tx, ty = targets[name]
        assert lo - 12.0 <= tx <= hi, f"{pos} target x {tx} is not the box"
        assert 22.0 <= ty <= 46.0, f"{pos} target y {ty} is not the goal mouth"


def test_box_occupation_is_mirrored_for_a_left_attacking_side():
    pe, squad = _engine(attacks_right=False)
    targets = pe.box_occupation("Home FC", ball_x=25.0, ball_y=60.0,
                                has_ball=True, attacks_right=False)
    name = next(p.name for p in squad if p.position == "ST")
    _, tx, ty = targets[name]
    assert tx < 22.0 and 22.0 <= ty <= 46.0


def test_box_occupation_is_gated():
    pe, squad = _engine()
    # Central ball in the final third: no crossing situation.
    assert pe.box_occupation("Home FC", 80.0, 34.0, True, True) == {}
    # Deep ball on the flank: no crossing situation.
    assert pe.box_occupation("Home FC", 50.0, 8.0, True, True) == {}
    # Out of possession: the box crash is an attacking shape.
    assert pe.box_occupation("Home FC", 80.0, 8.0, False, True) == {}


def test_box_occupation_starts_in_the_attacking_half_not_the_final_third():
    """The run must begin while the winger is still carrying up the line.

    Measured: with a final-third-only trigger the ball reached x=80 with the
    whole forward line 40 m behind it, so occupancy at the moment of the
    pass decision was 0. A pass covers 40 m in ~2 s; a runner needs 7-8 s.
    """
    pe, squad = _engine()
    assert pe.box_occupation("Home FC", 60.0, 8.0, True, True), \
        "a wide ball in the attacking half must already start the box run"


# ── CROSS OPTION ─────────────────────────────────────────────────────────

class _FakePE:
    """Minimal `position_engine` for the lane helpers."""

    def __init__(self, positions):
        self._p = positions

    def get_position(self, name):
        return self._p[name]


def _defender(name, x, y):
    return SimpleNamespace(name=name, position="CB", current_x=x, current_y=y)


def test_a_cross_is_not_judged_by_the_ground_corridor():
    """The pin: a defender in the FLIGHT PATH blocks a ground pass (lane 0)
    but does not block a lofted delivery."""
    # Midway along the (80,8) -> (94,34) corridor: on the ground line.
    pe = _FakePE({"Marker": (87.0, 21.0)})
    defenders = [_defender("Marker", 87.0, 21.0)]
    ground = AM.lane_clearance(80.0, 8.0, 94.0, 34.0, defenders, pe)
    assert ground == 0.0, "a defender in the corridor must block the ground pass"
    assert AM._delivery_lane(80.0, 8.0, defenders, pe) == 1.0, (
        "a defender 14 m from the carrier cannot block the cross")


def test_a_defender_on_top_of_the_carrier_blocks_the_delivery():
    pe = _FakePE({"Presser": (80.9, 8.5)})
    defenders = [_defender("Presser", 80.9, 8.5)]
    lane = AM._delivery_lane(80.0, 8.0, defenders, pe)
    assert lane < 0.30, f"a man on top of the carrier must close the cross, got {lane}"


def test_cross_delivery_geometry_matches_the_detector():
    # Wide attacking third -> penalty spot is a cross.
    assert AM._cross_delivery(80.0, 8.0, 94.0, 34.0, True)
    # Central carrier -> box is not a cross.
    assert not AM._cross_delivery(80.0, 34.0, 94.0, 34.0, True)
    # Wide but in the defensive half is not a cross.
    assert not AM._cross_delivery(30.0, 8.0, 94.0, 34.0, True)
    # Wide attacking third but the target is outside the box.
    assert not AM._cross_delivery(80.0, 8.0, 80.0, 20.0, True)
    # Mirrored for a left-attacking side.
    assert AM._cross_delivery(25.0, 60.0, 11.0, 34.0, False)

