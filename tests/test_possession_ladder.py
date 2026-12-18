"""Possession ladder pins (2026-12-17).

The ladder is a CHAIN relative to the carrier, not a set of home posts:

1. Disarmed -> identity (no target, no steers).
2. The band table is ordered: ST ahead of CAM ahead of CM ahead of the deep
   pair, and the wide rungs sit wider than the central ones.
3. Mirror invariance: the attacking frame is the only frame.
4. The offside line and the formation envelope are clamps, not suggestions.
5. Priority collapse: duplicates do not stack on one rung; an empty top band
   is taken from below.
6. Hysteresis: the chain is held until the carrier moves 6 m.
7. A real PositionEngine assigns every outfield man exactly once.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_possession_ladder.py -q
"""
from __future__ import annotations

import math

import pytest

import position_engine as PE
from position_engine import (
    LADDER_HYSTERESIS_M, PositionEngine, assign_ladder, ladder_targets,
)
from match_engine import (
    Intensity, PlayingStyle, TeamProfile, TeamStyle,
)
from player_dna import SquadBuilder


@pytest.fixture
def armed(monkeypatch):
    monkeypatch.setattr(PE, "POSSESSION_LADDER", True)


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


def _engine(team="Home FC", attacks_right=True):
    pe = PositionEngine()
    profile = TeamProfile(name=team, style=TeamStyle.BALANCED,
                          playing_style=PlayingStyle.MIXED,
                          intensity=Intensity.MEDIUM)
    starters = [(f"{team[:3]} {pos} {i}", pos, specs, 26)
                for i, (pos, specs) in enumerate(ROLES)]
    squad = SquadBuilder.build(team, starters)["starters"]
    pe.initialize_team(team, squad, profile, attacks_right=attacks_right)
    return pe, squad


# ── 1. identity ------------------------------------------------------------

def test_disarmed_is_identity(monkeypatch):
    monkeypatch.setattr(PE, "POSSESSION_LADDER", False)
    assert ladder_targets(50.0, 34.0, True, "ST") is None
    pe, _ = _engine()
    assert pe.possession_ladder("Home FC", 50.0, 34.0, True) == {}


# ── 2. band table ----------------------------------------------------------

def test_band_ordering(armed):
    c = (50.0, 34.0)
    xs = {r: ladder_targets(*c, True, r, home_y=34.0)[0]
          for r in ("ST", "CAM", "CM", "LB", "CDM", "CB")}
    assert xs["ST"] > xs["CAM"] > xs["CM"] > xs["CDM"] > xs["CB"]
    # the wide outlet sits ahead of the near support and beside the ball
    wing = ladder_targets(*c, True, "LW", home_y=6.0)
    assert wing[0] > xs["CM"]
    assert wing[1] == pytest.approx(6.0)


def test_gk_and_unknown_roles_have_no_band(armed):
    assert ladder_targets(50.0, 34.0, True, "GK") is None
    assert ladder_targets(50.0, 34.0, True, "NOBODY") is None


# ── 3. mirror invariance ---------------------------------------------------

def test_mirror_invariance(armed):
    a = ladder_targets(20.0, 40.0, True, "ST", home_y=34.0)
    b = ladder_targets(85.0, 40.0, False, "ST", home_y=34.0)
    assert a[0] == pytest.approx(PE.PITCH_X - b[0])
    assert a[1] == pytest.approx(b[1])


# ── 4. clamps --------------------------------------------------------------

def test_offside_line_is_respected(armed):
    tx, _ = ladder_targets(50.0, 34.0, True, "ST", offside_nx=60.0)
    assert tx == pytest.approx(59.0)


def test_cb_formation_envelope(armed):
    # A carrier camped in the final third must not drag the CB into it: the
    # formation slack and the CB ceiling both bind.
    tx, _ = ladder_targets(95.0, 34.0, True, "CB", formation_x=24.0)
    assert tx <= 54.0 + 1e-9
    assert tx <= PE._LADDER_RUNG_CAP[6] + 1e-9


# ── 5. the chain -----------------------------------------------------------

def test_priority_collapse_two_strikers():
    roles = ["GK", "CB", "CB", "LB", "RB", "CDM", "CM", "LW", "RW",
             "ST", "ST"]
    chain = assign_ladder(roles)
    assert chain[0] == [9]
    assert 10 not in chain[0]
    assert 10 in chain[1]         # the second striker drops to the 10 band


def test_empty_top_band_is_taken_from_below():
    roles = ["GK", "CB", "CB", "LB", "RB", "CDM", "CM", "CAM", "LW", "RW"]
    chain = assign_ladder(roles)
    assert chain[0] == [7]         # no striker -> the CAM holds the top band


def test_single_centre_mid_does_not_get_swallowed():
    roles = ["GK", "CB", "CB", "LB", "RB", "CDM", "CM", "CAM", "LW", "RW",
             "ST"]
    chain = assign_ladder(roles)
    assert 6 in chain[2]          # the CM keeps his own rung
    assert set(chain[3]) == {8, 9}  # the wingers keep the wide rungs


# ── 6. hysteresis ----------------------------------------------------------

def test_hysteresis_holds_until_six_metres(armed):
    pe, _ = _engine()
    team = "Home FC"
    pe.possession_ladder(team, 50.0, 34.0, True)
    held = pe._ladder_hold[team]
    assert held["cx"] == 50.0
    pe.possession_ladder(team, 50.0 + LADDER_HYSTERESIS_M - 1.0, 34.0, True)
    assert pe._ladder_hold[team]["cx"] == 50.0
    pe.possession_ladder(team, 50.0 + LADDER_HYSTERESIS_M + 1.0, 34.0, True)
    assert pe._ladder_hold[team]["cx"] == pytest.approx(
        50.0 + LADDER_HYSTERESIS_M + 1.0)


# ── 7. the engine ----------------------------------------------------------

def test_engine_assigns_every_outfield_man_once(armed):
    pe, squad = _engine()
    out = pe.possession_ladder("Home FC", 55.0, 34.0, True)
    outfield = {p.name for p in squad if p.position != "GK"}
    assert set(out) == outfield
    assert all(0.0 < blend <= 1.0 for blend, _, _ in out.values())


def test_engine_chain_is_ordered(armed):
    pe, squad = _engine()
    out = pe.possession_ladder("Home FC", 55.0, 34.0, True)
    by_pos = {}
    for p in squad:
        if p.name in out:
            by_pos.setdefault(p.position, []).append(out[p.name][1])
    st = max(by_pos["ST"])
    cam = max(by_pos["CAM"])
    cdm = max(by_pos["CDM"])
    cb = max(by_pos["CB"])
    assert st > cam > cdm > cb
