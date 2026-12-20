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
8. Engine wiring: the ladder target IS the base in-possession shape target
   (not a late blend), the per-tick cache follows `_offball_tick_seq` (the
   match clock is constant inside a live window), and a disarmed ladder
   leaves the shape target byte-identical.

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


# ── 8. match-engine wiring (base target + per-tick cache) ───────────────

def _match_engine():
    from datetime import date
    from match_engine import MatchEngine, MatchConfig

    def _squad(team):
        starters = [(f"{team} {pos} {i}", pos, specs, 26)
                    for i, (pos, specs) in enumerate(ROLES)]
        return SquadBuilder.build(team, starters)["starters"]

    config = MatchConfig(home_team="Home FC", away_team="Away FC",
                         match_date=date(2026, 9, 6), matchday=1)
    profile = TeamProfile(name="Home FC", style=TeamStyle.BALANCED,
                          playing_style=PlayingStyle.MIXED,
                          intensity=Intensity.MEDIUM)
    away_profile = TeamProfile(name="Away FC", style=TeamStyle.BALANCED,
                               playing_style=PlayingStyle.MIXED,
                               intensity=Intensity.MEDIUM)
    eng = MatchEngine(config, profile, away_profile)
    eng.set_squad("Home FC", _squad("Home FC"))
    eng.set_squad("Away FC", _squad("Away FC"))
    return eng


def _prep_engine(eng, ball_x=50.0, ball_y=34.0):
    pe = eng.position_engine
    eng.state.match_clock_s = 0.0
    eng.state.last_ball_x = ball_x
    eng.state.last_ball_y = ball_y
    eng.state.possession_team = "Home FC"
    eng.state.cross_active = False
    eng._ball_vx = eng._ball_vy = 0.0
    eng._on_ball_this_minute = set()
    eng._patrol = {}
    eng._chase_state = {}
    eng._minute_start_snapshot = {
        n: (pe.states[n].current_x, pe.states[n].current_y)
        for n in pe.team_rosters["Home FC"] + pe.team_rosters["Away FC"]}
    eng._ladder_cache.clear()
    eng._offball_tick_seq = 0
    return pe


def _mute_shape_preferences(eng, pe, monkeypatch):
    monkeypatch.setattr(eng, "_striker_runs", lambda *a, **k: {})
    monkeypatch.setattr(eng, "_rest_defence_violator", lambda *a, **k: None)
    monkeypatch.setattr(eng, "_striker_press_targets", lambda *a, **k: {})
    monkeypatch.setattr(pe, "depth_home_anchor_blend", lambda *a, **k: 0.0)
    monkeypatch.setattr(pe, "wide_stretch_blend", lambda *a, **k: 0.0)
    for meth in ("box_occupation", "midfielder_triangle_support",
                 "backline_build_up_support", "backline_spread_pressure",
                 "cover_target", "screen_target"):
        monkeypatch.setattr(pe, meth, lambda *a, **k: {})
    monkeypatch.setattr(pe, "live_spacing_redirect",
                        lambda team, cx, cy, tx, ty: (tx, ty))


def test_ladder_cache_tracks_offball_tick_not_frozen_clock(armed):
    """match_clock_s is constant through `_offball_run_ticks`; the ladder
    targets must still follow the ball tick by tick."""
    eng = _match_engine()
    pe = _prep_engine(eng)
    eng._offball_tick_seq = 1
    eng.state.match_clock_s = 12.0
    first = eng._possession_ladder_targets("Home FC", 50.0, 34.0)
    cb = next(n for n in pe.team_rosters["Home FC"]
              if pe.states[n].position == "CB")
    assert cb in first
    eng._offball_tick_seq = 2
    second = eng._possession_ladder_targets("Home FC", 60.0, 34.0)
    assert eng.state.match_clock_s == 12.0
    attacks_right = pe.team_attacks_right.get("Home FC", True)
    moved = 10.0 if attacks_right else -10.0
    assert second[cb][1] == pytest.approx(first[cb][1] + moved)


def test_ladder_target_is_the_base_in_possession_shape(armed, monkeypatch):
    eng = _match_engine()
    pe = _prep_engine(eng)
    _mute_shape_preferences(eng, pe, monkeypatch)
    cm = next(n for n in pe.team_rosters["Home FC"]
              if pe.states[n].position == "CM")
    st = pe.states[cm]
    st.current_x, st.current_y = 50.0, 34.0
    captured = {}

    def _cap(team, pname, tx, ty):
        captured["tx"], captured["ty"] = tx, ty
        return tx, ty

    monkeypatch.setattr(pe, "separated_target", _cap)
    eng._offball_tick_seq = 7
    entry = eng._possession_ladder_targets("Home FC", 50.0, 34.0)[cm]
    eng._offball_move_player(cm, "Home FC", 50.0, 34.0, True, 0.0, "", 0.1)
    assert captured["tx"] == pytest.approx(entry[1])
    assert captured["ty"] == pytest.approx(entry[2])
    # It is the base target, not a 0.55 blend from the formation anchor.
    base_x = st.home_x + (50.0 - st.home_x) * 0.14
    assert abs(entry[1] - base_x) > 1.0


def test_offball_target_identity_when_ladder_is_disarmed(monkeypatch):
    monkeypatch.setattr(PE, "POSSESSION_LADDER", False)
    eng = _match_engine()
    pe = _prep_engine(eng)
    _mute_shape_preferences(eng, pe, monkeypatch)
    cm = next(n for n in pe.team_rosters["Home FC"]
              if pe.states[n].position == "CM")
    st = pe.states[cm]
    st.current_x, st.current_y = 50.0, 34.0
    captured = {}

    def _cap(team, pname, tx, ty):
        captured["tx"], captured["ty"] = tx, ty
        return tx, ty

    monkeypatch.setattr(pe, "separated_target", _cap)
    import match_engine as ME
    fires_before = ME._LADDER_PROBE["fires"]
    eng._offball_move_player(cm, "Home FC", 50.0, 34.0, True, 0.0, "", 0.1)
    assert ME._LADDER_PROBE["fires"] == fires_before
    ax, ay = st.home_x, st.home_y
    assert captured["tx"] == pytest.approx(ax + (50.0 - ax) * 0.14)
    assert captured["ty"] == pytest.approx(ay + (34.0 - ay) * 0.07)
