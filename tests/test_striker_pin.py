"""Striker pin pins (2026-12-20).

In possession the striker holds the shoulder of the second-last opponent
(onside) instead of dropping to link.  These pins cover the pure geometry and
the engine wiring:

1. Disarmed -> identity.
2. A drop-to-link target is lifted to the onside pin depth (offside line - 1).
3. A run already above the floor (run in behind) is untouched.
4. The pin never stands a striker ahead of the ball: when the ball is deeper
   than the last defender, the floor is ball - 1.
5. Lateral y is untouched, and non-striker roles are untouched.
6. Mirror: attacking left produces the mirrored target.
7. Engine wiring: the ST's final target is lifted when armed and not when
   disarmed; a live run above the floor is left alone; out of possession the
   pin does nothing.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_striker_pin.py -q
"""
from __future__ import annotations

from datetime import date

import pytest

import position_engine as PE
from position_engine import striker_pin_target


@pytest.fixture
def armed(monkeypatch):
    monkeypatch.setattr(PE, "STRIKER_PIN", True)


# ── 1. identity ------------------------------------------------------------

def test_disarmed_is_identity(monkeypatch):
    monkeypatch.setattr(PE, "STRIKER_PIN", False)
    assert striker_pin_target("ST", 44.0, 30.0, 50.0, True, 85.0) == (44.0, 30.0)


# ── 2. the pin lifts a drop-to-link target ---------------------------------

def test_drop_to_link_lifted_to_onside_shoulder(armed):
    # hold-up target is ball - 6; the last line is at 85 -> pin 84
    tx, ty = striker_pin_target("ST", 44.0, 30.0, 50.0, True, 85.0)
    assert tx == pytest.approx(84.0)
    assert ty == 30.0


# ── 3. a run above the floor is untouched -----------------------------------

def test_run_in_behind_untouched(armed):
    # behind-run target sits beyond the line (line + 2)
    assert striker_pin_target("ST", 87.0, 30.0, 50.0, True, 85.0) == (87.0, 30.0)


# ── 4. never ahead of the ball ---------------------------------------------

def test_ball_deeper_than_line_sets_floor_at_ball(armed):
    # ball at 80, last line at 75 -> highest onside depth is 80 (level with ball)
    tx, ty = striker_pin_target("ST", 60.0, 30.0, 80.0, True, 75.0)
    assert tx == pytest.approx(79.0)


def test_no_line_information_floors_at_ball(armed):
    tx, _ = striker_pin_target("ST", 40.0, 30.0, 50.0, True, None)
    assert tx == pytest.approx(49.0)


# ── 5. role and y guard -----------------------------------------------------

def test_non_striker_roles_untouched(armed):
    for role in ("CB", "CM", "LW", "GK", "NOBODY"):
        assert striker_pin_target(role, 44.0, 30.0, 50.0, True, 85.0) == (44.0, 30.0)


def test_cf_is_pinned_like_st(armed):
    tx, _ = striker_pin_target("CF", 44.0, 30.0, 50.0, True, 85.0)
    assert tx == pytest.approx(84.0)


# ── 6. mirror ---------------------------------------------------------------

def test_mirror_is_exact(armed):
    # attacking LEFT at the mirrored coordinates -> mirrored target
    tx_r, _ = striker_pin_target("ST", 44.0, 30.0, 50.0, True, 85.0)
    tx_l, _ = striker_pin_target("ST", PE.PITCH_X - 44.0, 30.0,
                                 PE.PITCH_X - 50.0, False, 85.0)
    assert tx_l == pytest.approx(PE.PITCH_X - tx_r)


# ── 7. engine wiring --------------------------------------------------------

_ROLES = [("GK", []), ("CB", []), ("CB", []), ("LB", []), ("RB", []),
          ("CDM", []), ("CM", []), ("CAM", []), ("LW", []), ("RW", []),
          ("ST", [])]


def _engine(monkeypatch, armed_flag):
    import match_engine as ME
    from match_engine import (MatchEngine, MatchConfig, TeamProfile,
                              TeamStyle, PlayingStyle, Intensity)
    from player_dna import SquadBuilder

    monkeypatch.setattr(PE, "STRIKER_PIN", armed_flag)

    def squad(team):
        return SquadBuilder.build(team, [
            (f"{team} {p} {i}", p, s, 26)
            for i, (p, s) in enumerate(_ROLES)])["starters"]

    cfg = MatchConfig(home_team="Home FC", away_team="Away FC",
                      match_date=date(2026, 9, 6))
    prof = TeamProfile("Home FC", TeamStyle.BALANCED, PlayingStyle.MIXED,
                       Intensity.MEDIUM)
    aprof = TeamProfile("Away FC", TeamStyle.BALANCED, PlayingStyle.MIXED,
                        Intensity.MEDIUM)
    eng = MatchEngine(cfg, prof, aprof)
    eng.set_squad("Home FC", squad("Home FC"))
    eng.set_squad("Away FC", squad("Away FC"))
    pe = eng.position_engine
    for n in pe.team_rosters["Home FC"] + pe.team_rosters["Away FC"]:
        pe.states[n].current_x, pe.states[n].current_y = 50.0, 34.0
    # Away team shape: keeper 100, outfield last line 85, rest 70.
    away = pe.team_rosters["Away FC"]
    away_by_pos = {}
    for n in away:
        away_by_pos.setdefault(pe.states[n].position, []).append(n)
    for n in away_by_pos.get("GK", []):
        pe.states[n].current_x = 100.0
    for role in ("CB", "LB", "RB"):
        for n in away_by_pos.get(role, []):
            pe.states[n].current_x = 85.0
    for n in away:
        if pe.states[n].current_x == 50.0:
            pe.states[n].current_x = 70.0
    st_name = next(n for n in pe.team_rosters["Home FC"]
                   if pe.states[n].position == "ST")
    pe.states[st_name].current_x, pe.states[st_name].current_y = 70.0, 34.0
    eng.state.match_clock_s = 0.0
    eng.state.last_ball_x, eng.state.last_ball_y = 50.0, 34.0
    eng.state.cross_active = False
    eng._ball_vx = eng._ball_vy = 0.0
    eng._on_ball_this_minute = set()
    eng._patrol = {}
    eng._chase_state = {}
    eng._minute_start_snapshot = {
        n: (pe.states[n].current_x, pe.states[n].current_y)
        for n in pe.team_rosters["Home FC"] + pe.team_rosters["Away FC"]}
    eng._offball_tick_seq = 5
    monkeypatch.setattr(eng, "_rest_defence_violator", lambda *a, **k: None)
    monkeypatch.setattr(eng, "_striker_press_targets", lambda *a, **k: {})
    monkeypatch.setattr(pe, "depth_home_anchor_blend", lambda *a, **k: 0.0)
    monkeypatch.setattr(pe, "wide_stretch_blend", lambda *a, **k: 0.0)
    monkeypatch.setattr(pe, "defensive_anticipation_steer", lambda *a, **k: None)
    for meth in ("box_occupation", "midfielder_triangle_support",
                 "backline_build_up_support", "backline_spread_pressure",
                 "cover_target", "screen_target"):
        monkeypatch.setattr(pe, meth, lambda *a, **k: {})
    monkeypatch.setattr(pe, "live_spacing_redirect",
                        lambda team, cx, cy, tx, ty: (tx, ty))
    captured = {}

    def _cap(team, pname, tx, ty):
        captured["tx"], captured["ty"] = tx, ty
        return tx, ty

    monkeypatch.setattr(pe, "separated_target", _cap)
    return eng, pe, st_name, captured


def _st_target(monkeypatch, armed_flag, run_entry, has_ball=True):
    eng, pe, st_name, captured = _engine(monkeypatch, armed_flag)
    monkeypatch.setattr(eng, "_striker_runs",
                        lambda *a, **k: {st_name: run_entry})
    eng._offball_move_player(
        st_name, "Home FC", 50.0, 34.0, has_ball, 0.0, "", 0.1)
    return captured["tx"], captured["ty"]


def _st_step(monkeypatch, armed_flag, run_entry, has_ball=True):
    eng, pe, st_name, captured = _engine(monkeypatch, armed_flag)
    monkeypatch.setattr(eng, "_striker_runs",
                        lambda *a, **k: {st_name: run_entry})
    x0 = pe.states[st_name].current_x
    eng._offball_move_player(
        st_name, "Home FC", 50.0, 34.0, has_ball, 0.0, "", 0.1)
    return pe.states[st_name].current_x - x0


def test_engine_lifts_hold_target_only_when_armed(monkeypatch):
    hold = (0.30, 44.0, 34.0, "hold")
    off_tx, off_ty = _st_target(monkeypatch, False, hold)
    on_tx, on_ty = _st_target(monkeypatch, True, hold)
    assert off_tx < 80.0
    assert on_tx == pytest.approx(84.0)      # line 85 - 1 m
    assert on_ty == pytest.approx(off_ty)


def test_engine_leaves_a_run_above_the_floor_alone(monkeypatch):
    behind = (1.0, 90.0, 34.0, "behind")
    off_tx, _ = _st_target(monkeypatch, False, behind)
    on_tx, _ = _st_target(monkeypatch, True, behind)
    assert on_tx == pytest.approx(off_tx)
    assert on_tx == pytest.approx(90.0)


def test_engine_does_not_pin_out_of_possession(monkeypatch):
    hold = (0.30, 44.0, 34.0, "hold")
    off_tx, _ = _st_target(monkeypatch, False, hold, has_ball=False)
    on_tx, _ = _st_target(monkeypatch, True, hold, has_ball=False)
    assert on_tx == pytest.approx(off_tx)


def test_engine_pinned_striker_runs_not_jogs(monkeypatch):
    # Target floor alone left the striker ~30 m short: the generic ladder
    # trots (~1.8 m/s -> 0.18 m per 0.1 s tick).  The pin must drive him at
    # the run floor (0.72 * 7 m/s -> ~0.50 m per tick) until he arrives.
    hold = (0.30, 44.0, 34.0, "hold")
    jog_step = _st_step(monkeypatch, False, hold)
    pin_step = _st_step(monkeypatch, True, hold)
    assert abs(jog_step) < 0.25
    assert pin_step >= 0.45
