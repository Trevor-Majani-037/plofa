"""Three-line discipline pins (2026-12-20).

Football shape is three depth rows (defence / midfield / attack), each holding
ONE depth and spreading across the width.  These pins cover the pure geometry
and the engine wiring:

1. Disarmed -> identity.
2. Cohesion pulls a member's target toward his own line's depth.
3. A short gap lifts the HIGHER line forward (the striker pin).
4. The lower line is never pushed back while its team has the ball.
5. The lift cascades: the front line rises when the midfield rises.
6. GK / unknown roles are untouched.
7. Engine wiring: armed, the CB's final target moves toward the back-line
   mean; disarmed it does not.  The mean is resolved in the ATTACKING frame
   and converted back to real coordinates.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_line_discipline.py -q
"""
from __future__ import annotations

from datetime import date

import pytest

import position_engine as PE
from position_engine import line_group_of, line_target_nx


@pytest.fixture
def armed(monkeypatch):
    monkeypatch.setattr(PE, "LINE_DISCIPLINE", True)


MEANS = {"BACK": 42.0, "MID": 48.0, "FRONT": 70.0}


# ── 1. identity ------------------------------------------------------------

def test_disarmed_is_identity(monkeypatch):
    monkeypatch.setattr(PE, "LINE_DISCIPLINE", False)
    assert line_target_nx("CB", 46.0, MEANS) == 46.0
    assert line_target_nx("ST", 60.0, MEANS) == 60.0


# ── 2. cohesion ------------------------------------------------------------

def test_cohesion_pulls_member_toward_his_line(armed):
    # BACK's gap to MID is 6 -> CB also gets the gap lift, so test the
    # cohesion on the line that has no line below it (BACK) by comparing
    # against the closed form.
    out = line_target_nx("CB", 46.0, MEANS)
    cohesion = 46.0 + (42.0 - 46.0) * PE.LINE_COHESION_W
    assert out == pytest.approx(cohesion)      # BACK has no lower line


# ── 3. the gap lifts the higher line (the pin) -----------------------------

def test_short_gap_lifts_the_higher_line(armed):
    out = line_target_nx("CM", 48.0, MEANS)    # MID is 6 m above BACK
    expect = 48.0 + (PE.LINE_MIN_GAP_M - 6.0) * PE.LINE_GAP_W
    assert out == pytest.approx(expect)


def test_lower_line_never_retreats(armed):
    out = line_target_nx("LB", 60.0, MEANS)
    assert out == pytest.approx(42.0 + (60.0 - 42.0) * (1.0 - PE.LINE_COHESION_W))


def test_front_line_rises_when_the_midfield_rises(armed):
    means = {"BACK": 30.0, "MID": 60.0, "FRONT": 62.0}
    out = line_target_nx("ST", 62.0, means)    # only 2 m above MID
    assert out == pytest.approx(
        62.0 + (PE.LINE_MIN_GAP_M - 2.0) * PE.LINE_GAP_W)


# ── 4. untouched roles -----------------------------------------------------

def test_gk_and_unknown_roles_untouched(armed):
    assert line_group_of("GK") is None
    assert line_target_nx("GK", 25.0, MEANS) == 25.0
    assert line_target_nx("NOBODY", 25.0, MEANS) == 25.0
    # a role whose line is absent from the means is left alone too
    assert line_target_nx("CM", 55.0, {"BACK": 40.0}) == 55.0


# ── 5. engine wiring -------------------------------------------------------

_ROLES = [("GK", []), ("CB", []), ("CB", []), ("LB", []), ("RB", []),
          ("CDM", []), ("CM", []), ("CAM", []), ("LW", []), ("RW", []),
          ("ST", [])]


def _engine(monkeypatch, armed_flag):
    import match_engine as ME
    from match_engine import (MatchEngine, MatchConfig, TeamProfile,
                              TeamStyle, PlayingStyle, Intensity)
    from player_dna import SquadBuilder

    monkeypatch.setattr(PE, "LINE_DISCIPLINE", armed_flag)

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
    # A deliberately broken back line: one line, four different depths.
    back = [n for n in pe.team_rosters["Home FC"]
            if pe.states[n].position in ("CB", "LB", "RB")]
    for n, x, y in zip(back, (40.0, 40.0, 44.0, 46.0),
                      (26.0, 42.0, 12.0, 56.0)):
        pe.states[n].current_x, pe.states[n].current_y = x, y
    mids = [n for n in pe.team_rosters["Home FC"]
            if pe.states[n].position in ("CDM", "CM", "CAM")]
    for n, x in zip(mids, (50.0, 52.0, 54.0)):
        pe.states[n].current_x = x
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
    captured = {}

    def _cap(team, pname, tx, ty):
        captured["tx"], captured["ty"] = tx, ty
        return tx, ty

    monkeypatch.setattr(pe, "separated_target", _cap)
    return eng, pe, captured


def _target_for(monkeypatch, armed_flag):
    eng, pe, captured = _engine(monkeypatch, armed_flag)
    cb = next(n for n in eng.position_engine.team_rosters["Home FC"]
              if eng.position_engine.states[n].position == "CB")
    eng._offball_move_player(cb, "Home FC", 50.0, 34.0, True, 0.0, "", 0.1)
    return captured["tx"]


def test_engine_applies_line_correction_only_when_armed(monkeypatch):
    off = _target_for(monkeypatch, False)
    on = _target_for(monkeypatch, True)
    back_mean = (40.0 + 40.0 + 44.0 + 46.0) / 4.0    # 42.5
    assert on == pytest.approx(off + (back_mean - off) * PE.LINE_COHESION_W)
    assert abs(on - off) > 0.5


def test_line_means_are_attacking_frame_and_grouped(monkeypatch):
    eng, pe, _ = _engine(monkeypatch, True)
    means = eng._line_means("Home FC")
    assert means["BACK"] == pytest.approx(42.5)
    assert means["MID"] == pytest.approx(52.0)
    # the same squad attacking LEFT mirrors every mean
    pe.team_attacks_right["Home FC"] = False
    eng._offball_tick_seq += 1
    mirrored = eng._line_means("Home FC")
    for g in ("BACK", "MID"):
        assert mirrored[g] == pytest.approx(PE.PITCH_X - means[g])


def test_runner_is_exempt_and_excluded_from_the_line(monkeypatch):
    """An overlapping fullback / a striker in behind is a DELIBERATE line
    break: he keeps his target, and he is not counted in the line's depth
    (otherwise his run would drag the holders upfield with him)."""
    def _targets(armed):
        eng, pe, captured = _engine(monkeypatch, armed)
        cbs = [n for n in pe.team_rosters["Home FC"]
               if pe.states[n].position == "CB"]
        eng._striker_runs = lambda *a, **k: {cbs[0]: (0.0, 90.0, 34.0, "mode")}
        out = {}
        for who in cbs:
            eng._offball_move_player(who, "Home FC", 50.0, 34.0, True,
                                     0.0, "", 0.1)
            out[who] = captured["tx"]
        return out

    off = _targets(False)
    on = _targets(True)
    names = sorted(off)
    runner, holder = names[0], names[1]
    assert on[runner] == pytest.approx(off[runner])
    hold_mean = (40.0 + 44.0 + 46.0) / 3.0     # the runner is excluded
    assert on[holder] == pytest.approx(
        off[holder] + (hold_mean - off[holder]) * PE.LINE_COHESION_W)
