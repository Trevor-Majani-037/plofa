"""Defensive vision tests (2026-12-18).

  1. DNA is a real read rating: 90 > 80 > 67, and a keeper reads through
     his keeper attributes.
  2. A blind defender (ball behind him) works from his last-known ball,
     not the true one, and UNDER-estimates a real threat near his goal.
  3. A defender facing the ball sees it.
  4. The read mirrors: the same geometry at the other end gives the same
     danger and the same own-goal orientation.
  5. The read is deterministic for the same setup.
  6. Clearance targets: high danger -> touchline, low danger -> upfield,
     and a better reader finds the touchline more often under pressure
     while keeping the ball in play more often when calm.
  7. `_clearance_destination` honours the target (touchline side included).
  8. A touchline clearance queues a throw-in for the attacking team.
  9. Keeper positioning mirrors for the left-hand goal.
 10. The PositionEngine proxy is weak-referenceable (track memory survives).

Run:  .venv/Scripts/python.exe -m pytest tests/test_defensive_vision.py -q
"""
from __future__ import annotations

import random
import weakref
from types import SimpleNamespace

import pytest

import defensive_vision as dv
from event_chain import (DefensiveChain, GoalkeeperEngine, EventType,
                         SetPieceChain)
from match_engine import MatchState, MatchPhase


# ─────────────────────────────────────────────
# Fakes
# ─────────────────────────────────────────────

def _mental(v=50.0):
    return SimpleNamespace(
        anticipation=v, decisions=v, positioning=v, composure=v,
        concentration=v, geometric_awareness=v, vision=v,
        bravery=v, work_rate=v, aggression=v,
    )


def _tendencies(v=50.0):
    return SimpleNamespace(
        presses_high=v / 100.0, slide_tackle_aggression=v / 100.0,
        tackles_aggressively=v / 100.0, plays_safe=v / 100.0)


def _dna_def(v=60.0, mental=None, aerial=None):
    return SimpleNamespace(
        defending=SimpleNamespace(
            tackling=v, marking=v, interceptions=v, blocking=v,
            clearances=v),
        mental=mental or _mental(v),
        tendencies=_tendencies(v),
        aerial_dominance=v if aerial is None else aerial,
        physical=SimpleNamespace(stamina=80.0, jumping=v, acceleration=v,
                                 pace=v),
        gk_attrs=SimpleNamespace(
            positioning_gk=v, sweeping=v, reflexes=v, handling=v,
            communication=v, diving=v, aerial_gk=v),
        preferred_foot="right",
    )


def _dna_gk(v=60.0, mental=None):
    return SimpleNamespace(
        defending=SimpleNamespace(
            tackling=v, marking=v, interceptions=v, blocking=v,
            clearances=v),
        mental=mental or _mental(v),
        tendencies=_tendencies(v),
        aerial_dominance=v,
        physical=SimpleNamespace(stamina=80.0, jumping=v, acceleration=v,
                                 pace=v),
        gk_attrs=SimpleNamespace(
            positioning_gk=v, sweeping=v, reflexes=v, handling=v,
            communication=v, diving=v, aerial_gk=v),
        preferred_foot="right",
    )


def _player(name="Marcus Bell", position="CB", dna=None):
    return SimpleNamespace(name=name, position=position,
                           dna=dna if dna is not None else _dna_def(70.0),
                           team_name="Home FC")


class _PE:
    """Minimal PositionEngine: states, rosters, own attacking direction."""

    def __init__(self):
        self.states = {}
        self.team_rosters = {}
        self.team_attacks_right = {}

    def place(self, team, name, x, y, position="CB"):
        self.states[name] = SimpleNamespace(
            current_x=x, current_y=y, position=position,
            velocity_x=0.0, velocity_y=0.0)
        self.team_rosters.setdefault(team, []).append(name)

    def get_position(self, name):
        st = self.states[name]
        return st.current_x, st.current_y


# ─────────────────────────────────────────────
# 1. DNA -> read rating
# ─────────────────────────────────────────────

def test_read_rating_orders_by_dna():
    elite = _player("Elite", dna=_dna_def(90.0))
    good = _player("Good", dna=_dna_def(80.0))
    weak = _player("Weak", dna=_dna_def(67.0))
    r90, r80, r67 = (dv.read_rating(p) for p in (elite, good, weak))
    assert r90 > r80 > r67
    assert abs(r90 - 90.0) < 0.5 and abs(r67 - 67.0) < 0.5


def test_read_rating_goalkeeper_uses_keeper_attributes():
    elite_gk = _player("K1", position="GK", dna=_dna_gk(90.0))
    weak_gk = _player("K2", position="GK", dna=_dna_gk(67.0))
    assert dv.is_goalkeeper(elite_gk)
    assert dv.read_rating(elite_gk) > dv.read_rating(weak_gk)
    # The keeper path weights the keeper group; the outfield path weights the
    # defending group.  The same mental drop costs each a DIFFERENT amount.
    gk_hi = dv.read_rating(_player("K", position="GK", dna=_dna_gk(70.0, mental=_mental(90.0))))
    gk_lo = dv.read_rating(_player("K", position="GK", dna=_dna_gk(70.0, mental=_mental(20.0))))
    cb_hi = dv.read_rating(_player("C", position="CB", dna=_dna_def(70.0, mental=_mental(90.0))))
    cb_lo = dv.read_rating(_player("C", position="CB", dna=_dna_def(70.0, mental=_mental(20.0))))
    assert abs((gk_hi - gk_lo) - (cb_hi - cb_lo)) > 1.0


def test_missing_dna_is_population_default():
    assert dv.read_rating(SimpleNamespace(name="X", position="CB", dna=None)) == 50.0


# ─────────────────────────────────────────────
# 2-5. Own eyes
# ─────────────────────────────────────────────

def test_blind_defender_underestimates_real_threat():
    pe = _PE()
    pe.team_attacks_right["Home FC"] = True     # own goal at x=0
    pe.place("Home FC", "Marcus Bell", 50.0, 34.0)
    man = _player()

    # First touch: ball in front, seen, memory established.
    front = dv.perceive_defensive_threat(
        pe, man, "Home FC", 62.0, 34.0, 10.0, attacks_right=True)
    assert front.visible

    # Next instant: the ball is 30 m BEHIND him and 20 m from his goal.
    read = dv.perceive_defensive_threat(
        pe, man, "Home FC", 20.0, 34.0, 10.02, attacks_right=True)
    assert read.visible is False
    # He acts on memory (the old ball), not on the true position.
    assert abs(read.perceived_x - 20.0) > 15.0
    # A threat he cannot see is under-estimated relative to the truth.
    from threat_engine import assess
    true_level = assess(20.0, 34.0, 0.0).level
    assert read.danger < true_level


def test_facing_defender_sees_the_ball():
    pe = _PE()
    pe.team_attacks_right["Home FC"] = True
    pe.place("Home FC", "Marcus Bell", 50.0, 34.0)
    read = dv.perceive_defensive_threat(
        pe, _player(), "Home FC", 62.0, 30.0, 10.0, attacks_right=True)
    assert read.visible is True
    assert abs(read.perceived_x - 62.0) < 6.0


def test_read_mirrors_across_ends(monkeypatch):
    monkeypatch.setattr(dv, "_read_noise", lambda *a, **k: (0.0, 0.0))
    man = _player()

    right = _PE()
    right.team_attacks_right["Home FC"] = True
    right.place("Home FC", "Marcus Bell", 50.0, 34.0)
    r_read = dv.perceive_defensive_threat(
        right, man, "Home FC", 70.0, 30.0, 10.0, attacks_right=True)

    left = _PE()
    left.team_attacks_right["Home FC"] = False
    left.place("Home FC", "Marcus Bell", 55.0, 34.0)
    l_read = dv.perceive_defensive_threat(
        left, man, "Home FC", 35.0, 30.0, 10.0, attacks_right=False)

    assert r_read.own_goal_x == 0.0 and l_read.own_goal_x == 105.0
    assert abs(r_read.distance_from_goal - l_read.distance_from_goal) < 1e-6
    assert abs(r_read.danger - l_read.danger) < 1e-6


def test_read_is_deterministic():
    def run():
        pe = _PE()
        pe.team_attacks_right["Home FC"] = True
        pe.place("Home FC", "Marcus Bell", 50.0, 34.0)
        return dv.perceive_defensive_threat(
            pe, _player(), "Home FC", 30.0, 40.0, 10.0, attacks_right=True)

    a, b = run(), run()
    assert (a.perceived_x, a.perceived_y, a.danger, a.perception_mult) == \
        (b.perceived_x, b.perceived_y, b.danger, b.perception_mult)


# ─────────────────────────────────────────────
# 6-8. Clearance targets
# ─────────────────────────────────────────────

def test_clearance_target_high_danger_is_touchline():
    t = dv.clearance_target(_player(dna=_dna_def(90.0)), 0.0, 90.0, 40.0)
    assert t.zone == "touchline"
    assert t.touchline_y == 68.0
    assert t.touchline_prob > 0.4


def test_clearance_target_low_danger_is_upfield():
    t = dv.clearance_target(_player(dna=_dna_def(90.0)), 0.0, 10.0, 20.0)
    assert t.zone == "upfield"
    assert t.touchline_y == 0.0
    high = dv.clearance_target(_player(dna=_dna_def(90.0)), 0.0, 90.0, 20.0)
    assert t.touchline_prob < high.touchline_prob


def test_better_reader_finds_touchline_more_under_pressure_and_less_when_calm():
    elite = dv.clearance_target(_player(dna=_dna_def(90.0)), 0.0, 90.0, 34.0)
    weak = dv.clearance_target(_player(dna=_dna_def(67.0)), 0.0, 90.0, 34.0)
    assert elite.touchline_prob > weak.touchline_prob
    elite_calm = dv.clearance_target(_player(dna=_dna_def(90.0)), 0.0, 10.0, 34.0)
    weak_calm = dv.clearance_target(_player(dna=_dna_def(67.0)), 0.0, 10.0, 34.0)
    assert elite_calm.touchline_prob < weak_calm.touchline_prob


def test_clearance_destination_honours_target():
    target = dv.ClearanceTarget(
        zone="touchline", touchline_y=68.0, touchline_prob=1.0,
        quality=0.9, rating=90.0, danger=90.0)
    ex, ey, extra = DefensiveChain._clearance_destination(
        "foot", 90.0, 34.0, 0.0, 90.0, True, target=target)
    assert extra["dest"] == "touchline"
    assert ey == 68.0
    assert extra["zone_target"] == "touchline"
    assert extra["read_rating"] == 90.0


def test_legacy_destination_unchanged_without_target():
    random.seed(7)
    ex, ey, extra = DefensiveChain._clearance_destination(
        "foot", 90.0, 34.0, 0.0, 90.0, True)
    assert "zone_target" not in extra


def _squad(name):
    from player_dna import SquadBuilder
    return SquadBuilder.build(name, [
        ("Keeper One", "GK", ["sweeper_keeper"], 29),
        ("Big Centre", "CB", ["stopper_defender", "strong"], 28),
        ("Fast Full", "RB", ["overlapping_fullback"], 25),
        ("Holding Man", "CDM", ["anchor_man"], 27),
        ("Playmaker", "CM", ["box_box"], 24),
        ("Wing Man", "RW", ["dribbler"], 22),
        ("Striker", "ST", ["clinical_finisher"], 26),
        ("Left Back", "LB", ["aggressive_fullback"], 24),
        ("Second CB", "CB", ["ball_playing_cb"], 26),
        ("Attacking Mid", "CAM", ["creator"], 23),
        ("Left Wing", "LW", ["speedster"], 21),
    ])["starters"]


def test_touchline_clearance_queues_throw_in(monkeypatch):
    monkeypatch.setattr(
        dv, "clearance_target",
        lambda *a, **k: dv.ClearanceTarget(
            zone="touchline", touchline_y=0.0, touchline_prob=1.0,
            quality=0.9, rating=90.0, danger=95.0))
    random.seed(5)
    state = MatchState(minute=70, home_goals=0, away_goals=0)
    state.phase = MatchPhase.PEAK_INTENSITY
    home, away = _squad("Home FC"), _squad("Away FC")
    seen = None
    for _ in range(40):
        r = DefensiveChain.generate(
            70, "Away FC", "Home FC", away, home, state, "clearance",
            context_x=96.0, context_y=10.0, danger_level=95.0,
            ball_aerial=False, own_goal_x=105.0, stamina=95.0,
            opponent_distance=4.0)
        if r.restart_required:
            seen = r
            break
    assert seen is not None
    assert seen.restart_type == "throw_in"
    assert seen.restart_team == "Home FC"


# ─────────────────────────────────────────────
# 9. Keeper mirror
# ─────────────────────────────────────────────

def test_gk_positioning_mirrors_for_left_goal():
    gk = _player("Keeper", position="GK", dna=_dna_gk(80.0))
    right = GoalkeeperEngine._get_gk_positioning(gk, 95.0, 34.0,
                                                attacks_right=True)
    left = GoalkeeperEngine._get_gk_positioning(gk, 10.0, 34.0,
                                               attacks_right=False)
    for key in ("start_x", "start_y", "angle_span", "reaction_time", "reach"):
        assert right[key] == left[key], key
    assert left["gk_x"] == round(105.0 - right["gk_x"], 1)


def test_gk_reaction_follows_dna():
    elite = _player("Elite GK", position="GK", dna=_dna_gk(90.0))
    weak = _player("Weak GK", position="GK", dna=_dna_gk(67.0))
    pe = GoalkeeperEngine._get_gk_positioning(elite, 92.0, 34.0)
    pw = GoalkeeperEngine._get_gk_positioning(weak, 92.0, 34.0)
    assert pe["reaction_time"] > pw["reaction_time"]


def test_material_attempt_default_and_off(monkeypatch):
    monkeypatch.delenv("PLOFA_DEF_MATERIAL_ATTEMPT", raising=False)
    assert dv.material_attempt() is True
    monkeypatch.setenv("PLOFA_DEF_MATERIAL_ATTEMPT", "0")
    assert dv.material_attempt() is False


# ─────────────────────────────────────────────
# 10. Individual press decision
# ─────────────────────────────────────────────

def test_press_readiness_orders_by_dna_and_is_bounded():
    hi = dv.press_readiness(_player(dna=_dna_def(92.0)))
    lo = dv.press_readiness(_player(dna=_dna_def(55.0)))
    assert 0.0 <= lo < hi <= 1.0
    assert dv.press_readiness(SimpleNamespace(name="x", dna=None)) == 0.5


def test_individual_press_prefers_willing_well_placed_defender():
    from event_chain import _individual_press
    pe = _PE()
    # Equal distance on opposite sides: readiness is the only difference.
    pe.place("Home FC", "Lazy", 58.0, 34.0)
    pe.place("Home FC", "Keen", 62.0, 34.0)
    pe.place("Home FC", "Far Keen", 20.0, 34.0)
    lazy = _player("Lazy", dna=_dna_def(40.0))
    keen = _player("Keen", dna=_dna_def(92.0))
    far = _player("Far Keen", dna=_dna_def(92.0))
    cands, prob = _individual_press(
        [lazy, keen, far], 60.0, 34.0, pe, zone_prob=0.30,
        team_mult=1.0, engage_range=12.0, own_goal_x=0.0)
    assert cands and prob > 0.0
    weights = {p.name: w for w, p in cands}
    assert weights["Keen"] > weights["Lazy"]
    assert weights["Keen"] > weights["Far Keen"]   # distance still matters
    # No candidates -> no press.
    assert _individual_press([], 60.0, 34.0, pe, 0.3, 1.0, 12.0) == (None, 0.0)


def test_individual_press_is_smarter_about_danger_and_responsibility():
    from event_chain import _individual_press

    def squad_at(cx):
        pe = _PE()
        pe.place("Home FC", "Lead", cx + 2.0, 34.0)
        pe.place("Home FC", "Second", cx + 4.0, 36.0)
        return pe, [_player("Lead", dna=_dna_def(80.0)),
                    _player("Second", dna=_dna_def(80.0))]

    # Same relative geometry; only the carrier's danger differs. Near our
    # goal (x=20) must press harder than a harmless ball at x=75.
    pe_near, sq_near = squad_at(20.0)
    pe_far, sq_far = squad_at(75.0)
    _, near = _individual_press(sq_near, 20.0, 34.0, pe_near, 0.30, 1.0, 12.0,
                                own_goal_x=0.0)
    _, far = _individual_press(sq_far, 75.0, 34.0, pe_far, 0.30, 1.0, 12.0,
                               own_goal_x=0.0)
    assert near > far
    # Responsibility: the nearest man leads; the second man contains unless
    # the carrier is genuinely dangerous.
    w_low = {p.name: w for w, p in _individual_press(
        sq_far, 75.0, 34.0, pe_far, 0.30, 1.0, 12.0, own_goal_x=0.0)[0]}
    assert w_low["Lead"] > w_low["Second"]


def test_press_read_env(monkeypatch):
    import event_chain as ec
    import match_engine as me
    monkeypatch.delenv("PLOFA_PRESS_READ", raising=False)
    assert ec._press_read_on() is True and me._press_read_on() is True
    monkeypatch.setenv("PLOFA_PRESS_READ", "0")
    assert ec._press_read_on() is False and me._press_read_on() is False


# ─────────────────────────────────────────────
# 11. Goalkeeper shot read
# ─────────────────────────────────────────────

def test_gk_read_skill_orders_by_dna():
    import event_chain as ec
    elite = _player("K1", position="GK", dna=_dna_gk(92.0))
    weak = _player("K2", position="GK", dna=_dna_gk(55.0))
    assert ec._gk_read_skill(elite) > ec._gk_read_skill(weak)
    assert 0.0 <= ec._gk_read_skill(weak) <= ec._gk_read_skill(elite) <= 1.0
    assert ec._gk_read_skill(SimpleNamespace(name="x", dna=None)) == 0.5


def test_gk_read_env(monkeypatch):
    import event_chain as ec
    monkeypatch.delenv("PLOFA_GK_READ", raising=False)
    assert ec._gk_read_on() is True
    monkeypatch.setenv("PLOFA_GK_READ", "0")
    assert ec._gk_read_on() is False


def test_elite_keeper_commits_closer_to_true_line_than_weak():
    """Over many draws, the weak keeper's committed start_y spreads more."""
    import event_chain as ec
    elite = _player("Elite", position="GK", dna=_dna_gk(92.0))
    weak = _player("Weak", position="GK", dna=_dna_gk(55.0))
    ball_x, ball_y = 94.0, 30.0

    def spread(gk):
        random.seed(99)
        ys = [ec.BaseChain._gk_shot_motion(gk, ball_x, ball_y, True)
              .position.y for _ in range(240)]
        m = sum(ys) / len(ys)
        return (sum((v - m) ** 2 for v in ys) / len(ys)) ** 0.5

    assert spread(weak) > spread(elite) * 1.25


# ─────────────────────────────────────────────
# 12. Penalty keeper plan
# ─────────────────────────────────────────────

def _match_state():
    state = MatchState(minute=70, home_goals=0, away_goals=0)
    state.phase = MatchPhase.PEAK_INTENSITY
    return state


def test_penalty_side_mapping():
    import event_chain as ec
    assert ec._penalty_side(31.0) == "left"
    assert ec._penalty_side(34.0) == "center"
    assert ec._penalty_side(37.0) == "right"


def test_penalty_keeper_plan_is_calibrated_and_stamped():
    home, away = _squad("Home FC"), _squad("Away FC")
    state = _match_state()
    random.seed(7)
    scored = plans = 0
    for _ in range(300):
        r = SetPieceChain._penalty_chain(
            70, "Home FC", "Away FC", home, away, state, attacks_right=True)
        ev = [e for e in r.events
              if e.event_type in (EventType.PENALTY_SCORED,
                                  EventType.PENALTY_MISSED)]
        assert ev
        if ev[0].event_type == EventType.PENALTY_SCORED:
            scored += 1
        plan = (ev[0].metadata or {}).get("keeper_plan")
        if plan:
            plans += 1
            assert 0.02 <= plan["save_prob"] <= 0.85
            assert plan["keeper_belief"] in ("left", "center", "right")
            assert plan["taker_side"] in ("left", "center", "right")
    assert plans == 300
    # Real penalties convert ~75-80%; the legacy flat roll sat at ~77%.
    assert 0.65 <= scored / 300 <= 0.90


def test_penalty_plan_gate_off_is_legacy(monkeypatch):
    monkeypatch.setenv("PLOFA_GK_PENALTY_PLAN", "0")
    home, away = _squad("Home FC"), _squad("Away FC")
    state = _match_state()
    random.seed(11)
    for _ in range(20):
        r = SetPieceChain._penalty_chain(
            70, "Home FC", "Away FC", home, away, state, attacks_right=True)
        for e in r.events:
            if e.event_type in (EventType.PENALTY_SCORED,
                                EventType.PENALTY_MISSED):
                assert "keeper_plan" not in (e.metadata or {})


def test_penalty_plan_read_drives_outcome():
    """A correct keeper belief must convert less than a wrong one."""
    home, away = _squad("Home FC"), _squad("Away FC")
    state = _match_state()
    random.seed(21)
    good, bad = [], []
    for _ in range(400):
        r = SetPieceChain._penalty_chain(
            70, "Home FC", "Away FC", home, away, state, attacks_right=True)
        ev = [e for e in r.events
              if e.event_type in (EventType.PENALTY_SCORED,
                                  EventType.PENALTY_MISSED)]
        plan = (ev[0].metadata or {}).get("keeper_plan") if ev else None
        if not plan:
            continue
        scored = 1.0 if ev[0].event_type == EventType.PENALTY_SCORED else 0.0
        (good if plan["keeper_belief"] == plan["taker_side"] else bad).append(scored)
    assert good and bad
    assert sum(good) / len(good) < sum(bad) / len(bad) - 0.15


# ─────────────────────────────────────────────
# 12. Proxy memory
# ─────────────────────────────────────────────

def test_pe_proxy_is_weak_referenceable():
    pe = _PE()
    proxy = dv._perception_engine(pe)
    assert isinstance(proxy, dv._PEProxy)
    weakref.ref(proxy)                    # must not raise
    assert dv._perception_engine(pe) is proxy   # one stable proxy per PE
