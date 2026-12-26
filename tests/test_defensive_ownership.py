"""Defensive contest ownership + contain tests (Step 1, 2026-12-24).

  1. Flags default OFF; contain requires ownership.
  2. Ownership claim is deterministic, consumes no RNG, and is mirror-invariant.
  3. Role + DNA + readiness + proximity decide the owner; the runner-up covers;
     goalkeepers and stale roster entries never claim a contest.
  4. Per-actor DNA action weights shift the four defensive acts and the
     physics feasibility grip zeroes clearance/block far from our goal.
  5. Contain propensity: calm/composed > aggressive/reckless, falls with
     danger and panic, bounded, and ZERO at forced recovery/second-ball sites.
  6. `_def_action_choice` ownership OFF is legacy (no ownership call); ON
     samples the actor's DNA-weighted act and contain only fires when enabled
     at an allowed site.
  7. `_def_vision_read` / `_perceived_danger`: ON reads through the owner (not
     merely the nearest body) and stamps ownership + perceived-vs-true meta.
  8. `DefensiveChain.generate(owner_name=...)` executes the named owner and
     stamps ownership metadata; `action_type="contain"` emits no event and
     consumes no RNG.
  9. `_defensive_act_at` never lets contain through at recovery/second_ball.

Run:  .venv/Scripts/python.exe -m pytest tests/test_defensive_ownership.py -q
"""
from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

import defensive_ownership as do
import defensive_vision as dv
import match_engine as me
from event_chain import DefensiveChain, ChainDispatcher, EventType
from match_engine import MatchEngine, MatchState, MatchPhase


# ─────────────────────────────────────────────
# Fakes
# ─────────────────────────────────────────────

def _mental(v=60.0, **over):
    base = dict(
        anticipation=v, decisions=v, positioning=v, composure=v,
        concentration=v, geometric_awareness=v, vision=v,
        bravery=v, work_rate=v, aggression=45.0,
    )
    base.update(over)
    return SimpleNamespace(**base)


def _tendencies(v=40.0, **over):
    base = dict(
        presses_high=v / 100.0, slide_tackle_aggression=v / 100.0,
        tackles_aggressively=v / 100.0, plays_safe=v / 100.0,
        commits_fouls=v / 100.0,
    )
    base.update(over)
    return SimpleNamespace(**base)


def _dna(v=70.0, mental=None, tendencies=None, **over):
    base = dict(
        defending=SimpleNamespace(
            tackling=v, marking=v, interceptions=v, blocking=v,
            clearances=v),
        mental=mental or _mental(v),
        tendencies=tendencies or _tendencies(),
        aerial_dominance=v,
        physical=SimpleNamespace(stamina=80.0, jumping=v, acceleration=v,
                                 pace=v),
        gk_attrs=SimpleNamespace(
            positioning_gk=v, sweeping=v, reflexes=v, handling=v,
            communication=v, diving=v, aerial_gk=v),
        preferred_foot="right",
    )
    base.update(over)
    return SimpleNamespace(**base)


def _player(name, position="CB", dna=None, team="Def"):
    return SimpleNamespace(
        name=name, position=position,
        dna=dna if dna is not None else _dna(70.0),
        team_name=team)


class _PE:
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


def _engine(players=None, roster=None):
    pe = _PE()
    eng = MatchEngine.__new__(MatchEngine)
    eng.position_engine = pe
    eng.active_players = {"Def": list(players or []), "Att": []}
    eng.state = SimpleNamespace(match_clock_s=600.0, last_ball_x=50.0,
                                last_ball_y=34.0)
    eng.config = SimpleNamespace(referee_strictness=0.5)
    for p in (players or []):
        pe.place("Def", p.name, 50.0, 34.0, p.position)
    return eng


# ─────────────────────────────────────────────
# 1. Gates
# ─────────────────────────────────────────────

def test_flags_default_off_and_contain_requires_ownership(monkeypatch):
    monkeypatch.delenv("PLOFA_DEF_OWNERSHIP", raising=False)
    monkeypatch.delenv("PLOFA_DEF_CONTAIN", raising=False)
    assert do.ownership_enabled() is False
    assert do.contain_enabled() is False
    monkeypatch.setenv("PLOFA_DEF_CONTAIN", "1")
    assert do.contain_enabled() is False      # ownership still off
    monkeypatch.setenv("PLOFA_DEF_OWNERSHIP", "1")
    assert do.ownership_enabled() is True
    assert do.contain_enabled() is True
    monkeypatch.setenv("PLOFA_DEF_CONTAIN", "0")
    assert do.contain_enabled() is False


# ─────────────────────────────────────────────
# 2-3. Ownership claim
# ─────────────────────────────────────────────

def test_owner_claim_prefers_role_and_dna_over_nearest_body():
    st = _player("Nearest ST", "ST", _dna(50.0))
    cb = _player("Elite CB", "CB", _dna(92.0))
    eng = _engine([st, cb])
    # ST is on the ball; CB is 5 m away but owns the contest.
    eng.position_engine.states["Nearest ST"].current_x = 50.0
    eng.position_engine.states["Nearest ST"].current_y = 34.0
    eng.position_engine.states["Elite CB"].current_x = 55.0
    eng.position_engine.states["Elite CB"].current_y = 34.0
    own = do.select_owner(eng, "Def", 50.0, 34.0)
    assert own is not None
    assert own.owner == "Elite CB"
    assert own.owner_role == "CB"
    assert own.support == "Nearest ST"
    assert own.distance == pytest.approx(5.0, abs=1e-6)
    assert own.score > 0.0


def test_owner_claim_is_deterministic_and_consumes_no_rng():
    a = _player("A", "CB", _dna(80.0))
    b = _player("B", "CB", _dna(80.0))
    eng = _engine([a, b])
    eng.position_engine.states["A"].current_x = 50.0
    eng.position_engine.states["B"].current_x = 50.0
    random.seed(123)
    before = random.getstate()
    o1 = do.select_owner(eng, "Def", 50.0, 34.0)
    o2 = do.select_owner(eng, "Def", 50.0, 34.0)
    assert random.getstate() == before
    assert o1.owner == o2.owner and o1.score == o2.score
    assert o1.support == o2.support


def test_owner_claim_is_mirror_invariant():
    def build(mirror):
        p1 = _player("CB1", "CB", _dna(85.0))
        p2 = _player("CDM1", "CDM", _dna(70.0))
        p3 = _player("ST1", "ST", _dna(55.0))
        eng = _engine([p1, p2, p3])
        coords = {"CB1": (55.0, 30.0), "CDM1": (58.0, 38.0),
                  "ST1": (51.0, 34.0)}
        for n, (x, y) in coords.items():
            if mirror:
                x, y = 105.0 - x, 68.0 - y
            eng.position_engine.states[n].current_x = x
            eng.position_engine.states[n].current_y = y
        ctx = (52.0, 34.0)
        if mirror:
            ctx = (105.0 - ctx[0], 68.0 - ctx[1])
        return do.select_owner(eng, "Def", ctx[0], ctx[1])

    a, b = build(False), build(True)
    assert a.owner == b.owner
    assert a.support == b.support
    assert a.distance == pytest.approx(b.distance, abs=1e-6)
    assert a.score == pytest.approx(b.score, abs=1e-6)


def test_goalkeeper_and_stale_roster_never_claim():
    gk = _player("Keeper", "GK", _dna(99.0))
    cb = _player("CB1", "CB", _dna(70.0))
    eng = _engine([gk, cb])
    # GK is nearest but excluded; a stale roster name with a state but no
    # active player must not claim either.
    eng.position_engine.states["Keeper"].current_x = 50.0
    eng.position_engine.states["Keeper"].current_y = 34.0
    eng.position_engine.states["CB1"].current_x = 58.0
    eng.position_engine.states["CB1"].current_y = 34.0
    eng.position_engine.team_rosters["Def"].append("Ghost")
    eng.position_engine.states["Ghost"] = SimpleNamespace(
        current_x=50.0, current_y=34.0, position="CB",
        velocity_x=0.0, velocity_y=0.0)
    own = do.select_owner(eng, "Def", 50.0, 34.0)
    assert own is not None
    assert own.owner == "CB1"
    assert own.support == ""


def test_select_owner_degrades_without_position_engine():
    eng = SimpleNamespace(position_engine=None)
    assert do.select_owner(eng, "Def", 50.0, 34.0) is None


# ─────────────────────────────────────────────
# 4. Per-actor DNA action weights
# ─────────────────────────────────────────────

def test_actor_action_weights_shift_by_dna_and_respect_feasibility():
    stopper = _player("Stopper", "CB", _dna(90.0))
    weak = _player("Weak", "CB", _dna(40.0))
    base = [0.25, 0.25, 0.25, 0.25]
    ws_hi = do.actor_action_weights(stopper, base, feasible=True)
    ws_lo = do.actor_action_weights(weak, base, feasible=True)
    assert all(w > 0 for w in ws_hi)
    assert sum(ws_hi) > sum(ws_lo)
    # Feasibility grip: clearance/block zeroed far from our goal.
    ws_far = do.actor_action_weights(stopper, base, feasible=False)
    assert ws_far[2] == 0.0 and ws_far[3] == 0.0
    assert ws_far[0] > 0.0 and ws_far[1] > 0.0
    # Base list is not mutated.
    assert base == [0.25, 0.25, 0.25, 0.25]


def test_actor_action_modifiers_handle_missing_dna():
    p = SimpleNamespace(name="NoDNA", position="CB", dna=None)
    mods = do.actor_action_modifiers(p)
    assert set(mods) == set(do.ACTION_NAMES)
    assert all(v == 1.0 for v in mods.values())


# ─────────────────────────────────────────────
# 5. Contain propensity
# ─────────────────────────────────────────────

def test_contain_propensity_calm_beats_aggressive_and_falls_with_danger():
    calm = _player("Calm", "CB", _dna(
        75.0,
        mental=_mental(85.0, composure=90.0, decisions=88.0,
                       positioning=86.0, concentration=88.0, aggression=25.0),
        tendencies=_tendencies(15.0, tackles_aggressively=0.10,
                               commits_fouls=0.10)))
    rash = _player("Rash", "CB", _dna(
        75.0,
        mental=_mental(55.0, composure=35.0, decisions=40.0,
                       positioning=40.0, concentration=35.0, aggression=85.0),
        tendencies=_tendencies(85.0, tackles_aggressively=0.85,
                               commits_fouls=0.80)))
    c_low = do.contain_propensity(calm, 10.0, 1.0, site="contest")
    c_high = do.contain_propensity(calm, 90.0, 1.0, site="contest")
    r_low = do.contain_propensity(rash, 10.0, 1.0, site="contest")
    assert c_low > r_low
    assert c_high < c_low
    assert 0.02 <= c_low <= 0.75
    # Panic makes a defender dive in rather than jockey.
    assert do.contain_propensity(calm, 10.0, 1.6, site="contest") < c_low


def test_contain_propensity_zero_at_forced_sites():
    p = _player("CB1", "CB", _dna(80.0))
    for site in ("recovery", "second_ball"):
        assert do.can_contain_at(site) is False
        assert do.contain_propensity(p, 10.0, 1.0, site=site) == 0.0
    for site in ("contest", "direct_clearance"):
        assert do.can_contain_at(site) is True
        assert do.contain_propensity(p, 10.0, 1.0, site=site) > 0.0


# ─────────────────────────────────────────────
# 6. _def_action_choice
# ─────────────────────────────────────────────

def _legacy_action_env(monkeypatch):
    monkeypatch.setattr(me, "_DEF_ACTION_BRAIN", None)
    monkeypatch.setattr(me, "_DEF_ACTION_LOADED", True)
    monkeypatch.setattr(me, "_DEF_ACTION_AUTO", False)


def test_def_action_choice_off_is_legacy_and_never_calls_ownership(monkeypatch):
    _legacy_action_env(monkeypatch)
    monkeypatch.delenv("PLOFA_DEF_OWNERSHIP", raising=False)
    monkeypatch.delenv("PLOFA_DEF_CONTAIN", raising=False)
    eng = _engine([_player("CB1", "CB", _dna(80.0))])

    def _boom(*a, **k):
        raise AssertionError("ownership must not be called when OFF")

    monkeypatch.setattr(do, "choose_actor_action", _boom)
    random.seed(77)
    a = me._def_action_choice(
        eng, "Def", "Att", 80, 30, 34, False, 4.0, True, 30, 34)
    assert a in ("tackle", "interception", "clearance", "block")


def test_def_action_choice_on_uses_actor_and_contain_gate(monkeypatch):
    _legacy_action_env(monkeypatch)
    monkeypatch.setenv("PLOFA_DEF_OWNERSHIP", "1")
    monkeypatch.setenv("PLOFA_DEF_CONTAIN", "0")
    cb = _player("CB1", "CB", _dna(80.0))
    eng = _engine([cb])
    do.reset_probe()

    # Far from our own goal (attacks_right=True -> own goal x=105, so x=10 is
    # infeasible): clearance and block are zeroed, leaving tackle/interception.
    random.seed(5)
    for _ in range(20):
        a = me._def_action_choice(
            eng, "Def", "Att", 20, 10, 34, False, 4.0, True, 10, 34,
            site="contest")
        assert a in ("tackle", "interception")
    assert do.probe_snapshot()["contain"] == 0

    # Contain ON + propensity forced to 1 -> contain at allowed site.
    monkeypatch.setenv("PLOFA_DEF_CONTAIN", "1")
    monkeypatch.setattr(do, "contain_propensity", lambda *a, **k: 1.0)
    random.seed(5)
    a = me._def_action_choice(
        eng, "Def", "Att", 20, 10, 34, False, 4.0, True, 10, 34,
        site="contest")
    assert a == "contain"
    snap = do.probe_snapshot()
    assert snap["contain"] == 1
    assert snap["contain_by_site"].get("contest") == 1
    assert snap["contain_by_actor"].get("CB1") == 1

    # Forced sites never contain even with the flag on.
    for site in ("recovery", "second_ball"):
        random.seed(5)
        a = me._def_action_choice(
            eng, "Def", "Att", 20, 10, 34, False, 4.0, True, 10, 34,
            site=site)
        assert a in ("tackle", "interception")


# ─────────────────────────────────────────────
# 7. Read + perceived danger
# ─────────────────────────────────────────────

def test_def_vision_read_uses_owner_when_ownership_on(monkeypatch):
    st = _player("Nearest ST", "ST", _dna(50.0))
    cb = _player("Elite CB", "CB", _dna(92.0))
    eng = _engine([st, cb])
    eng.position_engine.states["Nearest ST"].current_x = 50.0
    eng.position_engine.states["Nearest ST"].current_y = 34.0
    eng.position_engine.states["Elite CB"].current_x = 55.0
    eng.position_engine.states["Elite CB"].current_y = 34.0
    eng.position_engine.team_attacks_right["Def"] = False
    eng.threat = SimpleNamespace(danger_at=lambda team: 40.0)

    seen = {}

    def _fake_perceive(engine, player, team, tx, ty, minute, **kw):
        seen["name"] = player.name
        return dv.DefensiveRead(
            name=player.name, rating=dv.read_rating(player),
            quality=dv.read_quality(player), perceived_x=tx, perceived_y=ty,
            true_x=tx, true_y=ty, danger=42.0, perception_mult=1.05)

    monkeypatch.setattr(dv, "perceive_defensive_threat", _fake_perceive)
    monkeypatch.setattr(dv, "enabled", lambda: True)

    # OFF: legacy nearest body.
    monkeypatch.delenv("PLOFA_DEF_OWNERSHIP", raising=False)
    r_off = eng._def_vision_read("Def", 50.0, 34.0, True)
    assert seen["name"] == "Nearest ST"
    assert r_off.name == "Nearest ST"
    assert "ownership" not in (r_off.extra or {})

    # ON: deterministic owner, with ownership meta attached.
    monkeypatch.setenv("PLOFA_DEF_OWNERSHIP", "1")
    r_on = eng._def_vision_read("Def", 50.0, 34.0, True)
    assert seen["name"] == "Elite CB"
    assert r_on.name == "Elite CB"
    own = r_on.extra["ownership"]
    assert own["def_owner"] == "Elite CB"
    assert own["def_support"] == "Nearest ST"


def test_perceived_danger_stamps_ownership_and_true_coords(monkeypatch):
    cb = _player("CB1", "CB", _dna(80.0))
    eng = _engine([cb])
    eng.threat = SimpleNamespace(danger_at=lambda team: 40.0)
    monkeypatch.setattr(dv, "enabled", lambda: True)
    monkeypatch.setenv("PLOFA_DEF_OWNERSHIP", "1")

    def _fake_perceive(engine, player, team, tx, ty, minute, **kw):
        return dv.DefensiveRead(
            name=player.name, rating=80.0, quality=0.8,
            perceived_x=tx - 1.0, perceived_y=ty + 0.5,
            true_x=tx, true_y=ty, danger=37.0, perception_mult=1.1)

    monkeypatch.setattr(dv, "perceive_defensive_threat", _fake_perceive)
    danger, mult, meta, read = eng._perceived_danger("Def", 50.0, 34.0, True)
    assert danger == 37.0 and mult == 1.1
    assert meta["def_owner"] == "CB1"
    assert meta["def_true_x"] == 50.0 and meta["def_true_y"] == 34.0
    assert meta["def_perceived_x"] == 49.0
    assert read.name == "CB1"


# ─────────────────────────────────────────────
# 8. DefensiveChain.generate
# ─────────────────────────────────────────────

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


def _state():
    state = MatchState(minute=70, home_goals=0, away_goals=0)
    state.phase = MatchPhase.PEAK_INTENSITY
    return state


def test_generate_executes_named_owner_and_stamps_meta():
    random.seed(11)
    state = _state()
    home, away = _squad("Home FC"), _squad("Away FC")
    meta = {
        "def_owner": "Big Centre", "def_owner_role": "CB",
        "def_owner_score": 1.23, "def_support": "Fast Full",
        "def_true_x": 50.0, "def_true_y": 34.0,
        "def_read_rating": 80.0,
    }
    r = DefensiveChain.generate(
        70, "Away FC", "Home FC", away, home, state, "tackle",
        context_x=50.0, context_y=34.0, danger_level=20.0,
        own_goal_x=105.0, stamina=90.0, opponent_distance=3.0,
        def_read_meta=meta, owner_name="Big Centre")
    assert r.events
    assert r.events[0].player == "Big Centre"
    md = r.events[0].metadata
    assert md["def_owner"] == "Big Centre"
    assert md["def_support"] == "Fast Full"
    assert md["def_owner_resolved"] is True
    assert md["def_true_x"] == 50.0


def test_generate_without_owner_does_not_stamp_ownership_meta():
    random.seed(11)
    state = _state()
    home, away = _squad("Home FC"), _squad("Away FC")
    meta = {"def_owner": "Big Centre", "def_support": "Fast Full"}
    r = DefensiveChain.generate(
        70, "Away FC", "Home FC", away, home, state, "tackle",
        context_x=50.0, context_y=34.0, danger_level=20.0,
        own_goal_x=105.0, stamina=90.0, opponent_distance=3.0,
        def_read_meta=meta)
    assert r.events
    assert "def_owner" not in r.events[0].metadata


def test_generate_contain_emits_no_event_and_consumes_no_rng():
    random.seed(5)
    state = _state()
    home, away = _squad("Home FC"), _squad("Away FC")
    before = random.getstate()
    r = DefensiveChain.generate(
        70, "Away FC", "Home FC", away, home, state, "contain",
        context_x=50.0, context_y=34.0, danger_level=20.0,
        own_goal_x=105.0, stamina=90.0, owner_name="Big Centre")
    assert r.events == []
    assert r.possession_lost is False
    assert random.getstate() == before


# ─────────────────────────────────────────────
# 9. Forced sites never contain
# ─────────────────────────────────────────────

def test_defensive_act_at_coerces_contain_at_forced_sites(monkeypatch):
    cb = _player("CB1", "CB", _dna(80.0))
    att = _player("ST1", "ST", _dna(60.0), team="Att")
    eng = _engine([cb])
    eng.active_players["Att"] = [att]
    eng.position_engine.place("Att", "ST1", 52.0, 34.0, "ST")
    eng._absorb_chain = lambda result, minute: False

    captured = {}

    def _fake_choice(*a, **k):
        return "contain"

    def _fake_dispatch(*a, **k):
        captured["action_type"] = a[6]
        return SimpleNamespace(events=[], possession_lost=False)

    monkeypatch.setattr(me, "_def_action_choice", _fake_choice)
    monkeypatch.setattr(ChainDispatcher, "defensive_action",
                        staticmethod(_fake_dispatch))
    for site in ("recovery", "second_ball"):
        captured.clear()
        eng._defensive_act_at(
            70, "Att", "Def", [att], [cb], True,
            50.0, 34.0, False, None, 30.0, 1.0, 90.0,
            fallback="clearance", site=site)
        assert captured["action_type"] == "clearance"
