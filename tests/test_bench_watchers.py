import os
import random
import types

import numpy as np

from bench_watchers import (
    BenchWatcher,
    build_entry_carryover,
    carryover_bias,
    make_watcher,
    refresh_active_carryovers,
    update_bench_watchers,
)
from coaching_staff import get_or_create_staff_bench
from match_engine import MatchConfig, MatchEngine, MatchState


class _DNA:
    class mental:
        decisions = 60
        anticipation = 60
        positioning = 60
        composure = 60
        vision = 60

    class physical:
        work_rate = 60


class _P:
    def __init__(self, name, pos="CM"):
        self.name = name
        self.position = pos
        self.dna = _DNA()


def test_carryover_bias_decays_and_expires():
    p = _P("Sub A")
    p.sub_in_minute = 60
    p._bench_watch_carryover = {
        "expires_minute": 70,
        "cues": {"opponent_left": 0.8, "transition_risk": 0.6},
        "mental_readiness": 0.8,
    }
    b60 = carryover_bias(p, 60)
    b65 = carryover_bias(p, 65)
    b71 = carryover_bias(p, 71)
    assert b60.get("protect_left", 0) > b65.get("protect_left", 0) > 0
    assert b71 == {}


def test_refresh_applies_and_restores_mental_buff():
    p = _P("Sub A", "CM")
    p.sub_in_minute = 60
    p._bench_watch_carryover = {
        "expires_minute": 62,
        "cues": {"opponent_left": 1.0, "our_turnovers": 1.0},
        "mental_readiness": 0.9,
    }
    engine = types.SimpleNamespace(active_players={"T": [p]})
    orig = p.dna.mental.anticipation
    refresh_active_carryovers(engine, 60)
    assert p.dna.mental.anticipation >= orig
    assert hasattr(p, "_bench_watch_orig_mental")
    refresh_active_carryovers(engine, 63)
    assert p.dna.mental.anticipation == orig
    assert not hasattr(p, "_bench_watch_orig_mental")


def test_make_watcher_and_entry_carryover():
    w = make_watcher(_P("Bench Man", "LW"), "Club", "SUB")
    assert w.role == "SUB"
    assert 0 <= w.mental_readiness <= 1
    w.cues["opponent_right"] = 0.7
    c = build_entry_carryover(w, 55)
    assert c["expires_minute"] == 65
    assert c["cues"]["opponent_right"] == 0.7


def test_get_or_create_staff_bench_persists(tmp_path):
    root = str(tmp_path / "staff")
    b1 = get_or_create_staff_bench("Test FC", manager_name="Coach A", root=root)
    assert b1.team == "Test FC"
    assert any(m.role == "HEAD_COACH" for m in b1.members)
    b2 = get_or_create_staff_bench("Test FC", manager_name="Coach B", root=root)
    # persisted bench keeps existing identity
    assert any(m.role == "HEAD_COACH" for m in b2.members)
    assert os.path.exists(os.path.join(root, "staff_registry.json"))


def test_update_bench_watchers_collects_subs(monkeypatch):
    # minimal engine-like object
    home = "Home"
    away = "Away"
    cfg = types.SimpleNamespace(home_team=home, away_team=away)
    state = types.SimpleNamespace(timeline=[], home_goals=0, away_goals=0)
    p = _P("Sub One", "ST")
    engine = types.SimpleNamespace(
        config=cfg,
        state=state,
        home_team=home,
        away_team=away,
        active_players={home: [], away: []},
        squads={home: {"substitutes": [p]}, away: {"substitutes": []}},
        _bench_watchers={},
        _touchline_benches={},
    )
    summary = update_bench_watchers(engine, 10)
    assert summary[home]["subs"] == 1
    assert summary[home]["count"] == 1


def test_unavailable_watchers_and_conversations():
    home = "Home"; away = "Away"
    cfg = types.SimpleNamespace(home_team=home, away_team=away)
    state = types.SimpleNamespace(timeline=[{"minute": 9, "team": away, "type": "SHOT_ON_TARGET", "location_y": 10, "location_x": 90}], home_goals=0, away_goals=0)
    inj = {"name": "Injured Lad", "position": "CB", "injured": True}
    bench = types.SimpleNamespace(reports=[types.SimpleNamespace(minute=9, recommendation="PROTECT", role="TACTICAL_ANALYST", confidence=0.8, urgency=0.6, summary="protect box")], notebook=types.SimpleNamespace(entries=[]))
    engine = types.SimpleNamespace(config=cfg, state=state, home_team=home, away_team=away,
        active_players={home: [], away: []},
        squads={home: {"substitutes": [], "unavailable": [inj]}, away: {"substitutes": []}},
        _bench_watchers={}, _touchline_benches={home: bench})
    summary = update_bench_watchers(engine, 10)
    assert summary[home]["unavailable"] == 1
    assert any(w.name == "Injured Lad" for w in engine._bench_watchers[home])
    assert isinstance(getattr(state, "bench_conversations", None), list)
