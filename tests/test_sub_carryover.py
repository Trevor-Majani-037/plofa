import os
import random
import numpy as np

from tests.duel_audit import build_match
from bench_watchers import make_watcher
from event_chain import EventType


def test_sub_entry_carries_watcher_readiness_and_cues(monkeypatch):
    monkeypatch.setenv("PLOFA_MANAGER_TOUCHLINE", "1")
    engine, _ = build_match(123)
    engine.quiet = True
    # minimal watchers
    team = engine.config.home_team
    subs = engine.squads[team]["substitutes"]
    assert subs
    sub_on = subs[0]
    starter = engine.active_players[team][0]
    w = make_watcher(sub_on, team, "SUB")
    w.mental_readiness = 0.8
    w.cues = {"opponent_left": 0.9, "transition_risk": 0.5}
    w.add_note(10, "opponent_left", "left overload", 0.8)
    engine._bench_watchers = {team: [w], engine.config.away_team: []}
    engine._touchline_benches = {}

    # ensure sub controller exists for stamina bonus path
    if engine.sub_controller is None:
        class _SC:
            def __init__(self):
                self.stamina = {}
        engine.sub_controller = _SC()
    # register stamina object
    st = type("S", (), {"current_stamina": 80.0})()
    engine.sub_controller.stamina[sub_on.name] = st

    engine._execute_substitution({
        "team": team,
        "player_off": starter.name,
        "player_on": sub_on.name,
        "reason": "tactical",
        "freshness": 1.0,
        "stamina_at_exit": 60.0,
    }, minute=60)

    assert getattr(sub_on, "_bench_watch_readiness", None) is not None
    carry = getattr(sub_on, "_bench_watch_carryover", None)
    assert isinstance(carry, dict)
    assert carry.get("expires_minute") == 70
    subs_ev = [e for e in engine.timeline if e.event_type == EventType.SUBSTITUTION]
    assert subs_ev
    md = subs_ev[-1].metadata
    assert md.get("bench_watch_readiness") is not None
    assert "opponent_left" in (md.get("bench_watch_cues") or [])
