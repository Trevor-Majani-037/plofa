from __future__ import annotations

import types

from bench_watchers import build_entry_carryover, carryover_bias, refresh_active_carryovers
from match_engine import MatchEngine


def _make_minimal_engine():
    # Build a bare instance without running __init__ simulation setup.
    eng = MatchEngine.__new__(MatchEngine)
    eng.state = types.SimpleNamespace(timeline=[], home_goals=0, away_goals=0, bench_conversations=[])
    eng.config = types.SimpleNamespace(home_team="Home", away_team="Away")
    eng.home_team = "Home"
    eng.away_team = "Away"
    eng.active_players = {"Home": [], "Away": []}
    eng.squads = {"Home": {"substitutes": []}, "Away": {"substitutes": []}}
    eng._bench_watchers = {}
    eng._touchline_benches = {}
    eng._bench_watch_carryover = {"Home": {}, "Away": {}}
    eng.home_profile = types.SimpleNamespace(name="Home")
    eng.away_profile = types.SimpleNamespace(name="Away")
    return eng


def test_touchline_hook_noop_when_disabled(monkeypatch):
    monkeypatch.setenv("PLOFA_MANAGER_TOUCHLINE", "0")
    eng = _make_minimal_engine()
    eng._maybe_apply_touchline_manager(10)
    assert not getattr(eng.state, "touchline_instructions", None)


def test_build_entry_carryover_safe_missing_attrs():
    # should be safe on a player missing carryover
    player = types.SimpleNamespace(name="NoCarry")
    b = carryover_bias(player, 60)
    assert isinstance(b, dict)


def test_refresh_active_carryovers_safe():
    eng = _make_minimal_engine()
    out = refresh_active_carryovers(eng, 10)
    assert isinstance(out, dict)
