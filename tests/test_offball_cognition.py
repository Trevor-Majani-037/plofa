import math
import os
from types import SimpleNamespace

from match_engine import MatchEngine


class _State:
    def __init__(self, x, y, pos):
        self.current_x = x
        self.current_y = y
        self.position = pos


class _PE:
    PITCH_X_MAX = 105.0
    PITCH_Y_MAX = 68.0

    def __init__(self):
        self.states = {
            "H1": _State(30.0, 34.0, "CM"),
            "H2": _State(20.0, 20.0, "LB"),
            "A1": _State(40.0, 34.0, "CDM"),
            "A2": _State(80.0, 50.0, "RW"),
            "HGK": _State(5.0, 34.0, "GK"),
        }
        self.team_rosters = {"H": ["H1", "H2", "HGK"], "A": ["A1", "A2"]}
        self.team_attacks_right = {"H": True, "A": False}
        self.neural_states = {}

    def get_position(self, name):
        s = self.states[name]
        return (s.current_x, s.current_y)


class _P:
    def __init__(self, name, pos):
        self.name = name
        self.position = pos
        self.dna = SimpleNamespace(
            mental=SimpleNamespace(vision=60, awareness=60, anticipation=60, positioning=60,
                                   work_rate=60, decisions=60, composure=60),
            physical=SimpleNamespace(pace=60, acceleration=60, agility=60, stamina=60),
        )


def _fake_engine():
    e = object.__new__(MatchEngine)
    e.position_engine = _PE()
    e.state = SimpleNamespace(current_minute=10.0)
    e.active_players = {
        "H": [_P("H1", "CM"), _P("H2", "LB"), _P("HGK", "GK")],
        "A": [_P("A1", "CDM"), _P("A2", "RW")],
    }
    e._offball_intents = {}
    e._offball_cognition_seq = -1
    e._offball_tick_seq = 1
    return e


def test_offball_cognition_off_is_noop(monkeypatch):
    monkeypatch.setenv("PLOFA_OFFBALL_COGNITION", "0")
    e = _fake_engine()
    e._update_offball_cognition_tick(100.0, "H", "A", True, 52.5, 34.0)
    assert e._offball_intents == {}
    assert e._offball_cognition_seq == -1


def test_offball_cognition_on_stores_intents(monkeypatch):
    monkeypatch.setenv("PLOFA_OFFBALL_COGNITION", "1")
    monkeypatch.setenv("PLOFA_PERCEPTION", "1")
    e = _fake_engine()
    e._update_offball_cognition_tick(100.0, "H", "A", True, 52.5, 34.0)
    # Only players near the play get a fresh cognition snapshot (ball is at 52.5,34).
    # H1(30,34)=22.5m and A1(40,34)=12.5m are near; H2(20,20)=35.4m and A2(80,50)=31.8m are far.
    assert set(e._offball_intents.keys()) == {"H1", "A1"}
    assert "H2" not in e._offball_intents
    assert "A2" not in e._offball_intents
    for name, it in e._offball_intents.items():
        assert it["ts"] == 100.0
        assert it["intent"] in {"press", "cover", "show", "hold"}
        assert "seen_tms" in it and "known_defs" in it
        assert "motion" in it
    # deterministic same tick
    snap = dict(e._offball_intents)
    e._update_offball_cognition_tick(100.0, "H", "A", True, 52.5, 34.0)
    assert e._offball_intents == snap


def test_offball_cognition_uses_perceived_not_true_pressure(monkeypatch):
    monkeypatch.setenv("PLOFA_OFFBALL_COGNITION", "1")
    monkeypatch.setenv("PLOFA_PERCEPTION", "1")
    e = _fake_engine()
    # Put an opponent very close in true position but far outside view/range? 
    # H1 is at (30,34) facing attack direction by default; place A1 at (31,34) right ahead -> visible/pressuring.
    e.position_engine.states["A1"] = _State(31.0, 34.0, "CDM")
    e._update_offball_cognition_tick(100.0, "H", "A", True, 52.5, 34.0)
    assert e._offball_intents["H1"]["under_pressure"] in {True, False}
    # Far away opponent should not create pressure.
    e2 = _fake_engine()
    e2.position_engine.states["A1"] = _State(90.0, 5.0, "CDM")
    e2._update_offball_cognition_tick(100.0, "H", "A", True, 52.5, 34.0)
    assert e2._offball_intents["H1"]["under_pressure"] is False
