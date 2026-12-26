"""PLOFA_CONTROL_V2 - a miscontrol is a loose ball, not an automatic turnover.

Measured (one cold-process match, seed 31): 26% of possessions ended on a
MISCONTROL, and the engine's own `PossessionEpisode.resolve_loose_ball`
documents that it resolves "saved, blocked, miscontrolled" balls - the
miscontrol path simply never called it.

These tests pin: the flag is off by default; with it off a miscontrol ends the
possession exactly as before; with it on the attacking side can recover its own
miscontrol (BALL_RECOVERY, play continues) and the defence can still win the
ball (turnover).
"""
import random

from event_chain import ChainDispatcher, PossessionChain
from match_engine import EventType, MatchState
from possession_physics import PossessionEpisode

from tests.test_attacking_matrix import (
    _make_squad, _make_engine, _place, _player,
)


def _possession(monkeypatch, *, control_v2: bool, loose=None, seed: int = 17,
                steps: int = 6, context_x: float = 70.0):
    # The flag is ON by default (owner decision); the OFF arm sets it to "0".
    monkeypatch.setenv("PLOFA_CONTROL_V2", "1" if control_v2 else "0")
    random.seed(seed)
    att = _make_squad("Att FC")
    d = _make_squad("Def FC")
    pe, prof = _make_engine(att, d)
    st = _player(att, "ST")
    _place(pe, att, {st.name: (context_x, 34)})
    # Defenders deep and passive, so the first pass completes and the
    # reception (the thing under test) actually happens.
    _place(pe, d, {p.name: (8, 34) for p in d})
    # Every reception is a miscontrol: isolates WHAT HAPPENS AFTER it.
    monkeypatch.setattr(PossessionChain, "_control_quality",
                        classmethod(lambda cls, *a, **kw: 1.0))
    if loose is not None:
        monkeypatch.setattr(PossessionEpisode, "resolve_loose_ball",
                            lambda self, *a, **kw: loose)
    return ChainDispatcher.possession(
        30, "Att FC", att, prof, MatchState(), steps,
        defending_players=d, position_engine=pe,
        context_x=context_x, context_y=34.0, attacks_right=True,
        def_press_intensity=0.1, def_style_key="BALANCED",
        att_style_key="BALANCED",
    )


def _miscontrol_positions(res):
    return [i for i, e in enumerate(res.events)
            if e.event_type == EventType.MISCONTROL]


def test_control_v2_is_on_by_default_and_can_be_disarmed(monkeypatch):
    from event_chain import _control_v2_on
    monkeypatch.delenv("PLOFA_CONTROL_V2", raising=False)
    assert _control_v2_on(), "owner decision 2026-12-21: ON by default"
    monkeypatch.setenv("PLOFA_CONTROL_V2", "0")
    assert not _control_v2_on(), "=0 must restore the legacy turnover"


def test_off_a_miscontrol_ends_the_possession(monkeypatch):
    res = _possession(monkeypatch, control_v2=False)
    idx = _miscontrol_positions(res)
    assert idx, "the fixture produced no miscontrol - it proves nothing"
    assert res.possession_lost
    after = res.events[idx[0] + 1:]
    assert not any((e.metadata or {}).get("after_miscontrol") for e in after)


def test_on_the_attacking_side_recovers_its_own_miscontrol(monkeypatch):
    res = _possession(monkeypatch, control_v2=True, loose="attack")
    idx = _miscontrol_positions(res)
    assert idx, "the fixture produced no miscontrol - it proves nothing"
    nxt = res.events[idx[0] + 1]
    assert nxt.event_type == EventType.BALL_RECOVERY
    assert nxt.metadata.get("after_miscontrol") is True
    # ...and play continues: the recovery is not a turnover.
    assert not any(e.event_type == EventType.TURNOVER
                   for e in res.events[idx[0] + 1: idx[0] + 3])


def test_on_the_defence_can_still_win_the_loose_ball(monkeypatch):
    res = _possession(monkeypatch, control_v2=True, loose="defence")
    idx = _miscontrol_positions(res)
    assert idx, "the fixture produced no miscontrol - it proves nothing"
    assert res.possession_lost
    assert not any((e.metadata or {}).get("after_miscontrol")
                   for e in res.events)
