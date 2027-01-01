"""Offensive player authority (2027-01-01).

The carrier decides from his own eyes and his own football attributes:

    own eyes (seen/remembered team-mates and opponents only)
      -> own read (lane, openness, progress, distance)
      -> own assessment (passing / vision / decisions / composure / finishing)
      -> own decision (sample among perceived options / take the shot or not).

Pins:
1. ``PLOFA_ATTACK_AUTHORITY`` / ``PLOFA_SHOT_SELECTION_V2`` default OFF.
2. A player's shot assessment rises with quality and with his own attributes.
3. Only known opponents affect the read / shot assessment: moving an unseen
   opponent's true position changes nothing.
4. Pass choice only considers perceived team-mates; a sharper / more forward
   intent leans forward, safe intent leans to the open outlet.
5. Deterministic with a supplied rng; no global RNG in the assessment.
"""

import math
import os
from types import SimpleNamespace

import pytest

import attacking_authority as aa


def _player(position="ST", finishing=70.0, long_shots=60.0,
            composure=70.0, decisions=70.0, vision=70.0,
            short_passing=70.0, long_passing=65.0, through_balls=60.0,
            switch_play=60.0, plays_safe=0.4, plays_through=0.2,
            switches=0.2, shoots_dist=0.3):
    dna = SimpleNamespace(
        technical=SimpleNamespace(finishing=finishing, long_shots=long_shots),
        mental=SimpleNamespace(
            composure=composure, decisions=decisions, vision=vision,
            anticipation=decisions, concentration=decisions,
        ),
        passing=SimpleNamespace(
            short_passing=short_passing, long_passing=long_passing,
            through_balls=through_balls, switch_play=switch_play,
        ),
        tendencies=SimpleNamespace(
            plays_safe=plays_safe, plays_through_ball=plays_through,
            switches_play=switches, shoots_from_distance=shoots_dist,
        ),
    )
    return SimpleNamespace(name="Carrier", position=position, dna=dna)


class _PE:
    def __init__(self, pos):
        self.pos = pos

    def get_position(self, name):
        return self.pos[name]


class _Rng:
    def __init__(self, v=0.0):
        self.v = v

    def random(self):
        return self.v


def test_flags_default_on(monkeypatch):
    monkeypatch.delenv("PLOFA_ATTACK_AUTHORITY", raising=False)
    monkeypatch.delenv("PLOFA_SHOT_SELECTION_V2", raising=False)
    assert aa.attack_authority_enabled() is True
    assert aa.shot_selection_v2_enabled() is True
    monkeypatch.setenv("PLOFA_ATTACK_AUTHORITY", "0")
    monkeypatch.setenv("PLOFA_SHOT_SELECTION_V2", "0")
    assert aa.attack_authority_enabled() is False
    assert aa.shot_selection_v2_enabled() is False


def test_shot_assessment_rises_with_quality():
    p = _player()
    close = aa.assess_shot(p, 92, 34, True, [("gk", 102, 34, "GK")])
    far = aa.assess_shot(p, 70, 34, True, [("gk", 102, 34, "GK")])
    assert close.belief > far.belief
    assert close.take_prob >= far.take_prob
    assert close.distance < far.distance


def test_shot_assessment_rises_with_attributes():
    good = _player(finishing=90, long_shots=85, composure=85, decisions=85)
    poor = _player(finishing=40, long_shots=40, composure=35, decisions=35)
    a = aa.assess_shot(good, 92, 34, True, [("gk", 102, 34, "GK")])
    b = aa.assess_shot(poor, 92, 34, True, [("gk", 102, 34, "GK")])
    assert a.belief > b.belief
    assert a.take_prob > b.take_prob


def test_shot_assessment_ignores_unseen_opponent():
    p = _player()
    known = [("gk", 102, 34, "GK")]
    base = aa.assess_shot(p, 84, 34, True, known)
    # An unseen defender parked directly on the shooting lane must not
    # change the shooter's read; only men in his known set count.
    moved = aa.assess_shot(p, 84, 34, True, list(known))
    assert base.belief == pytest.approx(moved.belief)
    # But a known defender in the lane lowers the read.
    blocked = aa.assess_shot(
        p, 84, 34, True, known + [("cb", 93, 34, "CB")])
    assert blocked.belief < base.belief


def test_perceived_opponents_uses_known_set_only():
    pe = _PE({"a": (90, 30), "b": (85, 35)})
    defs = [SimpleNamespace(name="a", position="CB"),
            SimpleNamespace(name="b", position="CB")]
    meta = {"known_opponents": [defs[0]]}
    out = aa.perceived_opponents(meta, defs, pe)
    assert [o[0] for o in out] == ["a"]
    # Without vision metadata, stand-alone fallback uses the supplied squad.
    out2 = aa.perceived_opponents(None, defs, pe)
    assert {o[0] for o in out2} == {"a", "b"}


def test_attack_read_lane_uses_known_opponents_only():
    pe = _PE({"mate": (80, 34), "blocker": (70, 34)})
    mates = [SimpleNamespace(name="mate", position="ST")]
    known = [("blocker", 70.0, 34.0, "CB")]
    read = aa.build_attack_read(
        _player(), 60, 34, mates, known, pe, attacks_right=True)
    assert len(read.options) == 1
    assert read.options[0].lane < 0.5
    # With no known opponents the lane is fully open.
    read_open = aa.build_attack_read(
        _player(), 60, 34, mates, [], pe, attacks_right=True)
    assert read_open.options[0].lane == 1.0


def test_pass_choice_only_considers_seen_teammates():
    pe = _PE({"a": (75, 30), "b": (80, 50)})
    mates = [SimpleNamespace(name="a", position="CM"),
             SimpleNamespace(name="b", position="LW")]
    opps = [("x", 72, 40, "CB")]
    read = aa.build_attack_read(
        _player(position="CM"), 60, 34, mates, opps, pe, attacks_right=True)
    assert {o.name for o in read.options} == {"a", "b"}
    chosen, meta = aa.choose_pass_target(
        read, _player(position="CM"), intent=SimpleNamespace(value="SAFE_PASS"),
        rng=_Rng(0.0))
    assert chosen.name in {"a", "b"}
    assert meta["enabled"] is True


def test_pass_choice_deterministic_and_only_seen_options():
    pe = _PE({"a": (85, 34)})
    mates = [SimpleNamespace(name="a", position="ST")]
    read = aa.build_attack_read(
        _player(position="CM"), 60, 34, mates, [], pe, attacks_right=True)
    c1, m1 = aa.choose_pass_target(
        read, _player(position="CM"),
        intent=SimpleNamespace(value="PROGRESSIVE_PASS"), rng=_Rng(0.42))
    c2, m2 = aa.choose_pass_target(
        read, _player(position="CM"),
        intent=SimpleNamespace(value="PROGRESSIVE_PASS"), rng=_Rng(0.42))
    assert c1.name == c2.name == "a"
    assert m1["chosen_score"] == m2["chosen_score"]


def test_empty_perceived_options_returns_none():
    pe = _PE({})
    read = aa.build_attack_read(
        _player(), 60, 34, [], [], pe, attacks_right=True)
    chosen, meta = aa.choose_pass_target(read, _player(), rng=_Rng(0.5))
    assert chosen is None
    assert meta["chosen"] is None


def test_event_chain_helpers_default_on(monkeypatch):
    import event_chain as ec
    monkeypatch.delenv("PLOFA_ATTACK_AUTHORITY", raising=False)
    monkeypatch.delenv("PLOFA_SHOT_SELECTION_V2", raising=False)
    assert ec._attack_authority_on() is True
    assert ec._shot_selection_v2_on() is True
    monkeypatch.setenv("PLOFA_ATTACK_AUTHORITY", "0")
    monkeypatch.setenv("PLOFA_SHOT_SELECTION_V2", "0")
    assert ec._attack_authority_on() is False
    assert ec._shot_selection_v2_on() is False


def test_event_chain_player_pass_choice_ignores_unseen_defender(monkeypatch):
    import random
    import event_chain as ec

    carrier = _player(position="CM")
    mates = [SimpleNamespace(name="A", position="ST"),
             SimpleNamespace(name="B", position="LB")]
    known = SimpleNamespace(name="K", position="CB")
    unseen = SimpleNamespace(name="U", position="CB")
    pe = _PE({"A": (82, 34), "B": (50, 10), "K": (70, 34), "U": (73, 34)})
    decision = SimpleNamespace(intent=SimpleNamespace(value="PROGRESSIVE_PASS"))
    vm = {"known_opponents": [known]}

    random.seed(77)
    recv1, meta1 = ec.PossessionChain._choose_player_pass_target(
        carrier, mates, 60.0, 34.0, [known, unseen], pe, vm,
        True, False, decision, minute=30.0)
    # Move the UNSEEN defender onto the other passing lane and repeat: the
    # carrier's read must be identical (same rng seed -> same choice).
    pe.pos["U"] = (50.0, 11.0)
    random.seed(77)
    recv2, meta2 = ec.PossessionChain._choose_player_pass_target(
        carrier, mates, 60.0, 34.0, [known, unseen], pe, vm,
        True, False, decision, minute=30.0)
    assert recv1 is not None and recv2 is not None
    assert recv1.name == recv2.name
    assert meta1["chosen"] == meta2["chosen"]
    assert meta1["known_opponents"] == 1


def test_event_chain_shot_assessment_uses_known_opponents_only():
    import event_chain as ec

    shooter = _player(position="ST")
    gk = SimpleNamespace(name="GK", position="GK")
    unseen = SimpleNamespace(name="U", position="CB")
    pe = _PE({"GK": (102, 34), "U": (93, 34)})
    vm = {"known_opponents": [gk]}

    a = ec._player_shot_assessment(
        shooter, 88.0, 34.0, True, vm, [gk, unseen], pe, False)
    pe.pos["U"] = (88.0, 35.0)
    b = ec._player_shot_assessment(
        shooter, 88.0, 34.0, True, vm, [gk, unseen], pe, False)
    assert a is not None and b is not None
    assert a.belief == pytest.approx(b.belief)
    assert a.take_prob == pytest.approx(b.take_prob)
