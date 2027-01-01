"""Carrier vision realism + unified perception (2027-01-01).

Pins:
1. ``PLOFA_VISION_REALISM`` and ``PLOFA_UNIFIED_PERCEPTION`` default ON
   (``=0`` restores the legacy gate).
2. OFF: seen opponents are exact true coordinates (legacy cleanliness).
3. ON: a seen opponent is read with attribute/distance noise, never copied.
4. ON: near-field awareness is fuzzy (clarity < 1, noisy position) even for
   an elite reader.
5. ON: working-memory recall extrapolates the last-seen velocity instead of
   freezing the last-seen coordinate.
6. Attack reads use perceived motion cues: a runner heading forward gains
   lead, a closing defender affects the lane, a shifting keeper affects the
   shot read; an engine with no cues (or an unseen man) is unchanged.
7. Attack reads discount fuzzy memory (clarity) toward neutral.
8. Unified perception: a pre-built scene reaches the decision pipeline and
   ``perceive`` is not re-run; the brain's tokens/blocks come from that scene.
"""

import math
from types import SimpleNamespace

import pytest

import attacking_authority as aa
import onball_vision as ov


class _PE:
    def __init__(self):
        self._pos = {}

    def place(self, name, x, y):
        self._pos[name] = (x, y)

    def get_position(self, name):
        return self._pos[name]


class _MotionPE(_PE):
    def __init__(self, motions=None, clarities=None):
        super().__init__()
        self._motion = dict(motions or {})
        self._clarity = dict(clarities or {})

    def motion_cue(self, name):
        return self._motion.get(name, (0.0, 0.0, 0.0))

    def clarity_for(self, name):
        return self._clarity.get(name, 1.0)


def _player(name="Carrier", vision=100.0, anticipation=100.0,
            composure=70.0, position="CM"):
    return SimpleNamespace(
        name=name,
        position=position,
        dna=SimpleNamespace(
            mental=SimpleNamespace(vision=vision, anticipation=anticipation,
                                   composure=composure),
            physical=SimpleNamespace(stamina=100.0),
            technical=SimpleNamespace(finishing=70.0, long_shots=60.0),
            passing=SimpleNamespace(short_passing=70.0, long_passing=65.0,
                                    through_balls=60.0, switch_play=60.0),
            tendencies=SimpleNamespace(plays_safe=0.4, plays_through_ball=0.2,
                                       switches_play=0.2,
                                       shoots_from_distance=0.3),
        ),
    )


def _tm(name, position="CM"):
    return SimpleNamespace(name=name, position=position)


def test_flags_default_on(monkeypatch):
    monkeypatch.delenv("PLOFA_VISION_REALISM", raising=False)
    monkeypatch.delenv("PLOFA_UNIFIED_PERCEPTION", raising=False)
    assert ov.vision_realism_enabled() is True
    assert ov.unified_perception_enabled() is True
    monkeypatch.setenv("PLOFA_VISION_REALISM", "0")
    monkeypatch.setenv("PLOFA_UNIFIED_PERCEPTION", "0")
    assert ov.vision_realism_enabled() is False
    assert ov.unified_perception_enabled() is False


def _setup(mates, *, vision=100.0, anticipation=100.0, composure=70.0):
    pe = _PE()
    carrier = _player(vision=vision, anticipation=anticipation,
                      composure=composure)
    pe.place("Carrier", 50.0, 34.0)
    squad = []
    for name, dx, dy, pos in mates:
        pe.place(name, 50.0 + dx, 34.0 + dy)
        squad.append(_tm(name, pos))
    return pe, carrier, squad


def test_off_keeps_seen_opponent_exact(monkeypatch):
    monkeypatch.setattr(ov, "ONBALL_VISION", True)
    monkeypatch.setenv("PLOFA_VISION_REALISM", "0")
    ov.clear_state()
    pe, carrier, squad = _setup([("Mate", 5, 0, "CM")], vision=55.0,
                                anticipation=55.0, composure=55.0)
    pe.place("Marker", 62.0, 35.0)
    _, meta, vpe = ov.view_for_scene(
        carrier, squad, 50.0, 34.0, True, 0.0, 10.0,
        facing=0.0, under_pressure=True, flight_s=0.1,
        position_engine=pe, opponents=[_tm("Marker", "CB")])
    assert meta["opp_seen"] == 1
    assert meta["vision_realism"] is False
    assert vpe.get_position("Marker") == (62.0, 35.0)
    assert vpe.clarity_for("Marker") == 1.0


def test_on_reads_seen_opponent_with_noise(monkeypatch):
    monkeypatch.setattr(ov, "ONBALL_VISION", True)
    monkeypatch.setenv("PLOFA_VISION_REALISM", "1")
    ov.clear_state()
    pe, carrier, squad = _setup([("Mate", 5, 0, "CM")], vision=55.0,
                                anticipation=55.0, composure=55.0)
    pe.place("Marker", 62.0, 35.0)
    _, meta, vpe = ov.view_for_scene(
        carrier, squad, 50.0, 34.0, True, 0.0, 10.0,
        facing=0.0, under_pressure=True, flight_s=0.1,
        position_engine=pe, opponents=[_tm("Marker", "CB")])
    assert meta["opp_seen"] == 1
    assert meta["vision_realism"] is True
    x, y = vpe.get_position("Marker")
    # Not the exact true coordinate, but still a plausible read nearby.
    assert (abs(x - 62.0) + abs(y - 35.0)) > 1e-6
    assert abs(x - 62.0) < 2.0 and abs(y - 35.0) < 2.0


def test_on_near_field_is_fuzzy_even_for_elite_reader(monkeypatch):
    monkeypatch.setattr(ov, "ONBALL_VISION", True)
    monkeypatch.setenv("PLOFA_VISION_REALISM", "1")
    ov.clear_state()
    pe, carrier, squad = _setup([("Square", -8, 0, "CM")])  # behind, 8 m
    seen, meta, vpe = ov.view_for_scene(
        carrier, squad, 50.0, 34.0, True, 0.0, 10.0,
        facing=0.0, under_pressure=True, flight_s=0.1,
        position_engine=pe)
    assert "Square" in {p.name for p in seen}
    assert vpe.clarity_for("Square") < 1.0
    sx, sy = vpe.get_position("Square")
    assert (abs(sx - 42.0) + abs(sy - 34.0)) > 1e-6


def test_on_memory_recall_is_velocity_predicted(monkeypatch):
    monkeypatch.setattr(ov, "ONBALL_VISION", True)
    pe = _PE()
    carrier = _player(vision=70.0, anticipation=70.0, composure=70.0)
    pe.place("Carrier", 50.0, 34.0)
    pe.place("Runner", 62.0, 34.0)
    squad = [_tm("Runner", "ST")]

    def read(flag):
        if flag:
            monkeypatch.setenv("PLOFA_VISION_REALISM", "1")
        else:
            monkeypatch.setenv("PLOFA_VISION_REALISM", "0")
        ov.clear_state()
        pe.place("Runner", 62.0, 34.0)
        ov.view_for_scene(carrier, squad, 50.0, 34.0, True, 0.0, 10.0,
                          facing=0.0, under_pressure=True, flight_s=0.1,
                          position_engine=pe)
        # 0.2 s later the runner has moved 1.4 m forward (7 m/s).
        pe.place("Runner", 63.4, 34.0)
        ov.view_for_scene(carrier, squad, 50.0, 34.0, True, 0.2, 10.0,
                          facing=0.0, under_pressure=True, flight_s=0.1,
                          position_engine=pe)
        # Then he leaves the cone; at t=1.0 the carrier recalls him.
        pe.place("Runner", 30.0, 34.0)
        _, meta, vpe = ov.view_for_scene(
            carrier, squad, 50.0, 34.0, True, 1.0, 10.0,
            facing=0.0, under_pressure=True, flight_s=0.1,
            position_engine=pe)
        assert meta["memory_seen"] == 1
        return vpe.get_position("Runner")[0]

    off_x = read(False)
    on_x = read(True)
    assert abs(off_x - 63.4) < 1e-6       # frozen last-seen spot
    # Realism extrapolates the runner forward (plus small reading noise).
    assert on_x > off_x + 1.0
    assert on_x < 72.0


def test_attack_read_uses_runner_motion_lead():
    pe = _MotionPE({"runner": (5.0, 0.0, 0.9)})
    pe.place("runner", 80.0, 34.0)
    mates = [_tm("runner", "ST")]
    moving = aa.build_attack_read(
        _player(), 60, 34, mates, [], pe, attacks_right=True)
    static_pe = _MotionPE()
    static_pe.place("runner", 80.0, 34.0)
    static = aa.build_attack_read(
        _player(), 60, 34, mates, [], static_pe, attacks_right=True)
    assert moving.options[0].lead > 0.5
    assert static.options[0].lead == 0.0
    s_move, _ = aa.choose_pass_target(
        moving, _player(), intent=SimpleNamespace(value="PROGRESSIVE_PASS"),
        rng=None)
    s_stat, _ = aa.choose_pass_target(
        static, _player(), intent=SimpleNamespace(value="PROGRESSIVE_PASS"),
        rng=None)
    assert s_move is not None and s_stat is not None


def test_attack_read_discounts_fuzzy_memory():
    mate = {"runner": (80.0, 34.0)}
    # A blocker right on the lane next to the receiver: both lane and
    # openness read as fully shut when the sighting is crisp.
    opp = [("blocker", 79.0, 34.0, "CB")]
    pe_clear = _MotionPE(clarities={"runner": 1.0})
    pe_clear.place("runner", *mate["runner"])
    pe_fuzzy = _MotionPE(clarities={"runner": 0.3})
    pe_fuzzy.place("runner", *mate["runner"])
    mates = [_tm("runner", "ST")]
    intent = SimpleNamespace(value="PROGRESSIVE_PASS")
    clear = aa.build_attack_read(
        _player(), 60, 34, mates, opp, pe_clear, attacks_right=True)
    fuzzy = aa.build_attack_read(
        _player(), 60, 34, mates, opp, pe_fuzzy, attacks_right=True)
    assert clear.options[0].lane < 0.2
    assert clear.options[0].receiver_open < 0.2
    assert fuzzy.options[0].clarity == pytest.approx(0.3)
    # The blocked lane is softened toward neutral when the read is fuzzy, so
    # the scoring sees a less-certain obstacle and rates the ball higher.
    c_score = aa.score_pass_options(clear, _player(), intent)[0].score
    f_score = aa.score_pass_options(fuzzy, _player(), intent)[0].score
    assert f_score > c_score


def test_assess_shot_reads_moving_keeper_and_closing_defender():
    p = _player()
    p.position = "ST"
    base_opps = [("gk", 102.0, 34.0, "GK"), ("cb", 93.0, 31.0, "CB")]
    pe_static = _MotionPE()
    for n, x, y, _ in base_opps:
        pe_static.place(n, x, y)
    pe_gk_moving = _MotionPE({"gk": (0.0, 4.0, 1.0)})
    for n, x, y, _ in base_opps:
        pe_gk_moving.place(n, x, y)
    pe_cb_closing = _MotionPE({"cb": (0.0, 2.5, 1.0)})
    for n, x, y, _ in base_opps:
        pe_cb_closing.place(n, x, y)

    static = aa.assess_shot(p, 84, 34, True, base_opps)
    gk_moving = aa.assess_shot(p, 84, 34, True, base_opps,
                               position_pe=pe_gk_moving)
    cb_closing = aa.assess_shot(p, 84, 34, True, base_opps,
                                position_pe=pe_cb_closing)
    assert static.meta.get("motion_used") in (False, None)
    assert gk_moving.meta.get("keeper_factor", 0) > static.meta.get(
        "keeper_factor", 0)
    assert cb_closing.meta.get("motion_used") is True
    assert cb_closing.belief < static.belief


def test_unified_perception_pre_scene_reaches_brain(monkeypatch):
    import brain_integration as bi
    import situational_decision as sd

    # The seam accepts the caller's scene and builds the sensor vector from
    # exactly those lists + that perceived engine (no second gate).
    pe = _MotionPE(clarities={"mate": 0.6})
    pe.place("Carrier", 60.0, 34.0)
    pe.place("mate", 78.0, 30.0)
    mate = _tm("mate", "ST")
    opp = _tm("opp", "CB")
    pe.place("opp", 84.0, 40.0)
    scene = {"teammates": [mate], "defenders": [opp], "position_engine": pe}
    player = _player()
    adopted = sd._adopt_pre_scene(
        player, 60.0, 34.0, scene, False, True, None, 10.0, 0.0)
    assert adopted is not None
    vec, mates, opps, engine = adopted
    assert mates == [mate] and opps == [opp] and engine is pe
    assert len(vec) >= 24
    assert sd._adopt_pre_scene(player, 60.0, 34.0, None, False, True,
                               None, 10.0, 0.0) is None
    assert sd._adopt_pre_scene(player, 60.0, 34.0, {"teammates": []},
                               False, True, None, 10.0, 0.0) is None

    # The router forwards scene_hint all the way to the situational brain.
    captured = {}

    def _fake_situational(*args, **kwargs):
        captured.update(kwargs)
        return "decision"

    monkeypatch.setattr(bi, "_maybe_situational", _fake_situational)
    out = bi.NeuralDecisionBrain.decide(
        player, 60.0, 34.0, [mate], [opp], pe, None, False, True, None,
        scene_hint=scene)
    assert out == "decision"
    assert captured.get("scene_hint") is scene


def test_unified_perception_skips_perceive_in_decide(monkeypatch):
    import brain_integration as bi
    import perception
    import situation_tokens
    import situational_decision as sd

    class _FakeBrain:
        pass

    monkeypatch.setattr(sd, "SituationalBrain", _FakeBrain)
    monkeypatch.setattr(bi, "_resolve_brain", lambda player: _FakeBrain())
    monkeypatch.setattr(sd, "_resolve_mind", lambda player: None)
    monkeypatch.setattr(bi, "_player_score_diff", lambda gs, ar: 0.0)

    called = {"perceive": 0}

    def _perceive_boom(*a, **k):
        called["perceive"] += 1
        raise AssertionError("perceive must not run with pre_scene")

    monkeypatch.setattr(perception, "perceive", _perceive_boom)

    class _Sentinel(RuntimeError):
        pass

    def _stop(*a, **k):
        raise _Sentinel()

    monkeypatch.setattr(situation_tokens, "entity_tokens", _stop)

    pe = _MotionPE()
    pe.place("Carrier", 60.0, 34.0)
    pe.place("mate", 78.0, 30.0)
    mate = _tm("mate", "ST")
    scene = {"teammates": [mate], "defenders": [], "position_engine": pe}
    player = _player()
    with pytest.raises(_Sentinel):
        sd.SituationalDecisionBrain.decide(
            player, 60.0, 34.0, [mate], [], pe, None, False, True, None,
            minute=10.0, pre_scene=scene)
    assert called["perceive"] == 0


def test_legacy_perceive_still_runs_without_pre_scene(monkeypatch):
    import brain_integration as bi
    import perception
    import situational_decision as sd

    class _FakeBrain:
        pass

    monkeypatch.setattr(sd, "SituationalBrain", _FakeBrain)
    monkeypatch.setattr(bi, "_resolve_brain", lambda player: _FakeBrain())
    monkeypatch.setattr(sd, "_resolve_mind", lambda player: None)
    monkeypatch.setattr(bi, "_player_score_diff", lambda gs, ar: 0.0)

    called = {"perceive": 0}

    def _perceive_boom(*a, **k):
        called["perceive"] += 1
        raise AssertionError("perceive must not run with pre_scene")

    monkeypatch.setattr(perception, "perceive", _perceive_boom)
    pe = _MotionPE()
    pe.place("Carrier", 60.0, 34.0)
    player = _player()
    with pytest.raises(AssertionError):
        sd.SituationalDecisionBrain.decide(
            player, 60.0, 34.0, [], [], pe, None, False, True, None,
            minute=10.0)
    assert called["perceive"] == 1
