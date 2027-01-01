"""On-ball vision gate tests (2026-12-11).

  1. Disabled -> every teammate visible (pre-2026-12-11 identity).
  2. Facing forward, short pass: the clear cone only (no check).
  3. Near-field awareness: a teammate beside you is known without staring.
  4. Receiving back-to-goal, long unpressed pass: a check sees the forward
     flank AND the man straight ahead, but not the unchecked forward flank.
  5. Under pressure: no check (plays the way he faces).
  6. Keeper visible within the release range, out of the picture beyond it.
  7. Perception range follows vision/anticipation.
  8. Checks alternate shoulders across touches.
  9. A check keeps the body cone (what is behind) and adds one forward flank.

Run:  python -m pytest tests/test_onball_vision.py -q
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import onball_vision as ov


class _PE:
    """Minimal PositionEngine: name -> (x, y)."""

    def __init__(self):
        self._pos = {}

    def place(self, name, x, y):
        self._pos[name] = (x, y)

    def get_position(self, name):
        return self._pos[name]


def _player(name, position="CM", vision=70.0, anticipation=70.0, stamina=100.0):
    return SimpleNamespace(
        name=name,
        position=position,
        dna=SimpleNamespace(
            mental=SimpleNamespace(vision=vision, anticipation=anticipation,
                                   composure=70.0),
            physical=SimpleNamespace(stamina=stamina),
        ),
    )


def _tm(name, position="CM"):
    return SimpleNamespace(name=name, position=position)


def _setup(mates, *, vision=100.0, anticipation=100.0):
    """Carrier at (50,34), teammates given as (name, dx, dy, position)."""
    pe = _PE()
    carrier = _player("Carrier", vision=vision, anticipation=anticipation)
    pe.place("Carrier", 50.0, 34.0)
    squad = []
    for name, dx, dy, pos in mates:
        pe.place(name, 50.0 + dx, 34.0 + dy)
        squad.append(_tm(name, pos))
    return pe, carrier, squad


def _seen_names(seen):
    return {p.name for p in seen}


def test_disabled_is_identity(monkeypatch):
    monkeypatch.setattr(ov, "ONBALL_VISION", False)
    pe, carrier, squad = _setup(
        [("Behind", -10, 0, "CB"), ("Ahead", 12, 0, "ST")])
    seen, meta = ov.view_for(
        carrier, squad, 50.0, 34.0, True, 0.0, 10.0,
        facing=math.pi, under_pressure=True, flight_s=0.1,
        position_engine=pe)
    assert _seen_names(seen) == {"Behind", "Ahead"}
    assert meta["enabled"] is False


def test_short_pass_clear_cone_only(monkeypatch):
    monkeypatch.setattr(ov, "ONBALL_VISION", True)
    ov.clear_state()
    pe, carrier, squad = _setup([
        ("Ahead", 20, 0, "ST"),
        ("Back", -20, 0, "CB"),
        ("LeftBack", -12, -13, "CB"),      # ~20m, bearing ~-133 deg
    ])
    # 0.2 s of flight: no time to check. At 20m these are outside near-field.
    seen, meta = ov.view_for(
        carrier, squad, 50.0, 34.0, True, 0.0, 10.0,
        facing=0.0, under_pressure=False, flight_s=0.2,
        position_engine=pe)
    names = _seen_names(seen)
    assert "Ahead" in names
    assert "Back" not in names and "LeftBack" not in names
    assert meta["checked"] is False
    assert meta["forward_seen"] == 1
    assert meta["forward_hidden"] == 0


def test_opponent_position_is_a_belief_not_truth(monkeypatch):
    """A defender who left the cone is served at his last-seen spot.

    The block stays in every list (lane clearance must face it), but the
    position read through the perceived engine is what the carrier saw or
    remembers, never the true coordinate.
    """
    monkeypatch.setattr(ov, "ONBALL_VISION", True)
    ov.clear_state()
    pe, carrier, squad = _setup([("Mate", 5, 0, "CM")])
    pe.place("Marker", 60.0, 34.0)              # 10 m ahead, in the cone
    opp = [_tm("Marker", "CB")]
    _, meta, _ = ov.view_for_scene(
        carrier, squad, 50.0, 34.0, True, 0.0, 10.0,
        facing=0.0, under_pressure=True, flight_s=0.1,
        position_engine=pe, opponents=opp)
    assert meta["opp_seen"] == 1
    pe.place("Marker", 10.0, 34.0)              # now 40 m behind him
    _, meta2, vpe2 = ov.view_for_scene(
        carrier, squad, 50.0, 34.0, True, 1.0, 10.02,
        facing=0.0, under_pressure=True, flight_s=0.1,
        position_engine=pe, opponents=opp)
    assert meta2["opp_memory"] == 1
    bx, by = vpe2.get_position("Marker")
    # Core invariant: the carrier reads memory, not the true current (10, 34).
    # With PLOFA_VISION_REALISM ON (default) the remembered spot is also
    # velocity-predicted + noised, so it is not exactly the frozen 60.0.
    assert abs(bx - 10.0) > 10.0 and abs(by - 34.0) < 6.0, (
        "the carrier must read his memory, not the true (10, 34)")


def test_nearby_teammate_is_known_without_a_check(monkeypatch):
    monkeypatch.setattr(ov, "ONBALL_VISION", True)
    ov.clear_state()
    pe, carrier, squad = _setup([
        ("Square", -8, 0, "CM"),          # directly behind, 8m
    ])
    seen, meta = ov.view_for(
        carrier, squad, 50.0, 34.0, True, 0.0, 10.0,
        facing=0.0, under_pressure=True, flight_s=0.1,
        position_engine=pe)
    assert "Square" in _seen_names(seen)
    assert meta["checked"] is False


def test_back_to_goal_check_sees_forward_and_behind(monkeypatch):
    """The realistic reception: body turned back toward the passer.

    A check must open the attacking direction (the striker straight ahead),
    keep what is behind, and leave the unchecked forward flank blind.
    """
    monkeypatch.setattr(ov, "ONBALL_VISION", True)
    ov.clear_state()
    # Body toward the passer (-x), attacking +x.
    pe, carrier, squad = _setup([
        ("StraightAhead", 20, 0, "ST"),     # bearing 0
        ("LeftWing", 0, 20, "CM"),          # bearing +90 (checked side)
        ("RightWing", 0, -20, "CM"),        # bearing -90 (unchecked flank)
        ("BehindLeft", -16, 12, "CB"),      # bearing ~143 (body cone)
    ])
    seen, meta = ov.view_for(
        carrier, squad, 50.0, 34.0, True, 0.0, 10.0,
        facing=math.pi, under_pressure=False, flight_s=1.0,
        position_engine=pe)
    names = _seen_names(seen)
    assert meta["checked"] is True
    assert meta["check_side"] == "right"       # side=+1 = +y flank
    assert "StraightAhead" in names            # never blind in front
    assert "LeftWing" in names                 # the checked flank
    assert "BehindLeft" in names               # body still knows behind
    assert "RightWing" not in names            # the unchecked flank
    assert meta["forward_seen"] == 1           # the striker, not the flank


def test_pressure_forbids_the_check(monkeypatch):
    monkeypatch.setattr(ov, "ONBALL_VISION", True)
    ov.clear_state()
    pe, carrier, squad = _setup([
        ("Ahead", 20, 0, "ST"),
        ("BehindRight", -16, 12, "CB"),
    ])
    seen, meta = ov.view_for(
        carrier, squad, 50.0, 34.0, True, 0.0, 10.0,
        facing=0.0, under_pressure=True, flight_s=1.0,
        position_engine=pe)
    assert meta["checked"] is False
    assert "Ahead" in _seen_names(seen)
    assert "BehindRight" not in _seen_names(seen)


def test_keeper_visible_within_release_range(monkeypatch):
    monkeypatch.setattr(ov, "ONBALL_VISION", True)
    ov.clear_state()
    pe, carrier, squad = _setup(
        [("Keeper", -25, 0, "GK"), ("Ahead", 20, 0, "ST")])
    seen, _ = ov.view_for(
        carrier, squad, 50.0, 34.0, True, 0.0, 10.0,
        facing=math.pi, under_pressure=True, flight_s=0.1,
        position_engine=pe)
    assert "Keeper" in _seen_names(seen)


def test_keeper_out_of_picture_beyond_release_range(monkeypatch):
    monkeypatch.setattr(ov, "ONBALL_VISION", True)
    ov.clear_state()
    pe, carrier, squad = _setup(
        [("Keeper", -55, 0, "GK"), ("Ahead", 20, 0, "ST")])
    seen, _ = ov.view_for(
        carrier, squad, 50.0, 34.0, True, 0.0, 10.0,
        facing=math.pi, under_pressure=True, flight_s=0.1,
        position_engine=pe)
    assert "Keeper" not in _seen_names(seen)


def test_range_scales_with_perception(monkeypatch):
    monkeypatch.setattr(ov, "ONBALL_VISION", True)
    ov.clear_state()
    # Low vision + anticipation -> short range.
    pe, carrier, squad = _setup([("Far", 60, 0, "ST")],
                                vision=5.0, anticipation=5.0)
    seen, meta = ov.view_for(
        carrier, squad, 50.0, 34.0, True, 0.0, 10.0,
        facing=0.0, under_pressure=True, flight_s=0.1,
        position_engine=pe)
    assert "Far" not in _seen_names(seen)
    assert meta["range_m"] < 45.0

    # Same ball, elite reader.
    ov.clear_state()
    pe2, carrier2, squad2 = _setup([("Far", 60, 0, "ST")],
                                   vision=100.0, anticipation=100.0)
    seen2, meta2 = ov.view_for(
        carrier2, squad2, 50.0, 34.0, True, 0.0, 10.0,
        facing=0.0, under_pressure=True, flight_s=0.1,
        position_engine=pe2)
    assert "Far" in _seen_names(seen2)
    assert meta2["range_m"] > meta["range_m"]


def test_checks_alternate_shoulders(monkeypatch):
    monkeypatch.setattr(ov, "ONBALL_VISION", True)
    ov.clear_state()
    pe, carrier, squad = _setup([
        ("LeftFlank", 0, 22, "CM"),        # bearing +90
        ("RightFlank", 0, -22, "CM"),      # bearing -90
    ])
    seen_r, meta_r = ov.view_for(
        carrier, squad, 50.0, 34.0, True, 10.0, 10.0,
        facing=0.0, under_pressure=False, flight_s=1.0,
        position_engine=pe)
    seen_l, meta_l = ov.view_for(
        carrier, squad, 50.0, 34.0, True, 12.0, 10.0,
        facing=0.0, under_pressure=False, flight_s=1.0,
        position_engine=pe)
    assert meta_r["check_side"] == "right"
    assert meta_l["check_side"] == "left"
    assert "LeftFlank" in _seen_names(seen_r)
    assert "LeftFlank" not in _seen_names(seen_l)
    assert "RightFlank" in _seen_names(seen_l)
    assert "RightFlank" not in _seen_names(seen_r)


def test_check_keeps_body_cone_and_one_forward_flank(monkeypatch):
    """Body facing the passer: the check must not cost him the rear view."""
    monkeypatch.setattr(ov, "ONBALL_VISION", True)
    ov.clear_state()
    pe, carrier, squad = _setup([
        ("StraightBehind", -20, 0, "CB"),   # bearing 180
        ("BehindRight", -16, -12, "CB"),    # bearing ~-143
        ("ForwardLeft", 14, 14, "LW"),      # bearing ~45 (checked flank)
        ("ForwardRight", 14, -14, "LW"),    # bearing ~-45 (unchecked flank)
    ])
    seen, meta = ov.view_for(
        carrier, squad, 50.0, 34.0, True, 0.0, 10.0,
        facing=math.pi, under_pressure=False, flight_s=1.0,
        position_engine=pe)
    names = _seen_names(seen)
    assert meta["checked"] is True
    assert "StraightBehind" in names
    assert "BehindRight" in names
    assert "ForwardLeft" in names
    assert "ForwardRight" not in names
    assert meta["forward_hidden"] == 1


def test_working_memory_recalls_recent_teammate_at_last_seen_spot(monkeypatch):
    """A teammate seen on a prior scan survives briefly in working memory at
    his LAST-SEEN coordinates when the carrier is pressed on the next touch."""
    monkeypatch.setattr(ov, "ONBALL_VISION", True)
    monkeypatch.setenv("PLOFA_VISION_REALISM", "0")  # legacy frozen-recall contract
    ov.clear_state()
    pe, carrier, squad = _setup([
        ("Ahead", 20, 0, "ST"),
        ("Flank", 0, 22, "RW"),
    ], vision=90.0, anticipation=90.0)
    seen1, meta1, pe1 = ov.view_for_scene(
        carrier, squad, 50.0, 34.0, True, 10.0, 10.0,
        facing=0.0, under_pressure=False, flight_s=1.0,
        position_engine=pe)
    assert meta1["checked"] is True
    assert "Flank" in _seen_names(seen1)
    assert pe1.clarity_for("Flank") == 1.0

    # 0.9s later Flank has sprinted 8m deeper, and carrier is under pressure
    # facing backward (no check). Flank must be recalled at his LAST-SEEN
    # position (50, 56), NOT his new true position (58, 56).
    pe.place("Flank", 58.0, 56.0)
    seen2, meta2, pe2 = ov.view_for_scene(
        carrier, squad, 50.0, 34.0, True, 10.9, 10.0,
        facing=math.pi, under_pressure=True, flight_s=0.2,
        position_engine=pe)
    assert meta2["checked"] is False
    assert meta2["memory_seen"] >= 1
    assert "Flank" in _seen_names(seen2)
    assert pe2.get_position("Flank") == (50.0, 56.0)
    assert pe2.clarity_for("Flank") < 1.0


def test_touchline_carrier_checks_infield_first(monkeypatch):
    """A player on the touchline looks infield toward the pitch, not out of bounds."""
    monkeypatch.setattr(ov, "ONBALL_VISION", True)
    ov.clear_state()
    pe = _PE()
    carrier = _player("Winger", "LW", vision=85.0, anticipation=85.0)
    pe.place("Winger", 55.0, 8.0)       # near y=0 touchline
    pe.place("InfieldCM", 62.0, 28.0)   # infield (+y)
    squad = [_tm("InfieldCM", "CM")]
    # Wait: near y=0, infield is +y -> side=+1 ("right") when attacks_right=True.
    # Now test near y=60 (opposite touchline): infield is -y -> side=-1 ("left").
    pe2 = _PE()
    carrier2 = _player("RWinger", "RW", vision=85.0, anticipation=85.0)
    pe2.place("RWinger", 55.0, 60.0)
    pe2.place("InfieldCM", 62.0, 40.0)
    seen, meta, _ = ov.view_for_scene(
        carrier2, squad, 55.0, 60.0, True, 10.0, 10.0,
        facing=0.0, under_pressure=False, flight_s=1.0,
        position_engine=pe2)
    assert meta["checked"] is True
    assert meta["check_side"] == "left"
    assert "InfieldCM" in _seen_names(seen)


def test_elite_scanner_checks_on_faster_pass_than_poor_scanner(monkeypatch):
    """Attribute-scaled scan speed: elite vision scans on 0.45s flight; poor doesn't."""
    monkeypatch.setattr(ov, "ONBALL_VISION", True)
    ov.clear_state()
    pe, elite, squad = _setup([("Wing", 0, 22, "RW")],
                              vision=95.0, anticipation=95.0)
    _, meta_elite, _ = ov.view_for_scene(
        elite, squad, 50.0, 34.0, True, 10.0, 10.0,
        facing=0.0, under_pressure=False, flight_s=0.45,
        position_engine=pe)
    assert meta_elite["checked"] is True

    ov.clear_state()
    pe2, poor, squad2 = _setup([("Wing", 0, 22, "RW")],
                               vision=20.0, anticipation=20.0)
    _, meta_poor, _ = ov.view_for_scene(
        poor, squad2, 50.0, 34.0, True, 10.0, 10.0,
        facing=0.0, under_pressure=False, flight_s=0.45,
        position_engine=pe2)
    assert meta_poor["checked"] is False


def test_gaze_publishes_to_ball_vision(monkeypatch):
    """On-ball checks publish back to ball_vision.facing_for (unified head)."""
    import ball_vision as bv
    monkeypatch.setattr(ov, "ONBALL_VISION", True)
    ov.clear_state()
    bv.clear_caches()
    pe, carrier, squad = _setup([("Ahead", 20, 0, "ST")],
                              vision=90.0, anticipation=90.0)
    _, meta, ppe = ov.view_for_scene(
        carrier, squad, 50.0, 34.0, True, 10.0, 10.0,
        facing=0.0, under_pressure=False, flight_s=1.0,
        position_engine=pe)
    assert meta["checked"] is True
    held = bv.facing_for(ppe, "Carrier")
    assert held is not None
    assert abs(held - ov.CHECK_FLANK_RAD) < 1e-6
    bv.clear_caches()


def test_elite_shot_not_vetoed_by_backward_unmarked_cb():
    """Rule 1 (elite_shot) inside 20m must not be vetoed by an unmarked CB behind."""
    from attacking_matrix import AttackingMatrix, shot_score, strategic_value
    from tests.test_attacking_matrix import _make_engine, _make_squad, _place, _player, _outfield_teammates

    att = _make_squad("Att FC")
    d = _make_squad("Def FC")
    pe, _ = _make_engine(att, d)
    st = _player(att, "ST")
    cb = _player(att, "CB")
    gk_d = _player(d, "GK")
    _place(pe, att, {st.name: (93.5, 34.0), cb.name: (40.0, 34.0)})
    for tm in _outfield_teammates(att, st):
        if tm.name != cb.name:
            _place(pe, att, {tm.name: (42.0, 34.0)})
    _place(pe, d, {gk_d.name: (104.0, 34.0)})
    for dp in d:
        if dp.name != gk_d.name:
            _place(pe, d, {dp.name: (20.0, 10.0)})

    s = shot_score(93.5, 34.0, d, pe, attacks_right=True, dna=st.dna)
    cb_val = strategic_value(93.5, 34.0, 40.0, 34.0, d, pe, attacks_right=True)
    assert s >= 0.50, f"test setup should have elite shot score, got {s}"
    # Ensure the test specifically exercises the old veto regime if cb_val >= s
    dec = AttackingMatrix.decide(
        st, _outfield_teammates(att, st), d, 93.5, 34.0,
        position_engine=pe, attacks_right=True, scenario="balanced",
    )
    assert dec.action == "SHOOT", (
        f"Expected SHOOT (shot={s:.3f}, cb_val={cb_val:.3f}), got {dec.action} ({dec.reason})"
    )


def test_possession_chain_onball_vision_stamps_all_passes_and_tb(monkeypatch):
    """End-to-end PossessionChain with onball_vision ON: every pass & TB
    carries onball_vision metadata and never picks a hidden receiver unless
    the empty-vision nearest fallback fired."""
    import random
    from event_chain import ChainDispatcher
    from match_engine import EventType, MatchState
    from tests.test_attacking_matrix import _make_engine, _make_squad

    random.seed(42)
    monkeypatch.setattr(ov, "ONBALL_VISION", True)
    ov.clear_state()
    att = _make_squad("Att FC")
    d = _make_squad("Def FC")
    pe, prof = _make_engine(att, d)

    pass_events = []
    for m in range(1, 25):
        res = ChainDispatcher.possession(
            m, "Att FC", att, prof, MatchState(), 4,
            defending_players=d, position_engine=pe,
            context_x=45.0, context_y=34.0, attacks_right=True,
        )
        for ev in res.events:
            if ev.event_type in (
                EventType.PASS, EventType.PROGRESSIVE_PASS,
                EventType.SWITCH_OF_PLAY, EventType.THROUGH_BALL,
            ):
                pass_events.append(ev)
    assert pass_events, "Expected pass events from PossessionChain"
    for ev in pass_events:
        ov_meta = (ev.metadata or {}).get("onball_vision")
        assert ov_meta is not None and ov_meta.get("enabled") is True
        if ov_meta.get("fallback") != "nearest":
            assert ov_meta.get("chosen_seen") is True, (
                f"{ev.event_type.name} picked unseen target: {ov_meta}"
            )
        else:
            # The empty-vision valve admits EXACTLY one man; he must be named
            # and must be counted in the carrier's world, otherwise the valve
            # is being used as cover for a truly blind selection.
            assert ov_meta.get("fallback_target"), (
                f"valve fired without naming its emergency target: {ov_meta}")
            assert ov_meta.get("chosen_seen") is True, (
                f"valve pass still went to a man outside the emergency set: "
                f"{ov_meta}")


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
