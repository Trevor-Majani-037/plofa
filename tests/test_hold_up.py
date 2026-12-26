"""Pins for the striker's link drop being bounded by the ball's reach.

2026-12-20: `hold_up_target` used to return `ball_x - 6` unconditionally, so a
striker was steered to the halfway line all match and became the team's main
passing hub (measured: Lige-8 ST 103 passes in a stored match; 60 in a probe,
match high, versus 26 after the fix). A link drop is only a link if the ball is
near enough to receive.
"""
import striker_behavior as SB
from striker_behavior import StrikerSpatialProfile


def _prof():
    return StrikerSpatialProfile()


def test_legacy_when_no_position_given():
    # No striker_x -> byte-identical old target.
    tx, _ = _prof().hold_up_target(50.0, 34.0, True)
    assert tx == 44.0


def test_drops_to_link_when_ball_is_near():
    tx, _ = _prof().hold_up_target(52.0, 34.0, True, striker_x=60.0)
    assert tx == 46.0


def test_never_retreats_when_ball_is_far():
    tx, _ = _prof().hold_up_target(40.0, 34.0, True, striker_x=60.0)
    assert tx == 60.0, "striker must keep his depth, not drop 20 m to link"


def test_mirror_invariant():
    right, _ = _prof().hold_up_target(40.0, 34.0, True, striker_x=60.0)
    left, _ = _prof().hold_up_target(65.0, 34.0, False, striker_x=45.0)
    assert left == 105.0 - right


def test_flag_off_restores_old_drop(monkeypatch):
    monkeypatch.setattr(SB, "HOLD_UP_TIGHT", False)
    tx, _ = _prof().hold_up_target(40.0, 34.0, True, striker_x=60.0)
    assert tx == 35.0


def test_pin_floor_keeps_striker_ahead_near_backline():
    tx_r, _ = _prof().hold_up_target(52.0, 34.0, True, striker_x=60.0, pin_floor_nx=66.0)
    tx_l, _ = _prof().hold_up_target(53.0, 34.0, False, striker_x=45.0, pin_floor_nx=66.0)
    assert tx_r >= 66.0
    assert tx_l <= 105.0 - 66.0
    assert tx_l == 105.0 - tx_r


def test_should_hold_up_false_in_own_half():
    p = _prof()
    p.hold_up_instinct = 1.0
    assert SB.StrikerBehaviorEngine.should_hold_up(p, 70.0, 34.0, True, 45.0, 34.0, rng=lambda: 0.0) is False
    assert SB.StrikerBehaviorEngine.should_hold_up(p, 35.0, 34.0, False, 60.0, 34.0, rng=lambda: 0.0) is False
