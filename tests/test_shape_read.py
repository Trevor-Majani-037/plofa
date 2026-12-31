"""Player-read shape discipline (2026-12-28, PLOFA_SHAPE_READ default OFF).

Five linked behaviours, each from the player's own eyes (perceived ball +
perceived/remembered actors via fullback_support.build_player_read):

1. CB splits across the back line (gap between partner and FB, not the ball)
   and comes across as cover when his partner is stepped to.
2. FB reads the CB and holds the outside lane / steps up a few metres once
   the CB has taken the inside gap.
3. Winger defaults to the touchline and refuses drift toward the ball while
   no cut-inside / box / byline run owns him.
4. Out of possession: goal-side of the believed ball, level with the line he
   can see; poor readers stay short of goal-side.
5. Press cycle: once the ball goes past him, the presser returns to the gap
   he left, goal-side, before looking for the next man; work rate and stamina
   decide the commitment.
"""

import math
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(__file__))


def _read(ball_x=40.0, ball_y=30.0, mates=None, opps=None, carrier=None):
    """A minimal FBRead-shaped duck-type (perceived coords only)."""
    return SimpleNamespace(
        ball_x=float(ball_x), ball_y=float(ball_y),
        mates=dict(mates or {}), opps=dict(opps or {}),
        carrier=carrier,
        opp_positions=lambda: [
            (float(x), float(y)) for (_p, x, y) in (opps or {}).values()
        ],
    )


def _dna(positioning=80.0, decisions=80.0, anticipation=80.0,
         work_rate=80.0, stamina=80.0):
    return SimpleNamespace(
        mental=SimpleNamespace(
            positioning=positioning, decisions=decisions,
            anticipation=anticipation, work_rate=work_rate,
        ),
        physical=SimpleNamespace(stamina=stamina),
    )


def _player(dna=None):
    return SimpleNamespace(dna=dna or _dna())


# ---------------------------------------------------------------------------
# Flag gate
# ---------------------------------------------------------------------------

def test_shape_read_flag_default_on():
    import shape_read as sr
    old = os.environ.pop("PLOFA_SHAPE_READ", None)
    try:
        assert sr.shape_read_enabled() is True
        os.environ["PLOFA_SHAPE_READ"] = "0"
        assert sr.shape_read_enabled() is False
        os.environ["PLOFA_SHAPE_READ"] = "1"
        assert sr.shape_read_enabled() is True
    finally:
        if old is None:
            os.environ.pop("PLOFA_SHAPE_READ", None)
        else:
            os.environ["PLOFA_SHAPE_READ"] = old


# ---------------------------------------------------------------------------
# 1. CB: split lane between partner and FB; cover pressed partner
# ---------------------------------------------------------------------------

def test_cb_splits_between_partner_and_fullback_not_toward_the_ball():
    import shape_read as sr
    # Left CB on home_y=24; partner CB at y=22, FB at y=4 -> lane = 13.
    # The ball sits at y=30 (the opposite flank / central): must not pull him.
    r = _read(
        ball_x=55.0, ball_y=30.0,
        mates={"CB2": ("CB", 40.0, 22.0), "LB": ("LB", 40.0, 4.0)},
    )
    tx, ty, mode = sr.cb_in_possession_target(
        40.0, 24.0, 40.0, 24.0, r, True, rq=0.85)
    assert mode == "split"
    assert abs(ty - 13.0) < 0.5, (tx, ty)
    assert abs(ty - 30.0) > 10.0


def test_poor_reader_collapses_toward_the_ball():
    import shape_read as sr
    r = _read(
        ball_x=55.0, ball_y=30.0,
        mates={"CB2": ("CB", 40.0, 22.0), "LB": ("LB", 40.0, 4.0)},
    )
    _tx_g, ty_good, _m = sr.cb_in_possession_target(
        40.0, 24.0, 40.0, 24.0, r, True, rq=0.85)
    _tx_p, ty_poor, _mp = sr.cb_in_possession_target(
        40.0, 24.0, 40.0, 24.0, r, True, rq=0.20)
    # Good reader holds the split lane (13); poor one is pulled toward ball
    # (30) and the midpoint of the two.
    assert abs(ty_good - 13.0) < abs(ty_poor - 13.0)
    assert ty_poor > ty_good


def test_cb_keeps_full_split_when_fullback_is_not_in_his_read():
    import shape_read as sr
    # Partner CB seen at y=43, full-back unseen.  The split must stay a full
    # two-CB width (18 m on my side of him), not collapse to 10 m.
    r = _read(
        ball_x=55.0, ball_y=30.0,
        mates={"CB2": ("CB", 40.0, 43.0)},
    )
    _tx, ty, mode = sr.cb_in_possession_target(
        40.0, 25.0, 40.0, 25.0, r, True, rq=0.85)
    assert mode == "split"
    assert abs(ty - 25.0) < 0.5, ty


def test_cb_comes_across_as_cover_when_partner_is_on_ball_and_stepped_to():
    import shape_read as sr
    r = _read(
        ball_x=40.0, ball_y=22.0,
        mates={"CB2": ("CB", 40.0, 22.0), "LB": ("LB", 40.0, 4.0)},
        opps={"OPP1": ("ST", 41.0, 21.0)},
        carrier="CB2",
    )
    tx, ty, mode = sr.cb_in_possession_target(
        40.0, 24.0, 40.0, 24.0, r, True, rq=0.85)
    assert mode == "cover"
    assert abs(tx - 40.0) < 1.5
    # Level in depth with the partner, a few metres off on the cover side.
    assert abs(ty - (22.0 - sr.CB_COVER_GAP_M)) < 1.0


def test_cb_does_not_cover_when_partner_is_not_pressed():
    import shape_read as sr
    r = _read(
        ball_x=40.0, ball_y=22.0,
        mates={"CB2": ("CB", 40.0, 22.0), "LB": ("LB", 40.0, 4.0)},
        opps={"OPP1": ("ST", 60.0, 22.0)},
        carrier="CB2",
    )
    _tx, _ty, mode = sr.cb_in_possession_target(
        40.0, 24.0, 40.0, 24.0, r, True, rq=0.85)
    assert mode == "split"


# ---------------------------------------------------------------------------
# 2. Full-back reads the CB
# ---------------------------------------------------------------------------

def test_fb_steps_up_when_cb_has_taken_the_inside_gap():
    import shape_read as sr
    # CB is inside the FB's lane (y=14 vs FB y=6) and the ball is ahead.
    r = _read(
        ball_x=55.0, ball_y=20.0,
        mates={"CB1": ("CB", 34.0, 14.0)},
    )
    tx, ty, mode = sr.fb_shape_target(
        26.0, 6.0, 30.0, 8.0, r, True, rq=0.85)
    assert mode == "step_up"
    assert tx > 26.0
    assert tx <= 26.0 + sr.FB_STEP_UP_MAX_M + 1e-6
    assert abs(ty - 6.0) < 1e-6


def test_fb_holds_width_when_cb_has_not_gone_inside():
    import shape_read as sr
    r = _read(
        ball_x=55.0, ball_y=10.0,
        # CB still wide in his own lane (not inside the FB's), not on the ball.
        mates={"CB1": ("CB", 30.0, 8.0)},
    )
    tx, ty, mode = sr.fb_shape_target(
        26.0, 6.0, 30.0, 8.0, r, True, rq=0.85)
    assert mode == "hold_width"
    assert abs(tx - 26.0) < 1e-6
    assert abs(ty - 6.0) < 1e-6


# ---------------------------------------------------------------------------
# 3. Winger: touchline default, refuses drift; yields to an owned run
# ---------------------------------------------------------------------------

def test_winger_holds_touchline_and_refuses_ball_drift():
    import shape_read as sr
    # Ball central (y=30) drags nobody: the winger stays on the touchline.
    r = _read(ball_x=65.0, ball_y=30.0)
    tx, ty, mode = sr.winger_shape_target(
        80.0, 6.0, 70.0, 18.0, r, True, rq=0.85)
    assert mode == "touchline"
    assert abs(ty - sr.WINGER_TOUCHLINE_Y) < 1e-6
    assert abs(ty - 30.0) > 20.0
    # Right-side winger mirrors to the opposite touchline.
    _tx2, ty2, _m2 = sr.winger_shape_target(
        80.0, 62.0, 70.0, 50.0, r, True, rq=0.85)
    assert abs(ty2 - (sr.PITCH_Y - sr.WINGER_TOUCHLINE_Y)) < 1e-6


def test_winger_yields_to_a_cut_box_or_byline_run():
    import shape_read as sr
    r = _read(ball_x=65.0, ball_y=30.0)
    for mode in ("cut", "box", "byline"):
        assert sr.winger_shape_target(
            80.0, 6.0, 70.0, 18.0, r, True, rq=0.85, run_mode=mode) is None
    assert sr.winger_shape_target(
        80.0, 6.0, 70.0, 18.0, r, True, rq=0.85, run_mode=None) is not None


# ---------------------------------------------------------------------------
# 4. Out of possession: goal-side of believed ball, level with seen line
# ---------------------------------------------------------------------------

def test_defender_drops_goal_side_of_perceived_ball_and_seen_line():
    import shape_read as sr
    # Back line seen at x~34; the (believed) ball has gone past it to x=25
    # (attacking frame) -> drop goal-side of the ball, past the line.
    r = _read(
        ball_x=25.0, ball_y=30.0,
        mates={
            "LB": ("LB", 34.0, 6.0),
            "RB": ("RB", 34.0, 62.0),
            "CB2": ("CB", 34.0, 38.0),
        },
    )
    tx, _ty, mode = sr.out_of_possession_target(
        "CB", 34.0, 30.0, 34.0, 30.0, r, True, rq=0.85)
    assert mode == "goal_side"
    assert tx <= 25.0 - sr.GOAL_SIDE_MARGIN_M + 1e-6
    assert tx < 34.0


def test_poor_reader_stays_short_of_goal_side():
    import shape_read as sr
    r = _read(
        ball_x=25.0, ball_y=30.0,
        mates={"LB": ("LB", 34.0, 6.0), "RB": ("RB", 34.0, 62.0)},
    )
    tx_good, _, _ = sr.out_of_possession_target(
        "CB", 34.0, 30.0, 34.0, 30.0, r, True, rq=0.85)
    tx_poor, _, _ = sr.out_of_possession_target(
        "CB", 34.0, 30.0, 34.0, 30.0, r, True, rq=0.20)
    assert tx_poor > tx_good


def test_fullback_tucks_inside_same_side_cb_out_of_possession():
    import shape_read as sr
    # LB sees his same-side CB at y=26 -> he defends 10 m outside that
    # shoulder (16), not parked on the touchline at home_y=6.
    r = _read(
        ball_x=25.0, ball_y=30.0,
        mates={
            "CB1": ("CB", 34.0, 26.0),
            "CB2": ("CB", 34.0, 42.0),
            "RB": ("RB", 34.0, 62.0),
        },
    )
    _tx, ty, _m = sr.out_of_possession_target(
        "LB", 26.0, 6.0, 30.0, 12.0, r, True, rq=0.85)
    assert abs(ty - 16.0) < 1.5, ty
    # Mirrors on the right: RB tucks outside the high CB at y=42.
    _tx2, ty2, _m2 = sr.out_of_possession_target(
        "RB", 26.0, 62.0, 30.0, 56.0, r, True, rq=0.85)
    assert abs(ty2 - 52.0) < 1.5, ty2
    # The back four spans ~36 m, not ~46 m.
    assert abs((ty2 - ty) - 36.0) < 3.0


def test_fullback_with_unseen_cb_still_tucks_in_out_of_possession():
    import shape_read as sr
    r = _read(ball_x=25.0, ball_y=34.0)
    _tx, ty, _m = sr.out_of_possession_target(
        "LB", 26.0, 6.0, 30.0, 6.0, r, True, rq=0.85)
    assert ty >= sr.FB_OOP_TOUCHLINE_M - 1e-6
    assert ty > 9.0, ty


def test_out_of_possession_only_drops_defensive_roles():
    import shape_read as sr
    r = _read(ball_x=25.0, ball_y=30.0)
    assert sr.out_of_possession_target(
        "ST", 60.0, 34.0, 60.0, 34.0, r, True, rq=0.85) is None
    assert sr.out_of_possession_target(
        "LW", 80.0, 6.0, 80.0, 6.0, r, True, rq=0.85) is None


# ---------------------------------------------------------------------------
# 5. Press cycle: return to the gap left, goal-side, work-rate/stamina scaled
# ---------------------------------------------------------------------------

def test_presser_returns_to_the_gap_he_left_once_ball_goes_past():
    import shape_read as sr
    st = sr.ShapeReadState()
    # Pressing at own x=50, ball at x=45 (attacking frame = right).
    r_press = _read(ball_x=45.0, ball_y=30.0)
    sr.observe_press_commit(
        st, "CDM", 50.0, 30.0, 42.0, 34.0, r_press, True,
        pressing=True, has_ball=False)
    assert "CDM" in st.press_gap
    # The ball is played past him: now at x=40 (further goal-side than him).
    r_past = _read(ball_x=40.0, ball_y=32.0)
    out = sr.press_recovery_target(
        st, "CDM", 50.0, 30.0, r_past, True, rq=0.85,
        player=_player(), stamina_pct=95.0)
    assert out is not None
    tx, ty, commitment, mode = out
    assert mode == "recover"
    assert commitment > 0.5
    # Target is goal-side of the believed ball and back toward the gap y.
    assert tx < 40.0
    assert abs(ty - 30.0) < 6.0

    # Ball no longer past him -> he is back level, stops recovering.
    r_back = _read(ball_x=55.0, ball_y=30.0)
    assert sr.press_recovery_target(
        st, "CDM", 50.0, 30.0, r_back, True, rq=0.85,
        player=_player(), stamina_pct=95.0) is None


def test_recovery_commitment_scaled_by_work_rate_and_stamina():
    import shape_read as sr
    r_press = _read(ball_x=45.0, ball_y=30.0)
    r_past = _read(ball_x=40.0, ball_y=32.0)

    def _commitment(player, stamina):
        st = sr.ShapeReadState()
        sr.observe_press_commit(
            st, "CDM", 50.0, 30.0, 42.0, 34.0, r_press, True,
            pressing=True, has_ball=False)
        out = sr.press_recovery_target(
            st, "CDM", 50.0, 30.0, r_past, True, rq=0.80,
            player=player, stamina_pct=stamina)
        return out[2]

    hi = _commitment(_player(_dna(work_rate=95.0, stamina=95.0)), 98.0)
    lo = _commitment(_player(_dna(work_rate=25.0, stamina=30.0)), 25.0)
    assert hi > lo


def test_press_memory_clears_when_team_has_ball():
    import shape_read as sr
    st = sr.ShapeReadState()
    r = _read(ball_x=45.0, ball_y=30.0)
    sr.observe_press_commit(
        st, "CDM", 50.0, 30.0, 42.0, 34.0, r, True,
        pressing=True, has_ball=False)
    assert "CDM" in st.press_gap
    sr.observe_press_commit(
        st, "CDM", 50.0, 30.0, 42.0, 34.0, r, True,
        pressing=True, has_ball=True)
    assert "CDM" not in st.press_gap
    assert not st.press_active.get("CDM")


# ---------------------------------------------------------------------------
# Own-eyes: build_shape_read never serves an unseen actor's true position
# ---------------------------------------------------------------------------

def _shape_world(opp_xy):
    pe = _FakePE({
        "CB1": (30.0, 24.0, "CB"),
        "CB2": (30.0, 44.0, "CB"),
        "LB": (30.0, 6.0, "LB"),
        "OPP": (opp_xy[0], opp_xy[1], "RW"),
    }, rosters={
        "H": ["CB1", "CB2", "LB"],
        "A": ["OPP"],
    })
    return SimpleNamespace(position_engine=pe)


class _FakePE:
    def __init__(self, positions, rosters=None):
        self.states = {}
        for name, (x, y, pos) in positions.items():
            self.states[name] = SimpleNamespace(
                current_x=float(x), current_y=float(y), position=pos,
                velocity_x=0.0, velocity_y=0.0,
            )
        self.team_rosters = dict(rosters or {})

    def get_position(self, name):
        st = self.states.get(name)
        if st is None:
            return None
        return (st.current_x, st.current_y)


class _PerceptionCtx:
    def __init__(self, memory="0"):
        self.memory = memory

    def __enter__(self):
        import perception as p
        self._old_cfg = p.get_perception_config()
        self._old_env = os.environ.get("PLOFA_ACTOR_MEMORY")
        os.environ["PLOFA_ACTOR_MEMORY"] = self.memory
        from perception import PerceptionConfig
        p.set_perception(PerceptionConfig(
            enabled=True, role_blocks=False, fov_deg=100.0,
            range_min=40.0, range_max=40.0, noise_base=0.0,
            max_actors=None, seed=123, ball_vision=False,
        ))
        p.clear_actor_memory()
        try:
            import ball_vision as bv
            bv.clear_caches()
        except Exception:
            pass
        return self

    def __exit__(self, *exc):
        import perception as p
        p.set_perception(self._old_cfg)
        if self._old_env is None:
            os.environ.pop("PLOFA_ACTOR_MEMORY", None)
        else:
            os.environ["PLOFA_ACTOR_MEMORY"] = self._old_env
        p.clear_actor_memory()


def test_build_shape_read_ignores_unseen_opponent_true_position():
    import shape_read as sr
    with _PerceptionCtx(memory="0"):
        eng1 = _shape_world((0.0, 60.0))
        r1 = sr.build_shape_read(
            eng1, "H", "A", "CB1", "CB", 40.0, 30.0, True,
            now_s=10.0, minute=10.0 / 60.0,
            players_by_name={
                "CB1": _player(), "CB2": _player(), "LB": _player(),
            },
            opp_players=[SimpleNamespace(name="OPP", position="RW")],
        )
        eng2 = _shape_world((5.0, 60.0))
        r2 = sr.build_shape_read(
            eng2, "H", "A", "CB1", "CB", 40.0, 30.0, True,
            now_s=10.0, minute=10.0 / 60.0,
            players_by_name={
                "CB1": _player(), "CB2": _player(), "LB": _player(),
            },
            opp_players=[SimpleNamespace(name="OPP", position="RW")],
        )
        assert r1 is not None and r2 is not None
        assert "OPP" not in r1.opps
        assert r1.opps == r2.opps
        tx1, ty1, _ = sr.cb_in_possession_target(
            30.0, 24.0, 30.0, 24.0, r1, True, rq=0.85)
        tx2, ty2, _ = sr.cb_in_possession_target(
            30.0, 24.0, 30.0, 24.0, r2, True, rq=0.85)
        assert (tx1, ty1) == (tx2, ty2)


def test_shape_read_is_deterministic():
    import shape_read as sr
    r = _read(
        ball_x=40.0, ball_y=22.0,
        mates={"CB2": ("CB", 40.0, 22.0), "LB": ("LB", 40.0, 4.0)},
        opps={"OPP1": ("ST", 41.0, 21.0)},
        carrier="CB2",
    )
    a = sr.cb_in_possession_target(40.0, 24.0, 40.0, 24.0, r, True, 0.85)
    b = sr.cb_in_possession_target(40.0, 24.0, 40.0, 24.0, r, True, 0.85)
    assert a == b
