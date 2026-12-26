"""FB autonomous support/overlap/underlap decision (2026-12-26).

Default OFF = legacy byte-identical path.  ON = the fullback acts on his own
perceived read: perception.perceive_offball_scene (cone/range/top-k + actor
memory) and ball_vision.perceive_ball, never on true squad coordinates.
"""

import math
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(__file__))


def test_fb_support_decide_flag_default_on():
    import match_engine as me
    if os.environ.get("PLOFA_FB_SUPPORT_DECIDE") is None:
        assert me.PLOFA_FB_SUPPORT_DECIDE is True


def test_cb_support_constants_present():
    import match_engine as me
    assert isinstance(me.PLOFA_CB_SUPPORT_SHOW, bool)
    assert isinstance(me.PLOFA_CB_SUPPORT_COORD, bool)
    assert isinstance(me.PLOFA_CB_SUPPORT_V2, bool)
    assert isinstance(me.CB_SUPPORT_MAX_NUDGE_W, float)


# ---------------------------------------------------------------------------
# Fake world: a PositionEngine duck-type with spatial states + rosters.
# ---------------------------------------------------------------------------

class _PE:
    def __init__(self, positions, rosters=None):
        self.states = {}
        for name, (x, y, pos) in positions.items():
            self.states[name] = SimpleNamespace(
                current_x=float(x), current_y=float(y), position=pos,
                velocity_x=0.0, velocity_y=0.0,
            )
        self.team_rosters = dict(rosters or {})

    def place(self, name, x, y):
        st = self.states[name]
        st.current_x = float(x)
        st.current_y = float(y)

    def get_position(self, name):
        st = self.states.get(name)
        if st is None:
            return None
        return (st.current_x, st.current_y)


class _Engine:
    def __init__(self, pe):
        self.position_engine = pe


def _player(name, position, vision=60.0, anticipation=60.0):
    return SimpleNamespace(
        name=name, position=position,
        dna=SimpleNamespace(
            mental=SimpleNamespace(
                vision=vision, anticipation=anticipation,
                composure=70.0, decisions=70.0),
            physical=SimpleNamespace(stamina=80.0),
        ),
    )


def _actor(name, position):
    return SimpleNamespace(name=name, position=position)


def _cfg(noise=0.0, fov_deg=100.0, radius=40.0):
    from perception import PerceptionConfig
    return PerceptionConfig(
        enabled=True, role_blocks=False, fov_deg=fov_deg,
        range_min=radius, range_max=radius, noise_base=noise,
        max_actors=None, seed=123, ball_vision=False,
    )


class _PerceptionCtx:
    """Save/restore the perception config, actor memory and env flag."""

    def __init__(self, cfg=None, memory="1"):
        self.cfg = cfg or _cfg()
        self.memory = memory

    def __enter__(self):
        import perception as p
        self._old_cfg = p.get_perception_config()
        self._old_env = os.environ.get("PLOFA_ACTOR_MEMORY")
        if self.memory is None:
            os.environ.pop("PLOFA_ACTOR_MEMORY", None)
        else:
            os.environ["PLOFA_ACTOR_MEMORY"] = self.memory
        p.set_perception(self.cfg)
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


# ---------------------------------------------------------------------------
# perception.perceive_offball_scene: own eyes + working memory
# ---------------------------------------------------------------------------

def test_offball_scene_memory_restores_actor_out_of_cone():
    from perception import perceive_offball_scene
    with _PerceptionCtx(memory="1"):
        pe = _PE({
            "FB": (50.0, 34.0, "LB"),
            "CM": (60.0, 34.0, "CM"),
        })
        me = _player("FB", "LB")
        cm = _actor("CM", "CM")

        tms, _defs, ppe, meta = perceive_offball_scene(
            me, 50.0, 34.0, [cm], [], pe, True,
            return_meta=True, ball_x=60.0, ball_y=34.0,
            match_minute=10.0, now_s=10.0)
        assert [t.name for t in tms] == ["CM"]
        assert meta["memory"] == 0
        x0, y0 = ppe.get_position("CM")
        assert math.hypot(x0 - 60.0, y0 - 34.0) < 2.0

        # CM moves far behind/out of range: not seen now but remembered at
        # his LAST-SEEN position, not his true one.
        pe.place("CM", 10.0, 34.0)
        tms2, _d2, ppe2, meta2 = perceive_offball_scene(
            me, 50.0, 34.0, [cm], [], pe, True,
            return_meta=True, ball_x=60.0, ball_y=34.0,
            match_minute=10.0, now_s=11.0)
        assert [t.name for t in tms2] == ["CM"]
        x1, y1 = ppe2.get_position("CM")
        # Recalled near the last-seen spot, not at the true new position.
        assert math.hypot(x1 - 60.0, y1 - 34.0) < 3.0
        assert math.hypot(x1 - 10.0, y1 - 34.0) > 20.0

        # Past the working-memory horizon the man is forgotten, not truthfully
        # revealed.
        tms3, _d3, _ppe3, meta3 = perceive_offball_scene(
            me, 50.0, 34.0, [cm], [], pe, True,
            return_meta=True, ball_x=60.0, ball_y=34.0,
            match_minute=10.0, now_s=50.0)
        assert [t.name for t in tms3] == []
        assert meta3["memory"] == 0


def test_offball_scene_memory_does_not_reveal_true_moved_position():
    # Unified carrier-style path: working memory may recall the actor briefly,
    # but NEVER at the true moved position (no omniscience leak).
    from perception import perceive_offball_scene
    with _PerceptionCtx(memory="1"):
        pe = _PE({
            "FB": (50.0, 34.0, "LB"),
            "CM": (60.0, 34.0, "CM"),
        })
        me = _player("FB", "LB")
        cm = _actor("CM", "CM")
        tms, _d, _ppe = perceive_offball_scene(
            me, 50.0, 34.0, [cm], [], pe, True,
            ball_x=60.0, ball_y=34.0, match_minute=10.0, now_s=10.0)
        assert [t.name for t in tms] == ["CM"]
        pe.place("CM", 10.0, 34.0)  # moved far behind/out of range
        tms2, _d2, ppe2 = perceive_offball_scene(
            me, 50.0, 34.0, [cm], [], pe, True,
            ball_x=60.0, ball_y=34.0, match_minute=10.0, now_s=11.0)
        # May be recalled from memory, but must not be served at true position.
        if [t.name for t in tms2] == ["CM"]:
            x1, y1 = ppe2.get_position("CM")
            assert math.hypot(x1 - 10.0, y1 - 34.0) > 5.0
        # After horizon, forgotten.
        tms3, _d3, _ppe3 = perceive_offball_scene(
            me, 50.0, 34.0, [cm], [], pe, True,
            ball_x=60.0, ball_y=34.0, match_minute=10.0, now_s=50.0)
        assert [t.name for t in tms3] == []


# ---------------------------------------------------------------------------
# fullback_support.build_fb_read: never reads true coordinates of unseen men
# ---------------------------------------------------------------------------

def _fb_world(opp_xy=(20.0, 50.0)):
    pe = _PE({
        "FBL": (30.0, 20.0, "LB"),
        "Carrier": (40.0, 20.0, "CM"),
        "Winger": (55.0, 15.0, "LW"),
        "CB1": (20.0, 30.0, "CB"),
        "OPP": (opp_xy[0], opp_xy[1], "RW"),
    }, rosters={
        "H": ["FBL", "Carrier", "Winger", "CB1"],
        "A": ["OPP"],
    })
    return pe, _Engine(pe)


def test_build_fb_read_uses_known_actors_and_ignores_unseen_true_position():
    from fullback_support import build_fb_read, lane_openness
    with _PerceptionCtx(memory="0"):
        pe1, eng1 = _fb_world(opp_xy=(0.0, 60.0))
        read1 = build_fb_read(
            eng1, "H", "A", "FBL", "LB", 40.0, 20.0, True,
            now_s=10.0, minute=10.0 / 60.0,
            players_by_name={
                "FBL": _player("FBL", "LB"),
                "Carrier": _player("Carrier", "CM"),
                "Winger": _player("Winger", "LW"),
                "CB1": _player("CB1", "CB"),
            },
            opp_players=[_actor("OPP", "RW")],
        )
        assert read1 is not None
        assert read1.carrier == "Carrier"
        # OPP is far outside view/range -> unknown.
        assert "OPP" not in read1.opps
        assert read1.opp_positions() == []

        # Relocating an UNSEEN opponent anywhere else outside the cone must
        # not change what the fullback believes (no true-coordinate leak).
        pe2, eng2 = _fb_world(opp_xy=(5.0, 60.0))
        read2 = build_fb_read(
            eng2, "H", "A", "FBL", "LB", 40.0, 20.0, True,
            now_s=10.0, minute=10.0 / 60.0,
            players_by_name={
                "FBL": _player("FBL", "LB"),
                "Carrier": _player("Carrier", "CM"),
                "Winger": _player("Winger", "LW"),
                "CB1": _player("CB1", "CB"),
            },
            opp_players=[_actor("OPP", "RW")],
        )
        assert read1.opps == read2.opps
        assert lane_openness(read1.carrier_x, read1.carrier_y,
                             50.0, 15.0, read1.opp_positions()) == \
            lane_openness(read2.carrier_x, read2.carrier_y,
                          50.0, 15.0, read2.opp_positions())


def test_build_fb_read_knows_a_seen_opponent():
    from fullback_support import build_fb_read
    import onball_vision as _ov
    with _PerceptionCtx(memory="0"):
        pe, eng = _fb_world(opp_xy=(35.0, 18.0))  # in front, inside cone
        # Prime head state so no shoulder-check fires this tick (scan cadence).
        heads = _ov._heads_for(pe)
        h = _ov._Head()
        h.last_check_s = 10.0
        h.last_gaze = 0.0
        h.count = 1
        heads["FBL"] = h
        read = build_fb_read(
            eng, "H", "A", "FBL", "LB", 40.0, 20.0, True,
            now_s=10.0, minute=10.0 / 60.0,
            players_by_name={
                "FBL": _player("FBL", "LB"),
                "Carrier": _player("Carrier", "CM"),
                "Winger": _player("Winger", "LW"),
                "CB1": _player("CB1", "CB"),
            },
            opp_players=[_actor("OPP", "RW")],
        )
        assert read is not None
        assert "OPP" in read.opps
        ox, oy = read.get_position("OPP")
        assert math.hypot(ox - 35.0, oy - 18.0) < 0.05


def test_fb_support_decision_is_deterministic():
    from fullback_support import build_fb_read, decide_fb_support_nudge
    with _PerceptionCtx(memory="0"):
        pe, eng = _fb_world(opp_xy=(35.0, 18.0))
        read = build_fb_read(
            eng, "H", "A", "FBL", "LB", 40.0, 20.0, True,
            now_s=10.0, minute=10.0 / 60.0,
            players_by_name={
                "FBL": _player("FBL", "LB"),
                "Carrier": _player("Carrier", "CM"),
                "Winger": _player("Winger", "LW"),
                "CB1": _player("CB1", "CB"),
            },
            opp_players=[_actor("OPP", "RW")],
        )
        out1 = decide_fb_support_nudge(
            read, "LB", True, 30.0, 20.0, 25.0, 14.0, 90.0)
        out2 = decide_fb_support_nudge(
            read, "LB", True, 30.0, 20.0, 25.0, 14.0, 90.0)
        assert out1 == out2
        assert out1[2] in ("show", "overlap", "underlap", "hold")
