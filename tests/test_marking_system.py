"""Own-eyes marking system (2026-12-28, PLOFA_MARKING_SYSTEM default ON auto).

The layer owns per-defender marking from each man's own read (cone + actor
memory via fullback_support.build_player_read).  Pins:

* flag default ON auto, scheme selection / override priority
* unseen opponent relocation never changes a claim (no true-coordinate leak)
* a blind-side runner nobody sees stays unmarked
* zonal only marks inside the zone/range; man follows outside the zone;
  hybrid marks only priority threats, capped
* handover when a beaten marker's man is taken over by a better-placed mate
* goal-side target geometry + mirror symmetry + poor-reader standoff
* deterministic clearing, stable name tie-break, no global RNG usage
* the new layer yields the legacy true-coordinate / scripted ST press
"""

import math
import os
import random
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(__file__))


def _env(**pairs):
    """Temporarily set env vars (None removes); returns a restore closure."""
    old = {k: os.environ.get(k) for k in pairs}
    for k, v in pairs.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v

    def restore():
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return restore


def _read(my_x, my_y, ball_x, ball_y, opps):
    return SimpleNamespace(
        my_x=float(my_x), my_y=float(my_y),
        ball_x=float(ball_x), ball_y=float(ball_y),
        opps={k: (p, float(x), float(y)) for k, (p, x, y) in opps.items()},
    )


def _dread(name, pos, read, rq=0.7):
    import marking_system as ms
    return ms.DefenderRead(name=name, position=pos, read=read, rq=rq)


# ---------------------------------------------------------------------------
# Flag / scheme selection
# ---------------------------------------------------------------------------

def test_marking_flag_default_on_auto_and_parses_modes():
    import marking_system as ms
    restore = _env(PLOFA_MARKING_SYSTEM=None, PLOFA_MARKING_SCHEME=None)
    try:
        # Unset is ON by owner decision 2026-12-29, resolving via profile/style.
        assert ms.marking_enabled() is True
        assert ms.marking_mode() == "auto"
        for raw in ("0", "false", "no", "off", ""):
            os.environ["PLOFA_MARKING_SYSTEM"] = raw
            assert ms.marking_mode() is None, raw
            assert ms.marking_enabled() is False, raw
        os.environ["PLOFA_MARKING_SYSTEM"] = "1"
        assert ms.marking_enabled() is True
        assert ms.marking_mode() == "auto"
        for raw, expected in (("zonal", "zonal"), ("zone", "zonal"),
                              ("man", "man"), ("man_to_man", "man"),
                              ("hybrid", "hybrid"), ("mixed", "hybrid")):
            os.environ["PLOFA_MARKING_SYSTEM"] = raw
            assert ms.marking_mode() == expected, raw
    finally:
        restore()


def test_scheme_priority_env_override_flag_then_profile_then_style():
    import marking_system as ms
    from match_engine import TeamProfile, TeamStyle, PlayingStyle, Intensity
    restore = _env(PLOFA_MARKING_SYSTEM=None, PLOFA_MARKING_SCHEME=None)
    try:
        p_def = TeamProfile("D", TeamStyle.DEFENSIVE,
                            PlayingStyle.MIXED, Intensity.MEDIUM)
        p_att = TeamProfile("A", TeamStyle.ATTACKING,
                            PlayingStyle.POSSESSION, Intensity.HIGH)
        p_bal = TeamProfile("B", TeamStyle.BALANCED,
                            PlayingStyle.MIXED, Intensity.MEDIUM)
        p_explicit = TeamProfile("X", TeamStyle.DEFENSIVE,
                                 PlayingStyle.MIXED, Intensity.MEDIUM)
        p_explicit.marking_scheme = "hybrid"

        assert p_def.marking_scheme is None
        # Unset env defaults to auto -> profile/style picks the scheme.
        assert ms.scheme_for_profile(p_def) == "zonal"
        assert ms.scheme_for_profile(p_att) == "man"
        assert ms.scheme_for_profile(p_bal) == "hybrid"
        assert ms.scheme_for_profile(p_def, "auto") == "zonal"
        assert ms.scheme_for_profile(p_att, "auto") == "man"
        assert ms.scheme_for_profile(p_bal, "auto") == "hybrid"
        # explicit profile scheme wins over style in auto mode
        assert ms.scheme_for_profile(p_explicit, "auto") == "hybrid"
        # an explicitly forced flag scheme wins over profile
        assert ms.scheme_for_profile(p_explicit, "zonal") == "zonal"
        # PLOFA_MARKING_SCHEME wins over everything
        os.environ["PLOFA_MARKING_SCHEME"] = "man"
        assert ms.scheme_for_profile(p_def, "zonal") == "man"
        assert ms.scheme_for_profile(p_explicit, "auto") == "man"
        # unknown profile value falls back through style
        os.environ.pop("PLOFA_MARKING_SCHEME", None)
        p_explicit.marking_scheme = "nonsense"
        assert ms.scheme_for_profile(p_explicit, "auto") == "zonal"
    finally:
        restore()


# ---------------------------------------------------------------------------
# Geometry: goal-side target, mirror, standoff
# ---------------------------------------------------------------------------

def test_goal_side_target_is_between_man_and_goal_centre():
    import marking_system as ms
    # Own goal x=0, attacker at (30, 20), goal centre (0, 34).
    tx, ty = ms.goal_side_target(30.0, 20.0, 0.0, 2.0)
    dist = math.hypot(tx - 30.0, ty - 20.0)
    assert abs(dist - 2.0) < 1e-6
    assert tx < 30.0            # goal-side
    assert ty > 20.0            # toward goal centre y=34
    # Collinear point on the goal-centre line.
    tx2, ty2 = ms.goal_side_target(30.0, 34.0, 0.0, 2.5)
    assert abs(tx2 - 27.5) < 1e-6 and abs(ty2 - 34.0) < 1e-6


def test_goal_side_target_mirror_exact():
    import marking_system as ms
    t_r = ms.goal_side_target(31.0, 22.0, 0.0, 2.0)
    t_l = ms.goal_side_target(105.0 - 31.0, 22.0, 105.0, 2.0)
    assert abs(t_l[0] - (105.0 - t_r[0])) < 1e-9
    assert abs(t_l[1] - t_r[1]) < 1e-9


def test_standoff_grows_when_beaten_and_for_poor_reader():
    import marking_system as ms
    stand_tight = ms._standoff_m("tight", "man", 0.9)
    stand_free = ms._standoff_m("free", "man", 0.9)
    stand_beaten = ms._standoff_m("beaten", "man", 0.9)
    stand_poor = ms._standoff_m("tight", "man", 0.2)
    assert stand_beaten > stand_tight
    assert stand_poor > stand_tight
    # zonal holds more space than man in the same state
    assert ms._standoff_m("free", "zonal", 0.7) > ms._standoff_m("free", "man", 0.7)
    # and the claim target computed at resolve carries the poor reader's rq
    read = _read(29.0, 34.0, 60.0, 10.0, {"A": ("ST", 30.0, 34.0)})
    good = ms.resolve_marking(
        "man", [_dread("D1", "CB", read, rq=0.9)], 0.0)["D1"]
    poor = ms.resolve_marking(
        "man", [_dread("D1", "CB", read, rq=0.2)], 0.0)["D1"]
    assert poor.target_x < good.target_x   # further from the man = deeper
    assert abs(poor.rq - 0.2) < 1e-9


# ---------------------------------------------------------------------------
# Scheme semantics: zonal vs man vs hybrid
# ---------------------------------------------------------------------------

def test_zonal_marks_only_inside_zone_while_man_follows_outside():
    import marking_system as ms
    # Attacker at depth 42 (outside 35 m zonal zone), 2 m from defender.
    read = _read(40.0, 34.0, 80.0, 60.0, {"A": ("CM", 42.0, 34.0)})
    dr = [_dread("D1", "CM", read)]
    zonal = ms.resolve_marking("zonal", dr, 0.0)
    man = ms.resolve_marking("man", dr, 0.0)
    assert "D1" not in zonal
    assert "D1" in man and man["D1"].attacker == "A"
    # Inside the zone zonal does pick him up.
    read_in = _read(28.0, 34.0, 80.0, 60.0, {"A": ("CM", 30.0, 34.0)})
    zonal_in = ms.resolve_marking("zonal", [_dread("D1", "CM", read_in)], 0.0)
    assert "D1" in zonal_in and zonal_in["D1"].attacker == "A"
    assert zonal_in["D1"].target_x < 30.0   # goal-side


def test_zonal_out_of_range_releases_but_retains_hysteresis():
    import marking_system as ms
    # Attacker inside the 35 m zonal zone at depth 27; defender at depth 10
    # -> 17 m apart: beyond ZONAL_RANGE_M (16) but inside retention (20).
    read = _read(10.0, 34.0, 80.0, 60.0, {"A": ("CM", 27.0, 34.0)})
    fresh = ms.resolve_marking("zonal", [_dread("D1", "CB", read)], 0.0)
    assert "D1" not in fresh          # fresh claim refused past range
    state = ms.MarkingState(claims={"D1": "A"}, since={"D1": 0.0})
    kept = ms.resolve_marking(
        "zonal", [_dread("D1", "CB", read)], 0.0, state=state)
    assert "D1" in kept and kept["D1"].attacker == "A"
    assert kept["D1"].sticky is True
    # Past the retention gap (16 + 4 = 20) even an existing claim releases.
    read_far = _read(10.0, 34.0, 80.0, 60.0, {"A": ("CM", 31.5, 34.0)})
    state2 = ms.MarkingState(claims={"D1": "A"}, since={"D1": 0.0})
    assert ms.resolve_marking(
        "zonal", [_dread("D1", "CB", read_far)], 0.0, state=state2) == {}
    assert ms.ZONAL_RETENTION_M > 0.0 and ms.MAN_RETENTION_M > ms.ZONAL_RETENTION_M


def test_hybrid_marks_priority_threats_only_and_caps_outside_marks():
    import marking_system as ms
    # Three threats outside the zonal zone (depth > 35): ST, LW, CM.
    # Only attackers above HYBRID_THREAT_GATE qualify; max 2 outside marks.
    def world(extra):
        opps = {
            "ST": ("ST", 46.0, 34.0),
            "LW": ("LW", 47.0, 10.0),
            "CM": ("CM", 49.0, 52.0),
        }
        opps.update(extra)
        # Defenders are close to the attackers (visible), ball far away so
        # none is excluded as the carrier.
        d1 = _read(45.0, 33.0, 95.0, 60.0, opps)
        d2 = _read(46.0, 12.0, 95.0, 60.0, opps)
        d3 = _read(48.0, 50.0, 95.0, 60.0, opps)
        d4 = _read(44.0, 42.0, 95.0, 60.0, {"CM": ("CM", 49.0, 52.0)})
        return [
            _dread("D1", "CB", d1), _dread("D2", "LB", d2),
            _dread("D3", "CM", d3), _dread("D4", "CB", d4),
        ]

    # ST is high threat; CM low; LW moderate.  Nothing outside qualifies if
    # all are too far from goal (46-49 m, threat gate 0.42 via ST role etc.).
    claims = ms.resolve_marking("hybrid", world({}), 0.0)
    out = [c for c in claims.values()
           if abs(c.attacker_x - 0.0) > ms.ZONAL_ZONE_DEPTH_M]
    assert len(out) <= ms.HYBRID_MAX_OUTSIDE_MARKS
    # Every outside-zone claim must be a real priority threat.
    for c in out:
        assert c.threat >= ms.HYBRID_THREAT_GATE, (c.attacker, c.threat)
    # Inside the zone, hybrid behaves like zonal: low-threat attacker marked.
    read_in = _read(25.0, 34.0, 80.0, 60.0, {"A": ("CM", 28.0, 34.0)})
    claims_in = ms.resolve_marking(
        "hybrid", [_dread("D1", "CM", read_in)], 0.0)
    assert "D1" in claims_in and claims_in["D1"].attacker == "A"


def test_hybrid_never_marks_outside_priority_depth():
    import marking_system as ms
    # Striker 55 m from goal (outside HYBRID_PRIORITY_DEPTH_M = 48), close
    # to a defender and with the ball near him (high threat). Man marks him;
    # hybrid refuses because he is beyond the priority depth.
    opps = {"ST": ("ST", 55.0, 34.0)}
    read = _read(54.0, 34.0, 95.0, 60.0, opps)
    assert "D1" in ms.resolve_marking("man", [_dread("D1", "CB", read)], 0.0)
    assert ms.resolve_marking("hybrid", [_dread("D1", "CB", read)], 0.0) == {}


def test_attacker_threat_prefers_arrayed_striker_near_goal():
    import marking_system as ms
    st_near = ms.attacker_threat("ST", 20.0, 34.0, 0.0, 28.0, 34.0)
    cb_near = ms.attacker_threat("CB", 20.0, 34.0, 0.0, 28.0, 34.0)
    st_far = ms.attacker_threat("ST", 50.0, 34.0, 0.0, 55.0, 34.0)
    wide = ms.attacker_threat("ST", 20.0, 66.0, 0.0, 28.0, 34.0)
    assert st_near > cb_near
    assert st_near > st_far
    assert st_near > wide


# ---------------------------------------------------------------------------
# Team clearing: one defender/one attacker, handover, determinism
# ---------------------------------------------------------------------------

def test_one_attacker_marked_by_one_defender_and_handover_to_better_place():
    import marking_system as ms
    own_goal_x = 0.0
    # Both defenders see the striker; D1 is beaten (wrong side of him: x>30),
    # D2 is goal-side (x<30) and closer.
    opps = {"ST": ("ST", 30.0, 34.0)}
    d1 = _read(35.0, 34.0, 60.0, 60.0, opps)
    d2 = _read(28.5, 34.0, 60.0, 60.0, opps)
    state = ms.MarkingState(claims={"D1": "ST"}, since={"D1": 0.0})
    claims = ms.resolve_marking(
        "man", [_dread("D1", "CB", d1), _dread("D2", "CB", d2)],
        own_goal_x, state=state)
    assert set(claims) == {"D2"}
    assert claims["D2"].attacker == "ST"
    assert claims["D2"].handover_from == "D1"
    assert state.claims == {"D2": "ST"}
    # only one defender per attacker even when many see him
    d3 = _read(29.0, 33.0, 60.0, 60.0, opps)
    state2 = ms.MarkingState()
    claims2 = ms.resolve_marking(
        "man", [_dread("D2", "CB", d2), _dread("D3", "CB", d3)],
        own_goal_x, state=state2)
    assert len(claims2) == 1
    assert set(c.attacker for c in claims2.values()) == {"ST"}


def test_claim_state_tight_free_beaten():
    import marking_system as ms
    # own goal 0, attacker at (30,34)
    assert ms._classify_state(29.0, 34.0, 30.0, 34.0, 0.0)[0] == "tight"
    assert ms._classify_state(26.0, 34.0, 30.0, 34.0, 0.0)[0] == "free"
    assert ms._classify_state(33.0, 34.0, 30.0, 34.0, 0.0)[0] == "beaten"
    # mirror: own goal 105
    assert ms._classify_state(105 - 29.0, 34.0, 105 - 30.0, 34.0, 105.0)[0] == "tight"
    assert ms._classify_state(105 - 33.0, 34.0, 105 - 30.0, 34.0, 105.0)[0] == "beaten"


def test_resolve_is_deterministic_no_global_rng_and_mirror_symmetric():
    import marking_system as ms
    # Two identical-distance attackers; names decide deterministically.
    opps = {"A": ("CM", 29.0, 30.0), "B": ("CM", 29.0, 38.0)}
    read = _read(27.0, 34.0, 70.0, 60.0, opps)
    rng_before = random.getstate()
    a = ms.resolve_marking("man", [_dread("D1", "CM", read)], 0.0)
    b = ms.resolve_marking("man", [_dread("D1", "CM", read)], 0.0)
    rng_after = random.getstate()
    assert rng_before == rng_after          # no global RNG drawn
    assert [(k, v.attacker, round(v.score, 9))
            for k, v in a.items()] == \
           [(k, v.attacker, round(v.score, 9)) for k, v in b.items()]
    # tie on everything except name -> "A" wins
    assert a["D1"].attacker == "A"
    # Mirror symmetry of the whole claim target.
    rx = _read(29.0, 34.0, 70.0, 60.0, {"ST": ("ST", 30.0, 34.0)})
    c_r = ms.resolve_marking("man", [_dread("D1", "CB", rx)], 0.0)["D1"]
    opps_m = {"ST": ("ST", 105.0 - 30.0, 34.0)}
    rxm = _read(105.0 - 29.0, 34.0, 105.0 - 70.0, 60.0, opps_m)
    c_l = ms.resolve_marking("man", [_dread("D1", "CB", rxm)], 105.0)["D1"]
    assert c_l.attacker == c_r.attacker
    assert abs(c_l.target_x - (105.0 - c_r.target_x)) < 1e-9
    assert abs(c_l.target_y - c_r.target_y) < 1e-9
    assert abs(c_l.score - c_r.score) < 1e-9


def test_on_ball_opponent_and_goalkeeper_are_never_claimed():
    import marking_system as ms
    # Attacker standing on the believed ball = press job, not a mark.
    read = _read(27.0, 34.0, 30.0, 34.0, {"ST": ("ST", 30.0, 34.0)})
    assert ms.resolve_marking("man", [_dread("D1", "CB", read)], 0.0) == {}
    # Goalkeeper never marked.
    read2 = _read(27.0, 34.0, 70.0, 60.0, {"GK": ("GK", 30.0, 34.0)})
    assert ms.resolve_marking("man", [_dread("D1", "CB", read2)], 0.0) == {}


def test_claim_target_for_belief_moves_target_not_assignment():
    import marking_system as ms
    read = _read(28.5, 34.0, 70.0, 60.0, {"ST": ("ST", 30.0, 34.0)})
    claim = ms.resolve_marking(
        "man", [_dread("D1", "CB", read)], 0.0)["D1"]
    # Fresher own sighting: the striker moved 3 m further from goal.
    tx, ty = ms.claim_target_for_belief(
        claim, 27.0, 34.0, 0.0, my_x=25.5, my_y=34.0)
    assert tx < claim.target_x
    assert abs(tx - (27.0 - ms._standoff_m("tight", "man", claim.rq))) < 1e-6


def test_recovery_effort_zero_on_target_and_high_when_beaten():
    import marking_system as ms
    read = _read(28.5, 34.0, 70.0, 60.0, {"ST": ("ST", 30.0, 34.0)})
    claim = ms.resolve_marking(
        "man", [_dread("D1", "CB", read)], 0.0)["D1"]
    assert ms.recovery_effort(claim, claim.target_x, claim.target_y) == 0.0
    far = ms.recovery_effort(claim, claim.target_x + 12.0, claim.target_y)
    assert far > 0.5
    beaten = ms.MarkClaim(
        defender="D1", defender_pos="CB", attacker="ST", attacker_pos="ST",
        attacker_x=30.0, attacker_y=34.0, state="beaten", target_x=26.0,
        target_y=34.0)
    assert ms.recovery_effort(beaten, 29.0, 34.0) >= 0.65


# ---------------------------------------------------------------------------
# Own-eyes path: real perception (cone + memory)
# ---------------------------------------------------------------------------

class _PE:
    def __init__(self, positions, rosters=None):
        self.states = {}
        for name, (x, y, pos) in positions.items():
            self.states[name] = SimpleNamespace(
                current_x=float(x), current_y=float(y), position=pos,
                velocity_x=0.0, velocity_y=0.0, home_x=float(x),
                home_y=float(y), geometric_awareness=60.0,
                anticipation=60.0)
        self.team_rosters = dict(rosters or {})
        self.team_attacks_right = {"H": True, "A": False}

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


def _player(name, position, pos_q=75.0, dec=75.0, ant=75.0):
    return SimpleNamespace(
        name=name, position=position,
        dna=SimpleNamespace(
            mental=SimpleNamespace(
                vision=60.0, anticipation=ant, composure=70.0,
                decisions=dec, positioning=pos_q, work_rate=70.0),
            physical=SimpleNamespace(stamina=80.0),
        ),
    )


def _actor(name, position):
    return SimpleNamespace(name=name, position=position)


class _PerceptionCtx:
    def __init__(self, memory="0"):
        self.memory = memory

    def __enter__(self):
        import perception as p
        from perception import PerceptionConfig
        self._old_cfg = p.get_perception_config()
        self._old_env = os.environ.get("PLOFA_ACTOR_MEMORY")
        if self.memory is None:
            os.environ.pop("PLOFA_ACTOR_MEMORY", None)
        else:
            os.environ["PLOFA_ACTOR_MEMORY"] = self.memory
        cfg = PerceptionConfig(
            enabled=True, role_blocks=False, fov_deg=100.0,
            range_min=40.0, range_max=40.0, noise_base=0.0,
            max_actors=None, seed=123, ball_vision=False)
        p.set_perception(cfg)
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


def _marking_world(striker_xy=(32.0, 30.0), ball=(45.0, 34.0)):
    # Home defends x=0, attacks +x.  CB at (22,34) faces +x toward the ball.
    pe = _PE({
        "CB1": (22.0, 34.0, "CB"),
        "M1": (38.0, 34.0, "CM"),
        "OPP": (striker_xy[0], striker_xy[1], "ST"),
        "OPPGK": (98.0, 34.0, "GK"),
    }, rosters={"H": ["CB1", "M1"], "A": ["OPP", "OPPGK"]})
    players = {
        "CB1": _player("CB1", "CB"),
        "M1": _player("M1", "CM"),
    }
    opp_players = [_actor("OPP", "ST"), _actor("OPPGK", "GK")]
    return pe, _Engine(pe), players, opp_players


def _build_read(pe, eng, players, opp_players, ball=(45.0, 34.0),
                now_s=10.0, defender="CB1", pos="CB"):
    import marking_system as ms
    return ms.build_mark_read(
        eng, "H", "A", defender, pos, ball[0], ball[1], True,
        now_s, now_s / 60.0, players_by_name=players,
        opp_players=opp_players)


def test_seen_opponent_is_claimed_from_own_eyes_and_unseen_is_not():
    import marking_system as ms
    with _PerceptionCtx(memory="0"):
        # Seen in front, just off the ball.
        pe, eng, players, opp_players = _marking_world(striker_xy=(32.0, 28.0))
        read = _build_read(pe, eng, players, opp_players)
        assert read is not None
        assert "OPP" in read.opps
        claims = ms.resolve_marking(
            "man", [_dread("CB1", "CB", read)], 0.0)
        assert "CB1" in claims and claims["CB1"].attacker == "OPP"
        # Blind-side runner behind the defender: unseen -> unmarked even
        # though he is inside the box / zonal zone.
        pe2, eng2, p2, o2 = _marking_world(striker_xy=(8.0, 34.1))
        read2 = _build_read(pe2, eng2, p2, o2)
        assert read2 is not None
        assert "OPP" not in read2.opps
        assert ms.resolve_marking(
            "zonal", [_dread("CB1", "CB", read2)], 0.0) == {}
        assert ms.resolve_marking(
            "man", [_dread("CB1", "CB", read2)], 0.0) == {}


def test_unseen_opponent_relocation_never_changes_the_mark():
    import marking_system as ms
    with _PerceptionCtx(memory="0"):
        # Unseen blind-side opponent relocated to two different true spots:
        # both outside the forward cone, so the read and the resolve are
        # identical (no true-coordinate leak).
        pe1, eng1, p1, o1 = _marking_world(striker_xy=(5.0, 34.0))
        pe2, eng2, p2, o2 = _marking_world(striker_xy=(12.0, 60.0))
        r1 = _build_read(pe1, eng1, p1, o1)
        r2 = _build_read(pe2, eng2, p2, o2)
        assert r1 is not None and r2 is not None
        assert "OPP" not in r1.opps and "OPP" not in r2.opps
        c1 = ms.resolve_marking("man", [_dread("CB1", "CB", r1)], 0.0)
        c2 = ms.resolve_marking("man", [_dread("CB1", "CB", r2)], 0.0)
        assert c1 == {} and c2 == {}


def test_memory_recalls_last_seen_spot_not_true_moved_position():
    import marking_system as ms
    with _PerceptionCtx(memory="1"):
        pe, eng, players, opp_players = _marking_world(striker_xy=(32.0, 28.0))
        r1 = _build_read(pe, eng, players, opp_players, now_s=10.0)
        assert "OPP" in r1.opps
        last_x, last_y = r1.opps["OPP"][1], r1.opps["OPP"][2]
        # Move the striker far behind (out of cone) and resolve 1 s later:
        # memory may keep him, but at the last-seen spot, not the true one.
        pe.place("OPP", 2.0, 64.0)
        r2 = _build_read(pe, eng, players, opp_players, now_s=11.0)
        if "OPP" in r2.opps:
            mx, my = r2.opps["OPP"][1], r2.opps["OPP"][2]
            assert math.hypot(mx - 2.0, my - 64.0) > 10.0
            assert math.hypot(mx - last_x, my - last_y) < 8.0
        # After the working-memory horizon he is forgotten, never revealed.
        r3 = _build_read(pe, eng, players, opp_players, now_s=80.0)
        assert "OPP" not in r3.opps
        assert ms.resolve_marking("man", [_dread("CB1", "CB", r3)], 0.0) == {}


# ---------------------------------------------------------------------------
# Velocity-aware tracking (perceived motion cue only)
# ---------------------------------------------------------------------------

def _read_with_motion(my_x, my_y, ball_x, ball_y, opps, motion):
    r = _read(my_x, my_y, ball_x, ball_y, opps)
    r.opp_vel = {k: (float(v[0]), float(v[1]), float(v[2]))
                 for k, v in motion.items()}
    return r


def test_velocity_tracking_flag_default_on_and_zero_cue_is_identity():
    import marking_system as ms
    restore = _env(PLOFA_MARKING_VELOCITY=None)
    try:
        assert ms.velocity_tracking_enabled() is True
        for raw in ("0", "false", "no", "off", ""):
            os.environ["PLOFA_MARKING_VELOCITY"] = raw
            assert ms.velocity_tracking_enabled() is False, raw
            assert ms.predicted_attacker_point(
                30.0, 34.0, -4.0, 0.0, 1.0, 0.7) == (30.0, 34.0), raw
        os.environ.pop("PLOFA_MARKING_VELOCITY", None)
        # Zero cue / zero confidence / tiny speed are identity.
        assert ms.predicted_attacker_point(
            30.0, 34.0, 0.0, 0.0, 1.0, 0.9) == (30.0, 34.0)
        assert ms.predicted_attacker_point(
            30.0, 34.0, -5.0, 0.0, 0.0, 0.9) == (30.0, 34.0)
        assert ms.predicted_attacker_point(
            30.0, 34.0, -5.0, 0.0, ms.VELOCITY_CONF_MIN, 0.9) == (30.0, 34.0)
        # Speed is clamped to the human sprint cap; reader quality scales lead.
        p_hi = ms.predicted_attacker_point(30.0, 34.0, -50.0, 0.0, 1.0, 1.0)
        lead_hi = 30.0 - p_hi[0]
        assert abs(lead_hi - ms.VELOCITY_CAP_MPS * ms.VELOCITY_LEAD_MAX_S) < 1e-6
        p_poor = ms.predicted_attacker_point(30.0, 34.0, -3.0, 0.0, 1.0, 0.1)
        p_good = ms.predicted_attacker_point(30.0, 34.0, -3.0, 0.0, 1.0, 0.9)
        assert 30.0 - p_good[0] > 30.0 - p_poor[0] > 0.0
        # Projected point is clamped inside the pitch.
        p_edge = ms.predicted_attacker_point(0.5, 0.2, -7.0, -7.0, 1.0, 1.0)
        assert 0.0 <= p_edge[0] <= ms.PITCH_X
        assert 0.0 <= p_edge[1] <= ms.PITCH_Y
    finally:
        restore()


def test_resolve_target_leads_perceived_motion_goal_side_and_laterally():
    import marking_system as ms
    restore = _env(PLOFA_MARKING_VELOCITY=None)
    try:
        opps = {"ST": ("ST", 30.0, 34.0)}
        static_read = _read(28.5, 34.0, 70.0, 60.0, opps)
        static = ms.resolve_marking(
            "man", [_dread("D1", "CB", static_read, rq=0.7)], 0.0)["D1"]
        assert static.lead_s == 0.0
        # Running toward our goal (x decreasing, own goal x=0): marker's
        # goal-side target must sit further goal-side than the static spot.
        in_read = _read_with_motion(
            28.5, 34.0, 70.0, 60.0, opps,
            {"ST": (-4.0, 0.0, 1.0)})
        toward = ms.resolve_marking(
            "man", [_dread("D1", "CB", in_read, rq=0.7)], 0.0)["D1"]
        assert toward.lead_s > 0.0
        assert toward.attacker_x == 30.0 and toward.attacker_y == 34.0
        assert toward.attacker_vx == -4.0 and toward.motion_conf == 1.0
        assert toward.target_x < static.target_x - 0.5
        assert abs(toward.target_y - static.target_y) < 1e-6
        # Running away from goal: target is less deep than static.
        out_read = _read_with_motion(
            28.5, 34.0, 70.0, 60.0, opps,
            {"ST": (4.0, 0.0, 1.0)})
        away = ms.resolve_marking(
            "man", [_dread("D1", "CB", out_read, rq=0.7)], 0.0)["D1"]
        assert away.target_x > static.target_x + 0.5
        # Lateral run shifts the target laterally in the cue direction.
        lat_read = _read_with_motion(
            28.5, 34.0, 70.0, 60.0, opps,
            {"ST": (0.0, 4.0, 1.0)})
        lat = ms.resolve_marking(
            "man", [_dread("D1", "CB", lat_read, rq=0.7)], 0.0)["D1"]
        assert lat.target_y > static.target_y + 0.5
        # Low confidence and flag OFF both fall back to the static target.
        low_read = _read_with_motion(
            28.5, 34.0, 70.0, 60.0, opps,
            {"ST": (-4.0, 0.0, ms.VELOCITY_CONF_MIN)})
        low = ms.resolve_marking(
            "man", [_dread("D1", "CB", low_read, rq=0.7)], 0.0)["D1"]
        assert low.lead_s == 0.0
        assert abs(low.target_x - static.target_x) < 1e-9
        os.environ["PLOFA_MARKING_VELOCITY"] = "0"
        off = ms.resolve_marking(
            "man", [_dread("D1", "CB", in_read, rq=0.7)], 0.0)["D1"]
        assert off.lead_s == 0.0
        assert abs(off.target_x - static.target_x) < 1e-9
    finally:
        restore()


def test_velocity_lead_is_mirror_exact_and_deterministic():
    import marking_system as ms
    restore = _env(PLOFA_MARKING_VELOCITY=None)
    try:
        opps = {"ST": ("ST", 30.0, 30.0)}
        read_r = _read_with_motion(
            28.5, 32.0, 70.0, 60.0, opps, {"ST": (-4.0, 1.5, 0.9)})
        opps_l = {"ST": ("ST", 105.0 - 30.0, 30.0)}
        read_l = _read_with_motion(
            105.0 - 28.5, 32.0, 105.0 - 70.0, 60.0, opps_l,
            {"ST": (4.0, 1.5, 0.9)})
        rng_before = random.getstate()
        c_r = ms.resolve_marking(
            "man", [_dread("D1", "CB", read_r, rq=0.7)], 0.0)["D1"]
        c_r2 = ms.resolve_marking(
            "man", [_dread("D1", "CB", read_r, rq=0.7)], 0.0)["D1"]
        c_l = ms.resolve_marking(
            "man", [_dread("D1", "CB", read_l, rq=0.7)], 105.0)["D1"]
        assert random.getstate() == rng_before
        assert c_r.target_x == c_r2.target_x and c_r.target_y == c_r2.target_y
        assert abs(c_l.target_x - (105.0 - c_r.target_x)) < 1e-9
        assert abs(c_l.target_y - c_r.target_y) < 1e-9
        assert abs(c_l.lead_s - c_r.lead_s) < 1e-12
    finally:
        restore()


def test_refresh_and_belief_target_use_fresh_perceived_motion():
    import marking_system as ms
    restore = _env(PLOFA_MARKING_VELOCITY=None)
    try:
        read = _read(28.5, 34.0, 70.0, 60.0, {"ST": ("ST", 30.0, 34.0)})
        claim = ms.resolve_marking(
            "man", [_dread("D1", "CB", read, rq=0.7)], 0.0)["D1"]
        # Fresher sighting says he is now running at our goal.
        r_move = ms.refresh_claim(
            claim, 30.0, 34.0, 0.0, my_x=28.5, my_y=34.0,
            attacker_vx=-4.0, attacker_vy=0.0, motion_conf=1.0)
        r_static = ms.refresh_claim(
            claim, 30.0, 34.0, 0.0, my_x=28.5, my_y=34.0,
            attacker_vx=0.0, attacker_vy=0.0, motion_conf=0.0)
        assert r_move.lead_s > 0.0
        assert r_move.target_x < r_static.target_x - 0.5
        assert r_move.attacker == claim.attacker
        assert ms.claim_target_for_belief(
            claim, 30.0, 34.0, 0.0, my_x=28.5, my_y=34.0,
            attacker_vx=-4.0, attacker_vy=0.0,
            motion_conf=1.0) == (r_move.target_x, r_move.target_y)
        # The refreshed claim now carries the cue: a later call without
        # explicit motion re-uses it.
        r_again = ms.refresh_claim(
            r_move, 30.0, 34.0, 0.0, my_x=28.5, my_y=34.0)
        assert abs(r_again.target_x - r_move.target_x) < 1e-9
        assert abs(r_again.target_y - r_move.target_y) < 1e-9
    finally:
        restore()


def test_build_mark_read_carries_own_eyes_motion_and_unseen_is_ignored():
    import marking_system as ms
    restore = _env(PLOFA_MARKING_VELOCITY=None)
    try:
        with _PerceptionCtx(memory="0"):
            pe, eng, players, opp_players = _marking_world(
                striker_xy=(32.0, 28.0))
            r1 = _build_read(pe, eng, players, opp_players, now_s=10.0)
            assert r1 is not None and "OPP" in r1.opps
            vx0, vy0, _conf0 = r1.opp_vel.get("OPP", (0.0, 0.0, 0.0))
            assert vx0 == 0.0 and vy0 == 0.0
            # Second sighting 0.2 s later: he ran 0.8 m toward our goal.
            pe.place("OPP", 31.2, 28.0)
            r2 = _build_read(pe, eng, players, opp_players, now_s=10.2)
            assert r2 is not None and "OPP" in r2.opps
            vx, vy, conf = r2.opp_vel["OPP"]
            assert abs(vx - (-4.0)) < 1e-3
            assert abs(vy) < 1e-3
            assert conf > 0.5
            on_claim = ms.resolve_marking(
                "man", [_dread("CB1", "CB", r2, rq=0.7)], 0.0)["CB1"]
            assert on_claim.lead_s > 0.0
            os.environ["PLOFA_MARKING_VELOCITY"] = "0"
            off_claim = ms.resolve_marking(
                "man", [_dread("CB1", "CB", r2, rq=0.7)], 0.0)["CB1"]
            assert off_claim.lead_s == 0.0
            assert on_claim.target_x < off_claim.target_x - 0.5
            os.environ.pop("PLOFA_MARKING_VELOCITY", None)
            # A blind-side runner is not in the read at all, so his true
            # movement cannot produce a motion cue or a claim.
            pe_b, eng_b, p_b, o_b = _marking_world(striker_xy=(8.0, 34.1))
            rb = _build_read(pe_b, eng_b, p_b, o_b, now_s=10.4)
            assert rb is not None
            assert "OPP" not in rb.opps and "OPP" not in rb.opp_vel
            assert ms.resolve_marking(
                "man", [_dread("CB1", "CB", rb)], 0.0) == {}
    finally:
        restore()


# ---------------------------------------------------------------------------
# Wiring conflicts: legacy true-coordinate / scripted ST press yield
# ---------------------------------------------------------------------------

def test_striker_press_yields_when_marking_system_on():
    from match_engine import MatchEngine
    restore = _env(PLOFA_MARKING_SYSTEM=None)
    try:
        fake = SimpleNamespace(
            _offball_tick_seq=1, _striker_press_seq=1,
            _striker_press_cache={})
        # OFF: function proceeds to the scripted press (needs these attrs).
        # ON: returns {} immediately, never touching position_engine.
        os.environ["PLOFA_MARKING_SYSTEM"] = "1"
        assert MatchEngine._striker_press_targets(
            fake, "H", 40.0, 34.0, False) == {}
        os.environ["PLOFA_MARKING_SYSTEM"] = "0"
        calls = {"n": 0}
        def _spt(*a, **k):
            calls["n"] += 1
            return {"CB1": (10.0, 10.0)}
        fake.position_engine = SimpleNamespace(
            team_attacks_right={}, team_rosters={}, states={},
            striker_press_target=_spt)
        fake.active_players = {}
        fake.state = SimpleNamespace(match_clock_s=0.0, current_minute=0.0)
        fake.config = SimpleNamespace(home_team="H", away_team="A")
        out = MatchEngine._striker_press_targets(fake, "H", 40.0, 34.0, False)
        assert calls["n"] == 1
        assert out == {"CB1": (10.0, 10.0)}
    finally:
        restore()


def test_marking_targets_off_is_empty_and_on_resolves_from_reads():
    from match_engine import MatchEngine, TeamProfile, TeamStyle, PlayingStyle, Intensity
    restore = _env(PLOFA_MARKING_SYSTEM=None, PLOFA_MARKING_SCHEME=None)
    try:
        with _PerceptionCtx(memory="0"):
            pe, eng, players, opp_players = _marking_world(
                striker_xy=(32.0, 28.0))

            def _fake_self():
                return SimpleNamespace(
                    position_engine=pe,
                    active_players={"H": list(players.values()),
                                    "A": list(opp_players)},
                    config=SimpleNamespace(home_team="H", away_team="A"),
                    state=SimpleNamespace(match_clock_s=10.0),
                    home_profile=TeamProfile(
                        "H", TeamStyle.BALANCED,
                        PlayingStyle.MIXED, Intensity.MEDIUM),
                    away_profile=TeamProfile(
                        "A", TeamStyle.BALANCED,
                        PlayingStyle.MIXED, Intensity.MEDIUM),
                    _marking_state={}, _marking_claims_cache={},
                    _marking_resolve_seq={}, _marking_tick_cache={},
                    _marking_last_defend_seq={},
                    _marking_seq=-1, _offball_tick_seq=5,
                )

            # OFF -> empty dict, state untouched.
            os.environ["PLOFA_MARKING_SYSTEM"] = "0"
            fake = _fake_self()
            assert MatchEngine._marking_targets(
                fake, "H", "A", 45.0, 34.0, False) == {}

            os.environ["PLOFA_MARKING_SYSTEM"] = "1"
            fake = _fake_self()
            out = MatchEngine._marking_targets(
                fake, "H", "A", 45.0, 34.0, False)
            assert "CB1" in out
            tx, ty, claim = out["CB1"]
            assert claim.attacker == "OPP"
            assert tx < 32.0   # goal-side (own goal x=0)
            assert fake._marking_state["H"].claims == {"CB1": "OPP"}
            # Possession clears the defensive claims (no stale hysteresis).
            fake._offball_tick_seq += 1
            assert MatchEngine._marking_targets(
                fake, "H", "A", 45.0, 34.0, True) == {}
            assert fake._marking_state["H"].claims == {}
    finally:
        restore()


def test_refresh_claim_changes_where_not_who():
    import marking_system as ms
    read = _read(28.0, 34.0, 60.0, 10.0, {"A": ("ST", 30.0, 34.0)})
    c = ms.resolve_marking(
        "man", [_dread("D1", "CB", read, rq=0.7)], 0.0)["D1"]
    r = ms.refresh_claim(c, 32.0, 36.0, 0.0, my_x=29.5, my_y=34.5)
    # WHO is untouched (same defender, same man, same scheme); WHERE follows
    # the fresher sighting and its goal-side standoff.
    assert r.defender == c.defender and r.attacker == c.attacker
    assert r.scheme == c.scheme and abs(r.rq - c.rq) < 1e-9
    assert r.attacker_x == 32.0 and r.attacker_y == 36.0
    assert r.target_x != c.target_x or r.target_y != c.target_y
    assert math.hypot(r.target_x - 32.0, r.target_y - 36.0) > 0.5
    assert ms.claim_target_for_belief(
        c, 32.0, 36.0, 0.0, my_x=29.5, my_y=34.5) == (r.target_x, r.target_y)


def test_intermediate_tick_refreshes_target_from_own_read_not_true_coords():
    from match_engine import MatchEngine, TeamProfile, TeamStyle, PlayingStyle, Intensity
    import marking_system as ms
    restore = _env(PLOFA_MARKING_SYSTEM=None, PLOFA_MARKING_SCHEME=None)
    try:
        with _PerceptionCtx(memory="0"):
            pe, eng, players, opp_players = _marking_world(
                striker_xy=(32.0, 28.0))

            def _fake_self(seq):
                return SimpleNamespace(
                    position_engine=pe,
                    active_players={"H": list(players.values()),
                                    "A": list(opp_players)},
                    config=SimpleNamespace(home_team="H", away_team="A"),
                    state=SimpleNamespace(match_clock_s=10.0),
                    home_profile=TeamProfile(
                        "H", TeamStyle.BALANCED,
                        PlayingStyle.MIXED, Intensity.MEDIUM),
                    away_profile=TeamProfile(
                        "A", TeamStyle.BALANCED,
                        PlayingStyle.MIXED, Intensity.MEDIUM),
                    _marking_state={}, _marking_claims_cache={},
                    _marking_resolve_seq={}, _marking_tick_cache={},
                    _marking_last_defend_seq={},
                    _marking_seq=-1, _offball_tick_seq=seq,
                )

            os.environ["PLOFA_MARKING_SYSTEM"] = "man"
            fake = _fake_self(5)
            out0 = MatchEngine._marking_targets(
                fake, "H", "A", 45.0, 34.0, False)
            assert "CB1" in out0
            t0 = (out0["CB1"][0], out0["CB1"][1])
            resolved_claim = fake._marking_claims_cache["H"]["CB1"]
            # Between resolutions (seq 5 -> 6, RESOLVE_EVERY_TICKS=2) the
            # assignment is fixed but the marker's own fresher read moves the
            # perceived man, so his goal-side target follows.
            pe.place("OPP", 34.0, 30.0)
            fake._offball_tick_seq = 6
            before = ms._MARK_PROBE.get("refreshes", 0)
            out1 = MatchEngine._marking_targets(
                fake, "H", "A", 45.0, 34.0, False)
            t1 = (out1["CB1"][0], out1["CB1"][1])
            assert ms._MARK_PROBE.get("refreshes", 0) == before + 1
            assert out1["CB1"][2].attacker == "OPP"
            assert t1 != t0
            assert math.hypot(t1[0] - 34.0, t1[1] - 30.0) > 0.5
            # Stored resolved assignment/cache is not rewritten by refresh.
            assert fake._marking_claims_cache["H"]["CB1"] is resolved_claim
            # Move the man behind the defender (out of cone, memory off):
            # on an intermediate tick his own read no longer has him, so the
            # previous believed target stands (refresh missed), never the
            # true position; at the next resolution the claim is actually
            # dropped because he is no longer perceived.
            fake2 = _fake_self(6)
            fake2._marking_state = fake._marking_state
            fake2._marking_claims_cache = dict(fake._marking_claims_cache)
            fake2._marking_resolve_seq = dict(fake._marking_resolve_seq)
            fake2._marking_last_defend_seq = dict(fake._marking_last_defend_seq)
            pe2, eng2, p2, o2 = _marking_world(striker_xy=(2.0, 64.0))
            fake2.position_engine = pe2
            fake2.active_players = {"H": list(p2.values()), "A": list(o2)}
            missed = ms._MARK_PROBE.get("refresh_missed", 0)
            out2 = MatchEngine._marking_targets(
                fake2, "H", "A", 45.0, 34.0, False)
            assert ms._MARK_PROBE.get("refresh_missed", 0) == missed + 1
            assert (out2["CB1"][0], out2["CB1"][1]) == t0
            fake2._offball_tick_seq = 7
            out3 = MatchEngine._marking_targets(
                fake2, "H", "A", 45.0, 34.0, False)
            assert "CB1" not in out3
    finally:
        restore()


def test_marking_targets_refresh_passes_own_eyes_velocity_cue():
    from match_engine import MatchEngine, TeamProfile, TeamStyle, PlayingStyle, Intensity
    restore = _env(PLOFA_MARKING_SYSTEM=None, PLOFA_MARKING_SCHEME=None,
                   PLOFA_MARKING_VELOCITY=None)
    try:
        with _PerceptionCtx(memory="0"):
            pe, eng, players, opp_players = _marking_world(
                striker_xy=(32.0, 28.0))

            def _fake_self(seq, clock):
                return SimpleNamespace(
                    position_engine=pe,
                    active_players={"H": list(players.values()),
                                    "A": list(opp_players)},
                    config=SimpleNamespace(home_team="H", away_team="A"),
                    state=SimpleNamespace(match_clock_s=clock),
                    home_profile=TeamProfile(
                        "H", TeamStyle.BALANCED,
                        PlayingStyle.MIXED, Intensity.MEDIUM),
                    away_profile=TeamProfile(
                        "A", TeamStyle.BALANCED,
                        PlayingStyle.MIXED, Intensity.MEDIUM),
                    _marking_state={}, _marking_claims_cache={},
                    _marking_resolve_seq={}, _marking_tick_cache={},
                    _marking_last_defend_seq={},
                    _marking_seq=-1, _offball_tick_seq=seq,
                )

            os.environ["PLOFA_MARKING_SYSTEM"] = "man"
            fake = _fake_self(5, 10.0)
            out0 = MatchEngine._marking_targets(
                fake, "H", "A", 45.0, 34.0, False)
            assert "CB1" in out0
            assert out0["CB1"][2].lead_s == 0.0
            # Next tick (clock +0.2 s): the striker ran 0.8 m toward goal.
            pe.place("OPP", 31.2, 28.0)
            fake._offball_tick_seq = 6
            fake.state.match_clock_s = 10.2
            out1 = MatchEngine._marking_targets(
                fake, "H", "A", 45.0, 34.0, False)
            claim1 = out1["CB1"][2]
            assert claim1.attacker == "OPP"
            assert claim1.attacker_vx < -1.0
            assert claim1.motion_conf > 0.0
            assert claim1.lead_s > 0.0
            # Target is led further goal-side than the fresh static spot.
            static_tx, _ = ms_goal_static(claim1, 31.2, 28.0)
            assert claim1.target_x < static_tx - 0.5
    finally:
        restore()


def ms_goal_static(claim, ax, ay):
    import marking_system as ms
    standoff = ms._standoff_m(claim.state, claim.scheme, claim.rq)
    return ms.goal_side_target(ax, ay, 0.0, standoff)


def test_claimed_cb_tracks_beyond_advance_ceiling():
    """A CB holding a claim is not leashed by the unclaimed-shape ceiling.

    The ceiling call is skipped exactly while the marking layer holds a claim
    for him; without a claim the clamp still runs.  Pinned on the source
    precedence (the integration path needs a full engine to run).
    """
    import inspect
    import match_engine as me
    src = inspect.getsource(me.MatchEngine._offball_move_player)
    assert "if pos == \"CB\" and _mark_claim is None:" in src
    assert "tx = self.position_engine.cb_advance_clamp(tx, _attacks_right)" in src


if __name__ == "__main__":
    import traceback
    fails = 0
    for _name, _fn in sorted(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            try:
                _fn()
                print("ok  ", _name)
            except Exception:
                fails += 1
                print("FAIL", _name)
                traceback.print_exc()
    sys.exit(1 if fails else 0)
