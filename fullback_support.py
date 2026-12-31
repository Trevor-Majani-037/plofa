"""Fullback autonomous support: own-eyes read + deterministic decision (2026-12-26).

Split out of the inline blocks in ``match_engine._offball_move_player`` and
``position_engine._wide_run_targets`` so the read/decision is one testable
piece.  Architecture:

    own eyes (FOV/range/scan + working memory of team-mates and opponents,
              own perceived ball)
        -> own read (carrier, carrier facing, known opponents, winger, CB
                    cover, stamina)
        -> own decision (show-to-view / hold / overlap / underlap; no RNG,
                        no role script)
        -> engine nudges the body.

A fullback only uses actors he currently KNOWS (seen in his cone/range or
remembered from the last few seconds).  Opponent positions come from the
perceived scene, never from the true squad states, so a defender behind his
back or outside his vision does not affect the lane read.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple


PITCH_X = 105.0
PITCH_Y = 68.0
CARRIER_KNOWN_M = 4.0

# Diagnostic counters for gate runs (no behaviour change; incremented only
# when the FB own-eyes path is actually called, i.e. flag ON).
_FB_PROBE = {
    "reads": 0,
    "read_none": 0,
    "memory_reads": 0,
    "memory_actors": 0,
    "ball_unseen": 0,
    "nudges": 0,
    "advance": 0,
    "errors": 0,
    "choices": {},
    "modes": {},
}


def _attack_x(x: float, attacks_right: bool) -> float:
    return x if attacks_right else (PITCH_X - x)


def _world_x(ax: float, attacks_right: bool) -> float:
    return ax if attacks_right else (PITCH_X - ax)


def _seg_dist(px: float, py: float, ax: float, ay: float,
              bx: float, by: float) -> float:
    vx, vy = bx - ax, by - ay
    wx, wy = px - ax, py - ay
    vv = vx * vx + vy * vy
    if vv <= 1e-9:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / vv))
    qx = ax + t * vx
    qy = ay + t * vy
    return math.hypot(px - qx, py - qy)


def lane_openness(cx: float, cy: float, sx: float, sy: float,
                  opp_positions: List[Tuple[float, float]]) -> float:
    """How open the carrier -> target lane is given the opponents KNOWN."""
    near_pt = 999.0
    near_lane = 999.0
    for ox, oy in opp_positions:
        dpt = math.hypot(ox - sx, oy - sy)
        if dpt < near_pt:
            near_pt = dpt
        dl = _seg_dist(ox, oy, cx, cy, sx, sy)
        if dl < near_lane:
            near_lane = dl
    pt_score = max(0.0, min(1.0, (near_pt - 2.0) / 6.0))
    lane_score = max(0.0, min(1.0, (near_lane - 1.2) / 4.0))
    return 0.45 * pt_score + 0.55 * lane_score


def nearest_press(cx: float, cy: float,
                  opp_positions: List[Tuple[float, float]],
                  default: float = 99.0) -> float:
    best = default
    for ox, oy in opp_positions:
        d = math.hypot(ox - cx, oy - cy)
        if d < best:
            best = d
    return best


@dataclass
class FBRead:
    """What the fullback currently believes (never true coordinates)."""

    my_x: float
    my_y: float
    ball_x: float
    ball_y: float
    facing: float
    carrier: Optional[str]
    carrier_x: float
    carrier_y: float
    mates: Dict[str, Tuple[str, float, float]] = field(default_factory=dict)
    opps: Dict[str, Tuple[str, float, float]] = field(default_factory=dict)
    #: Perceived velocity cue per KNOWN opponent: (vx, vy, confidence).
    #: Derived from the observer's own position sightings (onball_vision
    #: motion_cue), never from engine truth; empty / zero when unavailable.
    opp_vel: Dict[str, Tuple[float, float, float]] = field(default_factory=dict)
    ball_seen: bool = True
    ball_sigma: float = 0.0
    memory: int = 0
    meta: Dict[str, Any] = field(default_factory=dict)

    def get_position(self, name: str) -> Tuple[float, float]:
        """Perceived position of a KNOWN actor; raises for anyone unseen."""
        if name in self.mates:
            _p, px, py = self.mates[name]
            return float(px), float(py)
        if name in self.opps:
            _p, px, py = self.opps[name]
            return float(px), float(py)
        raise KeyError(name)

    def opp_positions(self) -> List[Tuple[float, float]]:
        return [(float(x), float(y)) for (_p, x, y) in self.opps.values()]

    def motion_for(self, name: str) -> Tuple[float, float, float]:
        """Perceived motion cue (vx, vy, confidence) for a KNOWN actor."""
        m = self.opp_vel.get(name) if self.opp_vel else None
        if m is None:
            return (0.0, 0.0, 0.0)
        try:
            return (float(m[0]), float(m[1]), float(m[2]))
        except Exception:
            return (0.0, 0.0, 0.0)

    def winger_ahead(self, fb_pos: str, attacks_right: bool) -> bool:
        my_nx = _attack_x(self.my_x, attacks_right)
        side = -1.0 if fb_pos == "LB" else 1.0
        best = None
        best_d = 999.0
        for _name, (tm_pos, px, py) in self.mates.items():
            if tm_pos not in ("LW", "RW", "LM", "RM", "CAM"):
                continue
            if ((side < 0 and py > 34.0)
                    or (side > 0 and py < 34.0)):
                # far-side man: only a CAM is allowed across the centre line
                if tm_pos != "CAM":
                    continue
            d = math.hypot(px - self.carrier_x, py - self.carrier_y)
            if d < best_d:
                best_d = d
                best = (px, py)
        if best is None:
            return False
        wnx = _attack_x(best[0], attacks_right)
        return wnx >= my_nx - 1.0

    def cover_ok(self, attacks_right: bool) -> bool:
        my_nx = _attack_x(self.my_x, attacks_right)
        for _name, (pos, px, _py) in self.mates.items():
            if pos != "CB":
                continue
            if _attack_x(px, attacks_right) <= my_nx - 2.0:
                return True
        return False


class _PEProxy:
    """Stable engine wrapper for ``ball_vision`` when given a PositionEngine."""

    __slots__ = ("position_engine", "__weakref__")

    def __init__(self, pe: Any) -> None:
        self.position_engine = pe


def _vision_engine(engine: Any) -> Any:
    if hasattr(engine, "position_engine"):
        return engine
    proxy = getattr(engine, "_fb_vision_proxy", None)
    if proxy is None:
        proxy = _PEProxy(engine)
        try:
            engine._fb_vision_proxy = proxy
        except Exception:
            pass
    return proxy


def build_fb_read(
    engine: Any,
    team: str,
    opp_team: Optional[str],
    pname: str,
    pos: str,
    ball_x: float,
    ball_y: float,
    attacks_right: bool,
    now_s: float,
    minute: float,
    players_by_name: Optional[Dict[str, Any]] = None,
    opp_players: Optional[List[Any]] = None,
) -> Optional[FBRead]:
    """Build the fullback's perceived read from his own eyes + memory."""
    _FB_PROBE["reads"] += 1
    try:
        from perception import perceive_offball_scene
        from ball_vision import perceive_ball, facing_for
    except Exception:
        _FB_PROBE["read_none"] += 1
        return None

    pe = engine.position_engine if hasattr(engine, "position_engine") else engine
    if pe is None:
        _FB_PROBE["read_none"] += 1
        return None
    st = pe.states.get(pname)
    if st is None:
        _FB_PROBE["read_none"] += 1
        return None
    my_x, my_y = float(st.current_x), float(st.current_y)
    players = players_by_name or {}
    opp_map: Dict[str, Any] = {}
    for p in (opp_players or []):
        n = getattr(p, "name", "")
        if n:
            opp_map[n] = p

    def _obj(name: str, position: str) -> Any:
        real = players.get(name)
        if real is not None:
            return real
        shim = opp_map.get(name)
        if shim is not None:
            return shim
        return SimpleNamespace(name=name, position=position, dna=None)

    mates_objs: List[Any] = []
    for n in pe.team_rosters.get(team, []):
        if n == pname:
            continue
        ns = pe.states.get(n)
        mates_objs.append(_obj(n, getattr(ns, "position", "") if ns else ""))

    opp_objs: List[Any] = []
    if opp_team:
        for n in pe.team_rosters.get(opp_team, []):
            ns = pe.states.get(n)
            posn = getattr(ns, "position", "") if ns else ""
            if not posn and n in opp_map:
                posn = getattr(opp_map[n], "position", "")
            opp_objs.append(_obj(n, posn))
    if not opp_objs and opp_map:
        opp_objs = list(opp_map.values())

    me = _obj(pname, pos)
    try:
        pbx, pby, ball_seen, ball_sigma = perceive_ball(
            _vision_engine(engine), pname, me, attacks_right,
            float(ball_x), float(ball_y), float(minute))
    except Exception:
        pbx, pby, ball_seen, ball_sigma = float(ball_x), float(ball_y), True, 0.0

    try:
        seen_tms, seen_defs, perceived_pe, meta = perceive_offball_scene(
            me, my_x, my_y, mates_objs, opp_objs, pe, attacks_right,
            return_meta=True, ball_x=pbx, ball_y=pby,
            match_minute=float(minute), now_s=float(now_s))
    except Exception:
        _FB_PROBE["read_none"] += 1
        return None

    if not ball_seen:
        _FB_PROBE["ball_unseen"] += 1
    mates_known: Dict[str, Tuple[str, float, float]] = {}
    for tm in seen_tms:
        n = getattr(tm, "name", "")
        if not n:
            continue
        try:
            px, py = perceived_pe.get_position(n)
        except Exception:
            continue
        mates_known[n] = (getattr(tm, "position", ""), float(px), float(py))
    opps_known: Dict[str, Tuple[str, float, float]] = {}
    opps_vel: Dict[str, Tuple[float, float, float]] = {}
    for op in seen_defs:
        n = getattr(op, "name", "")
        if not n:
            continue
        try:
            px, py = perceived_pe.get_position(n)
        except Exception:
            continue
        opps_known[n] = (getattr(op, "position", ""), float(px), float(py))
        # Perceived motion cue from the observer's own sighting history
        # (onball_vision).  Never engine truth; missing cue -> zero.
        _mvx = _mvy = _mconf = 0.0
        try:
            _mc = perceived_pe.motion_cue(n)
            _mvx, _mvy, _mconf = float(_mc[0]), float(_mc[1]), float(_mc[2])
        except Exception:
            _mvx = _mvy = _mconf = 0.0
        opps_vel[n] = (_mvx, _mvy, _mconf)

    carrier: Optional[str] = None
    cdist = 999.0
    cxp = cyp = 0.0
    for n, (_p, px, py) in mates_known.items():
        d = math.hypot(px - pbx, py - pby)
        if d < cdist:
            cdist = d
            carrier = n
            cxp, cyp = px, py
    if carrier is None or cdist > CARRIER_KNOWN_M:
        carrier = None
        cxp = cyp = 0.0
        facing = 0.0 if attacks_right else math.pi
    else:
        f = facing_for(pe, carrier, default=None)
        facing = float(f) if f is not None else (
            0.0 if attacks_right else math.pi)

    _mem = int(meta.get("memory", 0) or 0)
    if _mem > 0:
        _FB_PROBE["memory_reads"] += 1
        _FB_PROBE["memory_actors"] += _mem
    return FBRead(
        my_x=my_x,
        my_y=my_y,
        ball_x=float(pbx),
        ball_y=float(pby),
        facing=float(facing),
        carrier=carrier,
        carrier_x=float(cxp),
        carrier_y=float(cyp),
        mates=mates_known,
        opps=opps_known,
        opp_vel=opps_vel,
        ball_seen=bool(ball_seen),
        ball_sigma=float(ball_sigma),
        memory=int(meta.get("memory", 0) or 0),
        meta=meta,
    )


def decide_fb_support_nudge(
    read: FBRead,
    pos: str,
    attacks_right: bool,
    tx: float,
    ty: float,
    home_x: float,
    home_y: float,
    stamina_pct: float,
) -> Tuple[float, float, str]:
    """Fullback support/overlap/underlap steer from the perceived read.

    Same decision boundaries as the 2026-12-26 v1 block, but every actor
    position comes from ``read``.  Deterministic; returns ``(tx, ty, choice)``.
    """
    _FB_PROBE["nudges"] += 1
    if read is None or read.carrier is None:
        _FB_PROBE["choices"]["hold"] = _FB_PROBE["choices"].get("hold", 0) + 1
        return tx, ty, "hold"
    cxp, cyp = read.carrier_x, read.carrier_y
    pbx, pby = read.ball_x, read.ball_y
    bnx = _attack_x(pbx, attacks_right)
    cnx = _attack_x(cxp, attacks_right)
    facing = read.facing
    opps = read.opp_positions()
    press = nearest_press(cxp, cyp, opps, 99.0)
    side = -1.0 if pos == "LB" else 1.0
    hx, hy = home_x, home_y
    stamina = float(stamina_pct or 100.0)

    choice = "hold"

    def _lane_open(sx: float, sy: float) -> float:
        return lane_openness(cxp, cyp, sx, sy, opps)

    # 1) Build-up recycle/show-to-view
    if bnx < 70.0 and (press < 8.0 or bnx < 55.0):
        ang = facing + side * math.radians(45.0)
        dist = 13.0
        sx = cxp + math.cos(ang) * dist
        sy = cyp + math.sin(ang) * dist
        snx = _attack_x(sx, attacks_right)
        max_nx = max(cnx - 2.0, min(bnx + 8.0, 72.0))
        snx = max(8.0, min(max_nx, snx))
        sx = _world_x(snx, attacks_right)
        sy = max(2.0, min(66.0, sy))
        sy = sy + side * 2.0
        sy = max(2.0, min(66.0, sy))
        if math.hypot(sx - hx, sy - hy) <= 26.0 and _lane_open(sx, sy) >= 0.20:
            w = max(0.0, min(0.55, 0.30))
            tx = tx + (sx - tx) * w
            ty = ty + (sy - ty) * w
            choice = "show"

    # 2) Middle/attacking third: overlap / underlap / hold
    elif 55.0 <= bnx < 92.0:
        cover = read.cover_ok(attacks_right)
        can_run = stamina > 45.0 and cover
        over_sx = pbx + (8.0 if attacks_right else -8.0)
        over_sy = max(2.0, min(66.0, cyp + side * 12.0))
        under_sx = pbx + (6.0 if attacks_right else -6.0)
        under_sy = max(10.0, min(58.0, cyp + (-side) * 8.0))
        over_open = _lane_open(over_sx, over_sy)
        under_open = _lane_open(under_sx, under_sy)
        winger_ahead = read.winger_ahead(pos, attacks_right)
        pick = "hold"
        if can_run and winger_ahead:
            if over_open >= 0.35 and over_open >= under_open + 0.05:
                pick = "overlap"
            elif under_open >= 0.35:
                pick = "underlap"
        if pick == "overlap":
            sx, sy = over_sx, over_sy
            snx = min(96.0, max(20.0, _attack_x(sx, attacks_right)))
            sx = _world_x(snx, attacks_right)
            if math.hypot(sx - hx, sy - hy) <= 30.0:
                tx = tx + (sx - tx) * 0.28
                ty = ty + (sy - ty) * 0.28
                choice = "overlap"
        elif pick == "underlap":
            sx, sy = under_sx, under_sy
            snx = min(92.0, max(20.0, _attack_x(sx, attacks_right)))
            sx = _world_x(snx, attacks_right)
            if math.hypot(sx - hx, sy - hy) <= 28.0:
                tx = tx + (sx - tx) * 0.24
                ty = ty + (sy - ty) * 0.24
                choice = "underlap"

    _FB_PROBE["choices"][choice] = _FB_PROBE["choices"].get(choice, 0) + 1
    return tx, ty, choice


def known_opp_shims(read: FBRead) -> List[Any]:
    return [SimpleNamespace(name=n, position=p)
            for n, (p, _x, _y) in read.opps.items()]


def space_ahead(read: FBRead, fb: Any, x: float, y: float,
                attacks_right: bool) -> float:
    """``FullbackSpatialProfile.space_ahead`` on the KNOWN opponents only."""
    opps = known_opp_shims(read)
    if not opps:
        return 0.6
    return float(fb.space_ahead(x, y, attacks_right, opps, read))


def half_space_openness(read: FBRead, fb: Any, x: float, y: float,
                        attacks_right: bool, anchor_y: Optional[float]) -> float:
    """``FullbackSpatialProfile.half_space_openness`` on KNOWN opponents."""
    opps = known_opp_shims(read)
    if not opps:
        return 0.5
    return float(fb.half_space_openness(
        x, y, attacks_right, opps, read, anchor_y=anchor_y))


def decide_fb_advance(
    read: FBRead,
    fb: Any,
    pos: str,
    attacks_right: bool,
    stamina_pct: float,
    anchor_y: float,
    ball_x: float,
    ball_y: float,
) -> Optional[str]:
    """Autonomous advance mode for ``position_engine._wide_run_targets``.

    Uses the fullback's perceived ball and only the opponents he knows.
    Deterministic.  Returns ``"overlap"``, ``"underlap"``, ``"tuck"`` or None.
    """
    try:
        from fullback_behavior import (
            FullbackBehaviorEngine,
            _attacks_right_advance_gate_x,
            _attacks_right_overlap_zone_x,
        )
    except Exception:
        return None

    _FB_PROBE["advance"] += 1
    pbx, pby = read.ball_x, read.ball_y
    my_x, my_y = read.my_x, read.my_y
    tucking = (fb.tuck_instinct > 0.30 and fb.in_tuck_zone(pbx, attacks_right))
    stam = max(0.0, min(1.0, float(stamina_pct or 100.0) / 100.0))
    gate = _attacks_right_advance_gate_x(attacks_right)
    ball_adv = pbx > gate if attacks_right else pbx < (PITCH_X - gate)
    far = fb.ball_on_far_flank(pby, anchor_y)
    hold = FullbackBehaviorEngine.should_hold_position(
        fb, pbx, pby, attacks_right, True, anchor_y)
    may_advance = (ball_adv and stam > 0.35 and hold < 0.75
                   and (not far or ball_adv))
    m = None
    if may_advance or tucking:
        if tucking:
            m = "tuck"
        else:
            ov_gate = _attacks_right_overlap_zone_x(attacks_right)
            ov_adv = pbx > ov_gate if attacks_right else pbx < (PITCH_X - ov_gate)
            if ov_adv:
                # The advance corridor is evaluated from the FB's own body
                # position; openness only over opponents he knows.
                open_out = space_ahead(read, fb, my_x, my_y, attacks_right)
                open_in = half_space_openness(
                    read, fb, my_x, my_y, attacks_right, anchor_y)
                ov_score = fb.overlap_instinct * (0.45 + 0.55 * open_out)
                un_score = fb.underlap_instinct * (0.45 + 0.55 * open_in)
                cover_ok = read.cover_ok(attacks_right)
                if cover_ok and max(ov_score, un_score) >= 0.25:
                    if ov_score >= un_score + 0.03 and open_out >= 0.30:
                        m = "overlap"
                    elif open_in >= 0.28:
                        m = "underlap"
                    elif open_out >= 0.30:
                        m = "overlap"
    _FB_PROBE["modes"][str(m)] = _FB_PROBE["modes"].get(str(m), 0) + 1
    return m




def deterministic_rng(name: str, minute: int, salt: str = ""):
    """Stable 0-arg RNG for role decisions (no global random stream)."""
    import hashlib as _hashlib
    h = _hashlib.md5((str(name) + "|" + str(int(minute)) + "|" + str(salt)).encode()).hexdigest()
    v = int(h[:8], 16) / 0xFFFFFFFF
    def _r():
        return v
    return _r


def perceived_opponents(read):
    from types import SimpleNamespace
    return [SimpleNamespace(name=n, position=p) for n, (p, _x, _y) in (read.opps or {}).items()]

# Back-compat / generic alias (the read is role-generic).
build_player_read = build_fb_read


def clear_caches() -> None:
    """No module-level caches; kept for symmetry with vision modules."""
    return None
