"""Player-read shape discipline (2026-12-28).

The off-ball shape used to be a team smear: a home anchor compacted toward the
true ball, plus a handful of global steers (danger squeeze, pressure split,
wide stretch).  Watching a real match, the complaint was that the shape
collapsed toward the ball and nobody held the lane the role had given him.

This module is the PLAYER'S OWN READ of the role reference he was given:

    role reference  = lane (CB split / FB outside lane / winger touchline /
                      defender back line)
    personal read   = am I in it, has my partner been stepped to, did the CB
                      take the inside gap, did the ball just go past me, where
                      is the line I can see

and it is built on the same own-eyes path as every other player read in the
tree (``fullback_support.build_player_read`` -> ``perceive_offball_scene`` proof
cone + actor memory, ``ball_vision.perceive_ball`` for the ball).  A player
never reads true coordinates of a man he cannot see.

Five behaviours, one per function:

1. ``cb_in_possession_target``  - CBs split across the back line; the width
   target is the gap between partner and full-back, not the ball.  If the
   partner is on the ball and pressed, the other CB comes across as cover a
   few metres off, level in depth.  Positioning/decisions DNA decide quality;
   a poor reader collapses toward the ball and fails to cover.
2. ``fb_shape_target``          - Full-back reads the CB: once the CB takes the
   inside gap, the lane outside him is the FB's; he holds width or steps a few
   metres up the line.  No team width dial.  Out of possession he tucks inside
   the shoulder of the same-side CB (10 m outside), never defends on the line.
3. ``winger_shape_target``      - Touchline is the default.  Cut-inside and
   far-post runs already exist as decisions upstream; while no such run owns
   him the winger refuses drift toward the ball.
4. ``out_of_possession_target`` - Goal-side first: each defender drops until
   behind the ball he believes and level with the line he can see, sliding
   laterally toward the believed ball.  The back four stays compact (full-backs
   tuck inside the same-side CB).  Rest defence stays the engine's emergency
   clamp for the broken case only.
5. ``press_recovery_target``    - Once the ball has gone past a presser he
   returns to the gap he left, goal-side, before looking for the next man;
   work rate and stamina decide whether he gets there.

Flag: ``PLOFA_SHAPE_READ`` is ON by default (owner decision 2026-12-28:
realistic shape first, watched experiment).  ``PLOFA_SHAPE_READ=0`` restores
the byte-identical legacy path.  It is placed before the engine's constraints
(set-piece, CB ceiling, rest defence, cover, screen, striker press), which
stay as backstops.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

PITCH_X = 105.0
PITCH_Y = 68.0
CENTER_Y = 34.0

SHAPE_READ_FLAG = "PLOFA_SHAPE_READ"

DEF_ROLES = ("CB", "LB", "RB")
DEF_DROP_ROLES = ("CB", "LB", "RB", "CDM", "CM")
WIDE_ROLES = ("LW", "RW")

# Geometry of the player reads.
CB_COVER_GAP_M = 6.0          # cover is a few metres off the pressed partner
CB_SPLIT_MIN_SEP_M = 9.0      # CBs never collapse onto each other
CB_HOLD_SPLIT_M = 2.0 * CB_SPLIT_MIN_SEP_M  # fallback split when the FB is unseen
CB_PRESS_M = 5.5              # a man this close to the partner is pressing him
FB_STEP_UP_MAX_M = 4.0        # "a few metres up the line", never a run
TOUCHLINE_MARGIN_M = 4.0
WINGER_TOUCHLINE_Y = 3.0      # the touchline itself (inside the field of play)
GOAL_SIDE_MARGIN_M = 2.5
OOP_LATERAL_SHIFT = 0.15      # back line slides toward the believed ball
FB_OOP_TUCK_M = 10.0          # FB tucks this far outside the same-side CB
FB_OOP_HOME_TUCK_M = 6.0      # fallback: 6 m inside the formation touchline home
FB_OOP_TOUCHLINE_M = 10.0     # nobody defends tighter than this to the line
RECOVERY_ARRIVE_M = 2.5
RUN_MODES_THAT_OWN_WINGER = ("cut", "box", "byline", "far_post", "cut_inside")

# Attacking-shape (own-eyes) defaults. Soft lane references, not hard scripts.
ST_LANE_MIN_SEP_M = 6.0
ST_DEPTH_MARGIN_M = 2.5
ST_SUPPORT_DROP_M = 8.0
CAM_POCKET_AHEAD_M = 10.0
CM_SUPPORT_OFFSET_M = 7.0
ATTACK_LANE_BLEND = 0.45

# Diagnostic counters (no behaviour change; only touched when the flag is ON).
_SHAPE_PROBE = {
    "reads": 0,
    "read_none": 0,
    "decisions": {},
    "errors": 0,
    "cover_opp": 0,
    "cover_fired": 0,
    "recover_arrived": 0,
    "recover_reset": 0,
    "atk_st_lane": 0,
    "atk_cam_pocket": 0,
    "atk_cm_support": 0,
    "atk_wg_far_lane": 0,
}


def shape_read_enabled() -> bool:
    """ON by default (owner decision 2026-12-28); ``=0`` restores legacy."""
    return os.environ.get(SHAPE_READ_FLAG, "1").strip().lower() not in (
        "0", "false", "no", "off", "")


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _ax(x: float, attacks_right: bool) -> float:
    """World x -> attacking frame x (own goal at 0, opponent goal at 105)."""
    return x if attacks_right else (PITCH_X - x)


def _wx(ax: float, attacks_right: bool) -> float:
    return ax if attacks_right else (PITCH_X - ax)


def _dna_attr(player_or_dna: Any, group: str, name: str,
              default: float = 60.0) -> float:
    if player_or_dna is None:
        return default
    dna = player_or_dna
    if hasattr(dna, "dna"):
        dna = getattr(dna, "dna", None)
    if dna is None:
        return default
    block = getattr(dna, group, None)
    if block is not None:
        v = getattr(block, name, default)
    else:
        v = getattr(dna, name, default)
    try:
        return float(v)
    except Exception:
        return default


def read_quality(player_or_dna: Any, st: Any = None) -> float:
    """0..1 positional/decision reading quality from DNA.

    Positioning and decisions carry the read; anticipation informs it a
    little.  Without DNA falls back to the spatial state's own geometric
    awareness / anticipation (never a constant-read win for a poor reader).
    """
    dna = player_or_dna
    if dna is not None and hasattr(dna, "dna"):
        dna = getattr(dna, "dna", None)
    if dna is None or not (
            hasattr(dna, "mental") or hasattr(dna, "positioning")):
        pos_q = float(getattr(st, "geometric_awareness", 55.0) or 55.0)
        ant_q = float(getattr(st, "anticipation", 55.0) or 55.0)
        return _clamp((0.60 * pos_q + 0.40 * ant_q) / 100.0, 0.0, 1.0)
    pos = _dna_attr(dna, "mental", "positioning", 60.0)
    dec = _dna_attr(dna, "mental", "decisions", 60.0)
    ant = _dna_attr(dna, "mental", "anticipation", 60.0)
    return _clamp((0.45 * pos + 0.35 * dec + 0.20 * ant) / 100.0, 0.0, 1.0)


def build_shape_read(engine: Any, team: str, opp_team: Optional[str],
                     pname: str, pos: str, ball_x: float, ball_y: float,
                     attacks_right: bool, now_s: float, minute: float,
                     players_by_name: Optional[Dict[str, Any]] = None,
                     opp_players: Optional[list] = None):
    """Own-eyes read via the existing fullback_support player-read builder."""
    _SHAPE_PROBE["reads"] += 1
    try:
        from fullback_support import build_player_read
        read = build_player_read(
            engine, team, opp_team, pname, pos, ball_x, ball_y,
            attacks_right, now_s, minute,
            players_by_name=players_by_name, opp_players=opp_players)
    except Exception:
        _SHAPE_PROBE["errors"] += 1
        read = None
    if read is None:
        _SHAPE_PROBE["read_none"] += 1
    return read


def _count(name: str) -> None:
    _SHAPE_PROBE["decisions"][name] = (
        _SHAPE_PROBE["decisions"].get(name, 0) + 1)


# ---------------------------------------------------------------------------
# 1. Centre-back: split across the back line / cover the pressed partner
# ---------------------------------------------------------------------------

def _mate_entries(read: Any, positions: Tuple[str, ...]):
    for n, (p, x, y) in (getattr(read, "mates", None) or {}).items():
        if p in positions:
            yield n, p, float(x), float(y)


def cb_in_possession_target(
    home_x: float, home_y: float, my_x: float, my_y: float,
    read: Any, attacks_right: bool, rq: float,
) -> Tuple[float, float, str]:
    """CB's in-possession target: split lane, or cover a pressed partner."""
    rq = _clamp(float(rq), 0.0, 1.0)
    side = -1.0 if home_y <= CENTER_Y else 1.0
    my_home_nx = _ax(home_x, attacks_right)

    def _same_side(y: float) -> bool:
        return (y <= CENTER_Y) if side < 0 else (y > CENTER_Y)

    # Partner = the other CB, preferring the man on my side of the pitch.
    partner = None
    best_key = (2, 1e9)
    for n, p, x, y in _mate_entries(read, ("CB",)):
        d = math.hypot(x - my_x, y - my_y)
        key = (0 if _same_side(y) else 1, d)
        if key < best_key:
            best_key = key
            partner = (n, x, y)

    fb = None
    best_d = 1e9
    for n, p, x, y in _mate_entries(read, ("LB", "RB")):
        if not _same_side(y):
            continue
        d = abs(y - home_y)
        if d < best_d:
            best_d = d
            fb = (n, x, y)

    # Reference lane: the gap between the partner CB and the same-side FB.
    lane_y = float(home_y)
    if partner is not None and fb is not None:
        lane_y = 0.5 * (partner[2] + fb[2])
    elif partner is not None:
        # FB unseen: keep the full split on my side of the partner (the old
        # 10 m fallback collapsed both CBs toward the centre line).
        lane_y = partner[2] + side * CB_HOLD_SPLIT_M
    lane_y = _clamp(lane_y, TOUCHLINE_MARGIN_M, PITCH_Y - TOUCHLINE_MARGIN_M)
    if partner is not None:
        # Never collapse onto the partner: keep the split on my side of him.
        if side < 0:
            lane_y = min(lane_y, partner[2] - CB_SPLIT_MIN_SEP_M)
        else:
            lane_y = max(lane_y, partner[2] + CB_SPLIT_MIN_SEP_M)
        lane_y = _clamp(lane_y, TOUCHLINE_MARGIN_M,
                        PITCH_Y - TOUCHLINE_MARGIN_M)

    # Poor readers collapse toward where the ball is; good readers hold lane.
    hold = _clamp((rq - 0.15) / 0.60, 0.0, 1.0)
    ball_y = float(getattr(read, "ball_y", lane_y))
    ball_x = float(getattr(read, "ball_x", home_x))
    ty = ball_y + (lane_y - ball_y) * hold
    tx = home_x + (ball_x - home_x) * (0.10 + 0.25 * (1.0 - hold))

    mode = "split"

    # Partner on the ball and stepped to -> come across as cover, level depth.
    if partner is not None:
        pname, px, py = partner
        carrier = getattr(read, "carrier", None)
        on_ball = (carrier == pname) or (
            math.hypot(px - ball_x, py - ball_y) <= 4.5)
        opps = getattr(read, "opp_positions", None)
        opp_xy = opps() if callable(opps) else []
        pressed = False
        for ox, oy in opp_xy:
            if math.hypot(ox - px, oy - py) <= CB_PRESS_M:
                pressed = True
                break
        if on_ball and pressed:
            _SHAPE_PROBE["cover_opp"] += 1
            if rq >= 0.40:
                cover_x = px
                cover_y = _clamp(py + side * CB_COVER_GAP_M,
                                 TOUCHLINE_MARGIN_M,
                                 PITCH_Y - TOUCHLINE_MARGIN_M)
                fidelity = _clamp((rq - 0.30) / 0.55, 0.0, 1.0)
                tx = tx + (cover_x - tx) * fidelity
                ty = ty + (cover_y - ty) * fidelity
                mode = "cover"
                _SHAPE_PROBE["cover_fired"] += 1

    tx = _clamp(tx, 0.0, PITCH_X)
    ty = _clamp(ty, 0.0, PITCH_Y)
    _count(mode)
    return tx, ty, mode


# ---------------------------------------------------------------------------
# 2. Full-back: reads the CB, owns the lane outside him
# ---------------------------------------------------------------------------

def fb_shape_target(
    home_x: float, home_y: float, my_x: float, my_y: float,
    read: Any, attacks_right: bool, rq: float,
) -> Tuple[float, float, str]:
    """FB holds the outside lane; steps up a few metres when the CB is inside."""
    rq = _clamp(float(rq), 0.0, 1.0)
    side = -1.0 if home_y <= CENTER_Y else 1.0
    lane_y = _clamp(float(home_y), TOUCHLINE_MARGIN_M,
                    PITCH_Y - TOUCHLINE_MARGIN_M)
    home_nx = _ax(home_x, attacks_right)
    ball_nx = _ax(float(getattr(read, "ball_x", home_x)), attacks_right)

    # The CB on my side, if I can see him.
    cb = None
    best_d = 1e9
    for n, p, x, y in _mate_entries(read, ("CB",)):
        same = (y <= CENTER_Y) if side < 0 else (y > CENTER_Y)
        if not same:
            continue
        d = abs(y - home_y)
        if d < best_d:
            best_d = d
            cb = (n, x, y)

    cb_inside = False
    if cb is not None:
        cb_n, cb_x, cb_y = cb
        carrier = getattr(read, "carrier", None)
        cb_on_ball = (carrier == cb_n) or (
            math.hypot(cb_x - float(getattr(read, "ball_x", cb_x)),
                       cb_y - float(getattr(read, "ball_y", cb_y))) <= 4.0)
        # CB has taken the inside gap: he is clearly more central than my lane.
        inside_of_me = (abs(cb_y - CENTER_Y) <=
                        abs(lane_y - CENTER_Y) - 4.0)
        cb_inside = bool(inside_of_me or cb_on_ball)

    step = 0.0
    if cb_inside and ball_nx > home_nx + 2.0:
        step = min(FB_STEP_UP_MAX_M, (ball_nx - home_nx) * 0.40)
        step *= (0.50 + 0.50 * rq)

    target_nx = home_nx + step
    tx = _clamp(_wx(target_nx, attacks_right), 0.0, PITCH_X)
    ty = lane_y
    mode = "step_up" if step >= 0.5 else "hold_width"
    _count(mode)
    return tx, ty, mode


# ---------------------------------------------------------------------------
# 3. Winger: touchline default; refuses drift toward the ball
# ---------------------------------------------------------------------------

def winger_shape_target(
    home_x: float, home_y: float, my_x: float, my_y: float,
    read: Any, attacks_right: bool, rq: float,
    run_mode: Optional[str] = None,
) -> Optional[Tuple[float, float, str]]:
    """Touchline lane unless a cut-inside / far-post run already owns him."""
    if run_mode in RUN_MODES_THAT_OWN_WINGER:
        return None
    rq = _clamp(float(rq), 0.0, 1.0)
    # Default reference is the TOUCHLINE itself, not the formation's 6 m
    # inside-shoulder home: a winger stands on the line.
    if home_y <= CENTER_Y:
        lane_y = WINGER_TOUCHLINE_Y
    else:
        lane_y = PITCH_Y - WINGER_TOUCHLINE_Y
    ball_x = float(getattr(read, "ball_x", home_x))
    # Small ball-depth link; the lateral lane refuses the ball's pull.
    link = 0.12 * (0.50 + 0.50 * rq)
    tx = _clamp(home_x + (ball_x - home_x) * link, 0.0, PITCH_X)
    ty = lane_y
    _count("touchline")
    return tx, ty, "touchline"


# ---------------------------------------------------------------------------
# 4. Out of possession: goal-side first, level with the line he can see
# ---------------------------------------------------------------------------

def out_of_possession_target(
    pos: str, home_x: float, home_y: float, my_x: float, my_y: float,
    read: Any, attacks_right: bool, rq: float,
) -> Optional[Tuple[float, float, str]]:
    """Drop until behind the believed ball and level with the seen line."""
    if pos not in DEF_DROP_ROLES:
        return None
    rq = _clamp(float(rq), 0.0, 1.0)
    home_nx = _ax(home_x, attacks_right)

    # The line he can SEE is the back line (CB/LB/RB), not the midfield.
    line_vals = []
    for _n, mp, mx, _my in _mate_entries(read, DEF_ROLES):
        line_vals.append(_ax(mx, attacks_right))
    if line_vals:
        line_nx = sum(line_vals) / len(line_vals)
    else:
        line_nx = home_nx

    ball_nx = _ax(float(getattr(read, "ball_x", home_x)), attacks_right)
    desired_nx = max(4.0, min(line_nx, ball_nx - GOAL_SIDE_MARGIN_M))

    # Read quality decides how far he actually drops; a poor reader is slow
    # to see the danger behind him and stays short of goal-side.
    commitment = _clamp((rq - 0.10) / 0.55, 0.0, 1.0)
    target_nx = line_nx + (desired_nx - line_nx) * commitment
    tx = _clamp(_wx(target_nx, attacks_right), 0.0, PITCH_X)
    ball_y = float(getattr(read, "ball_y", home_y))
    side = -1.0 if home_y <= CENTER_Y else 1.0
    shift = (ball_y - home_y) * OOP_LATERAL_SHIFT
    ty = home_y + shift
    if pos in ("LB", "RB"):
        # Defending the back line is not hugging the touchline: the full-back
        # tucks inside the shoulder of the same-side CB he can see, so the back
        # four stays compact and slides with the ball.  The old home_y hold left
        # the line 46 m wide and the half-spaces open.
        cb_lats = []
        for _n, _mp, _mx, my in _mate_entries(read, ("CB",)):
            same = (my <= CENTER_Y) if side < 0 else (my > CENTER_Y)
            if same:
                cb_lats.append(my)
        if cb_lats:
            cb_lat = sum(cb_lats) / len(cb_lats)
            ty = cb_lat + side * FB_OOP_TUCK_M
        else:
            ty = home_y - side * FB_OOP_HOME_TUCK_M + shift
        ty = _clamp(ty, FB_OOP_TOUCHLINE_M, PITCH_Y - FB_OOP_TOUCHLINE_M)
    ty = _clamp(ty, 0.0, PITCH_Y)
    _count("goal_side")
    return tx, ty, "goal_side"


# ---------------------------------------------------------------------------
# 5. Press cycle: return to the gap left, goal-side, before the next man
# ---------------------------------------------------------------------------

@dataclass
class ShapeReadState:
    """Per-player press-cycle memory (the gap he left)."""

    press_gap: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    press_active: Dict[str, bool] = field(default_factory=dict)

    def clear(self) -> None:
        self.press_gap.clear()
        self.press_active.clear()


def observe_press_commit(
    state: ShapeReadState, pname: str, my_x: float, my_y: float,
    home_x: float, home_y: float, read: Any, attacks_right: bool,
    pressing: bool, has_ball: bool,
) -> None:
    """Remember the gap a presser left when he commits to the ball."""
    if has_ball:
        state.press_gap.pop(pname, None)
        state.press_active.pop(pname, None)
        return
    if not pressing:
        return
    if state.press_active.get(pname):
        return
    my_nx = _ax(my_x, attacks_right)
    ball_nx = _ax(float(getattr(read, "ball_x", my_x)), attacks_right)
    gap_nx = max(3.0, min(my_nx, ball_nx - 1.0))
    state.press_gap[pname] = (_wx(gap_nx, attacks_right), float(my_y))
    state.press_active[pname] = True


def press_recovery_target(
    state: ShapeReadState, pname: str, my_x: float, my_y: float,
    read: Any, attacks_right: bool, rq: float,
    player: Any = None, stamina_pct: float = 100.0,
) -> Optional[Tuple[float, float, float, str]]:
    """After the ball goes past him, return goal-side to the gap he left.

    Returns ``(tx, ty, commitment, "recover")`` or ``None``.  Commitment is
    scaled by work rate and live stamina: a hard-working fresh player returns
    to the gap, a lazy or drained one stops short of it.
    """
    gap = state.press_gap.get(pname)
    if gap is None or not state.press_active.get(pname):
        return None
    my_nx = _ax(my_x, attacks_right)
    ball_nx = _ax(float(getattr(read, "ball_x", my_x)), attacks_right)
    if ball_nx >= my_nx - 0.5:
        # No longer past him: he is back level, look for the next man.
        state.press_active[pname] = False
        _SHAPE_PROBE["recover_reset"] += 1
        return None

    gx, gy = gap
    gap_nx = _ax(gx, attacks_right)
    target_nx = min(gap_nx, max(3.0, ball_nx - GOAL_SIDE_MARGIN_M))
    # Do not walk backward past his own goal line.
    target_nx = max(2.0, target_nx)
    tx = _clamp(_wx(target_nx, attacks_right), 0.0, PITCH_X)
    ty = _clamp(float(gy), 0.0, PITCH_Y)

    if math.hypot(tx - my_x, ty - my_y) <= RECOVERY_ARRIVE_M:
        state.press_active[pname] = False
        _SHAPE_PROBE["recover_arrived"] += 1
        return None

    work_rate = _dna_attr(player, "mental", "work_rate", 65.0)
    dna_stamina = _dna_attr(player, "physical", "stamina", 65.0)
    wr = _clamp(work_rate / 100.0, 0.0, 1.0)
    live = _clamp(float(stamina_pct) / 100.0, 0.0, 1.0)
    st = 0.65 * live + 0.35 * _clamp(dna_stamina / 100.0, 0.0, 1.0)
    rq = _clamp(float(rq), 0.0, 1.0)
    commitment = _clamp((0.55 * wr + 0.45 * st) * (0.70 + 0.30 * rq),
                        0.08, 1.0)
    out_x = my_x + (tx - my_x) * commitment
    out_y = my_y + (ty - my_y) * commitment
    _count("recover")
    return out_x, out_y, commitment, "recover"
