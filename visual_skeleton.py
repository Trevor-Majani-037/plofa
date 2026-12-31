"""
Non-authoritative visual skeleton/pose layer (Phase 4).

No match-engine imports. Deterministic mapping from player state + tags to a
simple human-rig pose for replay/visualization.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Iterable, List, Mapping, Optional

RIG_JOINTS = (
    "pelvis", "spine", "neck", "head",
    "shoulder_l", "elbow_l", "hand_l",
    "shoulder_r", "elbow_r", "hand_r",
    "hip_l", "knee_l", "foot_l",
    "hip_r", "knee_r", "foot_r",
)

# Simple bone edges for debug/stick rendering (non-authoritative).
RIG_BONES = (
    ("pelvis", "spine"), ("spine", "neck"), ("neck", "head"),
    ("neck", "shoulder_l"), ("shoulder_l", "elbow_l"), ("elbow_l", "hand_l"),
    ("neck", "shoulder_r"), ("shoulder_r", "elbow_r"), ("elbow_r", "hand_r"),
    ("pelvis", "hip_l"), ("hip_l", "knee_l"), ("knee_l", "foot_l"),
    ("pelvis", "hip_r"), ("hip_r", "knee_r"), ("knee_r", "foot_r"),
)

SKELETON_FLAG = "PLOFA_VISUAL_SKELETON"
_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off", ""}


def skeleton_enabled() -> bool:
    """Visual skeleton export flag (default ON; non-authoritative)."""
    raw = os.environ.get(SKELETON_FLAG)
    if raw is None:
        return True
    v = raw.strip().lower()
    if v in _FALSY:
        return False
    if v in _TRUTHY:
        return True
    return True


def _f(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return float(default)


def _get(state: Any, name: str, default: Any = None) -> Any:
    if isinstance(state, Mapping):
        return state.get(name, default)
    return getattr(state, name, default)


def pose_from_state(state: Any, event_tags: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Build a deterministic human-rig pose from a kinematic player state.

    Input is non-authoritative visual data: x,y,z,vx,vy,vz,facing,grounded,
    vertical_mode. `state` may be a dict or object with matching attrs.
    """
    tags = set(event_tags or [])
    x = _f(_get(state, "x", _get(state, "current_x", 0.0)))
    y = _f(_get(state, "y", _get(state, "current_y", 0.0)))
    z = max(0.0, _f(_get(state, "z", 0.0)))
    vx = _f(_get(state, "vx", 0.0))
    vy = _f(_get(state, "vy", 0.0))
    vz = _f(_get(state, "vz", 0.0))
    raw_facing = _get(state, "body_facing", None)
    if raw_facing is None:
        raw_facing = _get(state, "facing", None)
    speed = (vx * vx + vy * vy) ** 0.5
    if raw_facing is None:
        import math as _math
        facing = _math.atan2(vy, vx) if speed > 0.1 else 0.0
    else:
        facing = _f(raw_facing, 0.0)
    grounded = bool(_get(state, "grounded", True))
    mode = str(_get(state, "vertical_mode", "grounded") or "grounded")
    run = max(0.0, min(1.0, speed / 8.0))
    airborne = (not grounded) or z > 0.05 or mode in {"jump_takeoff", "airborne", "landing", "dive"}
    fallen = mode == "fallen" or "foul_victim" in tags
    dive = mode == "dive" or "gk_dive" in tags

    # Facing unit vector in XY.
    import math
    fx, fy = math.cos(facing), math.sin(facing)
    sx, sy = -fy, fx  # side vector

    hip_h = 0.95 + min(0.15, z * 0.1)
    shoulder_h = 1.45 + min(0.10, z * 0.05)
    head_h = 1.75 + min(0.10, z * 0.05)
    crouch = 0.12 if mode in {"landing", "takeoff"} else 0.0
    if fallen:
        hip_h, shoulder_h, head_h = 0.25, 0.35, 0.45
    if dive:
        hip_h, shoulder_h, head_h = 0.55 + z * 0.2, 0.65 + z * 0.2, 0.75 + z * 0.2

    stride = 0.35 * run
    arm = 0.25 * run
    up = max(0.0, z)

    def P(dx=0.0, dy=0.0, dz=0.0):
        return [round(x + dx, 4), round(y + dy, 4), round(dz, 4)]

    pelvis = P(0.0, 0.0, up + hip_h - crouch)
    spine = P(fx * 0.05, fy * 0.05, up + (hip_h + shoulder_h) * 0.5 - crouch)
    neck = P(fx * 0.08, fy * 0.08, up + shoulder_h - crouch)
    head = P(fx * 0.10, fy * 0.10, up + head_h - crouch)

    shoulder_l = P(sx * 0.20 + fx * 0.08, sy * 0.20 + fy * 0.08, up + shoulder_h - crouch)
    shoulder_r = P(-sx * 0.20 + fx * 0.08, -sy * 0.20 + fy * 0.08, up + shoulder_h - crouch)
    elbow_l = P(sx * 0.28 + fx * (0.08 - arm), sy * 0.28 + fy * (0.08 - arm), up + 1.15 - crouch)
    elbow_r = P(-sx * 0.28 + fx * (0.08 + arm), -sy * 0.28 + fy * (0.08 + arm), up + 1.15 - crouch)
    hand_l = P(sx * 0.30 + fx * (0.05 - arm * 1.2), sy * 0.30 + fy * (0.05 - arm * 1.2), up + 0.85 - crouch)
    hand_r = P(-sx * 0.30 + fx * (0.05 + arm * 1.2), -sy * 0.30 + fy * (0.05 + arm * 1.2), up + 0.85 - crouch)

    hip_l = P(sx * 0.12, sy * 0.12, up + hip_h - crouch)
    hip_r = P(-sx * 0.12, -sy * 0.12, up + hip_h - crouch)
    knee_l = P(sx * 0.12 + fx * stride, sy * 0.12 + fy * stride, up + 0.50 - crouch * 0.5)
    knee_r = P(-sx * 0.12 - fx * stride, -sy * 0.12 - fy * stride, up + 0.50 - crouch * 0.5)
    foot_l = P(sx * 0.14 + fx * stride * 1.2, sy * 0.14 + fy * stride * 1.2, up + 0.05)
    foot_r = P(-sx * 0.14 - fx * stride * 1.2, -sy * 0.14 - fy * stride * 1.2, up + 0.05)

    if airborne and not fallen:
        # Tuck/extend legs slightly in air.
        knee_l[2] = up + 0.65
        knee_r[2] = up + 0.60
        foot_l[2] = up + 0.20
        foot_r[2] = up + 0.15
        hand_l[2] = up + 1.25
        hand_r[2] = up + 1.25
    if fallen:
        # Flat body along facing axis.
        head = P(fx * 0.9, fy * 0.9, 0.35)
        neck = P(fx * 0.7, fy * 0.7, 0.32)
        spine = P(fx * 0.4, fy * 0.4, 0.28)
        pelvis = P(0.0, 0.0, 0.25)
        shoulder_l = P(fx * 0.65 + sx * 0.18, fy * 0.65 + sy * 0.18, 0.33)
        shoulder_r = P(fx * 0.65 - sx * 0.18, fy * 0.65 - sy * 0.18, 0.33)
        hand_l = P(fx * 1.0 + sx * 0.25, fy * 1.0 + sy * 0.25, 0.20)
        hand_r = P(fx * 1.0 - sx * 0.25, fy * 1.0 - sy * 0.25, 0.20)
        hip_l = P(sx * 0.10, sy * 0.10, 0.22)
        hip_r = P(-sx * 0.10, -sy * 0.10, 0.22)
        knee_l = P(-fx * 0.35 + sx * 0.10, -fy * 0.35 + sy * 0.10, 0.18)
        knee_r = P(-fx * 0.35 - sx * 0.10, -fy * 0.35 - sy * 0.10, 0.18)
        foot_l = P(-fx * 0.75 + sx * 0.12, -fy * 0.75 + sy * 0.12, 0.10)
        foot_r = P(-fx * 0.75 - sx * 0.12, -fy * 0.75 - sy * 0.12, 0.10)

    joints = {
        "pelvis": pelvis, "spine": spine, "neck": neck, "head": head,
        "shoulder_l": shoulder_l, "elbow_l": elbow_l, "hand_l": hand_l,
        "shoulder_r": shoulder_r, "elbow_r": elbow_r, "hand_r": hand_r,
        "hip_l": hip_l, "knee_l": knee_l, "foot_l": foot_l,
        "hip_r": hip_r, "knee_r": knee_r, "foot_r": foot_r,
    }
    return {
        "v": 1,
        "rig": list(RIG_JOINTS),
        "bones": [list(b) for b in RIG_BONES],
        "mode": mode,
        "grounded": grounded,
        "fallen": fallen,
        "airborne": bool(airborne and not fallen),
        "joints": joints,
    }


def pose_rows_from_replay_rows(rows: List[Mapping[str, Any]], event_tags_by_name: Optional[Mapping[str, Iterable[str]]] = None) -> List[Dict[str, Any]]:
    """Convert replay/player rows to pose rows (non-authoritative)."""
    tags_map = event_tags_by_name or {}
    out = []
    for row in rows or []:
        name = row.get("name") or row.get("player") or row.get("player_name")
        pose = pose_from_state(row, tags_map.get(name, ()))
        out.append({"name": name, "t": row.get("t") or row.get("match_clock_s"), "pose": pose})
    return out
