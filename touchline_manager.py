"""
Touchline manager: reads the game with coarse perception and issues instructions.

This is the bridge between manager_perception (eyes) and match decisions.
It is pure/read-only: no engine mutation, no RNG, deterministic.

The manager does NOT see internal engine knobs. He sees delayed, categorical
signals (fatigue, confidence, momentum, opponent posture, player state) and
turns them into touchline instructions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from manager_perception import (
    perceive_best_player_state,
    perceive_game_importance,
    perceive_key_player_available,
    perceive_momentum,
    perceive_opp_posture,
    perceive_player_state,
    perceive_recent_goal_impact,
    perceive_team_confidence,
    perceive_team_fatigue,
)
from manager_sensors import extract_manager_sensors


POSTURES = ("HOLD", "PRESS", "PROTECT", "COMMIT", "RESET")
POSTURE_TO_STANCE = {
    "HOLD": "BALANCED",
    "PRESS": "PRESSING",
    "PROTECT": "DEFENSIVE",
    "COMMIT": "ATTACKING",
    "RESET": "BALANCED",
}


def _clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return float(max(lo, min(hi, x)))


@dataclass
class TouchlineRead:
    team: str
    minute: int
    score_diff: int
    team_fatigue: float
    team_confidence: float
    momentum: float
    opp_posture: float
    best_player_state: float
    key_player_available: float
    game_importance: float
    recent_goal_impact: float
    notes: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TouchlineInstruction:
    team: str
    minute: int
    posture: str
    team_stance: str
    pressing_intensity: float
    width: float
    tempo: float
    sub_urgency: float
    reason: str
    read: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _score_diff_for_team(engine: Any, team: str) -> int:
    home = getattr(engine, "home_team", "")
    state = engine.state
    home_goals = int(getattr(state, "home_goals", getattr(state, "home_score", 0)) or 0)
    away_goals = int(getattr(state, "away_goals", getattr(state, "away_score", 0)) or 0)
    gd = home_goals - away_goals
    return gd if team == home else -gd


def _opponent_team(engine: Any, team: str) -> str:
    home = getattr(engine, "home_team", "")
    away = getattr(engine, "away_team", "")
    return away if team == home else home


def touchline_read(engine: Any, team: str, mind: Any = None) -> TouchlineRead:
    """Manager's perceived read of the game (coarse, delayed, no internals)."""
    opp = _opponent_team(engine, team)
    fatigue = perceive_team_fatigue(engine, team)
    confidence = perceive_team_confidence(engine, team)
    momentum = perceive_momentum(engine, team)
    opp_posture = perceive_opp_posture(engine, opp)
    best_state = perceive_best_player_state(engine, team)
    key_available = perceive_key_player_available(engine, team)
    importance = perceive_game_importance(engine)
    goal_impact = perceive_recent_goal_impact(engine, team)
    minute = int(getattr(engine.state, "current_minute", 0))
    score_diff = _score_diff_for_team(engine, team)

    notes: List[str] = []
    if fatigue >= 0.8:
        notes.append("legs are fading")
    elif fatigue <= 0.2:
        notes.append("energy still good")
    if confidence <= 0.2:
        notes.append("body language is flat")
    elif confidence >= 0.8:
        notes.append("team looks confident")
    if momentum <= 0.0:
        notes.append("we are being pinned back")
    elif momentum >= 1.0:
        notes.append("we are carrying the game")
    if opp_posture >= 1.0:
        notes.append("opponent line is high")
    elif opp_posture <= 0.0:
        notes.append("opponent is sitting deep")
    if goal_impact <= 0.0:
        notes.append("recent concession hurt us")
    elif goal_impact >= 1.0:
        notes.append("recent goal lifted us")
    if best_state <= 0.2:
        notes.append("key player looks off it")
    if key_available <= 0.0:
        notes.append("key player unavailable")
    if not notes:
        notes.append("game is stable")

    return TouchlineRead(
        team=team,
        minute=minute,
        score_diff=score_diff,
        team_fatigue=fatigue,
        team_confidence=confidence,
        momentum=momentum,
        opp_posture=opp_posture,
        best_player_state=best_state,
        key_player_available=key_available,
        game_importance=importance,
        recent_goal_impact=goal_impact,
        notes=notes,
    )


def _brain_or_heuristic_posture(read: TouchlineRead, brain: Any = None, mind: Any = None, engine: Any = None, team: str = "") -> str:
    # Prefer brain when provided.
    if brain is not None and engine is not None and team:
        try:
            sensors = extract_manager_sensors(engine, team)
            if mind is not None and hasattr(mind, "filter_perception"):
                sensors = mind.filter_perception(sensors, engine)
            raw = brain.forward(sensors)
            probs = np.asarray(raw.get("posture_probs", [0.2, 0.2, 0.2, 0.2, 0.2]), dtype=float)
            if mind is not None and hasattr(mind, "filter_posture"):
                probs = np.asarray(mind.filter_posture(probs, engine), dtype=float)
            idx = int(np.argmax(probs))
            idx = max(0, min(idx, len(POSTURES) - 1))
            return POSTURES[idx]
        except Exception:
            pass

    # Heuristic fallback: reads + score/game state.
    if read.score_diff < 0 and read.minute >= 65:
        return "COMMIT" if read.team_fatigue < 0.8 else "PRESS"
    if read.score_diff < 0:
        return "PRESS" if read.momentum <= 0.5 else "COMMIT"
    if read.score_diff > 0 and read.minute >= 70:
        return "PROTECT" if read.opp_posture >= 0.5 or read.momentum <= 0.0 else "HOLD"
    if read.score_diff > 0:
        return "HOLD"
    # Level
    if read.momentum <= 0.0 and read.team_confidence <= 0.5:
        return "RESET"
    if read.opp_posture <= 0.0 and read.minute >= 60:
        return "PRESS"
    return "HOLD"


def _instruction_values(read: TouchlineRead, posture: str, mind: Any = None) -> Dict[str, float]:
    base = {
        "HOLD":    {"pressing": 0.45, "width": 0.50, "tempo": 0.50, "sub": 0.20},
        "PRESS":   {"pressing": 0.72, "width": 0.55, "tempo": 0.62, "sub": 0.25},
        "PROTECT": {"pressing": 0.32, "width": 0.44, "tempo": 0.38, "sub": 0.35},
        "COMMIT":  {"pressing": 0.68, "width": 0.62, "tempo": 0.74, "sub": 0.40},
        "RESET":   {"pressing": 0.40, "width": 0.48, "tempo": 0.44, "sub": 0.30},
    }[posture]

    pressing = base["pressing"]
    width = base["width"]
    tempo = base["tempo"]
    sub = base["sub"]

    # Read-driven adjustments (touchline, not omniscient).
    if read.team_fatigue >= 0.8:
        pressing -= 0.12
        tempo -= 0.08
        sub += 0.30
    elif read.team_fatigue >= 0.5:
        sub += 0.10
    if read.momentum >= 1.0:
        pressing += 0.05
        tempo += 0.05
    elif read.momentum <= 0.0:
        pressing -= 0.05
        width -= 0.03
    if read.opp_posture >= 1.0:
        # High line: keep width/tempo for transitions.
        width += 0.04
        tempo += 0.04
    elif read.opp_posture <= 0.0:
        # Deep block: width helps.
        width += 0.06
    if read.best_player_state <= 0.2:
        sub += 0.15
    if read.recent_goal_impact <= 0.0:
        sub += 0.05

    # Manager personality can nudge these.
    if mind is not None:
        sub = float(mind.filter_sub_urgency(sub, None))
        # Pressure handling: low-pressure-handling managers panic-press/chase more.
        ph = _clip(float(getattr(mind, "pressure_handling", 0.5)))
        if read.score_diff < 0:
            pressing += (0.5 - ph) * 0.10
            tempo += (0.5 - ph) * 0.06

    return {
        "pressing_intensity": _clip(pressing),
        "width": _clip(width),
        "tempo": _clip(tempo),
        "sub_urgency": _clip(sub),
    }


def touchline_instructions(engine: Any, team: str, brain: Any = None, mind: Any = None) -> TouchlineInstruction:
    """Produce touchline instructions from perceived reads (no engine mutation)."""
    read = touchline_read(engine, team, mind=mind)
    posture = _brain_or_heuristic_posture(read, brain=brain, mind=mind, engine=engine, team=team)
    vals = _instruction_values(read, posture, mind=mind)

    reason_bits = [f"posture={posture}"]
    if read.score_diff != 0:
        reason_bits.append(f"score_diff={read.score_diff:+d}")
    reason_bits.extend(read.notes[:3])
    reason = "; ".join(reason_bits)

    return TouchlineInstruction(
        team=team,
        minute=read.minute,
        posture=posture,
        team_stance=POSTURE_TO_STANCE.get(posture, "BALANCED"),
        pressing_intensity=vals["pressing_intensity"],
        width=vals["width"],
        tempo=vals["tempo"],
        sub_urgency=vals["sub_urgency"],
        reason=reason,
        read=read.to_dict(),
    )


def format_touchline_instruction(inst: TouchlineInstruction) -> str:
    r = inst.read
    lines = [
        f"Touchline — {inst.team} (min {inst.minute}, GD {r.get('score_diff', 0):+d})",
        f"Read: fatigue {r.get('team_fatigue'):.1f}, confidence {r.get('team_confidence'):.1f}, momentum {r.get('momentum'):.1f}, opp line {r.get('opp_posture'):.1f}, goal impact {r.get('recent_goal_impact'):.1f}",
        f"Instruction: {inst.posture} / {inst.team_stance} | press {inst.pressing_intensity:.2f} width {inst.width:.2f} tempo {inst.tempo:.2f} sub_urgency {inst.sub_urgency:.2f}",
        f"Reason: {inst.reason}",
    ]
    notes = r.get("notes") or []
    if notes:
        lines.append("Notes: " + ", ".join(notes))
    return "\n".join(lines)


__all__ = [
    "TouchlineRead",
    "TouchlineInstruction",
    "touchline_read",
    "touchline_instructions",
    "format_touchline_instruction",
]
