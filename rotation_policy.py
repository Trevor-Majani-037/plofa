"""
Match-importance rotation policy (explainable, deterministic).

Use cases:
- Strong team vs much lower-ranked opponent: rest/protect some heavy-minute starters,
  give 2nd/3rd-team or youth minutes.
- Important match: keep strongest XI.
- Low-risk lead: plan early sub for star.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional


def _clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return float(max(lo, min(hi, x)))


@dataclass
class RotationAdvice:
    team: str
    opponent: str
    match_importance: float
    rotation_window: bool
    max_rotations: int
    start_star_then_sub: bool
    reasons: List[str]
    candidate_rest_names: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def match_importance(team_rank: Optional[int], opp_rank: Optional[int], *, must_win: bool = False,
                     derby: bool = False, congestion: bool = False) -> float:
    # 0 low-risk, 1 must-win/high-risk
    imp = 0.45
    if team_rank and opp_rank:
        gap = opp_rank - team_rank
        if gap >= 10:
            imp -= 0.18  # strong team vs much weaker
        elif gap <= -5:
            imp += 0.15  # playing stronger side
    if must_win:
        imp += 0.25
    if derby:
        imp += 0.15
    if congestion:
        imp -= 0.05  # can rotate, but also risk; keep modest
    return _clip(imp)


def rotation_advice(team: str, opponent: str, *, team_rank: Optional[int], opp_rank: Optional[int],
                    heavy_minute_players: List[str], manager_personality: str = "balanced",
                    must_win: bool = False, derby: bool = False, congestion: bool = False) -> RotationAdvice:
    imp = match_importance(team_rank, opp_rank, must_win=must_win, derby=derby, congestion=congestion)
    personality = (manager_personality or "balanced").lower()
    window = imp <= 0.42 and not must_win and not derby
    max_rot = 0
    if window:
        max_rot = 2 if personality in {"balanced", "pragmatic", "calm"} else 3 if personality in {"developmental", "aggressive"} else 1
    reasons = []
    if window:
        reasons.append(f"Low-risk context vs {opponent} (importance {imp:.2f}); rotation window open.")
        if heavy_minute_players:
            reasons.append("Protect heavy-minute players and give trusted 2nd/3rd-team minutes.")
    else:
        reasons.append(f"Match importance {imp:.2f}; keep core XI stable.")
    start_star_then_sub = window and bool(heavy_minute_players)
    if start_star_then_sub:
        reasons.append("Plan: start key player, sub around 60-70' if game state is safe.")
    return RotationAdvice(
        team=team,
        opponent=opponent,
        match_importance=round(imp, 3),
        rotation_window=window,
        max_rotations=max_rot,
        start_star_then_sub=start_star_then_sub,
        reasons=reasons,
        candidate_rest_names=heavy_minute_players[: max_rot or 1],
    )
