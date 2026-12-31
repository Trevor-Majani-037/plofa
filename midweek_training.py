"""
Midweek training system (scaffold, deterministic).

Same staff, different job:
- Head coach sets weekly plan
- Tactical analyst prepares opponent/shape focus
- Performance analyst reviews match data
- Fitness coach manages load
- Physio flags risk
- GK coach runs GK unit
- Assistant coach runs individual/small-group work

This module is a first real scaffold: no match-engine coupling.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional
import hashlib


SESSION_TYPES = (
    "RECOVERY",
    "TACTICAL_VIDEO",
    "TACTICAL_SHAPE",
    "PRESSING_TRIGGERS",
    "BUILD_UP",
    "FINISHING",
    "SET_PIECES",
    "GK_UNIT",
    "STRENGTH",
    "CONDITIONING",
    "SMALL_SIDED",
    "INDIVIDUAL_CORRECTION",
)


def _clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return float(max(lo, min(hi, x)))


def _stable_u01(text: str) -> float:
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


@dataclass
class TrainingSession:
    day: str
    session_type: str
    intensity: float
    duration_min: int
    focus: str
    lead_role: str
    objective: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PlayerTrainingPlan:
    player: str
    position: str
    load: float
    focus: str
    medical_note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class WeeklyTrainingPlan:
    club: str
    matchday: int
    coach: str
    sessions: List[TrainingSession] = field(default_factory=list)
    player_plans: List[PlayerTrainingPlan] = field(default_factory=list)
    staff_notes: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def build_weekly_plan(
    club: str,
    *,
    matchday: int,
    coach: str = "Head Coach",
    next_opponent: str = "",
    last_match_signals: Optional[Dict[str, Any]] = None,
    player_rows: Optional[List[Dict[str, Any]]] = None,
) -> WeeklyTrainingPlan:
    """Build a deterministic weekly plan from match signals + staff roles."""
    signals = last_match_signals or {}
    xg_for = float(signals.get("xg_for", 0.0))
    xg_against = float(signals.get("xg_against", 0.0))
    goals_for = float(signals.get("goals_for", 0.0))
    goals_against = float(signals.get("goals_against", 0.0))
    fatigue = float(signals.get("fatigue", 0.45))

    sessions: List[TrainingSession] = []
    notes: List[Dict[str, Any]] = []

    # Monday recovery / physio
    sessions.append(TrainingSession("Mon", "RECOVERY", 0.25, 45, "regeneration", "PHYSIO", "Recover legs and clear soreness"))
    notes.append({"role": "PHYSIO", "note": "Recovery first; monitor soft-tissue risk after match load."})

    # Tuesday tactical video + shape
    sessions.append(TrainingSession("Tue", "TACTICAL_VIDEO", 0.35, 40, "match review", "PERFORMANCE_ANALYST", "Show what happened with clips/stats"))
    shape_focus = "compact block" if xg_against > xg_for else "chance creation"
    sessions.append(TrainingSession("Tue", "TACTICAL_SHAPE", 0.55, 60, shape_focus, "TACTICAL_ANALYST", f"Prepare structure vs {next_opponent or 'next opponent'}"))
    notes.append({"role": "TACTICAL_ANALYST", "note": f"Shape focus: {shape_focus}."})

    # Wednesday intensity depends on fatigue
    cond_int = _clip(0.65 - fatigue * 0.25)
    sessions.append(TrainingSession("Wed", "SMALL_SIDED", cond_int, 70, "intensity + decisions", "ASSISTANT_COACH", "Game-speed decisions"))
    sessions.append(TrainingSession("Wed", "CONDITIONING" if fatigue < 0.6 else "RECOVERY", _clip(cond_int - 0.1), 35, "load management", "FITNESS_COACH", "Manage weekly load"))
    notes.append({"role": "FITNESS_COACH", "note": f"Load adjusted for fatigue {fatigue:.2f}."})

    # Thursday attacking/defending emphasis
    if goals_for <= goals_against or xg_for < 1.0:
        sessions.append(TrainingSession("Thu", "FINISHING", 0.60, 55, "box finishing", "ASSISTANT_COACH", "Improve shot quality and conversion"))
        notes.append({"role": "ASSISTANT_COACH", "note": "Extra finishing block due to low chance conversion/output."})
    else:
        sessions.append(TrainingSession("Thu", "PRESSING_TRIGGERS", 0.60, 55, "press cues", "TACTICAL_ANALYST", "Lock pressing triggers"))
    sessions.append(TrainingSession("Thu", "GK_UNIT", 0.55, 50, "crosses and shot-stopping", "GK_COACH", "GK handling/crosses/1v1"))

    # Friday set pieces / match prep
    sessions.append(TrainingSession("Fri", "SET_PIECES", 0.45, 50, "attacking + defending set pieces", "SET_PIECE_COACH", "Dead-ball routines"))
    sessions.append(TrainingSession("Fri", "TACTICAL_VIDEO", 0.25, 25, "opponent prep", "TACTICAL_ANALYST", f"Opponent briefing: {next_opponent or 'next opponent'}"))
    notes.append({"role": "HEAD_COACH", "note": "Coach sets final message and XI intent."})

    player_plans = []
    for row in (player_rows or []):
        name = str(row.get("name") or "")
        if not name:
            continue
        stam = float(row.get("stamina", 100.0))
        pos = str(row.get("position") or "")
        injured = bool(row.get("injured", False))
        load = _clip(0.75 - max(0.0, (60.0 - stam)) / 100.0)
        if injured:
            load = min(load, 0.20)
        focus = "recovery" if (injured or stam < 55) else ("position-specific" if pos in {"GK","ST","CF","LW","RW"} else "team tactical")
        medical = "injury rehab / physio" if injured else ("physio check" if stam < 45 else "")
        player_plans.append(PlayerTrainingPlan(player=name, position=pos, load=load, focus=focus, medical_note=medical))

    return WeeklyTrainingPlan(club=club, matchday=int(matchday), coach=coach, sessions=sessions, player_plans=player_plans, staff_notes=notes)


def format_weekly_plan(plan: WeeklyTrainingPlan) -> str:
    lines = [f"Weekly plan — {plan.club} (MD {plan.matchday}) | coach {plan.coach}"]
    for s in plan.sessions:
        lines.append(f"- {s.day}: {s.session_type} ({s.duration_min}m, int {s.intensity:.2f}, {s.lead_role}) — {s.focus}")
    if plan.staff_notes:
        lines.append("Staff notes:")
        for n in plan.staff_notes:
            lines.append(f" - [{n.get('role')}] {n.get('note')}")
    if plan.player_plans:
        lines.append("Player load flags:")
        for p in plan.player_plans[:8]:
            extra = f" | {p.medical_note}" if p.medical_note else ""
            lines.append(f" - {p.player} ({p.position}): load {p.load:.2f}, focus {p.focus}{extra}")
    return "\n".join(lines)

def plan_to_match_prep(plan: WeeklyTrainingPlan) -> Dict[str, Any]:
    """Convert weekly training into next-match prep modifiers (data, not engine mutation)."""
    focus = {"press":0.0,"shape":0.0,"finishing":0.0,"set_pieces":0.0,"gk":0.0,"recovery":0.0}
    load = 0.0
    for s in plan.sessions:
        load += s.intensity * (s.duration_min / 90.0)
        if s.session_type in {"PRESSING_TRIGGERS","SMALL_SIDED"}: focus["press"] += 0.15
        if s.session_type in {"TACTICAL_SHAPE","TACTICAL_VIDEO","BUILD_UP"}: focus["shape"] += 0.12
        if s.session_type in {"FINISHING"}: focus["finishing"] += 0.18
        if s.session_type in {"SET_PIECES"}: focus["set_pieces"] += 0.15
        if s.session_type in {"GK_UNIT"}: focus["gk"] += 0.15
        if s.session_type in {"RECOVERY"}: focus["recovery"] += 0.12
    # normalize
    for k in focus: focus[k] = _clip(focus[k])
    prep = {
        "club": plan.club,
        "matchday": plan.matchday,
        "tactical_familiarity": _clip(0.45 + focus["shape"] * 0.4),
        "pressing_readiness": _clip(0.45 + focus["press"] * 0.4),
        "finishing_confidence": _clip(0.45 + focus["finishing"] * 0.35),
        "set_piece_readiness": _clip(0.45 + focus["set_pieces"] * 0.35),
        "gk_readiness": _clip(0.45 + focus["gk"] * 0.35),
        "fatigue_risk": _clip(max(0.1, load / 8.0 - focus["recovery"] * 0.25)),
        "focus": focus,
    }
    return prep


def player_development_deltas(plan: WeeklyTrainingPlan) -> List[Dict[str, Any]]:
    """Suggested small development deltas (for season pipeline; no direct DNA mutation)."""
    deltas = []
    for p in plan.player_plans:
        d = {"player": p.player, "position": p.position, "load": p.load, "deltas": {}}
        if p.focus == "recovery":
            d["deltas"]["freshness"] = +0.05
        elif p.focus == "position-specific":
            d["deltas"]["role_familiarity"] = +0.02
        else:
            d["deltas"]["tactical_familiarity"] = +0.02
        if p.medical_note:
            d["deltas"]["injury_risk"] = +0.03
        deltas.append(d)
    return deltas


def save_weekly_plan(plan: WeeklyTrainingPlan, root: str = "coaching_staff/training") -> str:
    import json, os
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, f"{plan.club.replace(' ','_')}_MD{plan.matchday}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(plan.to_dict(), f, ensure_ascii=False, indent=2)
    return path

def load_weekly_plan(club: str, matchday: int, root: str = "coaching_staff/training") -> Optional[Dict[str, Any]]:
    import json, os
    path = os.path.join(root, f"{club.replace(' ','_')}_MD{int(matchday)}.json")
    if not os.path.exists(path):
        return None
    try:
        return json.loads(open(path, encoding='utf-8').read())
    except Exception:
        return None


def _cli() -> int:
    import argparse, json
    ap = argparse.ArgumentParser(description="Build/save a midweek training plan (read-only inputs).")
    ap.add_argument("--club", required=True)
    ap.add_argument("--matchday", type=int, required=True)
    ap.add_argument("--coach", default="Head Coach")
    ap.add_argument("--next-opponent", default="")
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    plan = build_weekly_plan(args.club, matchday=args.matchday, coach=args.coach, next_opponent=args.next_opponent)
    out = {"plan": plan.to_dict(), "match_prep": plan_to_match_prep(plan), "development_deltas": player_development_deltas(plan)}
    if args.save:
        out["saved"] = save_weekly_plan(plan)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())


