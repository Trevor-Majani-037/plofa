"""
Team board / ownership model (stats-first, deterministic).

This is the meta layer above the manager:
- boards watch results and (later) performance signals
- boards keep private confidence + a hidden shortlist
- boards can recommend support/warning/sack/hire

No engine wiring in this module. It is pure evaluation/state logic.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import hashlib
import json
from pathlib import Path


BOARD_VERSION = 1
DEFAULT_BOARD_STATE = Path("board_state.json")

RECOMMENDATIONS = ("BACK", "MONITOR", "WARNING", "SACK")
IDENTITY_STYLES = (
    "POSSESSION_DOMINANT",
    "ATTACKING",
    "FLUID_COUNTER",
    "HIGH_PRESS",
    "STRUCTURED_DEFENSE",
    "DISCIPLINE_DIRECT",
    "DIRECT_LONG",
)


def _clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return float(max(lo, min(hi, x)))


def _stable_u01(text: str) -> float:
    """Deterministic 0..1 value from text (no RNG)."""
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


def _stable_pick(items: Sequence[str], key: str) -> str:
    if not items:
        return ""
    idx = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % len(items)
    return items[idx]


@dataclass
class BoardProfile:
    club: str
    ambition: float = 0.5          # 0 low-table survival, 1 title/continental
    patience: float = 0.5          # 0 impulsive, 1 patient
    emotionality: float = 0.5      # 0 cold/strategic, 1 emotional/reactive
    meddling: float = 0.4          # 0 hands-off, 1 interferes
    youth_focus: float = 0.5
    identity_style: str = "ATTACKING"
    budget_mood: float = 0.5       # 0 constrained, 1 strong backing
    trust_in_manager: float = 0.6  # current board trust
    confidence: float = 0.6        # public-ish board confidence
    hidden_shortlist: List[Dict[str, Any]] = field(default_factory=list)
    last_recommendation: str = "BACK"
    last_reasons: List[str] = field(default_factory=list)
    history: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BoardProfile":
        data = dict(d)
        data.setdefault("hidden_shortlist", [])
        data.setdefault("last_reasons", [])
        data.setdefault("history", [])
        return cls(**data)


def default_board_for(club: str, identity_style: str = "ATTACKING") -> BoardProfile:
    """Deterministic board personality. No RNG, stable per club name."""
    u = _stable_u01(f"board:{club}")
    v = _stable_u01(f"board2:{club}")
    w = _stable_u01(f"board3:{club}")
    ambition = _clip(0.35 + 0.45 * u)
    patience = _clip(0.30 + 0.50 * (1.0 - v))
    emotionality = _clip(0.25 + 0.55 * w)
    meddling = _clip(0.20 + 0.55 * v)
    youth_focus = _clip(0.20 + 0.60 * (1.0 - u))
    budget_mood = _clip(0.30 + 0.45 * u)
    trust = _clip(0.55 + 0.15 * (patience - emotionality))
    return BoardProfile(
        club=club,
        ambition=ambition,
        patience=patience,
        emotionality=emotionality,
        meddling=meddling,
        youth_focus=youth_focus,
        identity_style=identity_style or "ATTACKING",
        budget_mood=budget_mood,
        trust_in_manager=trust,
        confidence=trust,
    )


@dataclass
class BoardEvaluation:
    club: str
    manager: str
    confidence: float
    trust: float
    pressure: float
    recommendation: str
    reasons: List[str]
    signals: Dict[str, float]
    hidden_shortlist: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _result_signal_from_history(result_history: Sequence[Sequence[Any]], window: int = 8) -> Tuple[float, float, List[str]]:
    """Return (performance_score 0..1, pressure 0..1, reasons)."""
    reasons: List[str] = []
    recent = list(result_history)[-window:]
    if not recent:
        return 0.55, 0.2, ["no recent results"]
    actual = sum(float(r[1]) for r in recent)
    xp = sum(float(r[2]) for r in recent)
    diff = actual - xp
    score = _clip(0.55 + diff / 12.0)
    pressure = _clip((xp - actual) / 10.0)
    if diff <= -6:
        reasons.append("results well below expected points")
    elif diff <= -3:
        reasons.append("results below expected points")
    elif diff >= 4:
        reasons.append("results above expected points")
    else:
        reasons.append("results roughly tracking expectation")
    last3 = recent[-3:]
    last3_pts = sum(float(r[1]) for r in last3)
    if len(last3) == 3 and last3_pts == 0:
        reasons.append("three-match losing run")
        pressure = _clip(pressure + 0.15)
    elif len(last3) == 3 and last3_pts >= 7:
        reasons.append("strong recent run")
        pressure = _clip(pressure - 0.1)
    return score, pressure, reasons


def _style_fit(manager_style: str, board_style: str) -> float:
    if not manager_style or not board_style:
        return 0.5
    if manager_style == board_style:
        return 0.85
    compat = {
        ("ATTACKING", "POSSESSION_DOMINANT"),
        ("POSSESSION_DOMINANT", "ATTACKING"),
        ("ATTACKING", "HIGH_PRESS"),
        ("HIGH_PRESS", "ATTACKING"),
        ("FLUID_COUNTER", "ATTACKING"),
        ("ATTACKING", "FLUID_COUNTER"),
        ("STRUCTURED_DEFENSE", "DISCIPLINE_DIRECT"),
        ("DISCIPLINE_DIRECT", "STRUCTURED_DEFENSE"),
        ("DIRECT_LONG", "DISCIPLINE_DIRECT"),
        ("DISCIPLINE_DIRECT", "DIRECT_LONG"),
        ("FLUID_COUNTER", "DIRECT_LONG"),
        ("DIRECT_LONG", "FLUID_COUNTER"),
    }
    return 0.65 if (manager_style, board_style) in compat else 0.35


def evaluate_board(
    board: BoardProfile,
    *,
    manager_name: str,
    manager_style: str = "",
    result_history: Optional[Sequence[Sequence[Any]]] = None,
    ledger_confidence: Optional[float] = None,
    matchday: int = 0,
    performance_signal: Optional[float] = None,
) -> BoardEvaluation:
    """Deterministic board evaluation.

    performance_signal is optional and lets a future match-reading layer feed
    "how we played" independently of results.
    """
    hist = result_history or []
    result_score, result_pressure, reasons = _result_signal_from_history(hist)
    long_conf = _clip(ledger_confidence if ledger_confidence is not None else 0.6)
    perf = _clip(performance_signal if performance_signal is not None else result_score)
    fit = _style_fit(manager_style, board.identity_style)

    strategic = (0.35 * long_conf) + (0.30 * result_score) + (0.20 * perf) + (0.15 * fit)
    emotional_swing = (result_pressure - 0.3) * (0.25 + 0.45 * board.emotionality + 0.20 * (1.0 - board.patience))
    confidence = _clip(strategic - emotional_swing)
    trust = _clip((0.70 * board.trust_in_manager) + (0.30 * confidence))
    pressure = _clip((0.55 * result_pressure) + (0.25 * (1.0 - confidence)) + (0.20 * (1.0 - fit)))

    if fit < 0.45:
        reasons.append("style mismatch with board identity")
    elif fit > 0.75:
        reasons.append("style aligned with board identity")
    if performance_signal is not None:
        if performance_signal < 0.35:
            reasons.append("performances poor despite/within results")
            pressure = _clip(pressure + 0.08)
        elif performance_signal > 0.7:
            reasons.append("performances encouraging")

    sack_line = 0.28 + 0.10 * board.patience - 0.06 * board.emotionality
    warn_line = sack_line + 0.15
    monitor_line = warn_line + 0.12

    if confidence <= sack_line or (pressure >= 0.78 and board.emotionality > 0.55):
        rec = "SACK"
        reasons.append("board has lost confidence")
    elif confidence <= warn_line or pressure >= 0.62:
        rec = "WARNING"
        reasons.append("manager under pressure")
    elif confidence <= monitor_line:
        rec = "MONITOR"
    else:
        rec = "BACK"

    board.confidence = round(confidence, 4)
    board.trust_in_manager = round(trust, 4)
    board.last_recommendation = rec
    board.last_reasons = list(reasons)
    entry = {
        "matchday": int(matchday),
        "manager": manager_name,
        "confidence": board.confidence,
        "trust": board.trust_in_manager,
        "pressure": round(pressure, 4),
        "recommendation": rec,
        "reasons": list(reasons),
    }
    board.history = [h for h in board.history if int(h.get("matchday", -1)) != int(matchday)] + [entry]
    board.history = board.history[-20:]

    return BoardEvaluation(
        club=board.club,
        manager=manager_name,
        confidence=board.confidence,
        trust=board.trust_in_manager,
        pressure=round(pressure, 4),
        recommendation=rec,
        reasons=list(reasons),
        signals={
            "long_confidence": round(long_conf, 4),
            "result_score": round(result_score, 4),
            "performance_signal": round(perf, 4),
            "identity_fit": round(fit, 4),
            "result_pressure": round(result_pressure, 4),
        },
    )


# ─────────────────────────────────────────────────────────────
# Candidate pool / hidden shortlist (one-nation world)
# ─────────────────────────────────────────────────────────────

_EXTERNAL_NATIONS = [
    "Italian", "Spanish", "Portuguese", "German", "Dutch", "French",
    "English", "Brazilian", "Argentine", "Croatian", "Serbian",
]
_EXTERNAL_FIRST = [
    "Marco", "Luis", "Rafael", "Niko", "Stefan", "Diego", "Andre",
    "Tomas", "Julian", "Viktor", "Hugo", "Milan", "Oscar", "Fabio",
]
_EXTERNAL_LAST = [
    "Rossi", "Mendes", "Vogel", "Kovac", "Santos", "Silva", "Bauer",
    "Novak", "Ilic", "Costa", "Morel", "Lombardi", "Pereira", "Maric",
]


def _manager_record(club: str, name: str, style: str, source: str, **extra: Any) -> Dict[str, Any]:
    rec = {"name": name, "current_club": club, "style": style, "source": source}
    rec.update(extra)
    return rec


def load_manager_state(path: str | Path = "manager_state.json") -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def build_candidate_pool(
    board: BoardProfile,
    *,
    manager_state: Optional[Dict[str, Any]] = None,
    exclude_club: Optional[str] = None,
    exclude_manager: Optional[str] = None,
    limit_external: int = 4,
) -> List[Dict[str, Any]]:
    """Deterministic candidate pool for a one-nation world.

    Includes internal (other Plofa clubs), plus abstract external managers.
    No other leagues are simulated.
    """
    ms = manager_state or load_manager_state()
    managers = (ms.get("managers") or {}) if isinstance(ms, dict) else {}
    pool: List[Dict[str, Any]] = []

    for club, prof in managers.items():
        if not isinstance(prof, dict):
            continue
        name = str(prof.get("name") or "").strip()
        if not name or (exclude_club and club == exclude_club) or (exclude_manager and name == exclude_manager):
            continue
        pool.append(_manager_record(
            club=club, name=name,
            style=str(prof.get("tactical_philosophy") or prof.get("style") or ""),
            source="internal",
            reputation=prof.get("reputation"),
            risk_tolerance=prof.get("risk_tolerance"),
            prefer_possession=prof.get("prefer_possession"),
        ))

    for i in range(max(0, limit_external)):
        first = _EXTERNAL_FIRST[int(_stable_u01(f"fn:{board.club}:{i}") * len(_EXTERNAL_FIRST)) % len(_EXTERNAL_FIRST)]
        last = _EXTERNAL_LAST[int(_stable_u01(f"ln:{board.club}:{i}") * len(_EXTERNAL_LAST)) % len(_EXTERNAL_LAST)]
        nation = _EXTERNAL_NATIONS[int(_stable_u01(f"nat:{board.club}:{i}") * len(_EXTERNAL_NATIONS)) % len(_EXTERNAL_NATIONS)]
        style = IDENTITY_STYLES[int(_stable_u01(f"st:{board.club}:{i}") * len(IDENTITY_STYLES)) % len(IDENTITY_STYLES)]
        pool.append(_manager_record(
            club="(external market)", name=f"{first} {last}", style=style, source="external",
            nationality=nation,
            reputation=round(0.45 + 0.45 * _stable_u01(f"rep:{board.club}:{i}:{last}"), 3),
        ))

    asst_first = _stable_pick(_EXTERNAL_FIRST, f"asst:{board.club}")
    asst_last = _stable_pick(_EXTERNAL_LAST, f"asst2:{board.club}")
    pool.append(_manager_record(
        club=board.club, name=f"{asst_first} {asst_last} (assistant)", style=board.identity_style,
        source="internal_promotion",
        reputation=round(0.30 + 0.25 * _stable_u01(f"asstrep:{board.club}"), 3),
    ))
    return pool


def rank_candidates(board: BoardProfile, candidates: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    ranked: List[Dict[str, Any]] = []
    for c in candidates:
        style = str(c.get("style") or "")
        fit = _style_fit(style, board.identity_style)
        rep = float(c.get("reputation") or 0.5)
        score = (0.45 * fit) + (0.35 * rep) + (0.20 * board.budget_mood) + (0.08 * board.ambition * rep)
        if c.get("source") == "internal":
            score -= 0.05
        ranked.append({**c, "fit": round(fit, 4), "board_score": round(_clip(score), 4)})
    ranked.sort(key=lambda x: (-float(x["board_score"]), str(x.get("name") or "")))
    return ranked


def update_hidden_shortlist(
    board: BoardProfile,
    candidates: Sequence[Dict[str, Any]],
    *,
    evaluation: BoardEvaluation,
    max_size: int = 3,
) -> List[Dict[str, Any]]:
    """Update board's private shortlist.

    Strategic boards keep a shortlist early; emotional boards act later but sharper.
    The shortlist is hidden state (caller decides whether to reveal).
    """
    ranked = rank_candidates(board, candidates)
    should_refresh = (
        evaluation.recommendation in {"MONITOR", "WARNING", "SACK"}
        or board.meddling > 0.55
        or evaluation.pressure > 0.45
    )
    if should_refresh:
        board.hidden_shortlist = ranked[:max_size]
    elif not board.hidden_shortlist:
        board.hidden_shortlist = ranked[:1]
    return list(board.hidden_shortlist)


def evaluate_club_board(
    club: str,
    *,
    manager_name: str,
    manager_style: str = "",
    result_history: Optional[Sequence[Sequence[Any]]] = None,
    ledger_confidence: Optional[float] = None,
    matchday: int = 0,
    performance_signal: Optional[float] = None,
    board: Optional[BoardProfile] = None,
    manager_state: Optional[Dict[str, Any]] = None,
) -> Tuple[BoardProfile, BoardEvaluation]:
    board = board or default_board_for(club, manager_style or "ATTACKING")
    evaluation = evaluate_board(
        board,
        manager_name=manager_name,
        manager_style=manager_style,
        result_history=result_history,
        ledger_confidence=ledger_confidence,
        matchday=matchday,
        performance_signal=performance_signal,
    )
    pool = build_candidate_pool(
        board,
        manager_state=manager_state,
        exclude_club=club,
        exclude_manager=manager_name,
    )
    evaluation.hidden_shortlist = update_hidden_shortlist(board, pool, evaluation=evaluation)
    return board, evaluation


# ─────────────────────────────────────────────────────────────
# Persistence / season update
# ─────────────────────────────────────────────────────────────

def load_board_state(path: str | Path = DEFAULT_BOARD_STATE) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {"version": BOARD_VERSION, "boards": {}}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {"version": BOARD_VERSION, "boards": {}}
    if not isinstance(data, dict):
        return {"version": BOARD_VERSION, "boards": {}}
    data.setdefault("version", BOARD_VERSION)
    data.setdefault("boards", {})
    return data


def save_board_state(state: Dict[str, Any], path: str | Path = DEFAULT_BOARD_STATE) -> Path:
    p = Path(path)
    p.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def get_or_create_board(state: Dict[str, Any], club: str, identity_style: str = "ATTACKING") -> BoardProfile:
    boards = state.setdefault("boards", {})
    raw = boards.get(club)
    if isinstance(raw, dict):
        board = BoardProfile.from_dict(raw)
        # Keep club/style stable.
        board.club = club
        if identity_style:
            board.identity_style = identity_style
        return board
    board = default_board_for(club, identity_style)
    boards[club] = board.to_dict()
    return board


def extract_match_signals(match_json: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    """Extract observable board signals from a plofa_output match JSON.

    Returns {club: {xg_for,xg_against,shots_for,shots_against,sot_for,sot_against,goals_for,goals_against,...}}.
    Includes coarse "read the game" signals a board/manager would notice.
    """
    m = (match_json or {}).get("match") or {}
    home = str(m.get("home_team") or "")
    away = str(m.get("away_team") or "")
    out = {
        home: {"xg_for": float(m.get("home_xg") or 0.0), "xg_against": float(m.get("away_xg") or 0.0),
               "shots_for": 0.0, "shots_against": 0.0, "sot_for": 0.0, "sot_against": 0.0,
               "goals_for": 0.0, "goals_against": 0.0, "late_goals_for": 0.0, "late_goals_against": 0.0,
               "red_cards": 0.0, "goals_conceded_after_lead": 0.0},
        away: {"xg_for": float(m.get("away_xg") or 0.0), "xg_against": float(m.get("home_xg") or 0.0),
               "shots_for": 0.0, "shots_against": 0.0, "sot_for": 0.0, "sot_against": 0.0,
               "goals_for": 0.0, "goals_against": 0.0, "late_goals_for": 0.0, "late_goals_against": 0.0,
               "red_cards": 0.0, "goals_conceded_after_lead": 0.0},
    }
    # goals from score string fallback
    score = str(m.get("score") or "")
    for sep in ["–", "-", ":"]:
        if sep in score:
            parts = score.split(sep)
            if len(parts) == 2:
                try:
                    out[home]["goals_for"] = out[away]["goals_against"] = float(parts[0].strip())
                    out[away]["goals_for"] = out[home]["goals_against"] = float(parts[1].strip())
                except Exception:
                    pass
            break
    score_home = 0
    score_away = 0
    for e in (match_json or {}).get("timeline") or []:
        t = e.get("type")
        team = str(e.get("team") or "")
        if team not in out:
            continue
        minute = int(e.get("minute") or 0)
        opp = away if team == home else home
        if t == "SHOT_ON_TARGET":
            out[team]["shots_for"] += 1; out[team]["sot_for"] += 1
            out[opp]["shots_against"] += 1; out[opp]["sot_against"] += 1
        elif t in ("SHOT_OFF_TARGET", "SHOT_BLOCKED"):
            out[team]["shots_for"] += 1
            out[opp]["shots_against"] += 1
        elif t == "GOAL":
            out[team]["shots_for"] += 1; out[team]["sot_for"] += 1
            out[opp]["shots_against"] += 1; out[opp]["sot_against"] += 1
            # lead-blown read (from game state before goal)
            if team == home:
                if score_home < score_away:
                    pass
                if score_away > score_home:
                    out[away]["goals_conceded_after_lead"] += 1
                score_home += 1
                if minute >= 75:
                    out[home]["late_goals_for"] += 1
                    out[away]["late_goals_against"] += 1
            elif team == away:
                if score_home > score_away:
                    out[home]["goals_conceded_after_lead"] += 1
                score_away += 1
                if minute >= 75:
                    out[away]["late_goals_for"] += 1
                    out[home]["late_goals_against"] += 1
        elif t in ("RED_CARD", "SECOND_YELLOW"):
            out[team]["red_cards"] += 1
    return out


def board_news_from_evaluation(before: Optional[BoardProfile], after: BoardProfile, evaluation: BoardEvaluation) -> List[Dict[str, Any]]:
    """Generate board-room news items from an evaluation (deterministic)."""
    news: List[Dict[str, Any]] = []
    prev = (before.last_recommendation if before else "BACK")
    rec = evaluation.recommendation
    base = {
        "matchday": int((after.history[-1]["matchday"]) if after.history else 0),
        "club": after.club,
        "manager": evaluation.manager,
        "recommendation": rec,
        "confidence": evaluation.confidence,
        "pressure": evaluation.pressure,
    }
    if rec == "SACK" and prev != "SACK":
        target = (evaluation.hidden_shortlist[0] if evaluation.hidden_shortlist else {})
        news.append({**base, "type": "BOARD_SACK",
            "headline": f"{after.club} board moves to dismiss {evaluation.manager}",
            "body": "Board confidence collapsed after results/performance review. A replacement shortlist is already prepared.",
            "target": target.get("name"),
            "target_source": target.get("source")})
    elif rec == "WARNING" and prev in {"BACK", "MONITOR"}:
        news.append({**base, "type": "BOARD_WARNING",
            "headline": f"{after.club} board issues warning to {evaluation.manager}",
            "body": "The board is unhappy with recent performances and expects a response."})
    elif rec == "MONITOR" and prev == "BACK":
        news.append({**base, "type": "BOARD_MONITOR",
            "headline": f"{after.club} board monitoring {evaluation.manager}",
            "body": "No action yet, but the board has started internal discussions."})
    elif rec == "BACK" and prev in {"WARNING", "SACK", "MONITOR"}:
        news.append({**base, "type": "BOARD_BACKS",
            "headline": f"{after.club} board backs {evaluation.manager}",
            "body": "Recent response eased pressure; the manager keeps board support for now."})
    return news


def performance_signal_from_match_stats(stats: Dict[str, Any], *, is_home: bool) -> float:
    """Coarse "how we played" signal (0..1) from observable match stats.

    This is a bridge until manager_perception is wired into live decisions.
    Uses xG/shot/chance proxies that a board/analyst would realistically see.
    """
    if not stats:
        return 0.5
    us = "home" if is_home else "away"
    them = "away" if is_home else "home"
    def g(key, side=None):
        side = side or us
        v = stats.get(f"{side}_{key}")
        if v is None:
            v = stats.get(key) if side == us else None
        try:
            return float(v)
        except Exception:
            return 0.0
    xg_for = g("xg", us)
    xg_against = g("xg", them)
    shots_for = g("shots", us)
    shots_against = g("shots", them)
    sot_for = g("shots_on_target", us)
    sot_against = g("shots_on_target", them)
    # dominance from xG diff, with small shot support
    xg_diff = xg_for - xg_against
    shot_diff = (shots_for - shots_against) / 20.0
    sot_diff = (sot_for - sot_against) / 10.0
    signal = 0.5 + (0.22 * max(-2.0, min(2.0, xg_diff))) + (0.08 * shot_diff) + (0.10 * sot_diff)
    return _clip(signal)


def _ledger_confidence_for_club(club: str) -> Optional[float]:
    try:
        from manager_ledger import ManagerLedger
        ledger = ManagerLedger().load()
        spell = ledger.current_spell(club)
        if not spell:
            return None
        return float(ledger.confidence(spell["spell_id"]))
    except Exception:
        return None


def update_all_boards(
    *,
    manager_state: Optional[Dict[str, Any]] = None,
    board_state: Optional[Dict[str, Any]] = None,
    matchday: int = 0,
    reveal_shortlist: bool = False,
    performance_signals: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, Any], List[BoardEvaluation]]:
    ms = manager_state or load_manager_state()
    bs = board_state or load_board_state()
    managers = (ms.get("managers") or {}) if isinstance(ms, dict) else {}
    evaluations: List[BoardEvaluation] = []

    for club in sorted(managers.keys()):
        prof = managers.get(club) or {}
        if not isinstance(prof, dict):
            continue
        manager_name = str(prof.get("name") or "Manager")
        style = str(prof.get("tactical_philosophy") or "ATTACKING")
        history = prof.get("result_history") or []
        board = get_or_create_board(bs, club, style)
        _, ev = evaluate_club_board(
            club,
            manager_name=manager_name,
            manager_style=style,
            result_history=history,
            ledger_confidence=_ledger_confidence_for_club(club),
            matchday=matchday,
            performance_signal=(performance_signals or {}).get(club),
            board=board,
            manager_state=ms,
        )
        if performance_signals and club in performance_signals and board.history:
            board.history[-1]["performance_signal"] = round(float(performance_signals[club]), 4)
        bs.setdefault("boards", {})[club] = board.to_dict()
        evaluations.append(ev)

    bs["version"] = BOARD_VERSION
    bs["last_matchday"] = int(matchday)
    return bs, evaluations


def format_board_report(evaluation: BoardEvaluation, board: BoardProfile, *, reveal_shortlist: bool = False) -> str:
    lines = [
        f"Board report — {evaluation.club}",
        f"Manager: {evaluation.manager}",
        f"Confidence: {evaluation.confidence:.2f}  Trust: {evaluation.trust:.2f}  Pressure: {evaluation.pressure:.2f}",
        f"Recommendation: {evaluation.recommendation}",
        "Reasons:",
    ]
    for r in evaluation.reasons:
        lines.append(f" - {r}")
    lines.append("Signals:")
    for k, v in evaluation.signals.items():
        lines.append(f" - {k}: {v:.2f}")
    if reveal_shortlist:
        lines.append("Hidden shortlist:")
        for c in evaluation.hidden_shortlist:
            lines.append(
                f" - {c.get('name')} ({c.get('source')}, {c.get('style')}, fit {c.get('fit')}, score {c.get('board_score')})"
            )
    else:
        lines.append("Hidden shortlist: [private]")
    lines.append(
        "Board profile: "
        f"ambition {board.ambition:.2f}, patience {board.patience:.2f}, "
        f"emotional {board.emotionality:.2f}, meddling {board.meddling:.2f}, identity {board.identity_style}"
    )
    return "\n".join(lines)


def performance_signal_from_extracted(signals: Dict[str, float]) -> float:
    stats = {
        "home_xg": signals.get("xg_for", 0.0),
        "away_xg": signals.get("xg_against", 0.0),
        "home_shots": signals.get("shots_for", 0.0),
        "away_shots": signals.get("shots_against", 0.0),
        "home_shots_on_target": signals.get("sot_for", 0.0),
        "away_shots_on_target": signals.get("sot_against", 0.0),
    }
    base = performance_signal_from_match_stats(stats, is_home=True)
    # Coarse game-read adjustments (observable to touchline/board).
    gf = float(signals.get("goals_for", 0.0))
    ga = float(signals.get("goals_against", 0.0))
    xg_for = float(signals.get("xg_for", 0.0))
    xg_against = float(signals.get("xg_against", 0.0))
    adj = 0.0
    # Played well but lost / got result but outplayed.
    if gf < ga and (xg_for - xg_against) >= 0.45:
        adj += 0.06
    if gf > ga and (xg_against - xg_for) >= 0.60:
        adj -= 0.04
    # Late collapse hurts board confidence (emotional).
    adj -= 0.05 * float(signals.get("late_goals_against", 0.0))
    adj += 0.03 * float(signals.get("late_goals_for", 0.0))
    # Blown lead.
    adj -= 0.05 * float(signals.get("goals_conceded_after_lead", 0.0))
    # Discipline meltdown.
    adj -= 0.04 * float(signals.get("red_cards", 0.0))
    return _clip(base + adj)


def watch_matchday(
    matchday: int,
    *,
    output_root: str | Path = "plofa_output",
    manager_state: Optional[Dict[str, Any]] = None,
    board_state: Optional[Dict[str, Any]] = None,
    auto_decide: bool = False,
) -> Tuple[Dict[str, Any], List[BoardEvaluation], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Scan plofa_output for a matchday, update boards with performance signals, emit news.

    auto_decide records a board decision for every evaluated club (no ledger mutation).
    """
    ms = manager_state or load_manager_state()
    bs = board_state or load_board_state()
    root = Path(output_root)
    perf: Dict[str, float] = {}
    # Find match jsons for this matchday.
    patterns = [f"*_MD{matchday}.json", f"*_MD{matchday:02d}.json", f"*_MD{matchday:03d}.json"]
    files = []
    for pat in patterns:
        files.extend(root.glob(pat))
        files.extend(root.glob(f"*/{pat}"))
    seen = set()
    for fp in sorted(files):
        if fp.name in seen:
            continue
        seen.add(fp.name)
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        m = (data.get("match") or {})
        if int(m.get("matchday") or matchday) != int(matchday):
            continue
        extracted = extract_match_signals(data)
        for club, sig in extracted.items():
            if club:
                perf[club] = performance_signal_from_extracted(sig)

    # Capture before for news.
    before = {club: BoardProfile.from_dict(v) for club, v in (bs.get("boards") or {}).items() if isinstance(v, dict)}
    bs, evs = update_all_boards(manager_state=ms, board_state=bs, matchday=matchday, performance_signals=perf)
    news: List[Dict[str, Any]] = []
    decisions: List[Dict[str, Any]] = []
    for ev in evs:
        after = BoardProfile.from_dict((bs.get("boards") or {}).get(ev.club, {}))
        news.extend(board_news_from_evaluation(before.get(ev.club), after, ev))
        if auto_decide:
            meeting = board_meeting(ev, after)
            decisions.append(record_board_decision(bs, ev, after, meeting, matchday=matchday))
    bs.setdefault("news", [])
    bs["news"] = (bs.get("news") or []) + news
    bs["news"] = bs["news"][-200:]
    return bs, evs, news, decisions


def format_board_status(evaluations: Sequence[BoardEvaluation], *, reveal_shortlist: bool = False) -> str:
    lines = ["Plofa board status"]
    for ev in sorted(evaluations, key=lambda e: ({"SACK":0,"WARNING":1,"MONITOR":2,"BACK":3}.get(e.recommendation,9), -e.pressure, e.club)):
        marker = {"SACK":"!!!","WARNING":"!!","MONITOR":"!","BACK":"ok"}.get(ev.recommendation,"?")
        line = f"[{marker}] {ev.club}: {ev.recommendation} | conf {ev.confidence:.2f} pressure {ev.pressure:.2f} | {ev.manager}"
        if reveal_shortlist and ev.hidden_shortlist:
            top = ev.hidden_shortlist[0]
            line += f" | plan: {top.get('name')} ({top.get('source')})"
        lines.append(line)
    return "\n".join(lines)


def board_meeting(evaluation: BoardEvaluation, board: BoardProfile) -> Dict[str, Any]:
    """Deterministic board-meeting outcome (dry-run, no state mutation)."""
    top = evaluation.hidden_shortlist[0] if evaluation.hidden_shortlist else None
    action = "KEEP"
    message = "Board backs the manager."
    if evaluation.recommendation == "SACK":
        action = "DISMISS_AND_HIRE"
        if top:
            message = f"Board dismisses {evaluation.manager} and prepares approach for {top.get('name')}."
        else:
            message = f"Board dismisses {evaluation.manager} and starts an emergency search."
    elif evaluation.recommendation == "WARNING":
        action = "WARNING"
        message = f"Board warns {evaluation.manager}; shortlist warmed privately."
    elif evaluation.recommendation == "MONITOR":
        action = "MONITOR"
        message = f"Board monitors {evaluation.manager}; no contact yet."
    return {
        "club": evaluation.club,
        "manager": evaluation.manager,
        "recommendation": evaluation.recommendation,
        "action": action,
        "confidence": evaluation.confidence,
        "pressure": evaluation.pressure,
        "message": message,
        "private_target": top,
        "board_profile": {
            "ambition": board.ambition,
            "patience": board.patience,
            "emotionality": board.emotionality,
            "meddling": board.meddling,
            "identity_style": board.identity_style,
        },
    }


def record_board_decision(
    state: Dict[str, Any],
    evaluation: BoardEvaluation,
    board: BoardProfile,
    meeting: Dict[str, Any],
    *,
    matchday: int,
) -> Dict[str, Any]:
    """Record a board decision in board_state (no manager/ledger mutation)."""
    state.setdefault("decisions", [])
    state.setdefault("pending_actions", [])
    record = {
        "matchday": int(matchday),
        "club": evaluation.club,
        "manager": evaluation.manager,
        "recommendation": evaluation.recommendation,
        "action": meeting.get("action"),
        "confidence": evaluation.confidence,
        "pressure": evaluation.pressure,
        "reasons": list(evaluation.reasons),
        "message": meeting.get("message"),
        "target": meeting.get("private_target"),
    }
    # Replace existing decision for same club/matchday.
    state["decisions"] = [
        d for d in state["decisions"]
        if not (d.get("club") == record["club"] and int(d.get("matchday", -1)) == int(matchday))
    ] + [record]
    state["decisions"] = state["decisions"][-500:]

    if record["action"] == "DISMISS_AND_HIRE":
        pending = {
            "status": "PENDING",
            "created_matchday": int(matchday),
            "club": evaluation.club,
            "outgoing_manager": evaluation.manager,
            "target": meeting.get("private_target"),
            "reason": "BOARD_SACK",
            "confidence": evaluation.confidence,
            "pressure": evaluation.pressure,
        }
        state["pending_actions"] = [
            p for p in state["pending_actions"]
            if not (p.get("club") == pending["club"] and p.get("status") == "PENDING")
        ] + [pending]
    return record


def _resolve_replacement_manager(ledger: Any, target: Dict[str, Any], *, season: str, matchday: int) -> Dict[str, Any]:
    """Find/create a ledger manager record for a target. Does not open spells."""
    name = str(target.get("name") or "").strip()
    if not name:
        raise ValueError("replacement target has no name")
    existing = ledger.find_manager(name)
    if existing:
        return existing
    source = str(target.get("source") or "external")
    style = str(target.get("style") or "Balanced")
    nationality = str(target.get("nationality") or "")
    reputation = float(target.get("reputation") or 0.45) * 100.0
    return ledger.add_manager(
        name=name,
        philosophy=style,
        nationality=nationality,
        traits={},
        mind={},
        reputation=reputation,
        season=season,
        matchday=matchday,
        source=("board_external_market" if source == "external" else f"board_{source}"),
    )


def apply_pending_action(
    state: Dict[str, Any],
    *,
    club: str,
    season: str = "2026/27",
    matchday: int,
    apply_ledger: bool = False,
    allow_poach: bool = False,
) -> Dict[str, Any]:
    """Apply one pending board action.

    Dry-run by default. When apply_ledger=True, mutates manager_ledger files only
    (no manager_state.json mutation).
    """
    pending = None
    for p in (state.get("pending_actions") or []):
        if p.get("club") == club and p.get("status") == "PENDING":
            pending = p
            break
    if not pending:
        return {"ok": False, "club": club, "error": "no pending action"}

    target = pending.get("target") or {}
    source = str(target.get("source") or "")
    target_name = str(target.get("name") or "")
    outgoing = str(pending.get("outgoing_manager") or "")

    if source == "internal" and not allow_poach:
        return {
            "ok": False,
            "club": club,
            "status": "BLOCKED_NEEDS_POACH",
            "message": f"Target {target_name} is an internal Plofa manager; poach requires --allow-poach and a replacement plan.",
            "pending": pending,
        }

    plan = {
        "ok": True,
        "club": club,
        "status": "DRY_RUN" if not apply_ledger else "APPLIED",
        "outgoing_manager": outgoing,
        "target": target,
        "season": season,
        "matchday": int(matchday),
        "mutates": "manager_ledger only" if apply_ledger else "none",
    }

    from manager_ledger import ManagerLedger
    ledger = ManagerLedger().load()
    spell = ledger.current_spell(club)
    plan["current_spell_id"] = (spell or {}).get("spell_id")
    plan["current_manager_id"] = (spell or {}).get("manager_id")
    plan["current_manager_name"] = (spell or {}).get("manager_name")

    if source == "internal" and allow_poach:
        # Poaching is explicit but still dangerous; require existing manager and don't auto-fill vacancy.
        target_mgr = ledger.find_manager(target_name)
        if not target_mgr:
            return {"ok": False, "club": club, "error": f"internal target not found in ledger: {target_name}"}
        target_spell = None
        for s in ledger.spells.values():
            if s.get("manager_id") == target_mgr.get("manager_id") and not s.get("end"):
                target_spell = s
                break
        plan["poach_from_club"] = (target_spell or {}).get("club")
        plan["warning"] = "Poach will leave source club without a manager spell; follow-up appointment required."
        replacement = target_mgr
    else:
        # Dry-run should not create manager records.
        replacement = ledger.find_manager(target_name) if target_name else None
        if apply_ledger and target_name and replacement is None:
            replacement = _resolve_replacement_manager(ledger, target, season=season, matchday=matchday)
        plan["replacement_manager_id"] = (replacement or {}).get("manager_id")
        plan["replacement_manager_name"] = target_name

    if not apply_ledger:
        return plan

    # Apply: close current spell, open new spell, mark pending resolved.
    if spell and not spell.get("end"):
        ledger.close_spell(
            spell["spell_id"],
            event_type="SACKED",
            season=season,
            matchday=int(matchday),
            reason="RESULTS",
            board_confidence=pending.get("confidence"),
            replaced_by=(replacement or {}).get("manager_id") if replacement else None,
            source="team_board",
        )
    if replacement is None:
        replacement = _resolve_replacement_manager(ledger, target, season=season, matchday=matchday)

    if source == "internal" and allow_poach:
        # Close target's old spell before opening at new club.
        for s in list(ledger.spells.values()):
            if s.get("manager_id") == replacement.get("manager_id") and not s.get("end"):
                ledger.close_spell(
                    s["spell_id"],
                    event_type="LEFT_BY_MUTUAL_CONSENT",
                    season=season,
                    matchday=int(matchday),
                    reason="AMBITION",
                    board_confidence=None,
                    replaced_by=None,
                    source="team_board_poach",
                )

    new_spell = ledger.open_spell(
        club=club,
        season=season,
        matchday=int(matchday),
        manager_id=(replacement or {}).get("manager_id"),
        origin=("poached" if source == "internal" else "board_hire"),
        contract={"start": season, "end": None, "weekly_wage": None},
        manager_name=(replacement or {}).get("name") or target_name,
    )
    ledger.rebuild_index()
    pending["status"] = "APPLIED"
    pending["applied_matchday"] = int(matchday)
    pending["new_spell_id"] = new_spell.get("spell_id")
    pending["new_manager_id"] = (replacement or {}).get("manager_id")
    plan["new_spell_id"] = new_spell.get("spell_id")
    plan["replacement_manager_id"] = (replacement or {}).get("manager_id")
    plan["replacement_manager_name"] = (replacement or {}).get("name")
    return plan


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Evaluate club boards (deterministic).")
    sub = ap.add_subparsers(dest="cmd")

    rp = sub.add_parser("report", help="Report one club")
    rp.add_argument("club")
    rp.add_argument("--manager", default="")
    rp.add_argument("--style", default="")
    rp.add_argument("--matchday", type=int, default=0)
    rp.add_argument("--reveal-shortlist", action="store_true")

    sp = sub.add_parser("status", help="Status for all clubs (read-only)")
    sp.add_argument("--matchday", type=int, default=0)
    sp.add_argument("--reveal-shortlist", action="store_true")

    up = sub.add_parser("update", help="Update and write board_state.json")
    up.add_argument("--matchday", type=int, default=0)
    up.add_argument("--state", default=str(DEFAULT_BOARD_STATE))
    up.add_argument("--reveal-shortlist", action="store_true")

    wp = sub.add_parser("watch", help="Scan a matchday's results, emit board news (optionally save)")
    wp.add_argument("matchday", type=int)
    wp.add_argument("--state", default=str(DEFAULT_BOARD_STATE))
    wp.add_argument("--output-root", default="plofa_output")
    wp.add_argument("--save", action="store_true")
    wp.add_argument("--decide", action="store_true", help="Also record board decisions (no ledger mutation)")
    wp.add_argument("--reveal-shortlist", action="store_true")

    mp = sub.add_parser("meeting", help="Dry-run board meeting for one club (no state mutation)")
    mp.add_argument("club")
    mp.add_argument("--matchday", type=int, default=0)
    mp.add_argument("--reveal-shortlist", action="store_true")

    dp = sub.add_parser("decide", help="Record a board decision for one club (saves board_state; no manager mutation)")
    dp.add_argument("club")
    dp.add_argument("--matchday", type=int, default=0)
    dp.add_argument("--state", default=str(DEFAULT_BOARD_STATE))
    dp.add_argument("--save", action="store_true")
    dp.add_argument("--reveal-shortlist", action="store_true")

    lp = sub.add_parser("decisions", help="List recorded board decisions / pending actions")
    lp.add_argument("--state", default=str(DEFAULT_BOARD_STATE))
    lp.add_argument("--limit", type=int, default=20)

    apnd = sub.add_parser("apply-pending", help="Apply a pending board action (dry-run by default; ledger only)")
    apnd.add_argument("club")
    apnd.add_argument("--matchday", type=int, required=True)
    apnd.add_argument("--season", default="2026/27")
    apnd.add_argument("--state", default=str(DEFAULT_BOARD_STATE))
    apnd.add_argument("--allow-poach", action="store_true")
    apnd.add_argument("--apply-ledger", action="store_true")

    # Back-compat: `team_board.py <Club> --reveal-shortlist`
    import sys as _sys
    argv = _sys.argv[1:]
    if argv and argv[0] not in {"report", "status", "update", "watch", "meeting", "decide", "decisions", "apply-pending", "-h", "--help"}:
        argv = ["report"] + argv
    args = ap.parse_args(argv)
    cmd = args.cmd or "report"

    ms = load_manager_state()

    if cmd == "watch":
        bs = load_board_state(getattr(args, "state", DEFAULT_BOARD_STATE))
        bs, evs, news, decisions = watch_matchday(
            args.matchday,
            output_root=args.output_root,
            manager_state=ms,
            board_state=bs,
            auto_decide=bool(getattr(args, "decide", False)),
        )
        print(format_board_status(evs, reveal_shortlist=args.reveal_shortlist))
        if news:
            print("News:")
            for n in news:
                print(f"- [{n.get('type')}] {n.get('headline')}")
        else:
            print("News: (no board moves)")
        if decisions:
            acts = [d for d in decisions if d.get("action") != "KEEP"]
            print(f"Decisions: {len(decisions)} recorded ({len(acts)} action items)")
            for d in acts:
                print(f"- [{d.get('action')}] {d.get('club')}: {d.get('message')}")
        if args.save:
            out = save_board_state(bs, getattr(args, "state", DEFAULT_BOARD_STATE))
            print(f"saved: {out}")
    elif cmd == "meeting":
        club = args.club
        mgr = (ms.get("managers") or {}).get(club, {}) if isinstance(ms, dict) else {}
        name = str(mgr.get("name") or "Manager")
        style = str(mgr.get("tactical_philosophy") or "ATTACKING")
        history = mgr.get("result_history") or []
        board = get_or_create_board(load_board_state(), club, style)
        b, ev = evaluate_club_board(
            club,
            manager_name=name,
            manager_style=style,
            result_history=history,
            ledger_confidence=_ledger_confidence_for_club(club),
            matchday=args.matchday,
            board=board,
            manager_state=ms,
        )
        print(format_board_report(ev, b, reveal_shortlist=args.reveal_shortlist))
        meeting = board_meeting(ev, b)
        print("Meeting:")
        print(f" - action: {meeting['action']}")
        print(f" - {meeting['message']}")
        if args.reveal_shortlist and meeting.get("private_target"):
            t = meeting["private_target"]
            print(f" - private target: {t.get('name')} ({t.get('source')}, {t.get('style')}, fit {t.get('fit')}, score {t.get('board_score')})")
    elif cmd == "decide":
        bs = load_board_state(getattr(args, "state", DEFAULT_BOARD_STATE))
        club = args.club
        mgr = (ms.get("managers") or {}).get(club, {}) if isinstance(ms, dict) else {}
        name = str(mgr.get("name") or "Manager")
        style = str(mgr.get("tactical_philosophy") or "ATTACKING")
        history = mgr.get("result_history") or []
        board = get_or_create_board(bs, club, style)
        b, ev = evaluate_club_board(
            club,
            manager_name=name,
            manager_style=style,
            result_history=history,
            ledger_confidence=_ledger_confidence_for_club(club),
            matchday=args.matchday,
            board=board,
            manager_state=ms,
        )
        meeting = board_meeting(ev, b)
        rec = record_board_decision(bs, ev, b, meeting, matchday=args.matchday)
        bs.setdefault("boards", {})[club] = board.to_dict()
        print(format_board_report(ev, b, reveal_shortlist=args.reveal_shortlist))
        print("Decision recorded:")
        print(f" - action: {rec['action']}")
        print(f" - {rec['message']}")
        if rec.get("target") and args.reveal_shortlist:
            t = rec["target"]
            print(f" - private target: {t.get('name')} ({t.get('source')}, {t.get('style')})")
        if args.save:
            out = save_board_state(bs, getattr(args, "state", DEFAULT_BOARD_STATE))
            print(f"saved: {out}")
        else:
            print("not saved (pass --save to persist)")
    elif cmd == "decisions":
        bs = load_board_state(getattr(args, "state", DEFAULT_BOARD_STATE))
        decisions = list(bs.get("decisions") or [])[-int(args.limit):]
        pending = [p for p in (bs.get("pending_actions") or []) if p.get("status") == "PENDING"]
        print("Board decisions:")
        if not decisions:
            print(" - (none)")
        for d in decisions:
            print(f" - MD{d.get('matchday')}: {d.get('club')} -> {d.get('action')} ({d.get('manager')}, conf {float(d.get('confidence',0)):.2f}, pressure {float(d.get('pressure',0)):.2f})")
        print("Pending actions:")
        if not pending:
            print(" - (none)")
        for p in pending:
            t = p.get("target") or {}
            tname = t.get("name") or "(no target)"
            print(f" - {p.get('club')}: {p.get('reason')} outgoing {p.get('outgoing_manager')} -> {tname}")
    elif cmd == "apply-pending":
        bs = load_board_state(getattr(args, "state", DEFAULT_BOARD_STATE))
        result = apply_pending_action(
            bs,
            club=args.club,
            season=args.season,
            matchday=args.matchday,
            apply_ledger=bool(args.apply_ledger),
            allow_poach=bool(args.allow_poach),
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.apply_ledger and result.get("ok") and result.get("status") == "APPLIED":
            out = save_board_state(bs, getattr(args, "state", DEFAULT_BOARD_STATE))
            print(f"saved: {out}")
        elif args.apply_ledger:
            print("not saved (apply failed/blocked)")
        else:
            print("dry-run (pass --apply-ledger to mutate manager_ledger only)")
    elif cmd in {"status", "update"}:
        bs = load_board_state(getattr(args, "state", DEFAULT_BOARD_STATE))
        bs, evs = update_all_boards(manager_state=ms, board_state=bs, matchday=args.matchday, reveal_shortlist=args.reveal_shortlist)
        print(format_board_status(evs, reveal_shortlist=args.reveal_shortlist))
        if cmd == "update":
            out = save_board_state(bs, getattr(args, "state", DEFAULT_BOARD_STATE))
            print(f"saved: {out}")
    else:
        club = args.club
        mgr = (ms.get("managers") or {}).get(club, {}) if isinstance(ms, dict) else {}
        name = args.manager or str(mgr.get("name") or "Manager")
        style = args.style or str(mgr.get("tactical_philosophy") or "ATTACKING")
        history = mgr.get("result_history") or []
        board = get_or_create_board(load_board_state(), club, style)
        b, ev = evaluate_club_board(
            club,
            manager_name=name,
            manager_style=style,
            result_history=history,
            ledger_confidence=_ledger_confidence_for_club(club),
            matchday=args.matchday,
            board=board,
            manager_state=ms,
        )
        print(format_board_report(ev, b, reveal_shortlist=args.reveal_shortlist))
