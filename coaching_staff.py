"""
Coaching staff / bench system.

Realism model:
- The head coach is in charge, but has limited attention and memory.
- Staff sit on the bench with subs and read the game through their own lens.
- Analysts can use "software" (engine truth/stats) to produce summaries.
- Staff recommendations are advisory; coach decides.
- Coach keeps a notebook (limited capacity, key observations).

This module is deterministic and read-only with respect to match simulation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence
import hashlib


STAFF_ROLES = (
    "HEAD_COACH",
    "ASSISTANT_COACH",
    "TACTICAL_ANALYST",
    "PERFORMANCE_ANALYST",
    "GK_COACH",
    "FITNESS_COACH",
    "PHYSIO",
    "SET_PIECE_COACH",
)


def _clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return float(max(lo, min(hi, x)))


def _stable_u01(text: str) -> float:
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


def _score_diff(engine: Any, team: str) -> int:
    home = getattr(engine, "home_team", "")
    gd = int(engine.state.home_score) - int(engine.state.away_score)
    return gd if team == home else -gd


def _opponent(engine: Any, team: str) -> str:
    home = getattr(engine, "home_team", "")
    away = getattr(engine, "away_team", "")
    return away if team == home else home


def _pct(n: float, d: float) -> float:
    return float(n) / float(d) if d else 0.0


@dataclass
class StaffMember:
    name: str
    role: str
    department: str
    observation: float = 0.5
    tactical: float = 0.5
    medical: float = 0.5
    communication: float = 0.5
    authority: float = 0.5  # influence weight, not command
    personality: str = "balanced"  # calm / aggressive / cautious / pragmatic / emotional
    ambition: float = 0.5
    loyalty: float = 0.5
    voice: float = 0.5
    ego: float = 0.4
    trust_in_head_coach: float = 0.6
    conflict_with_head_coach: float = 0.1
    career_matches: int = 0
    career_promotions: int = 0
    career_warnings: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "StaffMember":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class StaffReport:
    minute: int
    team: str
    role: str
    department: str
    headline: str
    summary: str
    confidence: float
    urgency: float
    recommendation: str
    signals: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class NotebookEntry:
    minute: int
    note: str
    source: str
    importance: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class CoachNotebook:
    """Limited-capacity notebook. Important notes survive longer."""

    def __init__(self, capacity: int = 12):
        self.capacity = max(4, int(capacity))
        self.entries: List[NotebookEntry] = []

    def add(self, minute: int, note: str, source: str, importance: float = 0.5) -> None:
        note = (note or "").strip()
        if not note:
            return
        self.entries.append(NotebookEntry(minute=int(minute), note=note, source=source, importance=_clip(importance)))
        # Keep important/recent notes.
        self.entries.sort(key=lambda e: (e.importance, e.minute), reverse=True)
        self.entries = self.entries[: self.capacity]
        self.entries.sort(key=lambda e: e.minute)

    def to_dict(self) -> Dict[str, Any]:
        return {"capacity": self.capacity, "entries": [e.to_dict() for e in self.entries]}


@dataclass
class StaffBench:
    team: str
    members: List[StaffMember]
    notebook: CoachNotebook = field(default_factory=CoachNotebook)
    reports: List[StaffReport] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "team": self.team,
            "members": [m.to_dict() for m in self.members],
            "notebook": self.notebook.to_dict(),
            "reports": [r.to_dict() for r in self.reports[-60:]],
        }


PERSONALITIES = ("calm", "aggressive", "cautious", "pragmatic", "emotional")


def _personality_for(team: str, role: str) -> str:
    return PERSONALITIES[int(_stable_u01(f"pers:{team}:{role}") * len(PERSONALITIES)) % len(PERSONALITIES)]


def default_staff_for_team(team: str, manager_name: str = "Head Coach") -> StaffBench:
    # Deterministic default bench staff for a team.
    def mk(role: str, dept: str, seed: str, obs=0.55, tac=0.5, med=0.4, com=0.55, auth=0.4) -> StaffMember:
        u = _stable_u01(f"{team}:{role}:{seed}")
        v = _stable_u01(f"{team}:{role}:{seed}:2")
        w = _stable_u01(f"{team}:{role}:{seed}:3")
        personality = _personality_for(team, role)
        return StaffMember(
            name=f"{role.replace('_', ' ').title()} {seed}",
            role=role,
            department=dept,
            observation=_clip(obs + (u - 0.5) * 0.15),
            tactical=_clip(tac + (v - 0.5) * 0.15),
            medical=_clip(med + (u - 0.5) * 0.10),
            communication=_clip(com + (v - 0.5) * 0.10),
            authority=_clip(auth),
            personality=personality,
            ambition=_clip(0.35 + 0.5 * u),
            loyalty=_clip(0.35 + 0.5 * (1.0 - w)),
            voice=_clip(0.35 + 0.5 * v),
            ego=_clip(0.2 + 0.6 * w),
            trust_in_head_coach=_clip(0.55 + 0.25 * (1.0 - w)),
            conflict_with_head_coach=_clip(0.05 + 0.25 * w),
        )

    head = StaffMember(manager_name, "HEAD_COACH", "coaching", 0.62, 0.62, 0.35, 0.68, 1.0,
                       personality=_personality_for(team, "HEAD_COACH"), ambition=0.7, loyalty=0.7, voice=0.8, ego=0.55,
                       trust_in_head_coach=1.0, conflict_with_head_coach=0.0)
    members = [
        head,
        mk("ASSISTANT_COACH", "coaching", "A", obs=0.60, tac=0.60, com=0.65, auth=0.70),
        mk("TACTICAL_ANALYST", "analysis", "A", obs=0.72, tac=0.72, com=0.55, auth=0.55),
        mk("PERFORMANCE_ANALYST", "analysis", "B", obs=0.75, tac=0.62, com=0.52, auth=0.50),
        mk("GK_COACH", "goalkeeping", "A", obs=0.62, tac=0.52, med=0.35, com=0.56, auth=0.45),
        mk("FITNESS_COACH", "health", "A", obs=0.58, tac=0.35, med=0.72, com=0.55, auth=0.50),
        mk("PHYSIO", "health", "A", obs=0.56, tac=0.20, med=0.84, com=0.60, auth=0.55),
        mk("SET_PIECE_COACH", "coaching", "A", obs=0.58, tac=0.66, med=0.25, com=0.52, auth=0.35),
    ]
    return StaffBench(team=team, members=members)


def staff_registry_path(root: str = "coaching_staff") -> str:
    return f"{root}/staff_registry.json"


def load_staff_registry(root: str = "coaching_staff") -> Dict[str, Any]:
    import json, os
    path = staff_registry_path(root)
    if not os.path.exists(path):
        return {"version": 1, "clubs": {}}
    try:
        return json.loads(open(path, encoding="utf-8").read())
    except Exception:
        return {"version": 1, "clubs": {}}


def save_staff_registry(registry: Dict[str, Any], root: str = "coaching_staff") -> str:
    import json, os
    os.makedirs(root, exist_ok=True)
    path = staff_registry_path(root)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(registry, f, ensure_ascii=False, indent=2)
    return path


def get_or_create_staff_bench(team: str, manager_name: str = "Head Coach", root: str = "coaching_staff") -> StaffBench:
    reg = load_staff_registry(root)
    clubs = reg.setdefault("clubs", {})
    row = clubs.get(team)
    if isinstance(row, dict) and isinstance(row.get("members"), list):
        members = [StaffMember.from_dict(m) for m in row.get("members", []) if isinstance(m, dict)]
        bench = StaffBench(team=team, members=members)
        nb = row.get("notebook") or {}
        for e in (nb.get("entries") or []):
            try:
                bench.notebook.add(int(e.get("minute",0)), str(e.get("note","")), str(e.get("source","")), float(e.get("importance",0.5)))
            except Exception:
                pass
        return bench
    bench = default_staff_for_team(team, manager_name=manager_name)
    clubs[team] = bench.to_dict()
    save_staff_registry(reg, root)
    return bench


def persist_staff_bench(bench: StaffBench, root: str = "coaching_staff") -> str:
    reg = load_staff_registry(root)
    clubs = reg.setdefault("clubs", {})
    for m in bench.members:
        m.career_matches += 0  # increment handled by caller per match
    clubs[bench.team] = bench.to_dict()
    return save_staff_registry(reg, root)


# ─────────────────────────────────────────────────────────────
# "Software" / stats snapshots (analysts can use engine truth)
# ─────────────────────────────────────────────────────────────

_SEASON_STATS_CACHE = None
_SEASON_STATE_CACHE = None


def _load_json_cached(path: str, kind: str):
    global _SEASON_STATS_CACHE, _SEASON_STATE_CACHE
    try:
        import json, os
        if not os.path.exists(path):
            return None
        mtime = os.path.getmtime(path)
        cache = _SEASON_STATS_CACHE if kind == 'stats' else _SEASON_STATE_CACHE
        if isinstance(cache, dict) and cache.get('_path') == path and cache.get('_mtime') == mtime:
            return cache.get('data')
        data = json.loads(open(path, encoding='utf-8').read())
        obj = {'_path': path, '_mtime': mtime, 'data': data}
        if kind == 'stats':
            _SEASON_STATS_CACHE = obj
        else:
            _SEASON_STATE_CACHE = obj
        return data
    except Exception:
        return None


def season_context_snapshot(engine: Any, team: str) -> Dict[str, Any]:
    """Read-only season packet (analyst software / scouting). Not omniscient."""
    opp = _opponent(engine, team)
    stats = _load_json_cached('season_stats.json', 'stats') or {}
    state = _load_json_cached('season_state.json', 'state') or {}
    standings = (state.get('standings') or {}) if isinstance(state, dict) else {}
    # standings rank
    table = []
    if isinstance(standings, dict):
        for name, row in standings.items():
            if isinstance(row, dict):
                pts = row.get('points', row.get('pts', 0))
                gd = row.get('goal_difference', row.get('gd', 0))
                gf = row.get('goals_for', row.get('gf', 0))
                table.append((str(name), float(pts or 0), float(gd or 0), float(gf or 0)))
    table.sort(key=lambda x: (-x[1], -x[2], -x[3], x[0]))
    rank = {name: i + 1 for i, (name, *_rest) in enumerate(table)}
    # opponent recent form from fixture ledger
    ledger = (state.get('fixture_ledger') or {}) if isinstance(state, dict) else {}
    opp_form = []
    if isinstance(ledger, dict):
        for _md, matches in ledger.items():
            if not isinstance(matches, list):
                continue
            for m in matches:
                if not isinstance(m, dict):
                    continue
                h, a = m.get('home'), m.get('away')
                hs, as_ = m.get('home_score'), m.get('away_score')
                if hs is None or as_ is None:
                    continue
                if opp == h:
                    opp_form.append('W' if hs > as_ else ('D' if hs == as_ else 'L'))
                elif opp == a:
                    opp_form.append('W' if as_ > hs else ('D' if as_ == hs else 'L'))
    opp_form = opp_form[-5:]
    # team/opponent xg/goals totals from player stats (rough)
    def team_totals(club: str) -> Dict[str, float]:
        txg = tg = ts = 0.0
        players = stats.get('players') or {}
        if isinstance(players, dict):
            for _p, row in players.items():
                info = (row or {}).get('info') or {}
                if str(info.get('club', '')) != club:
                    continue
                totals = (row or {}).get('totals') or {}
                txg += float(totals.get('xg', 0) or 0)
                tg += float(totals.get('goals', 0) or 0)
                ts += float(totals.get('shots', 0) or 0)
        return {'xg': round(txg, 2), 'goals': round(tg, 2), 'shots': round(ts, 2)}
    return {
        'team_rank': rank.get(team),
        'opp_rank': rank.get(opp),
        'opponent': opp,
        'opponent_form_last5': opp_form,
        'team_season_totals': team_totals(team),
        'opponent_season_totals': team_totals(opp),
        'source': 'season_stats.json+season_state.json',
    }


def performance_snapshot(engine: Any, team: str) -> Dict[str, Any]:
    """Analyst software snapshot from engine truth (live)."""
    st = engine.state
    opp = _opponent(engine, team)
    # timeline counts
    shots = sot = goals = conceded = passes = pass_ok = prog_pass = turnovers = tackles = interceptions = 0
    for e in getattr(st, "timeline", []) or []:
        t = e.get("type")
        et = e.get("team")
        if et == team:
            if t == "SHOT_ON_TARGET": shots += 1; sot += 1
            elif t in ("SHOT_OFF_TARGET", "SHOT_BLOCKED"): shots += 1
            elif t == "GOAL": shots += 1; sot += 1; goals += 1
            elif t in ("PASS",): passes += 1; pass_ok += 1
            elif t in ("PASS_FAILED", "TURNOVER"): turnovers += 1
            elif t in ("PROGRESSIVE_PASS",): passes += 1; pass_ok += 1; prog_pass += 1
            elif t in ("TACKLE_WON",): tackles += 1
            elif t in ("INTERCEPTION",): interceptions += 1
        elif et == opp and t == "GOAL":
            conceded += 1
    # xg if available
    home = getattr(engine, "home_team", "")
    is_home = team == home
    xg_for = float(getattr(st, "home_xg", 0.0) if is_home else getattr(st, "away_xg", 0.0))
    xg_against = float(getattr(st, "away_xg", 0.0) if is_home else getattr(st, "home_xg", 0.0))
    poss = float(getattr(st, "possession_seconds", {}).get(team, 0.0))
    poss_opp = float(getattr(st, "possession_seconds", {}).get(opp, 0.0))
    poss_share = _pct(poss, poss + poss_opp)
    pass_acc = _pct(pass_ok, pass_ok + max(0, turnovers)) if (pass_ok + turnovers) else 0.0
    return {
        "minute": int(getattr(st, "current_minute", 0)),
        "score_for": int(st.home_score if is_home else st.away_score),
        "score_against": int(st.away_score if is_home else st.home_score),
        "xg_for": round(xg_for, 3),
        "xg_against": round(xg_against, 3),
        "shots_for": shots,
        "sot_for": sot,
        "goals_for": goals,
        "goals_against": conceded,
        "possession_share": round(poss_share, 3),
        "passes_completed": pass_ok,
        "turnovers": turnovers,
        "pass_accuracy_proxy": round(pass_acc, 3),
        "progressive_passes": prog_pass,
        "tackles_won": tackles,
        "interceptions": interceptions,
    }


def fitness_snapshot(engine: Any, team: str) -> Dict[str, Any]:
    """Fitness/medical snapshot from engine truth."""
    st = engine.state
    players = (getattr(engine, "active_players", {}) or {}).get(team, []) or []
    sub_ctrl = getattr(engine, "sub_controller", None)
    rows = []
    low = tired = injured = 0
    for p in players:
        name = getattr(p, "name", str(p))
        stam = 100.0
        if sub_ctrl is not None and hasattr(sub_ctrl, "stamina"):
            s = sub_ctrl.stamina.get(name)
            if s is not None:
                stam = float(getattr(s, "current_stamina", stam))
                if getattr(s, "is_injured", False):
                    injured += 1
        rows.append({"name": name, "stamina": round(stam, 1)})
        if stam < 35: low += 1
        elif stam < 55: tired += 1
    rows.sort(key=lambda r: r["stamina"])
    return {
        "minute": int(getattr(st, "current_minute", 0)),
        "active_players": len(players),
        "low_stamina_count": low,
        "tired_count": tired,
        "injured_count": injured,
        "lowest_stamina": rows[:3],
    }


def _make_report(member: StaffMember, team: str, minute: int, headline: str, summary: str,
                 recommendation: str, *, confidence: float, urgency: float, signals: Dict[str, Any]) -> StaffReport:
    return StaffReport(
        minute=int(minute), team=team, role=member.role, department=member.department,
        headline=headline, summary=summary,
        confidence=_clip(confidence), urgency=_clip(urgency),
        recommendation=recommendation, signals=signals,
    )


def performance_analyst_report(engine: Any, team: str, member: StaffMember) -> StaffReport:
    snap = performance_snapshot(engine, team)
    season = season_context_snapshot(engine, team)
    gd = snap["score_for"] - snap["score_against"]
    xg_diff = snap["xg_for"] - snap["xg_against"]
    minute = snap["minute"]
    rec = "HOLD"
    urgency = 0.2
    notes = []
    if gd < 0 and xg_diff >= 0.25:
        notes.append("we are creating enough; keep pressure and improve finishing/box entries")
        rec = "PRESS"
        urgency = 0.45
    elif gd < 0 and xg_diff < -0.2:
        notes.append("we are being outplayed; need structural change")
        rec = "RESET" if minute < 70 else "COMMIT"
        urgency = 0.7
    elif gd > 0 and xg_diff < -0.4:
        notes.append("score is ahead of performance; protect box and slow game")
        rec = "PROTECT"
        urgency = 0.55
    elif gd == 0 and xg_diff > 0.35:
        notes.append("game is there for us; raise tempo in final third")
        rec = "PRESS"
        urgency = 0.4
    else:
        notes.append("numbers are stable; no panic")
    # pre-match/season context can influence caution (not always used)
    opp_rank = season.get("opp_rank")
    team_rank = season.get("team_rank")
    if opp_rank and team_rank and opp_rank - team_rank >= 8 and gd >= 0:
        notes.append("opponent lower-ranked this season; manage game/state")
    if season.get("opponent_form_last5") and season["opponent_form_last5"].count("L") >= 3 and gd == 0:
        notes.append("opponent arrives in poor form; be patient")
    headline = f"xG {snap['xg_for']:.2f}-{snap['xg_against']:.2f}, shots {snap['shots_for']}-{snap['shots_against']}"
    signals = {**snap, "season_context": season}
    return _make_report(member, team, minute, headline, "; ".join(notes), rec,
                        confidence=_clip(0.55 + member.observation * 0.3), urgency=urgency, signals=signals)


def tactical_analyst_report(engine: Any, team: str, member: StaffMember) -> StaffReport:
    snap = performance_snapshot(engine, team)
    minute = snap["minute"]
    gd = snap["score_for"] - snap["score_against"]
    poss = snap["possession_share"]
    prog = snap["progressive_passes"]
    rec = "HOLD"
    urgency = 0.2
    notes = []
    if gd < 0 and poss < 0.45:
        notes.append("opponent controls territory; push line up and support second balls")
        rec = "PRESS"; urgency = 0.55
    if gd < 0 and prog == 0 and minute >= 55:
        notes.append("no progression; need more direct runners")
        rec = "COMMIT"; urgency = max(urgency, 0.65)
    if gd > 0 and minute >= 70:
        notes.append("protect lead: compact block, slow restarts")
        rec = "PROTECT"; urgency = max(urgency, 0.45)
    if not notes:
        notes.append("shape acceptable; keep structure")
    return _make_report(member, team, minute, f"Poss {poss*100:.0f}% prog {prog}", "; ".join(notes), rec,
                        confidence=_clip(0.5 + member.tactical * 0.35), urgency=urgency,
                        signals={"possession_share": poss, "progressive_passes": prog, "score_diff": gd})


def sub_recommendations(engine: Any, team: str, limit: int = 3) -> List[Dict[str, Any]]:
    """Who should come off (and why), from bench/medical read."""
    players = (getattr(engine, "active_players", {}) or {}).get(team, []) or []
    sub_ctrl = getattr(engine, "sub_controller", None)
    recs = []
    for p in players:
        name = getattr(p, "name", str(p))
        pos = getattr(p, "position", "")
        stam = 100.0
        injured = False
        if sub_ctrl is not None and hasattr(sub_ctrl, "stamina"):
            s = sub_ctrl.stamina.get(name)
            if s is not None:
                stam = float(getattr(s, "current_stamina", stam))
                injured = bool(getattr(s, "is_injured", False))
        reason = "injury risk" if injured else ("red zone fatigue" if stam < 35 else ("fatigue building" if stam < 55 else ""))
        if reason:
            recs.append({"name": name, "position": pos, "stamina": round(stam, 1), "injured": injured, "reason": reason,
                         "urgency": 0.9 if injured else (0.75 if stam < 35 else 0.45)})
    recs.sort(key=lambda r: (-(1 if r["injured"] else 0), r["stamina"]))
    return recs[:limit]


def fitness_coach_report(engine: Any, team: str, member: StaffMember) -> StaffReport:
    snap = fitness_snapshot(engine, team)
    minute = snap["minute"]
    low = snap["low_stamina_count"]
    tired = snap["tired_count"]
    targets = sub_recommendations(engine, team)
    rec = "HOLD"
    urgency = 0.15
    notes = []
    if low >= 2:
        names = ", ".join([t["name"] for t in targets[:2]]) or "multiple players"
        notes.append(f"{low} players in red zone; recommend subs now ({names})")
        rec = "SUB_NOW"; urgency = 0.8
    elif low == 1 or tired >= 3:
        names = ", ".join([t["name"] for t in targets[:1]])
        notes.append("fatigue building; prepare subs" + (f" ({names})" if names else ""))
        rec = "SUB_SOON"; urgency = 0.5
    else:
        notes.append("fitness levels manageable")
    snap = {**snap, "sub_targets": targets}
    return _make_report(member, team, minute, f"low {low}, tired {tired}", "; ".join(notes), rec,
                        confidence=_clip(0.55 + member.medical * 0.35), urgency=urgency, signals=snap)


def physio_report(engine: Any, team: str, member: StaffMember) -> StaffReport:
    snap = fitness_snapshot(engine, team)
    minute = snap["minute"]
    injured = snap["injured_count"]
    low = snap["low_stamina_count"]
    rec = "HOLD"
    urgency = 0.1
    notes = []
    if injured > 0:
        notes.append("injury risk present; avoid overload and consider protective sub")
        rec = "SUB_SOON"; urgency = 0.7
    elif low >= 1 and minute >= 70:
        notes.append("soft-tissue risk rising with fatigue")
        rec = "SUB_SOON"; urgency = 0.45
    else:
        notes.append("no acute medical red flag")
    return _make_report(member, team, minute, f"injured {injured}, low {low}", "; ".join(notes), rec,
                        confidence=_clip(0.55 + member.medical * 0.35), urgency=urgency, signals=snap)


def gk_coach_report(engine: Any, team: str, member: StaffMember) -> StaffReport:
    snap = performance_snapshot(engine, team)
    minute = snap["minute"]
    xga = snap["xg_against"]
    sot_against = snap.get("shots_for", 0)  # not exact; use timeline proxy below
    # quick proxy from timeline
    opp = _opponent(engine, team)
    shots_against = 0
    goals_against = 0
    for e in getattr(engine.state, "timeline", []) or []:
        if e.get("team") == opp and e.get("type") in ("SHOT_ON_TARGET", "SHOT_OFF_TARGET", "SHOT_BLOCKED", "GOAL"):
            shots_against += 1
        if e.get("team") == opp and e.get("type") == "GOAL":
            goals_against += 1
    rec = "HOLD"
    urgency = 0.2
    notes = []
    if xga >= 1.2 or shots_against >= 10:
        notes.append("box protection weak; keeper exposed too often")
        rec = "PROTECT"; urgency = 0.6
    elif goals_against > 0 and xga < 0.4:
        notes.append("conceded from low-xG situation; focus/concentration")
        rec = "RESET"; urgency = 0.45
    else:
        notes.append("goalkeeping picture stable")
    return _make_report(member, team, minute, f"xGA {xga:.2f}, shots against {shots_against}", "; ".join(notes), rec,
                        confidence=_clip(0.5 + member.observation * 0.3), urgency=urgency,
                        signals={"xg_against": xga, "shots_against": shots_against, "goals_against": goals_against})


def assistant_coach_report(engine: Any, team: str, member: StaffMember, reports: Sequence[StaffReport]) -> StaffReport:
    minute = int(getattr(engine.state, "current_minute", 0))
    if not reports:
        return _make_report(member, team, minute, "No staff reports", "No data yet", "HOLD",
                            confidence=0.3, urgency=0.1, signals={})
    # weighted consensus
    scores: Dict[str, float] = {}
    urg = 0.0
    for r in reports:
        scores[r.recommendation] = scores.get(r.recommendation, 0.0) + (0.5 + r.urgency) * (0.5 + r.confidence)
        urg = max(urg, r.urgency)
    rec = max(scores.items(), key=lambda kv: kv[1])[0]
    top = sorted(scores.items(), key=lambda kv: -kv[1])[:3]
    summary = " | ".join([r.headline for r in reports[:3]])
    return _make_report(member, team, minute, f"Bench consensus: {rec}", summary, rec,
                        confidence=_clip(0.5 + member.communication * 0.3), urgency=urg,
                        signals={"consensus": top})

def set_piece_report(engine: Any, team: str, member: StaffMember) -> StaffReport:
    # Simple proxy: corners/free-kick chances from timeline.
    minute = int(getattr(engine.state, "current_minute", 0))
    corners = 0
    fk = 0
    for e in getattr(engine.state, "timeline", []) or []:
        if e.get("team") != team:
            continue
        t = e.get("type")
        if t in ("CORNER_WON", "CORNER"):
            corners += 1
        if t in ("FOUL_WON", "FREE_KICK_WON"):
            fk += 1
    rec = "HOLD"
    urgency = 0.2
    notes = []
    if corners + fk >= 4:
        notes.append("dead-ball volume is good; target first contact")
        rec = "PRESS"
        urgency = 0.35
    else:
        notes.append("limited set-piece volume")
    return _make_report(member, team, minute, f"Corners {corners}, FK {fk}", "; ".join(notes), rec,
                        confidence=_clip(0.45 + member.tactical * 0.25), urgency=urgency,
                        signals={"corners": corners, "free_kicks_won": fk})


def collect_bench_reports(engine: Any, team: str, bench: StaffBench) -> List[StaffReport]:
    reports: List[StaffReport] = []
    for m in bench.members:
        if m.role == "PERFORMANCE_ANALYST":
            reports.append(performance_analyst_report(engine, team, m))
        elif m.role == "TACTICAL_ANALYST":
            reports.append(tactical_analyst_report(engine, team, m))
        elif m.role == "FITNESS_COACH":
            reports.append(fitness_coach_report(engine, team, m))
        elif m.role == "PHYSIO":
            reports.append(physio_report(engine, team, m))
        elif m.role == "GK_COACH":
            reports.append(gk_coach_report(engine, team, m))
        elif m.role == "SET_PIECE_COACH":
            reports.append(set_piece_report(engine, team, m))
    # Assistant after others.
    assistant = next((m for m in bench.members if m.role == "ASSISTANT_COACH"), None)
    if assistant is not None:
        reports.append(assistant_coach_report(engine, team, assistant, reports))
    return reports


def coach_decision_from_reports(engine: Any, team: str, bench: StaffBench, reports: Sequence[StaffReport]) -> Dict[str, Any]:
    """Head coach is in charge: listens, filters, decides."""
    minute = int(getattr(engine.state, "current_minute", 0))
    coach = next((m for m in bench.members if m.role == "HEAD_COACH"), None)
    coach_authority = 1.0 if coach is None else _clip(coach.authority, 0.5, 1.0)

    # Score recommendations by urgency/confidence and coach preference to stay in control.
    scores: Dict[str, float] = {"HOLD": 0.15, "PRESS": 0.0, "PROTECT": 0.0, "COMMIT": 0.0, "RESET": 0.0, "SUB_NOW": 0.0, "SUB_SOON": 0.0}
    reasons: List[str] = []
    voices: List[Dict[str, Any]] = []
    for r in reports:
        if r.role == "HEAD_COACH":
            continue
        member = next((m for m in bench.members if m.role == r.role), None)
        trust = float(getattr(member, "trust_in_head_coach", 0.6)) if member else 0.6
        voice = float(getattr(member, "voice", 0.5)) if member else 0.5
        w = (0.35 + r.confidence * 0.35 + r.urgency * 0.35 + voice * 0.15) * (0.75 + trust * 0.35)
        # Coach gives more weight to staff they trust by department.
        if r.department == "analysis":
            data_trust = _clip(0.35 + 0.35 * (coach.tactical if coach else 0.5) + 0.20 * (1.0 - (coach.ego if coach else 0.5)))
            # Some coaches ignore stats sometimes (pragmatic/emotional can drift).
            if str(getattr(coach, "personality", "balanced")) in {"emotional", "aggressive"}:
                data_trust *= 0.85
            w *= 1.0 + (0.1 * (coach.tactical if coach else 0.5))
            w *= data_trust
        if r.department == "health":
            w *= 1.0 + (0.15 * (coach.medical if coach else 0.35))
        # Personality colors the push.
        pers = str(getattr(member, "personality", "balanced")) if member else "balanced"
        if pers == "aggressive" and r.recommendation in {"PRESS", "COMMIT"}:
            w *= 1.10
        if pers == "cautious" and r.recommendation in {"PROTECT", "SUB_SOON", "RESET"}:
            w *= 1.10
        if pers == "emotional":
            w *= 1.0 + (r.urgency - 0.5) * 0.1
        scores[r.recommendation] = scores.get(r.recommendation, 0.0) + w
        voices.append({"role": r.role, "name": getattr(member, "name", r.role), "personality": pers,
                       "recommendation": r.recommendation, "urgency": round(r.urgency, 3),
                       "confidence": round(r.confidence, 3), "message": r.summary})
        if r.urgency >= 0.55:
            reasons.append(f"{r.role}: {r.headline}")

    decision = max(scores.items(), key=lambda kv: kv[1])[0]
    # Coach authority: avoid panic sub/change on weak signal.
    max_urg = max([r.urgency for r in reports], default=0.0)
    if max_urg < 0.35 and decision in {"COMMIT", "SUB_NOW"}:
        decision = "HOLD"
    if decision in {"SUB_NOW", "SUB_SOON"}:
        tactical = "HOLD"
        sub_urgency = 0.85 if decision == "SUB_NOW" else 0.55
    else:
        tactical = decision
        sub_urgency = 0.25

    # Conflict/voice over time: staff who were overruled lose a bit of trust, aligned gain a bit.
    for v in voices:
        member = next((m for m in bench.members if m.role == v["role"]), None)
        if member is None:
            continue
        aligned = (v["recommendation"] == decision) or (v["recommendation"] in {"SUB_NOW","SUB_SOON"} and decision in {"SUB_NOW","SUB_SOON"})
        if aligned:
            member.trust_in_head_coach = _clip(member.trust_in_head_coach + 0.01)
            member.conflict_with_head_coach = _clip(member.conflict_with_head_coach - 0.01)
        elif v["urgency"] >= 0.6:
            member.trust_in_head_coach = _clip(member.trust_in_head_coach - 0.015)
            member.conflict_with_head_coach = _clip(member.conflict_with_head_coach + 0.02)
    dissent = [v for v in voices if v["recommendation"] != decision and v["urgency"] >= 0.45]

    # Notebook: coach writes down only key points.
    for r in sorted(reports, key=lambda x: (x.urgency, x.confidence), reverse=True)[:2]:
        if r.urgency >= 0.45:
            bench.notebook.add(minute, f"{r.role}: {r.recommendation} - {r.headline}", source=r.role, importance=r.urgency)
    if dissent:
        d = dissent[0]
        bench.notebook.add(minute, f"Dissent: {d['role']} wanted {d['recommendation']}", source=d['role'], importance=0.4)

    # Sub targets from fitness/physio.
    sub_targets = []
    for r in reports:
        if r.role in {"FITNESS_COACH", "PHYSIO"}:
            for t in (r.signals.get("sub_targets") or r.signals.get("lowest_stamina") or []):
                if isinstance(t, dict) and t.get("name"):
                    sub_targets.append(t)
    # dedupe keep order
    seen = set(); deduped = []
    for t in sub_targets:
        if t["name"] in seen: continue
        seen.add(t["name"]); deduped.append(t)

    return {
        "minute": minute,
        "team": team,
        "coach": (coach.name if coach else "Head Coach"),
        "decision": decision,
        "tactical_posture": tactical,
        "sub_urgency": sub_urgency,
        "reasons": reasons[:4],
        "scores": {k: round(v, 3) for k, v in sorted(scores.items(), key=lambda kv: -kv[1]) if v > 0},
        "voices": voices,
        "dissent": dissent[:3],
        "sub_targets": deduped[:3],
    }


def bench_update(engine: Any, team: str, bench: StaffBench) -> Dict[str, Any]:
    """Collect staff reports and produce a coach decision (read-only to engine)."""
    reports = collect_bench_reports(engine, team, bench)
    bench.reports.extend(reports)
    bench.reports = bench.reports[-120:]
    decision = coach_decision_from_reports(engine, team, bench, reports)
    return {"reports": [r.to_dict() for r in reports], "decision": decision, "notebook": bench.notebook.to_dict()}


def live_player_table(engine: Any, team: str) -> List[Dict[str, Any]]:
    # Analyst software view: per-player live stats/fatigue for the bench tablet.
    st = engine.state
    sub_ctrl = getattr(engine, "sub_controller", None)
    rows = []
    counts: Dict[str, Dict[str, int]] = {}
    for e in getattr(st, "timeline", []) or []:
        if e.get("team") != team:
            continue
        p = e.get("player")
        if not p:
            continue
        c = counts.setdefault(p, {"goals":0,"shots":0,"passes":0,"turnovers":0,"tackles":0,"interceptions":0})
        t = e.get("type")
        if t == "GOAL": c["goals"] += 1; c["shots"] += 1
        elif t in ("SHOT_ON_TARGET","SHOT_OFF_TARGET","SHOT_BLOCKED"): c["shots"] += 1
        elif t in ("PASS","PROGRESSIVE_PASS"): c["passes"] += 1
        elif t in ("PASS_FAILED","TURNOVER","DISPOSSESSED"): c["turnovers"] += 1
        elif t == "TACKLE_WON": c["tackles"] += 1
        elif t == "INTERCEPTION": c["interceptions"] += 1
    for p in (getattr(engine, "active_players", {}) or {}).get(team, []) or []:
        name = getattr(p, "name", str(p))
        stam = 100.0
        injured = False
        if sub_ctrl is not None and hasattr(sub_ctrl, "stamina"):
            ss = sub_ctrl.stamina.get(name)
            if ss is not None:
                stam = float(getattr(ss, "current_stamina", stam))
                injured = bool(getattr(ss, "is_injured", False))
        c = counts.get(name, {})
        rows.append({
            "name": name,
            "position": getattr(p, "position", ""),
            "stamina": round(stam, 1),
            "injured": injured,
            "goals": c.get("goals", 0),
            "shots": c.get("shots", 0),
            "passes": c.get("passes", 0),
            "turnovers": c.get("turnovers", 0),
            "tackles": c.get("tackles", 0),
            "interceptions": c.get("interceptions", 0),
        })
    rows.sort(key=lambda r: (r["stamina"], -(r["shots"]+r["tackles"]+r["interceptions"])))
    return rows


def event_feed(engine: Any, team: str) -> Dict[str, Any]:
    # Richer software feed: zones, shot locations, pressing outcomes.
    st = engine.state
    opp = _opponent(engine, team)
    zones = {"def_third":0,"mid_third":0,"att_third":0,"box_entries":0}
    shots = []
    presses = {"won":0,"lost":0}
    for e in getattr(st, "timeline", []) or []:
        t = e.get("type")
        et = e.get("team")
        x = float(e.get("location_x", e.get("x", 52.5)) or 52.5)
        if et == team:
            if t in ("PASS","PROGRESSIVE_PASS","CARRY","SHOT_ON_TARGET","SHOT_OFF_TARGET","SHOT_BLOCKED","GOAL"):
                if x < 35: zones["def_third"] += 1
                elif x < 70: zones["mid_third"] += 1
                else: zones["att_third"] += 1
            if t in ("SHOT_ON_TARGET","SHOT_OFF_TARGET","SHOT_BLOCKED","GOAL"):
                shots.append({"minute": e.get("minute"), "player": e.get("player"), "type": t, "x": x, "y": e.get("location_y", e.get("y"))})
            if t in ("TACKLE_WON","INTERCEPTION"): presses["won"] += 1
            if t in ("TACKLE_LOST","FOUL_COMMITTED"): presses["lost"] += 1
    return {"zones": zones, "shots": shots[-20:], "pressing": presses}


def format_bench_dashboard(engine: Any, team: str, bench: StaffBench, decision: Optional[Dict[str, Any]] = None) -> str:
    snap = performance_snapshot(engine, team)
    fit = fitness_snapshot(engine, team)
    lines = []
    lines.append(f"=== BENCH DASHBOARD | {team} | min {snap['minute']} ===")
    lines.append(f"Score {snap['score_for']}-{snap['score_against']} | xG {snap['xg_for']:.2f}-{snap['xg_against']:.2f} | shots {snap['shots_for']} (SOT {snap['sot_for']}) | poss {snap['possession_share']*100:.0f}%")
    lines.append(f"Passes {snap['passes_completed']} | turnovers {snap['turnovers']} | prog passes {snap['progressive_passes']} | tackles {snap['tackles_won']} | interceptions {snap['interceptions']}")
    lines.append("Staff reads:")
    for r in bench.reports[-6:]:
        lines.append(f" - [{r.role}] {r.headline} -> {r.recommendation} (urg {r.urgency:.2f})")
    if decision:
        lines.append(f"Coach decision: {decision.get('decision')} | tactical {decision.get('tactical_posture')} | sub urgency {decision.get('sub_urgency'):.2f}")
        for reason in (decision.get('reasons') or [])[:3]:
            lines.append(f"   * {reason}")
    lines.append("Fitness watch:")
    for p in fit.get("lowest_stamina", [])[:5]:
        lines.append(f" - {p['name']}: {p['stamina']:.1f}%")
    lines.append("Notebook:")
    for n in bench.notebook.entries[-5:]:
        lines.append(f" - [{n.minute}'] ({n.source}) {n.note}")
    return "\n".join(lines)


def save_staff_state(bench: StaffBench, path: str) -> None:
    import json, os
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(bench.to_dict(), f, ensure_ascii=False, indent=2)


__all__ = [
    "StaffMember", "StaffReport", "CoachNotebook", "StaffBench",
    "default_staff_for_team", "performance_snapshot", "fitness_snapshot",
    "sub_recommendations", "collect_bench_reports", "coach_decision_from_reports", "bench_update",
    "live_player_table", "event_feed", "format_bench_dashboard", "save_staff_state",
]
