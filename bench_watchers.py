"""
Bench watchers: substitutes and unavailable players watching the match.

Concept:
- On-pitch players read by acting (perception-action-feedback loop).
- Bench/unavailable players read by WATCHING (eyes + attention + memory + interpretation),
  without touch/duel feedback. This is a different channel: slower, less certain, but real.
- They build a mental picture: tempo, weak side, opponent patterns, GK cues.
- Staff can point patterns out (coach/analyst voice) which boosts what they notice.
- This creates mental readiness and short carryover cues when they enter.

Deterministic, no match-engine mutation except optional readiness hints/carryover metadata.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional
import hashlib
import types


def _clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return float(max(lo, min(hi, x)))


def _stable_u01(text: str) -> float:
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


@dataclass
class WatchNote:
    minute: int
    topic: str
    note: str
    confidence: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BenchWatcher:
    name: str
    team: str
    position: str
    role: str  # SUB / UNAVAILABLE / INJURED / SUSPENDED
    attention: float = 0.5
    memory: float = 0.5
    tactical_iq: float = 0.5
    mental_readiness: float = 0.45
    view_quality: float = 0.75  # bench angle/occlusion; watching is imperfect
    notes: List[WatchNote] = field(default_factory=list)
    patterns_seen: Dict[str, int] = field(default_factory=dict)
    cues: Dict[str, float] = field(default_factory=dict)  # short tactical carryover cues

    def to_dict(self) -> Dict[str, Any]:
        return {
            **{k: v for k, v in asdict(self).items() if k != "notes"},
            "notes": [n.to_dict() for n in self.notes[-12:]],
        }

    def add_note(self, minute: int, topic: str, note: str, confidence: float) -> None:
        self.notes.append(WatchNote(int(minute), topic, note, _clip(confidence)))
        self.notes = self.notes[-12:]
        self.patterns_seen[topic] = int(self.patterns_seen.get(topic, 0)) + 1
        # carryover cue decays naturally; confidence contributes.
        self.cues[topic] = _clip(float(self.cues.get(topic, 0.0)) * 0.85 + confidence * 0.35)


def make_watcher(player: Any, team: str, role: str) -> BenchWatcher:
    name = getattr(player, "name", str(player))
    pos = getattr(player, "position", getattr(getattr(player, "dna", None), "position", ""))
    # derive from DNA when available
    dna = getattr(player, "dna", None)
    tactical = 0.5
    vision = 0.5
    composure = 0.5
    work = 0.5
    if dna is not None:
        tactical = float(getattr(getattr(dna, "mental", None), "decisions", 55) or 55) / 100.0
        vision = float(getattr(getattr(dna, "mental", None), "vision", 55) or 55) / 100.0
        composure = float(getattr(getattr(dna, "mental", None), "composure", 55) or 55) / 100.0
        work = float(getattr(getattr(dna, "physical", None), "work_rate", 55) or 55) / 100.0
    # small deterministic personality variance
    u = _stable_u01(f"watch:{team}:{name}")
    attention = _clip(0.35 + 0.35 * work + 0.2 * tactical + (u - 0.5) * 0.1)
    memory = _clip(0.3 + 0.35 * tactical + 0.2 * composure + (u - 0.5) * 0.08)
    readiness = _clip(0.35 + 0.25 * attention + 0.15 * composure)
    # bench view is not perfect: sideline angle, bodies, distance to far side
    view_quality = _clip(0.62 + 0.18 * vision + 0.10 * attention + (u - 0.5) * 0.05)
    if role in ("UNAVAILABLE", "INJURED", "SUSPENDED"):
        readiness = _clip(readiness - 0.05)  # watching but not preparing to enter
    return BenchWatcher(name=name, team=team, position=str(pos), role=role,
                        attention=attention, memory=memory, tactical_iq=_clip((tactical + vision) / 2),
                        mental_readiness=readiness, view_quality=view_quality)


def _team_events(engine: Any, team: str) -> List[Dict[str, Any]]:
    return [e for e in (getattr(engine.state, "timeline", []) or []) if e.get("team") == team]


def _opp_team(engine: Any, team: str) -> str:
    home = getattr(engine, "home_team", "")
    away = getattr(engine, "away_team", "")
    return away if team == home else home


def _bench_view_quality(engine: Any, watcher: BenchWatcher, events: List[Dict[str, Any]]) -> float:
    # Bench view is imperfect: far-side actions and crowded moments are harder to read.
    q = float(getattr(watcher, "view_quality", 0.75))
    if not events:
        return _clip(q)
    far = 0.0
    for e in events[-12:]:
        y = float(e.get("location_y", 34.0) or 34.0)
        far += abs(y - 0.0) / 68.0
    far = far / max(1, min(12, len(events)))
    pos = (watcher.position or "").upper()
    pos_adj = 0.03 if pos in {"GK", "CB", "CDM", "CM", "CAM"} else 0.0
    return _clip(q - far * 0.12 + pos_adj)


def _apply_staff_pointing(engine: Any, watcher: BenchWatcher, minute: int) -> None:
    # Coach/staff can point out patterns to subs; instruction, not omniscience.
    bench = (getattr(engine, "_touchline_benches", {}) or {}).get(watcher.team)
    if bench is None:
        return
    reports = [r for r in getattr(bench, "reports", [])[-8:] if int(getattr(r, "minute", 0)) >= minute - 10]
    convo = getattr(engine.state, "bench_conversations", None)
    if convo is None:
        convo = []
        try:
            engine.state.bench_conversations = convo
        except Exception:
            convo = []
    for r in reports:
        rec = str(getattr(r, "recommendation", ""))
        role = str(getattr(r, "role", ""))
        conf = _clip(0.30 + float(getattr(r, "confidence", 0.5)) * 0.25 + watcher.tactical_iq * 0.15)
        msg = None
        topic = None
        if rec in {"PROTECT", "RESET"}:
            topic, msg = "staff_defend", f"{role} warns: protect spaces / reset shape."
        elif rec in {"PRESS", "COMMIT"}:
            topic, msg = "staff_press", f"{role} points out press trigger."
        elif rec in {"SUB_NOW", "SUB_SOON"} and watcher.role == "SUB":
            topic, msg = "staff_prepare", f"{role}: be ready, intensity may rise."
            conf = _clip(conf + 0.05)
        if topic and msg:
            watcher.add_note(minute, topic, msg, conf)
            if isinstance(convo, list):
                convo.append({"minute": minute, "team": watcher.team, "to": watcher.name, "role": role, "topic": topic, "msg": msg})
    nb = getattr(bench, "notebook", None)
    if nb is not None:
        for n in getattr(nb, "entries", [])[-2:]:
            if int(getattr(n, "minute", 0)) >= minute - 10:
                msg = f"Coach note: {getattr(n, 'note', '')}"
                watcher.add_note(minute, "coach_note", msg, _clip(0.35 + watcher.memory * 0.2))
                if isinstance(convo, list):
                    convo.append({"minute": minute, "team": watcher.team, "to": watcher.name, "role": "HEAD_COACH", "topic": "coach_note", "msg": msg})
    if isinstance(convo, list) and len(convo) > 120:
        del convo[:-120]


def watch_update(engine: Any, watcher: BenchWatcher, minute: int) -> None:
    # Update a bench watcher from observed match patterns (watching, not playing).
    team = watcher.team
    opp = _opp_team(engine, team)
    recent = [e for e in (getattr(engine.state, "timeline", []) or []) if int(e.get("minute", 0)) >= max(0, minute - 8)]
    opp_recent = [e for e in recent if e.get("team") == opp]
    own_recent = [e for e in recent if e.get("team") == team]

    view = _bench_view_quality(engine, watcher, recent)
    focus = _clip(watcher.attention * (0.75 + 0.25 * watcher.tactical_iq) * (0.75 + 0.35 * view))
    if focus < 0.22:
        return

    left_attacks = sum(1 for e in opp_recent if e.get("type") in ("PASS", "CARRY", "CROSS", "DRIBBLE") and float(e.get("location_y", 34) or 34) < 22)
    right_attacks = sum(1 for e in opp_recent if e.get("type") in ("PASS", "CARRY", "CROSS", "DRIBBLE") and float(e.get("location_y", 34) or 34) > 46)
    shots = [e for e in opp_recent if e.get("type") in ("SHOT_ON_TARGET", "SHOT_OFF_TARGET", "SHOT_BLOCKED", "GOAL")]
    turnovers = [e for e in own_recent if e.get("type") in ("TURNOVER", "PASS_FAILED", "DISPOSSESSED")]
    transition_shots = [e for e in opp_recent if e.get("type") in ("SHOT_ON_TARGET", "GOAL") and int(e.get("minute", 0)) >= minute - 2]

    conf = _clip(0.30 + 0.35 * focus + 0.2 * watcher.memory)
    if left_attacks >= 3 and left_attacks > right_attacks + 1:
        watcher.add_note(minute, "opponent_left", "Opponent loading our left side repeatedly.", conf)
    if right_attacks >= 3 and right_attacks > left_attacks + 1:
        watcher.add_note(minute, "opponent_right", "Opponent loading our right side repeatedly.", conf)
    if len(shots) >= 2:
        watcher.add_note(minute, "shot_pressure", "They are getting shots off; box protection is loose.", conf)
    if len(turnovers) >= 3:
        watcher.add_note(minute, "our_turnovers", "We are rushing passes; first option is risky.", conf)
    if transition_shots:
        watcher.add_note(minute, "transition_risk", "Transitions after our loss are dangerous.", _clip(conf + 0.05))
    if not watcher.notes and minute >= 15:
        watcher.add_note(minute, "tempo", "Game tempo is readable; keep scanning before entry.", conf * 0.8)

    _apply_staff_pointing(engine, watcher, minute)

    # mental readiness grows with useful watching, capped. Watching != playing: smaller gain.
    gain = 0.008 + 0.025 * focus + 0.008 * min(3, len(watcher.notes))
    if watcher.role in ("UNAVAILABLE", "INJURED", "SUSPENDED"):
        gain *= 0.6
    watcher.mental_readiness = _clip(watcher.mental_readiness + gain)


def _iter_unavailable(engine: Any, team: str) -> List[Any]:
    """Best-effort unavailable players sitting out (injured/suspended/left out)."""
    out = []
    squads = getattr(engine, "squads", {}) or {}
    team_sq = squads.get(team, {}) or {}
    # common keys / attrs
    for key in ("unavailable", "injured", "suspended", "out", "absent"):
        vals = team_sq.get(key)
        if isinstance(vals, list):
            out.extend(vals)
        elif isinstance(vals, dict):
            out.extend(vals.get(team, []) or [])
    # state-level unavailable
    st = getattr(engine, "state", None)
    for attr in ("unavailable_players", "injured_players", "suspended_players", "absent_players"):
        vals = getattr(st, attr, None)
        if isinstance(vals, dict):
            out.extend(vals.get(team, []) or [])
        elif isinstance(vals, list):
            out.extend(vals)
    # engine-level availability payload
    avail = getattr(engine, "availability", None)
    if isinstance(avail, dict):
        vals = avail.get(team)
        if isinstance(vals, list):
            out.extend(vals)
    # normalize dict rows into lightweight objects
    norm = []
    for p in out:
        if isinstance(p, dict):
            name = p.get("name") or p.get("player") or p.get("player_name")
            if not name:
                continue
            o = types.SimpleNamespace(name=str(name), position=str(p.get("position", "")))
            status = str(p.get("status") or p.get("reason") or "").lower()
            if p.get("injured") or "injur" in status:
                o.injured = True
            if p.get("suspended") or "suspend" in status or "ban" in status:
                o.suspended = True
            norm.append(o)
        else:
            norm.append(p)
    # dedupe by name
    seen = set(); deduped = []
    for p in norm:
        name = getattr(p, "name", str(p))
        if not name or name in seen:
            continue
        seen.add(name); deduped.append(p)
    return deduped


def collect_bench_watchers(engine: Any) -> Dict[str, List[BenchWatcher]]:
    """Create watchers for bench subs + unavailable players (keep existing state)."""
    out: Dict[str, List[BenchWatcher]] = {}
    existing = getattr(engine, "_bench_watchers", {}) or {}
    config = getattr(engine, "config", None)
    teams = [getattr(config, "home_team", None), getattr(config, "away_team", None)]
    for team in teams:
        if not team:
            continue
        watchers = []
        old = {w.name: w for w in existing.get(team, [])}
        # bench substitutes
        for p in (getattr(engine, "squads", {}).get(team, {}).get("substitutes", []) or []):
            if getattr(p, "_used_as_sub", False):
                continue
            name = getattr(p, "name", str(p))
            watchers.append(old.get(name) or make_watcher(p, team, "SUB"))
        # unavailable players in bench/stands context (watching only)
        for p in _iter_unavailable(engine, team):
            name = getattr(p, "name", str(p))
            if name in {w.name for w in watchers}:
                continue
            role = "UNAVAILABLE"
            if bool(getattr(p, "injured", False)) or bool(getattr(p, "is_injured", False)):
                role = "INJURED"
            if bool(getattr(p, "suspended", False)) or bool(getattr(p, "is_suspended", False)):
                role = "SUSPENDED"
            watchers.append(old.get(name) or make_watcher(p, team, role))
        out[team] = watchers
    engine._bench_watchers = out
    return out


def build_entry_carryover(watcher: BenchWatcher, minute: int) -> Dict[str, Any]:
    """Short carryover (first 5-10 minutes) from watching: cues, not omniscience."""
    top = sorted((watcher.cues or {}).items(), key=lambda kv: -kv[1])[:4]
    cues = {k: round(float(v), 3) for k, v in top if v >= 0.2}
    return {
        "source": "bench_watch",
        "watched_minutes": int(minute),
        "mental_readiness": round(float(watcher.mental_readiness), 3),
        "view_quality": round(float(watcher.view_quality), 3),
        "notes_count": len(watcher.notes),
        "cues": cues,
        "expires_minute": int(minute) + 10,
    }


def carryover_bias(player: Any, minute: int) -> Dict[str, float]:
    """Small decaying decision bias from bench watching (cues only, no omniscience)."""
    c = getattr(player, "_bench_watch_carryover", None)
    if not isinstance(c, dict):
        return {}
    exp = int(c.get("expires_minute", -1))
    if minute > exp:
        return {}
    age = max(0, minute - int(getattr(player, "sub_in_minute", minute) or minute))
    decay = max(0.0, 1.0 - (age / 10.0))
    cues = c.get("cues") or {}
    bias: Dict[str, float] = {}
    # Map watched patterns to small bounded biases.
    if "opponent_left" in cues:
        bias["protect_left"] = round(_clip(float(cues["opponent_left"]) * 0.15 * decay), 4)
    if "opponent_right" in cues:
        bias["protect_right"] = round(_clip(float(cues["opponent_right"]) * 0.15 * decay), 4)
    if "shot_pressure" in cues:
        bias["box_caution"] = round(_clip(float(cues["shot_pressure"]) * 0.12 * decay), 4)
    if "our_turnovers" in cues:
        bias["safer_pass"] = round(_clip(float(cues["our_turnovers"]) * 0.10 * decay), 4)
    if "transition_risk" in cues:
        bias["rest_defence"] = round(_clip(float(cues["transition_risk"]) * 0.12 * decay), 4)
    if "staff_press" in cues:
        bias["press_trigger"] = round(_clip(float(cues["staff_press"]) * 0.08 * decay), 4)
    return {k: v for k, v in bias.items() if v > 0.0}


def carryover_marking_bias(player: Any, minute: int, *, target_y: float) -> float:
    """Small side-bias for marking/positioning decisions."""
    b = carryover_bias(player, minute)
    if not b:
        return 0.0
    adj = 0.0
    if target_y < 22:
        adj += float(b.get("protect_left", 0.0))
    elif target_y > 46:
        adj += float(b.get("protect_right", 0.0))
    adj += 0.5 * float(b.get("box_caution", 0.0))
    return _clip(adj, 0.0, 0.2)


def _apply_carryover_mental_buff(player: Any, minute: int, bias: Dict[str, float]) -> None:
    """Small temporary mental buff from watching; restored on expiry. No omniscience."""
    dna = getattr(player, "dna", None)
    mental = getattr(dna, "mental", None) if dna is not None else None
    if mental is None:
        return
    # save originals once
    if not hasattr(player, "_bench_watch_orig_mental"):
        player._bench_watch_orig_mental = {
            "decisions": float(getattr(mental, "decisions", 50) or 50),
            "anticipation": float(getattr(mental, "anticipation", 50) or 50),
            "positioning": float(getattr(mental, "positioning", 50) or 50),
            "composure": float(getattr(mental, "composure", 50) or 50),
        }
    orig = player._bench_watch_orig_mental
    # bounded, small: watching helps readiness/anticipation, not raw skill
    readiness = 0.0
    carry = getattr(player, "_bench_watch_carryover", None)
    if isinstance(carry, dict):
        readiness = max(0.0, float(carry.get("mental_readiness", 0.45)) - 0.45)
    boost = _clip(readiness * 2.0, 0.0, 0.08)  # max +8% of 5-point scale => +0.4
    # cue-specific tiny nudges
    ant = boost + 0.02 * float(bias.get("rest_defence", 0.0) + bias.get("protect_left", 0.0) + bias.get("protect_right", 0.0))
    pos = boost + 0.02 * float(bias.get("box_caution", 0.0) + bias.get("rest_defence", 0.0))
    dec = boost * 0.5 + 0.02 * float(bias.get("safer_pass", 0.0))
    comp = boost * 0.5
    for attr, base, delta in (("anticipation", orig["anticipation"], ant), ("positioning", orig["positioning"], pos), ("decisions", orig["decisions"], dec), ("composure", orig["composure"], comp)):
        setattr(mental, attr, _clip(base * (1.0 + delta), 1.0, 99.0))


def _restore_carryover_mental_buff(player: Any) -> None:
    dna = getattr(player, "dna", None)
    mental = getattr(dna, "mental", None) if dna is not None else None
    orig = getattr(player, "_bench_watch_orig_mental", None)
    if mental is None or not isinstance(orig, dict):
        return
    for attr in ("decisions", "anticipation", "positioning", "composure"):
        if attr in orig:
            setattr(mental, attr, orig[attr])
    try:
        delattr(player, "_bench_watch_orig_mental")
    except Exception:
        pass


def refresh_active_carryovers(engine: Any, minute: int) -> Dict[str, List[Dict[str, Any]]]:
    """Refresh/expire carryover on active players (watched before entry)."""
    active = {}
    for team, players in (getattr(engine, "active_players", {}) or {}).items():
        rows = []
        for p in players or []:
            carry = getattr(p, "_bench_watch_carryover", None)
            if not isinstance(carry, dict):
                # ensure no stale buff
                if hasattr(p, "_bench_watch_orig_mental"):
                    _restore_carryover_mental_buff(p)
                continue
            b = carryover_bias(p, minute)
            p._bench_watch_active_bias = b
            if not b:
                _restore_carryover_mental_buff(p)
                continue
            _apply_carryover_mental_buff(p, minute, b)
            rows.append({
                "name": getattr(p, "name", ""),
                "expires_minute": carry.get("expires_minute"),
                "bias": b,
            })
        active[team] = rows
    return active


def update_bench_watchers(engine: Any, minute: int) -> Dict[str, Any]:
    watchers = collect_bench_watchers(engine)
    summary = {}
    for team, ws in watchers.items():
        for w in ws:
            watch_update(engine, w, minute)
        ws_sorted = sorted(ws, key=lambda x: -x.mental_readiness)
        ready_subs = [w for w in ws_sorted if w.role == "SUB"]
        summary[team] = {
            "count": len(ws),
            "subs": len([w for w in ws if w.role == "SUB"]),
            "unavailable": len([w for w in ws if w.role != "SUB"]),
            "top_ready": [
                {"name": w.name, "position": w.position, "role": w.role, "readiness": round(w.mental_readiness, 3), "notes": len(w.notes)}
                for w in ws_sorted[:5]
            ],
            "ready_subs": [
                {"name": w.name, "position": w.position, "readiness": round(w.mental_readiness, 3), "cues": list(sorted(w.cues.keys()))[:3]}
                for w in ready_subs[:3]
            ],
        }
    summary["active_carryovers"] = refresh_active_carryovers(engine, minute)
    return summary
