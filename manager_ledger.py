"""Manager ledger - the permanent record of coaches, spells and events.

A coach used to exist only as a slot on a club: ``manager_state.json`` holds
one profile per club and a change of manager overwrites it in place (see
``manager_profile.ManagerPool._ensure_all``, which even renames a tracked
profile to the incoming coach while keeping the old results). This module keeps
the history instead.

Three layers, one direction of flow::

    EVENT (append-only fact) -> SPELL (a job) -> INDEX / CAREER (derived views)
                     \\-> MANAGER (the person: identity + one philosophy)

* ``events.jsonl`` is the source of truth - immutable lines, deduplicated by a
  deterministic key so re-running a matchday can never double-write history.
* ``managers/<id>.json`` and ``spells/<id>.json`` are projections the events
  create or close.
* ``index.json``, board confidence, career totals and the sack race are views:
  delete them and they rebuild.

Usage::

    python manager_ledger.py seed      # seed from manager_state.json (idempotent)
    python manager_ledger.py status    # war room: who manages whom, confidence
    python manager_ledger.py history Play City
    python manager_ledger.py index
    python manager_ledger.py validate

Design record: docs/MANAGER_LEDGER.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

ROOT = Path(__file__).resolve().parent
LEDGER_DIR = ROOT / "manager_ledger"
SCHEMA_VERSION = 1

#: Design traits copied from ManagerProfile into the person record.
TRAIT_FIELDS = (
    "risk_tolerance", "substitution_patience", "style_bias", "rotation_tendency",
    "man_management", "prefer_possession", "face_pressure",
)

#: Evolving mindset copied from manager_brains/live/<Club>/mind.json. The
#: runtime fields (composure_current, stress_accumulator, posture counts) stay
#: in the brain - they are a moment, not an identity.
MIND_FIELDS = (
    "pedagogy", "eq", "empathy", "dogma", "youth_trust",
    "rotation_discipline", "pressure_baseline",
)

EVENT_TYPES = frozenset({
    "APPOINTED", "INTERIM_APPOINTED", "CONFIRMED", "SACKED", "RESIGNED",
    "MUTUAL_CONSENT", "CONTRACT_EXPIRED", "RENEWED", "RETIRED", "TROPHY",
    "AWARD", "MILESTONE",
})

#: Real-world partings, mapped rather than copied. A sacking is a sacking in
#: every league; the *reason* vocabulary is what makes it our story.
REASONS = frozenset({
    "RESULTS", "BOARD_AMBITION", "PLAYER_UNREST", "PHILOSOPHY_CLASH",
    "FINANCIAL", "OPPORTUNITY", "MUTUAL", "USER_RECOLLECTION", "UNKNOWN",
})

#: Changes that happened in the world but predate the record. They are kept
#: here (not invented into people) so seeding can reconstruct the split the
#: results already show. Play City's MD8 flip is the worked example: possession
#: 32.8% -> 64.4%, the largest move in the league (no other club moved > 8.5).
RECOLLECTED_CHANGES = (
    {"club": "Play City", "matchday": 8, "type": "SACKED",
     "reason": "USER_RECOLLECTION", "source": "user_recollection"},
)

UNRECORDED_NAME = "Unrecorded predecessor"


# ── small io helpers ────────────────────────────────────────────────────

def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _load_json(path: Path, default: Any = None) -> Any:
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return default


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, ensure_ascii=False)
    tmp.replace(path)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text or "").lower()).strip("-") or "unknown"


def _score_pair(score: str) -> tuple:
    """'2-1' or '2\u20131' (en dash) -> (2, 1)."""
    nums = re.findall(r"\d+", str(score or ""))
    if len(nums) >= 2:
        return int(nums[0]), int(nums[1])
    return None, None


def _fixtures_from_stats(stats: dict) -> Dict[tuple, dict]:
    """(club, matchday) -> season_stats match entry."""
    fixtures = {}
    for m in stats.get("matches_processed", []):
        md = m.get("matchday")
        for side in ("home", "away"):
            if m.get(side) and md is not None:
                fixtures[(m[side], int(md))] = m
    return fixtures


def _profile_rows(prof: dict, fixtures: Dict[tuple, dict], club: str,
                  season: str) -> List[dict]:
    """ManagerProfile.result_history -> spell match rows, joined to fixtures."""
    rows = []
    for item in prof.get("result_history", []):
        md, pts, xp = (list(item) + [None, None, None])[:3]
        md = int(md)
        fx = fixtures.get((club, md))
        opp = venue = gf = ga = None
        if fx:
            home = fx.get("home") == club
            opp = fx.get("away") if home else fx.get("home")
            venue = "H" if home else "A"
            hg, ag = _score_pair(fx.get("score"))
            if hg is not None:
                gf, ga = (hg, ag) if home else (ag, hg)
        rows.append(dict(season=season, md=md, opp=opp, venue=venue,
                         gf=gf, ga=ga, xg=None, xga=None,
                         pts=pts, xp=xp, posture=None, source="seeded"))
    rows.sort(key=lambda r: r["md"])
    return rows


class ManagerLedger:
    """The manager register. One instance owns one ledger directory."""

    def __init__(self, root: Optional[Path] = None):
        self.root = Path(root) if root else LEDGER_DIR
        self.managers: Dict[str, dict] = {}
        self.spells: Dict[str, dict] = {}
        self.events: List[dict] = []
        self.counters: Dict[str, int] = {"manager": 0, "spell": 0}
        self.load()

    # ── persistence ────────────────────────────────────────────────

    def load(self) -> "ManagerLedger":
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "managers").mkdir(exist_ok=True)
        (self.root / "spells").mkdir(exist_ok=True)
        self.counters = _load_json(self.root / "_counters.json",
                                   {"manager": 0, "spell": 0}) or {"manager": 0, "spell": 0}
        self.managers = {}
        for path in sorted((self.root / "managers").glob("*.json")):
            rec = _load_json(path)
            if rec and rec.get("manager_id"):
                self.managers[rec["manager_id"]] = rec
        self.spells = {}
        for path in sorted((self.root / "spells").glob("*.json")):
            rec = _load_json(path)
            if rec and rec.get("spell_id"):
                self.spells[rec["spell_id"]] = rec
        self.events = []
        events_path = self.root / "events.jsonl"
        if events_path.exists():
            for line in events_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    self.events.append(json.loads(line))
        return self

    def _next_id(self, kind: str, prefix: str) -> str:
        self.counters[kind] = int(self.counters.get(kind, 0)) + 1
        _write_json(self.root / "_counters.json", self.counters)
        return f"{prefix}-{self.counters[kind]:04d}"

    def save_manager(self, manager: dict) -> None:
        self.managers[manager["manager_id"]] = manager
        _write_json(self.root / "managers" / f"{manager['manager_id']}.json", manager)

    def save_spell(self, spell: dict) -> None:
        self.spells[spell["spell_id"]] = spell
        _write_json(self.root / "spells" / f"{spell['spell_id']}.json", spell)

    # ── people ────────────────────────────────────────────────────

    def find_manager(self, name: str) -> Optional[dict]:
        for manager in self.managers.values():
            if manager["name"] == name:
                return manager
        return None

    def add_manager(self, name: str, philosophy: str,
                    nationality: str = "", traits: Optional[dict] = None,
                    mind: Optional[dict] = None, reputation: float = 50.0,
                    season: Optional[str] = None,
                    matchday: Optional[int] = None,
                    source: str = "seeded") -> dict:
        """Create a person, or return the existing one with the same name.

        ``tactical_philosophy`` is fixed here for ever: the digest stored next
        to it makes a later edit fail validate().
        """
        existing = self.find_manager(name)
        if existing:
            return existing
        philosophy = str(philosophy or "Balanced")
        mid = self._next_id("manager", "mgr")
        rec = {
            "schema_version": SCHEMA_VERSION,
            "manager_id": mid,
            "name": name,
            "nationality": nationality or "",
            "tactical_philosophy": philosophy,
            "philosophy_digest": hashlib.sha1(philosophy.encode("utf-8")).hexdigest(),
            "traits": {k: (traits or {}).get(k) for k in TRAIT_FIELDS},
            "mind": {k: (mind or {}).get(k) for k in MIND_FIELDS},
            "reputation": float(reputation),
            "honours": [],
            "spells": [],
            "created": {"season": season, "matchday": matchday, "source": source},
        }
        self.save_manager(rec)
        return rec

    # ── jobs ─────────────────────────────────────────────────────

    def open_spell(self, club: str, season: str, matchday: int,
                   manager_id: Optional[str], origin: str = "seeded",
                   contract: Optional[dict] = None,
                   manager_name: Optional[str] = None) -> dict:
        manager = self.managers.get(manager_id) if manager_id else None
        sid = self._next_id("spell", "spl")
        spell = {
            "schema_version": SCHEMA_VERSION,
            "spell_id": sid,
            "manager_id": manager_id,
            "manager_name": manager_name or (manager["name"] if manager else UNRECORDED_NAME),
            "club": club,
            "season_from": season,
            "matchday_from": int(matchday),
            "season_to": None,
            "matchday_to": None,
            "origin": origin,
            "contract": contract or {"start": None, "end": None, "weekly_wage": None},
            "matches": [],
            "end": None,
        }
        self.save_spell(spell)
        if manager is not None:
            manager["spells"].append(sid)
            self.save_manager(manager)
        return spell

    def record_match(self, spell_id: str, season: str, md: int,
                     opp: Optional[str] = None, venue: Optional[str] = None,
                     gf: Optional[int] = None, ga: Optional[int] = None,
                     xg: Optional[float] = None, xga: Optional[float] = None,
                     pts: Optional[float] = None, xp: Optional[float] = None,
                     posture: Optional[dict] = None,
                     source: str = "seeded") -> dict:
        """Append one match to a spell. Re-recording the same matchday replaces
        the row - a fixture only ever contributes once (the same rule as
        ManagerProfile.record_result)."""
        spell = self.spells[spell_id]
        row = {"season": season, "md": int(md), "opp": opp, "venue": venue,
               "gf": gf, "ga": ga, "xg": xg, "xga": xga,
               "pts": pts, "xp": xp, "posture": posture, "source": source}
        spell["matches"] = [m for m in spell["matches"]
                            if not (m.get("season") == season and int(m.get("md", 0)) == int(md))]
        spell["matches"].append(row)
        spell["matches"].sort(key=lambda m: (str(m.get("season") or ""), int(m.get("md") or 0)))
        self.save_spell(spell)
        return row

    def close_spell(self, spell_id: str, event_type: str = "SACKED",
                    season: Optional[str] = None, matchday: Optional[int] = None,
                    reason: str = "RESULTS",
                    board_confidence: Optional[float] = None,
                    replaced_by: Optional[str] = None,
                    source: str = "season_runner",
                    date: Optional[str] = None) -> Optional[dict]:
        """End a job and write the parting event in one step."""
        spell = self.spells[spell_id]
        if spell.get("end"):
            return None
        if event_type not in EVENT_TYPES:
            raise ValueError(f"unknown event type {event_type!r}")
        if reason not in REASONS:
            raise ValueError(f"unknown reason {reason!r}")
        spell["season_to"] = season
        spell["matchday_to"] = matchday
        spell["end"] = {"type": event_type, "season": season,
                        "matchday": matchday, "reason": reason,
                        "board_confidence": board_confidence,
                        "replaced_by": replaced_by}
        self.save_spell(spell)
        replaced_name = (self.managers.get(replaced_by) or {}).get("name") if replaced_by else None
        return self.append_event(
            event_type, club=spell["club"], season=season, matchday=matchday,
            date=date, manager_id=spell.get("manager_id"),
            manager_name=spell.get("manager_name"), spell_id=spell_id,
            reason=reason, board_confidence=board_confidence,
            replaced_by=replaced_by, replaced_by_name=replaced_name,
            source=source)

    # ── events ───────────────────────────────────────────────────

    def append_event(self, event_type: str, club: str,
                     season: Optional[str] = None,
                     matchday: Optional[int] = None,
                     date: Optional[str] = None,
                     manager_id: Optional[str] = None,
                     manager_name: Optional[str] = None,
                     spell_id: Optional[str] = None,
                     reason: Optional[str] = None,
                     board_confidence: Optional[float] = None,
                     replaced_by: Optional[str] = None,
                     replaced_by_name: Optional[str] = None,
                     source: str = "season_runner",
                     detail: Optional[dict] = None) -> Optional[dict]:
        """Append one immutable event. Returns None if it already exists.

        The id is a digest of the event's identity, so appending the same fact
        twice (a re-run matchday, a re-seed) is a no-op.
        """
        if event_type not in EVENT_TYPES:
            raise ValueError(f"unknown event type {event_type!r}")
        if reason is not None and reason not in REASONS:
            raise ValueError(f"unknown reason {reason!r}")
        key = "|".join(str(x) for x in (season, matchday, club, event_type, manager_id))
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]
        event_id = f"evt-{digest}"
        if any(e.get("event_id") == event_id for e in self.events):
            return None
        event = {
            "event_id": event_id, "type": event_type,
            "season": season, "matchday": matchday, "date": date,
            "club": club, "manager_id": manager_id, "manager_name": manager_name,
            "spell_id": spell_id, "reason": reason,
            "board_confidence": board_confidence,
            "replaced_by": replaced_by, "replaced_by_name": replaced_by_name,
            "source": source, "detail": detail,
        }
        with open(self.root / "events.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
        self.events.append(event)
        return event

    # ── views (never stored as truth) ────────────────────────────

    def confidence(self, spell_id: str) -> float:
        """Long-memory board confidence: 0.60 start, +/- 0.06 per point vs xP.

        The 8-game ``ManagerProfile.sack_risk`` is the short-term view; this
        is the story across the whole spell.
        """
        total = 0.0
        for m in self.spells[spell_id].get("matches", []):
            if m.get("pts") is None or m.get("xp") is None:
                continue
            total += float(m["pts"]) - float(m["xp"])
        return round(min(1.0, max(0.0, 0.60 + 0.06 * total)), 4)

    def career(self, manager_id: str) -> dict:
        manager = self.managers[manager_id]
        out = {"matches": 0, "w": 0, "d": 0, "l": 0, "gf": 0, "ga": 0,
               "pts": 0.0, "xp": 0.0, "spells": len(manager.get("spells", []))}
        for sid in manager.get("spells", []):
            spell = self.spells.get(sid)
            if not spell:
                continue
            for m in spell.get("matches", []):
                out["matches"] += 1
                gf, ga = m.get("gf"), m.get("ga")
                if gf is not None and ga is not None:
                    out["gf"] += gf
                    out["ga"] += ga
                    if gf > ga:
                        out["w"] += 1
                    elif gf == ga:
                        out["d"] += 1
                    else:
                        out["l"] += 1
                elif m.get("pts") is not None:
                    out["w" if m["pts"] == 3 else "d" if m["pts"] == 1 else "l"] += 1
                out["pts"] += float(m.get("pts") or 0)
                out["xp"] += float(m.get("xp") or 0)
        out["gd"] = out["gf"] - out["ga"]
        out["pps"] = round(out["pts"] - out["xp"], 2)
        return out

    def current_spell(self, club: str) -> Optional[dict]:
        open_spells = [s for s in self.spells.values()
                       if s["club"] == club and not s.get("end")]
        return max(open_spells, key=lambda s: (s["matchday_from"], s["spell_id"])) if open_spells else None

    def rebuild_index(self) -> dict:
        index = {"schema_version": SCHEMA_VERSION, "generated": _now(),
                 "managers": {}, "clubs": {}}
        for mid, manager in sorted(self.managers.items()):
            index["managers"][mid] = {
                "name": manager["name"],
                "tactical_philosophy": manager["tactical_philosophy"],
                "reputation": manager.get("reputation"),
                "spells": list(manager.get("spells", [])),
            }
        for club in sorted({s["club"] for s in self.spells.values()}):
            spells = sorted((s for s in self.spells.values() if s["club"] == club),
                            key=lambda s: s["spell_id"])
            current = self.current_spell(club)
            index["clubs"][club] = {
                "current_manager_id": current.get("manager_id") if current else None,
                "current_manager_name": current.get("manager_name") if current else None,
                "current_spell_id": current.get("spell_id") if current else None,
                "history": [s["spell_id"] for s in spells],
            }
        _write_json(self.root / "index.json", index)
        return index

    def validate(self) -> List[str]:
        problems: List[str] = []
        # philosophy is immutable - the digest catches any later edit
        for mid, manager in self.managers.items():
            digest = hashlib.sha1(str(manager.get("tactical_philosophy")).encode("utf-8")).hexdigest()
            if manager.get("philosophy_digest") and digest != manager["philosophy_digest"]:
                problems.append(f"{mid}: tactical_philosophy changed after creation")
            owned = {s["spell_id"] for s in self.spells.values() if s.get("manager_id") == mid}
            listed = set(manager.get("spells", []))
            if owned != listed:
                problems.append(f"{mid}: spells list {sorted(listed)} != spells on disk {sorted(owned)}")
        for sid, spell in self.spells.items():
            mid = spell.get("manager_id")
            if mid is not None and mid not in self.managers:
                problems.append(f"{sid}: unknown manager {mid}")
            seen = set()
            for m in spell.get("matches", []):
                key = (m.get("season"), m.get("md"))
                if key in seen:
                    problems.append(f"{sid}: duplicate match {key}")
                seen.add(key)
        ids = set()
        for event in self.events:
            eid = event.get("event_id")
            if eid in ids:
                problems.append(f"duplicate event {eid}")
            ids.add(eid)
            if event.get("manager_id") is not None and event["manager_id"] not in self.managers:
                problems.append(f"{eid}: unknown manager {event['manager_id']}")
            if event.get("spell_id") is not None and event["spell_id"] not in self.spells:
                problems.append(f"{eid}: unknown spell {event['spell_id']}")
        return problems

    # ── seeding from the live world ─────────────────────────────

    def seed_from_manager_state(self, state_path: Optional[Path] = None,
                                season_stats_path: Optional[Path] = None,
                                season: str = "26/27") -> dict:
        """Seed people and spells from manager_state.json + season_stats.json.

        Idempotent: a club with an open spell is skipped. The remembered Play
        City change splits the seeded rows at MD8 - the predecessor gets a
        spell of his own with ``manager_id: null`` (the world forgot his name)
        instead of his results being merged into his successor.
        """
        state_path = Path(state_path or ROOT / "manager_state.json")
        season_stats_path = Path(season_stats_path or ROOT / "season_stats.json")
        state = _load_json(state_path, {}) or {}
        stats = _load_json(season_stats_path, {}) or {}
        fixtures = _fixtures_from_stats(stats)

        created = {"managers": 0, "spells": 0, "matches": 0, "events": 0}
        for club in sorted((state.get("managers") or {}).keys()):
            if self.current_spell(club):
                continue
            prof = state["managers"][club]
            mind = (_load_json(ROOT / "manager_brains" / "live" / club / "mind.json", {}) or {})
            traits = {k: prof.get(k) for k in TRAIT_FIELDS}
            manager = self.add_manager(
                prof.get("name") or f"{club} Manager",
                prof.get("tactical_philosophy") or "Balanced",
                nationality=prof.get("nationality") or "",
                traits=traits, mind={k: mind.get(k) for k in MIND_FIELDS},
                season=season, matchday=max((int(r[0]) for r in prof.get("result_history", [])), default=None),
                source="seeded")
            if manager["created"].get("source") == "seeded":
                created["managers"] += 1

            rows = _profile_rows(prof, fixtures, club, season)
            if not rows:
                continue

            recollection = next((r for r in RECOLLECTED_CHANGES if r["club"] == club), None)
            cut = int(recollection["matchday"]) if recollection else None
            old_rows = [r for r in rows if cut is not None and r["md"] < cut]
            new_rows = [r for r in rows if cut is None or r["md"] >= cut]

            if old_rows:
                pred = self.open_spell(club, season, old_rows[0]["md"], manager_id=None,
                                       origin="seeded", manager_name=UNRECORDED_NAME)
                created["spells"] += 1
                for row in old_rows:
                    self.record_match(pred["spell_id"], **{k: v for k, v in row.items() if k != "source"})
                created["matches"] += len(old_rows)
                if self.close_spell(pred["spell_id"], "SACKED", season=season, matchday=cut,
                                    reason=recollection["reason"], board_confidence=None,
                                    replaced_by=manager["manager_id"],
                                    source=recollection["source"]):
                    created["events"] += 1

            origin = "appointed" if cut is not None else "seeded"
            spell = self.open_spell(club, season, new_rows[0]["md"],
                                    manager_id=manager["manager_id"], origin=origin)
            created["spells"] += 1
            for row in new_rows:
                self.record_match(spell["spell_id"], **{k: v for k, v in row.items() if k != "source"})
            created["matches"] += len(new_rows)
            if cut is not None:
                if self.append_event("APPOINTED", club=club, season=season, matchday=cut,
                                     manager_id=manager["manager_id"],
                                     manager_name=manager["name"], spell_id=spell["spell_id"],
                                     reason=recollection["reason"],
                                     source=recollection["source"]):
                    created["events"] += 1

        self.rebuild_index()
        return created

    def sync_from_manager_state(self, state_path: Optional[Path] = None,
                                season_stats_path: Optional[Path] = None,
                                season: str = "26/27") -> dict:
        """Advance the ledger to the live world.

        * Seeds any club that has no open spell yet.
        * Appends match rows the ledger does not have (idempotent by
          season+matchday).
        * If a club's coach changed, closes the old spell and opens a new one
          instead of renaming the profile in place - the identity bug this
          ledger exists to fix. The exact change date is unknown (the live
          state only keeps the current man), so the old spell ends at its last
          recorded matchday and the new one starts the matchday after.

        ``ManagerProfile.result_history`` is capped at the last 8 games, so
        the ledger is also the only place older results survive.
        """
        state_path = Path(state_path or ROOT / "manager_state.json")
        season_stats_path = Path(season_stats_path or ROOT / "season_stats.json")
        state = _load_json(state_path, {}) or {}
        stats = _load_json(season_stats_path, {}) or {}
        fixtures = _fixtures_from_stats(stats)

        report = {"changes": [], "rows_added": 0, "managers_added": 0,
                  "spells_opened": 0, "events": 0}
        if any(self.current_spell(club) is None for club in (state.get("managers") or {})):
            seeded = self.seed_from_manager_state(state_path, season_stats_path, season)
            report["managers_added"] += seeded["managers"]
            report["spells_opened"] += seeded["spells"]
            report["rows_added"] += seeded["matches"]
            report["events"] += seeded["events"]

        for club in sorted((state.get("managers") or {}).keys()):
            prof = state["managers"][club]
            name = prof.get("name") or f"{club} Manager"
            spell = self.current_spell(club)
            if spell is None:
                continue
            manager = self.find_manager(name)
            if manager is None:
                manager = self.add_manager(name, prof.get("tactical_philosophy") or "Balanced",
                                           nationality=prof.get("nationality") or "",
                                           traits={k: prof.get(k) for k in TRAIT_FIELDS},
                                           season=season, source="sync")
                report["managers_added"] += 1
            if spell.get("manager_id") != manager["manager_id"]:
                last_md = max((int(m["md"]) for m in spell["matches"]),
                              default=int(spell["matchday_from"]))
                if self.close_spell(spell["spell_id"], "SACKED", season=season,
                                    matchday=last_md, reason="UNKNOWN",
                                    source="inferred_from_state"):
                    report["events"] += 1
                old_name = spell.get("manager_name")
                spell = self.open_spell(club, season, last_md + 1,
                                        manager_id=manager["manager_id"],
                                        origin="appointed")
                report["spells_opened"] += 1
                if self.append_event("APPOINTED", club=club, season=season,
                                     matchday=last_md + 1,
                                     manager_id=manager["manager_id"],
                                     manager_name=manager["name"],
                                     spell_id=spell["spell_id"],
                                     source="inferred_from_state"):
                    report["events"] += 1
                report["changes"].append((club, old_name, manager["name"]))

            recorded = {(m.get("season"), int(m.get("md"))) for m in spell["matches"]}
            for row in _profile_rows(prof, fixtures, club, season):
                if row["md"] < int(spell["matchday_from"]):
                    continue   # belongs to an earlier spell, never re-attribute
                if (row["season"], row["md"]) in recorded:
                    continue
                self.record_match(spell["spell_id"],
                                  **{k: v for k, v in row.items() if k != "source"})
                report["rows_added"] += 1

        self.rebuild_index()
        return report

    # ── reporting ───────────────────────────────────────────────

    def status_lines(self) -> List[str]:
        lines = []
        for club in sorted({s["club"] for s in self.spells.values()}):
            spell = self.current_spell(club)
            if not spell:
                continue
            mid = spell.get("manager_id")
            manager = self.managers.get(mid) if mid else None
            career = self.career(mid) if manager else None
            name = spell.get("manager_name") or "?"
            phil = manager["tactical_philosophy"] if manager else "-"
            rec = (f"{career['w']}-{career['d']}-{career['l']}" if career else "unrecorded")
            lines.append("%-14s %-20s %-12s since MD%-2s  %-6s  conf %.2f  %s" % (
                club, name, phil, spell["matchday_from"], rec,
                self.confidence(spell["spell_id"]), "OPEN"))
        for event in self.events:
            lines.append("EVENT  %s MD%s %-11s %-20s -> %-20s [%s]" % (
                event.get("type"), event.get("matchday"), event.get("club"),
                event.get("manager_name") or "-", event.get("replaced_by_name") or "-",
                event.get("source")))
        return lines


# ── CLI ──────────────────────────────────────────────────────────

def main(argv: Optional[Iterable[str]] = None) -> int:
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="PLOFA manager ledger")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("seed", help="seed from manager_state.json (idempotent)")
    sub.add_parser("sync", help="append new matchdays and record manager changes")
    sub.add_parser("status", help="war room: current managers + events")
    sub.add_parser("index", help="rebuild index.json")
    sub.add_parser("validate", help="check ledger invariants")
    hist = sub.add_parser("history", help="events and spells for a club or manager")
    hist.add_argument("subject")
    args = parser.parse_args(list(argv) if argv is not None else None)

    ledger = ManagerLedger()
    if args.cmd == "seed":
        created = ledger.seed_from_manager_state()
        print("seeded:", created)
        for line in ledger.status_lines():
            print(line)
    elif args.cmd == "sync":
        report = ledger.sync_from_manager_state()
        print("sync:", {k: v for k, v in report.items() if k != "changes"})
        for club, old, new in report["changes"]:
            print(f"CHANGE  {club}: {old} -> {new}")
    elif args.cmd == "status":
        for line in ledger.status_lines():
            print(line)
    elif args.cmd == "index":
        index = ledger.rebuild_index()
        print(f"index rebuilt: {len(index['managers'])} managers, {len(index['clubs'])} clubs")
    elif args.cmd == "validate":
        problems = ledger.validate()
        if problems:
            print("FAIL")
            for p in problems:
                print("  " + p)
            return 1
        print("OK - ledger invariants hold")
    elif args.cmd == "history":
        subject = args.subject
        for spell in sorted((s for s in ledger.spells.values()
                             if s["club"] == subject or s.get("manager_name") == subject),
                            key=lambda s: s["spell_id"]):
            end = spell.get("end") or {}
            print(f"{spell['spell_id']}  {spell['club']:<14} {spell['manager_name']:<20} "
                  f"MD{spell['matchday_from']}-{end.get('matchday') or '...'}  "
                  f"{len(spell['matches'])} matches  conf {ledger.confidence(spell['spell_id']):.2f}"
                  + (f"  ended: {end.get('type')} ({end.get('reason')})" if end else ""))
        for event in ledger.events:
            if event.get("club") == subject or event.get("manager_name") == subject \
                    or event.get("replaced_by_name") == subject:
                print(f"  {event['event_id']}  {event['type']:<12} MD{event.get('matchday')}  "
                      f"{event.get('manager_name') or '-'} -> {event.get('replaced_by_name') or '-'}  "
                      f"[{event.get('source')}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
