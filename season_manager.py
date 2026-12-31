"""
PLOFA 26/27 — SEASON MANAGER
================================
season_manager.py

Closes the two biggest structural gaps from the analyst feedback:

    "League Management: ❌ 10% — Table, fixtures, standings, automatic
     accumulation"
    "AI Management: ❌ 0% — Squad selection, tactical decisions, transfers"

and directly answers the "Fixtures Problem" quoted in the feedback doc:
    "I already have fixtures and dates and times, so run the code at the
     exact time it was predestined to end, then accumulate the stats
     myself... This is a reasonable approach for now, but you're right to
     want automation."

What this module gives you that manual matchday-by-matchday running
didn't:
    1. A real fixture list + league table that updates itself.
    2. A SeasonState JSON file that persists player form, fatigue,
       injuries, cards, chemistry and season-minutes BETWEEN matchdays —
       so run_match.py stops being the only source of truth and
       CHECK_AVAILABILITY stops being a manual toggle.
    3. A lightweight AI squad selector: given availability + form +
       overall rating, pick the strongest available XI automatically
       (used for squads you haven't hand-written a lineup for, or as a
       sanity check against your own selections).
    4. A rotation policy: flags players who are being overplayed
       (season_minutes vs. games remaining) so fatigue-driven squad
       rotation isn't purely manual either.

This module is deliberately independent of run_match.py's structure —
you keep writing your weekly lineups exactly as you do now. This just
gives you a second mode: `run_matchday()` / `run_full_season()`, which
drives run_match.py's underlying engine off a fixture list instead of
you re-running the script by hand every week.
"""

from __future__ import annotations
import os
import json
import random
import copy
from dataclasses import dataclass, field, asdict
from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple, Any

from player_dna import PlayerProfile, SquadBuilder
from match_engine import (
    MatchEngine, MatchConfig, TeamProfile, TeamStyle, PlayingStyle, Intensity,
)
from squad_manager import SubstitutionController, AvailabilityChecker, AvailabilityStatus
from exporter import PLOFAExporter
from referee_pool import RefereeManager


#: Continuous learning (per-player habit layer).  ON by default since
#: 2026-12-19; PLOFA_PLAYER_LEARNING=0 disarms.  The seam itself also checks
#: the variable, so this only avoids the bookkeeping.
PLAYER_LEARNING = os.environ.get("PLOFA_PLAYER_LEARNING", "1") != "0"


# ─────────────────────────────────────────────
# FIXTURES
# ─────────────────────────────────────────────

@dataclass
class Fixture:
    matchday: int
    home_team: str
    away_team: str
    match_date: date
    venue: str = "TBC"
    played: bool = False
    home_goals: int = 0
    away_goals: int = 0
    is_derby: bool = False

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["match_date"] = self.match_date.isoformat()
        return d

    @classmethod
    def from_dict(cls, d: Dict) -> "Fixture":
        d = dict(d)
        d["match_date"] = date.fromisoformat(d["match_date"])
        return cls(**d)


class FixtureList:
    """A season's full fixture list. Supports round-robin auto-generation
    or hand-authored fixtures (what most people already have, per the
    feedback doc — this just gives that list a home to live in)."""

    def __init__(self, fixtures: Optional[List[Fixture]] = None):
        self.fixtures: List[Fixture] = fixtures or []

    @classmethod
    def round_robin(cls, teams: List[str], start_date: date,
                     days_between: int = 7, double_round: bool = True) -> "FixtureList":
        """Classic circle-method round robin — home/away balanced."""
        teams = list(teams)
        if len(teams) % 2 == 1:
            teams.append("BYE")
        n = len(teams)
        rounds = []
        fixed = teams[0]
        rest = teams[1:]
        for r in range(n - 1):
            pairs = list(zip([fixed] + rest[:n // 2 - 1], reversed(rest[n // 2 - 1:])))
            rounds.append(pairs)
            rest = [rest[-1]] + rest[:-1]

        fixtures = []
        md = 1
        current_date = start_date
        for rnd in rounds:
            for home, away in rnd:
                if "BYE" in (home, away):
                    continue
                fixtures.append(Fixture(matchday=md, home_team=home, away_team=away,
                                         match_date=current_date))
            md += 1
            current_date += timedelta(days=days_between)

        if double_round:
            second_leg_start_md = md
            for i, rnd in enumerate(rounds):
                for home, away in rnd:
                    if "BYE" in (home, away):
                        continue
                    fixtures.append(Fixture(matchday=second_leg_start_md + i,
                                             home_team=away, away_team=home,
                                             match_date=current_date))
                current_date += timedelta(days=days_between)

        return cls(fixtures)

    def matchday(self, md: int) -> List[Fixture]:
        return [f for f in self.fixtures if f.matchday == md]

    def unplayed(self) -> List[Fixture]:
        return [f for f in self.fixtures if not f.played]

    def next_matchday(self) -> Optional[int]:
        unplayed = self.unplayed()
        return min((f.matchday for f in unplayed), default=None)

    def mark_played(self, home_team: str, away_team: str, matchday: int,
                     home_goals: int, away_goals: int):
        for f in self.fixtures:
            if (f.matchday == matchday and f.home_team == home_team
                    and f.away_team == away_team):
                f.played = True
                f.home_goals = home_goals
                f.away_goals = away_goals
                return

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump([fx.to_dict() for fx in self.fixtures], f, indent=2)

    @classmethod
    def load(cls, path: str) -> "FixtureList":
        with open(path, encoding="utf-8-sig") as f:
            data = json.load(f)
        return cls([Fixture.from_dict(d) for d in data])


# ─────────────────────────────────────────────
# LEAGUE TABLE
# ─────────────────────────────────────────────

@dataclass
class TeamRecord:
    team: str
    played: int = 0
    won: int = 0
    drawn: int = 0
    lost: int = 0
    goals_for: int = 0
    goals_against: int = 0
    points: int = 0
    form: List[str] = field(default_factory=list)   # last 5: "W"/"D"/"L"

    @property
    def goal_diff(self) -> int:
        return self.goals_for - self.goals_against


class LeagueTable:
    def __init__(self, teams: List[str]):
        self.records: Dict[str, TeamRecord] = {t: TeamRecord(team=t) for t in teams}

    def add_result(self, home: str, away: str, hg: int, ag: int):
        h, a = self.records[home], self.records[away]
        h.played += 1; a.played += 1
        h.goals_for += hg; h.goals_against += ag
        a.goals_for += ag; a.goals_against += hg
        if hg > ag:
            h.won += 1; h.points += 3; a.lost += 1
            h.form.append("W"); a.form.append("L")
        elif hg < ag:
            a.won += 1; a.points += 3; h.lost += 1
            a.form.append("W"); h.form.append("L")
        else:
            h.drawn += 1; a.drawn += 1; h.points += 1; a.points += 1
            h.form.append("D"); a.form.append("D")
        h.form = h.form[-5:]
        a.form = a.form[-5:]

    def standings(self) -> List[TeamRecord]:
        return sorted(
            self.records.values(),
            key=lambda r: (r.points, r.goal_diff, r.goals_for),
            reverse=True,
        )

    def print_table(self):
        print(f"\n  {'#':<3}{'Team':<22}{'P':>3}{'W':>3}{'D':>3}{'L':>3}{'GF':>4}{'GA':>4}{'GD':>5}{'Pts':>5}  Form")
        print("  " + "─" * 65)
        for i, r in enumerate(self.standings(), 1):
            print(f"  {i:<3}{r.team:<22}{r.played:>3}{r.won:>3}{r.drawn:>3}{r.lost:>3}"
                  f"{r.goals_for:>4}{r.goals_against:>4}{r.goal_diff:>+5}{r.points:>5}   "
                  f"{''.join(r.form)}")

    def export_csv(self, path: str):
        import pandas as pd
        rows = []
        for i, r in enumerate(self.standings(), 1):
            rows.append({
                "Pos": i, "Team": r.team, "P": r.played, "W": r.won, "D": r.drawn,
                "L": r.lost, "GF": r.goals_for, "GA": r.goals_against,
                "GD": r.goal_diff, "Pts": r.points, "Form": "".join(r.form),
            })
        pd.DataFrame(rows).to_csv(path, index=False)


# ─────────────────────────────────────────────
# Realistic recovery days by injury type (based on medical data)
# Each range is (min_days, max_days) — actual value is randomized
# within the range for realistic variation.
# ─────────────────────────────────────────────

INJURY_RECOVERY_DAYS: Dict[str, Tuple[int, int]] = {
    "knock":         (1, 3),
    "cramp":         (0, 1),
    "muscular":      (7, 21),
    "hamstring":     (14, 28),
    "calf":          (10, 21),
    "groin":         (7, 21),
    "ankle_sprain":  (7, 42),
    "knee_sprain":   (14, 56),
    "acl":           (180, 365),
    "fracture":      (30, 90),
    "concussion":    (7, 14),
    "shoulder":      (14, 42),
    "hip":           (7, 28),
    "thigh":         (10, 28),
    "back":          (7, 28),
    "none":          (0, 0),
}

DEFAULT_RECOVERY_RANGE = (7, 21)


# ─────────────────────────────────────────────
# PERSISTED SEASON STATE
# The piece that actually closes the "manual accumulation" gap: player
# form/fatigue/injuries/cards/chemistry now live in a file that every
# matchday reads and updates, instead of resetting to defaults each time
# run_match.py starts a fresh Python process.
# ─────────────────────────────────────────────

class SeasonState:
    """
    JSON-backed persistence for everything that should carry over between
    matchdays: per-player form/fatigue/injury/cards, per-team chemistry,
    and season-cumulative minutes for rotation/fatigue-management decisions.
    """

    def __init__(self, season: str, path: str = "season_state.json"):
        self.season = season
        self.path = path
        self.players: Dict[str, Dict[str, Any]] = {}   # name -> state dict
        self.chemistry: Dict[str, Dict[str, Any]] = {}  # team -> chemistry dict
        # League standings mutated by record_team_result -> feeds attendance
        # performance modifier (see exporter.MatchFinancials).
        # {team: {"w":, "d":, "l":, "gf":, "ga":, "pts":, "form": [W/D/L...]}}
        self.standings: Dict[str, Dict[str, Any]] = {}
        # Cognition store: player name -> minds.to_state() (memory weights,
        # temperament, perception config).  The TOLAND mind layer carries
        # across matchdays so a player's scars accumulate over the season.
        self.cognition: Dict[str, Dict[str, Any]] = {}
        # Learning store: player name -> player_learning.PlayerLearner state
        # (theta, eta trait, baseline).  The habit layer carries across
        # matchdays and seasons: what a player learned in one match is on the
        # pitch in the next one, and survives a transfer.
        self.learning: Dict[str, Dict[str, Any]] = {}
        # Club philosophy overrides (Checkpoint 30): club -> override dict
        # {"archetype": str, "magnitude": float, "adherence": float}.
        # The archetype library is the default; THIS file lets a specific
        # club deviate from its archetype -- the owners' vision, the DNA of
        # the badge.  Stored per season so a takeover can change it.
        self.philosophies: Dict[str, Dict[str, Any]] = {}
        # Fixture ledger: keyed by f"{matchday}|{home}|{away}", stores a deep
        # copy of the pre-match player states (both full rosters) + standings
        # rows for the two teams, so that IF the same fixture is ever re-run
        # the previous recording can be unwound BEFORE the new result is
        # applied. A fixture may only ever contribute ONE matchday to the
        # ledger — replay replaces, never appends.
        self.fixture_ledger: Dict[str, Dict[str, Any]] = {}
        self.load()

    def load(self):
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, encoding="utf-8-sig") as f:
                data = json.load(f)
            self.players = data.get("players", {})
            self.chemistry = data.get("chemistry", {})
            self.standings = data.get("standings", {})
            self.cognition = data.get("cognition", {})
            self.learning = data.get("learning", {})
            self.philosophies = data.get("philosophies", {})
            self.fixture_ledger = data.get("fixture_ledger", {})
        except (json.JSONDecodeError, OSError) as e:
            # Corrupt/truncated state file (e.g. from a crash before the
            # atomic-save fix). Back it up so nothing is silently lost, then
            # start fresh instead of crashing the whole match run.
            import shutil
            backup = f"{self.path}.corrupt-{int(__import__('time').time())}"
            try:
                shutil.copy2(self.path, backup)
            except OSError:
                pass
            print(f"  ⚠️  Season state file unreadable ({e}). "
                  f"Backed up to {backup}; starting fresh.")
            self.players = {}
            self.chemistry = {}
            self.standings = {}
            self.cognition = {}
            self.learning = {}
            self.philosophies = {}
            self.fixture_ledger = {}

    def save(self):
        """Atomically persist season state.

        Writes to a temp file in the same directory then renames over the
        real path, so a crash mid-write can never leave season_state.json
        truncated or corrupt (the old in-place 'w' mode could and did).
        """
        data = {"season": self.season, "players": self.players,
                "chemistry": self.chemistry, "standings": self.standings,
                "cognition": self.cognition, "philosophies": self.philosophies,
                "learning": self.learning,
                "fixture_ledger": self.fixture_ledger}
        tmp_path = f"{self.path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        # os.replace is atomic on both Windows and POSIX.
        os.replace(tmp_path, self.path)

    # ── League standings (feeds attendance performance modifier) ──
    def _team_row(self, team: str) -> Dict[str, Any]:
        row = self.standings.setdefault(
            team,
            {"w": 0, "d": 0, "l": 0, "gf": 0, "ga": 0, "pts": 0, "form": []},
        )
        return row

    # ── Fixture ledger — idempotent by (matchday, home, away) ──
    def begin_fixture(self, matchday: int, home: str, away: str,
                      player_names: List[str]) -> bool:
        """Call BEFORE recording a fixture's result.

        If the exact fixture (matchday, home, away) was ALREADY recorded, its
        previous player-state + standings contribution is unwound first so the
        incoming result REPLACES it (see `restore_fixture`). A fresh
        pre-match snapshot is then captured keyed to the fixture.

        Returns True when this was a re-run (previous recording undone).
        """
        key = f"{matchday}|{home}|{away}"
        replayed = key in self.fixture_ledger
        if replayed:
            self.restore_fixture(matchday, home, away)
        # Snapshot CURRENT (pre-match) player state so a future replay can
        # restore exactly this baseline before re-applying a new result.
        self.fixture_ledger[key] = {
            "players": {
                name: copy.deepcopy(self.players.get(name))
                for name in player_names
            },
            "standings": {
                team: copy.deepcopy(self.standings.get(team))
                for team in (home, away)
            },
        }
        return replayed

    def restore_fixture(self, matchday: int, home: str, away: str) -> bool:
        """Unwind a previously-recorded fixture: put player states and the
        two teams' standings rows back to the pre-match snapshot, then drop
        the snapshot so a fresh one is captured on the next recording.

        Returns True if a snapshot existed and was restored."""
        key = f"{matchday}|{home}|{away}"
        snap = self.fixture_ledger.get(key)
        if not snap:
            return False
        for name, state in snap.get("players", {}).items():
            if state is None:
                self.players.pop(name, None)
            else:
                self.players[name] = copy.deepcopy(state)
        for team, row in snap.get("standings", {}).items():
            if row is None:
                self.standings.pop(team, None)
            else:
                self.standings[team] = copy.deepcopy(row)
        self.fixture_ledger.pop(key, None)
        return True

    def fixture_was_played(self, matchday: int, home: str, away: str) -> bool:
        """True if this exact fixture contributed to the ledger already."""
        return f"{matchday}|{home}|{away}" in self.fixture_ledger

    def record_team_result(self, home: str, away: str, hg: int, ag: int):
        """Record a played fixture into the league standings."""
        for team, gf, ga in ((home, hg, ag), (away, ag, hg)):
            row = self._team_row(team)
            row["gf"] += gf
            row["ga"] += ga
        h, a = self._team_row(home), self._team_row(away)
        if hg > ag:
            h["w"] += 1; h["pts"] += 3; h["form"].append("W")
            a["l"] += 1; a["form"].append("L")
        elif hg < ag:
            a["w"] += 1; a["pts"] += 3; a["form"].append("W")
            h["l"] += 1; h["form"].append("L")
        else:
            h["d"] += 1; a["d"] += 1
            h["pts"] += 1; a["pts"] += 1
            h["form"].append("D"); a["form"].append("D")
        h["form"] = h["form"][-5:]
        a["form"] = a["form"][-5:]

    def standings_sorted(self) -> List[Dict[str, Any]]:
        """Teams sorted by points then goal difference then goals for."""
        rows = [
            {
                "team": team,
                **row,
                "played": row["w"] + row["d"] + row["l"],
                "gd": row["gf"] - row["ga"],
            }
            for team, row in self.standings.items()
        ]
        rows.sort(key=lambda r: (r["pts"], r["gd"], r["gf"]), reverse=True)
        return rows

    def position_of(self, team: str) -> Optional[int]:
        """1-based league position for a team (None if no games recorded)."""
        for i, row in enumerate(self.standings_sorted(), 1):
            if row["team"] == team:
                return i
        return None

    def form_of(self, team: str) -> str:
        """Last-5 form string like 'WWDLW' ('' if none)."""
        row = self.standings.get(team)
        return "".join(row["form"][-5:]) if row else ""

    # ── Cognition (TOLAND mind layer persistence) ──
    def get_player_cognition(self, name: str) -> Optional[Dict[str, Any]]:
        """A mind's persisted state (memory weights + temperament), or None."""
        return self.cognition.get(name)

    def set_player_cognition(self, name: str, state: Dict[str, Any]) -> None:
        """Persist a player's mind state after a match."""
        self.cognition[name] = state

    # ── Learning (per-player habit layer persistence) ──
    def get_player_learning(self, name: str) -> Optional[Dict[str, Any]]:
        """A player's persisted habit layer (theta + trait), or None."""
        return self.learning.get(name)

    def set_player_learning(self, name: str, state: Dict[str, Any]) -> None:
        """Persist one player's habit layer after a match."""
        self.learning[str(name)] = state

    def set_player_learners(self, rows: Dict[str, Dict[str, Any]]) -> None:
        """Persist a whole name-keyed learner snapshot (a matchday's cohort).

        Merge semantics: a player who did not play today keeps his record.
        """
        for name, row in rows.items():
            self.learning[str(name)] = row

    def standings_info(self) -> Dict[str, Dict[str, Any]]:
        """Compact {team: {position, points, form}} for the attendance layer."""
        out: Dict[str, Dict[str, Any]] = {}
        for i, row in enumerate(self.standings_sorted(), 1):
            out[row["team"]] = {
                "position": i,
                "points": row["pts"],
                "played": row["played"],
                "form": "".join(row["form"][-5:]),
            }
        return out

    @staticmethod
    def _recovery_days(injury_type: str) -> int:
        """Return random recovery days within the realistic range for this injury type."""
        lo, hi = INJURY_RECOVERY_DAYS.get(injury_type.lower(), DEFAULT_RECOVERY_RANGE)
        return random.randint(lo, hi)

    # ── TEAM CHEMISTRY (persisted per team, evolves across the season) ──

    def get_team_chemistry(self, team: str) -> "SquadChemistry":
        """Load (or lazily create) a team's SquadChemistry from the persisted
        season_state.chemistry store."""
        from squad_chemistry import SquadChemistry
        raw = self.chemistry.get(team)
        if raw is not None:
            return SquadChemistry.from_dict({**raw, "team_name": raw.get("team_name", team)})
        return SquadChemistry(team_name=team)

    def set_team_chemistry(self, team: str, chemistry: "SquadChemistry"):
        """Persist a team's SquadChemistry into the season_state.chemistry store."""
        self.chemistry[team] = chemistry.to_dict()

    # ── PLAYER STATE ──────────────────────────────────────────

    def get_player_state(self, name: str) -> Dict[str, Any]:
        return self.players.get(name, {
            "confidence": 50.0, "fatigue_level": 0.0, "starting_stamina": 100.0,
            "ending_stamina": 100.0, "last_match_date": None,
            "is_injured": False, "injury_type": "none", "matches_remaining_out": 0,
            "yellow_cards_last_6": [], "red_card_ban": 0,
            "season_minutes": 0, "season_matches": 0, "recent_ratings": [6.0] * 5,
            "recent_goals": [0] * 5,
            "injury_history": [],
            "injury_date": None,
            "recovery_days": 0,
            "expected_return_date": None,
        })

    # Date-based stamina recovery: this many % regained per calendar day.
    RECOVERY_PER_DAY = 10.0
    # Assumed gap only when last_match_date or the next match_date is unknown.
    DEFAULT_GAP_DAYS = 6.0

    def project_stamina(
        self, s: Dict[str, Any], match_date: Optional[date] = None
    ) -> Tuple[float, float]:
        """Project (starting_stamina, fatigue_level) for a given match date.

        Date-based, like injury recovery: the player regains
        RECOVERY_PER_DAY per calendar day since their last appearance, so
        a 3-day midweek gap recovers less than a 14-day break. Falls back
        to DEFAULT_GAP_DAYS when either date is unknown, and to the stored
        legacy fields when the player has no raw ending_stamina
        (season states written before date-based recovery existed).
        """
        ending = s.get("ending_stamina")
        if ending is None:
            st = float(s.get("starting_stamina", 100.0))
            return (
                round(st, 1),
                round(float(s.get("fatigue_level", max(0.0, 100.0 - st))), 1),
            )
        ending = float(ending)
        last = s.get("last_match_date")
        if isinstance(last, str) and last:
            try:
                last = date.fromisoformat(last)
            except ValueError:
                last = None
        if match_date is not None and last is not None:
            gap = float(max(0, (match_date - last).days))
        else:
            gap = self.DEFAULT_GAP_DAYS
        fatigue = max(0.0, 100.0 - ending)
        recovered = min(fatigue, gap * self.RECOVERY_PER_DAY)
        return (
            round(min(100.0, ending + recovered), 1),
            round(fatigue - recovered, 1),
        )

    def apply_pre_match(self, dna, name: str, match_date: Optional[date] = None):
        """Called before kickoff: hydrate a fresh PlayerDNA with this
        player's persisted season state instead of factory defaults.
        If match_date is provided, checks if the player has recovered."""
        s = self.get_player_state(name)

        # Auto-clear injury if expected return date has passed
        if match_date and s.get("expected_return_date"):
            ret = s["expected_return_date"]
            if isinstance(ret, str):
                ret = date.fromisoformat(ret)
            if match_date > ret:
                s["is_injured"] = False
                s["injury_type"] = "none"
                s["injury_date"] = None
                s["recovery_days"] = 0
                s["expected_return_date"] = None
                self.players[name] = s

        # Project date-based stamina recovery onto this fixture's date
        st, fat = self.project_stamina(s, match_date)
        s["starting_stamina"] = st
        s["fatigue_level"] = fat
        self.players[name] = s

        dna.form.confidence = s["confidence"]
        dna.form.fatigue_level = fat
        dna.form.recent_ratings = list(s["recent_ratings"])
        dna.form.recent_goals = list(s["recent_goals"])
        dna.form.is_injured = s["is_injured"]
        dna.form.injury_type = s["injury_type"]
        dna.form.matches_remaining_out = s.get("matches_remaining_out", 0)
        dna.season_minutes = s["season_minutes"]
        dna.season_matches = s["season_matches"]
        return st

    def record_post_match(self, name: str, rating: float, goals: int,
                           minutes_played: int, ending_stamina: float,
                           yellow: bool = False, red: bool = False,
                           injured: bool = False, injury_type: str = "none",
                           matches_out: int = 0,
                           match_date: Optional[date] = None,
                           assists: int = 0):
        """
        Records what happened FOR A PLAYER WHO ACTUALLY PLAYED this match:
        form, fatigue, season load, and any NEW card/injury picked up.

        When an injury is recorded with a match_date, it calculates realistic
        recovery days and an expected return date. The player is unavailable
        until current_match_date > expected_return_date (checked in
        is_available()). Every injury is appended to injury_history.

        Deliberately does NOT tick down existing suspensions/injuries —
        see advance_matchday() for why. A suspended player doesn't play,
        so if ban-serving lived here, it would never fire and the ban
        would never end. (Found by tests.py::test_season_state_
        suspension_logic — the yellow-card version of this bug cleared
        itself in the same call that triggered it, silently never
        blocking anyone; the red-card/injury version was subtler: it
        just never ran at all for the suspended player it was supposed
        to apply to.)
        """
        s = self.get_player_state(name)

        s["recent_ratings"] = (s["recent_ratings"] + [rating])[-5:]
        s["recent_goals"] = (s["recent_goals"] + [goals])[-5:]

        # Confidence update — must match PlayerFormState.update_after_match()
        if rating >= 7.5:
            s["confidence"] = min(100, s["confidence"] + 8)
        elif rating >= 7.0:
            s["confidence"] = min(100, s["confidence"] + 4)
        elif rating >= 6.5:
            s["confidence"] = min(100, s["confidence"] + 1)
        elif rating >= 6.0:
            pass  # Neutral
        elif rating >= 5.5:
            s["confidence"] = max(0, s["confidence"] - 4)
        else:
            s["confidence"] = max(0, s["confidence"] - 8)

        # Bonus for goals/assists (matches in-memory logic)
        s["confidence"] = min(100, s["confidence"] + goals * 3 + assists * 1.5)

        # Date-based recovery between matches: persist the raw ending
        # stamina + the calendar day this match happened. The next
        # match's kickoff projects recovery as
        # (match_date - last_match_date) * RECOVERY_PER_DAY — midweek
        # 3-day gaps recover less than a 2-week break. The derived
        # starting_stamina/fatigue_level written here assume a typical
        # week (DEFAULT_GAP_DAYS) until that next date is known.
        s["ending_stamina"] = round(float(ending_stamina), 1)
        s["last_match_date"] = match_date.isoformat() if match_date else None
        proj_stamina, proj_fatigue = self.project_stamina(s, None)
        s["starting_stamina"] = proj_stamina
        s["fatigue_level"] = proj_fatigue

        s["season_minutes"] = s["season_minutes"] + minutes_played
        s["season_matches"] = s["season_matches"] + 1

        # NEW cards picked up THIS match (existing suspensions are ticked
        # down separately in advance_matchday, not here)
        s["yellow_cards_last_6"] = (s["yellow_cards_last_6"] + [1 if yellow else 0])[-6:]
        if red:
            s["red_card_ban"] = 1

        # NEW injury picked up this match — date-based recovery
        if injured:
            recovery_days = self._recovery_days(injury_type)
            s["is_injured"] = True
            s["injury_type"] = injury_type
            s["recovery_days"] = recovery_days
            s["matches_remaining_out"] = matches_out
            if match_date:
                s["injury_date"] = match_date.isoformat()
                ret = match_date + timedelta(days=recovery_days)
                s["expected_return_date"] = ret.isoformat()
                # Append to injury history
                history = s.get("injury_history", [])
                history.append({
                    "date": match_date.isoformat(),
                    "injury_type": injury_type,
                    "recovery_days": recovery_days,
                    "expected_return": ret.isoformat(),
                })
                s["injury_history"] = history

        self.players[name] = s

    def advance_matchday(self, squad_pool_names: List[str], played_names: set,
                          match_date: Optional[date] = None):
        """
        Call ONCE PER MATCHDAY for every player in both squads' full
        rosters (starters + substitutes), regardless of whether they
        actually played — this correctly serves suspensions and
        advances calendar time for injury recovery. A player left out
        because they're suspended is exactly the player this needs to
        run for.

        Injury recovery is now date-based: if match_date is provided,
        any injured player whose expected_return_date has passed is
        automatically cleared to fit.

        `played_names`: names already updated via record_post_match this
        matchday — skipped here to avoid double-processing.
        """
        for name in squad_pool_names:
            if name in played_names:
                continue
            s = self.get_player_state(name)

            if s.get("red_card_ban", 0) > 0:
                s["red_card_ban"] = max(0, s["red_card_ban"] - 1)

            if sum(s.get("yellow_cards_last_6", [])) >= 5:
                s["yellow_cards_last_6"] = []   # ban served this matchday

            # Date-based injury recovery
            if match_date and s.get("expected_return_date"):
                ret = s["expected_return_date"]
                if isinstance(ret, str):
                    ret = date.fromisoformat(ret)
                if match_date > ret:
                    s["is_injured"] = False
                    s["injury_type"] = "none"
                    s["injury_date"] = None
                    s["recovery_days"] = 0
                    s["expected_return_date"] = None

            self.players[name] = s

    def is_available(self, name: str, match_date: Optional[date] = None) -> Tuple[bool, str]:
        s = self.get_player_state(name)
        if s.get("red_card_ban", 0) > 0:
            return False, "suspended (red card)"
        if sum(s.get("yellow_cards_last_6", [])) >= 5:
            return False, "suspended (5 yellows)"
        if s.get("is_injured", False):
            if match_date and s.get("expected_return_date"):
                ret = s["expected_return_date"]
                if isinstance(ret, str):
                    ret = date.fromisoformat(ret)
                if match_date > ret:
                    return True, "fit (recovered)"
            ret_str = s.get("expected_return_date", "unknown")
            return False, (f"injured ({s.get('injury_type','injury')}, "
                          f"recovery until {ret_str})")
        return True, "fit"

    def rotation_flag(self, name: str, games_remaining_in_block: int = 4,
                       minutes_threshold_per_game: float = 75.0,
                       match_date: Optional[date] = None) -> bool:
        """True if a player's season load suggests they should be rested soon."""
        s = self.get_player_state(name)
        if s["season_matches"] == 0:
            return False
        avg = s["season_minutes"] / s["season_matches"]
        _, fatigue = self.project_stamina(s, match_date)
        return avg >= minutes_threshold_per_game and fatigue > 55.0


    # ─────────────────────────────────────────────
    # PRE-MATCH FATIGUE BRIEFING
    # ─────────────────────────────────────────────

    def fatigue_briefing(self, players: List[PlayerProfile],
                         match_date: Optional[date] = None) -> List[str]:
        """
        Build a human-readable pre-match fitness dashboard for a squad so the
        manager can READ their own fatigue before picking a XI:

            Name                Pos   Stamina       Fatigue  Load    Status
            D. Kamara           ST    ██████████    6.0%    847m    ✓ Fresh
            K. Boateng          CM    ██████░░░░   36.0%    912m    ⚠️ Gassed
            R. Mensah           CB    ████░░░░░░   55.0%    968m    🔴 Danger zone

          Tiers mirror the engine's degradation curve: >=90 full, 75-89
          fading, 60-74 gassed, <60 red/injury zone. "Load" is average
          minutes per match this season.
        """
        lines = []
        rows = []
        for p in players:
            s = self.get_player_state(p.name)
            fits, reason = self.is_available(p.name, match_date)
            # Date-based projection to this fixture — not the cached value
            stamina, fatigue = self.project_stamina(s, match_date)
            mins = int(s.get("season_minutes", 0))
            apps = int(s.get("season_matches", 0))
            load = mins / apps if apps else 0.0

            # Show the TRUTH about this player's fatigue: the projected
            # stamina for kickoff. The engine clamps this to a 70% floor
            # in _apply_starting_stamina — that rubber-band hides real
            # exhaustion, so when it kicks in we flag it in the
            # status ("floored") instead of pretending the player is fine.

            if not fits:
                status = "❌ OUT"
            elif stamina >= 90:
                status = "✓ Fresh"
            elif stamina >= 75:
                status = "~ Fading"
            elif stamina >= 60:
                status = "⚠️ Gassed"
            else:
                status = "🔴 Danger zone"

            if fits and stamina < 70:
                status += f" [floored→70%]"

            rows.append({
                "name": p.name, "pos": p.position, "stamina": stamina,
                "fatigue": fatigue, "load": load, "status": status, "out": not fits,
            })

        if rows:
            width = max(len(r["name"]) for r in rows) + 2
            lines.append(f"{'Name':<{width}}{'Pos':<5}Stamina      |  Fatigue  Load   Status")
            lines.append("─" * (width + 48))
            for r in rows:
                name = r["name"] if not r["out"] else f"{r['name']} (out)"
                bar = self._stamina_bar(r["stamina"])
                lines.append(
                    f"{name:<{width}}{r['pos']:<5}{bar}  |  "
                    f"{r['fatigue']:5.1f}%  {r['load']:5.0f}m   {r['status']}"
                )

            # Team-level readout
            fit_rows = [r for r in rows if not r["out"]]
            avg = sum(r["stamina"] for r in fit_rows) / len(fit_rows) if fit_rows else 0.0
            gassed = [r for r in fit_rows if r["stamina"] < 60]
            fading = [r for r in fit_rows if r["stamina"] < 75]
            lines.append("─" * (width + 48))
            lines.append(f"Average starting stamina: {avg:.1f}% "
                         f"{'🟢 fresh' if avg >= 85 else '🟡 workable' if avg >= 70 else '🔴 fatigued'}")
            if gassed:
                names = ", ".join(f"{(r['name'].split()[-1])}" for r in gassed)
                lines.append(f"⚠️  {len(gassed)} player(s) start below 60% — expect a "
                             f"significant performance drop, plan subs ~min 55-65: {names}")
            elif fading:
                names = ", ".join(f"{(r['name'].split()[-1])}" for r in fading)
                lines.append(f"~ {len(fading)} player(s) start below 75% — monitor "
                             f"them, bench has the edge: {names}")

            # Rotation suggestions from season load
            rot = [r["name"] for r in rows
                   if not r["out"] and self.rotation_flag(r["name"], match_date=match_date)]
            if rot:
                lines.append("💡 Rotation candidates (heavy load + fatigue): "
                             + ", ".join(rot))
        else:
            lines.append("  (no players to report)")

        return lines

    @staticmethod
    def _stamina_bar(stamina: float, width: int = 10) -> str:
        blocks = int(round(max(0.0, min(100.0, stamina)) / 100.0 * width))
        bar = "█" * blocks + "░" * (width - blocks)
        if stamina >= 90:
            return f"🟢{bar}"
        if stamina >= 75:
            return f"🟡{bar}"
        if stamina >= 60:
            return f"🟠{bar}"
        return f"🔴{bar}"

    def bench_readiness(self, bench: List[PlayerProfile],
                        match_date: Optional[date] = None) -> str:
        """One-line readout of the bench's fresh legs for rotation calls."""
        if not bench:
            return "  Bench: empty"
        rows = []
        for p in bench:
            stamina, _ = self.project_stamina(
                self.get_player_state(p.name), match_date
            )
            fits, _ = self.is_available(p.name, match_date)
            rows.append((stamina, fits))
        fit = [s for s, isfit in rows if isfit]
        avg = sum(fit) / len(fit) if fit else 0.0
        count = len(fit)
        fresh = sum(1 for s in fit if s >= 90)
        ready = sum(1 for s in fit if 75 <= s < 90)
        tag = "🟢" if avg >= 85 else "🟡" if avg >= 70 else "🔴"
        return (f"  Bench: {count} fit, {fresh} fresh (>=90%), {ready} ready "
                f"(75-89%), avg stamina {avg:.0f}% {tag}")

    def print_fatigue_briefing(self, team: str, players: List[PlayerProfile],
                               bench: Optional[List[PlayerProfile]] = None,
                               match_date: Optional[date] = None) -> None:
        print(f"\n  ⚡ {team} — Pre-Match Fitness Briefing")
        for ln in self.fatigue_briefing(players, match_date):
            print(f"  {ln}")
        if bench is not None:
            print(self.bench_readiness(bench, match_date))


# ─────────────────────────────────────────────
# AI SQUAD SELECTION
# ─────────────────────────────────────────────

class SquadSelector:
    """
    Automatic best-XI picker: availability × form × overall rating.
    Use it to auto-fill a lineup, or as a second opinion against a
    hand-written one from run_match.py.
    """

    FORMATION_442 = ["GK", "LB", "CB", "CB", "RB", "CM", "CM", "LW", "RW", "ST", "ST"]
    FORMATION_433 = ["GK", "LB", "CB", "CB", "RB", "CDM", "CM", "CM", "LW", "RW", "ST"]
    FORMATION_4231 = ["GK", "LB", "CB", "CB", "RB", "CDM", "CM", "CAM", "LW", "RW", "ST"]

    @classmethod
    def pick_best_xi(
        cls,
        all_players: List[PlayerProfile],
        season_state: SeasonState,
        formation: Optional[List[str]] = None,
    ) -> Tuple[List[PlayerProfile], List[str]]:
        """
        Returns (starting_xi, notes). Greedy positional fill: for each slot
        in the formation, pick the best available (fit, not suspended)
        player for that position by a blended score of overall rating,
        current form (confidence), and freshness (inverse fatigue).
        """
        formation = formation or cls.FORMATION_433
        notes: List[str] = []
        pool = list(all_players)
        chosen: List[PlayerProfile] = []
        used_names = set()

        for slot_pos in formation:
            candidates = [p for p in pool if p.position == slot_pos and p.name not in used_names]
            if not candidates:
                # Fall back to adjacent-position candidates so a thin squad
                # still fields 11 rather than crashing the selector
                candidates = [p for p in pool if p.name not in used_names]
            scored = []
            for p in candidates:
                available, reason = season_state.is_available(p.name)
                if not available:
                    notes.append(f"{p.name} unavailable ({reason}) — excluded")
                    continue
                s = season_state.get_player_state(p.name)
                form_score = s["confidence"] / 100.0
                freshness = max(0.3, 1.0 - s["fatigue_level"] / 100.0)
                overall = p.dna.overall_rating / 100.0
                score = overall * 0.55 + form_score * 0.25 + freshness * 0.20
                scored.append((score, p))
            if not scored:
                notes.append(f"No fit candidate for {slot_pos} — squad may be thin")
                continue
            scored.sort(key=lambda t: t[0], reverse=True)
            best = scored[0][1]
            chosen.append(best)
            used_names.add(best.name)

        return chosen, notes

    @classmethod
    def rotation_suggestions(cls, all_players: List[PlayerProfile],
                              season_state: SeasonState) -> List[str]:
        flags = []
        for p in all_players:
            if season_state.rotation_flag(p.name):
                flags.append(f"{p.name} ({p.position}) — heavy season load, consider resting")
        return flags


# ─────────────────────────────────────────────
# MATCHDAY RUNNER
# The direct answer to the "Fixtures Problem" section of the feedback doc.
# ─────────────────────────────────────────────

class LeagueRunner:
    """
    Orchestrates fixtures + league table + season state together.
    Individual matches are still simulated by the exact same MatchEngine
    used in run_match.py — this just removes the manual "run the script,
    copy the score into a spreadsheet" step.
    """

    def __init__(self, teams: List[str], season: str = "26/27",
                 state_path: str = "season_state.json",
                 fixtures_path: str = "fixtures.json",
                 outputs_dir: str = "outputs"):
        self.season = season
        self.teams = teams
        self.table = LeagueTable(teams)
        self.state = SeasonState(season, state_path)
        self.outputs_dir = outputs_dir
        self.fixtures_path = fixtures_path

        if os.path.exists(fixtures_path):
            self.fixtures = FixtureList.load(fixtures_path)
        else:
            self.fixtures = FixtureList()

        # Rebuild table from any already-played fixtures on disk, so the
        # table is always a pure function of the fixture list — no
        # separate "manually accumulated" spreadsheet needed.
        for fx in self.fixtures.fixtures:
            if fx.played:
                self.table.add_result(fx.home_team, fx.away_team, fx.home_goals, fx.away_goals)

    def run_matchday(
        self,
        matchday: int,
        squads: Dict[str, Dict[str, List]],           # team -> {starters, substitutes}
        team_profiles: Dict[str, TeamProfile],
        referee: str = None,
        referee_strictness: float = None,
        home_colors: Dict[str, str] = None,
        away_colors: Dict[str, str] = None,
        full_roster: Dict[str, List[str]] = None,
        training: bool = True,
        cognition: bool = True,
    ) -> List[Dict]:
        """
        Run every fixture scheduled for `matchday`. `squads` must already
        contain a PlayerProfile list per team (built via SquadBuilder, as
        in run_match.py) — this function hydrates season state into each
        player's DNA, simulates, exports, updates the table, and persists
        state, all in one call.

        `full_roster` (optional): {team_name: [all contracted player
        names]}, including anyone left OUT of this week's `squads` due to
        suspension/injury. Without this, a suspended player's ban never
        gets ticked down — record_post_match only fires for players who
        actually played, and a suspended player by definition didn't
        (found by tests.py::test_season_state_suspension_logic). If you
        pass the full club roster here, everyone left out gets their
        suspension/injury countdown advanced by exactly one matchday via
        SeasonState.advance_matchday(), same as real calendar time passing.
        """
        results = []
        fixtures_today = self.fixtures.matchday(matchday)
        if not fixtures_today:
            print(f"  ⚠️  No fixtures found for matchday {matchday}.")
            return results

        # If no referee is forced, auto-assign one per fixture using
        # EPL-style rotation rules (see referee_pool.py).
        ref_mgr = RefereeManager()
        auto_refs = (referee is None)

        # Manager bias layer: one ManagerProfile per club (auto-generated
        # for promoted teams without a known manager).
        from manager_profile import ManagerPool
        style_lookup = {
            name: tp.style.value for name, tp in team_profiles.items()
        }
        mgr_pool = ManagerPool(clubs=list(team_profiles.keys()),
                               style_lookup=style_lookup)

        for fx in fixtures_today:

            # Auto-assign a distinct referee for THIS fixture.
            if auto_refs:
                referee = ref_mgr.assign(matchday, fx.home_team, fx.away_team,
                                         force_ref=None).name
                ref_strict = ref_mgr.get_ref_by_name(referee).strictness
            else:
                ref_strict = referee_strictness if referee_strictness is not None else 0.5
            if fx.played:
                continue

            home, away = fx.home_team, fx.away_team
            home_squad = squads[home]
            away_squad = squads[away]
            home_mgr = mgr_pool.manager_for(home)
            away_mgr = mgr_pool.manager_for(away)

            all_players = (home_squad["starters"] + home_squad["substitutes"] +
                           away_squad["starters"] + away_squad["substitutes"])
            starting_stamina: Dict[str, float] = {}
            for p in all_players:
                starting_stamina[p.name] = self.state.apply_pre_match(
                    p.dna, p.name, fx.match_date
                )

            # Pre-match fatigue briefing for BOTH benches — the manager reads
            # their fatigue here, before kickoff, to judge start-or-rest.
            self.state.print_fatigue_briefing(home, home_squad["starters"],
                                              bench=home_squad["substitutes"],
                                              match_date=fx.match_date)
            self.state.print_fatigue_briefing(away, away_squad["starters"],
                                              bench=away_squad["substitutes"],
                                              match_date=fx.match_date)

            config = MatchConfig(
                home_team=home, away_team=away, match_date=fx.match_date,
                matchday=matchday, season=self.season, competition="PLOFA",
                venue=fx.venue, referee=referee, referee_strictness=ref_strict,
                is_derby=fx.is_derby,
            )

            engine = MatchEngine(config, team_profiles[home], team_profiles[away])
            engine.set_squad(home, home_squad["starters"], home_squad["substitutes"])
            engine.set_squad(away, away_squad["starters"], away_squad["substitutes"])

            sub_controller = SubstitutionController(
                home_team=home, away_team=away,
                home_subs_bench=home_squad["substitutes"],
                away_subs_bench=away_squad["substitutes"],
                home_style=team_profiles[home].style.value,
                away_style=team_profiles[away].style.value,
                manager_stubbornness=0.35,
            )
            sub_controller.set_manager_stubbornness(home, home_mgr.stubbornness())
            sub_controller.set_manager_stubbornness(away, away_mgr.stubbornness())
            engine.set_stamina_controller(sub_controller)
            # Live brain-managers (wired by default since 2026-09-20): the
            # club's persisted mind/memory drives posture/pressing/urgency
            # through the engine's USE_MANAGER_BRAIN hooks.  ManagerProfile
            # pool managers (home_mgr/away_mgr) keep club lifecycle.
            from manager_profile import brain_manager_for, save_live_manager
            home_brain_mgr = brain_manager_for(home)
            away_brain_mgr = brain_manager_for(away)
            engine.set_managers(home_manager=home_brain_mgr,
                                away_manager=away_brain_mgr)

            # Chemistry: load each team's persisted SquadChemistry, apply the
            # manager fingerprint + leadership, and register it into the live
            # registry so _pass_success / composure rolls can consult it in-match.
            from squad_chemistry import register_active, clear_active
            home_chem = self.state.get_team_chemistry(home)
            away_chem = self.state.get_team_chemistry(away)
            home_chem.set_manager(home_mgr)
            away_chem.set_manager(away_mgr)
            register_active(home, home_chem)
            register_active(away, away_chem)

            # Cognition (TOLAND mind layer): hydrate every player's mind
            # from the season store (carrying last matchday's temperament),
            # register them, and point the engine's match-event stream at
            # the observer before kickoff.
            if cognition:
                from brain_integration import set_cognition
                from cognition_brain import engage_mind_observer
                from cognition.mind import clear_minds, register_mind, PlayerMind
                clear_minds()
                for p in all_players:
                    saved = self.state.get_player_cognition(p.name)
                    mind = (PlayerMind.from_state(saved) if saved
                            else PlayerMind())
                    register_mind(p.name, mind)
                set_cognition(True)
                engage_mind_observer()

            # Continuous learning (habit layer): hydrate every player's
            # adapter from the season store so last matchday's learning is on
            # the pitch, and clear the registry first so a fixture never
            # inherits another fixture's squad.  ON by default since
            # 2026-12-19; PLOFA_PLAYER_LEARNING=0 disarms.
            learning_on = False
            if PLAYER_LEARNING:
                import player_learning as _player_learning
                learning_on = _player_learning.armed()
                if learning_on:
                    _player_learning.clear_learners()
                    _player_learning.reset_stats()
                    _player_learning.import_learners(
                        self.state.learning, merge=False)

            result = engine.simulate()
            print(result.summary())

            if cognition:
                from brain_integration import set_cognition
                from cognition_brain import disengage_mind_observer
                from cognition.mind import get_mind, clear_minds
                for p in all_players:
                    mind = get_mind(p.name)
                    if mind is not None:
                        self.state.set_player_cognition(p.name, mind.to_state())
                disengage_mind_observer()
                clear_minds()
                set_cognition(False)

            # Continuous learning: rehearse the fixture's decisive moments,
            # then merge the snapshot into the season store (a player who did
            # not play keeps his record).  The caller's save() writes it.
            if learning_on:
                import player_learning as _player_learning
                rehearsed = _player_learning.consolidate_all()
                self.state.set_player_learners(
                    _player_learning.export_learners())
                st = _player_learning.stats()
                print(f"  🧠 habit layer: staged {st['staged']}, "
                      f"learned {st['learned']}, "
                      f"rehearsed {sum(rehearsed.values())}, "
                      f"expired {st['expired']}")

            save_live_manager(home_brain_mgr, home)
            save_live_manager(away_brain_mgr, away)

            folder = f"{home.replace(' ','_')}_vs_{away.replace(' ','_')}_MD{matchday:02d}"
            out_path = os.path.join(self.outputs_dir, folder)

            home_color = (home_colors or {}).get(home, "#003087")
            away_color = (away_colors or {}).get(away, "#C8102E")

            if away_color == home_color:
                fallbacks = [
                    "#C8102E", "#FFFFFF", "#00B4D8", "#F5C518",
                    "#2DC653", "#E63946", "#B388FF", "#FF6B6B",
                ]
                for fb in fallbacks:
                    if fb != home_color:
                        away_color = fb
                        break

            exporter = PLOFAExporter(
                result=result, all_players={home: home_squad, away: away_squad},
                home_color=home_color,
                away_color=away_color,
                sub_controller=sub_controller,
            )
            exporter.export_all(out_path)

            # ── persist post-match state for every player ──────────
            played_names = set()
            for p in all_players:
                s = exporter.accumulator.stats.get(p.name)
                if not s:
                    continue
                stamina_state = sub_controller.stamina.get(p.name)
                ending_stamina = stamina_state.current_stamina if stamina_state else 100.0
                self.state.record_post_match(
                    p.name,
                    rating=s["rating"], goals=s["goals"],
                    minutes_played=s["minutes_played"],
                    ending_stamina=ending_stamina,
                    yellow=s["yellow_cards"] > 0, red=s["red_cards"] > 0,
                    injured=stamina_state.is_injured if stamina_state else False,
                    injury_type=stamina_state.injury_type if stamina_state else "none",
                    matches_out=stamina_state.matches_out() if stamina_state else 0,
                    match_date=fx.match_date,
                    assists=s.get("assists", 0),
                )
                played_names.add(p.name)

            # Anyone left out of this week's squad (suspended, injured,
            # rotated) still needs their ban/injury countdown to advance
            # by one matchday — see docstring above.
            if full_roster:
                roster_names = set(full_roster.get(home, [])) | set(full_roster.get(away, []))
                self.state.advance_matchday(list(roster_names), played_names)

            # ── CHEMISTRY EVOLUTION ──
            # After the match, grow the pair-chemistry for players who shared
            # the pitch and decay pairs that were separated; persist both teams.
            from squad_chemistry import clear_active
            for team, chem, squad in ((home, home_chem, home_squad),
                                      (away, away_chem, away_squad)):
                starter_names = [p.name for p in squad["starters"]]
                squad_names = [p.name for p in
                               (squad["starters"] + squad["substitutes"])]
                chem.register_appearance_together(starter_names)
                chem.decay_unused_pairs(squad_names)
                self.state.set_team_chemistry(team, chem)
            clear_active()

            self.table.add_result(home, away, result.home_goals, result.away_goals)
            self.fixtures.mark_played(home, away, matchday, result.home_goals, result.away_goals)

            if auto_refs:
                used_ref = ref_mgr.get_ref_by_name(referee)
                if used_ref:
                    ref_mgr.record_assignment(used_ref, matchday, home, away)

            # Record manager results (job security is emergent vs. xP).
            home_pts, away_pts = 3, 0
            if result.home_goals == result.away_goals:
                home_pts = away_pts = 1
            elif result.home_goals < result.away_goals:
                home_pts, away_pts = 0, 3
            h_xp = 1.0 + (result.home_xg - result.away_xg) * 0.6
            a_xp = 1.0 + (result.away_xg - result.home_xg) * 0.6
            home_mgr.record_result(matchday, home_pts, max(0.0, h_xp))
            away_mgr.record_result(matchday, away_pts, max(0.0, a_xp))

            results.append({
                "home": home, "away": away,
                "score": f"{result.home_goals}-{result.away_goals}",
                "output": out_path,
            })

            # Per-match persistence: if the process crashes during a later
            # fixture, everything up to and including this one is already on
            # disk (atomic write), instead of losing the entire matchday.
            self.state.save()
            self.fixtures.save(self.fixtures_path)

        self.state.save()
        self.fixtures.save(self.fixtures_path)
        if auto_refs:
            ref_mgr.save()
        mgr_pool.save()

        # Training week — the between-match subsystem. After every club has
        # played its fixture, each squad works a training week that nudges
        # confidence, fatigue recovery and (for young players) attribute
        # development, keyed to manager emphasis and player professionalism.
        # Committed straight into SeasonState so it persists to next matchday.
        if training:
            try:
                from training_system import TrainingSystem
                coach = TrainingSystem()
                for team in team_profiles:
                    team_squad: Dict[str, List] = squads.get(team, {})
                    team_players = (team_squad.get("starters", [])
                                    + team_squad.get("substitutes", []))
                    if not team_players:
                        continue
                    team_records = coach.run_week(
                        team_players, team_name=team, matchday=matchday,
                        manager=mgr_pool.manager_for(team), state=self.state,
                    )
                    if not self.quiet:
                        print(coach.report_text(team_records, team))
            except Exception as e:  # training must never kill a matchday
                if not self.quiet:
                    print(f"  ⚠️  Training week skipped: {e}")

            # Midweek staff plans (default ON): save plan/prep for next matchday.
            # Injured/unavailable players are flagged as recovery/medical.
            try:
                from midweek_training import build_weekly_plan, save_weekly_plan
                for team in team_profiles:
                    team_squad: Dict[str, List] = squads.get(team, {})
                    team_players = (team_squad.get("starters", [])
                                    + team_squad.get("substitutes", []))
                    rows = []
                    for p in team_players:
                        name = getattr(p, "name", str(p))
                        pos = getattr(getattr(p, "dna", None), "position", getattr(p, "position", ""))
                        ok, _reason = self.state.is_available(name)
                        rows.append({"name": name, "position": pos, "stamina": 100.0 if ok else 40.0, "injured": (not ok)})
                    mgr = mgr_pool.manager_for(team)
                    coach_name = getattr(mgr, "name", "Head Coach") if mgr is not None else "Head Coach"
                    plan = build_weekly_plan(team, matchday=matchday, coach=str(coach_name), player_rows=rows)
                    save_weekly_plan(plan)
            except Exception as e:
                if not self.quiet:
                    print(f"  ⚠️  Midweek plan skipped: {e}")

        # Board/owners watch + decision report (default ON): writes board_state.json only.
        try:
            import os as _os
            if _os.environ.get("PLOFA_BOARD_WATCH", "1") == "1":
                from team_board import watch_matchday, save_board_state
                bs, evals, news, decisions = watch_matchday(matchday, output_root="plofa_output", auto_decide=True)
                save_board_state(bs)
                if not self.quiet:
                    print(f"  🏛️  Board watch: {len(evals)} clubs, {len(news)} news items, {len(decisions)} decisions (no auto-apply)")
        except Exception as e:
            if not self.quiet:
                print(f"  ⚠️  Board watch skipped: {e}")

        self.state.save()
        self.table.print_table()
        return results

    def availability_report(self, team: str, squad_players: List[PlayerProfile]) -> List[str]:
        lines = []
        for p in squad_players:
            ok, reason = self.state.is_available(p.name)
            if not ok:
                lines.append(f"  ❌ {p.name} ({p.position}) — {reason}")
        return lines or ["  ✅ Full squad available"]


# ─────────────────────────────────────────────
# WIRING GUIDE
# ─────────────────────────────────────────────

WIRING_GUIDE = """
USING season_manager.py ALONGSIDE run_match.py
═════════════════════════════════════════════════

You don't have to abandon your weekly run_match.py workflow — this slots
in underneath it:

    from season_manager import LeagueRunner, FixtureList
    from datetime import date

    teams = ["Hartwell City", "Thornfield United", ...]
    runner = LeagueRunner(teams, season="26/27")

    # First time only: generate or load your real fixture list
    if not runner.fixtures.fixtures:
        runner.fixtures = FixtureList.round_robin(teams, start_date=date(2026,8,16))
        runner.fixtures.save("fixtures.json")

    # Each week: build squads exactly as in run_match.py (SquadBuilder.build),
    # put them in a dict keyed by team name, then:
    squads = {"Hartwell City": hartwell, "Thornfield United": thornfield, ...}
    profiles = {"Hartwell City": HOME_STYLE, "Thornfield United": AWAY_STYLE, ...}
    runner.run_matchday(matchday=1, squads=squads, team_profiles=profiles)

Everything — form, fatigue, injuries, suspensions, season minutes — now
carries automatically into matchday 2 without you touching a spreadsheet.
`runner.availability_report(team, squad)` replaces the manual
CHECK_AVAILABILITY toggle in run_match.py.

For AI-picked lineups (e.g. an eleven you haven't hand-authored):
    from season_manager import SquadSelector
    xi, notes = SquadSelector.pick_best_xi(full_squad_pool, runner.state)
"""
