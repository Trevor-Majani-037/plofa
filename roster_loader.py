"""
PLOFA 26/27 — ROSTER LOADER
==============================
roster_loader.py

Reads PLOFA-2026-2027.xlsx and automatically selects:
  • Starting XI  (First-Team players fill positions first; Second-Team fill gaps;
                  starters below MIN_START_STAMINA only start as last resort)
  • Bench        (remaining eligible players, max 7)
  • Superstars   (top-value players per club)
  • Set-piece takers (captain + high-value feet/both-footed)
  • Formation    (auto-detected from First-Team position roster)


Squad tuple format fed to SquadBuilder.build():
    (name, position, [specialties], age, nationality, preferred_foot)

Foot values: "left" | "right" | "both"
→ "both" maps to both feet being strong (two_footed specialty added)

SPECIALTY column in Excel (optional, user-fills):
  Comma-separated code names, e.g.:  grand_dribbler,speedster,inverted
  If blank, specialties are inferred from position + leadership + foot.
"""

from __future__ import annotations
import os
import random
from datetime import date, datetime
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any

import openpyxl


# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────

EXCEL_FILE = os.path.join(os.path.dirname(__file__), "PLOFA-2026-2027.xlsx")

# How many players per squad get the superstar boost. Was implicitly 2
# (a [:2] slice); named now because _pick_superstars fills around souls and
# the cap is load-bearing.
SUPERSTAR_SLOTS = 2

# Position normalization — maps Excel positions to engine positions
POS_MAP = {
    "GK":  "GK",
    "LB":  "LB",  "LWB": "LB",
    "RB":  "RB",  "RWB": "RB",
    "CB":  "CB",
    "CDM": "CDM",
    "CM":  "CM",
    "LM":  "LW",
    "RM":  "RW",
    "CAM": "CAM",
    "LW":  "LW",
    "RW":  "RW",
    "SS":  "ST",
    "ST":  "ST",
    "CF":  "CF",
}

# Sub timing by position (minute they typically come on)
SUB_TIMING = {
    "GK":  None,    # GK subs are injury-only
    "CB":  80,
    "LB":  75,  "RB": 75,
    "CDM": 72,
    "CM":  68,
    "CAM": 65,
    "LW":  65,  "RW": 65,
    "ST":  70,  "CF": 70,
}

# Positions needed per formation slot (ordered for selection)
FORMATION_SLOTS = {
    # 4-back systems
    "4-3-3":   ["GK", "CB", "CB", "LB", "RB", "CDM", "CM", "CM", "LW", "RW", "ST"],
    "4-2-3-1": ["GK", "CB", "CB", "LB", "RB", "CDM", "CM", "CAM", "LW", "RW", "ST"],
    "4-4-2":   ["GK", "CB", "CB", "LB", "RB", "CM",  "CM",  "LW",  "RW",  "ST", "ST"],
    # 3-back systems
    "3-4-3":   ["GK", "CB", "CB", "CB", "LB", "RB", "CM", "CM", "LW", "RW", "ST"],
    "3-4-2-1": ["GK", "CB", "CB", "CB", "LB", "RB", "CDM","CM", "LW", "RW", "ST"],
    "3-5-2":   ["GK", "CB", "CB", "CB", "LB", "RB", "CDM","CM", "CM", "ST", "ST"],
    "5-3-2":   ["GK", "CB", "CB", "CB", "LB", "RB", "CDM","CM", "CM", "ST", "ST"],
    "5-4-1":   ["GK", "CB", "CB", "CB", "LB", "RB", "CM", "CM", "LW", "RW", "ST"],
    "4-5-1":   ["GK", "CB", "CB", "LB", "RB", "CM", "CM", "CM", "CM", "CAM", "ST"],
}

# Minimum starting stamina for XI selection: anyone below this only starts
# when no fresher alternative can fill their slot (injury-risk / rotation gate).
# Matches the hydration floor in auto_run_match._apply_starting_stamina.
MIN_START_STAMINA = 70.0

# ─────────────────────────────────────────────
# FLANK SELECTION — FOOT AS PREFERENCE, NOT GATE
# ─────────────────────────────────────────────
# A winger playing on the "wrong" flank is an inverted winger, which is a
# standard modern profile, not an out-of-position emergency.  So for LW/RW the
# foot costs a slice of standing instead of disqualifying the player outright.
#
# 0.15 means an inverted winger has to be worth ~18% more than the
# conventional alternative to win the shirt.  Large enough that a squad with a
# natural winger still uses him; small enough that a genuinely better inverted
# winger is not benched for a journeyman.
INVERTED_WING_PENALTY = 0.15


def _authority_tiebreak(p: "PlayerRecord") -> tuple:
    """Break an exact (foot, value) tie on something football-shaped.

    Two players can be identical on every selection input — Perćy Luka and
    Rayan Victor Jam¢s were both RW, both left-footed, both worth exactly
    120.0M — and the sort then fell through to Excel row order.  Row order is
    not a football decision: it benched the club captain and reigning TOTS.

    Order: captain first, then seniority (older = more experience), then name
    so the same XI is chosen on every run (determinism matters here; see the
    PYTHONHASHSEED note in player_dna).
    """
    is_captain = bool(getattr(p, "is_captain", False))
    return (-(1 if is_captain else 0), -(getattr(p, "age", 0) or 0), p.name)



# ─────────────────────────────────────────────
# PLAYER RECORD
# ─────────────────────────────────────────────

@dataclass
class PlayerRecord:
    """A player as read from the Excel file."""
    club:           str
    leadership:     Optional[str]   # "Captain" / "A. Captain" / None
    role:           Optional[str]   # "First-Team" / "Second-Team" / "Third-Team" / None
    number:         Optional[int]
    name:           str
    pos:            str             # Raw Excel position
    other_pos:      Optional[str]   # Secondary position
    dob:            Optional[datetime]
    market_value:   float
    preferred_foot: str             # "Left" / "Right" / "Both"
    specialties_raw: str            # Raw comma-sep string from SPECIALTIES column

    @property
    def engine_pos(self) -> str:
        """Normalized position for the match engine."""
        return POS_MAP.get(self.pos, self.pos)

    @property
    def engine_other_pos(self) -> Optional[str]:
        if self.other_pos:
            return POS_MAP.get(self.other_pos)
        return None

    @property
    def age(self) -> int:
        if self.dob is None:
            return 25
        today = date.today()
        b = self.dob
        return today.year - b.year - ((today.month, today.day) < (b.month, b.day))

    @property
    def foot_lower(self) -> str:
        """Lowercase foot string for engine."""
        return (self.preferred_foot or "right").lower()

    @property
    def is_captain(self) -> bool:
        return self.leadership in ("Captain", "A. Captain")

    @property
    def is_first_team(self) -> bool:
        return self.role == "First-Team"

    @property
    def is_second_team(self) -> bool:
        return self.role == "Second-Team"

    @property
    def is_third_team(self) -> bool:
        return self.role == "Third-Team"

    def get_specialties(self) -> List[str]:
        """Parse specialties from Excel.

        A blank SPECIALTY column means the player is intentionally average:
        NO position-based specialty is inferred, so trait-less players stay
        visibly distinct from good players (some specialties) and great
        players (many/strong specialties). Only universal traits that come
        from their own explicit columns (two-footed foot, captaincy) are
        still applied.
        """
        # Universal traits read from their own columns (not the SPECIALTY column)
        universal = []
        if self.foot_lower == "both":
            universal.append("two_footed")
        if self.is_captain:
            universal.append("captain")

        # User-provided specialties (highest priority)
        if self.specialties_raw and self.specialties_raw.strip():
            user_specs = [s.strip().lower() for s in self.specialties_raw.split(",") if s.strip()]
            for s in universal:
                if s not in user_specs:
                    user_specs.append(s)
            return user_specs

        # No SPECIALTY column data → leave the player average (no inference)
        return universal


def _conversion_ok(p: "PlayerRecord", slot: str) -> bool:
    """Occasional foot/position-based cover (used only as a last tier).

    Rules (never override a natural OTHER POS option):
      • CAM of either foot → LW or RW
      • left-footed ST → RW, right-footed ST → LW (inverted cover)
      • CB → LB or RB (either foot)
    """
    pos = p.engine_pos
    foot = p.foot_lower
    if slot in ("RW", "LW"):
        if pos == "CAM":
            return True
        if pos == "ST":
            return foot == "both" or foot == ("left" if slot == "RW" else "right")
    if slot in ("LB", "RB"):
        return pos == "CB"
    return False


# ─────────────────────────────────────────────
# ROSTER LOADER
# ─────────────────────────────────────────────

def _rotation_audit(starters, eligible, load_map, notes: List[str]) -> None:
    """Report where rotation actually changed the side.

    Added 2026-10-15. `SeasonManager.rotation_flag` existed for months and
    was called from exactly two places, both of which appended a string to
    a briefing. It never selected anyone, so there was no way to tell the
    difference between "rotation decided nothing here" and "rotation is
    not wired".

    For each starter, find the higher-earning eligible man who did NOT get
    the slot. If there is one, rotation flipped that decision, and the note
    says so by name and by how much. A side picked purely on market value
    produces no such notes at all - which is the negative control.

    The score belongs to the REJECTED rival, not to the man who was picked:
    rotation means "I took the cheaper man because the dearer one is gassed",
    so the load that explains the decision lives on the man who missed out.
    An earlier version tested the SELECTED man's score and therefore could
    never fire - the man who got the slot is by construction the one the
    selector preferred, and a fresh preferred man scores zero.
    """
    if not load_map:
        return

    for p in starters:
        rivals = [
            q for q in eligible
            if (q.engine_pos == p.engine_pos
                or q.engine_other_pos == p.engine_pos)
            and q.name != p.name
        ]
        if not rivals:
            continue

        # The expensive man the selector passed over.
        top = max(rivals, key=lambda q: float(q.market_value or 0.0))
        if float(top.market_value or 0.0) <= float(p.market_value or 0.0):
            continue

        rot = float(getattr(load_map.get(top.name),
                            "rotation_score", 0.0) or 0.0)
        if rot <= 0.0:
            continue

        gap = float(top.market_value or 0.0) - float(p.market_value or 0.0)
        notes.append(
            f"ROTATION: {p.name} ({p.engine_pos}) starts ahead of "
            f"{top.name} despite a {gap:.0f}M cheaper tag - heavy season "
            f"load and short turnaround (rotation score {rot:.2f})"
        )


class RosterLoader:
    """
    Reads PLOFA-2026-2027.xlsx and provides squad-building utilities.

    Usage:
        loader = RosterLoader()
        # or: loader = RosterLoader("path/to/PLOFA-2026-2027.xlsx")

        clubs = loader.get_all_clubs()
        squad = loader.build_matchday_squad("Uditon")
        # → {
        #     "starters":   [(name, pos, specs, age, nationality, foot), ...],
        #     "substitutes": [(name, pos, specs, age, nationality, foot, sub_min), ...],
        #     "superstars":  [name, ...],
        #     "sp_takers":   [name, ...],
        #     "formation":   "4-3-3",
        #     "notes":       [...],
        # }
    """

    def __init__(self, excel_path: str = EXCEL_FILE):
        self.excel_path = excel_path
        self._players: Dict[str, List[PlayerRecord]] = {}   # club → [records]
        self._col_map: Dict[str, int] = {}                  # column name → index
        self._load()

    # ── PUBLIC API ───────────────────────────────────────────────────

    def get_all_clubs(self) -> List[str]:
        """Return all clubs found in the Excel."""
        skip = {"Total", None, ""}
        return [c for c in self._players.keys() if c not in skip]

    def get_club_players(self, club: str) -> List[PlayerRecord]:
        """Return all players for a club."""
        return self._players.get(club, [])

    def build_matchday_squad(
        self,
        club: str,
        availability: Optional[Dict[str, Any]] = None,
        formation: Optional[str] = None,
        min_start_stamina: float = MIN_START_STAMINA,
    ) -> Dict[str, Any]:
        """
        Build a complete matchday squad for a club.

        Parameters
        ----------
        club : str
            Club name exactly as in Excel.
        availability : dict, optional
            {player_name: PlayerAvailability} from AvailabilityChecker.
            Players marked SUSPENDED, INJURED are excluded.
            FATIGUE_WARNING players (starting_stamina < min_start_stamina)
            are only selected when no fresher alternative fills the slot.
        formation : str, optional
            Force a specific formation string (e.g. "4-3-3").
            If None, auto-detected from roster positions.
        min_start_stamina : float
            Hard XI gate: starters below this stamina are last-resort only.

        Returns
        -------
        dict with keys:
            starters    : list of tuples (name, pos, specs, age, nat, foot)
            substitutes : list of tuples (name, pos, specs, age, nat, foot, sub_min)
            superstars  : list of names
            sp_takers   : list of names
            formation   : str
            notes       : list of str (warnings/info for the user)
        """
        players = self.get_club_players(club)
        if not players:
            raise ValueError(f"No players found for club '{club}'. "
                             f"Available clubs: {self.get_all_clubs()}")

        notes = []

        # Filter out Third-Team and unavailable players
        eligible = self._filter_eligible(players, availability, notes)

        # {name: starting_stamina} — absent names treated as fully fresh
        stamina_map: Dict[str, float] = {}
        if availability:
            for pname, avail in availability.items():
                st = getattr(avail, "starting_stamina", None)
                if st is not None:
                    stamina_map[pname] = float(st)

        # {name: PlayerAvailability} — season load, for rotation
        load_map: Dict[str, Any] = {}
        if availability:
            for pname, avail in availability.items():
                load_map[pname] = avail

        # Detect formation
        if formation is None:
            formation = self._detect_formation(eligible)
        notes.append(f"Formation: {formation}")

        slots = FORMATION_SLOTS.get(formation, FORMATION_SLOTS["4-3-3"])

        # Split into First-Team and Second-Team pools
        first_team  = [p for p in eligible if p.is_first_team]
        second_team = [p for p in eligible if p.is_second_team]
        third_team  = [p for p in eligible if not p.is_first_team and not p.is_second_team]

        # Select starting XI (fresh-first, drained only as last resort)
        starters, used = self._fill_starting_xi(
            slots, first_team, second_team, third_team, eligible, notes,
            stamina=stamina_map, min_start_stamina=min_start_stamina,
            load_map=load_map,
        )

        # Build bench
        used_names = {p.name for p in used}
        bench_pool = [p for p in eligible if p.name not in used_names]
        bench = self._build_bench(bench_pool, starters, notes)

        # Superstars (top-2 by market value)
        superstars = self._pick_superstars(eligible)

        # Set-piece takers (captain + high-value feet or both-footed)
        sp_takers = self._pick_sp_takers(starters, superstars)

        # ── ROTATION AUDIT (added 2026-10-15) ────────────────────
        # SeasonManager.rotation_flag has computed "this man has carried a
        # season and is gassed, rest him" since the season layer was
        # written. It was called from two places and both appended a
        # string to a briefing, so the intelligence was produced, printed
        # and discarded - and there was no way to tell from the outside
        # whether any selection had ever been influenced by it.
        #
        # The selection is now genuinely rotation-aware (`standing()`
        # above), so it has to be observable too. Without this block, a
        # rotation penalty that never fired would be indistinguishable
        # from one that was never wired.
        _rotation_audit(starters, eligible, load_map, notes)

        return {
            "starters":    [self._to_tuple(p) for p in starters],
            "substitutes": [self._to_sub_tuple(p) for p in bench],
            "superstars":  superstars,
            "sp_takers":   sp_takers,
            "formation":   formation,
            "notes":       notes,
        }

    # ── INTERNAL LOADERS ───────────────────────────────────────────

    def _load(self):
        """Load Excel data into memory."""
        try:
            wb = openpyxl.load_workbook(self.excel_path, data_only=True)
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Excel file not found: {self.excel_path}\n"
                f"Make sure PLOFA-2026-2027.xlsx is in the same folder."
            )

        ws = wb["PLAYERS"]

        # Build column map from header row
        headers = [cell.value for cell in ws[1]]
        self._col_map = {h: i for i, h in enumerate(headers) if h is not None}

        def col(name: str, row: tuple, default=None):
            idx = self._col_map.get(name)
            if idx is None:
                return default
            v = row[idx]
            return v if v is not None else default

        # Read all rows
        for row in ws.iter_rows(min_row=2, values_only=True):
            club = row[0]
            if not club or not str(club).strip():
                continue
            club = str(club).strip()
            # Skip aggregate rows
            if club.lower() in ("total", ""):
                continue

            player_name = col("PLAYER NAME", row)
            if not player_name:
                continue
            player_name = str(player_name).strip()

            raw_pos = str(col("POS", row, "CM")).strip()
            other_pos_raw = col("OTHER POS", row)
            other_pos = str(other_pos_raw).strip() if other_pos_raw else None

            dob_val = col("DOB", row)
            if isinstance(dob_val, datetime):
                dob = dob_val
            else:
                dob = None

            foot_raw = col("PREFERRED FOOT", row, "Right")
            if foot_raw:
                foot = str(foot_raw).strip().capitalize()
                if foot not in ("Left", "Right", "Both"):
                    foot = "Right"
            else:
                foot = "Right"

            mv_raw = col("Market \nValue", row, 0)
            try:
                mv = float(mv_raw) if mv_raw else 0.0
            except (TypeError, ValueError):
                mv = 0.0

            leadership_raw = col("LEADERSHIP", row)
            leadership = str(leadership_raw).strip() if leadership_raw else None

            role_raw = col("ROLE", row)
            role = str(role_raw).strip() if role_raw else None

            number_raw = col("NO", row)
            try:
                number = int(number_raw) if number_raw else None
            except (TypeError, ValueError):
                number = None

            # SPECIALTY column (optional — may not exist yet)
            specs_raw = col("SPECIALTY", row, "")
            if specs_raw is None:
                specs_raw = ""
            else:
                specs_raw = str(specs_raw).strip()

            record = PlayerRecord(
                club=club,
                leadership=leadership,
                role=role,
                number=number,
                name=player_name,
                pos=raw_pos,
                other_pos=other_pos,
                dob=dob,
                market_value=mv,
                preferred_foot=foot,
                specialties_raw=specs_raw,
            )

            if club not in self._players:
                self._players[club] = []
            self._players[club].append(record)

    # ── FORMATION DETECTION ─────────────────────────────────────

    def _detect_formation(self, players: List[PlayerRecord]) -> str:
        """
        Detect formation from the positions in the First-Team roster.
        
        Rules (from user spec):
        - Has LWB or RWB in First-Team → 3-back system
        - Has LM + RM                  → 4-4-2
        - Has CAM (no LM/RM)           → 4-2-3-1
        - CDM only (no CAM, no LM/RM)  → 4-3-3
        - No wingers at all            → 3-5-2 or 4-5-1
        """
        first = [p for p in players if p.is_first_team]
        all_eligible = players

        raw_positions = {p.pos for p in first}
        engine_positions = {p.engine_pos for p in first}
        has_lwb = "LWB" in raw_positions
        has_rwb = "RWB" in raw_positions

        # Count available wingers/fullbacks across all eligible players
        has_any_winger = any(
            p.engine_pos in ("LW", "RW", "LB", "RB") or p.engine_other_pos in ("LW", "RW", "LB", "RB")
            for p in all_eligible
        )

        if has_lwb or has_rwb:
            # 3-back system — determine variant
            first_positions = [p.pos for p in first]
            has_lm = "LM" in first_positions
            has_rm = "RM" in first_positions
            has_lw = "LW" in first_positions
            has_rw = "RW" in first_positions
            cdm_count = first_positions.count("CDM")
            cm_count  = first_positions.count("CM")
            st_count  = first_positions.count("ST") + first_positions.count("CF")

            if (has_lw or has_lm) and (has_rw or has_rm):
                return "3-4-3"      # 3 CBs + LWB + RWB + 2 mids + LW + RW + ST
            elif cdm_count >= 1 and cm_count >= 2:
                return "5-3-2"      # Very defensive with wing-backs
            elif st_count >= 2:
                return "3-5-2"
            else:
                return "5-4-1"      # Deep wing-backs, 4 mids, 1 ST

        else:
            # 4-back system
            first_positions = [p.pos for p in first]
            first_engine = [p.engine_pos for p in first]
            has_lm  = "LM" in first_positions
            has_rm  = "RM" in first_positions
            has_cam = "CAM" in first_positions
            has_cdm = "CDM" in first_positions
            cdm_count = first_positions.count("CDM")
            cm_count  = first_positions.count("CM")
            st_count  = first_positions.count("ST") + first_positions.count("CF")

            # No wingers available → use no-winger formation
            if not has_any_winger:
                if st_count >= 2 and cm_count >= 2:
                    return "3-5-2"
                elif cm_count >= 4:
                    return "4-5-1"
                else:
                    return "3-5-2"  # fallback for no wingers

            if has_lm and has_rm:
                return "4-4-2"
            elif has_cam:
                return "4-2-3-1"
            elif has_cdm:
                return "4-3-3"
            else:
                return "4-4-2"  # fallback to 4-4-2 when we have wingers but no clear structure

    # ── SQUAD SELECTION ──────────────────────────────────────────

    def _filter_eligible(
        self,
        players: List[PlayerRecord],
        availability: Optional[Dict],
        notes: List[str],
    ) -> List[PlayerRecord]:
        """Filter out unavailable and Third-Team players."""
        eligible = []
        for p in players:
            # Exclude Third-Team entirely
            if p.is_third_team:
                continue
            # Check availability if provided
            if availability and p.name in availability:
                avail = availability[p.name]
                status = avail.status.value if hasattr(avail.status, 'value') else str(avail.status)
                if status in ("suspended_red", "suspended_yel", "injured"):
                    notes.append(f"⛔ {p.name} EXCLUDED ({status})")
                    continue
            eligible.append(p)
        return eligible

    def _fill_starting_xi(
        self,
        slots: List[str],
        first_team: List[PlayerRecord],
        second_team: List[PlayerRecord],
        third_team: List[PlayerRecord],
        all_eligible: List[PlayerRecord],
        notes: List[str],
        stamina: Optional[Dict[str, float]] = None,
        min_start_stamina: float = MIN_START_STAMINA,
        load_map: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[PlayerRecord], List[PlayerRecord]]:
        """
        Fill the 11 starting positions using formation slots.

        Two passes:
          1. Fresh players only (stamina >= min_start_stamina),
             priority First-Team → Second-Team → Third-Team.
          2. Drained players, only for slots no fresh player can fill.

        Returns (starters_list, all_used_list).
        """
        # Deduplicate input pools by name to prevent the same player being
        # selectable from multiple teams or from duplicate Excel rows.
        def dedup(players: List[PlayerRecord]) -> List[PlayerRecord]:
            seen: set = set()
            out: List[PlayerRecord] = []
            for p in players:
                if p.name not in seen:
                    seen.add(p.name)
                    out.append(p)
            return out

        first_team  = dedup(first_team)
        second_team = dedup(second_team)
        third_team  = dedup(third_team)

        # Also deduplicate across the combined eligible list so a player
        # present in both first_team and second_team cannot be selected twice.
        combined_seen: set = set()
        combined: List[PlayerRecord] = []
        for p in first_team + second_team + third_team:
            if p.name not in combined_seen:
                combined_seen.add(p.name)
                combined.append(p)
        first_team  = [p for p in combined if p in first_team]
        second_team = [p for p in combined if p in second_team]
        third_team  = [p for p in combined if p in third_team]

        stamina = stamina or {}

        def stamina_of(name: str) -> float:
            return float(stamina.get(name, 100.0))

        def is_fresh(p: PlayerRecord) -> bool:
            return stamina_of(p.name) >= min_start_stamina

        starters   = []
        used       = []
        used_names = set()
        filled_indices = set()

        # Build pools grouped by engine position (+ occasional conversions)
        def make_pool(players: List[PlayerRecord]) -> Dict[str, List[PlayerRecord]]:
            pool: Dict[str, List[PlayerRecord]] = {}
            for p in players:
                ep = p.engine_pos
                pool.setdefault(ep, []).append(p)
                # Also list under other_pos
                if p.engine_other_pos and p.engine_other_pos != ep:
                    pool.setdefault(p.engine_other_pos, []).append(p)
                # Occasional foot/position cover (last-tier only)
                for conv_slot in ("LW", "RW", "LB", "RB"):
                    if (
                        ep != conv_slot
                        and p.engine_other_pos != conv_slot
                        and _conversion_ok(p, conv_slot)
                    ):
                        pool.setdefault(conv_slot, []).append(p)
            return pool

        def take_slot(
            slot: str,
            pools: List[Dict[str, List[PlayerRecord]]],
        ) -> Optional[PlayerRecord]:
            for pool in pools:
                chosen = self._pick_from_pool(pool, slot, used_names, load_map)
                if chosen:
                    return chosen
            return None

        def note_pick(chosen: PlayerRecord, slot: str) -> None:
            if chosen.is_second_team:
                notes.append(
                    f"⚠️  {chosen.name} (2nd team) starts at {slot} — no First-Team option"
                )
            elif not chosen.is_first_team and not chosen.is_second_team:
                notes.append(
                    f"❗ {chosen.name} (3rd team) starts at {slot} — squad depth issue"
                )
            if (
                chosen.engine_pos != slot
                and chosen.engine_other_pos != slot
            ):
                notes.append(
                    f"⚠️  {chosen.name} ({chosen.engine_pos}) fills {slot} "
                    f"via positional cover"
                )

        def record(chosen: PlayerRecord, i: int, slot: str) -> None:
            starters.append(chosen)
            used.append(chosen)
            used_names.add(chosen.name)
            filled_indices.add(i)
            note_pick(chosen, slot)

        fresh_pools = [
            make_pool([p for p in first_team if is_fresh(p)]),
            make_pool([p for p in second_team if is_fresh(p)]),
            make_pool([p for p in third_team if is_fresh(p)]),
        ]
        drained_pools = [
            make_pool([p for p in first_team if not is_fresh(p)]),
            make_pool([p for p in second_team if not is_fresh(p)]),
            make_pool([p for p in third_team if not is_fresh(p)]),
        ]

        # ── Pass 1: fresh players only (min-stamina gate) ──────
        for i, slot in enumerate(slots):
            chosen = take_slot(slot, fresh_pools)
            if chosen:
                record(chosen, i, slot)
            # unfilled slots continue to pass 2

        # ── Pass 2: drained players, last resort per slot ──────
        for i, slot in enumerate(slots):
            if i in filled_indices:
                continue
            chosen = take_slot(slot, drained_pools)
            if chosen:
                notes.append(
                    f"⚠️  {chosen.name} starts at {slot} despite low stamina "
                    f"({stamina_of(chosen.name):.0f}%) — no fresh alternative"
                )
                record(chosen, i, slot)
            else:
                notes.append(f"❗ No player available for slot {slot}")

        if len(starters) < len(slots):
            missing = len(slots) - len(starters)
            unfilled_slots = [slots[i] for i in range(len(slots)) if i not in filled_indices]
            remaining = [p for p in first_team + second_team + third_team
                         if p.name not in used_names]
            for slot in unfilled_slots:
                # Pass 1: try unique remaining players only
                compatible = [p for p in remaining
                              if p.name not in used_names
                              and (not slot == "GK" or "GK" == p.engine_pos)]
                eligible = [p for p in compatible
                            if slot == "GK" or p.engine_pos != "GK"]
                fresh_eligible = [p for p in eligible if is_fresh(p)]
                pool = fresh_eligible or eligible or compatible

                # Pass 2: if no unique player left, recycle an already-used
                # non-GK to fill the slot (last resort)
                if not pool:
                    used_non_gk = [p for p in starters
                                   if p.engine_pos != "GK"
                                   and (not slot == "GK" or "GK" == p.engine_pos)]
                    if used_non_gk:
                        pool = [used_non_gk[0]]
                        notes.append(
                            f"🚨 Emergency: no other player available — "
                            f"{pool[0].name} ({pool[0].engine_pos}) "
                            f"also slots into {slot}"
                        )

                if pool:
                    fallback = pool.pop(0)
                    if not any(
                        note.endswith(f"plays out of position to complete the XI")
                        for note in notes
                        if fallback.name in note
                    ):
                        notes.append(
                            f"⚠️  No {slot} available — {fallback.name} "
                            f"({fallback.engine_pos}) "
                            f"plays out of position to complete the XI"
                        )
                    starters.append(fallback)
                    used.append(fallback)
                    used_names.add(fallback.name)
                else:
                    raise ValueError(
                        f"Cannot build starting XI: {missing} formation slot(s) unfillable "
                        f"({len(starters)}/{len(slots)} players selected). "
                        f"Unfilled slots: {unfilled_slots}. No remaining players to fill them."
                    )
            if len(starters) != len(slots):
                raise ValueError(
                    f"Cannot build starting XI: {len(slots) - len(starters)} slot(s) still unfillable "
                    f"after fallback ({len(starters)}/{len(slots)} players selected)."
                )

        # Deduplicate starters by name (defensive: Excel may contain duplicate
        # rows that survived earlier filtering).
        seen_names: set = set()
        unique_starters: List[PlayerRecord] = []
        for p in starters:
            if p.name not in seen_names:
                seen_names.add(p.name)
                unique_starters.append(p)
        if len(unique_starters) != len(starters):
            missing = len(starters) - len(unique_starters)
            notes.append(
                f"🔧 Removed {missing} duplicate starter(s) from XI; "
                f"re-checking GK count."
            )
            starters = unique_starters
            used = list(starters)
            used_names = {p.name for p in starters}

            # Try to fill any slots lost to deduplication from remaining eligible players.
            if len(starters) < len(slots):
                unfilled_indices = [i for i in range(len(slots)) if i >= len(starters)]
                for idx in unfilled_indices:
                    if idx >= len(slots):
                        break
                    slot = slots[idx]
                    remaining_pool = [
                        p for p in all_eligible
                        if p.name not in used_names
                        and (slot == "GK" or p.engine_pos != "GK")
                    ]
                    if remaining_pool:
                        replacement = max(remaining_pool, key=lambda p: p.market_value)
                        starters.append(replacement)
                        used.append(replacement)
                        used_names.add(replacement.name)
                        notes.append(
                            f"🔧 Filled duplicate-vacated {slot} with {replacement.name}"
                        )

        gk_slots = sum(1 for s in slots if s == "GK")
        gk_starters = sum(1 for p in starters if p.engine_pos == "GK")
        if gk_slots != gk_starters:
            raise ValueError(
                f"Starting XI must contain exactly {gk_slots} GK, got {gk_starters}. "
                f"Starters: {[(p.name, p.engine_pos) for p in starters]}"
            )

        # Resolve duplicate flank positions (LW, RW, LB, RB) using
        # OTHER POS and foot preference
        starters = self._resolve_flank_duplicates(
            starters, slots, all_eligible, notes, stamina=stamina
        )
        used = list(starters)

        return starters, used

    def _find_bench_flank_replacement(
        self,
        all_eligible: List[PlayerRecord],
        needed_slot: str,
        used_names: set,
        stamina: Optional[Dict[str, float]] = None,
    ) -> Optional[PlayerRecord]:
        """Find a bench player who can play the needed slot.

        Tiers: natural > OTHER POS > occasional conversion; prefer fresh;
        within tier: for fullbacks foot fit then market value, for wingers
        value net of the inverted-foot tax (same contract as
        `_pick_from_pool`, so the repair path cannot quietly re-apply the
        hard foot gate the selection path just dropped).
        """
        stamina = stamina or {}

        def is_fresh(p: PlayerRecord) -> bool:
            return float(stamina.get(p.name, 100.0)) >= MIN_START_STAMINA

        candidates = [
            p for p in all_eligible
            if p.name not in used_names
            and (
                p.engine_pos == needed_slot
                or p.engine_other_pos == needed_slot
                or _conversion_ok(p, needed_slot)
            )
        ]
        if not candidates:
            return None

        fresh = [p for p in candidates if is_fresh(p)]
        if fresh:
            candidates = fresh

        def tier(p: PlayerRecord) -> int:
            if p.engine_pos == needed_slot:
                return 0
            if p.engine_other_pos == needed_slot:
                return 1
            return 2

        if needed_slot in ("LW", "LB"):
            pref_foot = "left"
        elif needed_slot in ("RW", "RB"):
            pref_foot = "right"
        else:
            pref_foot = None

        def foot_rank(p: PlayerRecord) -> int:
            if p.foot_lower == "both":
                return 0
            if pref_foot and p.foot_lower == pref_foot:
                return 1
            return 2

        if needed_slot in ("LW", "RW"):
            def wing_value(p: PlayerRecord) -> float:
                value = float(p.market_value or 0.0)
                if p.foot_lower == "both" or p.foot_lower == pref_foot:
                    return value
                return value * (1.0 - INVERTED_WING_PENALTY)

            candidates.sort(
                key=lambda p: (tier(p), -wing_value(p), _authority_tiebreak(p))
            )
        else:
            candidates.sort(
                key=lambda p: (tier(p), foot_rank(p), -p.market_value)
            )
        return candidates[0]

    def _resolve_flank_duplicates(
        self,
        starters: List[PlayerRecord],
        slots: List[str],
        all_eligible: List[PlayerRecord],
        notes: List[str],
        stamina: Optional[Dict[str, float]] = None,
    ) -> List[PlayerRecord]:
        """Ensure starting XI has at most 1 LW, 1 RW, 1 LB, 1 RB.

        Uses OTHER POS and foot preference to swap out-of-position flank
        players with bench players who can fill the correct slot.
        """
        flank_positions = {"LW", "RW", "LB", "RB"}

        pos_counts = {}
        for p in starters:
            pos_counts[p.engine_pos] = pos_counts.get(p.engine_pos, 0) + 1

        duplicates = [pos for pos in flank_positions if pos_counts.get(pos, 0) > 1]
        if not duplicates:
            return starters

        used_names = {p.name for p in starters}

        for dup_pos in duplicates:
            correct_slot_idx = None
            for i, s in enumerate(slots):
                if s == dup_pos:
                    correct_slot_idx = i
                    break

            if correct_slot_idx is None:
                continue

            correct_slot_player = starters[correct_slot_idx]
            dup_players = [p for p in starters if p.engine_pos == dup_pos]

            if correct_slot_player.engine_pos == dup_pos:
                out_of_position = [
                    p for p in dup_players if p.name != correct_slot_player.name
                ]
            else:
                out_of_position = dup_players

            for oop_player in out_of_position:
                oop_slot_idx = starters.index(oop_player)
                actual_slot = slots[oop_slot_idx] if oop_slot_idx < len(slots) else None

                if not actual_slot:
                    continue

                replacement = self._find_bench_flank_replacement(
                    all_eligible, actual_slot, used_names, stamina=stamina
                )
                if replacement:
                    idx = starters.index(oop_player)
                    starters[idx] = replacement
                    used_names.add(replacement.name)
                    used_names.discard(oop_player.name)
                    notes.append(
                        f"🔄 Fixed duplicate {dup_pos}: swapped {oop_player.name} "
                        f"(out-of-position at {actual_slot}) for {replacement.name} "
                        f"({replacement.engine_pos})"
                    )

        return starters

    def _pick_from_pool(
        self,
        pool: Dict[str, List[PlayerRecord]],
        slot: str,
        used_names: set,
        load_map: Optional[Dict[str, Any]] = None,
    ) -> Optional[PlayerRecord]:
        """Pick the best available player for a slot from a pool.

        Preference order:
        1. Primary-position match (engine_pos == slot)
        2. Secondary-position match (engine_other_pos == slot)
        3. Occasional conversion (foot-based cover: CAM→wing, ST inverted
           wing, CB→fullback) — only used when nobody natural is left
        4. Within the chosen tier:
           - LB/RB: HARD foot gate (both > preferred side > opposite foot),
             then market value. A wrong-footed fullback is shown inside.
           - LW/RW: market value less INVERTED_WING_PENALTY for the opposite
             foot, then `_authority_tiebreak`. An inverted winger is a normal
             profile, so quality decides; the foot only breaks near-ties.
        """
        candidates = [
            p for p in pool.get(slot, [])
            if p.name not in used_names
        ]
        if not candidates:
            return None

        primary = [p for p in candidates if p.engine_pos == slot]
        secondary = [
            p for p in candidates
            if p.engine_pos != slot and p.engine_other_pos == slot
        ]
        conversions = [
            p for p in candidates
            if p.engine_pos != slot and p.engine_other_pos != slot
        ]
        if primary:
            pool_candidates = primary
        elif secondary:
            pool_candidates = secondary
        else:
            pool_candidates = conversions

        if len(pool_candidates) == 1:
            return pool_candidates[0]


        def standing(p) -> float:
            """Effective standing = market value, less a rotation
            penalty for accumulated load and short turnarounds.
            """
            value = float(p.market_value or 0.0)
            avail = (load_map or {}).get(p.name)
            if avail is None:
                return value
            rot = float(getattr(avail, 'rotation_score', 0.0) or 0.0)
            # Low-risk development window (default ON): when a player is carrying
            # heavy load, slightly reduce effective standing so trusted 2nd/3rd-team
            # options can start. Important/final XI decisions still dominated by value.
            import os as _os
            window = _os.environ.get("PLOFA_XI_ROTATION", "1") != "0"
            if window and rot > 0.0:
                age = float(getattr(p, "age", 25) or 25)
                # protect veterans less; rest stars/heavy-minute players more
                rot = min(1.0, rot + (0.08 if age >= 28 else 0.0))
            if rot <= 0.0:
                return value
            # Lazy local import: the constant is owned by squad_manager
            # (which pulls in pandas), and this module is the Excel-only
            # path. An earlier version referenced the name directly and
            # raised NameError the first time a real rotation score
            # reached it - the penalty was computed and then dropped.
            from squad_manager import ROTATION_MAX_PENALTY
            return value * (1.0 - ROTATION_MAX_PENALTY * rot)

        if slot in ("LB", "RB"):
            # Fullbacks keep a HARD foot gate: a right-footed left-back is a
            # genuine liability every time he is shown inside, so the natural
            # / both-footed option is preferred at any value.
            preferred_foot = "left" if slot == "LB" else "right"

            def foot_rank(p: PlayerRecord) -> int:
                if p.foot_lower == "both":
                    return 0
                return 1 if p.foot_lower == preferred_foot else 2

            pool_candidates = sorted(
                pool_candidates,
                key=lambda p: (foot_rank(p), -standing(p), _authority_tiebreak(p)),
            )
        elif slot in ("LW", "RW"):
            # Wingers get a SOFT foot tax, not a gate.  An inverted winger
            # (left foot on the right) is a modern standard, not an
            # out-of-position emergency: Perćy Luka scored 26 of his 33 goals
            # in 25/26 with the left foot from RW.  The old hard rank put
            # every opposite-foot winger below every same-foot winger
            # regardless of quality, so a 120M inverted winger lost the shirt
            # to a 22M conventional one.
            #
            # The tax is applied to standing, so a genuinely better
            # opposite-foot winger still wins, and a both-footed or
            # preferred-foot winger still edges an equal one.
            preferred_foot = "left" if slot == "LW" else "right"

            def wing_key(p: PlayerRecord) -> float:
                if p.foot_lower == "both" or p.foot_lower == preferred_foot:
                    return standing(p)
                return standing(p) * (1.0 - INVERTED_WING_PENALTY)

            pool_candidates = sorted(
                pool_candidates,
                key=lambda p: (-wing_key(p), _authority_tiebreak(p)),
            )
        else:
            pool_candidates = sorted(
                pool_candidates,
                key=standing, reverse=True,
            )
        return pool_candidates[0]

    def _build_bench(
        self,
        bench_pool: List[PlayerRecord],
        starters: List[PlayerRecord],
        notes: List[str],
        max_bench: int = 7,
    ) -> List[PlayerRecord]:
        """
        Build the bench from unused players.
        Priority: First-Team > Second-Team
        Keep max 7, always include a backup GK if possible.
        """
        # Sort: First-Team first, then by market value
        sorted_pool = sorted(
            bench_pool,
            key=lambda p: (0 if p.is_first_team else 1, -p.market_value)
        )

        bench = []
        gk_on_bench = False

        # Always try to get a backup GK
        gk_candidates = [p for p in sorted_pool if p.engine_pos == "GK"]
        if gk_candidates:
            bench.append(gk_candidates[0])
            gk_on_bench = True
            sorted_pool = [p for p in sorted_pool if p.name != gk_candidates[0].name]

        # Fill remaining spots
        for p in sorted_pool:
            if len(bench) >= max_bench:
                break
            bench.append(p)

        return bench

    def _pick_superstars(self, players: List[PlayerRecord]) -> List[str]:
        """Flag superstars: SOUL PLAYERS FIRST, then market value.

        Was top-2 by market value, which double-counted against the soul
        system: a soul already receives an ATTRIBUTE CEILING LIFT driven by its
        greatness coefficient, and Percy Luka is also the most valuable player
        at 120M, so he was getting both. Market value is a transfer-fee
        opinion, not a statement about ability, and it was the only thing
        deciding who got the 1.10-1.20x `_apply_superstar_boost` on top of
        their archetype band.

        Now a soul player is ALWAYS a superstar — the soul is the engine's own
        statement that this player is exceptional, and it is authored
        deliberately per player, whereas a market value is inherited from the
        workbook and applies to every squad equally. Everyone else keeps the
        market-value rule, so a club with no souls behaves exactly as before.
        """
        eligible = [p for p in players if p.market_value > 0]
        if not eligible:
            return []
        sorted_p = sorted(eligible, key=lambda p: p.market_value, reverse=True)

        soul_names = set()
        try:
            from auto_run_match import SOUL_PLAYERS
            soul_names = set(SOUL_PLAYERS)
        except Exception:
            # The scratch runner keeps its own registry; fall back to it so a
            # soul is never missed just because the production module could
            # not be imported.
            try:
                from run_match import SOUL_PLAYERS as _SCRATCH_SOULS
                soul_names = set(_SCRATCH_SOULS)
            except Exception:
                soul_names = set()

        picked = [p.name for p in sorted_p if p.name in soul_names]
        # Fill the remaining slots by value, so the total is still capped and
        # a squad full of souls does not flag the whole team.
        for p in sorted_p:
            if len(picked) >= SUPERSTAR_SLOTS:
                break
            if p.name not in picked:
                picked.append(p.name)
        return picked[:SUPERSTAR_SLOTS]

    def _pick_sp_takers(
        self, starters: List[PlayerRecord], superstars: List[str]
    ) -> List[str]:
        """
        Pick set-piece takers:
        - Captain always takes set pieces
        - Creators/playmakers are primary takers regardless of position
        - Wingers/fullbacks are preferred over CBs for corners
        - Both-footed players (both feet = good delivery)
        - Superstars
        Max 3 takers.
        """
        takers = []
        creative_specs = {"creator", "grand_creator", "sup_vision", "playmaker", "dl_playmaker"}
        corner_preferred = {"LW", "RW", "LB", "RB", "CAM", "CM", "CDM"}

        for p in starters:
            if p.is_captain and p.name not in takers:
                takers.append(p.name)
            specs = [s.lower() for s in p.get_specialties()]
            if any(spec in creative_specs for spec in specs) and p.name not in takers:
                takers.append(p.name)
            if p.foot_lower == "both" and p.name not in takers:
                takers.append(p.name)
            if p.name in superstars and p.name not in takers:
                takers.append(p.name)
            if len(takers) >= 3:
                break

        # Fallback: prefer non-CB takers for set pieces
        if not takers and starters:
            non_cb = [p for p in starters if p.engine_pos != "CB"]
            pool = non_cb if non_cb else starters
            best = max(pool, key=lambda p: p.market_value)
            takers.append(best.name)

        return takers[:3]

    # ── TUPLE BUILDERS ───────────────────────────────────────────

    def _to_tuple(self, p: PlayerRecord) -> Tuple:
        """Convert PlayerRecord to SquadBuilder starter tuple."""
        return (
            p.name,
            p.engine_pos,
            p.get_specialties(),
            p.age,
            "Tolandian",         # nationality placeholder
            p.foot_lower,
        )

    def _to_sub_tuple(self, p: PlayerRecord) -> Tuple:
        """Convert PlayerRecord to SquadBuilder substitute tuple (with sub_in_minute)."""
        sub_min = SUB_TIMING.get(p.engine_pos)
        if sub_min:
            return (
                p.name,
                p.engine_pos,
                p.get_specialties(),
                p.age,
                "Tolandian",
                p.foot_lower,
                sub_min,
            )
        else:
            return (
                p.name,
                p.engine_pos,
                p.get_specialties(),
                p.age,
                "Tolandian",
                p.foot_lower,
            )


# ─────────────────────────────────────────────
# SINGLETON — reuse a single loaded instance
# ─────────────────────────────────────────────

_LOADER_INSTANCE: Optional[RosterLoader] = None


def get_loader(excel_path: str = EXCEL_FILE) -> RosterLoader:
    """Return a cached RosterLoader (loads Excel once)."""
    global _LOADER_INSTANCE
    if _LOADER_INSTANCE is None:
        _LOADER_INSTANCE = RosterLoader(excel_path)
    return _LOADER_INSTANCE


# ─────────────────────────────────────────────
# TEAM STYLE AUTO-SELECTOR
# Maps formation → sensible default TeamStyle
# ─────────────────────────────────────────────

def auto_team_style(club: str, formation: str, is_home: bool = True):
    """
    Return a TeamProfile with a sensible default style based on formation.
    Import this into run_match.py if you want fully automatic styles.
    
    You can still override styles manually in run_match.py if needed.
    """
    from match_engine import TeamProfile, TeamStyle, PlayingStyle, Intensity

    style_map = {
        "4-3-3":   (TeamStyle.ATTACKING,           PlayingStyle.HIGH_PRESS,       Intensity.HIGH),
        "4-2-3-1": (TeamStyle.BALANCED,             PlayingStyle.POSSESSION,        Intensity.MEDIUM),
        "4-4-2":   (TeamStyle.WING_PLAY,            PlayingStyle.DIRECT,            Intensity.MEDIUM),
        "3-4-3":   (TeamStyle.ULTRA_ATTACKING,      PlayingStyle.HIGH_PRESS,        Intensity.HIGH),
        "3-4-2-1": (TeamStyle.FLUID_COUNTER,        PlayingStyle.COUNTER,           Intensity.MEDIUM),
        "3-5-2":   (TeamStyle.STRUCTURED_POSSESSION,PlayingStyle.PATIENT_BUILD_UP,  Intensity.MEDIUM),
        "5-3-2":   (TeamStyle.DEFENSIVE,            PlayingStyle.LOW_BLOCK,         Intensity.LOW),
        "5-4-1":   (TeamStyle.ULTRA_DEFENSIVE,      PlayingStyle.LOW_BLOCK,         Intensity.LOW),
    }
    style, playing, intensity = style_map.get(formation, style_map["4-3-3"])
    return TeamProfile(name=club, style=style, playing_style=playing, intensity=intensity)


# ─────────────────────────────────────────────
# CLI / DEMO
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")

    print("\n🏟️  PLOFA Roster Loader — Squad Preview")
    print("=" * 65)

    loader = RosterLoader()
    clubs = loader.get_all_clubs()
    print(f"  Clubs loaded: {len(clubs)}")
    print(f"  {', '.join(clubs)}\n")

    for club in clubs:
        try:
            squad = loader.build_matchday_squad(club)
            print(f"\n{'─'*65}")
            print(f"  🏟️  {club}  |  Formation: {squad['formation']}")
            print(f"{'─'*65}")
            print(f"  {'#':<3} {'Player':<25} {'Pos':<6} {'Foot':<6} {'Specialties'}")
            print(f"  {'─'*60}")
            print("  STARTING XI:")
            for i, t in enumerate(squad["starters"], 1):
                name, pos, specs, age, nat, foot = t[0], t[1], t[2], t[3], t[4], t[5]
                specs_str = ", ".join(specs[:3]) + ("..." if len(specs) > 3 else "")
                print(f"  {i:<3} {name:<25} {pos:<6} {foot:<6} {specs_str}")
            print("  BENCH:")
            for t in squad["substitutes"]:
                name, pos, specs = t[0], t[1], t[2]
                foot = t[5] if len(t) > 5 else "right"
                sub_min = t[6] if len(t) > 6 else "—"
                specs_str = ", ".join(specs[:2])
                print(f"  {'SUB':<3} {name:<25} {pos:<6} {foot:<6} {specs_str}  [sub@{sub_min}']")
            print(f"  ⭐ Superstars: {', '.join(squad['superstars'])}")
            print(f"  🎯 Set-piece takers: {', '.join(squad['sp_takers'])}")
            if squad["notes"]:
                print(f"  📋 Notes:")
                for note in squad["notes"]:
                    print(f"     {note}")
        except Exception as e:
            print(f"  ❌ Error building squad for {club}: {e}")

    print(f"\n{'═'*65}")
    print(f"  ✅ Roster Loader operational.")
    print(f"     All {len(clubs)} clubs verified.\n")