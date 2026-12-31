"""
PLOFA 26/27 — POSITION ENGINE  (Checkpoint 5)
================================================
position_engine.py

Philosophy:
    Right now, "position" in PLOFA is a LABEL used as a random-draw weight.
    A striker with weight 0.8 in build-up selection is not "unlikely" to
    start a possession sequence from his own third — over 400+ sequences
    a match, he WILL, repeatedly, with no causal reason attached.

    This module gives every player a PERSISTENT SPATIAL STATE:
    a "home" position derived from role + team style + tactical context,
    a "current" position that updates when they touch the ball,
    and a DRIFT step that pulls uninvolved players back toward home
    every minute — modulated by phase, press intensity, defensive line,
    and game state.

    Selection functions (_pick_builder, _pick_receiver, _pick_shooter, etc.)
    don't change their CAUSAL LOGIC. They just stop asking
        "what's this player's position label worth as a weight?"
    and start asking
        "is this player's CURRENT ZONE even plausible for this action?"

    This is not GPS tracking. It's a discretized formation-relative model —
    the same category of system real match-engine games (Football Manager,
    classic FIFA AI) use under the hood. Three layers:

        Layer 1 — PlayerSpatialState   (persistent per-player home/current pos)
        Layer 2 — ZoneGrid             (6x5 coarse pitch grid, StatsBomb-scale)
        Layer 3 — DriftEngine          (causal pull back to home, per minute)

    Nothing here requires new randomness bolted on top. It REPLACES blind
    weighted-by-label picks with weighted-by-(label x zone-plausibility).
"""

from __future__ import annotations
import random
import math
import os
import zlib
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, TYPE_CHECKING
from enum import Enum

from cross_detector import WIDE_CHANNEL_WIDTH, PITCH_X, PITCH_Y, CENTER_Y
from player_state import NeuralStateStore
from tactical_shapes import (
    FormationStance,
    stance_delta_roles,
)
from attack_patterns import (
    AttackPattern,
    pattern_role_deltas,
)
from winger_behavior import (
    WingerRegistry,
    WingerBehaviorEngine,
    LEFT_TOUCHLINE_ANCHOR_Y,
    RIGHT_TOUCHLINE_ANCHOR_Y,
)
from fullback_behavior import (FullbackRegistry, FullbackBehaviorEngine, _attacks_right_advance_gate_x, _attacks_right_overlap_zone_x)
from midfielder_behavior import MidfieldRegistry, MidfielderBehaviorEngine
from striker_behavior import StrikerRegistry, StrikerBehaviorEngine
from block_awareness import HalfSpaceMagnet
from marking import MarkingEngine, MarkAssignment

if TYPE_CHECKING:
    from match_engine import TeamProfile, MatchPhase, GameState


# ─────────────────────────────────────────────
# BALL-CENTRIC ELLIPTICAL WEIGHTING (Checkpoint 20)
# ─────────────────────────────────────────────
# The receive pool is shaped as an anisotropic ellipse anchored on the
# ball and elongated along the axis of play. sigma_along (metres, per
# role) is how far a receiver of that role is still a live option AHEAD
# of the ball; sigma_across (metres) is how far they can be off the ball's
# lateral line. A forward runner 25m upfield is a genuinely valuable
# receive option; a player 25m out to the side is not — the ellipse
# encodes exactly that anisotropy that a plain circular distance falloff
# cannot.
#
# The ellipse centre is shifted a few metres AHEAD of the ball so
# forward runs (through-ball targets) are favoured over lateral/backward
# options — ball-centric space, not just proximity. Because it is only a
# shape PREFERENCE, composition multiplies it into existing label/marking
# weights with a floor: a receiver completely off the ellipse keeps
# ELLIPSE_COMPOSE_FLOOR of their base value, so deliberate half-space
# recycle and drop-in support passes still survive.

ELLIPSE_SIGMA_ALONG: Dict[str, float] = {
    "GK": 18.0, "CB": 20.0, "LB": 24.0, "RB": 24.0,
    "CDM": 24.0, "CM": 28.0, "CAM": 32.0,
    "LW": 36.0, "RW": 36.0, "ST": 36.0, "CF": 34.0,
}
# Checkpoint 21 note — the lateral sigma was widened 9.0 -> 16.0 in an
# earlier pass to make far-flank outlets (LW/RW/LB/RB) viable receiving
# options. That change broke the ellipse preservation guards (a 25m lateral
# runner must stay < 0.1, receiver picks must stay >3:1 ahead of behind), so
# it was reverted: wide delivery is now delivered by receive_option_quality
# (reach + direction + post discipline) and flank_bias_y (the pass is aimed at
# the wide player's home channel), not by a fattened lateral sigma.
# PITCH WIDTH FIX: Increased from 9.0 to 13.0 to allow wider lateral drift
# for receiving, improving touchline usage and reducing center concentration.
ELLIPSE_SIGMA_ACROSS: float = 13.0
# VERTICALITY RE-BALANCE: forward_shift 8 -> 5m. The ellipse is still
# anchored AHEAD of the ball (so through-ball geometry survives and the
# P2 preservation guard holds), but a runner must sit closer to the ball
# line to earn the same receive weight — lateral and backward support
# outlets are no longer doubly-taxed by a long forward anchor.
ELLIPSE_FORWARD_SHIFT: float = 5.0
ELLIPSE_COMPOSE_FLOOR: float = 0.35

# Checkpoint 34 — WIDE FLANK OUTLET.
# A wide player standing within WIDE_OUTLET_CHANNEL_HALF metres of his flank
# anchor (home_y) right now is treated as a standing outlet in
# receive_option_quality() when the ball is central. Without this, the
# ellipse's lateral taper taxes a touchline target ~2.4x (direction ≈ 0.4)
# vs a central option (≈ 0.98), starving the wide channels at the SELECTION
# stage — the ball rarely gets switched wide because wide receivers score
# poorly the moment the ball is central. Lifting the direction floor for a
# genuinely-in-channel wide outlet lets the pass selection reach the touchline
# from a central ball (the delivery code already aims at the touchline band).
WIDE_OUTLET_CHANNEL_HALF: float = 10.0
WIDE_OUTLET_DIRECTION_FLOOR: float = 0.80

# Checkpoint 35 — PITCH-STRETCH RULE.
# Wide roles (LW/RW/LB/RB) are the team's WIDTH PROVIDERS. It is a
# structural duty — a RULE, not a preference — that they stretch the pitch
# when the middle is packed: the winger holds/pushes toward his touchline
# channel so the opposition block has to cover the full 68m, opening the
# central lanes the ball then exploits. The detector is the "spine weight"
# of the live ball: the deeper the ball sits in the central band (18-50m,
# peak 24-44m), the more convincingly the middle is crowded and the harder
# wide players pin the line. Every stretch movement clamps y INSIDE the
# pitch bounds (a stretch never leaves the field of play).
STRETCH_CENTER_LOW: float = 18.0
STRETCH_CENTER_HIGH: float = 50.0
STRETCH_SPINE_PEAK_LO: float = 24.0
STRETCH_SPINE_PEAK_HI: float = 44.0
# Strength additions, scaled by the spine weight (0..1):
STRETCH_DRIFF_BOOST: float = 0.5    # flank-anchor pull in drift_minute
STRETCH_TOUCH_BOOST: float = 0.30   # flank-hold pull in record_touch
STRETCH_TARGET_BOOST: float = 0.30  # off-ball target steer (match_engine)
#
# 2026-10-05 -- RAISED TO 0.55 AND 0.75 AS AN EXPERIMENT, THEN REVERTED.
#
# Measurement (`_diag_wide_target.py`, seed 777, ~140k in-possession samples
# per setting, same live loop):
#
#   boost   in-possession actual distance to the touchline (m)
#    0.30                        15.4
#    0.55                        14.6
#    0.75                        12.1   <- inside the real 3-12 m band
#
# So the knob works and the diagnosis under it is sound. It was reverted
# anyway, because it does not do the thing it was raised to do:
#
#   1. IT DOES NOT FIX THE COLLAPSE. Team width p05 stayed at 4.2-6.6 m and
#      p10 at 16-18 m across all three settings. The user reported a shape
#      that "sometimes collapses into a narrow block", and the collapse is
#      unchanged -- it is a tail event, and a rule that raises the AVERAGE
#      cannot touch a tail.
#      >>> 2026-10-05 CORRECTION: REASONS 1 AND 2 ARE VOID, BOTH NUMBERS. They
#      >>> come from the mispaired separation column of _diag_wide_target.py.
#      >>> _offball_tick_seq is a plain int ATTRIBUTE (match_engine.py:1990),
#      >>> not a method; the probe called it, TypeError was swallowed by the
#      >>> probe's own `except Exception: return -1`, and every wide player
#      >>> collapsed into ONE tick group. The touchline-distance column above
#      >>> is per-player and needs no pairing, so IT STANDS; only the side-
#      >>> to-side separation figures do not.
#      >>> The REASONING survives -- a rule that raises the mean cannot move a
#      >>> tail -- and is now independently supported by _diag_width_gate.py
#      >>> (p90 = 36.5 m: the 45-55 m band is geometrically unreachable, and
#      >>> lifting the median REDUCES the share inside the band). But the
#      >>> measurement offered for it here was not evidence. Do not quote it.
#   2. IT DOES NOT REACH 45-55 m. Median side-to-side separation moved 36.2
#      -> 38.9 m, nowhere near the band.   [VOID -- see correction above.
#      Trustworthy equivalent is the target-side median 30.6 m.]
#   3. IT COSTS REAL FOOTBALL. CK35 is applied AFTER the live run targets
#      (match_engine.py:2835-2843 then :2859), so a higher weight directly
#      undoes the winger's "cut inside" / box-entry run -- measured firing on
#      18% of samples at 24 m off the line. That run layer was wired
#      deliberately (2026-09-29) and is the thing that makes wingers look
#      like wingers.
#
# Trading a deliberate cut for 3 m of average width, while leaving both
# reported symptoms untouched, is a bad trade. The lever is right; the
# magnitude is not the problem. Record kept so the next attempt starts from
# 140k samples of evidence instead of a guess.

# Selection floor lift on top of WIDE_OUTLET_DIRECTION_FLOOR at full spine.
STRETCH_FLOOR_LIFT: float = 0.12
# Hard lateral clamp for wide roles under the rule — inside the pitch,
# a few metres off the ad boards. LB/LW anchor y=6, RB/RW y=62.
STRETCH_CLAMP_LOW: float = 3.0
STRETCH_CLAMP_HIGH: float = 65.0

# Checkpoint 36 — TRIANGLE SUPPORT RULE.
# Midfielders (CDM/CM/CAM) are the team's SHORT-PASSING LINKS: when the team
# holds the ball they must be ABLE to complete a passing triangle — the
# classic third-man shape — both on the wings (near-side CM joining the
# winger + full-back cluster) and in the centre (CM pair split around the
# ball with the CDM pivot behind). Before this checkpoint the live 10 Hz
# machine only compacted midfields 7% toward the ball's y, so the near-side
# CM physically could never reach a wide-support socket. The steer below is
# another TARGET steer (never a position jump), pace-preserving, bounded to
# half-space depth so a CM never pins the touchline like a winger does.
TRI_MIDFIELD_ROLES: tuple = ("CDM", "CM", "CAM")
TRI_WIDE_BAND: float = 18.0         # |ball_y - 34| above this = wide cluster
TRI_HALF_SPACE_MAX: float = 17.0    # near-side support lands <= 17m off centre
TRI_NEAR_ALPHA: float = 0.55        # near-side CM commits to the wing triangle
TRI_FAR_ALPHA: float = 0.15         # far-side CM balance shift (subtle)
TRI_PIVOT_ALPHA: float = 0.25       # CDM slides toward the ball side on wide play
TRI_CENTRAL_ALPHA: float = 0.22     # central-ball triangle spread strength
TRI_SUPPORT_BACK: float = 0.12      # support node sits 12% behind the play
TRI_CENTRAL_CM_OFFSET: float = 8.0  # CM pair split metres around the ball

# Checkpoint 37 — BACK-LINE BUILD-UP DROP (the "third-man" drop-in).
# In-possession between own goal and midfield, the ball-side CB sags toward
# the ball to offer the SHORT back option (a real team's build-out CB steps
# off the line to give the CM a 8-15m receive — otherwise the only reset is
# the 25-40m heave to the keeper). The socket is a TRI-style target steer:
# pace-capped movement, gated to possession + own/middle third, never into
# the six-yard wall.
BACKLINE_DROP_MAX_NX: float = 50.0   # drop engages only inside ~the halfway mark
BACKLINE_DROP_PEAK_NX: float = 30.0  # full strength through the own third
BACKLINE_DROP_MIN_NX: float = 18.0   # socket floor so a CB never hugs the goal line
BACKLINE_DROP_DEPTH: float = 0.30    # sag ~30% of the way back from ball to goal
BACKLINE_DROP_ALPHA: float = 0.55    # steer weight when the drop is fully engaged
BACKLINE_DROP_CENTER: float = 0.30   # socket pulls slightly toward the spine


def pitch_spine_weight(y: float) -> float:
    """Checkpoint 35 — how central/crowded a ball y-coordinate is: 0.0 on
    either touchline, 1.0 inside the 24-44m spine, linear taper through the
    outer 18m/50m edges of the central band. The wide-stretch duty grows
    with this value (0 = ball already wide, no need to stretch)."""
    if y < STRETCH_CENTER_LOW or y > STRETCH_CENTER_HIGH:
        return 0.0
    if y <= STRETCH_SPINE_PEAK_LO:
        return (y - STRETCH_CENTER_LOW) / (STRETCH_SPINE_PEAK_LO - STRETCH_CENTER_LOW)
    if y >= STRETCH_SPINE_PEAK_HI:
        return (STRETCH_CENTER_HIGH - y) / (STRETCH_CENTER_HIGH - STRETCH_SPINE_PEAK_HI)
    return 1.0


def ball_centric_ellipse_weight(
    ball_x: float, ball_y: float,
    player_x: float, player_y: float,
    attacks_right: bool = True,
    sigma_along: float = 26.0,
    sigma_across: float = ELLIPSE_SIGMA_ACROSS,
    forward_shift: float = ELLIPSE_FORWARD_SHIFT,
) -> float:
    """
    2D anisotropic Gaussian centred just AHEAD of the ball, aligned with
    the axis of play. Returns a weight in 0..1.

        u = (player_x - ellipse_centre_x) * dir  (ahead = positive)
        v =  player_y - ellipse_centre_y          (lateral)
        w = exp(-0.5 * ((u / sigma_along)**2 + (v / sigma_across)**2))

    sigma_along > sigma_across makes the equal-weight contours ellipses
    stretched along the pitch: a receiver far ahead of the ball is a
    living option while a receiver equally far out to the side is not.
    """
    dir_x = 1.0 if attacks_right else -1.0
    cx = ball_x + dir_x * forward_shift
    cy = ball_y
    u = (player_x - cx) * dir_x
    v = player_y - cy
    return math.exp(-0.5 * ((u / sigma_along) ** 2 + (v / sigma_across) ** 2))


# ─────────────────────────────────────────────
# LAYER 2 — ZONE GRID
# 6 columns (thirds x2, StatsBomb-style) x 5 rows (channels)
# Pitch: x in [0,105], y in [0,68]
# ─────────────────────────────────────────────

class ZoneGrid:
    """
    A coarse 6x5 zone grid over the pitch.
    Columns (x): 6 bands of ~17.5m each (own goal -> opp goal)
    Rows (y):    5 channels of ~13.6m each (left touchline -> right)

    This is deliberately coarse. We are not modeling continuous physics —
    we're modeling "is this player's role plausible near this piece of play."
    """
    N_COLS = 6
    N_ROWS = 5
    COL_WIDTH = 105.0 / N_COLS   # 17.5
    ROW_HEIGHT = 68.0 / N_ROWS   # 13.6

    COL_NAMES = ["own_def", "own_mid", "own_att", "opp_def", "opp_mid", "opp_att"]
    ROW_NAMES = ["left_wide", "left_half", "central", "right_half", "right_wide"]

    @classmethod
    def zone_of(cls, x: float, y: float) -> Tuple[int, int]:
        col = min(cls.N_COLS - 1, max(0, int(x // cls.COL_WIDTH)))
        row = min(cls.N_ROWS - 1, max(0, int(y // cls.ROW_HEIGHT)))
        return (col, row)

    @classmethod
    def zone_name(cls, x: float, y: float) -> str:
        col, row = cls.zone_of(x, y)
        return f"{cls.COL_NAMES[col]}/{cls.ROW_NAMES[row]}"

    @classmethod
    def zone_center(cls, col: int, row: int) -> Tuple[float, float]:
        return (
            (col + 0.5) * cls.COL_WIDTH,
            (row + 0.5) * cls.ROW_HEIGHT,
        )

    @classmethod
    def col_distance(cls, x1: float, x2: float) -> int:
        """How many column-bands apart are two x-coordinates?"""
        c1, _ = cls.zone_of(x1, 34.0)
        c2, _ = cls.zone_of(x2, 34.0)
        return abs(c1 - c2)


# ─────────────────────────────────────────────
# LAYER 1 — HOME POSITION TEMPLATES
# Formation-relative "resting" coordinates per role.
# These get nudged by team style (defensive_line, width, tempo, directness).
# ─────────────────────────────────────────────

# Base home_x (0-105) and home_y (0-68) per position, NEUTRAL style baseline
BASE_HOME_POSITIONS: Dict[str, Tuple[float, float]] = {
    "GK":  (8.0,  34.0),
    "CB":  (24.0, 34.0),
    # TOUCHLINE FIX: moved from y=10/58 to y=6/62 — 4m closer to each touchline.
    # Fullbacks need to be tight to the line in both build-up and overlap runs.
    "LB":  (26.0, 6.0),
    "RB":  (26.0, 62.0),
    "CDM": (40.0, 34.0),
    "CM":  (52.0, 34.0),
    "CAM": (66.0, 34.0),
    # MODERN WINGERS: home positions pushed into the attacking third.
    # Real EPL / top-5-league wingers (Vini Jr, Saka, Salah, Martinelli)
    # rest HIGH and WIDE — on the touchline in the attacking third, not
    # standing in midfield next to the #10. The middle of the pitch is
    # always full; the winger's home is the flank, 15-20m further forward
    # than the old CAM-adjacent position. This is the single biggest
    # difference between modern wingers and old inside-forwards.
    # TOUCHLINE FIX: moved from y=10/58 to y=6/62 — 4m closer to each touchline.
    # Real EPL wingers operate 2-7m off the line. Old 10/58 kept them in the
    # wide-midfielder corridor. Everything that used these as anchors (carry
    # steering, winger_behavior, band-proximity) now naturally pulls them wider.
    "LW":  (82.0, 6.0),
    "RW":  (82.0, 62.0),
    "ST":  (88.0, 34.0),
    "CF":  (85.0, 34.0),
}

# Spread offsets for multiple players sharing a position label (e.g. 2 CBs)
POSITION_SPREAD_Y: Dict[str, List[float]] = {
    "CB": [-9.0, 9.0, 0.0],
    "CM": [-10.0, 10.0, 0.0],
}


class FormationEngine:
    """
    Computes each player's HOME position from:
        - base role template
        - team style (defensive_line -> shifts everyone's x)
        - width (spreads/narrows y for wide players)
        - directness/tempo (small x nudges)
    This runs ONCE at kickoff per player (and can be recalled if style changes
    mid-match, e.g. a substitution changes team shape).
    """

    @classmethod
    def compute_home(
        cls,
        position: str,
        profile: "TeamProfile",
        slot_index: int = 0,
    ) -> Tuple[float, float]:
        base_x, base_y = BASE_HOME_POSITIONS.get(position, (50.0, 34.0))

        # Defensive line shifts the WHOLE team's baseline forward/back.
        # profile.defensive_line: 0 (deep) -> 1 (high line)
        # Map 0..1 to a -8..+8 shift on x, centered at 0.5 -> no shift.
        line_shift = (getattr(profile, "defensive_line", 0.5) - 0.5) * 16.0

        # Directness / tempo nudge attackers slightly higher, deep players
        # slightly higher too under high tempo/press systems.
        directness = getattr(profile, "directness", 0.5)
        tempo = getattr(profile, "tempo", 0.5)
        press = getattr(profile, "press_intensity", 0.5)

        # High press systems push CDM/CM home positions up (compact block)
        press_shift = (press - 0.5) * 6.0

        x = base_x + line_shift + press_shift
        x = max(4.0, min(101.0, x))

        # Width affects wide players' y (push toward touchline) and
        # narrows/widens fullback y slightly too.
        # TOUCHLINE FIX: Old formula was base_y * (0.6 + width * 0.8) which
        # is INVERTED — at width=1.0 it gave LW home_y=14 (14m from touchline).
        # New formula: width REDUCES distance from touchline. At width=0.5
        # (default) player sits at base_y. At width=1.0 they're 3m closer to
        # touchline; at width=0.0 they're 3m further in. Keeps shape coherent.
        width = getattr(profile, "width", 0.5)
        y = base_y
        if position in ("LW", "LB"):
            # Low y = touchline side. Width pulls TOWARD y=0, not away.
            inward_offset = (0.5 - width) * 6.0   # +3m at width=0, -3m at width=1
            y = base_y + inward_offset
        elif position in ("RW", "RB"):
            # High y = touchline side. Width pulls TOWARD y=68, not away.
            inward_offset = (width - 0.5) * 6.0   # -3m at width=0, +3m at width=1
            y = base_y + inward_offset

        # Spread multiple same-position players (e.g. 2 CBs, 2 CMs)
        spread = POSITION_SPREAD_Y.get(position)
        if spread:
            offset = spread[slot_index % len(spread)]
            y = y + offset

        # TOUCHLINE FIX: widened from max(3.0, min(65.0)) to max(2.0, min(66.0))
        # so wide players can actually be homed near the touchline (y=2-6, y=62-66).
        y = max(2.0, min(66.0, y))
        return (round(x, 1), round(y, 1))


# ─────────────────────────────────────────────
# LAYER 1 — PERSISTENT PER-PLAYER SPATIAL STATE
# ─────────────────────────────────────────────

# ── MEASURED ACTIVITY BANDS (2026-10-17) ───────────────────────────────────
# Di Salvo's published GPS intensity thresholds (the same literature
# `calibrate_gps.py` already cites), so the buckets mean something outside this
# repo rather than being tuned to make a total come out right:
#
#     low intensity     < 2.0 m/s
#     moderate          2.0 - 4.2 m/s
#     high              4.2 - 7.0 m/s  (5.5-7.0 is Di Salvo's "high")
#     sprint           >= 7.0 m/s      (>25.2 km/h)
#
# plus a `standing` band below 0.5 m/s, which had no representation at all
# until 2026-10-17 and which the old template had to INVENT.
ACTIVITY_BAND_EDGES: Tuple[float, ...] = (0.5, 2.0, 4.2, 7.0)
ACTIVITY_BAND_NAMES: Tuple[str, ...] = (
    "standing", "walk", "jog", "running", "sprint")


def activity_band_index(speed_mps: float) -> int:
    """Index into `ACTIVITY_BAND_NAMES` for a measured speed (m/s)."""
    s = float(speed_mps)
    for i, edge in enumerate(ACTIVITY_BAND_EDGES):
        if s < edge:
            return i
    return len(ACTIVITY_BAND_NAMES) - 1


# ── PERSISTENT PLAYER Z (Phase 1, default ON) ────────────────────────────────
# Full vertical player state is active by default. PLOFA_PLAYER_Z=0 restores the
# legacy 2D path (same state values/defaults and same RNG draws in match flow).
PLAYER_Z_FLAG = "PLOFA_PLAYER_Z"
PLAYER_Z_TRUTHY = {"1", "true", "yes", "on"}
PLAYER_Z_FALSY = {"0", "false", "no", "off", ""}
VERTICAL_MODES = {"grounded", "jump_takeoff", "airborne", "landing", "dive", "fallen"}
GRAVITY_MPS2 = 9.81


def player_z_enabled() -> bool:
    """Persistent player z/vz/grounded state enabled (default ON)."""
    raw = os.environ.get(PLAYER_Z_FLAG)
    if raw is None:
        return True
    v = raw.strip().lower()
    if v in PLAYER_Z_FALSY:
        return False
    if v in PLAYER_Z_TRUTHY:
        return True
    return True


def _flag_enabled(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    v = raw.strip().lower()
    if v in PLAYER_Z_TRUTHY:
        return True
    if v in PLAYER_Z_FALSY:
        return False
    return default


def aerial_z_enabled() -> bool:
    # Master enables all unless subflag explicitly set.
    if _flag_enabled("PLOFA_AERIAL_Z", default=False):
        return True
    return player_z_enabled() and os.environ.get("PLOFA_AERIAL_Z") is None


def gk_z_enabled() -> bool:
    if _flag_enabled("PLOFA_GK_Z", default=False):
        return True
    return player_z_enabled() and os.environ.get("PLOFA_GK_Z") is None


def block_z_enabled() -> bool:
    if _flag_enabled("PLOFA_BLOCK_Z", default=False):
        return True
    return player_z_enabled() and os.environ.get("PLOFA_BLOCK_Z") is None


def contact_z_enabled() -> bool:
    # Phase 3: separate gate (default ON; =0 disables).
    return _flag_enabled("PLOFA_CONTACT_Z", default=True)


def vertical_export_enabled() -> bool:
    """Whether vertical state should be written to exports/snapshots."""
    return player_z_enabled() or contact_z_enabled()


# Brief vertical modes return to grounded after their hold time (Phase 3).
VERTICAL_BRIEF_HOLD_S = {
    "fallen": 2.5,
    "landing": 0.6,
    "dive": 1.2,
    "jump_takeoff": 0.4,
}


def normalize_vertical_state(z: float = 0.0, vz: float = 0.0, grounded: bool = True,
                             vertical_mode: str = "grounded", last_support_t: float = 0.0,
                             *, enabled: Optional[bool] = None):
    """Normalize vertical fields. Flag-off path is always grounded zeros."""
    on = player_z_enabled() if enabled is None else bool(enabled)
    if not on:
        return 0.0, 0.0, True, "grounded", 0.0
    z = max(0.0, float(z))
    vz = float(vz)
    mode = str(vertical_mode or "grounded")
    if mode not in VERTICAL_MODES:
        mode = "grounded"
    grounded = bool(grounded) or z <= 1e-9
    if grounded:
        z = 0.0
        vz = 0.0
        if mode not in ("grounded", "fallen", "landing", "dive"):
            mode = "grounded"
    else:
        if mode == "grounded":
            mode = "airborne"
    t = max(0.0, float(last_support_t))
    return z, vz, grounded, mode, t


def reset_vertical_state(state, *, now_s: float = 0.0, enabled: Optional[bool] = None) -> None:
    """Force state to grounded support at current x/y (Phase 1 default)."""
    on = player_z_enabled() if enabled is None else bool(enabled)
    if not on:
        state.z = 0.0
        state.vz = 0.0
        state.grounded = True
        state.vertical_mode = "grounded"
        state.last_support_t = 0.0
        return
    state.z = 0.0
    state.vz = 0.0
    state.grounded = True
    state.vertical_mode = "grounded"
    state.last_support_t = max(0.0, float(now_s))


def sync_vertical_state(state, *, now_s: Optional[float] = None, enabled: Optional[bool] = None) -> None:
    """Clamp/normalize an existing state without changing 2D fields."""
    t = getattr(state, "last_support_t", 0.0) if now_s is None else now_s
    z, vz, grounded, mode, t = normalize_vertical_state(
        getattr(state, "z", 0.0), getattr(state, "vz", 0.0),
        getattr(state, "grounded", True), getattr(state, "vertical_mode", "grounded"),
        t, enabled=enabled)
    state.z, state.vz, state.grounded, state.vertical_mode, state.last_support_t = z, vz, grounded, mode, t


def set_vertical_state(state, *, z: float = 0.0, vz: float = 0.0, grounded: bool = True,
                       vertical_mode: str = "grounded", now_s: Optional[float] = None,
                       enabled: Optional[bool] = None) -> None:
    """Set vertical state (Phase 2 actions). Flag-off forces grounded zeros."""
    t = getattr(state, "last_support_t", 0.0) if now_s is None else now_s
    z, vz, grounded, vertical_mode, t = normalize_vertical_state(
        z, vz, grounded, vertical_mode, t, enabled=enabled)
    state.z, state.vz, state.grounded, state.vertical_mode, state.last_support_t = (
        z, vz, grounded, vertical_mode, t)


def mark_contact_fall(states: dict, player_name: str, *, now_s: float = 0.0,
                      mode: str = "fallen", enabled: Optional[bool] = None) -> None:
    """Phase 3: mark a brief contact/fall state (flag-gated)."""
    on = contact_z_enabled() if enabled is None else bool(enabled)
    if not on or not player_name:
        return
    st = states.get(player_name)
    if st is None:
        return
    # fallen is a grounded contact state (event-resolved); no z lift.
    set_vertical_state(st, z=0.0, vz=0.0, grounded=True, vertical_mode=mode, now_s=now_s, enabled=True)


def recover_vertical_states(states: dict, now_s: float, *,
                            enabled: Optional[bool] = None) -> int:
    """Return expired brief vertical modes (fallen/landing/dive) to grounded.

    Clocked from ``last_support_t``; deterministic; no 2D fields touched.
    Returns the number of states recovered.
    """
    on = vertical_export_enabled() if enabled is None else bool(enabled)
    if not on:
        return 0
    recovered = 0
    for st in states.values():
        mode = str(getattr(st, "vertical_mode", "grounded") or "grounded")
        hold = VERTICAL_BRIEF_HOLD_S.get(mode)
        if hold is None:
            continue
        last = float(getattr(st, "last_support_t", 0.0) or 0.0)
        if float(now_s) - last >= hold:
            set_vertical_state(st, z=0.0, vz=0.0, grounded=True,
                               vertical_mode="grounded", now_s=now_s,
                               enabled=True)
            recovered += 1
    return recovered


@dataclass
class PlayerSpatialState:
    """
    A player's living position record for the match.
    Updated every time they're INVOLVED in an event (touch, duel, etc).
    Drifts back toward home_x/home_y every minute they're NOT involved.
    """
    player_name: str
    position: str
    team: str

    home_x: float
    home_y: float

    current_x: float = field(init=False)
    current_y: float = field(init=False)

    # How far this player is allowed to roam from home before
    # selection weight starts penalizing them. Role + specialty driven.
    drift_tolerance: float = 22.0

    # How well this player reads and covers geometric spaces (0-100).
    # Populated from DNA during initialize_team. Used by midfielder
    # coverage drift to model Enzo/Rice/Pedri style space occupation.
    geometric_awareness: float = 50.0
    # Anticipation (0-100, from DNA MentalAttributes, 2026-10-27): drives
    # the shape-target lead-time so a high-anticipation player shifts his
    # shape toward where the ball WILL be, not where it IS.
    anticipation: float = 60.0

    # Last minute they were actively involved (for staleness checks)
    last_active_minute: int = 0

    # Movement vector (m/min), EMA-smoothed each minute from net drift deltas.
    # Feeds velocity-aware pitch-control influence (Checkpoint 26 wiring).
    velocity_x: float = 0.0
    velocity_y: float = 0.0

    # ── MOVEMENT ACCUMULATORS (real distance, not authored fiction) ──
    # Reset every minute by PositionEngine.pop_minute_activity(). Two
    # separate sources are tracked because they have different meaning:
    #   - touch distance: real ball-involvement movement, sampled at
    #     event resolution (several times/minute for an involved player)
    #   - drift distance: off-ball movement, sampled once per minute
    #     (home pull, shape shift, line cohesion, coverage/space runs,
    #     defensive_block, attacking_crash — all folded into one measured
    #     net delta for that minute, since they all resolve sequentially
    #     before the next snapshot is taken)
    minute_touch_distance: float = 0.0
    minute_touch_count: int = 0
    minute_peak_touch_jump: float = 0.0   # largest single touch-to-touch move this minute
    minute_drift_distance: float = 0.0

    # ── PHYSICS-DERIVED MOVEMENT (from PossessionEpisode trace) ──────
    # These are populated by record_physics_distance() and reset each minute.
    physics_distance_m: float = 0.0
    # ── MEASURED ACTIVITY BANDS (2026-10-17) ─────────────────────────────
    # Time in each activity band, in SECONDS, measured tick by tick from the
    # integrator's own speed. Added because the published `*_seconds` used to
    # be a per-position TABLE (`opta_analytics.BASE_MINUTE_ACTIVITY`) and the
    # table had to INVENT a large standing share: standing time was
    # structurally unmeasurable, because `_record_offball_distance` opened
    # with `if moved <= 0: return`. A player standing at his shape target was
    # discarded before any measurement. Measured on a real match, that threw
    # away 306,504 of 666,476 stepped ticks — 1,533 s per player, 26.6% of a
    # nominal match — which is exactly the hole the table was papering over.
    physics_standing_time_s: float = 0.0
    physics_walk_time_s: float = 0.0
    physics_jog_time_s: float = 0.0
    physics_running_time_s: float = 0.0
    physics_sprint_time_s: float = 0.0
    physics_sprint_count: float = 0.0
    physics_high_speed_sprint_count: float = 0.0
    physics_top_speed_mps: float = 0.0

    # ── WIDE-RUN CONTINUITY (Checkpoint 32b) ──────────────────────
    # A cached run target the player travels toward at a pace-capped rate
    # each minute, so wide runs flow as trajectories instead of snapping.
    # run_mode is one of: None | "byline" | "cut" | "box" | "overlap" |
    # "underlap" | "tuck". top_speed_mpm bounds the per-minute step (m).
    run_target_x: float = 0.0
    run_target_y: float = 0.0
    run_mode: Optional[str] = None
    top_speed_mpm: float = 9.0

    # ── PENDING TOUCH TARGET (Fix 1: physical bodies) ──────────────
    # `touch_at` no longer teleports the man to the event site. It records
    # WHERE he must go; the 10 Hz off-ball integrator in
    # MatchEngine._offball_move_player then sprints him there at his top
    # speed (pace-capped per tick, so he can never exceed ~9 m/s). A snap
    # was the root cause of the 605/1-match teleport audit (70 m in 0.66 s
    # at 64:13 of the broadcast fixture): touch_at belonged to the old
    # per-minute label world; bodies must travel.
    # `pending_ticks` ages the target; it is cleared on arrival or when a
    # set-piece slot takes over, and expires after 600 ticks (60 s) so a
    # blocked target cannot drag a man forever.
    pending_x: Optional[float] = None
    pending_y: Optional[float] = None
    pending_ticks: int = 0

    # ── PERSISTENT VERTICAL STATE (Phase 1, default ON) ────────────────
    # Authoritative player vertical state. Grounded 2D play remains the
    # default; z/vz become active only when the flag is on and an explicit
    # vertical action/path uses them.
    z: float = 0.0
    vz: float = 0.0
    grounded: bool = True
    vertical_mode: str = "grounded"
    last_support_t: float = 0.0

    # ── Fix 4: rate-limited home anchor ───────────────────────────
    # Authored post (stance/pattern/coach) — homes chase this, they do
    # not teleport to it.
    home_target_x: Optional[float] = None
    home_target_y: Optional[float] = None

    def __post_init__(self):
        self.current_x = self.home_x
        self.current_y = self.home_y
        sync_vertical_state(self)

    @property
    def zone(self) -> Tuple[int, int]:
        return ZoneGrid.zone_of(self.current_x, self.current_y)

    @property
    def distance_from_home(self) -> float:
        return ((self.current_x - self.home_x) ** 2 +
                (self.current_y - self.home_y) ** 2) ** 0.5

    def touch_at(self, x: float, y: float, minute: int):
        """Called when this player is the primary/secondary actor of an event.

        Records a sprint target; the integrator travels there at top speed.
        The man is NOT moved here — instant sets are what produced the
        159 m/s teleport audit. Use `teleport_to` for deliberate test/setup
        placement (never called by live engine code)."""
        self.pending_x = max(0.0, min(105.0, x))
        self.pending_y = max(0.0, min(68.0, y))
        self.pending_ticks = 0
        self.last_active_minute = minute

    def teleport_to(self, x: float, y: float, minute: int, now_s: Optional[float] = None):
        """Test/setup-only instant placement. Live engine code must never
        call this: it bypasses the physics integrator and is counted in the
        match's teleport telemetry. Used by tests to arrange scenarios."""
        self.current_x = max(0.0, min(105.0, x))
        self.current_y = max(0.0, min(68.0, y))
        self.pending_x = None
        self.pending_y = None
        self.last_active_minute = minute
        reset_vertical_state(self, now_s=0.0 if now_s is None else now_s)

    def drift_toward_home(self, pull_strength: float = 0.35):
        """
        Pull current position toward home by pull_strength (0-1 fraction
        of the remaining distance covered this tick). Called once per
        minute for players NOT involved in an event that minute.
        """
        self.current_x += (self.home_x - self.current_x) * pull_strength
        self.current_y += (self.home_y - self.current_y) * pull_strength

    def plausibility(self, x: float, y: float) -> float:
        """
        Core of the fix: how plausible is it that THIS player is
        involved in an action happening at (x, y), given where they
        currently/typically are?

        Returns a multiplier in roughly [0.08, 1.35] to apply on top
        of the existing position-label weight in pick_weighted() calls.

        - Very close to current position -> near 1.2-1.35 (they're right there)
        - Within drift_tolerance -> smooth falloff, 1.0 -> 0.4
        - Far beyond tolerance -> heavily suppressed (0.08-0.2), not zero
          (football has outliers: a CB overlapping on a corner, a winger
          tracking back to make a last-ditch tackle — rare, not impossible)
        """
        dist = ((x - self.current_x) ** 2 + (y - self.current_y) ** 2) ** 0.5
        tol = self.drift_tolerance

        if dist <= tol * 0.35:
            return 1.35
        if dist <= tol:
            # Linear falloff from 1.2 down to 0.55 across the tolerance band
            frac = (dist - tol * 0.35) / (tol * 0.65)
            return 1.2 - frac * 0.65
        # Beyond tolerance: exponential-ish suppression, floor at 0.08
        excess = dist - tol
        return max(0.08, 0.55 * (0.5 ** (excess / tol)))


class _ShapeShim:
    """Minimal duck-type for the live off-ball loop.

    The behaviour engines (striker/winger/midfielder) were written against
    PlayerProfile objects and read only ``.name`` and ``.position``. The 10 Hz
    loop has spatial states instead, so it hands them this rather than either
    growing a real player reference into a hot function or teaching the
    engines about PlayerEngine. Same name, same slots, nothing else.
    """

    __slots__ = ("name", "position")

    def __init__(self, name: str, position: str) -> None:
        self.name = name
        self.position = position

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"_ShapeShim({self.name!r}, {self.position!r})"


# ─────────────────────────────────────────────
# POSSESSION LADDER (2026-12-17, OFF by default)
# ─────────────────────────────────────────────
#
# Measured over 252 stored feeds: every position receives within ~15 m of the
# halfway line (CB 45.0, ST 53.4 in the attacking frame; real football is CB
# ~20-40, ST ~75-85).  The occupants are piled around the ball, so the fix is
# to assign each outfield role a SLOT on a ladder measured from the CARRIER,
# not from his home post.  A chain, because progression needs successive men
# 10-20 m apart: a lone striker 30 m away is a low-value far option under the
# freedom-dominant value function, while a near forward option (+12..+22) is
# inside the close network at every step.
#
# The pure geometry lives here so the band table, the clamps and the priority
# collapse are unit-testable with no engine.  `PLOFA_POSSESSION_LADDER=0` is
# the identity arm: every function returns None/{} and the match path never
# calls them.
POSSESSION_LADDER = os.environ.get("PLOFA_POSSESSION_LADDER", "0") in (
    "1", "true", "True")

#: role -> (lo, hi, lateral) offsets from the carrier in the ATTACKING frame
#: (metres; x grows toward the goal being attacked).  From the design table in
#: docs/POSSESSION_LADDER_2026-12-17.md §3.
LADDER_BANDS: Dict[str, Tuple[float, float, bool]] = {
    "CB":  (-18.0, -10.0, False),
    "CDM": (-10.0,  -4.0, False),
    "LB":  ( -6.0,   6.0, True),
    "RB":  ( -6.0,   6.0, True),
    "CM":  (  2.0,  10.0, False),
    "CAM": (  8.0,  16.0, False),
    "LW":  ( 12.0,  22.0, True),
    "RW":  ( 12.0,  22.0, True),
    "ST":  ( 24.0,  34.0, False),
    "CF":  ( 24.0,  34.0, False),
}

#: The chain, top (nearest the goal being attacked) first, with the number of
#: men each rung can hold.  A rung's geometry is its namesake role's band.
LADDER_RUNGS: Tuple[Tuple[str, int], ...] = (
    ("ST", 1), ("CAM", 1), ("CM", 2), ("WING", 2),
    ("FB", 2), ("DM", 1), ("CB", 2),
)

#: Each role's natural rung.  A rung is filled by the closest natural
#: occupant, so a squad without a striker still puts its best man in the top
#: band (the CAM, as a false nine would).
LADDER_NATURAL_RUNG: Dict[str, int] = {
    "ST": 0, "CF": 0, "CAM": 1, "CM": 2, "LW": 3, "RW": 3,
    "LB": 4, "RB": 4, "CDM": 5, "CB": 6,
}

#: Tie-break within one natural rung (lower wins).
LADDER_PRIORITY: Dict[str, int] = {
    "ST": 0, "CF": 1, "CAM": 2, "CM": 3, "LW": 4, "RW": 5,
    "LB": 6, "RB": 7, "CDM": 8, "CB": 9,
}

#: Retained on the ``{name: (blend, tx, ty)}`` return contract.  The engine
#: now substitutes the ladder target as the base in-possession shape target
#: (weight 1.0) instead of adding an additive steer, so the weight is unused
#: by the movement path.
LADDER_BLEND: float = 1.0
#: A band assignment is held until the carrier moves this far.
LADDER_HYSTERESIS_M: float = 6.0
#: Run-speed floor while laddered, the `_box_run` pattern (tgt * 0.72).
LADDER_SPEED_FLOOR: float = 0.72
#: Keep a metre behind the offside line.
LADDER_OFFSIDE_MARGIN_M: float = 1.0
#: Defensive rungs may not be dragged more than this ahead of their post.
LADDER_FORMATION_SLACK_M: float = 30.0
#: Per-rung absolute ceiling in the attacking frame (0 = own goal line).
_LADDER_RUNG_CAP: Dict[int, float] = {
    0: 101.0, 1: 101.0, 2: 101.0, 3: 101.0, 4: 92.0, 5: 70.0, 6: 58.0,
}

# ─────────────────────────────────────────────────────────────────────
# THE THREE LINES (2026-12-20, OFF by default)
# ─────────────────────────────────────────────────────────────────────
# Football shape is three depth rows - a defence line, a midfield line, an
# attacking line - each holding ONE depth and spreading across the width.
# In possession this engine held no lines at all: `_apply_line_cohesion`
# (Checkpoint 6) exists but its only live caller is `defensive_block`, and
# its in-match caller sits in `drift_minute`, which MatchEngine never calls.
# Measured in-possession standing x (seed 123, base-target ladder arm):
#   BACK  CB 38.0 / LB 44.6 / RB 46.1   (8.1 m spread inside ONE line)
#   MID   CDM 48.0 / CM 52.5 / CAM 56.3
#   FRONT RW 65.5 / LW 67.9 / ST 72.9
# and the RB to CDM gap 1.9 m - the lines touch.  A real back four holds
# within ~3-5 m and the gaps between lines are ~10-15 m.
#
# This is a TARGET correction, applied late in `_offball_move_player` (after
# the preference steers, before the constraints), so the visible lines hold
# in the final target.  Lateral coordinates are deliberately untouched: a
# line shares DEPTH, not y - a CB and a striker both playing central is
# correct football, a CB and a striker sharing depth is not.
LINE_DISCIPLINE = os.environ.get("PLOFA_LINE_DISCIPLINE", "0") in (
    "1", "true", "True")
LINE_GROUPS: Dict[str, Tuple[str, ...]] = {
    "BACK": ("CB", "LB", "RB"),
    "MID": ("CDM", "CM", "CAM"),
    "FRONT": ("LW", "RW", "ST", "CF"),
}
LINE_ORDER: Tuple[str, ...] = ("BACK", "MID", "FRONT")
#: Minimum depth gap between two adjacent lines, metres.
LINE_MIN_GAP_M: float = 10.0
#: Pull of a member's target toward his own line's depth.
LINE_COHESION_W: float = 0.35
#: Share of a gap deficit the HIGHER line takes per tick (the lower never
#: retreats with the ball - a back four does not back off to make room).
LINE_GAP_W: float = 0.60


def line_group_of(role: str) -> Optional[str]:
    """The football line a role belongs to, or None (GK and unknowns)."""
    for group, roles in LINE_GROUPS.items():
        if role in roles:
            return group
    return None


def line_target_nx(role: str, nx: float,
                   line_means: Dict[str, float]) -> float:
    """One target's depth after line discipline, in the attacking frame.

    ``line_means`` are the CURRENT line depths (mean attack-frame x of each
    line's members, resolved once per tick by the caller).  The target is
    pulled toward its own line's depth, and when the player's line is the
    HIGHER of two adjacent lines it is pushed forward to keep
    ``LINE_MIN_GAP_M`` between them - which is also the striker pin: the
    front line rises with the midfield instead of drifting back to the ball.
    The lower line is never pushed back.

    Identity when ``LINE_DISCIPLINE`` is off.
    """
    if not LINE_DISCIPLINE:
        return nx
    group = line_group_of(role)
    if group is None or group not in line_means:
        return nx
    own = line_means[group]
    out = nx + (own - nx) * LINE_COHESION_W
    i = LINE_ORDER.index(group)
    if i > 0:
        below = line_means.get(LINE_ORDER[i - 1])
        if below is not None and own - below < LINE_MIN_GAP_M:
            out += (LINE_MIN_GAP_M - (own - below)) * LINE_GAP_W
    return out


# ─────────────────────────────────────────────────────────────────────
# STRIKER PIN (2026-12-20, OFF by default)
# ─────────────────────────────────────────────────────────────────────
# In possession the striker PINS the last line: he holds the shoulder of the
# second-last opponent instead of dropping to link.  The run layer's hold-up
# target is `ball_x - 6` (`striker_behavior.StrikerSpatialProfile
# .hold_up_target`) and fires with `hold_up_instinct * 0.6` whenever the ball
# is outside the final third, which dragged the ST's target - and his receive
# x - back to the ball's depth: measured receive x ST 51.0 vs CB 48.9.
#
# The floor is the highest ONSIDE depth: the second-last opponent (the Law 11
# line, keeper included) or the ball when the ball is ahead of that line,
# minus a one-metre margin.  A run in behind already sits above it and a box
# arrival sits on it.  Out of possession nothing changes (the striker tracks
# back with the block, as the defensive shape already has him do).
STRIKER_PIN = os.environ.get("PLOFA_STRIKER_PIN", "1") in ("1", "true", "True")
STRIKER_PIN_ROLES: Tuple[str, ...] = ("ST", "CF")
STRIKER_PIN_MARGIN_M: float = 1.0
#: A pinned striker is RUNNING to the line, not drifting to it.  The box-run
#: and ladder floors use the same 0.72 share of top speed; without it the
#: target is right and the body never arrives (measured: target high on 37 %
#: of ST ticks, median standing x still 54.5 m, because a 2 m/s jog covers
#: only ~20 m in a 10-15 s possession).
STRIKER_PIN_SPEED_FLOOR: float = 0.72


def striker_pin_target(role: str, tx: float, ty: float, ball_x: float,
                       attacks_right: bool,
                       offside_nx: Optional[float] = None,
                       ) -> Tuple[float, float]:
    """Lift a striker's target to the onside pin depth (attacking frame).

    Identity when ``STRIKER_PIN`` is off or the role is not a striker.
    ``offside_nx`` is the second-last opponent's attack-frame x, resolved
    once by the caller; ``None`` means no line information and the ball's
    own depth is the floor.  Lateral y is never touched.
    """
    if not STRIKER_PIN or role not in STRIKER_PIN_ROLES:
        return tx, ty
    nx = tx if attacks_right else PITCH_X - tx
    ball_nx = ball_x if attacks_right else PITCH_X - ball_x
    line_nx = ball_nx if offside_nx is None else max(ball_nx, offside_nx)
    floor_nx = line_nx - STRIKER_PIN_MARGIN_M
    if nx >= floor_nx:
        return tx, ty
    nx = max(0.0, min(PITCH_X, floor_nx))
    return (nx if attacks_right else PITCH_X - nx), ty


def ladder_band(rung: int) -> Tuple[float, float, bool]:
    """(lo, hi, lateral) for a rung index, clamped into the rung table."""
    key = LADDER_RUNGS[max(0, min(len(LADDER_RUNGS) - 1, int(rung)))][0]
    if key == "WING":
        return LADDER_BANDS["LW"]
    if key == "FB":
        return LADDER_BANDS["LB"]
    if key == "DM":
        return LADDER_BANDS["CDM"]
    return LADDER_BANDS[key]


def assign_ladder(roles: List[str]) -> Dict[int, List[int]]:
    """Assign roster slots to rungs, top-down, one chain.

    ``roles`` is one role string per roster slot (a GK slot is ignored).
    Returns ``{rung_index: [roster index, ...]}``.

    Each rung's capacity is its table capacity, capped by how many men
    naturally belong to it (but never below one): a 4-3-3 with a single CM
    must not let the CM rung swallow a winger, while two CBs still share the
    CB rung.  Rungs are filled top-down, and the best candidate is the one
    whose natural rung is closest - so with no striker the CAM takes the top
    band, exactly as a false nine would.  Leftovers go to the nearest rung
    that still has its full table capacity.
    """
    out: Dict[int, List[int]] = {}
    unassigned = [i for i, r in enumerate(roles)
                  if r and r != "GK" and r in LADDER_NATURAL_RUNG]
    if not unassigned:
        return out
    natural_n: Dict[int, int] = {}
    for i in unassigned:
        nr = LADDER_NATURAL_RUNG[roles[i]]
        natural_n[nr] = natural_n.get(nr, 0) + 1

    for rung, (_, capacity) in enumerate(LADDER_RUNGS):
        if not unassigned:
            break
        cap = min(capacity, max(1, natural_n.get(rung, 0)))
        ranked = sorted(
            unassigned,
            key=lambda i: (abs(LADDER_NATURAL_RUNG.get(roles[i], 6) - rung),
                           LADDER_PRIORITY.get(roles[i], 99), i),
        )
        chosen = ranked[:cap]
        out[rung] = chosen
        unassigned = [i for i in unassigned if i not in chosen]

    for i in unassigned:
        near = sorted(
            range(len(LADDER_RUNGS)),
            key=lambda r: (abs(LADDER_NATURAL_RUNG.get(roles[i], 6) - r),
                           -r),     # a tie drops toward his own goal
        )
        for r in near:
            if len(out.get(r, [])) < LADDER_RUNGS[r][1]:
                out.setdefault(r, []).append(i)
                break
    return {r: v for r, v in out.items() if v}


def ladder_targets(
    carrier_x: float, carrier_y: float, attacks_right: bool, role: str,
    formation_x: Optional[float] = None,
    offside_nx: Optional[float] = None,
    rung: Optional[int] = None,
    home_y: Optional[float] = None,
) -> Optional[Tuple[float, float]]:
    """Pure: one role's ladder target in real pitch coordinates.

    All clamps are in the ATTACKING frame (x measured from the team's own goal
    line), so a mirrored team gets the mirrored answer.  Returns None when the
    ladder is disarmed or the role has no band (GK).
    """
    if not POSSESSION_LADDER:
        return None
    if role == "GK" or role not in LADDER_BANDS:
        return None
    r = LADDER_NATURAL_RUNG.get(role, 6) if rung is None else int(rung)
    lo, hi, lateral = ladder_band(r)
    nx_carrier = carrier_x if attacks_right else PITCH_X - carrier_x
    nx = nx_carrier + (lo + hi) / 2.0

    # Legality: stay on the pitch, behind the offside line, and inside the
    # formation's own envelope for the defensive rungs.
    nx = max(4.0, min(101.0, nx))
    nx = min(nx, _LADDER_RUNG_CAP.get(r, 101.0))
    if formation_x is not None and r >= 4:
        home_nx = formation_x if attacks_right else PITCH_X - formation_x
        nx = min(nx, home_nx + LADDER_FORMATION_SLACK_M)
    if offside_nx is not None and offside_nx > 0.0:
        nx = min(nx, offside_nx - LADDER_OFFSIDE_MARGIN_M)
    nx = max(4.0, min(101.0, nx))

    if lateral:
        y = home_y if home_y is not None else carrier_y
    elif home_y is not None:
        y = 0.65 * home_y + 0.35 * carrier_y
    else:
        y = carrier_y
    y = max(2.0, min(PITCH_Y - 2.0, y))

    tx = nx if attacks_right else PITCH_X - nx
    return (tx, y)


# ─────────────────────────────────────────────
# LAYER 3 — POSITION ENGINE
# Owns all spatial states for both teams. Called by MatchEngine/event_chain.
# ─────────────────────────────────────────────

class PositionEngine:
    """Single source of truth for where everyone is right now.

    Fix 4: homes chase stance posts at this rate per simulated minute
    (they are *targets*, not bodies): a 30 m reshaping push takes ~4
    minutes of spatial travel, as a real team does.

    Fix 2: pace_limited_move() is the continuity clamp's single choke
    point; MAX_TICK_MPS caps every instant write site and counts what
    it strips so teleports become loud data.

    Usage (wired into MatchEngine):
        pe = PositionEngine()
        pe.initialize_team(home_team, home_starters, home_profile)
        pe.initialize_team(away_team, away_starters, away_profile)

        # each minute, before simulating:
        pe.drift_minute(home_team, home_profile, phase, game_state)
        pe.drift_minute(away_team, away_profile, phase, game_state)

        # after an event resolves:
        pe.record_touch(player_name, x, y, minute)

        # inside a pick_weighted() lambda:
        plaus = pe.plausibility_at(player_name, x, y)
        weight = base_label_weight * plaus
    """

    #: Human sprint peak in m/s (36 km/h ≈ 10 m/s); the clamp allows 25%
    #: headroom so elite physics-module athletes are never sliced.
    MAX_TICK_MPS = 12.5

    #: Home anchor travels at this rate per simulated minute (Fix 4):
    #: 8 m/min of match clock ≈ a 5-min reshape from old post to new.
    HOME_RATE_M = 8.0

    def ping(self) -> None:
        """No-progress guard so the class boundary stays greppable."""
        pass

    #: Human sprint peak in m/s (36 km/h ≈ 10 m/s); the clamp allows 25%
    #: headroom so elite physics-module athletes are never sliced.
    MAX_TICK_MPS = 12.5

    #: Home anchor travels at this rate per simulated minute (Fix 4):
    #: 8 m/min of match clock ≈ a 5-min reshape from old post to new.
    HOME_RATE_M = 8.0

    def pace_limited_move(self, state, tx, ty, max_mps, dt, site):
        """Move `state` toward (tx,ty) at at most max_mps for dt seconds.

        Returns metres actually moved. Anything the clamp strips is booked
        into instance telemetry by write site so teleports become loud
        data, not silent replay glitches."""
        max_mps = min(float(max_mps), self.MAX_TICK_MPS)
        cap = max_mps * max(float(dt), 0.0)
        dx, dy = float(tx) - state.current_x, float(ty) - state.current_y
        dist = math.hypot(dx, dy)
        if dist <= 1e-9 or cap <= 0:
            return 0.0
        moved = min(dist, cap)
        stripped = dist - moved
        if stripped > 1e-9:
            self.teleport_events += 1
            self.teleport_suppressed_m += stripped
            self.teleport_by_site[site] = self.teleport_by_site.get(site, 0.0) + stripped
            self.teleport_by_site_n[site] = self.teleport_by_site_n.get(site, 0) + 1
        state.current_x += dx / dist * moved
        state.current_y += dy / dist * moved
        return moved

    def teleport_report(self) -> Dict[str, Any]:
        """Copy of the suppressed-metres ledger, for result metadata."""
        return {
            "events": self.teleport_events,
            "suppressed_m": round(self.teleport_suppressed_m, 1),
            "by_site": {k: round(v, 1) for k, v in
                        sorted(self.teleport_by_site.items(), key=lambda kv: -kv[1])},
            "by_site_n": dict(self.teleport_by_site_n),
        }

    def __init__(self):
        self.states: Dict[str, PlayerSpatialState] = {}   # player_name -> state
        self.team_rosters: Dict[str, List[str]] = {}       # team -> [player_names]
        # POSSESSION LADDER hysteresis: team -> the held chain and the carrier
        # position it was assigned at.  Re-assigned only after a 6 m move.
        self._ladder_hold: Dict[str, Dict[str, Any]] = {}
        self.team_profiles: Dict[str, "TeamProfile"] = {}
        self.team_attacks_right: Dict[str, bool] = {}       # team -> attacks_right
        # ── Fix 2: teleport telemetry (continuity clamp accounting) ────
        # Every instant write site in this engine goes through
        # pace_limited_move(); whatever the clamp strips off is counted here
        # instead of silently vanishing into a 159 m/s replay sample.
        self.teleport_events = 0
        self.teleport_suppressed_m = 0.0
        self.teleport_by_site: Dict[str, float] = {}
        self.teleport_by_site_n: Dict[str, int] = {}
        # ── SYNCHRONOUS MOVE RECORDER (Fix 11) ─────────────────────────
        # `advance_to_slots` runs a multi-second set-piece run-in INSIDE one
        # chain call, so the global clock does not tick and no player sample
        # is written while it happens. On the broadcast that draws as the
        # whole box appearing at once: measured 66 jumps >15 m, the worst a
        # 60 m snap at 158 m/s, all of them corner run-ins. MatchEngine sets
        # this hook so the run-in writes its own trajectory as it goes.
        # Signature: recorder(player_name, absolute_t, x, y).
        self.tick_recorder: Optional[Callable[[str, float, float, float], None]] = None
        # NEURAL STATE (2026-10-22) — the per-player RECURRENT state and the
        # per-team PLAN.  It lives HERE, in a container parallel to
        # `self.states`, for one structural reason: a recurrent state stored
        # on the brain would be shared by every player of a position (the
        # brain instances are cached per POSITION — `brain_integration.
        # _pos_brain_cache`), so the state has to belong to the PLAYER.
        # It is deliberately a SEPARATE container from the spatial state: a
        # minute boundary or a substitution resets position, and it must not
        # silently wipe what the player's brain remembers.
        self.neural_states = NeuralStateStore()
        # Checkpoint 18 — modern winger registry: per-winger spatial profiles
        # (touchline anchor, flank commitment, byline instinct, isolation thirst).
        self.winger_registry: WingerRegistry = WingerRegistry()
        # Checkpoint 32 — modern fullback registry: per-fullback spatial
        # profiles (flank commitment, advance/overlap/underlap/tuck instincts,
        # hold discipline, duel aggression, recovery urgency) built from the
        # fullback DNA archetypes in player_dna.
        self.fullback_registry: FullbackRegistry = FullbackRegistry()
        # Checkpoint 33 — midfielder (CM/CAM) and striker (ST/CF) registries:
        # per-player spatial profiles built from the DNA archetypes in
        # player_dna (box_to_box / deep_playmaker / progressive_midfielder /
        # classic_ten / shadow_striker, and poacher / target_man /
        # complete_striker / deep_lying_striker / speedster_striker).
        self.midfield_registry: MidfieldRegistry = MidfieldRegistry()
        self.striker_registry: StrikerRegistry = StrikerRegistry()
        # Checkpoint 29 — live opponent block shapes, refreshed per minute by
        # MatchEngine after _update_block_shapes(). Consumed by drift_minute's
        # HalfSpaceMagnet integration (in-possession half-space occupation).
        self._block_context: Tuple[Optional[object], Optional[object]] = (None, None)
        # Feature #1/#2 — in-match shape state. Base homes are captured at
        # kickoff; formation stances (score reaction) and attack patterns
        # (identity overloads) are applied as ADDITIVE role deltas on top, so
        # the XI actually takes the chasing/overload/box shape instead of just
        # switching dials. Applied from MatchEngine once per minute.
        self._formation_base_homes: Dict[str, Dict[str, Tuple[float, float]]] = {}
        self._stance_deltas: Dict[str, Dict[str, Tuple[float, float]]] = {}
        self._pattern_deltas: Dict[str, Dict[str, Tuple[float, float]]] = {}
        self._coach_deltas: Dict[str, Dict[str, Tuple[float, float]]] = {}
        self._applied_stance_key: Dict[str, tuple] = {}
        self._applied_pattern: Dict[str, Optional[AttackPattern]] = {}
        self._applied_coach_width: Dict[str, float] = {}
        # Pending set-piece slots; see open_setpiece_window.
        self._setpiece_targets: Dict[str, Tuple[float, float]] = {}
        self._setpiece_remaining_s: float = 0.0

    def set_block_context(self, home_block, away_block) -> None:
        """Refresh the per-minute block shapes used by drift_minute's magnet."""
        self._block_context = (home_block, away_block)

    def initialize_team(self, team_name: str, players: List, profile: "TeamProfile",
                        attacks_right: bool = True):
        """Set up home/current spatial state for every player in a squad.
        
        Args:
            attacks_right: True if this team attacks toward x=105.
                           Away team attacks left (x=0), so their positions are
                           mirrored STRUCTURALLY: both x (direction of attack)
                           and y (wing/back channel), so an away LW/RW holds
                           their team's left/right flank rather than ending up
                           on the swapped side of the pitch.
        """
        self.team_profiles[team_name] = profile
        self.team_attacks_right[team_name] = attacks_right
        self.team_rosters.setdefault(team_name, [])

        slot_counter: Dict[str, int] = {}
        for p in players:
            name = getattr(p, "name", str(p))
            pos = getattr(p, "position", getattr(getattr(p, "dna", None), "position", "CM"))
            slot = slot_counter.get(pos, 0)
            slot_counter[pos] = slot + 1

            home_x, home_y = FormationEngine.compute_home(pos, profile, slot)
            if not attacks_right:
                home_x = 105.0 - home_x
                home_y = 68.0 - home_y
            tol = self._drift_tolerance_for(pos, p)

            self.states[name] = PlayerSpatialState(
                player_name=name, position=pos, team=team_name,
                home_x=home_x, home_y=home_y, drift_tolerance=tol,
                geometric_awareness=self._geometric_awareness_for(p),
                anticipation=self._anticipation_for(p),
                top_speed_mpm=self._pace_mpm_for(p),
            )
            if name not in self.team_rosters[team_name]:
                self.team_rosters[team_name].append(name)

        # Feature #1/#2 — remember the authored shape as the STABLE base for
        # additive in-match stance / attack-pattern home deltas.
        self._capture_base_homes(team_name)
        self._applied_stance_key.pop(team_name, None)
        self._applied_pattern[team_name] = AttackPattern.NONE
        self._coach_deltas[team_name] = {}
        self._applied_coach_width[team_name] = 0.0

        # Checkpoint 18 — register all wingers' spatial profiles (touchline
        # anchor, flank commitment, byline instinct, isolation thirst).
        self.winger_registry.register_team(players)
        # Checkpoint 32 — register all fullbacks' spatial profiles
        # (flank commitment, advance/overlap/underlap/tuck instincts).
        self.fullback_registry.register_team(players)
        # Checkpoint 33 — register midfielders (CM/CAM) and strikers (ST/CF).
        self.midfield_registry.register_team(players)
        self.striker_registry.register_team(players)

    def register_substitute(self, team_name: str, player, profile: "TeamProfile" = None,
                            position: Optional[str] = None):
        """Called when a sub comes on — gives them a fresh home position.

        ``position`` overrides the role the man actually plays. It exists for
        the one case football forces: a keeper coming on for an outfielder
        when he is the only body left on the bench. He plays the role he
        replaced rather than becoming a second keeper, because every keeper
        code path scans the roster and `break`s on the FIRST keeper — so a
        second one is registered and then never moved at all.
        """
        prof = profile or self.team_profiles.get(team_name)
        if prof is None:
            return
        name = getattr(player, "name", str(player))
        pos = position or getattr(player, "position", getattr(getattr(player, "dna", None), "position", "CM"))
        existing_same_pos = sum(
            1 for n in self.team_rosters.get(team_name, [])
            if self.states.get(n) and self.states[n].position == pos
        )
        home_x, home_y = FormationEngine.compute_home(pos, prof, existing_same_pos)
        if not self.team_attacks_right.get(team_name, True):
            home_x = 105.0 - home_x
            home_y = 68.0 - home_y
        tol = self._drift_tolerance_for(pos, player)
        self.states[name] = PlayerSpatialState(
            player_name=name, position=pos, team=team_name,
            home_x=home_x, home_y=home_y, drift_tolerance=tol,
            geometric_awareness=self._geometric_awareness_for(player),
            anticipation=self._anticipation_for(player),
            top_speed_mpm=self._pace_mpm_for(player),
        )
        self.team_rosters.setdefault(team_name, []).append(name)
        # Feature #1/#2 — the sub's home join the base-shape capture so the
        # in-match stance/pattern deltas apply to them like everyone else.
        self._capture_base_homes(team_name)
        self._applied_stance_key.pop(team_name, None)
        # Checkpoint 18 — register the sub's winger profile if they're a winger.
        self.winger_registry.register_player(player)
        # Checkpoint 32 — register the sub's fullback profile if they're a FB.
        self.fullback_registry.register_player(player)
        # Checkpoint 33 — register midfielder / striker profile if applicable.
        self.midfield_registry.register_player(player)
        self.striker_registry.register_player(player)

    # ── FEATURE #1/#2: IN-MATCH SHAPE STATE ────────────────────────────
    # Formation stances (chasing / seeing it out / man down ...) and attack
    # patterns (overloads, box midfield, wing isolation ...) are expressed as
    # ADDITIVE per-role home deltas on TOP of the authored shape. Home anchors
    # feed receiver quality (the pass network), restart snaps, width-stretch
    # steering and delivery aim — so a changed shape genuinely re-shapes the
    # live XI instead of only flipping a dial.

    def _capture_base_homes(self, team_name: str) -> None:
        """Record every current home anchor as the stable authored base."""
        self._formation_base_homes[team_name] = {
            name: (st.home_x, st.home_y)
            for name, st in self.states.items()
            if st.team == team_name
        }

    def apply_formation_stance(
        self,
        team_name: str,
        stance: FormationStance,
        own_red_cards: int = 0,
        avg_stamina: float = 100.0,
        style: Optional[str] = None,
    ) -> bool:
        """Apply a formation stance's role deltas to a team's home anchors.

        Idempotent: returns True only when the composite shape actually
        changed (so the caller can start a reshape animation). Man-down and
        fatigue are stacked modifiers exactly as the dials are (which is why
        they are accepted here alongside the stance).

        `style` is the TeamStyle VALUE string and carries the defensive
        TEMPERAMENT (tactical_shapes.style_defense_deltas) -- who this team
        is when nothing in the scoreline is asking anything of it. It is
        part of the idempotency key because a style change is a shape change;
        omitting it from the key would make the second call a no-op and leave
        the team stuck in the previous style's line."""
        key = (stance, own_red_cards > 0, avg_stamina < 75.0, style)
        if self._applied_stance_key.get(team_name) == key:
            return False
        self._stance_deltas[team_name] = stance_delta_roles(
            stance, own_red_cards=own_red_cards, avg_stamina=avg_stamina,
            style=style,
        )
        self._applied_stance_key[team_name] = key
        self._recompute_homes(team_name)
        return True

    def apply_attack_pattern(
        self, team_name: str, pattern: AttackPattern
    ) -> bool:
        """Apply an attack pattern's role deltas (empty for NONE).

        Idempotent; returns True only when the pattern actually changed.
        A team OOP is given NONE so its shape is the pure defensive stance —
        patterns are possession shapes."""
        if self._applied_pattern.get(team_name) == pattern:
            return False
        self._pattern_deltas[team_name] = pattern_role_deltas(pattern)
        self._applied_pattern[team_name] = pattern
        self._recompute_homes(team_name)
        return True

    # ── COACH WIDTH INSTRUCTIONS (Phase 8 v1: "stay wide" / "tuck in") ──
    # Per-role home deltas in attacking-right normalised space, applied
    # BESIDE stance + pattern deltas. Idempotent on the command value.
    _COACH_WIDTH_DELTAS: Dict[float, Dict[str, Tuple[float, float]]] = {
        1.0: {"LW": (0.0, -2.5), "LB": (0.0, -2.5),
              "RW": (0.0, 2.5), "RB": (0.0, 2.5)},
        -1.0: {"LW": (0.0, 1.5), "LB": (0.0, 1.5),
               "RW": (0.0, -1.5), "RB": (0.0, -1.5)},
        0.0: {},
    }

    def apply_coach_width(self, team_name: str, width_cmd: float) -> bool:
        """Apply the coach's width instruction for a team.

        width_cmd: +1 stay wide, -1 tuck in, 0 none. Idempotent; returns
        True only when the command actually changed."""
        cmd = 1.0 if width_cmd > 0.5 else (-1.0 if width_cmd < -0.5 else 0.0)
        if self._applied_coach_width.get(team_name) == cmd:
            return False
        self._coach_deltas[team_name] = dict(self._COACH_WIDTH_DELTAS[cmd])
        self._applied_coach_width[team_name] = cmd
        self._recompute_homes(team_name)
        return True

    def _recompute_homes(self, team_name: str) -> None:
        """Fix 4: homes chase stance posts at this rate per simulated minute
        (they are *targets*, not bodies): a 30 m reshaping push takes ~4
        minutes of spatial travel, as a real team does.
        """
        base = self._formation_base_homes.get(team_name, {})
        sgn = 1.0 if self.team_attacks_right.get(team_name, True) else -1.0
        sd = self._stance_deltas.get(team_name, {})
        pd = self._pattern_deltas.get(team_name, {})
        cd = self._coach_deltas.get(team_name, {})
        for name, st in self.states.items():
            if st.team != team_name:
                continue
            bx, by = base.get(name, (st.home_x, st.home_y))
            sdx = sd.get(st.position, (0.0, 0.0))
            pdx = pd.get(st.position, (0.0, 0.0))
            cdx = cd.get(st.position, (0.0, 0.0))
            dx = (sdx[0] + pdx[0] + cdx[0]) * sgn
            dy = (sdx[1] + pdx[1] + cdx[1]) * sgn
            want_x = max(4.0, min(101.0, bx + dx))
            want_y = max(2.0, min(66.0, by + dy))
            st.home_target_x = want_x
            st.home_target_y = want_y
            ddx, ddy = want_x - st.home_x, want_y - st.home_y
            gap = math.hypot(ddx, ddy)
            HOME_RATE_M = 8.0
            if gap <= 1e-9:
                continue
            step = min(gap, HOME_RATE_M * 0.6)
            st.home_x += ddx / gap * step
            st.home_y += ddy / gap * step

    @staticmethod
    def _drift_tolerance_for(position: str, player) -> float:
        """Wider roaming license for creative/wide roles, tighter for CBs/GK."""
        base = {
            "GK": 12.0, "CB": 16.0, "LB": 24.0, "RB": 24.0,
            "CDM": 20.0, "CM": 26.0, "CAM": 28.0,
            "LW": 26.0, "RW": 26.0, "ST": 22.0, "CF": 24.0,
        }.get(position, 22.0)

        specs = []
        if hasattr(player, "dna"):
            specs = getattr(player.dna, "specialties", []) or []
        elif hasattr(player, "specialties"):
            specs = player.specialties or []

        if "box_box" in specs or "engine" in specs:
            base *= 1.25
        if "inverted" in specs or "inverted_fullback" in specs:
            base *= 1.15
        if "anchor_man" in specs or "no_nonsense_cb" in specs or "sweeper_cb" in specs:
            base *= 0.85
        return round(base, 1)

    @staticmethod
    def _geometric_awareness_for(player) -> float:
        """Read geometric_awareness from DNA MentalAttributes (0-100)."""
        mental = getattr(getattr(player, "dna", None), "mental", None)
        if mental is not None:
            val = getattr(mental, "geometric_awareness", None)
            if val is not None:
                return max(0.0, min(100.0, val))
        return 50.0

    @staticmethod
    def _anticipation_for(player) -> float:
        """Read anticipation from DNA MentalAttributes (0-100).

        Used by ``_offball_move_player`` for shape-target lead-time
        prediction (2026-10-27).
        """
        mental = getattr(getattr(player, "dna", None), "mental", None)
        if mental is not None:
            val = getattr(mental, "anticipation", None)
            if val is not None:
                return max(0.0, min(100.0, float(val)))
        return 60.0

    @staticmethod
    def _pace_mpm_for(player) -> float:
        """Top sprint speed in metres per simulation-minute (pace 50→~6.5, 95→~13).

        Bounds the per-minute run-step so wide runners travel at a
        realistic rate instead of teleporting (Checkpoint 32b continuity).
        """
        phys = getattr(getattr(player, "dna", None), "physical", None)
        pace = getattr(phys, "pace", 65.0) if phys is not None else 65.0
        return max(16.0, min(40.0, 14.0 + (pace - 50.0) / 45.0 * 26.0))

    # ── LIVE UPDATES ──────────────────────────────────────────

    def record_touch(self, player_name: str, x: Optional[float], y: Optional[float], minute: int):
        """Update a player's current position after they're involved in an event."""
        if x is None or y is None:
            return
        state = self.states.get(player_name)
        if state:
            # Fix 1: physical travel is banked by the integrator, not here.
            # The touch banks zero metres at this instant (no movement yet);
            # the sprint to the pending target books real metres as it runs,
            # so totals stay comprehensive without double-counting.
            start_x, start_y = state.current_x, state.current_y
            state.touch_at(x, y, minute)
            # ── CHECKPOINT 21d: WIDE-ROLE FLANK HOLD ON TOUCH ──────
            # `touch_at` plants the player exactly where the ball event put
            # him. If the ball keeps cycling through the central channel,
            # a winger/fullback gets yanked off his touchline on EVERY touch
            # and the team collapses into the middle (the original complaint).
            # Pull any wide player back onto his flank channel on touch —
            # scaled by flank commitment so a touchline hugger holds harder
            # than an inverted inside-forward. Bounded: only fires when the
            # touch has dragged the player >FLANK_HOLD_TRIGGER_M OFF his
            # flank channel, so an on-flank touch is tracked exactly
            # (preservation contract) and the pull always moves y TOWARD
            # home_y, never away. The x stays at the ball (he IS at the
            # ball); only the lateral placement is anchored.
            # Checkpoint 34: trigger narrowed 6.0 -> 3.0. Wingers were
            # equilibrating ~8m off the line (peak receptions at y≈14 vs a
            # home anchor at y=6) because any reception landing 3-6m infield
            # was tracked exactly and pinned the half-space equilibrium in
            # place. Snapping at >3m instead drags the reception band back
            # toward the touchline.
            # CHECKPOINT 21d (adapted for Fix 1): the flank pull steers the
            # pending sprint target, never the current body. Only fires when
            # the pending target lies >3 m off the flank channel; the x stays
            # at the ball, only the lateral placement is anchored.
            FLANK_HOLD_TRIGGER_M = 3.0
            if state.position in ("LB", "RB", "LW", "RW"):
                anchor_y = state.home_y
                pending_y = state.pending_y if state.pending_y is not None else state.current_y
                if abs(anchor_y - pending_y) > FLANK_HOLD_TRIGGER_M:
                    pull = 0.35
                    if state.position in ("LW", "RW"):
                        wp = self.winger_registry.get(player_name)
                        if wp is not None:
                            pull = 0.40 + 0.35 * wp.flank_commitment
                    pull = min(0.95, pull + STRETCH_TOUCH_BOOST * pitch_spine_weight(pending_y))
                    state.pending_y = max(
                        STRETCH_CLAMP_LOW, min(STRETCH_CLAMP_HIGH,
                        pending_y + (anchor_y - pending_y) * pull))
            # Fix 1: physical travel is banked by the integrator, not here.
            # The touch banks zero metres at this instant (no movement yet);
            # the sprint to the pending target books real metres as it runs,
            # so totals stay comprehensive without double-counting.
            # (Flank hold above already steered the pending target; the GK
            # anchor clamps the pending target's x to the own third.)
            self._anchor_gk_pending(state)

            # Finalize the real distance covered by this touch event.
            # Under Fix 1 the touch itself covers 0 m (travel is integrated);
            # count the involvement, but never the geometry of the jump.
            state.minute_touch_count += 1

    # ── PENDING SET-PIECE TARGET WINDOW (2026-10-02) ───────────────────────
    #
    # A set piece is the one situation where a player's target is NOT a function
    # of the ball and his shape anchor. During a corner the box arrangement IS
    # the position: a centre-back's job is to stand between his man and the
    # goal, which is 20 m from his shape anchor and 30 m from where the shape
    # layer would otherwise pull him.
    #
    # Without this, giving a corner any elapsed time makes things WORSE — the
    # integrator integrates toward `home_anchor + ball compaction`, which sits
    # OUTSIDE the box, so players jog away from their slot for the whole
    # jostling period. The window is opened by the set-piece chain and consumed
    # by the integrator itself (`tick_setpiece`), so no caller has to remember
    # to close it and an exception mid-chain cannot leave it stuck on.
    # How far off his assigned mark a player actually ends up after a
    # run into a crowded box. Real arrivals miss the chalk by a metre or
    # two because the man is jostling, being held and still adjusting.
    # Zero was measurably wrong: a player parked exactly on his slot is
    # standing on the ball's destination, so `resolve_aerial_delivery`
    # scores him at ~0 arrival and no marker can beat him. Corner aerial
    # duels resolved 8/8 and 15/15 to the attack before this.
    SET_PIECE_ARRIVAL_ERROR_M = 1.8
    # Ceiling for the same reason: `SET_PIECE_ARRIVED_M` is 3.0, and a
    # player who overshoots by more than that is NOT in the box.
    SET_PIECE_ARRIVAL_ERROR_MAX_M = 2.4
    SET_PIECE_ACTIVE: bool = True

    # ── Synchronous-window bookkeeping (Fix 11c) ──────────────────
    # A player whose motion for a clock window has ALREADY been integrated
    # inside the chain (`advance_to_slots`). `_absorb_motion` takes and clears
    # this so the post-chain integrator covers those same seconds exactly
    # once -- otherwise the run-in and the integrator each simulate the full
    # window, booking two runs' distance and writing two contradictory
    # position streams for the same timestamps.
    def note_synchronous_move(self, player_name: str,
                              t0: float, t1: float) -> None:
        self.__dict__.setdefault("_sync_moves", {})[player_name] = (
            float(t0), float(t1))

    def take_synchronous_moves(self) -> Dict[str, Tuple[float, float]]:
        return self.__dict__.pop("_sync_moves", None) or {}

    def advance_to_slots(self, targets: Dict[str, Tuple[float, float]],
                         seconds: float,
                         exclude: Optional[set] = None,
                         clock_start: Optional[float] = None,
                         arrival_jitter: bool = True) -> float:
        """RUN the named players to their slots over `seconds`. Returns metres.

        Synchronous, because the delivery it precedes is resolved in the same
        call: a set-piece window opened for the post-chain integrator cannot
        influence the header it was opened for. See the module note on the
        ordering defect.

        Speed eases in and out -- a man does not accelerate from a standing
        start to a sprint inside one tick, and he decelerates into his slot
        rather than oscillating through it, because the target is re-read from
        the same table on every step.
        """
        import math as _m

        exclude = exclude or set()
        # While still running, settle onto the mark at this tolerance; the
        # arrival residual below decides where he finishes.
        SETTLE_GAP_M = 0.4
        budget = max(0.0, float(seconds))
        step_dt = 0.1
        steps = max(1, int(round(budget / step_dt)))
        total = 0.0
        for pname, (gx, gy) in (targets or {}).items():
            if pname in exclude:
                continue
            st = self.states.get(pname)
            if st is None or st.current_x is None or st.current_y is None:
                continue
            top = float(getattr(st, "physics_top_speed_mps", 0.0) or 0.0)
            if top <= 1.0:
                # Not yet measured by the physics layer this minute, so fall
                # back to the engine's own band: a corner run-in is a sprint,
                # not the 1.5-1.9 m/s shape-holding trot.
                top = 6.0
            top = min(max(top, 3.0), 7.5)
            # The arrival residual: where he actually finishes relative to the
            # mark. One draw per player, so a full box does not draw 13
            # numbers and silently shift the whole match's random stream
            # twice. It is applied to the MARK, before the run -- not to the
            # body afterwards (Fix 11c). A post-hoc overwrite could disagree
            # with the trajectory this loop had just recorded, and before
            # Fix 11b it could put a man who never covered the ground onto
            # his slot anyway (measured: 47.8 m in 0.60 s).
            _gx_off = random.gauss(0.0, self.SET_PIECE_ARRIVAL_ERROR_M / 1.8)
            _gy_off = random.gauss(0.0, self.SET_PIECE_ARRIVAL_ERROR_M / 1.8)
            _off = _m.hypot(_gx_off, _gy_off)
            if _off > self.SET_PIECE_ARRIVAL_ERROR_MAX_M:
                _sc = self.SET_PIECE_ARRIVAL_ERROR_MAX_M / _off
                _gx_off *= _sc
                _gy_off *= _sc
            if not arrival_jitter:
                # A wall is an ORDERED GEOMETRY, not a jostle: the men must
                # stand shoulder to shoulder on the line the blocker envelope
                # was computed from. The draws above are still taken so the
                # random stream does not depend on which kind of set piece ran.
                _gx_off = _gy_off = 0.0
            gx, gy = gx + _gx_off, gy + _gy_off
            cx, cy = float(st.current_x), float(st.current_y)
            travelled = 0.0
            sprint_s = 0.0
            #: Sprint CREDITS from the shared bout machine, summed over this
            #: player's run-in. This used to be a flat `1` for anybody who
            #: moved and `1` for anybody who ever exceeded 5.5 m/s, which is
            #: not a bout at all: a 3 m step into the box scored the same as a
            #: 40 m sprint. See `advance_sprint_bout` -- same rule as off-ball
            #: movement and on-ball traces (sustained >= 1.0 s, real recovery).
            sprint_inc = 0.0
            hi_inc = 0.0
            _rec = (self.tick_recorder
                    if clock_start is not None else None)
            for _si in range(steps):
                dx, dy = gx - cx, gy - cy
                dist = _m.hypot(dx, dy)
                # Stop short of the mark by a realistic residual rather than
                # driving to the coordinate exactly. See the class docstring:
                # parking a man exactly on the ball's destination makes every
                # corner aerial unwinnable for the defence, and the error is a
                # property of the man's arrival, not of his team.
                _ex = _m.hypot(cx - gx, cy - gy)
                if _ex <= SETTLE_GAP_M:
                    break
                # ease in over the first 40% of a second and out inside 2 m
                v = top
                if travelled < top * 0.4:
                    v = top * max(0.35, travelled / max(top * 0.4, 1e-6))
                if dist < 2.0:
                    v = min(v, dist / 0.4)
                adv = min(v * step_dt, dist)
                cx += dx / dist * adv
                cy += dy / dist * adv
                travelled += adv
                if _rec is not None:
                    # Record where the body actually passed, on the global
                    # clock, so a synchronous run-in is drawn as a run.
                    _rec(pname, float(clock_start) + (_si + 1) * step_dt,
                         cx, cy)
                if v >= 5.5:
                    sprint_s += step_dt
                _si, _hi = self.advance_sprint_bout(pname, v, step_dt)
                sprint_inc += _si
                hi_inc += _hi
            if travelled <= 0.0:
                # Standing at the mark is still a tick of the bout's life.
                self.advance_sprint_bout(pname, 0.0, step_dt)
            # Where he actually got to. No overwrite: if he could not cover
            # the ground inside `seconds`, he is short of the mark -- and the
            # broadcast must show that, not the mark.
            st.current_x, st.current_y = cx, cy
            if clock_start is not None:
                # This window's motion has now been integrated HERE, inside
                # the chain. `_absorb_motion` advances the clock over the same
                # seconds afterwards, so it must not integrate this man a
                # second time: doing so booked two runs' distance in one
                # window and wrote two contradictory position streams for the
                # same timestamps (measured: 42.5 m in the run-in plus 12 m
                # of drift, and a 45 m disagreement between them).
                self.note_synchronous_move(pname, float(clock_start),
                                           float(clock_start) + budget)
            if travelled <= 0.0:
                continue
            total += travelled
            self.record_physics_distance(
                pname, distance_m=travelled, duration_s=budget,
                speed_mps=travelled / max(budget, 1e-6),
                sprint_time_s=sprint_s, sprint_count=sprint_inc,
                high_speed_sprint_count=hi_inc,
                top_speed_mps=top)
        return total

    def open_setpiece_window(self, targets: Dict[str, Tuple[float, float]],
                             seconds: float) -> None:
        """Hold these targets for `seconds` of integrated off-ball time."""
        if not self.SET_PIECE_ACTIVE:
            return
        self._setpiece_targets = dict(targets or {})
        self._setpiece_remaining_s = max(0.0, float(seconds))

    def setpiece_target(self, player_name: str
                        ) -> Optional[Tuple[float, float]]:
        """The pending slot for this player, or None if he is free."""
        if self._setpiece_remaining_s <= 0.0:
            return None
        return self._setpiece_targets.get(player_name)

    def arrived_setpiece_players(self,
                              max_gap_m: float = 3.0) -> set:
        """Names of pending-slot holders who actually got there.

        Measured against the slot, not the goal: a player is 'in the box'
        only if he reached the position he was assigned. Measured in 12
        corners, 62% of assignments arrived and 26% were still >15 m
        away at the cross -- and those men are genuinely not in the duel.
        """
        if self._setpiece_remaining_s <= 0.0:
            return set()
        import math as _m
        got = set()
        for name, (gx, gy) in self._setpiece_targets.items():
            st = self.states.get(name)
            if st is None or st.current_x is None or st.current_y is None:
                continue
            if _m.hypot(gx - float(st.current_x),
                       gy - float(st.current_y)) <= max_gap_m:
                got.add(name)
        return got

    def tick_setpiece(self, seconds: float) -> None:
        """Consume the window. Called by the integrator with the time it ran."""
        if self._setpiece_remaining_s <= 0.0:
            return
        self._setpiece_remaining_s -= max(0.0, float(seconds))
        if self._setpiece_remaining_s <= 0.0:
            self._setpiece_targets = {}

    def setpiece_active(self) -> bool:
        return self._setpiece_remaining_s > 0.0

    def set_piece_place(self, player_name: str, x: float, y: float,
                        minute: int):
        """Place a player for a SET PIECE, honoured verbatim.

        `record_touch` is the right call for a ball touch: after planting the
        player it applies the wide-role flank hold (Checkpoint 21d) and the
        goalkeeper's own-box anchor, because in open play a winger who is
        dragged 20 m infield genuinely has drifted off his flank.

        Those corrections are WRONG for a wall. A wall is an ordered
        geometric arrangement, and measured on 3 real matches the corrections
        quietly dismantled it: 13 of 14 walls were wider than the men in them
        could possibly produce (expected 1.65 m of face for 4 men, measured up
        to 40.5 m), and individual men ended up 3.0 m and 4.0 m from the ball
        when the wall distance is 9.15 m. The men were being pulled to their
        shape anchors after being placed, so the blocker set handed to
        `resolve_shot` was a scatter of bodies rather than a screen.

        So this writes the position EXACTLY, and still books the displacement
        into `minute_touch_distance` so the distance-covered accounting stays
        honest — a man who jogs 20 m to the wall has covered 20 m, and hiding
        that would just move the lie to a different column.
        """
        if x is None or y is None:
            return
        state = self.states.get(player_name)
        if not state:
            return
        start_x, start_y = state.current_x, state.current_y
        # Deliberate exception to Fix 1: a free-kick wall is a geometric
        # arrangement handed to resolve_shot in the same call, so the men
        # must actually be there — teleport_once, booked honestly.
        state.teleport_to(x, y, minute)   # exact write, clamped to the pitch
        jump = ((state.current_x - start_x) ** 2 +
                (state.current_y - start_y) ** 2) ** 0.5
        state.minute_touch_distance += jump
        state.minute_touch_count += 1
        if jump > state.minute_peak_touch_jump:
            state.minute_peak_touch_jump = jump

    def _anchor_gk_pending(self, state: PlayerSpatialState) -> None:
        """Fix 1 sibling of `_anchor_gk_in_own_box`: clamp the pending
        sprint target's x to the keeper's own third instead of the body.
        The body then travels to a legal socket under the integrator."""
        if state.position != "GK" or state.pending_x is None:
            return
        attacks_right = self.team_attacks_right.get(state.team, True)
        if attacks_right:
            state.pending_x = max(0.0, min(28.0, state.pending_x))
        else:
            state.pending_x = max(77.0, min(105.0, state.pending_x))

    def _anchor_gk_in_own_box(self, state: PlayerSpatialState):
        """Keep a goalkeeper's live position inside his own defensive third.

        A keeper is the permanent overload anchor of build-up — he may step
        out of the box to receive a short back-pass, but he NEVER follows the
        play upfield. `record_touch` plants the keeper wherever the ball was,
        so without this anchor a sweeper keeper who receives a midfield reset
        gets dragged to x≈90+ and then becomes a release-valve target 95m
        from his own goal (absurd 90m "back-passes" to a keeper in the
        opponent's box). Clamp to the defensive third: the keeper stays a
        short, real back-pass away.
        """
        if state.position != "GK":
            return
        attacks_right = self.team_attacks_right.get(state.team, True)
        lo, hi = (0.0, 28.0) if attacks_right else (77.0, 105.0)
        legal = max(lo, min(hi, state.current_x))
        excess = abs(state.current_x - legal)
        if excess <= self.GK_RECALL_STEP_M:
            state.current_x = legal
            return
        # Fix 12: too far out to snap. A hard clamp here wrote a 33 m jump
        # into one 0.1 s sample (measured 80:34, Keano Walsh 61.0 -> 28.0 with
        # y unchanged). Send him back by RUNNING: the pending target is served
        # by the 10 Hz integrator at top speed, which covers 33 m in ~5 s of
        # the dead phase. Football-wise this is also the truth -- a keeper
        # caught upfield has to get back, he does not blink home.
        state.pending_x = legal
        state.pending_y = state.current_y
        state.pending_ticks = 0
        state.current_x += (self.GK_RECALL_STEP_M if legal > state.current_x
                            else -self.GK_RECALL_STEP_M)

    #: Largest keeper-anchor correction applied as an instant write. Anything
    #: beyond this becomes a recall run (see `_anchor_gk_in_own_box`).
    GK_RECALL_STEP_M: float = 1.0

    # ── MOVEMENT ACCOUNTING (real distance / sprint data) ──────────
    #
    # Off-ball movement (drift_minute, defensive_block, attacking_crash)
    # happens across several separate method calls per minute in
    # match_engine.py's per-minute loop, each mutating current_x/current_y
    # internally in multiple places (home pull, flank pull, forward
    # anchor, line cohesion, coverage runs, space runs). Rather than
    # instrumenting every internal += site individually — fragile, easy
    # to miss one, easy to double-count — the caller brackets the WHOLE
    # off-ball movement phase with a before/after snapshot diff. This
    # measures the true net distance each player moved that minute from
    # every off-ball source combined, with zero risk of missing a site.

    def enforce_gk_anchor(self, team_name: str) -> int:
        """Re-apply the goalkeeper's own-box anchor to every keeper on a team.

        `_anchor_gk_in_own_box` only runs inside `record_touch`, so it covers
        the one path that plants a keeper at the ball. It does NOT cover the
        dozens of off-ball shape writes that mutate `current_x` directly
        (`drift_minute`, `defensive_block`, the press pulls, the run targets),
        and a keeper written upfield by any of those is never pulled back.

        Measured on a real match: 168 of 325 keeper position writes in a
        single match landed at x >= 40, peaking at 80-105, i.e. the keeper
        spent most of the match at the far end of the pitch. That is a
        PRE-EXISTING hole — the anchor was simply never applied on those
        paths — but the foul-awarded free kick (match_engine) gives it many
        more chances to bite, because every restart runs the off-ball phase
        again with the ball deep in the defending third.

        Enforcing it as a single invariant at the end of the off-ball phase is
        the right shape of fix: it is one choke point instead of ~30 write
        sites, and it cannot be bypassed by a shape rule added later. A
        keeper may step out to receive a back-pass (the anchor allows
        x <= 28) but never follows play upfield.

        Returns the number of keepers clamped, so a caller can assert on it.
        """
        n = 0
        for name in self.team_rosters.get(team_name, []):
            st = self.states.get(name)
            if st is None or getattr(st, "position", "") != "GK":
                continue
            before = st.current_x
            self._anchor_gk_in_own_box(st)
            if st.current_x != before:
                n += 1
        return n

    def snapshot_positions(self, team_name: str) -> Dict[str, Tuple[float, float]]:
        """Capture each player's current (x, y) — call BEFORE the
        drift_minute / defensive_block / attacking_crash sequence."""
        return {
            name: (self.states[name].current_x, self.states[name].current_y)
            for name in self.team_rosters.get(team_name, [])
            if name in self.states
        }

    # EMA smoothing for the velocity E-field feed (0.6 = strong current-minute weight)
    _VELOCITY_EMA_ALPHA: float = 0.6

    def accumulate_drift_from_snapshot(
        self, team_name: str, before: Dict[str, Tuple[float, float]]
    ):
        """Diff current positions against a prior snapshot and add the
        real net distance moved to each player's minute_drift_distance.
        Also folds the signed delta into the player's velocity EMA, so the
        motion-aware pitch control field sees stable movement vectors.
        Call AFTER drift_minute / defensive_block / attacking_crash have
        all run for this team this minute."""
        a = self._VELOCITY_EMA_ALPHA
        for name, (px, py) in before.items():
            state = self.states.get(name)
            if state is None:
                continue
            dx, dy = state.current_x - px, state.current_y - py
            dist = (dx * dx + dy * dy) ** 0.5
            state.minute_drift_distance += dist
            state.velocity_x = (1 - a) * state.velocity_x + a * dx
            state.velocity_y = (1 - a) * state.velocity_y + a * dy

    #: ── SPRINT BOUTS: one definition, three feeders ─────────────────
    #: A sprint is a SUSTAINED effort followed by a RECOVERY, not a crossing
    #: of a line. Three different code paths credit sprints — the off-ball
    #: integrator, the on-ball episode trace, and set-piece travel — and before
    #: 2026-11-01 each had its own rule: the off-ball counter assigned a
    #: cooldown it never read, the episode trace counted segments with no
    #: memory across episodes, and the set-piece path credited a flat `1` to
    #: every player who moved. The same winger could therefore be credited 3
    #: sprints for one run, and was.
    #:
    #: Everything now goes through :meth:`advance_sprint_bout`, so the numbers
    #: mean the same thing wherever they come from. The band edges are Di
    #: Salvo's published GPS thresholds, as elsewhere in this file.
    SPRINT_MPS = 7.0            # >= 25.2 km/h
    HI_SPRINT_MPS = 8.5         # >= 30.6 km/h
    SPRINT_MIN_S = 1.0          # sustained before a bout counts
    HI_SPRINT_MIN_S = 0.5
    SPRINT_RECOVERY_S = 5.0     # below threshold before the next can count
    HI_RECOVERY_S = 3.0
    SPEED_EMA_TAU_S = 0.3       # one noisy tick cannot start a bout

    def advance_sprint_bout(self, player_name: str, speed_mps: float,
                            dt: float = 0.1) -> Tuple[float, float]:
        """Feed one movement sample. Returns ``(sprint_inc, hi_inc)``.

        State is per player and persists ACROSS episodes, which is the point:
        a run does not stop being a sprint because the possession chain ended.
        An earlier version counted per episode and restarted from zero each
        time, so a winger carrying through four short chains collected four
        sprints for one continuous burst.

        The speed is EMA-smoothed first so a single noisy tick cannot start a
        bout. The sustained window ACCUMULATES across fragments and is reset
        only by a full recovery window below the threshold -- requiring one
        unbroken second of high speed discarded every fragmented effort the
        engine actually produces (measured: 16 of 28 players with sprint time
        and zero bouts). The bout still counts once per cluster, so chattering
        across the line cannot stack sprints.
        """
        if dt <= 0.0:
            return 0.0, 0.0
        store = self.__dict__.setdefault("_sprint_bout", {})
        st = store.get(player_name)
        if st is None:
            st = store[player_name] = {
                "ema": 0.0, "hi_ema": 0.0,
                "acc_s": 0.0, "hi_acc_s": 0.0,
                "in": False, "hi_in": False,
                "below_s": self.SPRINT_RECOVERY_S,
                "hi_below_s": self.HI_RECOVERY_S,
            }

        a = 1.0 - math.exp(-dt / self.SPEED_EMA_TAU_S)
        speed_mps = max(0.0, float(speed_mps))
        st["ema"] += a * (speed_mps - st["ema"])
        st["hi_ema"] += a * (speed_mps - st["hi_ema"])

        inc = 0.0
        hi = 0.0

        # ── ACCUMULATE THE SUSTAINED WINDOW, DO NOT RESET IT ────────────
        # This used to zero `run_s` on the FIRST tick below the threshold, so
        # the 1.0 s window could only be reached by one unbroken second of
        # high speed. The engine's locomotion does not arrive that way: a man
        # is flushed from 7.2 m/s to 6.8 and back by a target flip inside a
        # single chase, so the effort is real but never unbroken. Measured in
        # Hartwell 2-2 Thornfield (seed 42): 16 of 28 players recorded sprint
        # TIME and zero bouts, e.g. Tavish Crane 46.7 s, Finn Larsson 39.7 s,
        # Kwame Asante 35.3 s -- all fragments shorter than the window.
        #
        # So the window accumulates across fragments and is reset only by a
        # genuine RECOVERY (a full `SPRINT_RECOVERY_S` below the threshold).
        # The bout is still counted ONCE per cluster (`in`), so chattering
        # across the line cannot stack sprints -- that defect is what this
        # method was written for, and it stays fixed.
        if st["ema"] >= self.SPRINT_MPS:
            st["below_s"] = 0.0
            st["acc_s"] += dt
            if st["acc_s"] >= self.SPRINT_MIN_S and not st["in"]:
                inc = 1.0
                st["in"] = True
        else:
            st["below_s"] += dt
            if st["below_s"] >= self.SPRINT_RECOVERY_S:
                st["acc_s"] = 0.0
                st["in"] = False

        if st["hi_ema"] >= self.HI_SPRINT_MPS:
            st["hi_below_s"] = 0.0
            st["hi_acc_s"] += dt
            if st["hi_acc_s"] >= self.HI_SPRINT_MIN_S and not st["hi_in"]:
                hi = 1.0
                st["hi_in"] = True
        else:
            st["hi_below_s"] += dt
            if st["hi_below_s"] >= self.HI_RECOVERY_S:
                st["hi_acc_s"] = 0.0
                st["hi_in"] = False

        return inc, hi

    def record_physics_distance(
        self,
        player_name: str,
        distance_m: float = 0.0,
        duration_s: float = 0.0,
        speed_mps: float = 0.0,
        walk_time_s: float = 0.0,
        jog_time_s: float = 0.0,
        sprint_time_s: float = 0.0,
        standing_time_s: float = 0.0,
        running_time_s: float = 0.0,
        sprint_count: float = 0.0,
        high_speed_sprint_count: float = 0.0,
        top_speed_mps: float = 0.0,
    ) -> None:
        """
        Accumulate physics-derived movement stats from PossessionEpisode trace.

        These are additive with the existing touch/drift accumulators and
        are reset each minute by pop_minute_activity().

        TIME IS BANDED BY SPEED, ONCE, HERE. The band edges are Di Salvo's
        published GPS thresholds — the same literature `calibrate_gps.py`
        already cites for its sprint band — so the buckets mean something
        outside this repo:

            standing   < 0.5 m/s
            walking    0.5 - 2.0 m/s   (Di Salvo "low intensity", <2.0)
            jogging    2.0 - 4.2 m/s
            running    4.2 - 7.0 m/s   (Di Salvo "high", 5.5-7.0)
            sprinting >= 7.0 m/s       (Di Salvo >25.2 km/h = 7.0 m/s)

        The per-band times passed in by a caller are added verbatim FIRST,
        then `duration_s` is banded from `speed_mps` -- so a caller that
        already knows the band (the episode trace) is never double-counted,
        because it passes `duration_s=0.0`.
        """
        state = self.states.get(player_name)
        if state is None:
            return
        state.physics_distance_m += float(distance_m)
        duration_s = max(0.0, float(duration_s))
        speed_mps = max(0.0, float(speed_mps))
        state.physics_standing_time_s += max(0.0, float(standing_time_s))
        state.physics_walk_time_s += max(0.0, float(walk_time_s))
        state.physics_jog_time_s += max(0.0, float(jog_time_s))
        state.physics_running_time_s += max(0.0, float(running_time_s))
        state.physics_sprint_time_s += max(0.0, float(sprint_time_s))
        if duration_s > 0.0:
            band = ACTIVITY_BAND_NAMES[
                activity_band_index(speed_mps)]
            setattr(state, f"physics_{band}_time_s",
                    getattr(state, f"physics_{band}_time_s") + duration_s)
        state.physics_sprint_count += float(sprint_count)
        state.physics_high_speed_sprint_count += float(high_speed_sprint_count)
        if float(top_speed_mps) > state.physics_top_speed_mps:
            state.physics_top_speed_mps = float(top_speed_mps)

    def pop_minute_activity(self, player_name: str) -> Dict[str, float]:
        """
        Return this minute's real movement summary for a player and reset
        the accumulators for the next minute.

        Fields:
            distance_touch  — real distance covered via ball-involvement
                               events this minute (multiple samples/minute
                               for an involved player).
            distance_drift  — real net off-ball distance this minute
                               (home pull + shape + line cohesion +
                               coverage/space runs + defensive_block +
                               attacking_crash, one measured delta).
            distance_total  — sum of the two; this player's true distance
                               covered this minute.
            touches         — how many ball-involvement events they had.
            peak_touch_jump — largest single touch-to-touch displacement,
                               a burst-intensity signal for sprint
                               classification (a big single jump between
                               two touches implies fast movement between
                               them, unlike a slow accumulation).
            physics_distance_m: true distance from physics trace.
            physics_standing_time_s — MEASURED seconds at < 0.5 m/s.
            physics_walk_time_s     — MEASURED seconds 0.5-2.0 m/s.
            physics_jog_time_s      — MEASURED seconds 2.0-4.2 m/s.
            physics_running_time_s  — MEASURED seconds 4.2-7.0 m/s.
            physics_sprint_time_s   — MEASURED seconds >= 7.0 m/s.
              Band edges are Di Salvo's published GPS thresholds. The five
              together are the raw material for the published activity
              seconds -- which used to be authored from a per-position table
              because standing time did not exist as a measurement at all.
            physics_sprint_count          — sprint segments from physics trace.
            physics_high_speed_sprint_count — high-speed sprint segments.
            physics_top_speed_mps         — max observed speed from physics trace.
        """
        state = self.states.get(player_name)
        if state is None:
            return {
                "distance_touch": 0.0, "distance_drift": 0.0,
                "distance_total": 0.0, "touches": 0, "peak_touch_jump": 0.0,
                "physics_distance_m": 0.0,
                "physics_standing_time_s": 0.0,
                "physics_walk_time_s": 0.0,
                "physics_jog_time_s": 0.0,
                "physics_running_time_s": 0.0,
                "physics_sprint_time_s": 0.0,
                "physics_sprint_count": 0.0,
                "physics_high_speed_sprint_count": 0.0,
                "physics_top_speed_mps": 0.0,
            }
        out = {
            "distance_touch": round(state.minute_touch_distance, 2),
            "distance_drift": round(state.minute_drift_distance, 2),
            "distance_total": round(state.minute_touch_distance + state.minute_drift_distance, 2),
            "touches": state.minute_touch_count,
            "peak_touch_jump": round(state.minute_peak_touch_jump, 2),
            "physics_distance_m": round(state.physics_distance_m, 2),
            "physics_standing_time_s": round(state.physics_standing_time_s, 3),
            "physics_walk_time_s": round(state.physics_walk_time_s, 3),
            "physics_jog_time_s": round(state.physics_jog_time_s, 3),
            "physics_running_time_s": round(state.physics_running_time_s, 3),
            "physics_sprint_time_s": round(state.physics_sprint_time_s, 3),
            "physics_sprint_count": round(state.physics_sprint_count, 1),
            "physics_high_speed_sprint_count": round(state.physics_high_speed_sprint_count, 1),
            "physics_top_speed_mps": round(state.physics_top_speed_mps, 2),
        }
        state.minute_touch_distance = 0.0
        state.minute_touch_count = 0
        state.minute_peak_touch_jump = 0.0
        state.minute_drift_distance = 0.0
        state.physics_distance_m = 0.0
        state.physics_standing_time_s = 0.0
        state.physics_walk_time_s = 0.0
        state.physics_jog_time_s = 0.0
        state.physics_running_time_s = 0.0
        state.physics_sprint_time_s = 0.0
        state.physics_sprint_count = 0.0
        state.physics_high_speed_sprint_count = 0.0
        state.physics_top_speed_mps = 0.0
        return out

    # Line groupings for Checkpoint 6 team-shape cohesion
    DEFENSIVE_LINE_POSITIONS = {"CB", "LB", "RB"}
    MIDFIELD_LINE_POSITIONS = {"CDM", "CM", "CAM"}

    # Checkpoint 6.1 — role-scaled attacking/defensive shape swing. Real
    # fullbacks/wingers swing 25-35m+ of depth between attacking and
    # defending shape; a CB or holding mid barely moves at all. The old
    # flat ±3.5/-3.0 applied identically to all 11 players understated
    # exactly the role (RB/LB) where this shape difference matters most.
    # Scale is relative to the base shape_shift magnitude computed in
    # drift_minute(); 1.0 = the old flat behaviour for that position.
    SHAPE_SHIFT_SCALE: Dict[str, float] = {
        "GK": 0.15, "CB": 0.45,
        "LB": 1.45, "RB": 1.45,
        "CDM": 0.75, "CM": 0.95, "CAM": 1.10,
        "LW": 1.30, "RW": 1.30,
        "ST": 0.80, "CF": 0.80,
    }

    # Checkpoint 31 — deterministic role/third ball-proximity bands while
    # in possession. Defenders protect the line as the ball advances,
    # midfielders offer a passing tier, and the front line gets closer only
    # in the final third. Values are metres from the ball.
    BALL_PROXIMITY_BANDS_BY_THIRD: Dict[str, Dict[str, tuple]] = {
        "defensive": {
            "CB": (8.0, 12.0), "LB": (10.0, 15.0), "RB": (10.0, 15.0),
            "CDM": (9.0, 13.0), "CM": (11.0, 15.0),
            "LW": (22.0, 30.0), "RW": (22.0, 30.0),
            "ST": (28.0, 36.0), "CF": (26.0, 34.0),
        },
        "middle": {
            "CB": (16.0, 22.0), "LB": (16.0, 23.0), "RB": (16.0, 23.0),
            "CDM": (12.0, 16.0), "CM": (14.0, 18.0),
            "LW": (18.0, 25.0), "RW": (18.0, 25.0),
            "ST": (20.0, 28.0), "CF": (18.0, 26.0),
        },
        "attacking": {
            "CB": (30.0, 40.0), "LB": (25.0, 35.0), "RB": (25.0, 35.0),
            "CDM": (18.0, 24.0), "CM": (20.0, 27.0),
            "LW": (12.0, 18.0), "RW": (12.0, 18.0),
            "ST": (10.0, 16.0), "CF": (10.0, 16.0),
        },
    }

    def drift_minute(
        self,
        team_name: str,
        profile: "TeamProfile",
        phase,          # MatchPhase
        game_state_gd: int = 0,   # this team's goal difference perspective
        minute: int = 0,
        in_possession: bool = False,
        ball_x: Optional[float] = None,
        ball_y: Optional[float] = None,
        opponent_players: Optional[List] = None,
        danger_level: float = 0.0,
    ):
        """
        Called once per minute per team. Every player NOT touched THIS
        minute drifts back toward home. Home itself can shift slightly
        based on phase/game-state (chasing a goal late -> push CBs' home up)
        AND, as of Checkpoint 6, on whether the team currently holds
        possession — an attacking shape (whole team shifted forward,
        compact) vs. a defensive shape (dropped off, compact deeper block).
        Line cohesion (back four / midfield three moving as a unit) is
        applied afterward so real team shape emerges, not just 11
        independent home markers drifting in isolation.
        """
        phase_name = getattr(phase, "value", str(phase))

        # Checkpoint 33b — CONTINUITY CLAMP snapshot. Capture each player's
        # position at the start of this minute so we can enforce a realistic
        # per-minute displacement cap at the end (no player may "teleport"
        # more than his top sprint speed allows in one tick), for EVERY
        # position and EVERY state — not just committed runs.
        _start_snap = {
            n: (s.current_x, s.current_y)
            for n, s in self.states.items() if s is not None
        }

        # Dynamic home shift: losing late -> whole team's home_x nudges forward.
        # Winning late (protecting) -> home_x nudges back (compact/defend).
        chase_shift = 0.0
        if game_state_gd <= -1 and phase_name in ("final_push", "added_time", "peak_intensity"):
            chase_shift = 5.0 if game_state_gd == -1 else 8.0
        elif game_state_gd >= 2 and phase_name in ("final_push", "added_time"):
            chase_shift = -4.0

        # Checkpoint 6 — attacking vs defensive team shape: in possession,
        # the whole team's home baseline shifts forward (compact, higher
        # block, supporting the ball). Out of possession, it drops back
        # into a defensive shape. This is a SEPARATE, additive shift from
        # the game-state chase_shift above — a team losing late AND out of
        # possession both push forward and drop back is a real contradiction
        # a real team doesn't have (they're either pressing high to win it
        # back, which IS captured by press_intensity's pull_strength below,
        # or they have it and push on) so we don't double-apply; possession
        # shape is the dominant signal, chase_shift adds urgency on top.
        #
        # Checkpoint 6.1: this used to be one flat number applied to all 11
        # players. Scaled per-position below (SHAPE_SHIFT_SCALE) so a
        # fullback/winger genuinely swings shape while a CB/CDM barely does.
        base_shape_shift = 3.5 if in_possession else -3.0

        # ── CHECKPOINT 25: BALL-SIDE SQUEEZE WHEN DEFENDING ──────────
        # Below the defensive_block danger threshold the unit still shifts
        # laterally toward the ball every minute, graded by danger — real
        # defensive shape "slides across with the ball" continuously, not
        # only when a live threat forces it. Excludes wing anchors (LW/RW/
        # LB/RB) so the squeeze never fights the touchline anchoring.
        # Checkpoint 31b — CAM joined: the #10 must track the ball laterally
        # when defending too, not stand frozen on his home marker.
        BALL_SQUEEZE_POSITIONS = ("GK", "CB", "CDM", "CM", "CAM")
        squeeze_max = 0.30
        squeeze_shift = (
            squeeze_max * max(0.0, min(1.0, danger_level / 100.0))
            if (not in_possession and ball_y is not None) else 0.0
        )

        press_pull = 0.45 + getattr(profile, "press_intensity", 0.5) * 0.15
        attacks_right = self.team_attacks_right.get(team_name, True)

        # Checkpoint 29 — the OPPONENT's block this team orbits when in
        # possession. Home attacks right → opponent is the away team →
        # away_block (mirrored for the away side), same rule the pass
        # selection layer uses.
        opp_block = None
        if in_possession:
            ctx_home_block, ctx_away_block = self._block_context
            opp_block = ctx_away_block if attacks_right else ctx_home_block

        for name in self.team_rosters.get(team_name, []):
            state = self.states.get(name)
            if state is None:
                continue

            player_shape_shift = base_shape_shift * self.SHAPE_SHIFT_SCALE.get(state.position, 1.0)
            effective_home_x = state.home_x + chase_shift + player_shape_shift

            # ── CHECKPOINT 30: FORWARD BUILD-UP DROP ───────────────────
            # A real forward is not a static tower. When the team builds from
            # the back he drops into the half-space to receive, creating a
            # passing lane and pulling a defender out of shape. The drop is
            # baked into effective_home_x so the normal drift pull naturally
            # moves him there — no extra post-pass override needed.
            if (
                in_possession
                and ball_x is not None
                and state.position in ("LW", "ST", "RW")
            ):
                if attacks_right:
                    if ball_x < 38.0:
                        effective_home_x = min(effective_home_x, 58.0 if state.position == "ST" else 62.0)
                    elif ball_x < 62.0:
                        effective_home_x = min(effective_home_x, 66.0 if state.position == "ST" else 70.0)
                else:
                    if ball_x > 67.0:
                        effective_home_x = max(effective_home_x, 47.0 if state.position == "ST" else 43.0)
                    elif ball_x > 43.0:
                        effective_home_x = max(effective_home_x, 39.0 if state.position == "ST" else 35.0)

            effective_home_x = max(4.0, min(101.0, effective_home_x))
            effective_home_y = state.home_y

            # ── CHECKPOINT 31: MEDIAN BALL-PROXIMITY BAND ───────────
            # In possession, radially adjust the anchor so its distance
            # from the ball sits inside the position's median band. The
            # drift then converges there naturally instead of fighting
            # a separate correction force.
            if (
                in_possession
                and ball_x is not None and ball_y is not None
                and state.position in self.BALL_PROXIMITY_BANDS_BY_THIRD["middle"]
            ):
                effective_home_x, effective_home_y = (
                    self._band_adjusted_anchor(
                        state, effective_home_x, effective_home_y,
                        ball_x, ball_y, attacks_right,
                    )
                )

            if state.last_active_minute == minute:
                # Checkpoint 6.1 fix: this used to be a hard `continue` —
                # a player touched almost every minute (a classic
                # overlapping RB) was PERMANENTLY exempt from the
                # attacking/defensive shape correction, since his position
                # was driven entirely by raw touch coordinates and the
                # shape signal never got a chance to apply across however
                # many consecutive minutes he stayed heavily involved.
                # Real touch data stays authoritative — we still don't
                # override where the ball genuinely was this minute — but
                # a small blend toward the current shape target keeps him
                # from silently drifting out of sync with his own line's
                # shape while he remains heavily involved.
                touched_pull = press_pull * 0.25
                state.current_x += (effective_home_x - state.current_x) * touched_pull
                continue

            # Temporarily drift toward the (possibly shifted) home
            state.current_x += (effective_home_x - state.current_x) * press_pull
            state.current_y += (effective_home_y - state.current_y) * press_pull

            # Checkpoint 25 — slide the block laterally toward the ball.
            if squeeze_shift > 0.0 and state.position in BALL_SQUEEZE_POSITIONS:
                state.current_y += (ball_y - state.current_y) * squeeze_shift

        # ── CHECKPOINT 18: MODERN WINGER FLANK + FORWARD ANCHORING ──
        # Wingers are touchline-hugging flank attackers, NOT drifting #10s.
        # The middle of the pitch is always full — a #10 owns that space —
        # and a winger who drifts inside leaves his flank open and crowds
        # his own teammates. After the generic home drift, pull any winger
        # who has drifted out of their flank channel back toward their
        # touchline anchor. The pull strength scales with how far they've
        # drifted and their flank commitment (from DNA).
        #
        # CRITICAL: we also anchor the winger FORWARD along x. A modern
        # winger's home is in the attacking third (x≈82), so when they
        # drift back into midfield (x<70) they get pulled forward again.
        # This is what stops them from becoming a second #10.
        #
        # Checkpoint 21c — fullbacks get the same flank treatment: they are
        # the width on the defensive side of the pitch. When a fullback has
        # drifted into the half-space, pull them back onto their touchline
        # channel (out of possession they may tuck in a little to defend the
        # half-space, hence the weaker pull).
        for name in self.team_rosters.get(team_name, []):
            state = self.states.get(name)
            if state is None or state.position not in ("LB", "RB", "LW", "RW"):
                continue
            # Checkpoint 21e — the flank pull is anchored on the FORMATION
            # home_y, never on the position name. For a team attacking LEFT
            # the "LW" stands on the right side of the pitch (home_y is
            # mirrored), and a name-based anchor would drag him back across
            # midfield — the original cause of wide players crossing in the
            # middle. home_y is always the correct touchline channel.
            flank_drift = abs(state.current_y - state.home_y)
            if state.position in ("LW", "RW"):
                winger_profile = self.winger_registry.get(name)
                commitment = winger_profile.flank_commitment if winger_profile is not None else 0.85
            else:
                # Checkpoint 32 — DNA-driven: a defensive_fullback snaps
                # back to his channel harder than an inverted_fullback,
                # who tolerates being infield during build-up.
                fb_profile = self.fullback_registry.get(name)
                commitment = fb_profile.flank_commitment if fb_profile is not None else 0.75
            if flank_drift > 8.0:
                pull = (0.45 if in_possession else 0.30) * (0.5 + commitment * 0.5)
            elif flank_drift > 4.0:
                pull = (0.30 if in_possession else 0.20) * (0.5 + commitment * 0.5)
            else:
                pull = 0.12
            # Checkpoint 35 — PITCH-STRETCH RULE: when the live ball sits on
            # the central spine the wide player's flank hold is a DUTY, not
            # a drift habit — boost the anchor pull by the spine weight so
            # he re-asserts the touchline while the middle is packed, and
            # clamp the result inside the pitch.
            pull *= 1.0 + STRETCH_DRIFF_BOOST * (
                pitch_spine_weight(ball_y) if ball_y is not None else 0.0
            )
            state.current_y += (state.home_y - state.current_y) * pull
            state.current_y = max(
                STRETCH_CLAMP_LOW, min(STRETCH_CLAMP_HIGH, state.current_y)
            )

            # ── FORWARD X-ANCHOR ────────────────────────────────────
            # In possession, a winger who has drifted back toward midfield
            # (x < 70 for attacking-right, x > 35 for attacking-left) is
            # pulled FORWARD toward their attacking-third home. This is the
            # key fix that stops wingers from becoming #10s — they must
            # stretch the pitch HIGH and WIDE, not drop into midfield.
            attacks_right = self.team_attacks_right.get(team_name, True)
            if in_possession:
                if attacks_right:
                    if state.current_x < 70.0:
                        forward_pull = 0.25 + (70.0 - state.current_x) / 70.0 * 0.20
                        state.current_x += (state.home_x - state.current_x) * forward_pull
                else:
                    if state.current_x > 35.0:
                        forward_pull = 0.25 + (state.current_x - 35.0) / 70.0 * 0.20
                        state.current_x += (state.home_x - state.current_x) * forward_pull
                # Checkpoint 24 — byline retreat. Carries and runs can push a
                # winger onto the goal line (x≈100+), and since nothing ever
                # pulled him back, he CAMPED there — every disposal from the
                # corner flag is a cross/cutback by definition, which is what
                # inflated winger cross counts to 20-30/match. A real winger
                # operates from the cutback station (5-15m off the line):
                # beyond x≈94 he drifts back toward it.
                if state.position in ("LW", "RW"):
                    if attacks_right and state.current_x > 94.0:
                        state.current_x -= (state.current_x - 90.0) * 0.35
                    elif not attacks_right and state.current_x < 11.0:
                        state.current_x += (15.0 - state.current_x) * 0.35

        # ── FRONTLINE TRACKING-BACK OUT OF POSSESSION ─────────────
        # Wingers and strikers are not parked in the final third when the
        # team is defending. Out of possession they retreat toward the
        # midfield band so the frontline stays connected to the rest of
        # the shape instead of becoming isolated islands.
        if not in_possession:
            for name in self.team_rosters.get(team_name, []):
                state = self.states.get(name)
                if state is None or state.position not in ("LW", "ST", "RW"):
                    continue
                if attacks_right:
                    if state.current_x <= 65.0:
                        continue
                    target_x = 62.0 if state.position == "ST" else 65.0
                    pull = 0.20 if state.position == "ST" else 0.25
                else:
                    if state.current_x >= 40.0:
                        continue
                    target_x = 43.0 if state.position == "ST" else 40.0
                    pull = 0.20 if state.position == "ST" else 0.25
                state.current_x += (target_x - state.current_x) * pull

        # ── CHECKPOINT 32: FULLBACK ADVANCE / TUCK / RECOVER ──────
        # Consume the FullbackBehaviorEngine so overlaps, underlaps and
        # inverted tucks actually HAPPEN in the drift, instead of the
        # profiles sitting unused in the registry. In possession, when the
        # ball is live on (or near) his flank, the fullback may take an
        # outside overlap, an inside underlap, or — inverted FB in build-up
        # — step into the midfield pocket. Out of possession, if the ball is
        # turned over behind him on his flank, he sprints back (recovery).
        for name in self.team_rosters.get(team_name, []):
            state = self.states.get(name)
            if state is None or state.position not in ("LB", "RB"):
                continue
            fb_profile = self.fullback_registry.get(name)
            if fb_profile is None:
                continue
            # A fullback who was just involved this minute keeps his touch
            # coordinates authoritative (same rule as the winger forward
            # anchor above).
            if state.last_active_minute == minute:
                continue
            anchor_y = state.home_y

            if in_possession:
                # Continuous overlap/underlap/tuck runs are now handled by
                # _wide_run_step (pace-capped + shape-aware) at the end of
                # drift_minute, so they flow as trajectories instead of
                # snapping here.
                continue
            else:
                # Recovery: caught upfield, ball behind on his flank.
                if ball_x is None or ball_y is None:
                    continue
                if FullbackBehaviorEngine.should_recovery_sprint(
                        fb_profile, state.current_x, state.current_y,
                        ball_x, ball_y, attacks_right, anchor_y=anchor_y):
                    state.current_x += (state.home_x - state.current_x) * 0.30
                    state.current_y += (state.home_y - state.current_y) * 0.30

        # Checkpoint 31 — median ball-proximity bands: applied INSIDE the
        # drift below by radially adjusting each CDM/CM/LB/RB anchor so the
        # ordinary home drift itself converges inside the band (a post-hoc
        # nudge always lost to the much stronger home pull).

        # Checkpoint 6 — line cohesion: apply AFTER individual drift so
        # defensive/midfield lines pull toward their own line-mates' average
        # position, representing a back four/midfield three shifting as a
        # unit rather than each player being an independent dot anchored
        # only to their own personal home position.
        self._apply_line_cohesion(team_name)

        # Checkpoint 27 — formation graph physics: one spring iteration over
        # neighbor-pair edges (CB-CB, CDM-CM, flank pairs...) so pairs move
        # as coordinated units, plus min-separation repulsion so team-mates
        # don't cluster. Defending tightens springs (block as a unit);
        # attacking loosens them so runners can break shape.
        self._graph_relaxation(team_name, in_possession)

        # ── CHECKPOINT 29: HALF-SPACE MAGNET (post-cohesion) ─────────
        # Applied AFTER line cohesion and graph relaxation because both
        # average midfielders back toward their line's center — which
        # washed the magnet out when it was folded into the drift target
        # (A/B: half-space occupancy unchanged). Blending the live
        # position here lets the orbital web's NODES sit in the
        # half-space channels the pass-selection layer aims at.
        if in_possession and opp_block is not None:
            self._apply_half_space_magnet(team_name, opp_block)

        # Checkpoint 6.2 — midfield geometric coverage (Enzo/Rice/Pedri):
        # in possession, midfielders with high geometric_awareness drift
        # to cover vacant half-spaces when teammates are isolated.
        if in_possession:
            self._midfielder_geometric_coverage(team_name, minute=minute)

            # Checkpoint 31b — #10 pocket roaming: the CAM's home already
            # sits where the ball usually is, so the proximity band has
            # nothing to correct for him; give him an explicit roaming
            # behaviour one tier ahead of the carrier instead.
            if ball_x is not None and ball_y is not None:
                self._cam_pocket_roam(
                    team_name, ball_x, ball_y,
                    self.team_attacks_right.get(team_name, True), minute,
                )

            # Checkpoint 19 — attacker space runs (ST/LW/RW/GK):
            # in possession, attackers with high geometric_awareness run
            # into space away from markers, modelling elite forwards who
            # "understand space" and make intelligent off-ball movements.
            if ball_x is not None and ball_y is not None:
                self._attacker_space_run(
                    team_name, ball_x, ball_y,
                    def_players=opponent_players or [],
                    position_engine=self,
                    attacks_right=self.team_attacks_right.get(team_name, True),
                    minute=minute,
                )

            # Checkpoint 32b — continuous, shape-aware wide runs (wingers +
            # fullbacks) replace the old per-minute positional snap with a
            # cached run target travelled at a pace-capped rate, bending off
            # opponent pressure (counter-press awareness).
            self._wide_run_step(
                team_name, minute, ball_x, ball_y,
                self.team_attacks_right.get(team_name, True),
                opponent_players or [],
            )

            # Checkpoint 33 — continuous, shape-aware midfield + striker runs.
            self._midfield_run_step(
                team_name, minute, ball_x, ball_y,
                self.team_attacks_right.get(team_name, True),
                opponent_players or [],
                opp_block=opp_block,
            )
            self._striker_run_step(
                team_name, minute, ball_x, ball_y,
                self.team_attacks_right.get(team_name, True),
                opponent_players or [],
            )

            # Checkpoint 31c — the role/third proximity target is the final
            # in-possession positional authority. Role-specific run choices
            # may choose the route in a future layer, but they must not move
            # these roles outside their calibrated distance from the ball.
            self._enforce_ball_proximity_targets(
                team_name, ball_x, ball_y,
                self.team_attacks_right.get(team_name, True),
                start_positions=_start_snap,
                minute=minute,
            )

        else:
            # Checkpoint 33c — OUT-OF-POSSESSION midfield. The engine's
            # press/recovery instincts were built but never consumed; this
            # drives them: ball-winners step onto the carrier, holders drop
            # to screen the block, the rest hold shape. Pace-capped like the
            # possession run steps. Runs every OOP minute, but is itself
            # bounded by the continuity clamp below.
            self._midfield_defensive_step(
                team_name, minute, ball_x, ball_y,
                self.team_attacks_right.get(team_name, True),
                opponent_players or [],
            )

        # Checkpoint 33b — CONTINUITY CLAMP. Enforce a realistic per-minute
        # displacement cap for EVERY player in EVERY state (not just the
        # committed-run steps), so no one teleports/jumps more than his top
        # sprint speed allows in a single tick. Touched players (placed by
        # record_touch this minute) are skipped — their ball coordinates are
        # authoritative and must not be yanked off the ball they received.
        for name in self.team_rosters.get(team_name, []):
            st = self.states.get(name)
            if st is None or name not in _start_snap:
                continue
            if st.last_active_minute == minute:
                continue
            sx, sy = _start_snap[name]
            dx = st.current_x - sx
            dy = st.current_y - sy
            dist = math.hypot(dx, dy)
            cap = st.top_speed_mpm
            if dist > cap:
                f = cap / dist
                st.current_x = sx + dx * f
                st.current_y = sy + dy * f

    # ── LOW BLOCK ─────────────────────────────────────────────────────
    # PITCH bounds, named because the low-block geometry below is expressed
    # relative to them and bare 105.0/68.0/34.0 literals in a formula that
    # reads "half the pitch" are how a pitch-length change gets missed.
    PITCH_X_MAX = 105.0
    PITCH_Y_MAX = 68.0
    PITCH_Y_MID = 34.0

    # A low block is a SHAPE, not a press intensity. `pressing_profiles`
    # already models how hard such a team presses; these model where its
    # three lines stand and how narrow the unit gets.
    #
    # Every value is metres from own goal, or metres either side of the
    # touchline. They are tactical choices, and the reasoning is in
    # `low_block_target` — briefly:
    #
    #   back four  19 m   inside the own third, which is the definition of
    #                       the shape. PLOFA had them at 42.5 m, i.e. past
    #                       halfway, in the opponent's half.
    #   midfield   31 m   a genuinely separate line 12 m behind the front of
    #                       the defence. PLOFA had a 0.7 m gap, which is one
    #                       flat eight-man wall rather than three lines.
    #   front two  37 m   HIGH on purpose, ~6 m ahead of the midfield. A
    #                       deep regain needs an outlet immediately, and this
    #                       is the post's "platform to attack".
    LB_BACK_DEPTH = 19.0
    LB_MID_DEPTH = 31.0
    LB_FRONT_DEPTH = 37.0
    #: The block sinks a little further the wider the ball is, because a wide
    #: ball pulls the defensive line across and back. 4 m at the extreme flank.
    LB_FRONT_DROP = 4.0

    #: Half-widths. The midfield line is NARROWER than the back four, which is
    #: the real geometry of a low block: the wide midfielders tuck in to cut
    #: the half-space, and the fullbacks alone hold the width.
    LB_BACK_HALF_WIDTH = 20.0
    LB_MID_HALF_WIDTH = 16.0
    LB_FRONT_HALF_WIDTH = 11.0

    #: How far toward the ball the whole unit slides. Partial on purpose: a
    #: block that tracks the ball exactly has been stretched by it, and one
    #: that does not move is not compact. The generic shape target uses 0.07,
    #: which is far too little to be a block at all.
    LB_SHIFT = 0.42
    #: Half-width of the "spine" — within this of the centre line, the block
    #: starts squeezing.
    LB_CENTRAL_BAND_M = 12.0
    #: Fraction of the half-width lost at dead centre. 0.30 puts the back four
    #: at ~28 m of block width with the ball central, against ~40 m when it is
    #: wide: narrow enough to close the middle, wide enough that the fullbacks
    #: can still defend the touchline.
    LB_CENTRAL_SQUEEZE = 0.30
    #: Steer weight toward the block target. High, because the point is that a
    #: low block holds a shape rather than drifting between generic anchors —
    #: but still a steer, so the engine's own shaping layers keep priority.
    LB_ALPHA = 0.85

    def low_block_target(
        self, player_name: str, ball_x: float, ball_y: float,
        attacks_right: bool,
    ) -> Optional[Tuple[float, float, float]]:
        """The shape a LOW BLOCK holds: three lines, narrow, deep, front two high.

        Returns ``(alpha, tx, ty)`` to steer this player's off-ball target
        toward, or ``None`` if he is not part of the block.

        Why this exists
        ---------------
        Measured against the shape a real low block holds
        (``scripts/physics/probe_low_block.py``), PLOFA's ``park_the_bus`` was
        recognisably low but wrong in three specific ways:

        ==========================  ========  ==================
        metric (metres from own goal)  PLOFA   real low block
        ==========================  ========  ==================
        back four                       42.5    15-20
        back four -> midfield gap        0.7    10-15
        block width, ball central        50.7   narrows
        ==========================  ========  ==================

        The third row is the one that matters. A low block works by denying
        the middle: the block is compact, so there is nothing to play into
        centrally, and possession is forced wide where it is easier to defend.
        PLOFA's block sat 50.7 m wide on a 68 m pitch with the ball central —
        both half-spaces open. It was not compact; it was spread.

        The cause is visible in the generic shape target the off-ball machine
        builds for every team::

            tx = ax + (ball_x - ax) * 0.14
            ty = ay + (ball_y - ay) * 0.07

        A 7% lateral response means the block barely moves when the ball moves
        sideways, and the fullbacks hold their touchline channel regardless. That
        is the right default for most teams and the wrong one here.

        The three lines
        ---------------
        Depths are measured from own goal so they read the same whichever way
        the team attacks. The front pair is deliberately placed HIGH, ~16 m
        ahead of the midfield: the post's point is that the block is also a
        platform, and a deep regain needs an outlet immediately.

        Width narrows when the ball is central
        --------------------------------------
        ``NARROW_WHEN_CENTRAL_M`` is the half-width the block collapses to
        around the spine, and the reduction is applied to the *whole unit*
        rather than to individuals — which is what "all eleven defend as one
        unit" means geometrically.
        """
        state = self.states.get(player_name)
        if state is None:
            return None
        pos = state.position
        if pos == "GK":
            return None

        depth = self._low_block_depth(pos)
        if depth is None:
            return None
        base_depth, half_width = depth

        # Lateral centre: the unit shifts toward the ball side, but only
        # partially. A block that tracks the ball exactly has been stretched
        # by it; a block that does not move at all is not compact either.
        rel_ball_y = ball_y if attacks_right else (self.PITCH_Y_MAX - ball_y)
        centre = self.PITCH_Y_MID + (rel_ball_y - self.PITCH_Y_MID) * self.LB_SHIFT

        # ...and it narrows around the spine, which is the whole point.
        off_spine = abs(rel_ball_y - self.PITCH_Y_MID)
        if off_spine < self.LB_CENTRAL_BAND_M:
            squeeze = 1.0 - self.LB_CENTRAL_SQUEEZE * (
                1.0 - off_spine / self.LB_CENTRAL_BAND_M)
            half_width = half_width * squeeze

        # Keep the player on his own side of the block's centre; without this
        # the two fullbacks cross over and the block inverts.
        sign = 1.0 if state.current_y >= centre else -1.0
        ty = centre + sign * half_width
        ty = max(0.0, min(self.PITCH_Y_MAX, ty))

        depth_from_own = base_depth + self.LB_FRONT_DROP * (
            off_spine / (self.PITCH_Y_MAX * 0.5))
        tx = (self.PITCH_X_MAX - depth_from_own if attacks_right
              else depth_from_own)

        return (self.LB_ALPHA, tx, ty)

    def _low_block_depth(self, position: str) -> Optional[Tuple[float, float]]:
        """(depth from own goal, lateral half-width) for a role, or None."""
        table = {
            # back four — deepest line, widest, still inside own third
            "CB": (self.LB_BACK_DEPTH, self.LB_BACK_HALF_WIDTH),
            "LB": (self.LB_BACK_DEPTH, self.LB_BACK_HALF_WIDTH),
            "RB": (self.LB_BACK_DEPTH, self.LB_BACK_HALF_WIDTH),
            "LWB": (self.LB_BACK_DEPTH, self.LB_BACK_HALF_WIDTH),
            "RWB": (self.LB_BACK_DEPTH, self.LB_BACK_HALF_WIDTH),
            # midfield line — a genuine separate line, not level with the back four
            "CDM": (self.LB_MID_DEPTH, self.LB_MID_HALF_WIDTH),
            "CM": (self.LB_MID_DEPTH, self.LB_MID_HALF_WIDTH),
            "CAM": (self.LB_MID_DEPTH, self.LB_MID_HALF_WIDTH),
            "LCM": (self.LB_MID_DEPTH, self.LB_MID_HALF_WIDTH),
            "RCM": (self.LB_MID_DEPTH, self.LB_MID_HALF_WIDTH),
            "LM": (self.LB_MID_DEPTH, self.LB_MID_HALF_WIDTH),
            "RM": (self.LB_MID_DEPTH, self.LB_MID_HALF_WIDTH),
            # wide forwards sit with the midfield line, not high and wide
            "LW": (self.LB_MID_DEPTH, self.LB_MID_HALF_WIDTH),
            "RW": (self.LB_MID_DEPTH, self.LB_MID_HALF_WIDTH),
            # front pair — HIGH, and the outlet on a regain
            "ST": (self.LB_FRONT_DEPTH, self.LB_FRONT_HALF_WIDTH),
            "CF": (self.LB_FRONT_DEPTH, self.LB_FRONT_HALF_WIDTH),
        }
        return table.get(position)

    # ── DEFENSIVE BLOCKS ───────────────────────────────────────────
    # A defensive block is a SHAPE, not a press intensity.
    # `pressing_profiles` models how hard a team presses; these model where
    # its three lines stand, how narrow the unit gets, and how big the gaps
    # between the lines are.
    #
    # THREE PRESETS, ONE DISCIPLINE. The rule is the same at every height:
    #
    #     if you do not have the ball, do not leave a space you can be
    #     put into.
    #
    # What changes is only the AREA of the pitch the shape occupies, which is
    # the entire difference between a low block and a high one.
    #
    #            back   mid  front | backHW midHW frontHW | shift squeeze
    BLOCK_PRESETS: Dict[str, Tuple[float, ...]] = {
        "low":  (19.0, 31.0, 37.0,  20.0, 16.0, 11.0,  0.42, 0.30),
        "mid":  (30.0, 42.0, 48.0,  22.0, 18.0, 13.0,  0.45, 0.24),
        "high": (42.0, 54.0, 60.0,  24.0, 20.0, 15.0,  0.50, 0.18),
    }
    #: An unfamiliar block height degrades to the middle rather than crashing.
    BLOCK_DEFAULT = "mid"

    #: How much further the block sinks the wider the ball is: 4 m at the
    #: extreme flank, because a wide ball drags the line across and back.
    BLOCK_FRONT_DROP = 4.0
    #: Half-width of the "spine". Within this of the centre line the block
    #: starts squeezing — the mechanism by which the middle is denied.
    BLOCK_CENTRAL_BAND_M = 12.0
    #: Steer weight toward the block target. High, because the point is that a
    #: team HOLDS a shape rather than drifting between generic anchors — but
    #: still a steer, so the engine's own shaping layers keep priority.
    BLOCK_ALPHA = 0.85

    def defensive_block_target(
        self, player_name: str, ball_x: float, ball_y: float,
        attacks_right: bool, preset: str = BLOCK_DEFAULT,
    ) -> Optional[Tuple[float, float, float]]:
        """The shape this team holds while defending.

        Returns ``(alpha, tx, ty)`` for this player's off-ball target, or
        ``None`` if he is not part of the block.

        Three lines, and the gaps between them are the whole point
        --------------------------------------------------------
        A block denies the middle because the unit is compact, so there is
        nothing to play into centrally and possession is forced wide. Measured
        against a real low block (``scripts/physics/probe_low_block.py``),
        PLOFA's ``park_the_bus`` sat 49.6 m wide on a 68 m pitch with the ball
        central — spread, not compact, with both half-spaces open.

        But compactness alone is not enough, and this is the part a naive
        "get closer together" fix gets wrong. Three lines held at ONE depth are
        not compact, they are a queue: a flat wall with a pocket on each
        shoulder and no pressure on the ball carrier. ``back_d``, ``mid_d`` and
        ``front_d`` are therefore separate depths, and the difference between
        them is deliberate:

          * back four behind midfield  — the pass has to travel *through* the
            midfield to reach a defender, so the receiver is never free;
          * midfield behind the front two — the front pair can screen the
            pass without dropping into their own defender's shadow.

        And the front two must be genuinely AHEAD. That is the counter-attack:
        a deep regain needs an outlet immediately, and a block whose front pair
        are level with its back four has none. The same three numbers serve
        both halves of the problem, which is why they cannot be tuned apart.
        """
        state = self.states.get(player_name)
        if state is None:
            return None
        pos = state.position
        if pos in ("GK", "GKC"):
            return None

        p = (self.BLOCK_PRESETS.get(preset)
             or self.BLOCK_PRESETS[self.BLOCK_DEFAULT])
        (back_d, mid_d, front_d, back_hw, mid_hw, front_hw,
         shift, squeeze) = p

        if pos in ("CB", "LB", "RB", "LWB", "RWB", "FB"):
            base_depth, half_width = back_d, back_hw
        elif pos in ("ST", "CF", "SS"):
            base_depth, half_width = front_d, front_hw
        else:
            base_depth, half_width = mid_d, mid_hw

        # Lateral centre: the unit shifts toward the ball side, but only
        # partially. A block that tracks the ball exactly has been stretched by
        # it; one that does not move at all is not compact.
        rel_ball_y = ball_y if attacks_right else (self.PITCH_Y_MAX - ball_y)
        centre = self.PITCH_Y_MID + (rel_ball_y - self.PITCH_Y_MID) * shift

        off_spine = abs(rel_ball_y - self.PITCH_Y_MID)
        if off_spine < self.BLOCK_CENTRAL_BAND_M:
            hw = half_width * (1.0 - squeeze * (
                1.0 - off_spine / self.BLOCK_CENTRAL_BAND_M))
        else:
            hw = half_width

        # Each player stays on his own side of the block's centre, or the two
        # fullbacks cross over and the block inverts.
        sign = 1.0 if state.current_y >= centre else -1.0
        ty = max(0.0, min(self.PITCH_Y_MAX, centre + sign * hw))

        depth = base_depth + self.BLOCK_FRONT_DROP * (
            off_spine / (self.PITCH_Y_MAX * 0.5))
        # `depth` is measured FROM THIS PLAYER'S OWN GOAL -- that is what the
        # preset table and `_low_block_depth`'s docstring both say, and what
        # LB_BACK_DEPTH = 19.0 means. So a defender 19 m from his own goal
        # stands at x = 19 when his team attacks right (own goal at x=0), and
        # at x = 105-19 = 86 when his team attacks left (own goal at x=105).
        #
        # This used to be written the other way round in BOTH branches:
        #     tx = (PITCH_X_MAX - depth if attacks_right else depth)
        # which put a low block's back four at x=86 attacking right -- inside
        # the opponent's penalty area -- and at x=19 attacking left, i.e. in
        # their own box. `tools/diag/_diag_block_frame.py` checks both
        # directions against the constant's own documented meaning.
        #
        # It is worth recording HOW this survived. The comment directly above
        # this function already contained the symptom:
        #     "The first attempt steered the finished target by 0.85 at the end
        #      of the chain. That is a blend against a competing value, and it
        #      lost: the shape reached 47.5 m from its own goal when the block
        #      slot was 19 m."
        # 47.5 m from goal against a 19 m slot is not a blend losing to a
        # competitor; it is this line. The blend weight was raised and the
        # mirror was left in place. A tune applied on top of an arithmetic
        # error looks like progress for exactly as long as the error is small
        # relative to the gain.
        tx = (depth if attacks_right else self.PITCH_X_MAX - depth)

        return (self.BLOCK_ALPHA, tx, ty)

    def wide_stretch_blend(
        self, player_name: str, ball_y: float,
    ) -> float:
        """Checkpoint 35 — PITCH-STRETCH RULE: the blend weight a wide role's
        off-ball shape target is steered toward its touchline channel.

        Returns W (0..1) that the continuous off-ball machine
        (match_engine._offball_move_player) applies to the target y:
            `ty = ty + (home_y - ty) * W`,
        scaled by the live ball's spine weight so the stretch duty engages
        exactly when the middle is packed:
            - ball wide / already on a flank  -> 0  (no stretch needed)
            - ball on the 24-44m spine        -> ~0.30 toward the line/tick
        Steering the TARGET (not the position) keeps the actual movement
        pace-capped by the jog integrator, so the player physically re-asserts
        the line without teleporting. Non-wide roles return 0.
        """
        state = self.states.get(player_name)
        if state is None or state.position not in ("LB", "RB", "LW", "RW"):
            return 0.0
        return STRETCH_TARGET_BOOST * pitch_spine_weight(ball_y)

    # ── SHAPE ANCHOR SEMANTICS ─────────────────────────────────────
    #
    # What the live shape chain compacts FROM. `True` means the formation post
    # (`state.home_x/home_y`), `False` the pre-2026-10-15 behaviour, where the
    # anchor was `_minute_start_snapshot` -- the player's TRACKED position at
    # the top of the minute.
    #
    # The distinction is not cosmetic. With a persistence anchor,
    # `tx = ax + (ball_x - ax) * 0.14` is 86% "where you already were", and
    # because that same value becomes next minute's anchor the recursion's
    # only fixed point is the ball's own x. Measured on seed 777, that anchor
    # reached the shape chain at nx 56-64 for CB/LB/RB whose formation posts
    # are 22-26. Exists as a switch so the A/B can measure the old behaviour
    # rather than reconstruct it from memory.
    SHAPE_ANCHOR_FORMATION: bool = True

    # ── DEPTH HOME ANCHOR (the x-axis mirror of CK35) ─────────────────
    #
    # WHY THIS EXISTS, because the comment above CK35 explains only the y
    # half of a defect that is really about BOTH axes.
    #
    # `match_engine._offball_move_player` builds its shape target from
    #     ax, ay = self._minute_start_snapshot.get(pname, ...)   # line 2757
    #     tx    = ax + (ball_x - ax) * 0.14                     # line 2809
    # and `_minute_start_snapshot` is refreshed every minute from
    # `snapshot_positions(team)` (match_engine.py:3806) -- the player's
    # TRACKED position, not `state.home_x`. So the depth axis is 86% "where
    # you already were" and 14% "toward the ball", with NOTHING pulling back
    # toward the formation post. Its fixed point is the ball's own x, from
    # any starting position (`tools/diag/_diag_shape_fixed_point.py`).
    #
    # The y axis does not have this hole, and that is why WIDTH was only 8 m
    # short while DEPTH was fully collapsed: CK35 is the one live rule that
    # reads an ABSOLUTE formation reference (`st.home_y`). The equivalent x
    # term existed once -- `drift_minute`'s forward x-anchor at line 1638 --
    # and MatchEngine never calls drift_minute.
    #
    # Measured consequence, seed 777, one match, per-role p50 nx (metres up
    # the pitch from own goal; real PL in brackets):
    #     LB 64.5 [22-30]   RB 66.8 [22-30]   CB 56.2 [20-26]
    #     LW 62.2 [62-78]   RW 63.3 [62-78]   CAM 58.5 [62-72]   ST 55.8 [70-80]
    # and the CBs sat ON their ceiling (p25/p50/p75 = 55.5/56.8/57.9 against
    # CB_MAX_ADVANCE_NX = 58.0) because the ratchet kept feeding the clamp.
    # A fullback overlapping to nx 84 and then never returning is the same
    # mechanism, one layer further out.
    #
    # WHY A BLEND RATHER THAN A HARD CLAMP. This is a PREFERENCE, placed with
    # the other preferences so rest defence still outranks it and a pending
    # set-piece slot overrides it for free (that branch is downstream in
    # match_engine). A hard cap at, say, nx 55 would be the alternative, and it
    # would be wrong: it cannot express "come back toward your post", only
    # "you may not be past here", so it would clamp equally hard a fullback
    # making a legitimate 45 m overlap and one stranded at the byline.
    #
    # STATUS: this was written when it carried the whole repair, because the
    # chain's anchor was `_minute_start_snapshot` (a persistence term) and
    # nothing else read an absolute formation reference on x. That root cause
    # is now fixed at source -- `SHAPE_ANCHOR_FORMATION` makes the chain
    # compact from `state.home_x/home_y` -- so this is a BACKSTOP, doing about
    # a third of the work it was doing at 0.40 gain (measured -7.4 m, down from
    # -12.2 m once the anchor was fixed). Its weights were NOT retuned after
    # the anchor fix, because retuning them to restore the old magnitude would
    # be reintroducing the servo through the back door. If it is still pulling
    # at a meaningful size once the anchor fix has settled, the correct
    # response is to measure WHY per role, not to raise the gain.
    DEPTH_ANCHOR_ENABLED: bool = True
    DEPTH_ANCHOR_POSITIONS: tuple = ("CB", "LB", "RB")
    # Drift banding, straight off the flank hold that drift_minute applies to
    # y (position_engine.py:1612-1617) -- far off his post snaps back hardest,
    # roughly on his post he is left alone. Deliberately in metres of DEPTH
    # rather than a single constant: the whole failure was an unbounded term,
    # so a constant pull would be wrong at both ends of the band.
    DEPTH_ANCHOR_FAR_M: float = 25.0
    DEPTH_ANCHOR_NEAR_M: float = 12.0
    DEPTH_ANCHOR_FAR_W: float = 0.40
    DEPTH_ANCHOR_NEAR_W: float = 0.28
    DEPTH_ANCHOR_SETTLED_W: float = 0.10

    def depth_home_anchor_blend(self, player_name: str) -> float:
        """The x-axis mirror of `wide_stretch_blend`: how hard this player's
        off-ball shape target is steered back toward his formation post.

        Returns W (0..1) that `match_engine._offball_move_player` applies to
        the target x:
            `tx = tx + (home_x - tx) * W`,
        banded by how far the CURRENT position has strayed from the post, so
        a fullback coming back from a 30 m overlap is pulled harder than one
        who has drifted 5 m. Roles outside DEPTH_ANCHOR_POSITIONS return 0 --
        an attacking player has no business being anchored to his post, which
        is the control that keeps this from flattening the front line.

        Depth only. Width is CK35's business and re-stamping y here would
        double-count it.
        """
        if not self.DEPTH_ANCHOR_ENABLED:
            return 0.0
        state = self.states.get(player_name)
        if state is None or state.position not in self.DEPTH_ANCHOR_POSITIONS:
            return 0.0
        if state.home_x is None or state.current_x is None:
            return 0.0
        drift = abs(state.current_x - state.home_x)
        if drift > self.DEPTH_ANCHOR_FAR_M:
            return self.DEPTH_ANCHOR_FAR_W
        if drift > self.DEPTH_ANCHOR_NEAR_M:
            return self.DEPTH_ANCHOR_NEAR_W
        return self.DEPTH_ANCHOR_SETTLED_W

    def midfielder_triangle_support(
        self, team_name: str, ball_x: Optional[float], ball_y: Optional[float],
        has_ball: bool, attacks_right: bool = True,
    ) -> Dict[str, Tuple[float, float, float]]:
        """Checkpoint 36 — TRIANGLE SUPPORT RULE: the off-ball TARGET steer a
        midfielder should take to complete a passing triangle.

        Returns ``{name: (alpha, tx, ty)}`` for the team's CDM/CM/CAM — alpha
        in (0..1] applied by match_engine._offball_move_player to the shape
        target (`tx += (trix - tx)*alpha`, same pattern as the pitch-stretch),
        or an empty dict when the team is out of possession (their movement
        belongs to the defensive block / press, not triangles).

        Geometry:
          - WIDE ball (|ball_y-34| > TRI_WIDE_BAND) on a flank → the NEAR-SIDE
            CM commits toward a half-space support socket off the wide cluster
            (winger + full-back triangle); the far-side CM takes a subtle
            balance shift; the CDM pivot slides toward the ball side.
          - CENTRAL ball → the CM pair spreads either side of the ball with
            the CDM dropping as the pivot behind — the central triangle.

        Sides are formation-ordered (the 4-3-3's first CM is the left man,
        the second the right) so the rule is deterministic. The socket y is
        capped inside the pitch (half-space, never the touchline — CMs are
        links, not width providers). Steering the TARGET keeps the 10 Hz
        integrator's pace-capping intact.
        """
        if not has_ball or ball_x is None or ball_y is None:
            return {}
        roster = self.team_rosters.get(team_name, []) or []
        mid_names = [
            n for n in roster
            if self.states.get(n)
            and self.states[n].position in TRI_MIDFIELD_ROLES
        ]
        if not mid_names:
            return {}
        # Deterministic left/right split for repeated central roles, by lineup
        # order: the first CM/CAM is the left man, the second the right.
        sides = {}
        cm_seq = 0
        for n in mid_names:
            pos = self.states[n].position
            if pos == "CDM":
                sides[n] = 0
            else:
                sides[n] = -1 if cm_seq % 2 == 0 else 1
                cm_seq += 1
        ball_side = -1 if ball_y < 34.0 else (1 if ball_y > 34.0 else 0)
        wide = abs(ball_y - 34.0) > TRI_WIDE_BAND
        own_goal_x = 0.0 if attacks_right else 105.0
        out = {}
        for n in mid_names:
            st = self.states[n]
            s = sides.get(n, 0)
            if wide and ball_side != 0:
                if s == ball_side:
                    alpha = TRI_NEAR_ALPHA
                    sy = 34.0 + ball_side * min(
                        0.60 * abs(ball_y - 34.0), TRI_HALF_SPACE_MAX)
                elif s == 0:
                    alpha = TRI_PIVOT_ALPHA
                    sy = 34.0 + ball_side * min(
                        0.40 * abs(ball_y - 34.0), TRI_HALF_SPACE_MAX)
                else:
                    alpha = TRI_FAR_ALPHA
                    sy = st.home_y - ball_side * 3.0
                sx = ball_x + (own_goal_x - ball_x) * TRI_SUPPORT_BACK
            else:
                # Central ball -> central triangle: CM pair split around the
                # ball, CDM pivot drops behind it.
                alpha = TRI_CENTRAL_ALPHA
                sy = ball_y + s * TRI_CENTRAL_CM_OFFSET
                depth = 0.18 if st.position == "CDM" else 0.10
                sx = ball_x + (own_goal_x - ball_x) * depth
            out[n] = (alpha, sx, sy)
        return out

    def backline_build_up_support(
        self, team_name: str, ball_x: Optional[float], ball_y: Optional[float],
        has_ball: bool, attacks_right: bool = True,
    ) -> Dict[str, Tuple[float, float, float]]:
        """Checkpoint 37 — BACK-LINE BUILD-UP DROP: the off-ball TARGET steer
        that makes the back line offer a SHORT outlet under our own build-up.

        Returns ``{name: (alpha, tx, ty)}`` — same contract as
        ``midfielder_triangle_support`` (alpha in 0..1, applied by
        match_engine._offball_move_player as a target steer) — or empty when:
          - the team is out of possession (defensive block owns the back line),
          - the ball is past the halfway mark (progression owns the shape), or
          - no centre-back is alive in the spatial state.

        Geometry: the BALL-SIDE CB (nearest in y to the ball) drops toward a
        goal-side socket ~30% of the way back from ball to goal, nudged toward
        the spine — leaving one CB holding the line and the far side wide. The
        strength ramps up through the own third and fades to zero by midfield,
        and the socket is floored at BACKLINE_DROP_MIN_NX so the dropper never
        piles onto the goal line. Steering the TARGET (not the position) keeps
        the actual travel pace-capped by the jog integrator.
        """
        if not has_ball or ball_x is None or ball_y is None:
            return {}
        own_goal_x = 0.0 if attacks_right else 105.0
        nx = ball_x if attacks_right else 105.0 - ball_x
        if nx <= 1.0 or nx >= BACKLINE_DROP_MAX_NX:
            return {}
        strength = 1.0
        if nx > BACKLINE_DROP_PEAK_NX:
            denom = (BACKLINE_DROP_MAX_NX - BACKLINE_DROP_PEAK_NX) or 1.0
            strength = max(0.0, (BACKLINE_DROP_MAX_NX - nx) / denom)
        if strength <= 0.05:
            return {}
        cbs = [
            n for n in self.team_rosters.get(team_name, [])
            if (st := self.states.get(n)) is not None
            and st.position == "CB" and st.current_x is not None
        ]
        if not cbs:
            return {}
        ball_side = 1.0 if ball_y >= 34.0 else -1.0
        dropper, best = None, 1e9
        for n in cbs:
            sto = self.states[n]
            d = abs(sto.current_y - ball_y)
            if d < best:
                best, dropper = d, n
        if dropper is None:
            return {}
        sx = ball_x + (own_goal_x - ball_x) * BACKLINE_DROP_DEPTH
        sx_rel = sx if attacks_right else 105.0 - sx
        if sx_rel < BACKLINE_DROP_MIN_NX:
            sx = own_goal_x + BACKLINE_DROP_MIN_NX * (1.0 if attacks_right else -1.0)
            sx = max(0.0, min(105.0, sx))
        sy = ball_y + (34.0 - ball_y) * BACKLINE_DROP_CENTER
        alpha = BACKLINE_DROP_ALPHA * strength
        return {dropper: (alpha, sx, sy)}

    # Checkpoint 38 — PRESSURE-AWARE BACK-LINE SPREAD. When the team owns the
    # ball inside the build-up band AND the ball itself is being pressed, the
    # back four should not compact toward the ball (the default 10Hz steer) —
    # they should SPREAD: a counter-compaction push (each player's y away from
    # the ball's y) plus the far-side CB deepening to split the CH pair, so
    # the carrier always has a goal-side escape man that is ALSO a separate
    # passing lane. Counter to ball-compaction clustering shown by the spread
    # probe (15% of pressed build-up ticks had two back-line players <4m).
    BACKLINE_SPREAD_MAX_NX: float = 55.0   # engage only inside ~the halfway mark
    BACKLINE_SPREAD_MIN_NX: float = 18.0   # never spread into the six-yard wall
    BACKLINE_SPREAD_PRESS_M: float = 7.0   # nearest opponent to the ball <= this
    BACKLINE_SPREAD_ALPHA: float = 0.40    # steer weight at full pressure
    BACKLINE_SPREAD_Y_PUSH: float = 0.18   # counter-compaction: y away from ball
    BACKLINE_SPREAD_CB_FAR: float = 0.6    # far CB depth = n*0.6 (clamped 24-30)

    def backline_spread_pressure(
        self, team_name: str, ball_x: Optional[float], ball_y: Optional[float],
        has_ball: bool, attacks_right: bool = True,
    ) -> Dict[str, Tuple[float, float, float]]:
        """Checkpoint 38 — SPREAD THE PITCH UNDER PRESSURE.

        Returns ``{name: (alpha, tx, ty)}`` (same contract as CK37's
        backline_build_up_support) or {} when the situation is not on:
          - team out of possession,
          - ball beyond the build-up band (halfway mark),
          - nearest opponent to the BALL further than BACKLINE_SPREAD_PRESS_M
            (no live press ⇒ no forced spread).
        Targets: every back-line player's y is pushed AWAY from the ball's y
        (countering the default 10Hz ball-compaction steering that sucks the
        line into the press) but staying within reach (no touchline-pinning);
        the far-side CB additionally deepens to ~24-30m from his own goal so
        the two CHs split into a short (ball-side drop-in) + deep/wide pair —
        two separate escape lanes. TARGET steer only: the jog integrator keeps
        the actual travel pace-capped.
        """
        if not has_ball or ball_x is None or ball_y is None:
            return {}
        # CHECKPOINT 38 amend (2026-10-20) — THE SPLIT IS A BUILD-UP PATTERN,
        # NOT A FIRST-DEFENDER PATTERN.  The spread exists so a CARRIER in the
        # middle has two escape lanes (a short one to the dropping CB, a long
        # one to the deep CB).  But when one of our own CENTRE-BACKS is the
        # carrier, the ball-side CB is the football's FIRST DEFENDER, and his
        # partner is the SECOND — who must be ~6 m away, inside the presser.
        # Splitting them sends the cover the wrong way: measured, the pair's
        # x-gap was 18.9 m and the cover 26 m away, and no target steer walks
        # 20 m in the seconds a press lasts.  So the spread does not fire at
        # all when a centre-back holds the ball.
        _carrier, _presser = self._carrier_and_presser(team_name, ball_x, ball_y)
        if (self.BACKLINE_SPLIT_SKIPS_CB_CARRIER and _carrier is not None):
            _cst = self.states.get(_carrier)
            if _cst is not None and getattr(_cst, "position", "") == "CB":
                return {}
        own_goal_x = 0.0 if attacks_right else 105.0
        nx = ball_x if attacks_right else 105.0 - ball_x
        if nx < self.BACKLINE_SPREAD_MIN_NX or nx > self.BACKLINE_SPREAD_MAX_NX:
            return {}
        other = next((t for t in self.team_rosters if t != team_name), None)
        if other is None:
            return {}
        press_d = None
        for n in self.team_rosters.get(other, []):
            st = self.states.get(n)
            if st is None or st.position == "GK":
                continue
            d = math.hypot(st.current_x - ball_x, st.current_y - ball_y)
            if press_d is None or d < press_d:
                press_d = d
        if press_d is None or press_d > self.BACKLINE_SPREAD_PRESS_M:
            return {}
        weight = (self.BACKLINE_SPREAD_PRESS_M - press_d) / self.BACKLINE_SPREAD_PRESS_M
        nx_str = 0.5 + 0.5 * max(0.0, 1.0 - (nx - 18.0) / (55.0 - 18.0))
        w = weight * nx_str
        if w <= 0.05:
            return {}
        alpha = self.BACKLINE_SPREAD_ALPHA * w
        sign = 1.0 if attacks_right else -1.0
        nx_far = min(30.0, max(24.0, nx * self.BACKLINE_SPREAD_CB_FAR))
        out = {}
        for n in self.team_rosters.get(team_name, []):
            st = self.states.get(n)
            if st is None or st.position not in ("CB", "LB", "RB"):
                continue
            if abs(st.home_y - ball_y) < 2.5:
                continue    # already on the ball's channel — nothing to pull him
            gry = st.home_y + (st.home_y - ball_y) * self.BACKLINE_SPREAD_Y_PUSH
            gry = max(1.0, min(67.0, gry))
            gx = st.home_x
            # far-side CB also deepens to ~24-30m so the CH pair SPLITS into a
            # short (ball-side drop-in) + deep/wide second outlet.
            if st.position == "CB" and (st.home_y - 34.0) * (ball_y - 34.0) < 0:
                gx = own_goal_x + nx_far * sign
                gx = max(0.0, min(105.0, gx))
            out[n] = (alpha, gx, gry)
        return out

    # ── PASSING-LANE ANTICIPATION (2026-10-27) ────────────────────
    # When the opponent has the ball, a high-anticipation defender reads the
    # likeliest RECEIVER and shifts his shape to CUT the passing lane, not
    # just track the ball.  This is the difference between a mediocre
    # defender who follows the ball and an elite one who arrives when the
    # pass does.
    #
    # The mechanism: find the opponent who is (a) in the most dangerous
    # position (proximity to our goal) and (b) unmarked (no teammate in the
    # lane between ball and receiver).  Then steer the shape target toward a
    # point on that lane that bisects the angle between ball and dangerous
    # space — the classic "zonal" intercept position.

    ANTICIPATION_LANE_WEIGHT_BASE: float = 0.25
    ANTICIPATION_LANE_MAX_DIST: float = 35.0  # m — ignore receivers beyond this
    ANTICIPATION_LANE_TARGET_GAP: float = 3.0  # m ahead of the receiver (intercept cushion)

    def defensive_anticipation_steer(
        self, pname: str, ball_x: float, ball_y: float,
        has_ball: bool, attacks_right: bool = True,
    ) -> Optional[Tuple[float, float, float]]:
        """Return ``(weight, target_x, target_y)`` or None.

        Active when:
        - This team is OUT of possession (``has_ball=False``),
        - This player has above-average anticipation (>55),
        - A dangerous opponent receiver exists within range.

        The weight scales with anticipation (higher = stronger steer toward
        the lane) and proximity (closer to own goal = more urgent).

        This is a PREFERENCE steer, not a constraint — it yields to rest
        defence and positional play.  It is placed so it CAN be outranked.
        """
        st = self.states.get(pname)
        if st is None or has_ball:
            return None
        ant = getattr(st, "anticipation", 55.0)
        if ant < 55.0:
            return None  # below-average readers don't read passes
        # Find the opponent team
        opp = next((t for t in self.team_rosters if t != st.team), None)
        if opp is None:
            return None
        # Locate the most dangerous opponent receiver: the one who is
        # (a) closest to our goal (advanced position),
        # (b) open (no teammate between ball and them),
        # (c) within range.
        our_goal_x = 0.0 if attacks_right else 105.0
        best_score = -1.0
        best_rx = best_ry = None
        for n in self.team_rosters.get(opp, []):
            ost = self.states.get(n)
            if ost is None or ost.position == "GK":
                continue
            ox, oy = ost.current_x, ost.current_y
            dist_to_ball = math.hypot(ox - ball_x, oy - ball_y)
            if dist_to_ball > self.ANTICIPATION_LANE_MAX_DIST:
                continue
            # Proximity to our goal (dangerous position)
            goal_dist = math.hypot(ox - our_goal_x, oy - 34.0)
            goal_urgency = max(0.0, 1.0 - goal_dist / 65.0)
            # Openness: is there a teammate between ball and receiver?
            blocked = False
            for tn in self.team_rosters.get(st.team, []):
                ts = self.states.get(tn)
                if ts is None or tn == pname:
                    continue
                tx, ty = ts.current_x, ts.current_y
                dx = ox - ball_x
                dy = oy - ball_y
                seg_len_sq = dx * dx + dy * dy
                if seg_len_sq < 1.0:
                    continue
                t_param = ((tx - ball_x) * dx + (ty - ball_y) * dy) / seg_len_sq
                if t_param <= 0.0 or t_param >= 1.0:
                    continue
                proj_x = ball_x + t_param * dx
                proj_y = ball_y + t_param * dy
                perp = math.hypot(tx - proj_x, ty - proj_y)
                if perp < 2.5:
                    blocked = True
                    break
            openness = 0.0 if blocked else 1.0
            score = goal_urgency * 0.6 + openness * 0.4
            if score > best_score:
                best_score = score
                best_rx, best_ry = ox, oy
        if best_rx is None or best_score < 0.15:
            return None
        # Compute the intercept position: midpoint of the lane between ball
        # and dangerous receiver, offset goal-ward by a cushion so the
        # defender arrives a step ahead of the pass.
        lane_cx = (ball_x + best_rx) / 2.0
        lane_cy = (ball_y + best_ry) / 2.0
        dx_goal = our_goal_x - lane_cx
        dy_goal = 34.0 - lane_cy
        _glen = math.hypot(dx_goal, dy_goal)
        if _glen > 1.0:
            lane_cx += (dx_goal / _glen) * self.ANTICIPATION_LANE_TARGET_GAP
            lane_cy += (dy_goal / _glen) * self.ANTICIPATION_LANE_TARGET_GAP
        lane_cx = max(0.0, min(105.0, lane_cx))
        lane_cy = max(0.0, min(68.0, lane_cy))
        ant_weight = (ant - 55.0) / 44.0
        steer_w = self.ANTICIPATION_LANE_WEIGHT_BASE * ant_weight * best_score
        if steer_w < 0.02:
            return None
        return (steer_w, lane_cx, lane_cy)
    # LIVE-TICK SPACING GUARD (Checkpoint 38): the per-minute graph-relaxation
    # repel is too slow to stop two runners stacking at 10Hz inside one build-up
    # sequence. This is a TARGET redirect applied in match_engine._offball_move_
    # player right before the jog integrator: any same-team teammate currently
    # within LIVE_SEP_MIN redirects the runner's TARGET away from him (his own
    # target is untouched, so there is no oscillation).
    LIVE_SEP_MIN: float = 4.5
    LIVE_SEP_PUSH: float = 0.45

    # ── BODY SEPARATION (2026-11-06) ──────────────────────────────────
    # Two men cannot occupy one coordinate. Measured on a real match
    # replay: a pair sat at exactly 0.00 m and five men were inside a 1.4 m
    # knot. The causes were mechanical, not cognitive:
    #   1. `_absorb_chain` writes the primary actor to the event location and
    #      the secondary to `end_x/end_y` -- but a duel/press/tackle has no
    #      distinct end point, so BOTH were written to the same metre.
    #   2. two roles can share a shape socket, and the integrator's `arrive`
    #      dead band then parks them on top of each other forever.
    # This is a TARGET correction (like the CK38 spacing guard), so the body
    # still travels at its own pace and nothing teleports. The angle for an
    # exactly-coincident pair comes from a stable hash of the player's name,
    # so the same man always steps to the same side and the pair cannot
    # oscillate between ticks.
    MIN_BODY_GAP: float = 1.6     # centre-to-centre, metres
    BODY_PUSH_MAX: float = 2.5    # how far a target may be nudged, metres
    # ── HARD BODY INVARIANT (2026-11-06) ──────────────────────────────
    # `separated_target` corrects the TARGET, but the tick is not over at that
    # point: the CB ceiling, rest defence, cover, screen, block shuffle and
    # compaction all rewrite `tx, ty` afterwards. Measured on a real replay,
    # 61.9% of 0.5 s samples still had a teammate pair inside 1.6 m and exact
    # 0.00 m pairs appeared every few minutes. So the same rule is enforced
    # once more on the POSITIONS, after every mover has had its say. The push
    # is capped at BODY_SEP_STEP per tick, which at 10 Hz is a sidestep
    # (2 m/s), never a relocation -- and once the pair is clear it stops.
    BODY_SEP_STEP: float = 0.20

    def separate_bodies(self, team_name: str) -> float:
        """Hard invariant: no two teammates share a coordinate.

        Returns the total metres pushed (diagnostics only). Applied after all
        movement for the tick. Set pieces are skipped by the caller because a
        wall and a corner queue are authored bunches, not overlap.
        """
        names = []
        for n in self.team_rosters.get(team_name, []):
            st = self.states.get(n)
            if st is not None and st.current_x is not None:
                names.append(n)
        pushed = 0.0
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a = self.states[names[i]]
                b = self.states[names[j]]
                dx = a.current_x - b.current_x
                dy = a.current_y - b.current_y
                d = math.hypot(dx, dy)
                if d >= self.MIN_BODY_GAP:
                    continue
                # Float residue at the boundary is not an overlap.
                if self.MIN_BODY_GAP - d <= 1e-9:
                    continue
                if d < 1e-6:
                    ang = ((zlib.crc32(names[i].encode("utf-8")) % 360)
                           * math.pi / 180.0)
                    dx, dy = math.cos(ang), math.sin(ang)
                    d = 1.0
                step = min((self.MIN_BODY_GAP - d) * 0.5, self.BODY_SEP_STEP)
                if step <= 0.0:
                    continue
                ux, uy = dx / d, dy / d
                a.current_x = max(0.0, min(105.0, a.current_x + ux * step))
                a.current_y = max(0.0, min(68.0, a.current_y + uy * step))
                b.current_x = max(0.0, min(105.0, b.current_x - ux * step))
                b.current_y = max(0.0, min(68.0, b.current_y - uy * step))
                pushed += step * 2.0
        return pushed

    def separated_target(
        self, team_name: str, player_name: str, tx: float, ty: float,
    ) -> Tuple[float, float]:
        """Push a movement target out of any teammate's personal space."""
        ox, oy = tx, ty
        px, py = tx, ty
        for n in self.team_rosters.get(team_name, []):
            if n == player_name:
                continue
            st = self.states.get(n)
            if st is None or st.current_x is None or st.current_y is None:
                continue
            dx, dy = px - st.current_x, py - st.current_y
            d = math.hypot(dx, dy)
            if d >= self.MIN_BODY_GAP:
                continue
            if d < 1e-6:
                ang = ((zlib.crc32(player_name.encode("utf-8")) % 360)
                       * math.pi / 180.0)
                px = st.current_x + math.cos(ang) * self.MIN_BODY_GAP
                py = st.current_y + math.sin(ang) * self.MIN_BODY_GAP
                continue
            push = self.MIN_BODY_GAP - d
            px += dx / d * push
            py += dy / d * push
        # Never let the correction become a relocation: the body still has to
        # run the distance, and a huge nudge would make it sprint somewhere
        # unrelated to its assignment.
        ex, ey = px - ox, py - oy
        ed = math.hypot(ex, ey)
        if ed > self.BODY_PUSH_MAX:
            px = ox + ex / ed * self.BODY_PUSH_MAX
            py = oy + ey / ed * self.BODY_PUSH_MAX
        return max(0.0, min(105.0, px)), max(0.0, min(68.0, py))

    def live_spacing_redirect(
        self, team_name: str, cx: float, cy: float, tx: float, ty: float,
    ) -> Tuple[float, float]:
        """Nudge a live off-ball target away from any teammate currently
        clustering on the runner."""
        best_d, p = self.LIVE_SEP_MIN, 1.0
        newx, newy = tx, ty
        for n in self.team_rosters.get(team_name, []):
            st = self.states.get(n)
            if st is None or (st.current_x is None or st.current_y is None):
                continue
            d = math.hypot(st.current_x - cx, st.current_y - cy)
            if d < best_d:
                if d < 1e-6:
                    best_d, p = d, 1.0
                    continue
                push = (best_d - d) / d * self.LIVE_SEP_PUSH
                newx += (cx - st.current_x) * push
                newy += (cy - st.current_y) * push
        return max(0.0, min(105.0, newx)), max(0.0, min(68.0, newy))

    # ── REST DEFENCE (positional play) ────────────────────────────────
    #
    # The last of the four superiority types with no representation here, and
    # the only one that is a CONSTRAINT rather than a preference.
    #
    # "Rest defence" is not a weight and must not be implemented as one. A
    # weight says "prefer holding a rest position"; a constraint says "you may
    # not leave the pitch entirely committed", which is a different claim, and
    # the same distinction the defensive-action brain drew when feasibility was
    # made a physics grip instead of a bonus (see AGENTS.md). Nothing in the
    # existing shape chain expresses it: every rule here is a *preference*
    # toward a socket, so a team whose preferences happen to all point upfield
    # legally ends up with ten men ahead of the ball and no way back.
    #
    # The invariant: WHILE IN POSSESSION, at least REST_DEFENCE_MIN_BEHIND
    # outfield players remain BEHIND the ball. Not a cap on how many may be
    # ahead — that would be wrong, because in the final third most of the team
    # SHOULD be ahead of the ball, and capping it would fight the box crash and
    # the striker. Only the degenerate case, the whole team beyond the ball, is
    # unreachable.
    #
    # Deliberately a BACKSTOP, not a constant force. In a normal shape the two
    # centre-backs and the pivot are behind the ball and this returns None, so
    # the rule costs nothing and perturbs nothing; it binds only when the shape
    # has genuinely broken. A rule that acted every tick would be a second
    # opinion fighting eleven tuned ones.
    #
    # Returns the name of the ONE player who must be held back, or None. The
    # shallowest player ahead of the ball is chosen because holding him costs
    # the attack the least — he is the closest to being a rest defender already.
    # The caller resolves this ONCE PER TICK (positions move as the tick
    # integrates, so resolving it per player could pick a different victim
    # mid-tick and pull back two men).
    REST_DEFENCE_ENABLED: bool = True
    REST_DEFENCE_MIN_BEHIND: int = 2
    REST_DEFENCE_TOUCH_M: float = 1.0   # level with the ball counts as behind

    def rest_defence_violator(
        self, team_name: str, ball_x: Optional[float], has_ball: bool,
        attacks_right: bool = True,
    ) -> Optional[str]:
        """Name of the outfield player who must be held behind the ball, or None.

        None means the invariant already holds (or does not apply). Kept
        separate from the clamp so the decision — which is a TEAM judgement —
        is made once per tick, and the per-player effect is a pure geometric
        clamp with no knowledge of teammates.
        """
        if not self.REST_DEFENCE_ENABLED or not has_ball:
            return None
        if ball_x is None:
            return None
        ball_nx = ball_x if attacks_right else PITCH_X - ball_x
        behind: List[str] = []
        ahead: List[Tuple[float, str]] = []
        for n in self.team_rosters.get(team_name, []):
            st = self.states.get(n)
            if st is None or getattr(st, "position", "") == "GK":
                continue
            if st.current_x is None:
                continue
            nx = st.current_x if attacks_right else PITCH_X - st.current_x
            if nx < ball_nx - self.REST_DEFENCE_TOUCH_M:
                behind.append(n)
            else:
                ahead.append((nx, n))
        if len(behind) >= self.REST_DEFENCE_MIN_BEHIND:
            return None
        if not ahead:
            return None
        ahead.sort()   # shallowest first: least advanced = cheapest to hold
        return ahead[0][1]

    REST_DEFENCE_GAP_M: float = 12.0   # metres behind the ball he is pinned

    # ── THE COVER AND THE SCREEN (first / second / third defender) ──────
    #
    # The football's canonical frame for this moment is the first / second /
    # third defender: the first defender is the one on the ball, the second
    # "provides immediate support for the first defender... a typical
    # distance between the second and first defender is about six metres",
    # and the third is the deeper cover.  And the first defender "may also
    # indicate to the rest of the team whether to stay high or back off from
    # pressure" — which is the communication this engine has no channel for.
    #
    # MEASURED (2026-10-20, one real match, the case the user reported by
    # watching: our CB has the ball and an opponent is pressing him):
    #
    #     the other CB within 6 m of the pressed CB    15.4%   (the football:
    #                                                        ~always)
    #     the other CB level in x (within 3 m)           15.4%   (the user's
    #                                                        observation)
    #     the CB pair's x-gap                       median 7.3 m
    #     the CB line to the CDM                  median 10.2 m   (the
    #                                                        football: ~16 m)
    #
    # The cause is CK38: "spread the pitch under pressure" pushes every
    # back-line player's y AWAY from the ball and the far-side CB DEEPER
    # (24-30 m), so the cover goes the opposite way from coming across.  In
    # the build-up that split is right (two escape lanes), but when the ball
    # is with one of the CBs, the ball-side CB is the FIRST DEFENDER and his
    # partner must be the SECOND — immediately next to him, not 30 m away.
    #
    # So the cover is a CONSTRAINT, applied after every preference (the
    # rest-defence precedent): it is not something a rule averages into.

    COVER_ENABLED: bool = True
    #: The CK38 amend: the two-escape-lane split does not fire when one of
    #: our own centre-backs is the carrier (it is a build-up pattern).  A
    #: switch of its own, so the amend can be isolated from the cover.
    BACKLINE_SPLIT_SKIPS_CB_CARRIER: bool = True
    #: the football's second-defender distance
    COVER_DIST_M: float = 6.0
    #: how far goal-side of the first defender the second sits
    COVER_GOALSIDE_M: float = 2.5
    #: how far toward the centre the second comes (he comes ACROSS)
    COVER_ACROSS_M: float = 5.5
    #: the presser's proximity to the carrier that makes the cover live
    COVER_PRESS_M: float = 8.0
    #: how close the ball must be to the carrier's feet for him to be the carrier
    COVER_CARRIER_M: float = 2.5
    #: A COVER IS AN EMERGENCY, NOT A SHAPE.  The generic ladder is a shape
    #: integrator: it trots at the role's jog speed (1.8 m/s for a CB), so a
    #: target 22 m away is never reached — measured, the cover sat a median
    #: 22.6 m from the very socket the constraint gave him.  The same reason
    #: the low-block recovery and the set-piece approach raise the speed
    #: ("the generic ladder is a shape integrator, so it trots at 0.54-0.71 m/s
    #: and never arrives").  A real cover arriving to support a pressed
    #: team-mate SPRINTS: 0.75 of top speed is 5.5 m/s.
    COVER_APPROACH_TOP_FRAC: float = 0.75
    COVER_APPROACH_GAIN: float = 1.1
    #: the CB-line-to-midfield-line distance the football gives as ~16 m; the
    #: floor is relaxed from that so the build-up support (which legitimately
    #: pulls a midfielder closer) is not outlawed
    SCREEN_LINE_GAP_MIN_M: float = 12.0
    SCREEN_ENABLED: bool = True

    def _carrier_and_presser(
        self, team_name: str, ball_x: float, ball_y: float,
    ) -> Tuple[Optional[str], Optional[str]]:
        """Our ball carrier and the opponent pressing him, or (None, None).

        The engine tracks the ball but not who holds it, so the carrier is the
        team-mate nearest the ball — the ball is at his feet.  The presser is
        the opponent nearest the carrier.
        """
        ours: Dict[str, Tuple[float, float]] = {}
        for n in self.team_rosters.get(team_name, []):
            st = self.states.get(n)
            if st is None or getattr(st, "position", "") == "GK":
                continue
            if st.current_x is None or st.current_y is None:
                continue
            ours[n] = (st.current_x, st.current_y)
        if not ours:
            return None, None
        carrier = min(
            ours,
            key=lambda n: (ours[n][0] - ball_x) ** 2 + (ours[n][1] - ball_y) ** 2,
        )
        cdist = math.hypot(ours[carrier][0] - ball_x, ours[carrier][1] - ball_y)
        if cdist > self.COVER_CARRIER_M:
            return None, None
        other = next((t for t in self.team_rosters if t != team_name), None)
        if other is None:
            return None, None
        best_d = None
        presser = None
        cx, cy = ours[carrier]
        for n in self.team_rosters.get(other, []):
            st = self.states.get(n)
            if st is None or getattr(st, "position", "") == "GK":
                continue
            if st.current_x is None or st.current_y is None:
                continue
            d = math.hypot(st.current_x - cx, st.current_y - cy)
            if best_d is None or d < best_d:
                best_d, presser = d, n
        if presser is None or best_d is None or best_d > self.COVER_PRESS_M:
            return carrier, None
        return carrier, presser

    def cover_target(
        self, team_name: str, ball_x: Optional[float], ball_y: Optional[float],
        has_ball: bool, attacks_right: bool = True,
    ) -> Dict[str, Tuple[float, float]]:
        """The SECOND DEFENDER's socket: ~6 m from the pressed first defender.

        Returns ``{name: (tx, ty)}`` or {} when the situation is not on.
        Fires only when OUR centre-back is the ball carrier and an opponent is
        pressing him — in the build-up (a midfielder has the ball) CK38's
        two-escape-lane split is correct and this must not touch it.

        The socket is the football's: goal-side of the carrier by
        ``COVER_GOALSIDE_M`` and toward the centre by ``COVER_ACROSS_M``, so the
        second defender arrives at ~``COVER_DIST_M``, INSIDE the presser, and
        takes over the marking if the carrier is beaten.
        """
        if not self.COVER_ENABLED or not has_ball:
            return {}
        if ball_x is None or ball_y is None:
            return {}
        carrier, presser = self._carrier_and_presser(team_name, ball_x, ball_y)
        if carrier is None or presser is None:
            return {}
        cst = self.states.get(carrier)
        if cst is None or getattr(cst, "position", "") != "CB":
            return {}
        covers = [n for n in self.team_rosters.get(team_name, [])
                  if (s := self.states.get(n)) is not None
                  and getattr(s, "position", "") == "CB" and n != carrier]
        if not covers:
            return {}
        # the cover is the one furthest from the ball: the other CB is the
        # one who would be the first defender if the carrier is beaten
        cover = max(covers, key=lambda n: math.hypot(
            self.states[n].current_x - ball_x,
            self.states[n].current_y - ball_y))
        own_goal_x = 0.0 if attacks_right else PITCH_X
        goal_dir = 1.0 if attacks_right else -1.0
        cx, cy = cst.current_x, cst.current_y
        tx = cx - goal_dir * self.COVER_GOALSIDE_M      # goal-side
        toward_centre = 1.0 if cy <= 34.0 else -1.0
        ty = cy + toward_centre * self.COVER_ACROSS_M   # across, inside
        tx = max(0.0, min(PITCH_X, tx))
        ty = max(1.0, min(67.0, ty))
        return {cover: (tx, ty)}

    def screen_target(
        self, team_name: str, ball_x: Optional[float], ball_y: Optional[float],
        has_ball: bool, attacks_right: bool = True,
    ) -> Dict[str, Tuple[float, float]]:
        """The MIDFIELD LINE's floor: the CDM may not collapse onto the back
        line while a centre-back is trying to play out.

        The football gives the distance between the defensive and midfield
        lines as about 16 m ("a good rule of thumb"), and measured here it is
        10.2 m when our CB is pressed and 6.2 m in the build-up.  A pivot
        level with the centre-backs gives the presser its easiest target and
        leaves the defence without its structure, so the gap is floored at
        ``SCREEN_LINE_GAP_MIN_M``.

        Returns ``{name: (tx, ty)}`` — the CDM's target, pushed UP the pitch
        (away from his own goal) to hold the line.
        """
        if not self.SCREEN_ENABLED or not has_ball:
            return {}
        if ball_x is None or ball_y is None:
            return {}
        carrier, presser = self._carrier_and_presser(team_name, ball_x, ball_y)
        if carrier is None:
            return {}
        cst = self.states.get(carrier)
        if cst is None or getattr(cst, "position", "") != "CB":
            return {}
        cbs = [n for n in self.team_rosters.get(team_name, [])
               if (s := self.states.get(n)) is not None
               and getattr(s, "position", "") == "CB"]
        cdms = [n for n in self.team_rosters.get(team_name, [])
                if (s := self.states.get(n)) is not None
                and getattr(s, "position", "") == "CDM"]
        if len(cbs) < 2 or not cdms:
            return {}
        cdm = cdms[0]
        dst = self.states[cdm]
        if dst.current_x is None or dst.current_y is None:
            return {}
        line_x = sum(self.states[n].current_x for n in cbs) / len(cbs)
        gap = abs(dst.current_x - line_x)
        if gap >= self.SCREEN_LINE_GAP_MIN_M:
            return {}       # the line already holds; nothing to do
        # push him up the pitch, away from his own goal, to open the gap
        own_goal_x = 0.0 if attacks_right else PITCH_X
        goal_dir = 1.0 if attacks_right else -1.0
        need = self.SCREEN_LINE_GAP_MIN_M
        if attacks_right:
            tx = min(PITCH_X, line_x + need)
        else:
            tx = max(0.0, line_x - need)
        return {cdm: (tx, dst.current_y)}

    # ── THE STRIKER PRESS: THE CENTRE-BACK DUEL ───────────────────────
    #
    # THE ASK (2026-11-04): "Make strikers the most pressed. The two CBs should
    # have this at the back of their heads 99% of the time: press the striker.
    # This league demands it, like the EPL — yes strikers score, but you have to
    # battle it out with your two opponent CBs."
    #
    # WHAT WAS ACTUALLY HAPPENING. Nothing asserted it. The live chain is a
    # SHAPE integrator: `defensive_block_target` gives every CB a depth slot
    # from a preset (low 19 / mid 30 / high 42 m from his own goal) and a
    # lateral half-width, and the chain then compacts that slot toward the
    # ball. The opponent's centre-forward appears nowhere in the target. The
    # only man-marking code in the engine, `MarkingEngine.assign`, runs inside
    # `PositionEngine.defensive_block`, which MatchEngine calls once a minute
    # and which returns early unless the ball is in the defending half AND
    # danger >= 25 — and even then it writes positions inside the same
    # goal-side band the block slots already occupy.
    #
    # THE MEASURED BEFORE. `tools/gates/validate_striker_press.py` runs the
    # SAME matches twice on the SAME tree — `--no-press` (this constant off)
    # and `--press` (on) — so before/after is one command, not a memory of an
    # older build. With the constraint off the striker ranks near the BOTTOM
    # of the opponent roles for how tightly he is pressed: he is defended by
    # geometry, not by a defender. The census prints both arms; the numbers
    # quoted in AGENTS.md come from it.
    #
    # WHY A CONSTRAINT AND NOT A WEIGHT. Same reason as the cover, the screen
    # and rest defence: a weight is an opinion averaged against eleven other
    # opinions, and the block anchor plus the compaction plus CK38 outvote any
    # weight small enough to be safe. Being touch-tight on the centre-forward
    # is not a preference the team can decline; it is the duel the league is
    # built on, so it takes the final say in the target chain exactly like
    # `cover_target`, and only for the two CBs.
    #
    # THE STANDOFF IS NOT CONSTANT. A CB does not stand 1.4 m from a striker
    # who is 40 m from the ball: the pass is merely longer, not impossible.
    # The distance still closes as the ball gets more playable (5.5 m at the
    # far limit, 1.4 m at his feet), giving the pair some room to organise;
    # unlike before, the assignment never switches off merely because the
    # ball is far. That is the "at the back of their heads 99% of the time"
    # demand.
    #
    # THE COVER SHADES TO THE SPINE, not to the ball. The marker shows the
    # striker away from goal; the second CB must be able to see the through
    # ball into the middle, which is where a striker actually beats a pair. So
    # the cover sits deeper on the same goal-side line and shifts toward the
    # centre of the goal, not toward the touchline the striker is standing on.
    STRIKER_PRESS_ENABLED: bool = True
    #: Touch-tight standoff (metres) when the ball is at the striker's feet.
    STRIKER_PRESS_TIGHT_M: float = 1.4
    #: Loosest standoff (metres). Deliberately below the 5-6 m window a CB
    #: passes the gate in, even at maximum playability; "99% of the time"
    #: cannot tolerate a 8 m stand-off while the striker is free to roam.
    STRIKER_PRESS_LOOSE_M: float = 5.5
    #: Any ball on the pitch can be played to the centre-forward (long balls
    #: included), so the assignment never switches off merely because the
    #: ball is far. Playability only modulates the standoff.
    STRIKER_PRESS_ENGAGE_M: float = 110.0
    #: The football's second-defender distance, behind the marker.
    STRIKER_PRESS_COVER_GAP_M: float = 5.5
    #: How far the cover shades toward the goal's centre line.
    STRIKER_PRESS_COVER_SPINE_M: float = 3.5
    #: A press is an emergency, not a shape (the `cover_target` precedent):
    #: the generic ladder trots at the CB jog speed and never arrives, so the
    #: marker sprints to his standoff.
    STRIKER_PRESS_TOP_FRAC: float = 0.80
    STRIKER_PRESS_GAIN: float = 1.2

    def striker_press_target(
        self, team_name: str, ball_x: Optional[float], ball_y: Optional[float],
        has_ball: bool, attacks_right: bool = True,
        perceived_pe=None,
    ) -> Dict[str, Tuple[float, float]]:
        """{cb_name: (tx, ty)} for the centre-backs marking the opposing striker.

        Returns {} when the team has the ball, when the opponent has nobody
        forward, or when the ball is too far from him for a pass to reach.

        The MARKER is the CB nearest the striker and stands goal-side of him at
        a standoff that closes as the ball gets playable. The COVER is the other
        CB, ``STRIKER_PRESS_COVER_GAP_M`` deeper on the same line and shaded
        toward the goal's centre, so the pair covers both the ball into feet and
        the run in behind.
        """
        if not self.STRIKER_PRESS_ENABLED or has_ball:
            return {}
        if ball_x is None or ball_y is None:
            return {}
        other = next((t for t in self.team_rosters if t != team_name), None)
        if other is None:
            return {}
        cbs: List[str] = []
        _pepos = perceived_pe if perceived_pe is not None else self
        for n in self.team_rosters.get(team_name, []):
            s = self.states.get(n)
            if s is None or getattr(s, "position", "") != "CB":
                continue
            try:
                _cx, _cy = _pepos.get_position(n)
            except Exception:
                _cx, _cy = s.current_x, s.current_y
            if _cx is None or _cy is None:
                continue
            cbs.append(n)
        if not cbs:
            return {}

        own_goal_x = 0.0 if attacks_right else self.PITCH_X_MAX
        # The striker: the opponent's most ADVANCED forward role (closest to
        # the goal we defend). With no ST/CF/SS on the pitch, the most advanced
        # opponent is who the pair picks up — a false nine is still the man in
        # the middle, and leaving him free because his shirt says RW is exactly
        # the sort of loophole this engine keeps finding.
        striker_pos = ("ST", "CF", "SS")
        best = None
        best_key = None
        fallback = None
        fallback_key = None
        for n in self.team_rosters.get(other, []):
            s = self.states.get(n)
            if s is None or getattr(s, "position", "") == "GK":
                continue
            try:
                sx, sy = _pepos.get_position(n)
            except Exception:
                sx, sy = s.current_x, s.current_y
            if sx is None or sy is None:
                continue
            key = (abs(sx - own_goal_x), abs(sy - 34.0))
            if getattr(s, "position", "") in striker_pos:
                if best_key is None or key < best_key:
                    best, best_key = n, key
            if fallback_key is None or key < fallback_key:
                fallback, fallback_key = n, key
        target_name = best or fallback
        if target_name is None:
            return {}
        sst = self.states[target_name]
        sx, sy = sst.current_x, sst.current_y

        # Ball distance modulates the standoff, but there is no free pass: any
        # ball on the pitch is on the same 105 x 68 m board and can reach the
        # centre-forward (including as a long ball). Playability makes him a
        # little looser; it never makes him a non-issue.
        ball_to_striker = math.hypot(ball_x - sx, ball_y - sy)
        if ball_to_striker > self.STRIKER_PRESS_ENGAGE_M:
            return {}  # practical only for off-pitch coordinates
        prox = 1.0 - min(1.0, ball_to_striker / self.STRIKER_PRESS_ENGAGE_M)
        standoff = (self.STRIKER_PRESS_LOOSE_M
                    + (self.STRIKER_PRESS_TIGHT_M - self.STRIKER_PRESS_LOOSE_M)
                    * prox)

        # Goal-side direction: from the striker toward the middle of the goal
        # he attacks. That is where the marker stands to show him away.
        gx, gy = own_goal_x, 34.0
        vx, vy = gx - sx, gy - sy
        norm = math.hypot(vx, vy)
        if norm < 1e-6:
            vx, vy, norm = (1.0 if attacks_right else -1.0), 0.0, 1.0
        ux, uy = vx / norm, vy / norm

        def _cb_xy(nm):
            try:
                return _pepos.get_position(nm)
            except Exception:
                st = self.states[nm]
                return st.current_x, st.current_y
        marker = min(cbs, key=lambda n: math.hypot(_cb_xy(n)[0] - sx, _cb_xy(n)[1] - sy))
        out: Dict[str, Tuple[float, float]] = {
            marker: (max(0.0, min(self.PITCH_X_MAX, sx + ux * standoff)),
                     max(0.0, min(self.PITCH_Y_MAX, sy + uy * standoff))),
        }
        covers = [n for n in cbs if n != marker]
        if covers:
            cover = covers[0]
            depth = standoff + self.STRIKER_PRESS_COVER_GAP_M
            cx = sx + ux * depth
            cy = sy + uy * depth
            # Shade toward the centre of the goal: the through ball is the
            # pass that beats a pair, so the second man owns it.
            spine = max(-1.0, min(1.0, (34.0 - cy) / 14.0))
            cy += spine * self.STRIKER_PRESS_COVER_SPINE_M
            out[cover] = (max(0.0, min(self.PITCH_X_MAX, cx)),
                          max(0.0, min(self.PITCH_Y_MAX, cy)))
        return out

    def rest_defence_clamp(
        self, tx: float, ty: float, ball_x: float, attacks_right: bool,
    ) -> Tuple[float, float]:
        """Pin a target behind the ball. Pure depth clamp; y is left alone.

        Leaving y untouched is the point. The constraint is about DEPTH — "a
        body between the ball and our goal" — so re-stamping his lateral
        position would be a second, unrequested opinion about shape, and would
        collapse the width that CK35 spends its life re-asserting.
        """
        nx = tx if attacks_right else PITCH_X - tx
        ball_nx = ball_x if attacks_right else PITCH_X - ball_x
        rest_nx = ball_nx - self.REST_DEFENCE_GAP_M
        if nx <= rest_nx:
            return tx, ty
        clamped = rest_nx if attacks_right else PITCH_X - rest_nx
        return max(0.0, min(PITCH_X, clamped)), ty

    # ── CENTRE-BACK ATTACKING ADVANCE CEILING (positional play) ────────
    # In open play, CBs step into the middle third to circulate the ball and lock
    # the halfway line for rest defence, but NEVER venture into the final third
    # (nx >= 70m) or opponent box. Attacking set-pieces override this via
    # setpiece_target.
    CB_MAX_ADVANCE_NX: float = 58.0   # metres from own goal line — open-play advance ceiling for CBs

    def cb_advance_clamp(
        self, tx: float, attacks_right: bool,
    ) -> float:
        """Prevent an outfield CB from drifting beyond his attacking ceiling in open play.

        In positional play, CBs step up into the middle third to support circulation
        and secure rest defence, but NEVER venture into the opponent's final third
        (nx >= 70m) or penalty area in open play. Clamps depth (x) only; y is left alone.
        """
        nx = tx if attacks_right else PITCH_X - tx
        if nx <= self.CB_MAX_ADVANCE_NX:
            return tx
        clamped = self.CB_MAX_ADVANCE_NX if attacks_right else PITCH_X - self.CB_MAX_ADVANCE_NX
        return max(0.0, min(PITCH_X, clamped))

    # ── STRIKER RUNS, WIRED LIVE ──────────────────────────────────────
    #
    # striker_behavior.py was fully built and never reachable from a match:
    # its only consumer, _striker_run_step, is called from drift_minute, and
    # MatchEngine never calls drift_minute. So the three striker principles the
    # positional-play book is most specific about — run in behind, drop to
    # link, attack a post channel — had no effect on a single match, and the
    # striker's only live contribution was the false-nine RECEIVE bonus in
    # attacking_matrix (a pass-value term, not movement).
    #
    # What it needs from the live loop that it did not have:
    #   * a TARGET, not a position write. _striker_run_step assigns
    #     state.current_x directly, which is a per-minute net delta and would
    #     fight the 10 Hz integrator if driven at tick rate. Here it is a
    #     target steer, exactly like CK36/CK37/CK38, and the integrator
    #     pace-caps the travel.
    #   * a decision cadence slower than the tick. decide_run draws from
    #     random; at 10 Hz that is a coin flip ten times a second, the run mode
    #     would flicker, and the RNG stream would be consumed ~10x per player
    #     per second. The caller caches per (team, minute) — the same
    #     granularity _striker_run_step used via last_active_minute.
    STRIKER_RUNS_LIVE: bool = True
    STRIKER_RUN_BLEND: float = 0.30   # target steer weight

    @staticmethod
    def _deterministic_rng(*parts) -> Callable[[], float]:
        """A counter-based [0,1) stream keyed on ``parts``.

        The run decision is made once a minute, but it still needs a coin flip,
        and ``random.random()`` is the wrong coin: every draw taken here shifts
        the football stream, and the project's own top open bug is that a match
        is not reproducible from ``random.seed`` (AGENTS.md). Adding a consumer
        makes that worse, so this layer takes none.

        crc32 rather than ``hash()`` because builtin string hashing is salted
        per process - the same rule the world layer follows for exactly this
        reason (``world/squads.py``, ``world/proof.py``). The counter keeps
        successive calls distinct, so a single decision can draw three times
        and still be reproducible.
        """
        key = "|".join(str(p) for p in parts)
        counter = [0]

        def _next() -> float:
            v = zlib.crc32(f"{key}#{counter[0]}".encode("utf-8"))
            counter[0] += 1
            return v / 4294967296.0

        return _next

    def _opponent_shape_shims(self, team_name: str) -> List:
        """Opponent players as the minimal duck-type StrikerBehaviorEngine reads.

        ``last_line_gap`` needs only ``.name`` and ``.position``; the live loop
        has spatial states, not PlayerProfile objects. Built here so the engine
        stays ignorant of which of the two it was handed.
        """
        other = next((t for t in self.team_rosters if t != team_name), None)
        if other is None:
            return []
        out = []
        for n in self.team_rosters.get(other, []):
            st = self.states.get(n)
            if st is None:
                continue
            out.append(_ShapeShim(n, getattr(st, "position", "")))
        return out

    def striker_run_targets(
        self, team_name: str, ball_x: Optional[float], ball_y: Optional[float],
        has_ball: bool, attacks_right: bool = True,
        stamina_pct: float = 100.0, minute: Optional[int] = None,
    ) -> Dict[str, Tuple[float, float, float]]:
        """{name: (blend, tx, ty)} for each ST/CF committing to a run.

        Empty when out of possession (decide_run declines anyway) or when no
        ball, so a stale call cannot steer a striker at a remembered position.

        ``minute`` keys the decision's RNG so the flip is reproducible per
        (team, striker, minute) and consumes nothing from the global stream.

        Returns {name: (blend, tx, ty, mode)}. The MODE is the decision the
        engine actually made ("behind" / "hold" / "box") and used to be
        dropped here, leaving only a position delta downstream - which cannot
        tell an instructed in-behind run from a shape-compaction drift.
        """
        if not self.STRIKER_RUNS_LIVE or not has_ball:
            return {}
        if ball_x is None or ball_y is None:
            return {}
        defenders = self._opponent_shape_shims(team_name)
        _st_read_flag = str(os.environ.get("PLOFA_STRIKER_READ", "1")).strip().lower() not in ("0", "false", "no")
        # Caller may pass a cache key tuple (team, minute, zone) as `minute`.
        if isinstance(minute, (tuple, list)):
            _minute_val = int(minute[1]) if len(minute) > 1 and minute[1] is not None else 0
        else:
            try:
                _minute_val = int(minute or 0)
            except Exception:
                _minute_val = 0
        out: Dict[str, Tuple[float, float, float, str]] = {}
        for name in self.team_rosters.get(team_name, []):
            st = self.states.get(name)
            if st is None or getattr(st, "position", "") not in ("ST", "CF"):
                continue
            prof = self.striker_registry.get(name)
            if prof is None:
                continue
            _d_use = defenders
            _pe_use = self
            _bx, _by = ball_x, ball_y
            _rng = self._deterministic_rng(team_name, name, minute)
            if _st_read_flag:
                try:
                    from fullback_support import build_player_read as _pr, perceived_opponents as _po, deterministic_rng as _dr
                    _now = float(getattr(self, "_match_clock_s", 0.0) or 0.0)
                    _read = _pr(self, team_name, None, name, getattr(st, "position", "ST"),
                                ball_x, ball_y, attacks_right, _now, _now / 60.0,
                                players_by_name=None, opp_players=list(defenders))
                except Exception:
                    _read = None
                if _read is not None:
                    _d_use = _po(_read)
                    _pe_use = _read
                    _bx, _by = _read.ball_x, _read.ball_y
                    _rng = _dr(name, _minute_val, "st")
            m = StrikerBehaviorEngine.decide_run(
                prof, st.current_x, st.current_y, attacks_right, _bx, _by,
                in_possession=True, defenders=_d_use, position_engine=_pe_use,
                anchor_y=st.home_y, stamina_pct=stamina_pct,
                rng=_rng,
            )
            if m is None:
                continue
            if m == "behind":
                line = prof.offside_line_nx(attacks_right, _d_use, _pe_use)
                target = prof.run_behind_target(attacks_right, st.home_y, line)
            elif m == "hold":
                target = prof.hold_up_target(_bx, _by, attacks_right,
                                             striker_x=st.current_x,
                                             pin_floor_nx=66.0)
            else:   # "box"
                target = prof.box_arrival_target(_bx, _by, attacks_right)
            tx, ty = target
            # Same pressure-bend the per-minute step used: a run into a
            # pressed pocket is abandoned for the safer anchor, so a striker
            # does not jog into three men every time the channel is nominally open.
            press = self._opponent_pressure_at(
                tx, ty, _d_use, _bx, _by, attacks_right)
            if press > 0.55:
                tx += (st.home_x - tx) * 0.35
                ty += (st.home_y - ty) * 0.30
            out[name] = (self.STRIKER_RUN_BLEND,
                         max(0.0, min(PITCH_X, tx)), max(0.0, min(PITCH_Y, ty)),
                         m)
        return out

    GK_BUILD_UP_LOW_NX: float = 22.0    # below this the ball is in the keeper's
                                        # dead-zone — hold near the line
    GK_BUILD_UP_ADVANCE_NX: float = 55.0  # beyond this the attacking-crash
                                          # GK step-up (opponent half) owns the shape
    GK_BUILD_UP_SOCKET: float = 24.0    # sweeper-keeper build-out post off his line
    GK_BUILD_UP_PULL: float = 0.25      # per-tick steer weight (pace-capped jog)

    def gk_build_up_advance(
        self, team_name: str, ball_x: Optional[float], ball_y: Optional[float],
        has_ball: bool, attacks_right: bool = True,
    ) -> Optional[Tuple[float, float]]:
        """Checkpoint 37 — SWEEPER-KEEPER BUILD-OUT ADVANCE.

        The keeper is the free-man release for the back line, but only when he
        OFFERS HIMSELF. The old keeper read was purely reactive: he sat on his
        line until a midfield reset planted him at x≈28 (the record_touch clamp),
        at which point the carrier was already 30-40m gone — the "back-pass"
        became a 35m+ diagonally-risky heave, so the 30m back-bump gate (new in
        Checkpoint 37) starved him of feeds entirely.

        Modern GK-as-sweeper build-out (Ederson/Neuer/ter Stegen): while the
        team builds from inside its own two-thirds, the keeper slides OUT to a
        ~24m socket so the CB/CDM/FB always has a genuine SHORT back bump (a
        10-30m ball to the keeper is a routine high-%, low-risk pass). He holds
        near the line when the ball is in his own six-yard dead zone, stands off
        when the opponent has the ball (defensive_block owns him there), and
        hands over to the existing opponent-half attack step-up beyond midfield.
        Returns (tx, ty) to steer toward, or None when no build-out is on.
        """
        if not has_ball or ball_x is None or ball_y is None:
            return None
        gk = next(
            (self.states[n] for n in self.team_rosters.get(team_name, [])
             if (st := self.states.get(n)) is not None
             and st.position == "GK"),
            None,
        )
        if gk is None:
            return None
        own_goal_x = 0.0 if attacks_right else 105.0
        sign = 1.0 if attacks_right else -1.0
        nx = ball_x if attacks_right else 105.0 - ball_x
        if nx < self.GK_BUILD_UP_LOW_NX:
            gx = own_goal_x + 12.0 * sign            # near the line, dead zone
        elif nx <= self.GK_BUILD_UP_ADVANCE_NX:
            gx = own_goal_x + self.GK_BUILD_UP_SOCKET * sign
        else:
            return None                              # opponent half — crash owns GK
        gy = 34.0 + (ball_y - 34.0) * 0.30           # slide light toward ball side
        gx = max(0.0, min(105.0, gx))
        gy = max(0.0, min(68.0, gy))
        return (gx, gy)

    def _opponent_pressure_at(
        self, x: float, y: float,
        opponents: Optional[List], ball_x: float, ball_y: float,
        attacks_right: bool,
    ) -> float:
        """
        Rough counter-press pressure at (x, y): inverse-distance sum of
        nearby opponents (and the loose ball). 0 (open lane) → ~1 (trap).
        Used by _wide_run_step to check a runner off a pressing trap.
        """
        if not opponents:
            return 0.0
        s = 0.0
        for o in opponents:
            oname = getattr(o, "name", None)
            if oname is None:
                continue
            ox, oy = self.get_position(oname)
            d = math.hypot(ox - x, oy - y)
            if d < 25.0:
                s += (25.0 - d) / 25.0
        if ball_x is not None and ball_y is not None:
            db = math.hypot(ball_x - x, ball_y - y)
            if db < 18.0:
                s += (18.0 - db) / 18.0 * 0.6
        return min(1.0, s / 2.5)

    # ── POSSESSION LADDER (2026-12-17, OFF by default) ────────────────
    def possession_ladder(
        self, team_name: str, carrier_x: float, carrier_y: float,
        attacks_right: Optional[bool] = None,
        offside_nx: Optional[float] = None,
    ) -> Dict[str, Tuple[float, float, float]]:
        """``{name: (blend, tx, ty)}`` - the team's chain off the carrier.

        In possession only (the caller gates that).  Each outfield role is
        assigned a rung by priority (see ``assign_ladder``), the assignment is
        held until the carrier moves ``LADDER_HYSTERESIS_M``, and each man's
        target is his band's geometry, clamped for offside and for his own
        formation envelope.

        Returns ``{}`` when the ladder is disarmed - the identity arm - so a
        caller never needs a second flag check.
        """
        if not POSSESSION_LADDER:
            return {}
        if attacks_right is None:
            attacks_right = self.team_attacks_right.get(team_name, True)
        roster = self.team_rosters.get(team_name, []) or []
        if not roster:
            return {}

        held = self._ladder_hold.get(team_name)
        if held is not None and math.hypot(
                carrier_x - held["cx"], carrier_y - held["cy"]
        ) < LADDER_HYSTERESIS_M:
            chain = held["chain"]
        else:
            roles = [getattr(self.states.get(n), "position", "") or ""
                     for n in roster]
            chain = assign_ladder(roles)
            self._ladder_hold[team_name] = {
                "cx": carrier_x, "cy": carrier_y, "chain": chain}

        out: Dict[str, Tuple[float, float, float]] = {}
        for rung, slots in chain.items():
            for i in slots:
                if i >= len(roster):
                    continue
                name = roster[i]
                st = self.states.get(name)
                if st is None:
                    continue
                target = ladder_targets(
                    carrier_x, carrier_y, attacks_right,
                    getattr(st, "position", "") or "",
                    formation_x=getattr(st, "home_x", None),
                    offside_nx=offside_nx, rung=rung,
                    home_y=getattr(st, "home_y", None))
                if target is not None:
                    out[name] = (LADDER_BLEND, target[0], target[1])
        return out

    # ── LIVE RUN TARGETS (wide / CM / CAM), and the striker layer above ──
    #
    # The three dormant run-steps decided real football — byline drive, cut
    # inside, box entry, overlap, underlap, tuck, drop to receive, carry, late
    # arrival, orbit, #10 pocket roam — and MatchEngine never called
    # drift_minute, so none of it happened in a match. What DID happen is the
    # passing half of positional play: attacking_matrix rewards a receiver in a
    # half-space and the triangle rule steers toward a passing socket. The ball
    # was offered the pocket and the pocket was empty. This is the movement half.
    OFFBALL_RUNS_LIVE: bool = True
    OFFBALL_RUN_BLEND_WIDE: float = 0.30
    OFFBALL_RUN_BLEND_MID: float = 0.28
    # The CAM's own dormant pull was 0.40 + an awareness bonus, and the pocket
    # roam is the least replaceable movement in the sim (he is the hub), so his
    # weight is used as-is rather than re-tuned down.

    def offball_run_targets(
        self, team_name: str, ball_x: Optional[float], ball_y: Optional[float],
        has_ball: bool, attacks_right: bool = True,
        opp_block=None, minute: Optional[int] = None,
        now_s: Optional[float] = None,
    ) -> Dict[str, Tuple[float, float, float, str]]:
        """{name: (blend, tx, ty, mode)} for every non-striker run, live.

        Merges the wide (incl. FULLBACK advance), CM and CAM decisions. The
        striker layer is a separate method so its Law-11 offside logic and its
        deterministic coin stay together; the caller merges the two.

        In-possession only: all three engines assume a team that has the ball,
        and steering a runner while defending is the shape layer's job.
        """
        if not self.OFFBALL_RUNS_LIVE or not has_ball:
            return {}
        if ball_x is None or ball_y is None:
            return {}
        out: Dict[str, Tuple[float, float, float, str]] = {}
        defenders = self._opponent_shape_shims(team_name)
        # Snapshot/restore so the engines' internal random.random() calls do
        # not advance the football stream. See the module note above.
        rng_state = random.getstate()
        try:
            for name, (mode, tx, ty) in self._wide_run_targets(
                    team_name, ball_x, ball_y, attacks_right, defenders,
                    now_s=now_s).items():
                out[name] = (self.OFFBALL_RUN_BLEND_WIDE, tx, ty, mode)
            for name, (mode, tx, ty) in self._midfield_run_targets(
                    team_name, ball_x, ball_y, attacks_right, defenders,
                    opp_block).items():
                out[name] = (self.OFFBALL_RUN_BLEND_MID, tx, ty, mode)
            if minute is not None:
                for name, (weight, tx, ty) in self._cam_pocket_targets(
                        team_name, ball_x, ball_y, attacks_right, minute).items():
                    out[name] = (weight, tx, ty, "roam")
        finally:
            random.setstate(rng_state)
        # The MODE is carried through so the caller can record the DECISION,
        # not merely its positional effect. It used to be dropped here, which
        # is why the exporter could only guess at runs from geometry.
        return {
            name: (blend, max(0.0, min(PITCH_X, tx)), max(0.0, min(PITCH_Y, ty)), mode)
            for name, (blend, tx, ty, mode) in out.items()
        }

    def _wide_run_targets(
        self, team_name: str, ball_x: float, ball_y: float,
        attacks_right: bool, opponent_players: Optional[List],
        now_s: Optional[float] = None,
    ) -> Dict[str, Tuple[str, float, float]]:
        """{name: (mode, tx, ty)} for LW/RW/LB/RB runs - DECISION ONLY.

        Split out of _wide_run_step so the live 10 Hz loop can consume the same
        decisions as a TARGET STEER rather than as a position write. The step's
        write is a once-per-minute net delta; the live loop's own integrator
        does the travel and needs the decision available on its own cadence.

        This carries the FULLBACK advance modes as well as the winger's - they
        lived in the same method, so overlap / underlap / tuck were dead in a
        match for the same reason the winger's were.

        Deliberately has no `last_active_minute` guard: that guard exists to
        protect RECORDED TOUCH COORDINATES, which is the step's business. The
        live loop has a stronger equivalent already - it returns early for
        anyone in _on_ball_this_minute.
        """
        out: Dict[str, Tuple[str, float, float]] = {}
        if ball_x is None or ball_y is None:
            return out
        sign = 1.0 if attacks_right else -1.0
        for name in self.team_rosters.get(team_name, []):
            state = self.states.get(name)
            if state is None or state.position not in ("LW", "RW", "LB", "RB"):
                continue
            anchor_y = state.home_y
            pos = state.position
            target = None
            mode = None

            if pos in ("LW", "RW"):
                wp = self.winger_registry.get(name)
                if wp is not None:
                    _wg_decide = str(os.environ.get("PLOFA_WINGER_READ", "1")).strip().lower() not in ("0", "false", "no")
                    x, y = state.current_x, state.current_y
                    _wg_defenders = opponent_players
                    _wg_pe = self
                    _wg_ball_x, _wg_ball_y = ball_x, ball_y
                    _wg_rng = None
                    if _wg_decide:
                        try:
                            from fullback_support import build_player_read as _wg_build, perceived_opponents as _wg_opps, deterministic_rng as _wg_drng
                            _wg_clock = now_s
                            if _wg_clock is None:
                                _wg_clock = float(getattr(self, "_match_clock_s", 0.0) or 0.0)
                            _wg_clock = float(_wg_clock or 0.0)
                            _wg_read = _wg_build(
                                self, team_name, None, name, pos,
                                ball_x, ball_y, attacks_right,
                                _wg_clock, _wg_clock / 60.0,
                                players_by_name=None,
                                opp_players=list(opponent_players or []),
                            )
                        except Exception:
                            _wg_read = None
                        if _wg_read is not None:
                            _wg_defenders = _wg_opps(_wg_read)
                            _wg_pe = _wg_read
                            _wg_ball_x, _wg_ball_y = _wg_read.ball_x, _wg_read.ball_y
                            _wg_rng = _wg_drng(name, int(_wg_clock / 60.0), "wg")
                    if WingerBehaviorEngine.should_drive_byline(
                            wp, x, y, attacks_right,
                            defenders=_wg_defenders, position_engine=_wg_pe,
                            anchor_y=anchor_y, rng=_wg_rng):
                        mode = "byline"
                        tx = min(max(x + sign * 14.0, 70.0), 98.0) if attacks_right \
                            else max(min(x + sign * 14.0, 35.0), 7.0)
                        ty = y + (anchor_y - y) * 0.40
                        target = (tx, ty)
                    elif WingerBehaviorEngine.should_cut_inside(
                            wp, x, y, attacks_right,
                            defenders=_wg_defenders, position_engine=_wg_pe,
                            anchor_y=anchor_y, rng=_wg_rng):
                        mode = "cut"
                        tx = min(x + sign * 10.0, 92.0) if attacks_right \
                            else max(x + sign * 10.0, 13.0)
                        half_y = anchor_y + (CENTER_Y - anchor_y) * 0.55
                        target = (tx, half_y)
                    elif WingerBehaviorEngine.should_enter_box(
                            wp, x, y, attacks_right,
                            ball_on_opposite_flank=abs(_wg_ball_y - anchor_y) > 18.0,
                            rng=_wg_rng):
                        mode = "box"
                        tx = min(max(x + sign * 6.0, 80.0), 96.0) if attacks_right \
                            else max(min(x + sign * 6.0, 25.0), 9.0)
                        ty = WingerBehaviorEngine.back_post_target_y(wp, _wg_ball_y)
                        target = (tx, ty)
            else:  # LB / RB
                _fb_decide = str(os.environ.get("PLOFA_FB_SUPPORT_DECIDE", "1")).strip().lower() not in ("0", "false", "no")
                if _fb_decide:
                    # Single owner when flag ON: match_engine._offball_move_player
                    # makes the perceived-read support decision and nudges the body.
                    # Do not emit a competing advance target here.
                    continue
                fb = self.fullback_registry.get(name)
                if fb is not None:
                    tucking = (fb.tuck_instinct > 0.30
                               and fb.in_tuck_zone(ball_x, attacks_right))
                    may_advance = FullbackBehaviorEngine.should_advance(
                        fb, state.current_x, state.current_y, attacks_right,
                        ball_x, ball_y, in_possession=True, anchor_y=anchor_y,
                    )
                    if tucking or may_advance:
                        m = FullbackBehaviorEngine.choose_advance_mode(
                            fb, state.current_x, state.current_y, attacks_right,
                            ball_x, ball_y, defenders=opponent_players,
                            position_engine=self, anchor_y=anchor_y,
                        )
                        if m in ("overlap", "underlap", "tuck"):
                            mode = m
                            target = fb.advance_run_target(
                                state.current_x, state.current_y, attacks_right,
                                anchor_y=anchor_y, mode=m,
                            )

            if target is None:
                continue

            # ── SHAPE-AWARE: bend the run off a counter-press trap ──
            tx, ty = target
            press = self._opponent_pressure_at(
                tx, ty, opponent_players, ball_x, ball_y, attacks_right)
            if press > 0.55:
                tx = tx + (state.home_x - tx) * 0.35
                ty = ty + (anchor_y - ty) * 0.30
                target = (tx, ty)
            out[name] = (mode, tx, ty)
        return out

    def _wide_run_step(
        self,
        team_name: str, minute: int,
        ball_x: Optional[float], ball_y: Optional[float],
        attacks_right: bool, opponent_players: Optional[List],
        now_s: Optional[float] = None,
    ) -> None:
        """
        Checkpoint 32b - CONTINUOUS, SHAPE-AWARE wide runs.

        For each winger/fullback NOT just involved this minute, decide a run
        target from the behavior engines (winger: byline drive / cut inside /
        box entry; fullback: overlap / underlap / tuck), then walk toward it at
        a pace-capped rate so a run unfolds as a trajectory rather than a jump.
        A target sitting under a counter-press trap is bent back toward
        home/width so the runner checks his run instead of sprinting in.

        Runs fire only on a genuine behavior-engine decision; with no run on,
        the cached target is cleared and the player settles via the normal
        pulls, so static circulation is untouched.

        The DECISION lives in _wide_run_targets; this method only walks.
        """
        for name in self.team_rosters.get(team_name, []):
            state = self.states.get(name)
            if state is None or state.position not in ("LW", "RW", "LB", "RB"):
                continue
            if state.last_active_minute == minute:
                continue  # touch coordinates are authoritative
            if ball_x is None or ball_y is None:
                state.run_mode = None
                continue
            entry = self._wide_run_targets(
                team_name, ball_x, ball_y, attacks_right, opponent_players,
                now_s=now_s if now_s is not None else float(minute) * 60.0,
            ).get(name)
            if entry is None:
                state.run_mode = None
                continue
            mode, tx, ty = entry
            # - CONTINUITY: pace-capped travel toward cached target -
            state.run_target_x, state.run_target_y, state.run_mode = (
                tx, ty, mode)
            dx = tx - state.current_x
            dy = ty - state.current_y
            dist = math.hypot(dx, dy)
            if dist < 1e-4:
                continue
            step = min(dist, state.top_speed_mpm)
            state.current_x += dx / dist * step
            state.current_y += dy / dist * step

    # How far a midfielder may sit from the ball's side and still drop into the
    # central build-up pocket. The drop pocket is BETWEEN THE CENTRE-BACKS, so
    # dropping a far-side midfielder is a long lateral slide toward the ball -
    # it collapses exactly the width CK35 works to hold, and it broke
    # test_triangle_support ("Far CM should not drift toward the ball side").
    # Dropping is for the midfielder who is already on the ball's side, where
    # "come short and central" is a couple of metres, not fourteen.
    CM_DROP_SIDE_TOL_M: float = 18.0

    def _midfield_run_targets(
        self, team_name: str, ball_x: float, ball_y: float,
        attacks_right: bool, opponent_players: Optional[List],
        opp_block=None, key: Optional[tuple] = None,
    ) -> Dict[str, Tuple[str, float, float]]:
        """{name: (mode, tx, ty)} for CM runs - DECISION ONLY.

        Split out of _midfield_run_step for the live 10 Hz loop, exactly as
        _wide_run_targets was. Without this the CM had no live run behaviour
        at all: drop-to-receive, carry forward, late box arrival and orbit all
        lived only under drift_minute, which MatchEngine never calls.

        `committed_carry` lives HERE, not in the write loop: it is a team-level
        rule (only one midfielder may vacate the pivot at a time) and the helper
        is what the live path calls exactly once per team per decision.
        """
        out: Dict[str, Tuple[str, float, float]] = {}
        if ball_x is None or ball_y is None:
            return out
        sign = 1.0 if attacks_right else -1.0
        committed_carry = False
        block_channels = getattr(opp_block, "channels", None) if opp_block else None
        _mf_read_flag = str(os.environ.get("PLOFA_MIDFIELD_READ", "1")).strip().lower() not in ("0", "false", "no")
        for name in self.team_rosters.get(team_name, []):
            state = self.states.get(name)
            if state is None or state.position != "CM":
                continue
            prof = self.midfield_registry.get(name)
            if prof is None:
                continue
            anchor_y = state.home_y
            x, y = state.current_x, state.current_y
            target = None
            mode = None
            _d_use = opponent_players
            _pe_use = self
            _bx, _by = ball_x, ball_y
            _rng = None
            if _mf_read_flag:
                try:
                    from fullback_support import build_player_read as _pr, perceived_opponents as _po, deterministic_rng as _dr
                    _now = float(getattr(self, "_match_clock_s", 0.0) or 0.0)
                    _read = _pr(self, team_name, None, name, "CM",
                                ball_x, ball_y, attacks_right, _now, _now / 60.0,
                                players_by_name=None, opp_players=list(opponent_players or []))
                except Exception:
                    _read = None
                if _read is not None:
                    _d_use = _po(_read)
                    _pe_use = _read
                    _bx, _by = _read.ball_x, _read.ball_y
                    _rng = _dr(name, int(_now / 60.0), "cm")

            m = MidfielderBehaviorEngine.decide_run(
                prof, x, y, attacks_right, _bx, _by,
                in_possession=True, defenders=_d_use,
                position_engine=_pe_use, anchor_y=anchor_y,
                block_channels=block_channels,
                rng=_rng,
            )
            # Coordination: only ONE midfielder commits a carry per tick so
            # the pivot isn't vacated by two runners at once.
            if m == "carry" and committed_carry:
                m = None
            # A midfielder more than CM_DROP_SIDE_TOL_M from the ball's side is
            # the FAR-SIDE player, and his only run is orbit. drop, carry and
            # late all steer toward the ball's side, so letting the far man take
            # any of them collapses the width CK35 exists to hold - which is what
            # the triangle suite caught (far CM 24.0 -> 26.3). A drop-only guard
            # did not fix it: `carry` was doing the pulling.
            _bside = 1.0 if ball_y >= CENTER_Y else -1.0
            _pside = 1.0 if y >= CENTER_Y else -1.0
            if _bside != _pside and abs(y - ball_y) > self.CM_DROP_SIDE_TOL_M:
                if m != "orbit":
                    m = None
            if m == "drop":
                target = prof.drop_target(attacks_right, anchor_y)
                mode = "drop"
            elif m == "carry":
                target = MidfielderBehaviorEngine.carry_target(
                    prof, x, y, attacks_right, anchor_y,
                    defenders=_d_use, position_engine=_pe_use)
                mode = "carry"
                committed_carry = True
            elif m == "late":
                target = prof.box_arrival_target(_bx, _by, attacks_right)
                mode = "late"
            elif m == "orbit":
                target = prof.orbit_target(
                    x, y, _bx, _by, attacks_right, anchor_y,
                    block_channels=block_channels,
                    defenders=_d_use, position_engine=_pe_use)
                mode = "orbit"

            if target is None:
                continue

            tx, ty = target
            press = self._opponent_pressure_at(
                tx, ty, opponent_players, ball_x, ball_y, attacks_right)
            if press > 0.55:
                tx = tx + (state.home_x - tx) * 0.35
                ty = ty + (anchor_y - ty) * 0.30
                target = (tx, ty)
            out[name] = (mode, tx, ty)
        return out

    def _midfield_run_step(
        self,
        team_name: str, minute: int,
        ball_x: Optional[float], ball_y: Optional[float],
        attacks_right: bool, opponent_players: Optional[List],
        opp_block=None,
    ) -> None:
        """
        Checkpoint 33 - CONTINUOUS, SHAPE-AWARE central-midfield runs (CM).

        CMs decide a run from the MidfielderBehaviorEngine: drop to receive
        (pivot), carry forward through the lines, a late box arrival, or drift
        to the far-side open channel (orbit). The target is cached and travelled
        at a pace-capped rate, bending off opponent pressure.

        CAMs are NOT handled here - their between-the-lines movement is owned by
        _cam_pocket_roam, to avoid double-moving them.

        The DECISION lives in _midfield_run_targets; this method only walks.
        """
        for name in self.team_rosters.get(team_name, []):
            state = self.states.get(name)
            if state is None or state.position != "CM":
                continue
            if state.last_active_minute == minute:
                continue
            if ball_x is None or ball_y is None:
                state.run_mode = None
                continue
            entry = self._midfield_run_targets(
                team_name, ball_x, ball_y, attacks_right, opponent_players,
                opp_block,
            ).get(name)
            if entry is None:
                state.run_mode = None
                continue
            mode, tx, ty = entry
            state.run_target_x, state.run_target_y, state.run_mode = (
                tx, ty, mode)
            dx = tx - state.current_x
            dy = ty - state.current_y
            dist = math.hypot(dx, dy)
            if dist < 1e-4:
                continue
            step = min(dist, state.top_speed_mpm)
            state.current_x += dx / dist * step
            state.current_y += dy / dist * step

    def _midfield_defensive_step(
        self,
        team_name: str, minute: int,
        ball_x: Optional[float], ball_y: Optional[float],
        attacks_right: bool, opponent_players: Optional[List],
    ) -> None:
        """
        Checkpoint 33c — CONTINUOUS, shape-aware OUT-OF-POSSESSION
        midfield movement (CM + CAM). Driven by the MidfielderBehaviorEngine's
        decide_defensive_role: a ball-winner steps onto the carrier
        (press_target), a holder drops to screen the block (recover_target),
        and everyone else holds the shape. Pace-capped by top_speed_mpm, and
        still bounded by the continuity clamp in the caller.
        """
        if ball_x is None or ball_y is None:
            return
        for name in self.team_rosters.get(team_name, []):
            state = self.states.get(name)
            if state is None or state.position not in ("CM", "CAM"):
                continue
            if state.last_active_minute == minute:
                continue
            prof = self.midfield_registry.get(name)
            if prof is None:
                continue
            x, y = state.current_x, state.current_y
            anchor_y = state.home_y
            role = MidfielderBehaviorEngine.decide_defensive_role(
                prof, x, y, attacks_right, ball_x, ball_y,
                opponent_players, self,
            )
            if role == "press":
                target = prof.press_target(x, y, opponent_players, self, attacks_right)
            elif role == "recover":
                target = prof.recover_target(attacks_right, anchor_y)
            else:
                target = None
            if target is None:
                continue
            tx, ty = target
            dx = tx - state.current_x
            dy = ty - state.current_y
            dist = math.hypot(dx, dy)
            if dist < 1e-4:
                continue
            step = min(dist, state.top_speed_mpm)
            state.current_x += dx / dist * step
            state.current_y += dy / dist * step

    def _striker_run_step(
        self,
        team_name: str, minute: int,
        ball_x: Optional[float], ball_y: Optional[float],
        attacks_right: bool, opponent_players: Optional[List],
    ) -> None:
        """
        Checkpoint 33 — CONTINUOUS, SHAPE-AWARE striker runs (ST/CF).

        Strikers decide a run from the StrikerBehaviorEngine: run in
        behind the last line, drop to link (hold-up), or attack a post
        channel in the box. Cached + pace-capped + pressure-bent, same as
        the other run steps. (Strikers are also nudged by _attacker_space_run;
        this adds the archetype-specific, decision-gated runs on top.)
        """
        for name in self.team_rosters.get(team_name, []):
            state = self.states.get(name)
            if state is None or state.position not in ("ST", "CF"):
                continue
            if state.last_active_minute == minute:
                continue
            if ball_x is None or ball_y is None:
                state.run_mode = None
                continue
            prof = self.striker_registry.get(name)
            if prof is None:
                continue
            anchor_y = state.home_y
            x, y = state.current_x, state.current_y
            m = StrikerBehaviorEngine.decide_run(
                prof, x, y, attacks_right, ball_x, ball_y,
                in_possession=True, defenders=opponent_players,
                position_engine=self, anchor_y=anchor_y,
            )
            target = None
            mode = None
            if m == "behind":
                target = prof.run_behind_target(attacks_right, anchor_y)
                mode = "behind"
            elif m == "hold":
                target = prof.hold_up_target(ball_x, ball_y, attacks_right,
                                             striker_x=x,
                                             pin_floor_nx=66.0)
                mode = "hold"
            elif m == "box":
                target = prof.box_arrival_target(ball_x, ball_y, attacks_right)
                mode = "box"

            if target is None:
                state.run_mode = None
                continue

            tx, ty = target
            press = self._opponent_pressure_at(
                tx, ty, opponent_players, ball_x, ball_y, attacks_right)
            if press > 0.55:
                tx = tx + (state.home_x - tx) * 0.35
                ty = ty + (anchor_y - ty) * 0.30
                target = (tx, ty)

            state.run_target_x, state.run_target_y, state.run_mode = (
                target[0], target[1], mode)
            dx = target[0] - state.current_x
            dy = target[1] - state.current_y
            dist = math.hypot(dx, dy)
            if dist < 1e-4:
                continue
            step = min(dist, state.top_speed_mpm)
            state.current_x += dx / dist * step
            state.current_y += dy / dist * step

    def _band_adjusted_anchor(
        self, state, hx: float, hy: float,
        ball_x: float, ball_y: float, attacks_right: bool,
    ):
        """
        Returns the anchor rescaled radially about the ball so its distance
        sits inside the role's calibrated band for the ball's attacking-
        relative third. Radial scaling preserves the existing line/channel
        direction; only ball proximity changes.
        """
        attacking_x = ball_x if attacks_right else PITCH_X - ball_x
        if attacking_x < 35.0:
            third = "defensive"
        elif attacking_x <= 70.0:
            third = "middle"
        else:
            third = "attacking"
        lo, hi = self.BALL_PROXIMITY_BANDS_BY_THIRD[third][state.position]

        # Only the near-side winger offers a direct support angle. The
        # opposite winger remains wide instead of collapsing onto the ball.
        if state.position in ("LW", "RW"):
            # Ball must be on same side of pitch as winger's home position
            ball_on_same_side = (
                (ball_y < 34.0 and state.home_y < 34.0) or  # Both on left
                (ball_y >= 34.0 and state.home_y >= 34.0)   # Both on right
            )
            if not ball_on_same_side:
                return hx, hy  # Don't adjust if ball is on opposite flank

        dx = hx - ball_x
        dy = hy - ball_y
        d = math.hypot(dx, dy)
        if lo <= d <= hi:
            return hx, hy
        if d < 1e-6:
            # Anchor coincides with the ball carrier: step goal-side of it
            # so the midfielder never collapses onto the ball.
            back = -1.0 if attacks_right else 1.0
            return max(4.0, min(101.0, ball_x + back * lo)), hy
        target_d = lo if d < lo else hi
        s = target_d / d
        ax = max(4.0, min(101.0, ball_x + dx * s))
        ay = max(2.0, min(66.0, ball_y + dy * s))
        return ax, ay

    def _enforce_ball_proximity_targets(
        self, team_name: str, ball_x: float, ball_y: float,
        attacks_right: bool, start_positions: Dict[str, Tuple[float, float]],
        minute: int,
    ) -> None:
        """Steer toward the band without cancelling a physical run."""
        for name in self.team_rosters.get(team_name, []):
            state = self.states.get(name)
            if state is None or state.position not in self.BALL_PROXIMITY_BANDS_BY_THIRD["middle"]:
                continue
            if state.last_active_minute == minute:
                continue
            target_x, target_y = self._band_adjusted_anchor(
                state, state.home_x, state.home_y,
                ball_x, ball_y, attacks_right,
            )
            start = start_positions.get(name)
            if start is None:
                continue
            used = math.hypot(
                state.current_x - start[0], state.current_y - start[1]
            )
            remaining = max(0.0, state.top_speed_mpm - used)
            correction_x = target_x - state.current_x
            correction_y = target_y - state.current_y
            correction = math.hypot(correction_x, correction_y)
            if correction <= 1e-6 or remaining <= 1e-6:
                continue
            step = min(correction, remaining)
            state.current_x += correction_x / correction * step
            state.current_y += correction_y / correction * step

    # Checkpoint 31b — roaming patterns the #10 cycles through while his
    # team has the ball: (metres ahead of ball, lateral offset from ball).
    # Runs beyond the carrier, sits on his shoulder in the pocket, drops
    # deep to link play — the alternating excursions are what generate a
    # real #10's ground coverage, not a fixed radius around the ball.
    CAM_ROAM_PATTERNS = (
        (22.0, -18.0),   # run beyond, left half-space
        (13.0, 12.0),    # pocket on his shoulder, right
        (-6.0, -8.0),    # drop deep to link, central-left
        (18.0, 16.0),    # third-man run, right half-space
        (-10.0, 14.0),   # deep drop, wide right (rotate out)
    )

    def _cam_pocket_targets(
        self, team_name: str, ball_x: float, ball_y: float,
        attacks_right: bool, minute: int,
    ) -> Dict[str, Tuple[float, float, float]]:
        """{name: (weight, tx, ty)} for CAM pocket roaming - DECISION ONLY.

        Split out of _cam_pocket_roam for the live 10 Hz loop, as with the wide
        and CM runs. The weight is returned rather than applied: the roam uses a
        fractional pull, not pace-capped travel, so the caller decides how hard
        to pull (and the dormant path still halves it on a touched minute).

        This is the piece that gives a #10 actual between-the-lines movement.
        Without it live, the CAM sat on his static home marker while
        attacking_matrix kept PREFERRING to pass to the half-space - the ball
        was offered a pocket nobody occupied.
        """
        out: Dict[str, Tuple[float, float, float]] = {}
        if ball_x is None or ball_y is None:
            return out
        dir_x = 1.0 if attacks_right else -1.0
        patterns = self.CAM_ROAM_PATTERNS
        for name in self.team_rosters.get(team_name, []):
            state = self.states.get(name)
            if state is None or state.position != "CAM":
                continue
            seed_v = sum((i + 1) * ord(c) for i, c in enumerate(name))
            dx_ahead, dy = patterns[(minute + seed_v) % len(patterns)]
            tx = max(25.0, min(94.0, ball_x + dir_x * dx_ahead))
            ty = max(6.0, min(62.0, ball_y + dy))
            # Checkpoint 33 — registry-aware CAM bias. The base roam target
            # is now blended with the engine's own pocket geometry
            # (cam_pocket_target), so the profile's pocket_target() is the
            # authoritative seam while the roaming offset keeps minute-to-
            # minute variation. A shadow striker is pulled further forward
            # into the goal-side seam; a classic ten holds the pocket.
            cam_prof = self.midfield_registry.get(name)
            if cam_prof is not None:
                ptx, pty = MidfielderBehaviorEngine.cam_pocket_target(
                    cam_prof, ball_x, ball_y, attacks_right)
                tx = tx * 0.45 + ptx * 0.55
                ty = ty * 0.45 + pty * 0.55
            awareness_bonus = max(0.0, min(                0.12, (state.geometric_awareness - 50.0) / 350.0))
            out[name] = (0.40 + awareness_bonus, tx, ty)
        return out

    def _cam_pocket_roam(
        self, team_name: str, ball_x: float, ball_y: float,
        attacks_right: bool, minute: int,
    ):
        """
        Checkpoint 31b - #10 pocket roaming in possession.

        A CAM doesn't hold a fixed post: he floats in the pockets between the
        opponent's midfield and defensive lines, one passing tier (~13m) ahead
        of the carrier, switching half-spaces as the ball moves.

        A #10 who just released the ball starts his next run IMMEDIATELY; the
        pull is halved rather than skipped on a touched minute, so recorded
        touch coordinates stay dominant while the after-release movement is
        still modelled.

        Targets are deterministic per (minute, player). The DECISION lives in
        _cam_pocket_targets; this method only applies it.
        """
        decided = self._cam_pocket_targets(
            team_name, ball_x, ball_y, attacks_right, minute)
        for name in self.team_rosters.get(team_name, []):
            state = self.states.get(name)
            if state is None or state.position != "CAM":
                continue
            entry = decided.get(name)
            if entry is None:
                continue
            weight, tx, ty = entry
            pull_mult = 0.5 if state.last_active_minute == minute else 1.0
            pull = weight * pull_mult
            state.current_x += (tx - state.current_x) * pull
            state.current_y += (ty - state.current_y) * pull

    def _apply_half_space_magnet(self, team_name: str, opp_block) -> None:
        """
        Checkpoint 29 — physical half-space occupation against a compact block.

        Runs AFTER line cohesion and graph relaxation (both average
        midfielders back toward their line's center, which washed the
        magnet out when folded into the drift target). HalfSpaceMagnet
        gates to CAM/CM/CF, compact blocks, accessible channels and the
        player's current side of the pitch; the pull is tempered so the
        channel is a gravitation, not a teleport.
        """
        for name in self.team_rosters.get(team_name, []):
            state = self.states.get(name)
            if state is None:
                continue
            tx, ty = HalfSpaceMagnet.drift_target(
                state,
                (state.current_x, state.current_y),
                opp_block,
                (state.current_x, state.current_y),
            )
            state.current_x += (tx - state.current_x) * 0.55
            state.current_y += (ty - state.current_y) * 0.55

    def _apply_line_cohesion(self, team_name: str, pull_strength: float = 0.12,
                             compactness: Optional[float] = None):
        """
        Checkpoint 6: back-line (CB/LB/RB) and midfield-line (CDM/CM/CAM)
        players nudge toward their line-mates' average current position
        each tick. A right-back overlapping doesn't leave his centre-backs
        statically anchored elsewhere — real defensive/midfield lines hold
        their shape sideways much tighter than they hold depth.

        Fullbacks are a special case: their lateral width should be
        preserved, so they are only lightly nudged toward the line's
        average y-position. This prevents the back four from collapsing
        centrally just because the centre-backs remain in a tighter block.

        P5 — `compactness` (0→1) strengthens the sideways nudge when the
        defending side is a packed/narrow block. Only callers that opt in
        (i.e. defensive_block with a non-zero dial) raise the pull; the
        default `None` keeps this method behaviourally identical.
        """
        y_boost = 1.0 + 0.5 * (compactness or 0.0)
        for group in (self.DEFENSIVE_LINE_POSITIONS, self.MIDFIELD_LINE_POSITIONS):
            members = [
                self.states[n] for n in self.team_rosters.get(team_name, [])
                if self.states.get(n) and self.states[n].position in group
            ]
            if len(members) < 2:
                continue
            avg_y = sum(m.current_y for m in members) / len(members)
            avg_x = sum(m.current_x for m in members) / len(members)
            for m in members:
                if m.position in ("LB", "RB") and group is self.DEFENSIVE_LINE_POSITIONS:
                    y_pull = pull_strength * 0.08
                else:
                    y_pull = pull_strength
                y_pull = min(1.0, y_pull * y_boost)
                m.current_y += (avg_y - m.current_y) * y_pull
                m.current_x += (avg_x - m.current_x) * (pull_strength * 0.5)

    def _midfielder_geometric_coverage(
        self, team_name: str, minute: int = 0, pull_strength: float = 0.20,
    ):
        """
        Checkpoint 6.2 — Midfield geometric coverage (Enzo / Rice / Pedri).

        Elite midfielders read the pitch geometrically: when a teammate is
        isolated in a half-space and has no support nearby, a midfielder
        with high geometric_awareness drifts to cover the vacant space
        rather than staying glued to his home marker. This models the
        real-life behaviour where midfielders "cover a lot of distance"
        because they understand where their teammates need support.

        Only acts when:
            - the team is IN possession (out of possession they drop into
              the defensive block, which is handled separately), and
            - the midfielder's geometric_awareness > 55.
        """
        midfield_positions = {"CDM", "CM", "CAM"}
        midfielders = []
        for name in self.team_rosters.get(team_name, []):
            state = self.states.get(name)
            if state is None or state.position not in midfield_positions:
                continue
            midfielders.append(state)

        if not midfielders:
            return

        # Build a set of teammate positions (excluding each midfielder
        # himself) so we can detect vacant half-space zones.
        all_positions = []
        for name in self.team_rosters.get(team_name, []):
            s = self.states.get(name)
            if s is None:
                continue
            all_positions.append((s.current_x, s.current_y, s.position))

        for m in midfielders:
            if m.geometric_awareness < 55.0:
                continue

            awareness_factor = max(0.0, min(1.0, (m.geometric_awareness - 50.0) / 50.0))

            # Candidate target points: a 3x2 grid of half-space positions
            # relative to the midfielder's home. Half-spaces are y in [8,22]
            # (left) and [46,60] (right); central band is ignored because
            # the midfield line already occupies it.
            best_target = None
            best_score = -1.0
            for dx in [-15.0, 0.0, 15.0, 30.0]:
                for dy in [-18.0, -8.0, 8.0, 18.0]:
                    tx = max(15.0, min(95.0, m.home_x + dx))
                    ty = max(6.0, min(62.0, m.home_y + dy))

                    # Half-space bonus: prefer the flanks.
                    half_space_bonus = 1.0
                    if ty < 22.0 or ty > 46.0:
                        half_space_bonus = 1.6
                    elif ty < 28.0 or ty > 40.0:
                        half_space_bonus = 1.2

                    # Distance from home (must be within ~1.2x drift tolerance).
                    dist_home = math.hypot(tx - m.home_x, ty - m.home_y)
                    if dist_home > m.drift_tolerance * 1.3:
                        continue

                    # Vacancy check: no teammate (other than this midfielder)
                    # within 13m of the candidate point.
                    min_tm_dist = min(
                        math.hypot(tx - px, ty - py)
                        for px, py, pos in all_positions
                        if not (pos == m.position and abs(px - m.current_x) < 2.0
                                and abs(py - m.current_y) < 2.0)
                    )
                    if min_tm_dist < 13.0:
                        continue

                    score = (1.0 / (dist_home + 1.0)) * half_space_bonus
                    if tx > 65.0:
                        score *= 1.25
                    if score > best_score:
                        best_score = score
                        best_target = (tx, ty)

            if best_target is not None:
                tx, ty = best_target
                dist = math.hypot(tx - m.current_x, ty - m.current_y)
                if dist > 4.0:
                    effective_pull = pull_strength * max(0.15, awareness_factor)
                    m.current_x += (tx - m.current_x) * effective_pull
                    m.current_y += (ty - m.current_y) * effective_pull

    def _attacker_space_run(
        self, team_name: str, ball_x: float, ball_y: float,
        def_players: List, position_engine: Optional[PositionEngine],
        attacks_right: bool, minute: int = 0, pull_strength: float = 0.10,
    ):
        """
        Checkpoint 19 — attacker space runs (ST, LW, RW, GK).

        Elite attackers read the pitch geometrically: when a teammate has
        the ball, they run into space away from their markers. A striker
        with high geometric_awareness will drift into the half-spaces or
        make a run behind the defence when the ball is in the final third.
        A winger will stay wide or cut inside depending on where the space is.
        A GK will step up to become a passing option when the ball is in
        the opponent's half.

        Only acts when:
            - the team is IN possession, and
            - the player's geometric_awareness > 50.
        """
        # GK is included so the "step up as a back-pass outlet" branch below
        # actually runs — it was dead code while GK was excluded from this set.
        attack_positions = {"ST", "CF", "LW", "RW", "CAM", "GK"}
        attackers = []
        for name in self.team_rosters.get(team_name, []):
            state = self.states.get(name)
            if state is None or state.position not in attack_positions:
                continue
            attackers.append(state)

        if not attackers:
            return

        for a in attackers:
            if a.geometric_awareness < 50.0:
                continue

            awareness_factor = max(0.0, min(1.0, (a.geometric_awareness - 45.0) / 55.0))
            ax, ay = a.current_x, a.current_y

            # Determine if this player is in the opponent's half
            in_opp_half = (ax > 52.5) if attacks_right else (ax < 52.5)

            # Check if this player is closely marked
            min_def_dist = None
            if def_players and position_engine is not None:
                min_def_dist = min(
                    math.hypot(
                        position_engine.get_position(d.name)[0] - ax,
                        position_engine.get_position(d.name)[1] - ay,
                    )
                    for d in def_players
                    if getattr(d, 'position', None) != 'GK'
                )
            is_marked = min_def_dist is not None and min_def_dist < 8.0

            # Space run logic
            best_target = None
            best_score = -1.0

            # CK28 — cached pitch-control space targets for this attacker,
            # computed once per run; the candidate loops apply them.
            _st_targets = self._space_targets(team_name, ax, ay)

            # Candidate run targets depend on position
            if a.position in ("ST", "CF"):
                # Strikers: run behind the defence, into the box, or into half-spaces
                candidates = []
                for dx in [-10.0, 0.0, 10.0, 20.0]:
                    for dy in [-12.0, -6.0, 0.0, 6.0, 12.0]:
                        tx = max(20.0, min(100.0, ax + dx))
                        ty = max(6.0, min(62.0, ay + dy))
                        # Prefer targets between ball and goal
                        between = (
                            (ball_x < tx < (105.0 if attacks_right else 0.0))
                            if attacks_right else
                            ((0.0 if attacks_right else 105.0) < tx < ball_x)
                        )
                        # Prefer half-spaces
                        half_space = ty < 22.0 or ty > 46.0
                                                    # Penalty if too close to defenders; flat bonus for
                            # distances beyond sprint reach — living space (CK26)
                        min_d = None
                        def_penalty = 1.0
                        if def_players and position_engine is not None:
                            min_d = min(
                                math.hypot(
                                    position_engine.get_position(d.name)[0] - tx,
                                    position_engine.get_position(d.name)[1] - ty,
                                )
                                for d in def_players
                                if getattr(d, 'position', None) != 'GK'
                            )
                            if min_d < 6.0:
                                def_penalty = 0.3
                            elif min_d < 10.0:
                                def_penalty = 0.6
                        score = ((1.0 if between else 0.4) * (1.6 if half_space else 1.0)
                                 * def_penalty * self._living_space_bonus(min_d))
                        # CK28 — target quality from cached pitch-control field
                        score *= self._space_bonus(_st_targets, tx, ty)
                        candidates.append((score, tx, ty))
                if candidates:
                    candidates.sort(key=lambda c: -c[0])
                    best_target = (candidates[0][1], candidates[0][2])

            elif a.position in ("LW", "RW"):
                # ── CHECKPOINT 18: MODERN WINGER SPACE RUNS ────────────
                # Wingers are touchline-hugging flank attackers. The middle
                # of the pitch is always full — a #10 owns that space — and
                # a winger who drifts inside leaves his flank open. Their
                # space runs are DOWN THE FLANK toward goal, never into
                # midfield traffic. The flank is scored 3x higher than any
                # cut-inside option, and runs are only scored if they move
                # TOWARD the goal they attack.
                flank_y = 10.0 if a.position == "LW" else 58.0
                # The half-space cut is only a brief, late-arrival option
                # (Saka/Vini arriving at the back post), never a default
                # drift into midfield.
                half_space_y = 18.0 if a.position == "LW" else 50.0
                cut_inside_y = 26.0 if a.position == "LW" else 42.0
                # Checkpoint 21e — the flank targets must follow the FORMATION
                # home_y, not the position name. For a team attacking LEFT the
                # "LW" actually stands on the right side of the pitch (home_y
                # is mirrored), and a name-based flank would run him back
                # across midfield into the middle of the pitch.
                flank_y = a.home_y
                sign = 1.0 if a.home_y > 34.0 else -1.0
                half_space_y = a.home_y + sign * 8.0
                cut_inside_y = a.home_y + sign * 16.0

                goal_x = 105.0 if attacks_right else 0.0
                winger_profile = self.winger_registry.get(a.player_name)

                candidates = []
                for target_y in [flank_y, half_space_y, cut_inside_y]:
                    for dx in [8.0, 15.0, 22.0, 30.0]:
                        tx = max(15.0, min(100.0, ax + (dx if attacks_right else -dx)))
                        ty = max(5.0, min(63.0, target_y))
                        # ONLY runs toward goal score — moving backward is
                        # never a winger space run.
                        advance = (abs(tx - goal_x) < abs(ax - goal_x))
                        if not advance:
                            continue
                        # The further forward, the better — being in the
                        # attacking third is the whole point.
                        if attacks_right:
                            forward_score = max(0.0, (tx - 55.0) / 50.0)
                        else:
                            forward_score = max(0.0, (55.0 - tx) / 50.0)
                        # Flank positioning is 3x more important than any
                        # central option. A winger hugging the touchline in
                        # the attacking third is infinitely more valuable
                        # than one drifted next to the #10 in midfield.
                        if target_y == flank_y:
                            flank_weight = 3.0
                        elif target_y == half_space_y:
                            flank_weight = 0.6
                        else:
                            flank_weight = 0.3
                        # Closer to the flank = better, even for the
                        # cut-inside option (stay wide until the last moment)
                        y_dist_from_flank = abs(ty - flank_y)
                        y_factor = max(0.3, 1.0 - y_dist_from_flank / 40.0)
                        # Penalty if marked; bonus when the mark is beyond
                        # sprint reach — living space (CK26)
                        def_penalty = 1.0
                        if is_marked:
                            def_penalty = 0.5
                        score = ((1.0 + forward_score * 2.0) * flank_weight * y_factor
                                 * def_penalty
                                 * self._living_space_bonus(min_def_dist)
                                 * self._space_bonus(_st_targets, tx, ty))   # CK28
                        candidates.append((score, tx, ty))
                if candidates:
                    candidates.sort(key=lambda c: -c[0])
                    best_target = (candidates[0][1], candidates[0][2])

            elif a.position == "GK":
                # GK: step up to become a passing option when ball is in opponent's half.
                # Old form `in_opp_half and ball_x > 60.0 if attacks_right else ball_x < 45.0`
                # parsed as a conditional expression and dropped the in_opp_half guard
                # whenever attacking left — evaluate direction first, then the gate.
                eligible = (
                    in_opp_half and (ball_x > 60.0 if attacks_right else ball_x < 45.0)
                )
                if eligible:
                    # GK stays goal-side of the play in both attack directions.
                    dx_back = -15.0 if attacks_right else 15.0
                    tx = max(35.0, min(70.0, ball_x + dx_back))
                    ty = max(20.0, min(48.0, ball_y + random.uniform(-5, 5)))
                    best_target = (tx, ty)

            if best_target is not None:
                tx, ty = best_target
                dist = math.hypot(tx - ax, ty - ay)
                if dist > 3.0:
                    effective_pull = pull_strength * max(0.2, awareness_factor)
                    a.current_x += (tx - a.current_x) * effective_pull
                    a.current_y += (ty - a.current_y) * effective_pull

        # ── CHECKPOINT 26: PHYSICS — LIVING SPACE ─────────────────
    # Defenders have a finite sprint reach (SPRINT_REACH ~ a defender
    # covering ~8m). Beyond that gap the target escapes the mark, so
    # candidate scores get a flat bonus — turning the old hard threshold
    # penalties into smooth "living space" physics.
    SPRINT_REACH: float = 8.0
    REACH_BONUS_SLOPE: float = 45.0   # bonus saturates at reach+45m (~1.4x)

    @staticmethod
    def _living_space_bonus(min_def_dist: Optional[float]) -> float:
        if min_def_dist is None:
            return 1.0
        return 1.0 + max(0.0, (min_def_dist - PositionEngine.SPRINT_REACH)
                         / PositionEngine.REACH_BONUS_SLOPE)

    # ── CHECKPOINT 27: FORMATION GRAPH PHYSICS ─────────────────────
    # Formation as a force graph: nodes = players, edges are the formation
    # neighbor pairs below. Each edge springs the pair toward the rest
    # length implied by their HOME positions, with role-pair stiffness
    # (CB-CB tight twin-springs, CAM-mid loose, wing-fullback flanks mid).
    # Out of possession springs tighten (block moves as one unit); in
    # possession they slacken so runners can break shape.
    GRAPH_EDGE_SPECS = (
        (("CB",), ("CB",), 0.14),
        (("LB", "RB"), ("CB",), 0.08),
        (("CDM", "CM"), ("CDM", "CM"), 0.10),
        (("CAM",), ("CDM", "CM"), 0.06),
        (("ST", "CF"), ("CAM", "CDM", "CM"), 0.05),
        (("LW", "RW"), ("LB", "RB"), 0.07),
    )
    MATCH_SIDE_PAIRS = {frozenset({"LW", "LB"}), frozenset({"RW", "RB"})}
    MIN_SEPARATION: float = 4.0
    MIN_SEPARATION_PUSH: float = 0.08

    # ── CHECKPOINT 28: SPACE-CREATION TARGET WIRING ──────────────────
    # The physics already hands a live pitch-control field to the engine
    # (CK26). Below, candidate run targets score an extra bonus when the
    # field's space_creation_targets nominate an uncontrolled high-xT cell
    # nearby — greedy run quality informed by actual open space, not just
    # hard-coded direction multipliers.
    SPACE_WINDOW: float = 20.0   # reach within which a candidate bonus decays

    def _space_targets(self, team_name: str, ax: float, ay: float):
        """Cached pitch-control space targets for one attacker, or []."""
        field = getattr(self, "pitch_control_field", None)
        result = getattr(self, "pitch_control_result", None)
        if field is None or result is None:
            return []
        team = "home" if self.team_attacks_right.get(team_name, True) else "away"
        try:
            targets = field.space_creation_targets(result, team, ax, ay)
        except Exception:
            return []
        return targets

    def _space_bonus(self, targets, tx: float, ty: float) -> float:
        """1.0 + normalized nearest-target score, decayed by distance."""
        if not targets:
            return 1.0
        best = None
        best_dist = float("inf")
        for t in targets:
            d = math.hypot(t.x - tx, t.y - ty)
            if d < best_dist:
                best_dist, best = d, t.score
        if best is None or best_dist > self.SPACE_WINDOW:
            return 1.0
        max_score = max(t.score for t in targets) or 1.0
        norm = best / max_score
        return 1.0 + norm * max(0.0, 1.0 - best_dist / self.SPACE_WINDOW)

    def _graph_relaxation(self, team_name: str, in_possession: bool):
        """One iteration of formation-graph spring physics per drift."""
        roster = self.team_rosters.get(team_name, [])
        if len(roster) < 2:
            return
        phase_mult = 0.6 if in_possession else 1.4

        # Pair resolution: derive SPRING edges from the specs (role pairs),
        # filtering wing-fullback pairs to the same side of the pitch.
        edges = []
        seen = set()
        for(grp_a, grp_b, stiffness) in self.GRAPH_EDGE_SPECS:
            for na in roster:
                sa = self.states.get(na)
                if sa is None or sa.position not in grp_a:
                    continue
                for nb in roster:
                    sb = self.states.get(nb)
                    if sb is None or nb <= na or sb.position not in grp_b:
                        continue
                    pair_key = frozenset({na, nb})
                    if pair_key in seen:
                        continue
                    # Same-side gate for flank pairs: LW-LB / RW-RB only
                    if frozenset({sa.position, sb.position}) in self.MATCH_SIDE_PAIRS:
                        if (sa.home_y - 34.0) * (sb.home_y - 34.0) < 0:
                            continue
                    seen.add(pair_key)
                    rest = math.hypot(sa.home_x - sb.home_x, sa.home_y - sb.home_y)
                    edges.append((na, nb, stiffness, rest))

        # Apply springs: symmetric forces on both endpoints.
        for na, nb, stiffness, rest in edges:
            sa, sb = self.states[na], self.states[nb]
            dx = sb.current_x - sa.current_x
            dy = sb.current_y - sa.current_y
            dist = math.hypot(dx, dy)
            if dist < 1e-6:
                continue
            err = dist - rest
            k = stiffness * phase_mult
            fx = k * err * (dx / dist)
            fy = k * err * (dy / dist)
            sa.current_x += fx * 0.5
            sa.current_y += fy * 0.5
            sb.current_x -= fx * 0.5
            sb.current_y -= fy * 0.5

        # Global min-separation repulsion: team-mates resist clustering.
        for i, na in enumerate(roster):
            sa = self.states.get(na)
            if sa is None:
                continue
            for nb in roster[i + 1:]:
                sb = self.states.get(nb)
                if sb is None:
                    continue
                dx = sb.current_x - sa.current_x
                dy = sb.current_y - sa.current_y
                dist = math.hypot(dx, dy)
                if dist < self.MIN_SEPARATION and dist > 1e-6:
                    push = (self.MIN_SEPARATION - dist) / dist * 0.5
                    sa.current_x -= dx * push * self.MIN_SEPARATION_PUSH
                    sa.current_y -= dy * push * self.MIN_SEPARATION_PUSH
                    sb.current_x += dx * push * self.MIN_SEPARATION_PUSH
                    sb.current_y += dy * push * self.MIN_SEPARATION_PUSH

    # ── CHECKPOINT 9: DANGER-AWARE DEFENSIVE BLOCK ──────────────
    # The defensive unit's COORDINATED answer to a live threat: when out of
    # possession with the ball in their own half, the back line (CB/LB/RB)
    # plus GK and CDM pull toward a compact, goal-side, ball-facing shape
    # that sits between the ball and the goalpost xy they defend. The closer
    # the ball (higher danger), the deeper and more compact the block.

    BLOCK_POSITIONS = {"GK", "CB", "LB", "RB", "CDM", "CM", "LW", "RW"}

    def defensive_block(
        self,
        team_name: str,
        ball_x: float,
        ball_y: float,
        own_goal_x: float,
        danger_level: float,
        minute: int = 0,
        pull_strength: float = 0.5,
        defensive_line: float = 0.5,
        compactness: float = 0.0,
        attacking_team: Optional[str] = None,
    ) -> None:
        """
        Pull the defensive line into a coordinated goal-side block.

        Only acts when:
            - danger_level >= 25 (a real threat exists), and
            - the ball is in the team's own half.
        Otherwise it's a no-op — preserving baseline drift behaviour exactly.

        The block deepens as danger rises: at CRITICAL danger the line drops
        onto the six-yard line (bodies on the line); at low danger it steps
        up just behind the ball. Laterally the whole unit shifts toward the
        ball side, with near-side players (closer to ball_y) shifting harder.

        Style-aware offside line: `defensive_line` (0=deep, 1=high line)
        controls how far the block is allowed to STEP UP off its own goal.
        A deep low-block team (defensive_line ~0.1) sinks the whole unit to
        within ~18m of the goal even at moderate danger and compresses
        harder as danger spikes; a high-line team (defensive_line ~0.9)
        resists the pull and holds the block up around 40m out, only caving
        to the six-yard line at CRITICAL danger.

        CHECKPOINT P1 — MARKING LAYER:
        When `attacking_team` is supplied, the block is ALSO anchored to the
        OPPONENT'S attackers, not just the ball's coordinates. Each defender
        is assigned a man by MarkingEngine (an aerial threat draws the best
        CB, a breaking winger draws the near-side fullback); the defender is
        then pulled toward a GOAL-SIDE slot ON their man rather than the bare
        ball-geometry line. A defender whose man is out of reach ("beaten")
        recovers goal-ward instead of chasing — the classic "stop the ball,
        don't chase the man" rule. Without `attacking_team` the method is the
        pure ball-geometry block (backwards-compatible).
        """
        if danger_level < 25.0:
            return

        goal_x = own_goal_x
        # Ball must be in the defended half.
        if goal_x == 105.0:
            if ball_x < 52.5:
                return
        else:
            if ball_x > 52.5:
                return

        dir_toward_goal = 1.0 if goal_x == 105.0 else -1.0
        risk = max(0.0, min(1.0, danger_level / 100.0))
        line_style = max(0.0, min(1.0, defensive_line))

        # Style-aware ceiling on how far the block may step OFF its own goal:
        # deep blocks only allow ~15m out at LOW defensive_line; high lines
        # hold the shape up to ~45m out (i.e. near the halfway line).
        max_upfield_m = 15.0 + 30.0 * line_style

        # Line sits a few metres goal-side of the ball, deepening with danger.
        # Deep teams (low defensive_line) sink harder as danger spikes; high
        # lines hold their ground better.
        behind = 10.0 - 8.0 * risk
        deepen = risk * (6.0 + (1.0 - line_style) * 6.0)
        line_x = ball_x + dir_toward_goal * (behind + deepen)
        if goal_x == 105.0:
            # Stay at least `max_upfield_m` from the defended goal line.
            line_x = min(103.0, max((105.0 - max_upfield_m), line_x))
        else:
            line_x = max(2.0, min((0.0 + max_upfield_m), line_x))

        # Lateral anchor: the unit shifts to the ball's side of the pitch.
        lateral = max(12.0, min(56.0, ball_y))
        # Deep teams respond more decisively to danger; high lines hold.
        intensity = pull_strength * (0.30 + 0.70 * risk) \
            * (1.0 - 0.20 * line_style)

        # ── CHECKPOINT P1: MARKING ASSIGNMENTS (attacker-aware) ─────────────
        # Solve the defender->attacker assignment once per block. Attackers
        # come from the defending team's own roster list, so we use only the
        # OPPONENTS' spatial states (self.states[].team == attacking_team).
        assignments: Dict[str, MarkAssignment] = {}
        # Own-eyes marking layer (PLOFA_MARKING_SYSTEM): when enabled, the
        # true-coordinate per-minute assignment yields; this block remains the
        # ball-geometry shape backstop only.
        _new_marking_owner = False
        try:
            import marking_system as _mk_mod
            _new_marking_owner = _mk_mod.marking_enabled()
        except Exception:
            _new_marking_owner = False
        if (attacking_team and attacking_team != team_name
                and not _new_marking_owner):
            defenders = [
                (n, s.position, s.current_x, s.current_y)
                for n, s in self.states.items()
                if s.team == team_name and s.position in self.BLOCK_POSITIONS
                and s.position != "GK"
            ]
            attackers = []
            for n, s in self.states.items():
                if s.team != attacking_team or s.position == "GK":
                    continue
                is_runner = s.position in ("ST", "CF", "LW", "RW")
                aerial = 50.0
                pace = 50.0
                # Prefer DNA-backed speed/aerial when available on the state.
                # (state does not carry DNA; fall back to role defaults.)
                attackers.append((n, s.position, s.current_x, s.current_y,
                                  (is_runner, aerial, pace)))
            if attackers:
                assignments, _ = MarkingEngine.assign(
                    defenders, attackers, own_goal_x, ball_x, ball_y,
                    danger_level=danger_level,
                )
                try:
                    import defensive_authority as _da
                    if _da.authority_enabled():
                        _filtered_assign: Dict[str, MarkAssignment] = {}
                        _clk_min = _da._clock_min(engine=self)
                        for _dname, _mark in assignments.items():
                            if not getattr(_mark, "covers_someone", False):
                                continue
                            _dst = self.states.get(_dname)
                            if _dst is None:
                                continue
                            _dobj = getattr(_dst, "player", None) or _dst
                            _ok, _m_md = _da.marking_claim_decision(
                                self, team_name, _dobj,
                                float(getattr(_mark, "attacker_x", ball_x)),
                                float(getattr(_mark, "attacker_y", ball_y)),
                                _clk_min,
                                own_dir=(own_goal_x < 52.5),
                                own_goal_x=own_goal_x,
                                runner_threat=min(1.0, max(0.0, float(getattr(_mark, "priority", 0.5)))),
                            )
                            if _ok:
                                _filtered_assign[_dname] = _mark
                        assignments = _filtered_assign
                except Exception:
                    pass

        # ── P5 COMPACTNESS DIAL ───────────────────────────────────────
        # A narrow/packed team (compactness→1.0) keeps its back four hugged
        # together: every non-marking outfield target gets pulled toward the
        # line's own lateral centroid so the block leaves no pockets between
        # bodies. A spread team (compactness→0.0) is untouched (default), so
        # this is a pure no-op wherever the dial is not supplied.
        block_centroid_y = lateral
        if compactness > 0.0:
            bk = [
                s.current_y
                for n, s in self.states.items()
                if s.team == team_name and s.position in ("CB", "LB", "RB")
            ]
            if bk:
                block_centroid_y = sum(bk) / len(bk)

        for name in self.team_rosters.get(team_name, []):
            state = self.states.get(name)
            if state is None or state.position not in self.BLOCK_POSITIONS:
                continue

            if state.position == "GK":
                # The keeper guards the goal — only drifts toward the ball side.
                target_x = goal_x + dir_toward_goal * -2.0
                target_y = 34.0 + (ball_y - 34.0) * 0.30
                k_intensity = intensity * 0.45
                state.current_x += (target_x - state.current_x) * k_intensity
                state.current_y += (target_y - state.current_y) * k_intensity
                continue

            mark = assignments.get(name)
            # A goal-side shot-block lane taker. Initialised here so the CDM
            # branch and the mark branch both leave it defined; only near-side,
            # UNMARKED CB/LB/RB defenders actually take the lane (below).
            shot_block = False
            if mark is not None and mark.covers_someone:
                # ── MAN-MARKING BRANCH ─────────────────────────────
                # The defender is responsible for a specific attacker.
                # Body-on-man: sit goal-side of the attacker, on the line
                # between the man and the goal, a touch closer to goal than
                # the attacker. If the mark is BEATEN, recover goal-ward
                # instead (don't chase a man who is already gone — take the
                # space between him and the goal).
                ax, ay = mark.attacker_x, mark.attacker_y
                if mark.marker_state == "beaten":
                    # Recover to a goal-side pocket of the beaten man.
                    target_x = ax + dir_toward_goal * 6.0
                    target_y = ay
                else:
                    # Goal-side stand-off, ~1.5m goal-side of the attacker.
                    target_x = ax + dir_toward_goal * 1.5
                    target_y = ay

                if goal_x == 105.0:
                    target_x = min(103.0, max((105.0 - max_upfield_m), target_x))
                else:
                    target_x = max(2.0, min((0.0 + max_upfield_m), target_x))

                # The defender commits to his man properly:
                #   • tight  — sticks to the man goal-side, heavy pull
                #   • free   — balances the man with a firm covering pull
                #   • beaten — he lost the race: recover HARD to the goal-side
                #              pocket (never chase the man who is already gone).
                if mark.marker_state == "beaten":
                    mark_intensity = intensity * 1.0
                else:
                    stick = 0.55 + 0.35 * mark.tightness
                    mark_intensity = intensity * stick
                state.current_x += (target_x - state.current_x) * mark_intensity
                state.current_y += (target_y - state.current_y) * mark_intensity
                continue

            if state.position == "CDM":
                # Screens the line from the ball side, a few metres in front.
                target_x = line_x - dir_toward_goal * 6.0
                target_y = lateral
                if compactness > 0.0:
                    # Pack the screen toward the line's own centre too.
                    target_y = block_centroid_y + (target_y - block_centroid_y) * (1.0 - 0.5 * compactness)
            else:
                # ── CHECKPOINT — SHOT-BLOCK ALIGNMENT (team blocks, defenders
                #    first) ───────────────────────────────────────────────
                # When the ball sits in the shooting box at high/CRITICAL
                # danger, the defence "predicts the shot": instead of only
                # holding the line, the nearest goal-side, UNMARKED defender
                # steps up onto the ball-to-goal shirt line — getting his body
                # in the way of where the shooter will aim before the trigger
                # is pulled. This is the "defenders predict and position for a
                # block" behaviour: CBs/LBs/RBs nearest the ball carrier slide
                # goal-side of him, the rest of the line stays compact so the
                # whole team funnels shots through bodies.
                #
                # This works with the geometry_engine blocker-closing fix:
                # `defensive_block` positions the defender on the shot lane
                # here, and resolve_shot's per-tick blocker advancement lunges
                # him into the ball when the shot actually comes.
                if risk >= 0.55 and mark is None:
                    # Ball deep in the box relative to the goal line.
                    shot_zone = (
                        (goal_x - ball_x) < 22.0 if goal_x == 105.0
                        else (ball_x - goal_x) < 22.0
                    )
                    # A near-side, free defender takes the shot lane.
                    near = abs(state.current_y - ball_y) < 18.0
                    if shot_zone and near:
                        # Goal-side of the ball, on the shirt line toward goal.
                        standoff = 3.0 + 3.0 * (1.0 - risk)
                        target_x = ball_x + dir_toward_goal * standoff
                        target_y = ball_y
                        shot_block = True

                if not shot_block:
                    # CB/LB/RB: sit on the line; near-side players shift harder.
                    target_x = line_x
                    near = 1.0 if abs(state.current_y - ball_y) < 20.0 else 0.4
                    target_y = state.current_y + (lateral - state.current_y) * near
                    if compactness > 0.0:
                        # Compact sides pinch the line laterally toward its centroid.
                        target_y = block_centroid_y + (target_y - block_centroid_y) * (1.0 - 0.5 * compactness)

            # The defender on the shot lane commits decisively (a stronger pull
            # than the general block drift) so his body is actually on the line
            # when the shot comes; everyone else takes the standard pull.
            mover_intensity = intensity * (1.6 if shot_block else 1.0)
            state.current_x += (target_x - state.current_x) * mover_intensity
            state.current_y += (target_y - state.current_y) * mover_intensity

        # Keep the four-line shape cohesive after the block pull.
        self._apply_line_cohesion(team_name, compactness=compactness)

    # ── CHECKPOINT 11: ATTACKING BOX CRASH ─────────────────
    # The attacking mirror of defensive_block. When a wide teammate enters
    # the crossing zone (ball in the attacking third, out near a touchline),
    # off-ball attackers abandon short-support runs and CRASH the box: near-
    # side players drive to the penalty-spot centre, far-side players sprint
    # to the back post — the classic two-post cross-attack pattern.

    CRASH_POSITIONS = {"ST", "CF", "LW", "RW", "CAM", "CM"}

    #: Roles that must occupy the penalty area while a teammate carries the
    #: ball in the wide final third. Measured on the siege fixture
    #: (Oxton-Natrican, seed 123): 40 touches in the wide final third and
    #: ZERO of them had a teammate inside the true box, so the receiver
    #: matrix could not offer a box target at all and the cross detector had
    #: nothing to detect. `attacking_crash` already encoded the geometry but
    #: was never called by the engine and keys off `cross_active` — i.e. it
    #: only fires AFTER a cross has already happened.
    BOX_OCCUPATION_ROLES = ("ST", "CF", "LW", "RW")

    def box_occupation(
        self, team_name: str, ball_x: float, ball_y: float,
        has_ball: bool = True, attacks_right: bool = True,
        carrier_name: Optional[str] = None,
    ) -> Dict[str, Tuple[float, float, float]]:
        """Pre-cross box occupation: ``{name: (alpha, tx, ty)}``.

        The cross is only possible if somebody is standing where the ball is
        going. This returns the TARGET steer (same contract as
        `midfielder_triangle_support`) that puts the striker on the penalty
        spot and the wingers on the posts whenever the ball is wide in the
        attacking third — i.e. BEFORE the delivery, not after it.

        Geometry (attacking right; mirrored for a left-attacking side):

        * ST / CF  -> the six-yard centre / penalty spot, y = 34
        * near-side winger -> the NEAR post, on his own flank
        * far-side winger  -> the BACK post, opposite the ball

        Only a target steer: the 10 Hz jog integrator still pace-caps the
        travel, so nobody teleports into the box. Returns ``{}`` out of
        possession, outside the wide final third, or when the ball is not
        actually being carried by this team.
        """
        if not has_ball or ball_x is None or ball_y is None:
            return {}
        if os.environ.get("PLOFA_BOX_OCCUPY", "1") == "0":
            return {}
        # TRIGGER: the wide channel of the ATTACKING HALF, not just the final
        # third. Measured (Oxton-Natrican, seed 123): the ball reaches the
        # wide final third with the whole forward line still 40 m behind it
        # (striker carrying at x=71.7, teammates at x=34-36), so occupancy at
        # the moment of the pass decision was 0/50. A pass covers 40 m in
        # ~2 s; a runner needs 7-8 s. Triggering only in the final third
        # therefore guarantees an empty box. Real teams start the box run
        # while the winger is still carrying up the line, so the trigger
        # starts there too.
        in_attacking_half = ball_x > 52.5 if attacks_right else ball_x < 52.5
        wide = (ball_y < WIDE_CHANNEL_WIDTH
                or ball_y > PITCH_Y - WIDE_CHANNEL_WIDTH)
        if not (in_attacking_half and wide):
            return {}
        roster = self.team_rosters.get(team_name, []) or []
        if not roster:
            return {}

        goal_x = PITCH_X if attacks_right else 0.0
        into = -1.0 if attacks_right else 1.0        # from the goal line back
        ball_low = ball_y < CENTER_Y
        near_post_y = 28.5 if ball_low else 39.5
        back_post_y = 39.5 if ball_low else 28.5

        out: Dict[str, Tuple[float, float, float]] = {}
        _wg_read = str(os.environ.get("PLOFA_WINGER_READ", "1")).strip().lower() not in ("0", "false", "no")
        _st_read = str(os.environ.get("PLOFA_STRIKER_READ", "1")).strip().lower() not in ("0", "false", "no")
        for name in roster:
            if name == carrier_name:
                continue
            st = self.states.get(name)
            if st is None or st.position not in self.BOX_OCCUPATION_ROLES:
                continue
            if _wg_read and st.position in ("LW", "RW"):
                continue
            if _st_read and st.position in ("ST", "CF"):
                continue
            if st.position in ("ST", "CF"):
                out[name] = (0.90, goal_x + into * 9.0, CENTER_Y)
            else:                                   # LW / RW
                # The FLANK is his home y, not where he happens to be standing:
                # a winger who has drifted inside is still the near winger.
                flank_y = getattr(st, "home_y", st.current_y)
                same_side = (flank_y < CENTER_Y) == ball_low
                if same_side:
                    out[name] = (0.85, goal_x + into * 5.0, near_post_y)
                else:
                    out[name] = (0.85, goal_x + into * 7.0, back_post_y)
        return out

    def attacking_crash(
        self,
        team_name: str,
        ball_x: float,
        ball_y: float,
        attacks_right: bool,
        minute: int = 0,
        intensity: float = 0.6,
        carrier_name: Optional[str] = None,
    ) -> None:
        """
        Pull the attacking team's off-ball forwards into box-crash targets.

        Only acts when the ball is genuinely in the wide crossing zone —
        attacking third AND on a wing (gated like defensive_block, so the
        baseline formation/off-ball drift is untouched otherwise):
            - ST / CF      → penalty-spot centre (get on the end of the cross)
            - CAM / CM     → late runs to the box centre / edge
            - far-side LW/RW → the back post
            - near-side LW/RW → the near-post edge ON THEIR OWN FLANK
              (Checkpoint 18: a winger arrives at the posts and keeps the
              width structure — he never becomes a second striker standing
              on the penalty spot, which is what produced the "inverted-10"
              cluster of pass origins around the spot / box centre).

        The crosser (carrier_name) is left alone — they have just delivered.
        """
        # Gate: ball in the attacking third AND wide (the crossing zone).
        in_attacking_third = ball_x > 70.0 if attacks_right else ball_x < 35.0
        wide = ball_y < WIDE_CHANNEL_WIDTH or ball_y > PITCH_Y - WIDE_CHANNEL_WIDTH
        if not (in_attacking_third and wide):
            return

        goal_x = 105.0 if attacks_right else 0.0
        box_centre_x = goal_x - 14.0          # ~ the penalty spot
        # Far-side attackers sprint to the back post (opposite the ball side).
        back_post_y = 20.0 if ball_y < CENTER_Y else 48.0
        back_post_x = goal_x - 8.0

        for name in self.team_rosters.get(team_name, []):
            state = self.states.get(name)
            if state is None or state.position not in self.CRASH_POSITIONS:
                continue
            if name == carrier_name:
                continue

            near_side = abs(state.current_y - ball_y) < 20.0
            if state.position in ("LW", "RW"):
                # Checkpoint 18 — wingers attack the POSTS on their own side,
                # never the penalty-spot centre (that is the ST's zone).
                if near_side:
                    # Hold the flank, arrive at the near-post edge near goal.
                    target_x, target_y = goal_x - 6.0, state.home_y
                else:
                    target_x, target_y = back_post_x, back_post_y
            elif near_side:
                target_x, target_y = box_centre_x, CENTER_Y
            else:
                target_x, target_y = back_post_x, back_post_y

            pull = intensity * (0.6 + 0.4 * random.random())
            state.current_x += (target_x - state.current_x) * pull
            state.current_y += (target_y - state.current_y) * pull

    # ── QUERIES USED BY SELECTION FUNCTIONS ──────────────────

    def plausibility_at(self, player_name: str, x: float, y: float) -> float:
        """The core multiplier: how plausible is this player being involved here."""
        state = self.states.get(player_name)
        if state is None:
            return 1.0   # unknown player (e.g. not yet registered) -> no penalty
        return state.plausibility(x, y)

    # ── CHECKPOINT 21: RECEIVER OPTION QUALITY ──────────────────
    # The core anti-clustering fix. `plausibility_at` (distance from the
    # ball) rewards a player for being IN THE CLUMP — whoever is standing
    # nearest the ball wins the receive draw, so the same central group
    # gets picked over and over and the ball can never leave the middle.
    #
    # A pass is not aimed at "whoever is near the ball"; it is aimed at a
    # teammate who is IN POSITION — at (or running toward) their formation
    # post, in a physically reachable passing relationship to the ball.
    # So this score is built from the player's HOME POST, not their current
    # position:
    #     reach      — is the ball physically able to get to their post?
    #     direction  — forward/sideward outlets beat backward ones (ellipse)
    #     discipline — how far the player has abandoned their post (anti-clump)
    def receive_option_quality(
        self, player_name: str, ball_x: float, ball_y: float,
        attacks_right: bool = True,
    ) -> float:
        """
        Score how good a pass target this player is RIGHT NOW for a ball at
        (ball_x, ball_y). Returns 0..1. Unknown/unregistered players get 0.6
        so a cold start never zeroes out every option.
        """
        state = self.states.get(player_name)
        if state is None:
            return 0.6

        hx, hy = state.home_x, state.home_y

        # 1) Reachability: the distance from the ball to the player's POST.
        d = math.hypot(hx - ball_x, hy - ball_y)
        if d < 4.0:
            reach = 0.75                       # right on top of the ball — crowded
        elif d < 20.0:
            reach = 1.0 - 0.10 * ((20.0 - d) / 16.0)   # 0.90 -> 1.00 (sweet spot)
        elif d < 35.0:
            reach = 1.0 - 0.25 * ((d - 20.0) / 15.0)   # 1.00 -> 0.75
        elif d < 50.0:
            reach = 0.75 - 0.35 * ((d - 35.0) / 15.0)  # 0.75 -> 0.40
        else:
            reach = max(0.08, 0.40 * (0.5 ** ((d - 50.0) / 30.0)))

        # 2) Direction bias: forward/sideward outlets beat backward ones,
        #    referenced on the HOME post (a winger's post is the touchline;
        #    a deep CB's post is behind the ball).
        ell = ball_centric_ellipse_weight(
            ball_x, ball_y, hx, hy,
            attacks_right=attacks_right,
            sigma_along=ELLIPSE_SIGMA_ALONG.get(state.position, 26.0),
            sigma_across=ELLIPSE_SIGMA_ACROSS,
        )
        direction = ELLIPSE_COMPOSE_FLOOR + (1.0 - ELLIPSE_COMPOSE_FLOOR) * ell

        # ── CHECKPOINT 34: WIDE FLANK OUTLET BONUS ─────────────────
        # A wide player standing in his flank channel right now is a real
        # standing outlet (checkpoints 18 / 21d). When the ball is CENTRAL
        # the ellipse's lateral taper taxes a touchline target ~2.4x
        # (direction ≈ 0.4) vs a central option (≈ 0.98), starving the wide
        # channels at the SELECTION stage — before the flank-aiming delivery
        # code ever sees the ball. Lift the direction floor for an
        # in-channel wide outlet so the ball can be switched/flipped to the
        # line from a central ball. Non-wide roles, wide players out of their
        # channel, and balls already on a flank are untouched — central-option
        # preference and the anisotropy guards survive for everyone else.
        # Checkpoint 35 — PITCH-STRETCH RULE: the floor scales with the
        # spine weight, so a deep-pitch-middle ball (packed middle) makes the
        # wide outlet an almost-central option (floor 0.80 -> 0.92), while a
        # ball near the edge of the band only nudges it (+0.00 at the edges).
        if (
            state.position in ("LW", "RW", "LB", "RB")
            and abs(hy - state.current_y) <= WIDE_OUTLET_CHANNEL_HALF
            and 18.0 <= ball_y <= 50.0
        ):
            spine = pitch_spine_weight(ball_y)
            direction = max(
                direction,
                WIDE_OUTLET_DIRECTION_FLOOR + spine * STRETCH_FLOOR_LIFT,
            )

        # 3) Post discipline: how far the player has drifted from their home
        #    post. This is the direct anti-clump term — a striker standing in
        #    the centre circle (36m from his box post) is a worse target than
        #    a striker standing where his striker actually stands.
        home_d = state.distance_from_home
        post_limit = max(18.0, state.drift_tolerance)
        if home_d <= post_limit:
            discipline = 1.0 - 0.30 * (home_d / post_limit)
        else:
            discipline = max(0.15, 0.70 * ((post_limit / home_d) ** 1.5))

        return reach * direction * discipline

    def flank_bias_y(self, player_name: str, current_y: float) -> float:
        """
        Checkpoint 21b — flank delivery bias for wide roles.

        When a wide player (LB/RB/LW/RW) is the target of a delivery, the
        ball is aimed at a point ON their flank channel, not at wherever they
        have drifted. Returns a y-coordinate biased toward the player's
        touchline post from `current_y`, so each wide reception drags the
        ball (and the player) back onto the flank and the width re-asserts
        itself. Non-wide roles are returned unchanged.
        Checkpoint 35 — PITCH-STRETCH RULE: the delivery is now aimed 75% of
        the way to the channel (up from 65%) — the pass itself is a width
        statement; the ball must find the line a touch sooner than the man.
        """
        state = self.states.get(player_name)
        if state is None or state.position not in ("LB", "RB", "LW", "RW"):
            return current_y
        anchor_y = state.home_y
        return current_y + (anchor_y - current_y) * 0.75

    def ball_centric_weight(self, player_name: str, ball_x: float, ball_y: float) -> float:
        """
        Ball-centric elliptical receive weight for this player at a live
        ball position. Composes the player's CURRENT position (from the
        position engine) against an ellipse anchored just ahead of the ball
        and aligned with this team's axis of play.

        Returns 0..1 (1.0 for unknown/unregistered players so nothing
        breaks on a cold start). This is the "where is the receiver
        relative to the ball" term used on top of label/marking weights.
        """
        state = self.states.get(player_name)
        if state is None:
            return 1.0
        attacks_right = self.team_attacks_right.get(state.team, True)
        return ball_centric_ellipse_weight(
            ball_x, ball_y, state.current_x, state.current_y,
            attacks_right=attacks_right,
            sigma_along=ELLIPSE_SIGMA_ALONG.get(state.position, 26.0),
        )

    def zone_name(self, player_name: str) -> str:
        state = self.states.get(player_name)
        if state is None:
            return "unknown"
        return ZoneGrid.zone_name(state.current_x, state.current_y)

    def get_position(self, player_name: str) -> Tuple[float, float]:
        state = self.states.get(player_name)
        if state is None:
            return (50.0, 34.0)
        return (state.current_x, state.current_y)

    def tracked_position(self, player_name: str) -> Optional[Tuple[float, float]]:
        """The player's last TRACKED position, or None if never tracked.

        `get_position` answers (50.0, 34.0) for a player it has no state for —
        the centre spot, which reads as a real coordinate. Any caller that is
        about to WRITE a coordinate into an event must use this instead, so an
        untracked player yields an honest absence rather than a plausible lie.
        """
        state = self.states.get(player_name)
        if state is None:
            return None
        return (state.current_x, state.current_y)

    def get_home_position(self, player_name: str) -> Tuple[float, float]:
        """Formation anchor (home) coordinates for a player."""
        state = self.states.get(player_name)
        if state is None:
            return (50.0, 34.0)
        return (state.home_x, state.home_y)

    def snapshot(self, team_name: str) -> List[Dict]:
        """Debug/export helper: current spatial state for a whole team."""
        rows = []
        z_on = vertical_export_enabled()
        for name in self.team_rosters.get(team_name, []):
            s = self.states.get(name)
            if not s:
                continue
            row = {
                "player": name, "position": s.position,
                "home_x": s.home_x, "home_y": s.home_y,
                "current_x": round(s.current_x, 1), "current_y": round(s.current_y, 1),
                "drift_from_home": round(s.distance_from_home, 1),
                "zone": ZoneGrid.zone_name(s.current_x, s.current_y),
            }
            if z_on:
                row["z"] = round(float(getattr(s, "z", 0.0)), 3)
                row["vz"] = round(float(getattr(s, "vz", 0.0)), 3)
                row["grounded"] = bool(getattr(s, "grounded", True))
                row["vertical_mode"] = str(getattr(s, "vertical_mode", "grounded"))
            rows.append(row)
        return rows

    def remove_player(self, team_name: str, player_name: str):
        """Remove a sent-off player from the position engine."""
        self.states.pop(player_name, None)
        # The neural state goes with them: a recurrent state carried over
        # from the pitch to the dressing room would be a state the brain
        # was never trained to resume from.
        self.neural_states.remove_player(player_name)
        roster = self.team_rosters.get(team_name, [])
        if player_name in roster:
            roster.remove(player_name)

    # ── CHECKPOINT 26: MOTION-AWARE PITCH CONTROL FEED ───────────────
    # Velocity-aware pitch control lives here: each minute, after drift
    # runs, match_engine calls update_pitch_control() and the cached
    # field+result is then consumed (e.g. by winger half-space openness).
    # PlayerInfluenceInput defaults (vx=vy=0) mean legacy callers of the
    # field are unaffected; this engine forwards live velocity vectors.

    def influence_inputs(self, team_name: str) -> List:
        """Build velocity-carrying PlayerInfluenceInput rows for a team."""
        from pitch_control import PlayerInfluenceInput
        rows = []
        for name in self.team_rosters.get(team_name, []):
            st = self.states.get(name)
            if st is None:
                continue
            rows.append(PlayerInfluenceInput(
                name=name,
                team=team_name,
                position=st.position,
                x=st.current_x,
                y=st.current_y,
                pace=60.0,
                vx=st.velocity_x,
                vy=st.velocity_y,
                is_goalkeeper=(st.position == "GK"),
            ))
        return rows

    def update_pitch_control(self, home_team: str, away_team: str, minute: int = 0):
        """Recompute and cache the motion-aware field from live positions."""
        from pitch_control import PitchControlField
        if self._pc_field is None:
            self._pc_field = PitchControlField()
        home_players = self.influence_inputs(home_team)
        away_players = self.influence_inputs(away_team)
        if not home_players or not away_players:
            return
        self.pitch_control_result = self._pc_field.compute(
            home_players, away_players, minute=minute,
        )
        self.pitch_control_field = self._pc_field

    pitch_control_result: Optional = None
    pitch_control_field: Optional = None
    _pc_field = None


# ─────────────────────────────────────────────
# SELECTION HELPER — plug-compatible with BaseChain.pick_weighted
# ─────────────────────────────────────────────

def plausibility_weighted(
    position_engine: Optional[PositionEngine],
    players: List,
    label_weight_fn,
    at_x: float,
    at_y: float,
    exclude: str = None,
):
    """
    Drop-in replacement for BaseChain.pick_weighted() that multiplies the
    existing label-based weight by spatial plausibility at (at_x, at_y).

    If position_engine is None, behaves EXACTLY like the old label-only
    weighting (safe fallback — nothing breaks if not wired in somewhere).
    """
    pool = [p for p in players if getattr(p, "name", None) != exclude]
    if not pool:
        return None

    weights = []
    for p in pool:
        label_w = max(0.1, label_weight_fn(p))
        if position_engine is not None:
            name = getattr(p, "name", "")
            plaus = position_engine.plausibility_at(name, at_x, at_y)
        else:
            plaus = 1.0
        weights.append(max(0.02, label_w * plaus))

    return random.choices(pool, weights=weights, k=1)[0]


# ─────────────────────────────────────────────
# STANDALONE DEMO / SELF-TEST
# Run: python position_engine.py
# Verifies the module works with ZERO dependency on the rest of PLOFA
# beyond a couple of duck-typed stand-ins.
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("\n🧭 PLOFA 26/27 — Position Engine (Checkpoint 5) Standalone Demo")
    print("=" * 64)

    # ── Minimal duck-typed stand-ins so this runs with zero imports ──
    class _FakeProfile:
        def __init__(self, defensive_line=0.5, width=0.5, tempo=0.5,
                     directness=0.5, press_intensity=0.5):
            self.defensive_line = defensive_line
            self.width = width
            self.tempo = tempo
            self.directness = directness
            self.press_intensity = press_intensity

    class _FakeDNA:
        def __init__(self, specialties):
            self.specialties = specialties

    class _FakePlayer:
        def __init__(self, name, position, specialties=None):
            self.name = name
            self.position = position
            self.dna = _FakeDNA(specialties or [])

    squad = [
        _FakePlayer("Keano Walsh", "GK"),
        _FakePlayer("Emeka Obi", "CB", ["ball_playing_cb"]),
        _FakePlayer("Tavish Crane", "CB", ["stopper_defender"]),
        _FakePlayer("Darius Frost", "LB", ["aggressive_fullback"]),
        _FakePlayer("Rico Alves", "RB", ["overlapping_fullback"]),
        _FakePlayer("Mateo Sanz", "CDM", ["anchor_man"]),
        _FakePlayer("Luca Ferrini", "CM", ["box_box", "engine"]),
        _FakePlayer("Kofi Mensah", "CAM", ["creator"]),
        _FakePlayer("Adri Vela", "LW", ["dribbler", "speedster"]),
        _FakePlayer("Dragan Novak", "ST", ["clinical_finisher"]),
        _FakePlayer("Percy", "RW", ["grand_dribbler", "inverted"]),
    ]

    profile = _FakeProfile(defensive_line=0.65, width=0.6, press_intensity=0.65)

    pe = PositionEngine()
    pe.initialize_team("Hartwell City", squad, profile)

    print("\n1. HOME POSITIONS AT KICKOFF (attacking style, high press)\n")
    print(f"  {'Player':<16} {'Pos':<4} {'Home X':>7} {'Home Y':>7}  {'Zone'}")
    print(f"  {'-'*55}")
    for row in pe.snapshot("Hartwell City"):
        print(f"  {row['player']:<16} {row['position']:<4} "
              f"{row['home_x']:>7.1f} {row['home_y']:>7.1f}  {row['zone']}")

    print("\n2. STRIKER PLAUSIBILITY CHECK — the actual bug being fixed\n")
    striker = "Dragan Novak"
    test_points = [
        ("own box (deep build-up)", 15.0, 34.0),
        ("edge of own third", 30.0, 34.0),
        ("halfway line", 52.0, 34.0),
        ("edge of box (his zone)", 88.0, 34.0),
        ("six yard box", 101.0, 34.0),
    ]
    print(f"  {'Location':<28} {'Plausibility Multiplier'}")
    print(f"  {'-'*55}")
    for label, x, y in test_points:
        p = pe.plausibility_at(striker, x, y)
        bar = "█" * int(p * 20)
        print(f"  {label:<28} {p:>5.2f}  {bar}")

    print("\n   -> OLD system: striker had flat weight 0.8 EVERYWHERE on the pitch.")
    print("   -> NEW system: striker's weight is now suppressed near his own goal")
    print("      and boosted near his actual current zone. Same random draw,")
    print("      causally grounded input.")

    print("\n3. SIMULATE 10 MINUTES OF DRIFT (nobody touches the ball) — CDM example\n")
    cdm_state = pe.states["Mateo Sanz"]
    cdm_state.current_x, cdm_state.current_y = 75.0, 20.0  # got dragged forward
    print(f"  {'Minute':>7}  {'Current X':>10} {'Current Y':>10}  {'Dist from home':>15}")
    for minute in range(1, 11):
        pe.drift_minute("Hartwell City", profile, type("P", (), {"value": "second_open"})(),
                         game_state_gd=0, minute=minute)
        s = pe.states["Mateo Sanz"]
        print(f"  {minute:>6}'  {s.current_x:>10.1f} {s.current_y:>10.1f}  "
              f"{s.distance_from_home:>14.1f}m")

    print("\n4. RECEIVER SELECTION DEMO — plausibility_weighted() in action\n")
    ball_x, ball_y = 82.0, 40.0  # ball is in the final third
    print(f"   Ball at ({ball_x}, {ball_y}) — who's plausible to receive?\n")
    label_weights = {
        "CAM": 3.0, "LW": 3.0, "RW": 3.0, "ST": 3.5, "CM": 2.0,
        "CDM": 1.0, "CB": 0.5, "LB": 1.0, "RB": 1.0, "GK": 0.05,
    }
    for p in squad:
        plaus = pe.plausibility_at(p.name, ball_x, ball_y)
        lw = label_weights.get(p.position, 1.0)
        print(f"  {p.name:<16} {p.position:<4} label_w={lw:>4.1f}  "
              f"plaus={plaus:>4.2f}  final_w={lw*plaus:>5.2f}")

    counts = {}
    for _ in range(2000):
        pick = plausibility_weighted(
            pe, squad, lambda p: label_weights.get(p.position, 1.0),
            ball_x, ball_y,
        )
        counts[pick.name] = counts.get(pick.name, 0) + 1
    print("\n   2000-draw distribution (who actually gets picked as receiver):")
    for name, c in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"     {name:<16} {c:>5}  ({c/20:.1f}%)")

    print("\n5. BALL-CENTRIC ELLIPTICAL WEIGHTING (Checkpoint 20)\n")
    print("   The receive pool is an anisotropic ellipse anchored ahead of the ball,")
    print("   elongated along the axis of play — a runner 25m upfield is a live")
    print("   option, a player 25m out to the side is not.\n")
    ball_x, ball_y = 55.0, 34.0   # ball at halfway, central
    print(f"   Ball at ({ball_x}, {ball_y}), attacking right (goal at x=105):\n")
    print(f"   {'Player':<16} {'Pos':<4} {'Cur (x,y)':>16} {'Ellipse w':>9}  {'Ahead?':>6}")
    print(f"   {'-'*60}")
    for p in squad:
        px, py = pe.get_position(p.name)
        ell = pe.ball_centric_weight(p.name, ball_x, ball_y)
        ahead = "yes" if (px - ball_x) > 0 else "no"
        bar = "█" * int(ell * 30)
        print(f"   {p.name:<16} {p.position:<4} {px:>7.1f},{py:<7.1f} {ell:>9.2f}  {ahead:>6}  {bar}")

    print("\n   -> Ellipse is asymmetric: the same 25m displacement AHEAD of the")
    print("      ball outweighs 25m to the SIDE (anisotropy) or BEHIND the ball")
    print("      (forward bias). Both are invisible to a plain circular falloff.")
    print("   -> Composed with a floor, so deliberate recycle/support passes and")
    print("      GK back-pass outlets are never zeroed out.\n")

    print("\n✅ Position Engine module operational — zero dependency on rest of PLOFA.")
    print("   Next: wire into event_chain.py selection functions + match_engine.py minute loop.\n")