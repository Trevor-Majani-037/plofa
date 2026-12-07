"""A/B GATE — the on-ball carrier inherits his last held head heading.

One arm per process, because PLOFA_CARRIER_FACING is read from the environment.

    python tools\\diag\\_gate_carrier_facing.py off
    python tools\\diag\\_gate_carrier_facing.py raw
    python tools\\diag\\_gate_carrier_facing.py clamp

ARM off   : legacy — every carrier's actor cone points at the opponent goal.
ARM raw   : inherit the held head bearing exactly (FAILED 2026-12-01).
ARM clamp : inherit the check, clamped to the role's forward cone (the repair).

WHAT IS MEASURED
----------------
* wiring: decisions where a held heading was actually supplied, and how many
  of those were more than 20 deg away from dead ahead (the seam is live);
* on-ball: passes, completion, progressive passes, through balls, carries,
  turnovers, shots, xG, chances created;
* outcome: goals, possession.

This gate deliberately does NOT promote anything. It is the measurement the
switch is waiting for.
"""
import os
import sys

_ARM = (sys.argv[1] if len(sys.argv) > 1 else "off").lower()
if _ARM not in ("off", "raw", "clamp"):
    raise SystemExit("arm must be off | raw | clamp")
os.environ["PLOFA_CARRIER_FACING"] = {"off": "0", "raw": "raw", "clamp": "clamp"}[_ARM]

sys.path.insert(0, r"D:\PLOFA\plofa")
sys.path.insert(0, r"D:\PLOFA\plofa\tools\diag")

import contextlib
import io
import math
import random
import statistics
from collections import Counter

import ball_vision
import perception
import situational_decision
from attacking_matrix import set_matrix_weights
from brain_integration import set_cognition
from chance_creation import ChanceCreationLedger
from cognition.mind import PlayerMind, clear_minds, register_mind
from cognition_brain import engage_mind_observer
from match_engine import EventType
from roster_loader import get_loader
from _diag_chance_coords import XLSX, build_pair

FIXTURES = [("Oxton", "Natrican", 123), ("Red Wolves", "Play City", 223)]

# ── wiring probe: is the facing actually reaching perceive()? ─────────
_ORIG_PERCEIVE = perception.perceive
_STATS = Counter()
_DECLARED = [None]


def _counting_perceive(*args, **kwargs):
    facing = kwargs.get("facing", None)
    if facing is not None:
        _STATS["decisions_with_heading"] += 1
        forward = 0.0 if args[7] else math.pi   # attacks_right
        delta = abs((float(facing) - forward + math.pi) % (2 * math.pi) - math.pi)
        if delta > math.radians(20.0):
            _STATS["decisions_off_forward"] += 1
    return _ORIG_PERCEIVE(*args, **kwargs)


perception.perceive = _counting_perceive


def wire_minds(home, away):
    clear_minds()
    ball_vision.clear_caches()
    loader = get_loader(XLSX)
    for club in (home, away):
        squad = loader.build_matchday_squad(club)
        for t in squad["starters"] + squad["substitutes"]:
            register_mind(t[0], PlayerMind())
    set_cognition(True)
    engage_mind_observer()


print("ARM PLOFA_CARRIER_FACING=%s (module flag=%s)" % (
    _ARM, situational_decision._carrier_facing_armed()))
set_matrix_weights(w_creator=0.0)  # keep the rejected hub experiment out

summary = []

for home, away, seed in FIXTURES:
    random.seed(seed)
    wire_minds(home, away)
    with contextlib.redirect_stdout(io.StringIO()):
        res = build_pair(home, away).simulate()

    led = ChanceCreationLedger(res.timeline).compute()
    ev = Counter(e.event_type for e in res.timeline)
    team_of = {}
    for e in res.timeline:
        if e.player and e.team:
            team_of.setdefault(e.player, e.team)

    for team in (home, away):
        pp = [(v.get("chances_created", 0) or 0, n) for n, v in led.per_player.items()
              if team_of.get(n) == team]
        tc = sum(c for c, _ in pp)
        shots = [e for e in res.timeline if e.team == team and e.event_type in (
            EventType.SHOT_ON_TARGET, EventType.SHOT_OFF_TARGET,
            EventType.SHOT_BLOCKED, EventType.HIT_WOODWORK)]
        passes = [e for e in res.timeline if e.team == team
                  and e.event_type == EventType.PASS]
        turnovers = sum(1 for e in res.timeline if e.team == team
                        and e.event_type == EventType.TURNOVER)
        xg = sum(float(getattr(e, "xg", 0.0) or 0.0) for e in shots)
        goals = sum(1 for e in res.timeline if e.team == team
                    and e.event_type == EventType.GOAL)
        row = dict(team=team, goals=goals, shots=len(shots), xg=xg,
                   ch=tc, passes=len(passes), turnovers=turnovers)
        summary.append(row)
        print("  %-18s goals=%d shots=%2d xG=%.2f cc=%2d passes=%3d turn=%d" % (
            team, goals, len(shots), xg, tc, len(passes), turnovers))

    print("  THROUGH_BALL=%d  score=%s" % (
        ev[EventType.THROUGH_BALL],
        res.score if hasattr(res, "score") else "-"))

print("WIRING decisions_with_heading=%d  decisions_off_forward=%d" % (
    _STATS["decisions_with_heading"], _STATS["decisions_off_forward"]))
if summary:
    for key in ("shots", "xg", "ch", "passes", "turnovers"):
        print("ARM SUMMARY %-10s %.2f" % (
            key, statistics.mean(r[key] for r in summary)))
