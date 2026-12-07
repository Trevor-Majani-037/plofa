"""Read-only A/B for the any-step through-ball rule. One arm per process,
because PLOFA_TB_ANY_STEP is read at import time.

    .venv\\Scripts\\python.exe tools\\diag\\_gate_tb_step.py off
    .venv\\Scripts\\python.exe tools\\diag\\_gate_tb_step.py on
"""
import os
import sys

_ARM = (sys.argv[1] if len(sys.argv) > 1 else "off").lower()
os.environ["PLOFA_TB_ANY_STEP"] = "1" if _ARM == "on" else "0"

sys.path.insert(0, r"D:\PLOFA\plofa")
sys.path.insert(0, r"D:\PLOFA\plofa\tools\diag")

import contextlib
import io
import random
import statistics
from collections import Counter

import event_chain
from _diag_chance_coords import XLSX, build_pair
from attacking_matrix import set_matrix_weights
from brain_integration import set_cognition
from chance_creation import ChanceCreationLedger
from cognition.mind import PlayerMind, clear_minds, register_mind
from cognition_brain import engage_mind_observer
from match_engine import EventType
from roster_loader import get_loader

FIXTURES = [("Oxton", "Natrican", 123), ("Red Wolves", "Play City", 223)]

# Count opportunity calls: the function is only reached when the step gate opens.
_TB_CALLS = [0]
_TB_ORIG = event_chain.PossessionChain._through_ball_opportunity.__func__


def _tb_wrapped(cls, *args, **kwargs):
    _TB_CALLS[0] += 1
    return _TB_ORIG(cls, *args, **kwargs)


event_chain.PossessionChain._through_ball_opportunity = classmethod(_tb_wrapped)


def wire_minds(home, away):
    clear_minds()
    loader = get_loader(XLSX)
    for club in (home, away):
        squad = loader.build_matchday_squad(club)
        for t in squad["starters"] + squad["substitutes"]:
            register_mind(t[0], PlayerMind())
    set_cognition(True)
    engage_mind_observer()


print("ARM PLOFA_TB_ANY_STEP=%s (module flag=%s)" % (_ARM, event_chain.PLOFA_TB_ANY_STEP))
set_matrix_weights(w_creator=0.0)  # keep the rejected hub experiment out of this gate
summary = []

for home, away, seed in FIXTURES:
    _TB_CALLS[0] = 0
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
        top = max(pp) if pp else (0, "-")
        shots = sum(1 for e in res.timeline if e.team == team and e.event_type in (
            EventType.SHOT_ON_TARGET, EventType.SHOT_OFF_TARGET,
            EventType.SHOT_BLOCKED, EventType.HIT_WOODWORK))
        summary.append((shots, tc, top[0]))
        print("  %-18s shots=%2d cc=%2d top=%d (%s)" % (team, shots, tc, top[0], top[1]))
    print("  THROUGH_BALL=%d  PASS=%d  PROGRESSIVE=%d  opportunity_calls=%d  goals=%s" % (
        ev[EventType.THROUGH_BALL], ev[EventType.PASS],
        ev[EventType.PROGRESSIVE_PASS], _TB_CALLS[0], res.score if hasattr(res, "score") else "-"))

if summary:
    print("ARM SUMMARY shots/team %.2f  cc/team %.2f  top %.2f" % (
        statistics.mean(r[0] for r in summary), statistics.mean(r[1] for r in summary),
        statistics.mean(r[2] for r in summary)))
