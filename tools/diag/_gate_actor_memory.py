"""A/B GATE — actor memory (step 2): a man seen seconds ago survives the cone.

One arm per process, because PLOFA_ACTOR_MEMORY is read at call time.

    python tools\\diag\\_gate_actor_memory.py off
    python tools\\diag\\_gate_actor_memory.py on

ARM off : legacy — every unseen actor is indistinguishable from nonexistent.
ARM on  : a sighting from the last 4 s is restored with growing position error.

Measures the same outcome set as the carrier gate, plus a wiring counter for
how many decisions actually received a remembered actor.

This gate does NOT promote anything. It is the measurement the switch waits for.
"""
import os
import sys

_ARM = (sys.argv[1] if len(sys.argv) > 1 else "off").lower()
if _ARM not in ("off", "on"):
    raise SystemExit("arm must be off | on")
os.environ["PLOFA_ACTOR_MEMORY"] = "1" if _ARM == "on" else "0"

sys.path.insert(0, r"D:\PLOFA\plofa")
sys.path.insert(0, r"D:\PLOFA\plofa\tools\diag")

import contextlib
import io
import random
import statistics
from collections import Counter

import ball_vision
import perception
from attacking_matrix import set_matrix_weights
from brain_integration import set_cognition
from chance_creation import ChanceCreationLedger
from cognition.mind import PlayerMind, clear_minds, register_mind
from cognition_brain import engage_mind_observer
from match_engine import EventType
from roster_loader import get_loader
from _diag_chance_coords import XLSX, build_pair

FIXTURES = [("Oxton", "Natrican", 123), ("Red Wolves", "Play City", 223)]

_STATS = Counter()
_ORIG_PERCEIVE = perception.perceive


def _counting_perceive(*args, **kwargs):
    out = _ORIG_PERCEIVE(*args, **kwargs)
    scene = out[1] if kwargs.get("return_scene") else None
    if scene is not None:
        _STATS["decisions"] += 1
        if len(scene.get("defenders", [])) or len(scene.get("teammates", [])):
            _STATS["decisions_with_actors"] += 1
    return out


perception.perceive = _counting_perceive

_ORIG_INJECT = perception._actor_memory_update_and_inject


def _counting_inject(*args, **kwargs):
    tms, defs, overrides = _ORIG_INJECT(*args, **kwargs)
    if overrides:
        _STATS["decisions_with_recall"] += 1
        _STATS["recalled_actors"] += len(overrides)
    return tms, defs, overrides


perception._actor_memory_update_and_inject = _counting_inject


def wire_minds(home, away):
    clear_minds()
    ball_vision.clear_caches()
    perception.clear_actor_memory()
    loader = get_loader(XLSX)
    for club in (home, away):
        squad = loader.build_matchday_squad(club)
        for t in squad["starters"] + squad["substitutes"]:
            register_mind(t[0], PlayerMind())
    set_cognition(True)
    engage_mind_observer()


print("ARM PLOFA_ACTOR_MEMORY=%s (module flag=%s)" % (
    _ARM, perception.actor_memory_armed()))
set_matrix_weights(w_creator=0.0)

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
    print("  THROUGH_BALL=%d" % ev[EventType.THROUGH_BALL])

print("WIRING decisions=%d  decisions_with_actors=%d  with_recall=%d  recalled=%d" % (
    _STATS["decisions"], _STATS["decisions_with_actors"],
    _STATS["decisions_with_recall"], _STATS["recalled_actors"]))
if summary:
    for key in ("shots", "xg", "ch", "passes", "turnovers"):
        print("ARM SUMMARY %-10s %.2f" % (
            key, statistics.mean(r[key] for r in summary)))
