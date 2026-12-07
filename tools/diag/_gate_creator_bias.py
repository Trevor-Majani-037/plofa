"""Read-only A/B gate for the creator-hub term + through-ball opportunity probe.

Two arms, two fixtures each, same seeds, production cognition wiring.
Nothing is written to disk and no engine rules are changed. Run from repo root:

    .venv\\Scripts\\python.exe tools\\diag\\_gate_creator_bias.py

Env:  PLOFA_CREATOR_BIAS controls the bias (this script sets it explicitly).
"""
import contextlib
import io
import random
import statistics
import sys
from collections import Counter

sys.path.insert(0, r"D:\PLOFA\plofa")
sys.path.insert(0, r"D:\PLOFA\plofa\tools\diag")

from _diag_chance_coords import XLSX, build_pair
from attacking_matrix import creator_probe, reset_creator_probe, set_matrix_weights
from brain_integration import set_cognition
from cognition.mind import PlayerMind, clear_minds, register_mind
from cognition_brain import engage_mind_observer
from chance_creation import ChanceCreationLedger
from event_chain import PossessionChain
from match_engine import EventType
from roster_loader import get_loader

FIXTURES = [("Oxton", "Natrican", 123), ("Red Wolves", "Play City", 223)]

# ── read-only through-ball opportunity instrumentation ──────────────
TB_VALUES = []
_TB_ORIG = PossessionChain._through_ball_opportunity.__func__


def _tb_wrapped(cls, *args, **kwargs):
    value = _TB_ORIG(cls, *args, **kwargs)
    TB_VALUES.append(float(value))
    return value


PossessionChain._through_ball_opportunity = classmethod(_tb_wrapped)


def wire_minds(home, away):
    """Mirror auto_run_match.py:1234-1244 — a fresh mind for every player."""
    clear_minds()
    loader = get_loader(XLSX)
    for club in (home, away):
        squad = loader.build_matchday_squad(club)
        for t in squad["starters"] + squad["substitutes"]:
            register_mind(t[0], PlayerMind())
    set_cognition(True)
    engage_mind_observer()


def run(home, away, seed, bias):
    set_matrix_weights(w_creator=bias)
    reset_creator_probe()
    random.seed(seed)
    wire_minds(home, away)
    with contextlib.redirect_stdout(io.StringIO()):
        res = build_pair(home, away).simulate()

    led = ChanceCreationLedger(res.timeline).compute()
    team_of = {}
    for e in res.timeline:
        if e.player and e.team:
            team_of.setdefault(e.player, e.team)
    ev = Counter(e.event_type for e in res.timeline)
    rows = []
    for team in (home, away):
        pp = [(v.get("chances_created", 0) or 0, name) for name, v in led.per_player.items()
              if team_of.get(name) == team]
        tc = sum(c for c, _ in pp)
        top = max(pp) if pp else (0, "-")
        shots = sum(1 for e in res.timeline if e.team == team and e.event_type in (
            EventType.SHOT_ON_TARGET, EventType.SHOT_OFF_TARGET,
            EventType.SHOT_BLOCKED, EventType.HIT_WOODWORK))
        rows.append(dict(team=team, shots=shots, cc=tc, top=top[0], who=top[1],
                         share=(top[0] / tc if tc else 0.0)))
    return rows, ev


for bias in (0.0, 0.18):
    print("\n" + "=" * 70)
    print("ARM  w_creator = %.2f" % bias)
    print("=" * 70)
    all_rows = []
    for home, away, seed in FIXTURES:
        try:
            rows, ev = run(home, away, seed, bias)
        except Exception as exc:
            print("  FAILED %s v %s: %s %s" % (home, away, type(exc).__name__, exc))
            continue
        all_rows.extend(rows)
        score = "%s v %s" % (home, away)
        for r in rows:
            print("  %-24s %-18s shots=%2d cc=%2d top=%d (%.0f%%) %s" % (
                score, r["team"], r["shots"], r["cc"], r["top"],
                100 * r["share"], r["who"]))
        print("    events: THROUGH_BALL=%d CROSS_ATTEMPT=%d PASS=%d PROGRESSIVE=%d  "
              "creator_probe=%s" % (ev[EventType.THROUGH_BALL],
                                    ev[EventType.CROSS_ATTEMPT], ev[EventType.PASS],
                                    ev[EventType.PROGRESSIVE_PASS], creator_probe()))
    if all_rows:
        print("  ARM SUMMARY: shots/match %.1f  cc/team %.2f  top %.2f  share %.2f" % (
            statistics.mean(r["shots"] for r in all_rows),
            statistics.mean(r["cc"] for r in all_rows),
            statistics.mean(r["top"] for r in all_rows),
            statistics.mean(r["share"] for r in all_rows)))

if TB_VALUES:
    n = len(TB_VALUES)
    print("\n" + "=" * 70)
    print("THROUGH-BALL OPPORTUNITY (both arms, n=%d calls)" % n)
    print("  mean %.3f  median %.3f  max %.3f" % (
        statistics.mean(TB_VALUES), statistics.median(TB_VALUES), max(TB_VALUES)))
    for lo, hi in ((0, .05), (.05, .15), (.15, .3), (.3, .5), (.5, .75), (.75, 1.01)):
        print("   [%.2f, %.2f) : %4d  (%.1f%%)" % (
            lo, hi, sum(1 for v in TB_VALUES if lo <= v < hi),
            100 * sum(1 for v in TB_VALUES if lo <= v < hi) / n))
    print("  >0: %d (%.1f%%)" % (sum(1 for v in TB_VALUES if v > 0),
                                 100 * sum(1 for v in TB_VALUES if v > 0) / n))
