"""The transfer experiment — does a habit survive a change of system?

The claim the habit layer makes is narrow and testable:

    what a player learns in one system is available to him in the next one,

because ``phi`` is the football situation (pressure, third, zone, scoreline),
never the opponent, the formation or the club.  This probe measures it.

Three matches, one team (``Probe FC``), same seed for the two B arms:

  A   system A: template ``ATT`` (5 attackers, no CM).  Played ARMED, so its
      decisions update each player's ``theta``.  A snapshot is taken at the
      end.  This is "matchday 1".
  B0  system B: template ``CAM`` (a CM in the XI, no CF).  Played from ZERO
      adapters — a fresh player who never played system A.
  B1  system B again, same seed and squads, but every adapter is hydrated
      from the snapshot A took.  Same learning rules in both B arms, so the
      only difference is the starting habit.

The read-out is per player: his intent mix in B0 vs B1, the total variation
distance between them, and whether the intent his A-habit favours is chosen
more often when the habit is carried.  A habit that changes nothing under a
new system is not continuous learning — it is bookkeeping.

WHAT THIS TESTS, EXACTLY.  The template squads name players after their slot
(``GK``, ``CAM``, ``LW`` ...), so "the same player" across A and B means the
same slot label.  System A (``ATT``: five attackers, no CM) and B (``CAM``: a
CM in the XI, no CF) share GK, CB1, CB2, LB, RB, CDM, CAM, LW, RW and ST — so
the comparison covers those ten men, each keeping his role while the XI around
him, the opponent and the match change.  It does NOT test a player changing
ROLE: in this harness a role change also renames the man, so the habit would
have no key to travel under.  Cross-role carry is a property of the name-keyed
season store and is unit-tested; it is not measured in a match yet.

One seed is a probe, not a gate: report the direction, do not promote on it.

Usage:
    .venv/Scripts/python.exe tools/diag/_diag_learning_transfer.py \
        --seed-a 11 --seed-b 77
"""
from __future__ import annotations

import argparse
import collections
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

# Armed before player_learning is imported: the seam checks the variable.
os.environ.setdefault("PLOFA_PLAYER_LEARNING", "1")
os.environ.setdefault("PLOFA_ONBALL_VISION", "1")
os.environ["PLOFA_LEARNING_TRACE"] = "1"

import numpy as np  # noqa: E402

import player_learning as pl  # noqa: E402
import surrogate_collect as sc  # noqa: E402

TEMPLATES = {"ATT": sc.TEMPLATE_ATT, "CAM": sc.TEMPLATE_CAM,
             "base": sc.TEMPLATE_BASE}


def _play(template, seed):
    """One fixture; returns (result, trace rows)."""
    random.seed(seed)
    eng = sc._build_match_components(
        "Probe FC", "Rival FC", "balanced", "fluid_counter",
        template=TEMPLATES[template],
    )
    pl.reset_pending()
    pl.reset_stats()
    pl.clear_trace()
    result = eng.simulate()
    return result, pl.trace_rows()


def _mix(rows, team="Probe FC"):
    """{player: Counter(intent)} for one team."""
    out = collections.defaultdict(collections.Counter)
    for r in rows:
        if r["team"] == team:
            out[r["player"]][r["intent"]] += 1
    return out


def _shares(counter):
    n = sum(counter.values()) or 1
    return {k: v / n for k, v in counter.items()}


def _tv(a, b):
    keys = set(a) | set(b)
    return 0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-a", type=int, default=11)
    ap.add_argument("--seed-b", type=int, default=77)
    ap.add_argument("--system-a", default="ATT", choices=list(TEMPLATES))
    ap.add_argument("--system-b", default="CAM", choices=list(TEMPLATES))
    ap.add_argument("--min-decisions", type=int, default=8)
    a = ap.parse_args()

    print(f"habit layer armed={pl.armed()}  "
          f"A={a.system_a} seed {a.seed_a}  B={a.system_b} seed {a.seed_b}\n")

    # ── A: matchday 1 in the old system ──────────────────────────────
    pl.clear_learners()
    result_a, rows_a = _play(a.system_a, a.seed_a)
    snapshot = pl.export_learners()
    habited = {name: prof for name, prof in pl.profile_all().items()
               if prof["n"] > 0}
    print(f"A  ({a.system_a}) goals {result_a.home_goals}-"
          f"{result_a.away_goals}  staged {pl.stats()['staged']}  "
          f"learned {pl.stats()['learned']}  players {len(habited)}")

    # ── B0: same system B, a player with no history ──────────────────
    pl.clear_learners()
    result_b0, rows_b0 = _play(a.system_b, a.seed_b)
    print(f"B0 ({a.system_b}) goals {result_b0.home_goals}-"
          f"{result_b0.away_goals}  staged {pl.stats()['staged']}  "
          f"learned {pl.stats()['learned']}")

    # ── B1: same match, the habit carried in ─────────────────────────
    pl.clear_learners()
    pl.import_learners(snapshot, merge=False)
    result_b1, rows_b1 = _play(a.system_b, a.seed_b)
    print(f"B1 ({a.system_b}) goals {result_b1.home_goals}-"
          f"{result_b1.away_goals}  staged {pl.stats()['staged']}  "
          f"learned {pl.stats()['learned']}\n")

    mix0 = _mix(rows_b0)
    mix1 = _mix(rows_b1)

    print(f"{'player':<8} {'n0':>4} {'n1':>4} {'TV':>6}  "
          f"{'A top habit':<20} {'@A':>6} {'@B0':>6} {'@B1':>6}  did it show?")
    shown = total = 0
    tvs = []
    for name in sorted(set(mix0) | set(mix1)):
        c0, c1 = mix0.get(name, collections.Counter()), mix1.get(name, collections.Counter())
        n0, n1 = sum(c0.values()), sum(c1.values())
        if min(n0, n1) < a.min_decisions:
            continue
        s0, s1 = _shares(c0), _shares(c1)
        tv = _tv(s0, s1)
        tvs.append(tv)
        prof = habited.get(name)
        if not prof or not prof["top"]:
            print(f"{name:<8} {n0:>4} {n1:>4} {tv:>6.3f}  "
                  f"{'(no A habit)':<20}")
            continue
        top = prof["top"][0]["intent"]
        # The share of the favoured intent in the system where he learned it
        # is not the A share (different system) — it is his habit strength.
        p0, p1 = s0.get(top, 0.0), s1.get(top, 0.0)
        showed = p1 > p0
        total += 1
        shown += int(showed)
        print(f"{name:<8} {n0:>4} {n1:>4} {tv:>6.3f}  "
              f"{top:<20} {prof['top'][0]['bias']:>+6.2f} "
              f"{p0:>6.2f} {p1:>6.2f}  {'yes' if showed else 'no'}")

    if tvs:
        print(f"\nmean TV between the two B arms: {np.mean(tvs):.3f} "
              f"(0 = the habit changed no decision)")
    if total:
        print(f"players whose A-favoured intent was chosen more often with "
              f"the habit: {shown}/{total}")
    print("\nOne seed is a probe: it shows whether carry-over is real, not "
          "how large it is. A gate needs the paired 7-seed form.")


if __name__ == "__main__":
    main()
