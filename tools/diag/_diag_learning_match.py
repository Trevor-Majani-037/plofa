"""One-match smoke for the per-player habit layer (``PLOFA_PLAYER_LEARNING=1``).

Runs ONE collector fixture match with the layer armed and prints:
  * the staging counters (staged / learned / expired / mismatched) — proof
    the decision seam and the event tap are actually wired in a live match;
  * every player's learner after the match: updates, ||theta||, eta, and the
    intents his habit layer now favours (largest bias in the average
    context).

Usage:
    PLOFA_PLAYER_LEARNING=1 PLOFA_ONBALL_VISION=1 .venv/Scripts/python.exe \
        tools/diag/_diag_learning_match.py --seed 777
"""
from __future__ import annotations

import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

import player_learning as pl  # noqa: E402
import surrogate_collect as sc  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--template", default="ATT", choices=["ATT", "CAM", "base"])
    a = ap.parse_args()

    tpl = {"ATT": sc.TEMPLATE_ATT, "CAM": sc.TEMPLATE_CAM,
           "base": sc.TEMPLATE_BASE}[a.template]
    pl.clear_learners()
    pl.reset_pending()
    pl.reset_stats()
    random.seed(a.seed)
    eng = sc._build_match_components(
        "Probe FC", "Rival FC", "balanced", "fluid_counter", template=tpl,
    )
    result = eng.simulate()
    st = pl.stats()
    print(f"armed={pl.armed()} seed={a.seed} template={a.template} "
          f"goals {result.home_goals}-{result.away_goals}")
    print("staging:", st)
    print("pending left:", len(pl._PENDING))
    rehearsed = pl.consolidate_all()
    print("rehearsed:", {k: v for k, v in rehearsed.items() if v})
    profiles = pl.profile_all()
    team_of = {name: team for (team, name) in pl.learners()}
    rows = []
    for name, prof in profiles.items():
        top = ", ".join(f"{t['intent']}:{t['bias']:+.2f}" for t in prof["top"])
        rows.append((prof["n"], prof["norm"], prof["eta"], team_of.get(name, ""),
                     name, prof["consolidated"], top))
    rows.sort(reverse=True)
    print(f"\n{'updates':>7} {'|theta|':>7} {'eta':>7} {'rehears':>7}  "
          f"{'team':<10} {'player':<6}  top habits (average context)")
    for n, norm, eta, team, name, cons, top in rows:
        print(f"{n:7d} {norm:7.3f} {eta:7.4f} {cons:7d}  "
              f"{team:<10} {name:<6}  {top}")


if __name__ == "__main__":
    main()
