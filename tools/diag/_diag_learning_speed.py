"""The learning-speed probe — who learns faster, measured in real matches.

The bandit probe (``_diag_learning_curve.py``) shows the update converges on a
controlled task.  This one asks the match-level question the habit layer
exists for:

    after N matches, does each player's adapter have a *different* shape, and
    does the difference follow his DNA trait (age x attention)?

It plays N fixtures with the habit layer ARMED and PERSISTED between them
(export -> season-store shape -> import), rehearses after each match
(consolidation), and prints, per player:

  * ``n``       decisions the habit layer has learned from, cumulatively
  * ``|theta|`` size of what he has learned (bounded by the trust region)
  * ``top``     the intent he now prefers in his average situation, and by how
                much (logit bias) — the readable habit
  * ``eta``     his DNA learning rate

Read the ``|theta|`` column down the table: it is the learning curve.  Two
players in the same brain family diverge because their ``eta`` and the
situations they actually lived differ — that is the individual, not the
system.

Usage:
    .venv/Scripts/python.exe tools/diag/_diag_learning_speed.py \
        --matches 4 --template ATT --seed 11

Cost: ~5-15 min per match in this harness.  3-4 matches is a probe.
"""
from __future__ import annotations

import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

os.environ.setdefault("PLOFA_PLAYER_LEARNING", "1")
os.environ.setdefault("PLOFA_ONBALL_VISION", "1")

import numpy as np  # noqa: E402

import player_learning as pl  # noqa: E402
import surrogate_collect as sc  # noqa: E402

TEMPLATES = {"ATT": sc.TEMPLATE_ATT, "CAM": sc.TEMPLATE_CAM,
             "base": sc.TEMPLATE_BASE}


def _play(template, seed):
    random.seed(seed)
    eng = sc._build_match_components(
        "Probe FC", "Rival FC", "balanced", "fluid_counter",
        template=TEMPLATES[template],
    )
    pl.reset_pending()
    pl.reset_stats()
    return eng.simulate()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=4)
    ap.add_argument("--template", default="ATT", choices=list(TEMPLATES))
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--team", default="Probe FC")
    a = ap.parse_args()

    print(f"armed={pl.armed()} template={a.template} matches={a.matches} "
          f"team={a.team}\n")

    pl.clear_learners()
    history = []          # per match: {player: profile}
    for i in range(a.matches):
        result = _play(a.template, a.seed + i)
        rehearsed = pl.consolidate_all()
        store = pl.export_learners()
        profiles = {
            name: prof for name, prof in pl.profile_all().items()
            if prof["n"] > 0
        }
        history.append(profiles)
        st = pl.stats()
        print(f"match {i + 1}: {result.home_goals}-{result.away_goals}  "
              f"staged {st['staged']}  learned {st['learned']}  "
              f"rehearsed {sum(rehearsed.values())}  "
              f"players {len(profiles)}")
        # Season-store hand-off: exactly what a matchday boundary does.
        pl.clear_learners()
        pl.import_learners(store, merge=False)

    players = sorted({p for m in history for p in m})
    print(f"\n{'player':<8} {'eta':>7} " +
          " ".join(f"{'m' + str(i + 1) + ' |theta|':>12}"
                   for i in range(len(history))) +
          f"  {'n':>5}  top habit after match {len(history)}")
    for name in players:
        eta = history[-1].get(name, {}).get("eta", 0.0)
        cells = []
        for prof in history:
            row = prof.get(name)
            cells.append(f"{row['norm']:>12.3f}" if row else f"{'-':>12}")
        last = history[-1].get(name)
        n = last["n"] if last else 0
        if last and last["top"]:
            top = last["top"][0]
            habit = f"{top['intent']} {top['bias']:+.2f}"
        else:
            habit = "(none)"
        print(f"{name:<8} {eta:>7.4f} " + " ".join(cells) +
              f"  {n:>5}  {habit}")

    # The trait and the learned magnitude should agree in sign across players.
    # Final match only: one observation per player, not a repeated measure.
    #
    # RAW |theta| IS THE WRONG MEASURE.  It is driven first by EXPOSURE — how
    # many decisions the player actually took (a keeper can take twice the
    # touches of a centre-back) — and only second by his eta.  Accumulated
    # gradient magnitude grows roughly with sqrt(n), so the exposure-controlled
    # quantity is |theta| / sqrt(n).  Both correlations are printed: if the raw
    # one is positive and the controlled one is not, the "trait" is the touch
    # diet, not the trait.
    pairs = [(prof["eta"], prof["norm"], prof["n"])
             for prof in history[-1].values() if prof["n"] > 0]
    if len(pairs) > 2:
        etas = np.array([p[0] for p in pairs])
        norms = np.array([p[1] for p in pairs])
        ns = np.array([p[2] for p in pairs], dtype=float)
        scaled = norms / np.sqrt(ns)
        if etas.std() > 0 and norms.std() > 0:
            print(f"\ncorr(eta, |theta|)             = "
                  f"{np.corrcoef(etas, norms)[0, 1]:+.2f}   (raw)")
        if etas.std() > 0 and scaled.std() > 0:
            print(f"corr(eta, |theta|/sqrt(n))     = "
                  f"{np.corrcoef(etas, scaled)[0, 1]:+.2f}   "
                  f"(exposure-controlled)")
        if ns.std() > 0 and norms.std() > 0:
            print(f"corr(n, |theta|)               = "
                  f"{np.corrcoef(ns, norms)[0, 1]:+.2f}   "
                  f"(how much is just touches)")
        print("A positive controlled correlation is the trait showing up in "
              "behaviour;\na raw-only correlation is the touch diet talking.  "
              "One match per player, so treat it as a direction.")


if __name__ == "__main__":
    main()
