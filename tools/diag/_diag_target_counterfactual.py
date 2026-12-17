"""RUNG 1 VERIFICATION — is the target counterfactual stamped on passes?

One fixture match, no export, no season writes. Prints the coverage (the share
of pass events carrying `target_counterfactual`), how often the policy even
HAS a target (`policy_no_target`), and the first distribution of
`policy_target_rank`, which is the number `docs/HUMAN_LAYER_PLAN_2026-12-14.md`
rung 1 exists to produce.

Run:  .venv/Scripts/python.exe tools/diag/_diag_target_counterfactual.py [seed]
"""
import random
import sys
from collections import Counter

sys.path.insert(0, r"D:\PLOFA\plofa")
sys.path.insert(0, r"D:\PLOFA\plofa\tools\diag")

import numpy as np

from _diag_chance_coords import build_pair
from match_engine import EventType

PASS_TYPES = (EventType.PASS, EventType.PROGRESSIVE_PASS,
              EventType.SWITCH_OF_PLAY, EventType.THROUGH_BALL,
              EventType.CROSS_ATTEMPT)


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 777
    random.seed(seed)
    np.random.seed(seed)

    eng = build_pair("Oxton", "Natrican")
    res = eng.simulate()

    passes = [e for e in res.timeline if e.event_type in PASS_TYPES]
    covered = [e for e in passes
               if "target_counterfactual" in (e.metadata or {})]
    cfs = [e.metadata["target_counterfactual"] for e in covered]
    with_target = [c for c in cfs if c.get("policy_target")]

    print(f"seed {seed}: {res.home_goals}-{res.away_goals}, "
          f"{len(res.timeline)} events, {len(passes)} pass events")
    print(f"covered: {len(covered)}/{len(passes)} "
          f"({100.0 * len(covered) / max(1, len(passes)):.1f}%)")

    by_type = Counter(e.event_type.name for e in passes)
    cov_type = Counter(e.event_type.name for e in covered)
    print("\nby pass type:")
    for k in sorted(by_type):
        print(f"  {k:<18} {cov_type.get(k, 0):>4}/{by_type[k]:<4}")

    print(f"\npolicy has a target: {len(with_target)}/{len(cfs)} "
          f"({100.0 * len(with_target) / max(1, len(cfs)):.1f}%)")
    reasons = Counter(c.get("policy_no_target") or "has_target" for c in cfs)
    print("policy_no_target:")
    for k, v in reasons.most_common():
        print(f"  {k:<18} {v:>4}")

    intents = Counter(c.get("policy_intent") for c in cfs)
    print("\npolicy intent on covered passes:")
    for k, v in intents.most_common():
        print(f"  {k:<20} {v:>4}")

    ranks = Counter(c.get("policy_target_rank") for c in with_target)
    print("\npolicy_target_rank (competition ranking, among targets):")
    for k in sorted(ranks, key=lambda v: (v is None, v)):
        label = "unscored" if k is None else str(k)
        print(f"  rank {label:<9} {ranks[k]:>4}  "
              f"({100.0 * ranks[k] / max(1, len(with_target)):.1f}%)")

    auth = Counter(c.get("authority") for c in cfs)
    print("\nreceiver authority on covered passes:")
    for k, v in auth.most_common():
        print(f"  {k:<14} {v:>4}")

    agree = sum(1 for c in cfs if c.get("policy_agrees"))
    seen = sum(1 for c in with_target if c.get("policy_target_seen"))
    scored = sum(1 for c in cfs if c.get("scored_candidates"))
    print(f"\npolicy_agrees:        {agree}/{len(cfs)} "
          f"({100.0 * agree / max(1, len(cfs)):.1f}%)")
    print(f"policy_target_seen:   {seen}/{len(with_target)} "
          f"({100.0 * seen / max(1, len(with_target)):.1f}%)")
    print(f"matrix scored someone:{scored}/{len(cfs)} "
          f"({100.0 * scored / max(1, len(cfs)):.1f}%)")


if __name__ == "__main__":
    main()
