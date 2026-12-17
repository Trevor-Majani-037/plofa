"""One-match diagnostic: role-family touch diet under a template and policy.

The v9 audit target (>= 8 % of steps per family, AM and WING >= 2,000) is
measured against the collector's own output.  The engine's touch diet is
mostly defenders + keeper, so before committing to a 20-30 match collection
this runs ONE match and prints the family shares, so the template rotation
is chosen from a measurement rather than a guess.

Usage:
    python tools/diag/_diag_v9_template.py --template CAM --policy heuristic --seed 700
    python tools/diag/_diag_v9_template.py --template ATT --policy neural --seed 700
"""
from __future__ import annotations

import argparse
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

import surrogate_collect as sc  # noqa: E402
from role_features import _role_family  # noqa: E402


def _templates():
    return {
        "base": sc.TEMPLATE_BASE,
        "CAM": sc.TEMPLATE_CAM,
        "CF": sc.TEMPLATE_CF,
        # Five distinct attacking roles (no CM, one CDM): the maximum number
        # of attackers that can be on the pitch without stacking two players
        # on the same home position (FormationEngine only spreads CB and CM).
        "ATT": [
            ("GK", "GK"), ("CB1", "CB"), ("CB2", "CB"), ("LB", "LB"), ("RB", "RB"),
            ("CDM", "CDM"), ("CAM", "CAM"), ("LW", "LW"), ("RW", "RW"),
            ("ST", "ST"), ("CF", "CF"),
        ],
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--template", default="CAM", choices=list(_templates()))
    p.add_argument("--policy", default="neural", choices=list(sc.COLLECT_POLICIES))
    p.add_argument("--seed", type=int, default=700)
    p.add_argument("--explore", type=float, default=0.12)
    a = p.parse_args()

    sc._COLLECTION_TEMPLATES = [_templates()[a.template]]
    raw = sc.collect_from_matches(
        n_matches=1, seed=a.seed, policy=a.policy, verbose=False,
        explore=a.explore, explore_situational=True,
    )
    fam = collections.Counter(_role_family(pos) for _, _, _, _, pos in raw)
    tot = len(raw) or 1
    print(f"policy={a.policy} template={a.template} seed={a.seed} "
          f"pairs={len(raw)} explored={sc.sc_explored()}")
    print("  " + "  ".join(f"{k}:{v} ({100 * v / tot:.1f}%)"
                           for k, v in fam.most_common()))
    att = sum(fam.get(k, 0) for k in ("AM", "WING", "ST"))
    print(f"  attacking roles: {att} ({100 * att / tot:.1f}%)")
    intents = collections.Counter(
        i.value if hasattr(i, "value") else str(i) for _, i, _, _, _ in raw)
    print("  intents: " + ", ".join(f"{k}:{v}" for k, v in intents.most_common()))


if __name__ == "__main__":
    main()
