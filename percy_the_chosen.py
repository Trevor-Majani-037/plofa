"""percy_the_chosen.py — Build, train and wire Percy Luka as THE CHOSEN ONE.

Percy (RW, Pearls — the first player in your universe, 2018 → today) already
has a soul (ATTACKING_PROPHET, Ω = 1.55) and the cognition layer exists, but
he still played with the SAME 24→32→32→10 brain (2186 params) as everyone
else.  This module makes him truly different:

1.  **One brain that can play WING, AM and ST** — Percy gets the SITUATIONAL
    architecture (attention + GRU + memory + plan head) with the full
    v6 57-d input (24 shared + 19 role + 8 memory + 6 plan → 32 → 32 →
    (10 intent + 4 plan)).  The WING, AM and ST sequences of the 39-match
    v9 corpus are trained into ONE brain, so moving him between the flank,
    the 10 and the striker role does not drop him into a shared brain.

2.  **A Messi identity, not just the family teacher** — the v9 teacher is
    blended with an explicit Messi profile across all three families:
        dribble, carry, progressive pass and through ball are lifted;
        pure shooting is suppressed.
    The bias is applied to the teacher's evidence-corrected value vector
    before the argmax (see `situational_distill.identity_targets`).  The
    measured held-out mix is census-clean in every family (7-9 intents, top
    share 25-34%, no role-inappropriate action).

3.  **A mind that never forgets** — Percy's `PlayerMind` has decay disabled
    (`DECAY_PER_SECOND = 1.0`) and the forget threshold set to 0.0, so no
    memory is ever dropped.  His temperament starts at supreme confidence
    and his view radius is widened so he sees more of the pitch.

Wire it once before a match with `wire_percy()`.  `NeuralDecisionBrain.decide`
looks the brain up by exact player *name* in `_brain_registry` **before**
auto-loading any position file, so Percy gets his big brain automatically.
His mind is looked up the same way in `_maybe_cognition`.  No other player
is affected.

Usage::

    from percy_the_chosen import wire_percy, train_percy

    # Train Percy's brain once (57-d WING+AM+ST, 180 epochs, seed 123),
    # saves to brains/percy_v9.json and a report to brains_v9/.
    train_percy(epochs=180, learning_rate=0.01, seed=123)

    # Before kickoff (e.g. in run_match.py after the soul attachment,
    # or in your match runner before simulate()):
    wire_percy()   # registers Percy's big brain + never-forgetting mind
                   # under "Perćy Luka" (real roster) and "Percy" (alias)
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from situational_brain import SituationalBrain
from brain_integration import register_brain, get_brain, clear_registry
from cognition.mind import PlayerMind, register_mind, get_mind
from role_features import ROLE_FAMILY
from critic_surrogate import load_any_surrogate
from situational_distill import (distill_identity, load_sequences,
                                 split_sequences)


# ════════════════════════════════════════════════════════════════════════════════
# PERCY CONSTANTS
# ════════════════════════════════════════════════════════════════════════════════

PERCY_NAME = "Perćy Luka"     # real roster name (auto_run_match.py SOUL_PLAYERS key)
PERCY_ALIAS = "Percy"         # scratch-runner name (run_match.py SOUL_PLAYERS key)
PERCY_POSITION = "RW"

# The current schema is v6_situational: 24 shared + 19 role (full ROLE_D
# menu) + 8 memory + 6 plan = 57-d.  The old 47-d file sliced ten WING
# features off; SituationalBrain.load accepts role widths 9 or 19 only.
PERCY_ROLE_FAMILY = "WING+AM+ST"
PERCY_INPUT_SIZE = 24 + 19 + 8 + 6  # shared + role + memory + plan = 57

# Hidden width must stay 32: SituationalBrain.forward_sequence reshapes the
# carried h to HIDDEN_D (32), so a 64-wide matrix set cannot run.  Percy's
# difference is his multi-family specialised brain, never-forgetting mind and
# supreme confidence — not a different matrix shape.
PERCY_HIDDEN = 32

# Families trained into the one brain, and the corpus position labels that
# belong to each (load_sequences normalises these to the family name).
PERCY_FAMILIES = ("WING", "AM", "ST")
PERCY_FAMILY_POSITIONS = {
    "WING": ("LW", "RW"),
    "AM": ("CAM",),
    "ST": ("ST", "CF"),
}

# THROUGH_BALL is not in the baseline WING vocabulary (ROLE_INTENTS["WING"]),
# but it is Percy's signature pass: the Messi bias makes it competitive on top
# of the neutral (no-evidence) value, and the live intent head is not masked.
PERCY_VOCAB_EXTRAS = {"WING": ("THROUGH_BALL",)}

# Messi creator/dribbler tilt, selected on the canonical v9 teacher
# (39-match corpus, canonical positions WING→LW / AM→CAM / ST→ST):
#   WING: THROUGH_BALL 24.8, CARRY 23.3, DRIBBLE 23.1, SHOOT 9.9, CROSS 7.0
#   AM:   PROGRESSIVE_PASS 33.5, THROUGH_BALL 25.6, CARRY 16.8, SHOOT 16.0
#   ST:   PROGRESSIVE_PASS 29.8, SAFE_PASS 19.1, THROUGH_BALL 17.7,
#         CARRY 10.6, SHOOT 3.3
# All three census-clean (7-9 intents, top share <= 33.5%, no role-illegal act).
PERCY_MESSI_BIAS: Dict[str, float] = {
    "DRIBBLE": 0.20,
    "CARRY": 0.20,
    "PROGRESSIVE_PASS": 0.10,
    "THROUGH_BALL": 0.20,
    "SHOOT": -0.40,
}
PERCY_INTENT_BIAS = {fam: dict(PERCY_MESSI_BIAS) for fam in PERCY_FAMILIES}

# Corpus / fixed teacher / output (v9 39-match corpus, fixed teacher).
PERCY_BRAIN_PATH = "brains/percy_v9.json"
PERCY_REPORT_PATH = "brains_v9/_percy_v9_report.json"
PERCY_SEQUENCES_PATH = "brains_trainer/corpus_v9_a.sequences.json"
PERCY_SURROGATE_PATH = "brains_v9/surrogate_pos_v9_situational.json"


# ═════════════════════════════════════════════════════════════════════════════════
# TRAINING
# ═════════════════════════════════════════════════════════════════════════════════

def _percy_split(
    all_seqs: List[Any],
    seed: int = 123,
    holdout: float = 0.2,
) -> Tuple[List[Any], List[Any]]:
    """Split each family's sequences 80/20 by sequence, then combine."""
    train: List[Any] = []
    eval_: List[Any] = []
    for fam in PERCY_FAMILIES:
        fam_seqs = [s for s in all_seqs if s.position == fam]
        if not fam_seqs:
            raise ValueError(f"No {fam} sequences in the v9 corpus.")
        tr, ev = split_sequences(fam_seqs, seed=seed, holdout=holdout)
        train.extend(tr)
        eval_.extend(ev)
    return train, eval_


def train_percy(
    epochs: int = 180,
    learning_rate: float = 0.01,
    seed: int = 123,
    verbose: bool = True,
    brain_path: str = PERCY_BRAIN_PATH,
    report_path: Optional[str] = PERCY_REPORT_PATH,
    eval_holdout: float = 0.2,
) -> Dict[str, Any]:
    """Train Percy's 57-d WING+AM+ST situational brain on the v9 corpus.

    Uses the 39-match corpus (`brains_trainer/corpus_v9_a.sequences.json`)
    and the fixed v9 teacher (`brains_v9/surrogate_pos_v9_situational.json`),
    per-family canonical positions (WING→LW, AM→CAM, ST→ST), the Messi
    identity bias and 180 epochs at seed 123.  Returns the training report.
    """
    sur = load_any_surrogate(PERCY_SURROGATE_PATH)
    all_seqs = load_sequences(PERCY_SEQUENCES_PATH)
    train_seqs, eval_seqs = _percy_split(all_seqs, seed=seed,
                                         holdout=eval_holdout)

    if verbose:
        print(f"Training Percy: {len(train_seqs)} train / {len(eval_seqs)} "
              f"held-out sequences across {PERCY_FAMILIES} "
              f"({len(all_seqs)} total corpus sequences)")
        for fam in PERCY_FAMILIES:
            n_tr = sum(1 for s in train_seqs if s.position == fam)
            n_ev = sum(1 for s in eval_seqs if s.position == fam)
            print(f"  {fam}: {n_tr} train / {n_ev} held-out")

    brain, report = distill_identity(
        sur,
        train_seqs,
        intent_bias=PERCY_INTENT_BIAS,
        vocab_extras=PERCY_VOCAB_EXTRAS,
        eval_sequences=eval_seqs,
        epochs=epochs,
        learning_rate=learning_rate,
        seed=seed,
        verbose=verbose,
        input_size=PERCY_INPUT_SIZE,
        hidden_size=PERCY_HIDDEN,
    )
    report["position"] = PERCY_ROLE_FAMILY
    report["corpus"] = os.path.basename(PERCY_SEQUENCES_PATH)
    report["surrogate"] = os.path.basename(PERCY_SURROGATE_PATH)

    brain.meta = {
        "arch_version": 3,
        "sensor_schema": "v6_situational",
        "training_method": "bptt_situational_percy",
        "role_family": PERCY_ROLE_FAMILY,
        "hidden_size": PERCY_HIDDEN,
        "input_size": PERCY_INPUT_SIZE,
    }

    if brain_path:
        os.makedirs(os.path.dirname(brain_path) or ".", exist_ok=True)
        brain.save(brain_path)
    if report_path:
        os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)

    if verbose:
        if brain_path:
            print(f"Percy brain saved to {brain_path}")
        print(f"  Params: {sum(arr.size for arr in brain.w.values())}"
              f"  loss {report['loss_last']:.4f}"
              f"  agree {report['agreement']:.3f}")
        for fam, stats in report["eval"].items():
            top = sorted(stats["mix"].items(), key=lambda kv: -kv[1])[:4]
            print(f"  held-out {fam} ({stats['position']}): "
                  f"agree {stats['agreement']:.3f}  "
                  + ", ".join(f"{k} {v:.1%}" for k, v in top))
            if stats["census_flags"]:
                print(f"      CENSUS: {'; '.join(stats['census_flags'])}")
            else:
                print("      CENSUS: clean")
    return report


# ═════════════════════════════════════════════════════════════════════════════════
# MIND — never forgets, supreme confidence, widened vision
# ══════════════════════════════════════════════════════════════════════════════════

def build_percy_mind(view_radius: float = 45.0) -> Any:
    """Percy's PlayerMind: never forgets, supreme confidence, widened vision."""
    from cognition.mind import PlayerMind
    mind = PlayerMind(
        view_radius=view_radius,
        max_teammates=4,
        max_opponents=4,
    )
    # Never forget: decay = 1.0 (no decay), forget threshold = 0
    mind.memory.DECAY_PER_SECOND = 1.0
    mind.memory.FORGET_BELOW = 0.0
    mind.engaged = True
    # Supreme confidence
    mind.experience.bias["confidence"] = 1.5
    mind.experience.bias["risk_in_box"] = 1.0
    mind.experience.bias["tackle_aggression"] = 1.0
    return mind


# ═════════════════════════════════════════════════════════════════════════════════
# WIRING
# ══════════════════════════════════════════════════════════════════════════════════

def wire_percy(
    player: Optional[Any] = None,
    train_if_missing: bool = False,
) -> None:
    """Register Percy's brain + mind by exact player name.

    Inserts Percy's brain + mind into the registries so that
    `NeuralDecisionBrain.decide` and `_maybe_cognition` serve him
    before any position auto-load kicks in.

    Call once before kickoff (e.g., in `run_match.py` after soul attachment,
    or in `auto_run_match.py` before the match loop).
    """
    from cognition.mind import register_mind, get_mind, clear_minds
    from brain_integration import clear_registry, register_brain

    # Clear any existing Percy entries (idempotent)
    from brain_integration import _brain_registry
    from cognition.mind import _minds
    for name in (PERCY_NAME, PERCY_ALIAS):
        _brain_registry.pop(name, None)
        _minds.pop(name, None)

    # Build/load brain
    if not os.path.exists(PERCY_BRAIN_PATH):
        if train_if_missing:
            train_percy()
        else:
            raise FileNotFoundError(
                f"{PERCY_BRAIN_PATH} not found. Run train_percy() first.")

    brain = SituationalBrain.load(PERCY_BRAIN_PATH)
    register_brain(PERCY_NAME, brain)
    register_brain(PERCY_ALIAS, brain)

    # Build/attach mind
    mind = build_percy_mind()
    register_mind(PERCY_NAME, mind)
    register_mind(PERCY_ALIAS, mind)

    # Attach to player object if provided
    if player is not None:
        player.dna = __import__('player_dna', fromlist=['PlayerDNA']).PlayerDNA(player.name, player.position)
        player.dna.mental.vision = 99
        player.dna.mental.composure = 99
        player.dna.mental.decisions = 99
        player.dna.mental.anticipation = 99
        from cognition.mind import get_mind
        player.mind = get_mind(PERCY_NAME)

    print(f"Percy wired: brain={type(brain).__name__}, mind=never-forget, "
          f"families={PERCY_ROLE_FAMILY}")


# ════════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ════════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=180)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--train", action="store_true", help="Train Percy's brain")
    p.add_argument("--wire", action="store_true", help="Wire Percy into registries")
    args = p.parse_args()

    if args.train:
        train_percy(epochs=args.epochs, learning_rate=args.lr, seed=args.seed)
    if args.wire:
        wire_percy(train_if_missing=True)
