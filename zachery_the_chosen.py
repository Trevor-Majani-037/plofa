"""zachery_the_chosen.py — Build, train and wire Zachery Worth as the NEYMAR.

Zachery Worth (LW, PLOFA) is the Neymar-equivalent: a dribbler-first,
creator-second, scorer-third winger whose brain is trained to prefer
DRIBBLE and CARRY in 1v1 situations, create chances through take-ons and
crosses, and be unpredictable (tempered sampling, not pure argmax) — all
while preserving the engine's physics-resolved dribble success rate.

Neymar research summary (2026-10-24):
  - ~2.4-3.6 successful dribbles per 90 (career)
  - ~4.07 dribble attempts per 90 (recent)
  - ~47-60% dribble success rate
  - 8.29 shot-creating actions per 90 (world class)
  - ~2.5-4.5 key passes per 90
  - ~22 progressive carries per 90, avg ~13m
  - Decision making: spontaneous/reactive, not deliberative
  - Futsal background: tight spaces, disguise intentions, slow-to-fast bursts
  - Unpredictable but not random — pattern recognition from repetition
  - Identity: dribbler first, creator second, scorer third

Architecture (v6 57-d lift of the old Neymar recipe):
  - SituationalBrain (attention + GRU + memory + plan head)
  - WING role family: the full 19-feature v6 role block (marker_dist,
    one_v_one, inside_channel, overlap_option, cross_zone,
    cross_target_open, box_arrival, cover_behind, pass_lane_open,
    escape_lane_left/right, plus the velocity-dependent defender-prediction
    slots — note those 8 slots read ``pe.states`` which the perception proxy
    does not expose, so they are zero in the collected corpus AND in live
    perception; see docs/AGENTS.md)
  - Input: 24 shared + 19 WING role + 8 memory + 6 plan = 57-d
  - Hidden: 32 (fixed by SituationalBrain.forward_sequence)

Teacher and identity:
  - Teacher: the LEGACY surrogate ``brains/surrogate.json`` (the same
    teacher the original 2026-10-24 Neymar brain used), queried at the
    family position ``WING`` exactly as the old ``distill_situational``
    call did.
  - Corpus: the 39-match v9 corpus (``brains_trainer/corpus_v9_a.sequences.json``)
    WING sequences (LW + RW), 19-d role vectors, 80/20 by-sequence split.
  - Identity bias on the legacy raw teacher values (raw units are ~0.01,
    so the bias is in thousandths): DRIBBLE +0.004, CROSS +0.004,
    PROGRESSIVE_PASS +0.002, SHOOT -0.004.  Measured teacher argmax mix on
    the 1,360 WING steps: DRIBBLE 31.3, CARRY 19.7, CROSS 16.9, SHOOT 11.2,
    SAFE 11.1, RECYCLE 5.1, PROGRESSIVE 3.5, SWITCH 0.7, PROTECT 0.6
    (9 intents, top 31.3%, census-clean).
  - Trained by 180-epoch BPTT / Adam at seed 123 (CLI-overridable).

Dribble success stays PHYSICS-resolved (the brain chooses intent, the
engine resolves the outcome). The brain's "unpredictability" comes from
temperature-based sampling (not argmax) — the user's "not all the times"
constraint is met by the existing _decision_temperature() seam.

Wire it once before kickoff with `wire_zachery()`. NeuralDecisionBrain.decide
looks the brain up by exact player *name* in `_brain_registry` before
auto-loading any position file.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

import numpy as np

from situational_brain import SituationalBrain
from brain_integration import register_brain, get_brain
from cognition.mind import PlayerMind, register_mind, get_mind
from role_features import ROLE_FAMILY
from critic_surrogate import load_any_surrogate
from situational_distill import (distill_identity, load_sequences,
                                 split_sequences)


# ════════════════════════════════════════════════════════════════════════════════
# ZACHERY CONSTANTS
# ════════════════════════════════════════════════════════════════════════════════

ZACHERY_NAME = "Zachery Worth"   # real roster name
ZACHERY_ALIAS = "Zachery"         # scratch-runner alias
ZACHERY_POSITION = "LW"

# Zachery's role family → WING → v6_situational input width
# 24 shared + 19 WING role + 8 memory + 6 plan = 57 (the 51-d v9 file implied
# role width 13 and is refused by SituationalBrain.load).
ZACHERY_ROLE_FAMILY = "WING"
ZACHERY_INPUT_SIZE = 24 + 19 + 8 + 6  # shared + role + memory + plan = 57

# Zachery's architecture: 57 → 32 → 32 → (10 intent + 4 plan).  Hidden 32 is
# fixed by the engine (forward_sequence reshapes h to HIDDEN_D=32).  The
# Neymar-ness comes from the WING role block, the legacy Neymar teacher +
# identity bias, the never-forgetting mind and temperature-based sampling.
ZACHERY_HIDDEN = 32

# Legacy teacher + 39-match v9 corpus + report/output paths.
ZACHERY_BRAIN_PATH = "brains/zachery_v9.json"
ZACHERY_REPORT_PATH = "brains_v9/_zachery_v9_report.json"
ZACHERY_SURROGATE_PATH = "brains/surrogate.json"
ZACHERY_SEQUENCES_PATH = "brains_trainer/corpus_v9_a.sequences.json"

# The old recipe queried the legacy surrogate at family position "WING".
ZACHERY_TEACHER_POSITIONS = {"WING": "WING"}

# Neymar identity bias, in LEGACY RAW teacher-value units (~0.01 scale; the
# legacy family table is not divided by a position scale).  Chosen on the
# 1,360 WING steps of the 39-match corpus: DRIBBLE first (31.3%), CARRY
# second (19.7%), CROSS the creator outlet (16.9%), SHOOT kept as a real
# threat (11.2%), all 9 WING intents represented and top share 31.3% (< 40%).
ZACHERY_NEYMAR_BIAS: Dict[str, float] = {
    "DRIBBLE": 0.0040,
    "CROSS": 0.0040,
    "PROGRESSIVE_PASS": 0.0020,
    "SHOOT": -0.0040,
}
ZACHERY_INTENT_BIAS = {"WING": dict(ZACHERY_NEYMAR_BIAS)}


# ═════════════════════════════════════════════════════════════════════════════════
# TRAINING
# ═════════════════════════════════════════════════════════════════════════════════

def train_zachery(
    epochs: int = 180,
    learning_rate: float = 0.01,
    seed: int = 123,
    verbose: bool = True,
    brain_path: str = ZACHERY_BRAIN_PATH,
    report_path: Optional[str] = ZACHERY_REPORT_PATH,
    eval_holdout: float = 0.2,
) -> Dict[str, Any]:
    """Train Zachery's 57-d WING situational brain (legacy Neymar teacher).

    Uses the legacy surrogate ``brains/surrogate.json`` at family position
    ``WING`` (the old recipe) on the WING sequences of the 39-match v9
    corpus with the Neymar identity bias.  180 epochs, seed 123 by default.
    Returns the training report.
    """
    sur = load_any_surrogate(ZACHERY_SURROGATE_PATH)
    all_seqs = load_sequences(ZACHERY_SEQUENCES_PATH)
    wing_seqs = [s for s in all_seqs if s.position == ZACHERY_ROLE_FAMILY]
    if not wing_seqs:
        raise ValueError("No WING sequences found in the corpus.")

    train_seqs, eval_seqs = split_sequences(wing_seqs, seed=seed,
                                            holdout=eval_holdout)
    if verbose:
        print(f"Training Zachery: {len(all_seqs)} total sequences, "
              f"{len(wing_seqs)} WING sequences "
              f"({len(train_seqs)} train / {len(eval_seqs)} held-out)")

    brain, report = distill_identity(
        sur,
        train_seqs,
        intent_bias=ZACHERY_INTENT_BIAS,
        teacher_positions=ZACHERY_TEACHER_POSITIONS,
        eval_sequences=eval_seqs,
        epochs=epochs,
        learning_rate=learning_rate,
        seed=seed,
        verbose=verbose,
        input_size=ZACHERY_INPUT_SIZE,
        hidden_size=ZACHERY_HIDDEN,
    )
    report["position"] = ZACHERY_ROLE_FAMILY
    report["corpus"] = os.path.basename(ZACHERY_SEQUENCES_PATH)
    report["surrogate"] = os.path.basename(ZACHERY_SURROGATE_PATH)

    brain.meta = {
        "arch_version": 3,
        "sensor_schema": "v6_situational",
        "training_method": "bptt_situational_zachery",
        "role_family": ZACHERY_ROLE_FAMILY,
        "hidden_size": ZACHERY_HIDDEN,
        "input_size": ZACHERY_INPUT_SIZE,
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
            print(f"Zachery brain saved to {brain_path}")
        print(f"  Params: {sum(arr.size for arr in brain.w.values())}"
              f"  loss {report['loss_last']:.4f}"
              f"  agree {report['agreement']:.3f}")
        for fam, stats in report["eval"].items():
            top = sorted(stats["mix"].items(), key=lambda kv: -kv[1])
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

def build_zachery_mind(view_radius: float = 45.0) -> Any:
    """Zachery's PlayerMind: never forgets, supreme confidence, widened vision.

    Tuned for the Neymar identity: dribbler first, creator second, scorer
    third.  Supreme confidence (composure 99) means he backs himself in 1v1
    situations; high vision means he sees the full pitch for creation.
    """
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
    # Supreme confidence — backs himself in 1v1s
    mind.experience.bias["confidence"] = 1.5
    mind.experience.bias["risk_in_box"] = 1.0
    mind.experience.bias["tackle_aggression"] = 1.0
    return mind


# ═════════════════════════════════════════════════════════════════════════════════
# WIRING
# ═════════════════════════════════════════════════════════════════════════════════

def wire_zachery(
    player: Optional[Any] = None,
    train_if_missing: bool = False,
) -> None:
    """Register Zachery's brain + mind by exact player name.

    Inserts Zachery's brain + mind into the registries so that
    `NeuralDecisionBrain.decide` and `_maybe_cognition` serve him
    before any position auto-load kicks in.

    Call once before kickoff (e.g., in `run_match.py` after soul attachment,
    or in `auto_run_match.py` before the match loop).
    """
    from cognition.mind import register_mind, get_mind
    from brain_integration import register_brain

    # Clear any existing Zachery entries (idempotent)
    from brain_integration import _brain_registry
    from cognition.mind import _minds
    for name in (ZACHERY_NAME, ZACHERY_ALIAS):
        _brain_registry.pop(name, None)
        _minds.pop(name, None)

    # Build/load brain
    if not os.path.exists(ZACHERY_BRAIN_PATH):
        if train_if_missing:
            train_zachery()
        else:
            raise FileNotFoundError(
                f"{ZACHERY_BRAIN_PATH} not found. Run train_zachery() first."
            )

    brain = SituationalBrain.load(ZACHERY_BRAIN_PATH)
    register_brain(ZACHERY_NAME, brain)
    register_brain(ZACHERY_ALIAS, brain)

    # Build/attach mind
    mind = build_zachery_mind()
    register_mind(ZACHERY_NAME, mind)
    register_mind(ZACHERY_ALIAS, mind)

    # Attach to player object if provided
    if player is not None:
        player.dna.mental.vision = 99
        player.dna.mental.composure = 99
        player.dna.mental.decisions = 99
        player.dna.mental.anticipation = 99
        from cognition.mind import get_mind
        player.mind = get_mind(ZACHERY_NAME)

    print(f"Zachery wired: brain={type(brain).__name__}, mind=never-forget, "
          f"identity=dribbler-first/creator-second/scorer-third")


# ════════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ════════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=180)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--train", action="store_true", help="Train Zachery's brain")
    p.add_argument("--wire", action="store_true", help="Wire Zachery into registries")
    args = p.parse_args()

    if args.train:
        train_zachery(epochs=args.epochs, learning_rate=args.lr, seed=args.seed)
    if args.wire:
        wire_zachery(train_if_missing=True)
