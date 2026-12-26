"""danso_the_chosen.py - Build, train and wire Danso Potwemi as THE CREATOR.

Danso Potwemi (CAM, Natrican, CREATIVE_ORACLE soul) is this world's
De Bruyne / Bruno: the 10 whose whole craft is finding a team-mate.  The
identity is not a stat buff - it is a decision policy trained on the AM
sequences of the v9 corpus with a creator's bias, so the man threads,
progresses and switches instead of doing what the shared CAM brain does
(SHOOT on 47 % of its steps).

WHY THIS EXISTS
---------------
The stored 26/27 feeds say creation is low everywhere, and lowest among the
men it should belong to: over the season so far (stored match JSONs, the
per-player Opta lines) the best CAM has 31 chances created, and the median
CAM about 9.  Danso, a CREATIVE_ORACLE soul, has 12 in 21 appearances (xa
0.48) - a creator soul playing with a striker's policy.  Measured on
the v9 corpus held-out steps:

    AM teacher @CAM : SHOOT 37.6 %, PROGRESSIVE 19.4, SWITCH 16.5,
                      RECYCLE 14.9, PROTECT 8.4, SAFE 2.2, CARRY 1.1
    shared CAM brain: SHOOT 47.3 %, PROGRESSIVE 19.9, SWITCH 16.1,
                      RECYCLE 9.7, PROTECT 6.9, SAFE 0.2

THROUGH_BALL is 0 % in both, even though it is in the AM vocabulary.  The
through-ball branch is the one place the brain owns the outcome
(``event_chain`` step 5: a sampled THROUGH_BALL attempts whenever a lane
exists, ``attempt = 1.0 if tb_opportunity > 0``).  It is also the honest
lesson of this identity: the branch sits AFTER the generic pass branch, so
in a match the sampled intent is normally consumed as an ordinary pass
before it can act (measured: 16 THROUGH intents, 0 through balls, mean lane
opportunity 0.76 whenever the section did run).  The brain-level identity is
still the right first step - the shared CAM brain never even samples the
verb - but creation will not move until the ordering does.

WHAT A "REAL CAM" IS, IN THE CORPUS'S OWN TERMS
----------------------------------------------
The creator identity is a mixture, not one trick: receive between the lines,
scan, play the progressive ball, thread the one in behind, switch when the
far side is open, carry when the lane closes, and shoot only when the
geometry is real.  That maps onto the AM intents as:

    PROGRESSIVE_PASS, THROUGH_BALL, SWITCH, CARRY     lifted
    SHOOT, RECYCLE, PROTECT_POSSESSION                damped

The bias is applied to the teacher's evidence-corrected value vector before
the argmax (``situational_distill.identity_targets``), exactly as the Messi
(Percy) and Neymar (Zachery) identities were.  The teacher is the fixed v9
situational surrogate, queried at the canonical CAM position, so the
identity is a refinement of the same football the shared brains learned,
not a different sport.  Measured held-out mix of the shipped brain (180
epochs, seed 123, agreement 0.683): PROGRESSIVE 55.7 %, THROUGH_BALL
24.0 %, SHOOT 13.1 %, CARRY 4.4 %, SWITCH 1.6 % - 81 % of his steps are a
pass that finds a team-mate, and the through ball, 0 % in the shared CAM
brain, is his second choice.

THE MIND - "SCANS A HELL MORE"
-----------------------------
A creator's mind is built to keep what it saw: memory decay disabled
(``DECAY_PER_SECOND = 1.0``, ``FORGET_BELOW = 0.0``), a wider view radius
and more attention slots than a default mind, and firm confidence.  The
temperament biases only act when the temperament seam is armed
(``PLOFA_TEMPER=1``); the memory configuration is live because the memory
block is a real input to the situational brain.

WHAT THIS DOES *NOT* DO
----------------------
* It does not touch the soul or the DNA.  Danso's CREATIVE_ORACLE ceilings
  were already applied when his character sheet was built (``player_dna``
  receives ``soul_assignments`` from ``auto_run_match``); re-lifting
  attributes here would double-dip.  The pillars are the owner's fact about
  the player, not a training parameter.
* It does not train every CAM.  One brain, registered by exact player name
  - the same contract as ``percy_the_chosen`` and ``zachery_the_chosen``.
  Every other CAM keeps the shared ``brains/CAM.json``.
* Dribble/pass success stays physics-resolved.  The brain selects intent;
  the engine resolves the outcome.

Usage::

    from danso_the_chosen import wire_danso, train_danso

    train_danso(epochs=180, learning_rate=0.01, seed=123)

    # before kickoff, after the minds are hydrated:
    wire_danso(player=danso_player, train_if_missing=False)
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

from situational_brain import SituationalBrain
from brain_integration import register_brain
from cognition.mind import PlayerMind, register_mind, get_mind
from critic_surrogate import load_any_surrogate
from situational_distill import (distill_identity, load_sequences,
                                 split_sequences)


# ════════════════════════════════════════════════════════════════════════════════
# DANSO CONSTANTS
# ════════════════════════════════════════════════════════════════════════════════

DANSO_NAME = "Danso Potwemi"     # real roster name (auto_run_match SOUL_PLAYERS key)
DANSO_ALIAS = "Danso"            # scratch-runner alias
DANSO_POSITION = "CAM"

# The creator's home is the 10.  AM-only was chosen on measurement, not
# taste: training AM+CM into one brain let the CM corpus (2,298 steps, whose
# v9 teacher is 51 % PROGRESSIVE) swamp the small AM set (932 steps) - at
# half bias the held-out AM mix collapsed to PROGRESSIVE 82 % / SHOOT 18 %
# with AM agreement 0.536, while AM-only kept 5 intents at agreement 0.699.
# The CAM still sees deep states in his own AM sequences; the role block,
# not the training set, is what tells him where he stands.
DANSO_FAMILIES = ("AM",)
DANSO_FAMILY_POSITIONS = {
    "AM": ("CAM",),
}

# v6_situational: 24 shared + 19 role + 8 memory + 6 plan = 57.
DANSO_INPUT_SIZE = 24 + 19 + 8 + 6
DANSO_HIDDEN = 32   # fixed by SituationalBrain.forward_sequence (HIDDEN_D)

DANSO_BRAIN_PATH = "brains/danso_v9.json"
DANSO_REPORT_PATH = "brains_v9/_danso_v9_report.json"
DANSO_SEQUENCES_PATH = "brains_trainer/corpus_v9_a.sequences.json"
DANSO_SURROGATE_PATH = "brains_v9/surrogate_pos_v9_situational.json"

# Creator identity bias, in v9 teacher-value units (the same units Percy's
# Messi bias uses).  THROUGH_BALL is the headline: the teacher gives it no
# evidence at CAM, so without a lift it is never sampled and the shared CAM
# brain never shows it.  SHOOT is damped but not erased - KDB and Bruno are
# real shooters; the point is that shooting stops being the default.
# RECYCLE/PROTECT are damped only lightly: keeping the ball is part of a
# creator's game.
DANSO_CREATOR_BIAS: Dict[str, float] = {
    "THROUGH_BALL": 0.20,
    "PROGRESSIVE_PASS": 0.15,
    "CARRY": 0.12,
    "SWITCH": 0.08,
    "SHOOT": -0.30,
    "RECYCLE": -0.08,
    "PROTECT_POSSESSION": -0.05,
}
DANSO_INTENT_BIAS: Dict[str, Dict[str, float]] = {
    fam: dict(DANSO_CREATOR_BIAS) for fam in DANSO_FAMILIES
}


# ═════════════════════════════════════════════════════════════════════════════════
# TRAINING
# ═════════════════════════════════════════════════════════════════════════════════

def _danso_split(
    all_seqs: List[Any],
    seed: int = 123,
    holdout: float = 0.2,
) -> Tuple[List[Any], List[Any]]:
    """Split each creator family's sequences 80/20 by sequence, then combine."""
    train: List[Any] = []
    eval_: List[Any] = []
    for fam in DANSO_FAMILIES:
        fam_seqs = [s for s in all_seqs if s.position == fam]
        if not fam_seqs:
            raise ValueError(f"No {fam} sequences in the v9 corpus.")
        tr, ev = split_sequences(fam_seqs, seed=seed, holdout=holdout)
        train.extend(tr)
        eval_.extend(ev)
    return train, eval_


def train_danso(
    epochs: int = 180,
    learning_rate: float = 0.01,
    seed: int = 123,
    verbose: bool = True,
    brain_path: str = DANSO_BRAIN_PATH,
    report_path: Optional[str] = DANSO_REPORT_PATH,
    eval_holdout: float = 0.2,
) -> Dict[str, Any]:
    """Train Danso's 57-d AM creator brain on the v9 corpus.

    Fixed v9 teacher at the canonical CAM position, the creator identity
    bias, 180 epochs at seed 123.  Returns the training report.
    """
    sur = load_any_surrogate(DANSO_SURROGATE_PATH)
    all_seqs = load_sequences(DANSO_SEQUENCES_PATH)
    train_seqs, eval_seqs = _danso_split(all_seqs, seed=seed,
                                         holdout=eval_holdout)

    if verbose:
        print(f"Training Danso: {len(train_seqs)} train / {len(eval_seqs)} "
              f"held-out sequences across {DANSO_FAMILIES} "
              f"({len(all_seqs)} total corpus sequences)")
        for fam in DANSO_FAMILIES:
            n_tr = sum(1 for s in train_seqs if s.position == fam)
            n_ev = sum(1 for s in eval_seqs if s.position == fam)
            print(f"  {fam}: {n_tr} train / {n_ev} held-out")

    brain, report = distill_identity(
        sur,
        train_seqs,
        intent_bias=DANSO_INTENT_BIAS,
        eval_sequences=eval_seqs,
        epochs=epochs,
        learning_rate=learning_rate,
        seed=seed,
        verbose=verbose,
        input_size=DANSO_INPUT_SIZE,
        hidden_size=DANSO_HIDDEN,
    )
    report["position"] = "+".join(DANSO_FAMILIES)
    report["corpus"] = os.path.basename(DANSO_SEQUENCES_PATH)
    report["surrogate"] = os.path.basename(DANSO_SURROGATE_PATH)
    report["identity"] = "creator (KDB/Bruno)"

    brain.meta = {
        "arch_version": 3,
        "sensor_schema": "v6_situational",
        "training_method": "bptt_situational_creator",
        "role_family": "+".join(DANSO_FAMILIES),
        "hidden_size": DANSO_HIDDEN,
        "input_size": DANSO_INPUT_SIZE,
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
            print(f"Danso brain saved to {brain_path}")
        print(f"  Params: {sum(arr.size for arr in brain.w.values())}"
              f"  loss {report['loss_last']:.4f}"
              f"  agree {report['agreement']:.3f}")
        for fam, stats in report["eval"].items():
            top = sorted(stats["mix"].items(), key=lambda kv: -kv[1])[:5]
            print(f"  held-out {fam} ({stats['position']}): "
                  f"agree {stats['agreement']:.3f}  "
                  + ", ".join(f"{k} {v:.1%}" for k, v in top))
            if stats["census_flags"]:
                print(f"      CENSUS: {'; '.join(stats['census_flags'])}")
            else:
                print("      CENSUS: clean")
    return report


# ═════════════════════════════════════════════════════════════════════════════════
# MIND - keeps what it saw, scans wider, backs itself
# ═════════════════════════════════════════════════════════════════════════════════

def build_danso_mind(view_radius: float = 45.0) -> Any:
    """Danso's PlayerMind: never forgets, wider scan, firm confidence.

    The creator's art is finding the man nobody else saw, which needs the
    memory of where men were two passes ago and the attention slots to hold
    them.  ``risk_in_box`` sits below 1.0 so the high-risk intents (through
    ball, switch, dribble) are not damped when the temperament seam is armed.
    """
    mind = PlayerMind(
        view_radius=view_radius,
        max_teammates=6,
        max_opponents=5,
    )
    # Never forget: decay = 1.0 (no decay), forget threshold = 0
    mind.memory.DECAY_PER_SECOND = 1.0
    mind.memory.FORGET_BELOW = 0.0
    mind.engaged = True
    # Firm, not reckless: confident enough to play the killer pass.
    mind.experience.bias["confidence"] = 1.35
    mind.experience.bias["risk_in_box"] = 0.85
    mind.experience.bias["tackle_aggression"] = 0.9
    return mind


# ═════════════════════════════════════════════════════════════════════════════════
# WIRING
# ═════════════════════════════════════════════════════════════════════════════════

def wire_danso(
    player: Optional[Any] = None,
    train_if_missing: bool = False,
) -> None:
    """Register Danso's creator brain + mind by exact player name.

    Inserts them into the registries so that ``NeuralDecisionBrain.decide``
    and ``_maybe_cognition`` serve him before any position auto-load kicks
    in.  Call once before kickoff, AFTER the cognition minds are hydrated
    (``auto_run_match`` does it in the same place as Percy and Zachery).

    DNA is deliberately untouched: the soul's ceilings were applied when the
    character sheet was built, and the pillars are the owner's fact about the
    player, not a training parameter.
    """
    from brain_integration import _brain_registry
    from cognition.mind import _minds

    for name in (DANSO_NAME, DANSO_ALIAS):
        _brain_registry.pop(name, None)
        _minds.pop(name, None)

    if not os.path.exists(DANSO_BRAIN_PATH):
        if train_if_missing:
            train_danso()
        else:
            raise FileNotFoundError(
                f"{DANSO_BRAIN_PATH} not found. Run train_danso() first.")

    brain = SituationalBrain.load(DANSO_BRAIN_PATH)
    register_brain(DANSO_NAME, brain)
    register_brain(DANSO_ALIAS, brain)

    mind = build_danso_mind()
    register_mind(DANSO_NAME, mind)
    register_mind(DANSO_ALIAS, mind)

    if player is not None:
        player.mind = get_mind(DANSO_NAME)

    print(f"Danso wired: brain={type(brain).__name__}, mind=never-forget, "
          f"identity=creator (KDB/Bruno), families={'+'.join(DANSO_FAMILIES)}")


# ════════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ════════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=180)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--train", action="store_true", help="Train Danso's brain")
    p.add_argument("--wire", action="store_true", help="Wire Danso into registries")
    args = p.parse_args()

    if args.train:
        train_danso(epochs=args.epochs, learning_rate=args.lr, seed=args.seed)
    if args.wire:
        wire_danso(train_if_missing=True)
