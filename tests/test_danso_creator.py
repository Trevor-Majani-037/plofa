"""The creator identity: legal intents, the right role, a live brain, a mind.

These pin the contract of ``danso_the_chosen``:
  * the identity bias only names intents the AM role can actually express
    (a bias on CROSS would be silently discarded by the vocabulary);
  * the module is one player, AM family, 57-d v6_situational;
  * the shipped brain file loads, declares its own training method and role,
    and really does prefer THROUGH_BALL on held-out AM states (the
    signature the shared CAM brain never shows);
  * wiring registers brain + mind under both names and leaves the DNA (the
    soul's character sheet) untouched;
  * the mind keeps its memories and scans wider than a default mind;
  * the through-ball step rule (PLOFA_CREATOR_THROUGH_V2) is off by default,
    defers the generic pass only when every term holds, and never calls a
    backward pass a through ball.
"""
import os

import numpy as np
import pytest

import danso_the_chosen as D
from role_features import ROLE_INTENTS
from situational_brain import HIDDEN_D, SituationalBrain


def test_bias_only_names_intents_the_am_role_can_express():
    legal = {str(i) for i in ROLE_INTENTS["AM"]}
    illegal = [k for k in D.DANSO_CREATOR_BIAS if k not in legal]
    assert illegal == [], f"bias on intents AM cannot express: {illegal}"


def test_the_identity_is_a_creator_not_a_shooter():
    assert D.DANSO_CREATOR_BIAS["SHOOT"] < 0.0
    assert D.DANSO_CREATOR_BIAS["THROUGH_BALL"] > 0.0
    assert D.DANSO_CREATOR_BIAS["PROGRESSIVE_PASS"] > 0.0


def test_one_player_am_family_57d():
    assert D.DANSO_FAMILIES == ("AM",)
    assert D.DANSO_FAMILY_POSITIONS["AM"] == ("CAM",)
    assert D.DANSO_INPUT_SIZE == 57
    assert D.DANSO_HIDDEN == HIDDEN_D == 32


def test_the_shipped_brain_loads_with_its_own_identity():
    assert os.path.exists(D.DANSO_BRAIN_PATH), (
        f"{D.DANSO_BRAIN_PATH} missing - run train_danso()")
    brain = SituationalBrain.load(D.DANSO_BRAIN_PATH)
    assert brain.meta["training_method"] == "bptt_situational_creator"
    assert brain.meta["sensor_schema"] == "v6_situational"
    assert brain.meta["role_family"] == "AM"
    assert brain.meta["input_size"] == 57


def test_the_brain_threads_on_held_out_am_states():
    """The signature: THROUGH_BALL is sampled, and shooting is not default.

    Reads the real held-out split of the v9 corpus, so it fails if the brain
    is retrained back into a striker's policy.  Bounds are deliberately loose
    (the report carries the exact numbers).
    """
    from situational_distill import load_sequences, split_sequences
    from decision_brain import PlayerIntent

    seqs = [s for s in load_sequences(D.DANSO_SEQUENCES_PATH)
            if s.position == "AM"]
    _train, ev = split_sequences(seqs, seed=123, holdout=0.2)
    brain = SituationalBrain.load(D.DANSO_BRAIN_PATH)
    labels = [p.value for p in PlayerIntent]
    counts = {}
    n = 0
    for seq in ev:
        logits, _pl, _h, _c = brain.forward_sequence(
            seq.tokens, seq.token_mask, seq.state, seq.role,
            seq.memory, seq.plan, np.zeros(HIDDEN_D))
        for idx in logits.argmax(axis=1):
            name = labels[int(idx)]
            counts[name] = counts.get(name, 0) + 1
            n += 1
    shares = {k: v / n for k, v in counts.items()}
    assert shares.get("THROUGH_BALL", 0.0) > 0.10, shares
    assert shares.get("SHOOT", 0.0) < 0.20, shares
    assert shares.get("PROGRESSIVE_PASS", 0.0) > 0.30, shares


def test_wiring_registers_both_names_and_leaves_dna_alone(monkeypatch):
    from brain_integration import _brain_registry
    from cognition.mind import _minds

    class _Dna:
        class mental:
            vision = 70
            composure = 70
            decisions = 70
            anticipation = 70

    class _Player:
        name = "Danso Potwemi"
        dna = _Dna()

    player = _Player()
    before = (player.dna.mental.vision, player.dna.mental.composure,
              player.dna.mental.decisions, player.dna.mental.anticipation)
    saved_brain = dict(_brain_registry)
    saved_minds = dict(_minds)
    try:
        D.wire_danso(player=player, train_if_missing=False)
        assert D.DANSO_NAME in _brain_registry
        assert D.DANSO_ALIAS in _brain_registry
        assert _minds.get(D.DANSO_NAME) is player.mind
        after = (player.dna.mental.vision, player.dna.mental.composure,
                 player.dna.mental.decisions, player.dna.mental.anticipation)
        assert before == after, "wiring must not re-lift the soul's DNA"
    finally:
        _brain_registry.clear()
        _brain_registry.update(saved_brain)
        _minds.clear()
        _minds.update(saved_minds)


def test_the_creator_mind_keeps_what_it_saw_and_scans_wider():
    from cognition.mind import PlayerMind
    default = PlayerMind()
    mind = D.build_danso_mind()
    assert mind.memory.DECAY_PER_SECOND == 1.0
    assert mind.memory.FORGET_BELOW == 0.0
    assert mind.senses.view_radius > default.senses.view_radius
    assert mind.senses.max_teammates > default.senses.max_teammates
    assert mind.engaged


# ── the through-ball step rule (PLOFA_CREATOR_THROUGH_V2) ──────────

def test_through_v2_is_off_by_default(monkeypatch):
    from event_chain import _creator_through_v2_on
    monkeypatch.delenv("PLOFA_CREATOR_THROUGH_V2", raising=False)
    assert not _creator_through_v2_on()
    monkeypatch.setenv("PLOFA_CREATOR_THROUGH_V2", "1")
    assert _creator_through_v2_on()


def test_through_v2_defers_only_when_every_term_holds():
    from event_chain import _through_v2_defers
    good = dict(flag_on=True, intent_is_through=True, tb_step_ok=True,
                tb_done=False, possession_lost=False, in_through_zone=True)
    assert _through_v2_defers(**good)
    for term in good:
        bad = dict(good)
        bad[term] = not good[term]
        assert not _through_v2_defers(**bad), term


def test_a_through_ball_receiver_must_be_ahead_of_the_ball():
    from event_chain import _through_target_ahead
    assert _through_target_ahead(60.0, 50.0, True)
    assert not _through_target_ahead(50.5, 50.0, True)
    assert not _through_target_ahead(45.0, 50.0, True)
    # mirror: attacking left, "ahead" is a SMALLER x
    assert _through_target_ahead(40.0, 50.0, False)
    assert not _through_target_ahead(49.5, 50.0, False)
    assert not _through_target_ahead(55.0, 50.0, False)
