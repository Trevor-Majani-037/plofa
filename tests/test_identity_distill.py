"""IDENTITY DISTILLATION — per-family targets, explicit bias, teacher override.

Pins the helper the special players use (Percy = WING+AM+ST Messi creator,
Zachery = WING Neymar dribbler):

  * one sequence's target comes from ITS OWN family's vocabulary and
    canonical position (WING -> LW, AM -> CAM, ST -> ST);
  * an identity bias is added AFTER the teacher's evidence-corrected values,
    so it can lift an intent the teacher marks unobserved without NaN or
    letting another intent win by default;
  * ``vocab_extras`` adds an intent to a family's vocabulary (WING +
    THROUGH_BALL for Percy) without mutating ``ROLE_INTENTS``;
  * ``teacher_positions`` overrides the teacher lookup position (legacy
    Zachery recipe queries ``WING``);
  * ``distill_identity`` trains a 57-d brain, reports per-family eval mixes
    and flags, and is deterministic at fixed seed.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_identity_distill.py -q
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from decision_brain import PlayerIntent  # noqa: E402
from role_features import ROLE_INTENTS  # noqa: E402
from situational_brain import (  # noqa: E402
    MEMORY_D, PLAN_D, ROLE_D, STATE_D, TOKEN_D, SituationalBrain,
)
from situational_distill import (  # noqa: E402
    Sequence, _teacher_values, _vocabulary, distill_identity,
    evaluate_identity, identity_targets,
)


class StubSurrogate:
    """A table that prefers one intent per position, in raw units."""

    def __init__(self, wants):
        self.wants = wants

    def expected_success(self, sensors, intent, position):
        name = intent.value if hasattr(intent, "value") else str(intent)
        want = self.wants.get(position, self.wants.get("default", "SAFE_PASS"))
        return 1.0 if name == want else 0.0


def make_seq(position, n=3, seed=0):
    rng = np.random.default_rng(seed)
    return Sequence(
        tokens=rng.normal(0, 0.1, (n, 4, TOKEN_D)),
        token_mask=np.ones((n, 4)),
        state=rng.normal(0, 0.1, (n, STATE_D)),
        role=np.zeros((n, ROLE_D)),
        memory=np.zeros((n, MEMORY_D)),
        plan=np.zeros((n, PLAN_D)),
        intent=np.zeros(n, dtype=np.int64),
        phase=np.zeros(n, dtype=np.int64),
        position=position,
        player="P",
        team="T",
    )


LABELS = [p.value for p in PlayerIntent]


class TestIdentityTargets:

    def test_each_sequence_is_targeted_from_its_own_family(self):
        sur = StubSurrogate({"LW": "CARRY", "CAM": "PROGRESSIVE_PASS",
                             "ST": "SHOOT"})
        seqs = [make_seq("WING"), make_seq("AM"), make_seq("ST")]
        identity_targets(sur, seqs)
        for seq, want in zip(seqs, ("CARRY", "PROGRESSIVE_PASS", "SHOOT")):
            got = {LABELS[int(i)] for i in seq.intent}
            assert got == {want}, (seq.position, got)

    def test_bias_is_added_after_teacher_values(self):
        sur = StubSurrogate({"default": "SAFE_PASS"})
        seq = make_seq("WING")
        identity_targets(sur, [seq], intent_bias={"WING": {"DRIBBLE": 5.0}})
        assert {LABELS[int(i)] for i in seq.intent} == {"DRIBBLE"}

    def test_bias_keys_map_to_role_families(self):
        sur = StubSurrogate({"default": "SAFE_PASS"})
        seqs = [make_seq("WING"), make_seq("AM")]
        identity_targets(sur, seqs, intent_bias={"WING": {"CARRY": 5.0},
                                                 "AM": {"SHOOT": 5.0}})
        assert {LABELS[int(i)] for i in seqs[0].intent} == {"CARRY"}
        assert {LABELS[int(i)] for i in seqs[1].intent} == {"SHOOT"}

    def test_vocab_extras_adds_through_ball_to_wing_only(self):
        before = set(ROLE_INTENTS["WING"])
        assert "THROUGH_BALL" not in before
        sur = StubSurrogate({"default": "SAFE_PASS"})
        seq = make_seq("WING")
        identity_targets(sur, [seq], intent_bias={"WING": {"THROUGH_BALL": 5.0}},
                         vocab_extras={"WING": ("THROUGH_BALL",)})
        assert {LABELS[int(i)] for i in seq.intent} == {"THROUGH_BALL"}
        assert set(ROLE_INTENTS["WING"]) == before, "ROLE_INTENTS mutated"

    def test_teacher_positions_override_lookup_position(self):
        sur = StubSurrogate({"WING": "CROSS", "LW": "SAFE_PASS"})
        seq = make_seq("WING")
        identity_targets(sur, [seq])
        assert {LABELS[int(i)] for i in seq.intent} == {"SAFE_PASS"}
        identity_targets(sur, [seq], teacher_positions={"WING": "WING"})
        assert {LABELS[int(i)] for i in seq.intent} == {"CROSS"}

    def test_evidence_rule_anchors_unobserved_before_bias(self):
        # With a ladder surrogate, unobserved intents are anchored at the
        # mean of the observed values (not at 0.0), and the identity bias is
        # added AFTER that anchor, so a modest lift lets an unobserved
        # intent compete rather than win by a default zero.
        class Ladder:
            bucket_keys = staticmethod(lambda row: "B0")

            def expected_success(self, sensors, intent, position):
                name = intent.value if hasattr(intent, "value") else str(intent)
                return {"SAFE_PASS": 0.6, "CROSS": 0.2}.get(name, 0.0)

            def _pooled_value(self, keys, ik, pos):
                return {"SAFE_PASS": 0.6, "CROSS": 0.2}.get(ik)

        sur = Ladder()
        vocab = _vocabulary("LW")
        vals = _teacher_values(sur, np.zeros(STATE_D), "LW", vocab)
        names = [i.value for i in vocab]
        assert abs(vals[names.index("DRIBBLE")] - 0.4) < 1e-9
        # small bias: anchor 0.4 + 0.1 = 0.5 < SAFE_PASS 0.6 -> observe wins
        seq = make_seq("WING")
        identity_targets(sur, [seq], intent_bias={"WING": {"DRIBBLE": 0.1}})
        assert {LABELS[int(i)] for i in seq.intent} == {"SAFE_PASS"}
        # larger bias: anchor 0.4 + 0.3 = 0.7 > SAFE_PASS 0.6 -> identity wins
        identity_targets(sur, [seq], intent_bias={"WING": {"DRIBBLE": 0.3}})
        assert {LABELS[int(i)] for i in seq.intent} == {"DRIBBLE"}

    def test_teacher_values_unchanged_without_bias(self):
        sur = StubSurrogate({"LW": "CARRY"})
        vocab = _vocabulary("LW")
        row = np.zeros(STATE_D)
        vals = _teacher_values(sur, row, "LW", vocab)
        assert vocab[int(vals.argmax())].value == "CARRY"

    def test_identity_targets_does_not_mutate_corpus_vocab(self):
        sur = StubSurrogate({"default": "SAFE_PASS"})
        seq = make_seq("WING")
        vocab0 = list(_vocabulary("LW"))
        identity_targets(sur, [seq],
                         vocab_extras={"WING": ("THROUGH_BALL",)})
        assert list(_vocabulary("LW")) == vocab0


class TestIdentityTrain:

    def test_multi_family_train_reports_per_family_eval(self):
        sur = StubSurrogate({"LW": "CARRY", "CAM": "PROGRESSIVE_PASS",
                             "ST": "SHOOT"})
        train = [make_seq("WING", seed=1), make_seq("AM", seed=2),
                 make_seq("ST", seed=3)]
        ev = [make_seq("WING", seed=4), make_seq("AM", seed=5),
              make_seq("ST", seed=6)]
        brain, report = distill_identity(sur, train, eval_sequences=ev,
                                         epochs=2, seed=123,
                                         input_size=57, hidden_size=32)
        assert brain.w_q.shape[0] == 57
        assert set(report["eval"]) == {"WING", "AM", "ST"}
        assert report["eval"]["AM"]["position"] == "CAM"
        assert report["eval"]["WING"]["position"] == "LW"
        assert report["eval"]["ST"]["position"] == "ST"
        for fam in ("WING", "AM", "ST"):
            assert "mix" in report["eval"][fam]
            assert "census_flags" in report["eval"][fam]

    def test_identity_training_is_deterministic(self):
        sur = StubSurrogate({"default": "CARRY"})
        tr = [make_seq("WING", seed=1)]
        ev = [make_seq("WING", seed=2)]
        b1, r1 = distill_identity(sur, [make_seq("WING", seed=1)],
                                  eval_sequences=[make_seq("WING", seed=2)],
                                  epochs=2, seed=7)
        b2, r2 = distill_identity(sur, [make_seq("WING", seed=1)],
                                  eval_sequences=[make_seq("WING", seed=2)],
                                  epochs=2, seed=7)
        assert r1["loss_last"] == r2["loss_last"]
        for k in b1.w:
            assert np.allclose(b1.w[k], b2.w[k])

    def test_evaluate_identity_handles_am_without_exploding(self):
        sur = StubSurrogate({"default": "SAFE_PASS"})
        brain, _ = distill_identity(sur, [make_seq("AM", seed=1)], epochs=1)
        out = evaluate_identity(brain, [make_seq("AM", seed=2)])
        assert "AM" in out
        assert out["AM"]["steps"] == 3


if __name__ == "__main__":
    import unittest
    unittest.main()
