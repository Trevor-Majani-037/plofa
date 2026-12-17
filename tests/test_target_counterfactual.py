"""PLOFA 26/27 — THE TARGET COUNTERFACTUAL (2026-12-14)

`PossessionChain._target_counterfactual` records what the on-ball policy
wanted, in the matrix's own units, on every ordinary pass. It exists so the
deference question ("is the player's own receiver any good?") becomes a
distribution instead of the 1178-vs-1 ownership count in
`tests/test_policy_deference.py`.

Rung 1 of `docs/HUMAN_LAYER_PLAN_2026-12-14.md`. That document's whole argument
rests on this datum, so the properties below are what makes it trustworthy:

    P1  it draws NO random number and mutates nothing — a recording that can
        change the football is not a recording
    P2  rank is competition ranking over the matrix's own scores
    P3  "never scored" (None) is kept distinct from "scored at zero" (0.0),
        because collapsing them would report the policy as maximally bad in
        exactly the case where the matrix had no opinion
    P4  it never raises: garbage in, partial dict or None out
    P5  it returns None when there is no policy target, so the pass event is
        unchanged rather than carrying an empty shell

Run with:  .venv\\Scripts\\python.exe -m pytest tests/test_target_counterfactual.py -q
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

from event_chain import PossessionChain


def _player(name):
    return SimpleNamespace(name=name)


def _matrix(scores=None, value=0.0, target=None, reason="matrix"):
    return SimpleNamespace(
        scores=dict(scores or {}), value=value,
        target=_player(target) if target else None, reason=reason,
    )


def _decision(target=None, intent="PROGRESSIVE_PASS"):
    return SimpleNamespace(
        target=_player(target) if target else None,
        intent=SimpleNamespace(value=intent),
    )


def _call(policy_target=None, scores=None, value=0.0, matrix_target=None,
          chosen=None, authority="matrix", seen=(), matrix=None,
          decision=None, intent="PROGRESSIVE_PASS"):
    return PossessionChain._target_counterfactual(
        _player(chosen) if chosen else None,
        authority,
        matrix if matrix is not None else _matrix(scores, value, matrix_target),
        decision if decision is not None else _decision(policy_target, intent),
        [_player(n) for n in seen],
    )


# ── P1: recording only ────────────────────────────────────────────────────
def test_it_draws_no_random_number_and_leaves_the_stream_untouched():
    random.seed(4242)
    before = random.getstate()
    for _ in range(20):
        _call("A", {"A": 4.0, "B": 5.0}, 5.0, "B", chosen="B", seen=("A", "B"))
    assert random.getstate() == before, "the counterfactual consumed RNG state"


def test_it_does_not_mutate_its_inputs():
    scores = {"A": 4.0, "B": 5.0}
    matrix = _matrix(scores, 5.0, "B")
    decision = _decision("A")
    seen = [_player("A"), _player("B")]
    snapshot = (dict(scores), matrix.value, decision.target.name,
                [p.name for p in seen])
    PossessionChain._target_counterfactual(
        _player("B"), "matrix", matrix, decision, seen)
    assert (dict(scores), matrix.value, decision.target.name,
            [p.name for p in seen]) == snapshot


# ── P2: rank is competition ranking ───────────────────────────────────────
def test_rank_is_one_for_the_matrix_best():
    cf = _call("A", {"A": 9.0, "B": 4.0, "C": 2.0}, 9.0, "A",
               chosen="A", seen=("A", "B", "C"))
    assert cf["policy_target_rank"] == 1
    assert cf["policy_gap_frac"] == pytest.approx(0.0)


def test_rank_counts_only_strictly_better_candidates():
    cf = _call("B", {"A": 9.0, "B": 6.0, "C": 2.0}, 9.0, "A",
               chosen="A", seen=("A", "B", "C"))
    assert cf["policy_target_rank"] == 2
    assert cf["scored_candidates"] == 3
    assert cf["policy_gap_frac"] == pytest.approx((9.0 - 6.0) / 9.0, abs=1e-4)


def test_ties_share_a_rank():
    cf = _call("C", {"A": 5.0, "B": 3.0, "C": 3.0, "D": 1.0}, 5.0, "A",
               chosen="A", seen=("A", "B", "C", "D"))
    assert cf["policy_target_rank"] == 2


# ── P3: None is not 0.0 ───────────────────────────────────────────────────
def test_an_unscored_policy_target_has_no_rank_and_no_score():
    cf = _call("Z", {"A": 9.0, "B": 4.0}, 9.0, "A", chosen="A", seen=("A", "Z"))
    assert cf["policy_target_score"] is None
    assert cf["policy_target_rank"] is None
    assert cf["policy_gap_frac"] is None
    assert cf["policy_target_seen"] is True


def test_a_target_scored_at_zero_keeps_its_zero():
    cf = _call("Z", {"A": 9.0, "Z": 0.0}, 9.0, "A", chosen="A", seen=("A", "Z"))
    assert cf["policy_target_score"] == 0.0
    assert cf["policy_target_rank"] == 2
    assert cf["policy_gap_frac"] == pytest.approx(1.0)


def test_a_silent_matrix_does_not_divide_by_zero():
    cf = _call("A", {"A": 0.0, "B": 0.0}, 0.0, "B", chosen="B", seen=("A", "B"))
    assert cf["policy_target_rank"] == 1
    assert cf["policy_gap_frac"] is None


# ── P4: never raises ──────────────────────────────────────────────────────
@pytest.mark.parametrize("kwargs", [
    {"matrix": None},
    {"decision": None},
    {"matrix": SimpleNamespace()},
    {"matrix": SimpleNamespace(scores=None, value=None, target=None)},
    {"matrix": _matrix({"A": "not-a-number"}, 1.0, "A"), "policy_target": "A"},
])
def test_garbage_in_yields_a_partial_dict_or_none(kwargs):
    out = _call(**kwargs)
    assert out is None or isinstance(out, dict)


# ── P5: no policy target records the ABSENCE, not nothing ─────────────────
def test_no_policy_target_is_recorded_as_an_absence():
    cf = _call(None, {"A": 1.0}, 1.0, "A", chosen="A", seen=("A",))
    assert cf is not None, "absence was dropped instead of recorded"
    assert cf["policy_target"] is None
    assert cf["policy_target_rank"] is None
    assert cf["policy_target_score"] is None
    assert cf["policy_target_seen"] is None
    assert cf["policy_agrees"] is False
    assert cf["policy_no_target"] == "no_candidate"


def test_a_non_pass_intent_says_so():
    cf = _call(None, {"A": 1.0}, 1.0, "A", chosen="A", intent="SHOOT")
    assert cf["policy_no_target"] == "intent_not_a_pass"
    assert cf["policy_intent"] == "SHOOT"


def test_no_active_decision_records_nothing():
    assert PossessionChain._target_counterfactual(
        _player("A"), "matrix", _matrix({"A": 1.0}, 1.0, "A"), None, [],
    ) is None


# ── agreement, and the fields the export relies on ────────────────────────
def test_policy_agrees_is_true_when_the_player_got_his_man():
    cf = _call("A", {"A": 9.0}, 9.0, "A", chosen="A", authority="policy",
               seen=("A",))
    assert cf["policy_agrees"] is True
    assert cf["authority"] == "policy"


def test_policy_agrees_is_false_when_the_structure_overruled_him():
    cf = _call("A", {"A": 9.0, "B": 8.0}, 8.0, "B", chosen="B", seen=("A", "B"))
    assert cf["policy_agrees"] is False
    assert cf["matrix_target"] == "B"
    assert cf["chosen"] == "B"
    assert cf["policy_target"] == "A"


def test_seen_is_false_when_the_pick_was_outside_his_vision():
    cf = _call("A", {"A": 9.0}, 9.0, "A", chosen="B", seen=("B",))
    assert cf["policy_target_seen"] is False
