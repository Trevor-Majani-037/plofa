"""Tests for the per-player continuous-learning habit layer (player_learning)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import player_learning as pl
from player_learning import (
    INTENT_COUNT,
    PHI_DIM,
    PlayerLearner,
    context_features,
    intent_labels,
    learning_rate_for,
    register_learner,
    clear_learners,
    get_learner,
    save_learners,
    load_learners,
)


def _dna(age=24, decisions=60.0, anticipation=60.0, concentration=60.0):
    return SimpleNamespace(
        age=age,
        mental=SimpleNamespace(
            decisions=decisions, anticipation=anticipation,
            concentration=concentration,
        ),
    )


def _player(name="LW1", team="Probe FC", age=24, decisions=60.0):
    return SimpleNamespace(
        name=name, team_name=team,
        dna=_dna(age=age, decisions=decisions),
    )


def _event(player="LW1", team="Probe FC", minute=10, intent="SAFE_PASS",
           event_type="PASS", shot_intent=False, x=60.0, y=34.0,
           end_x=70.0, end_y=34.0, outcome=True):
    md = {"active_brain": {"intent": intent}}
    if shot_intent:
        md["shot_intent"] = True
    return SimpleNamespace(
        player=player, team=team, minute=minute,
        event_type=SimpleNamespace(name=event_type),
        location_x=x, location_y=y, end_x=end_x, end_y=end_y,
        outcome=outcome, metadata=md,
    )


def _softmax(v):
    v = np.asarray(v, dtype=np.float64)
    e = np.exp(v - v.max())
    return e / e.sum()


@pytest.fixture(autouse=True)
def _clean():
    pl.clear_learners()
    pl.set_eta_override(None)
    pl.reset_pending()
    yield
    pl.clear_learners()
    pl.set_eta_override(None)
    pl.reset_pending()


# ── vocabulary / features / trait ────────────────────────────────────

def test_intent_labels_match_the_brain():
    from situational_brain import INTENT_LABELS
    assert list(intent_labels()) == list(INTENT_LABELS)
    assert len(intent_labels()) == INTENT_COUNT


def test_context_features_shape_and_padding():
    state = np.zeros(24)
    state[12] = 1.0  # is_final_third -> phi index 1
    phi = context_features(state)
    assert phi.shape == (PHI_DIM,)
    assert phi[0] == 1.0
    assert phi[1] == 1.0
    # short vector is zero-padded, never raises
    short = context_features([1.0, 2.0, 3.0])
    assert short.shape == (PHI_DIM,)
    assert np.all(np.isfinite(short))


def test_learning_rate_is_positive_and_young_learns_faster():
    young = learning_rate_for(_dna(age=18))
    old = learning_rate_for(_dna(age=34))
    assert young > old > 0.0
    assert learning_rate_for(_dna(age=50)) > 0.0
    # deterministic
    assert learning_rate_for(_dna(age=22)) == learning_rate_for(_dna(age=22))


def test_learning_rate_mental_attention_matters():
    sharp = learning_rate_for(_dna(decisions=85, anticipation=85, concentration=85))
    dull = learning_rate_for(_dna(decisions=35, anticipation=35, concentration=35))
    assert sharp > dull > 0.0


def test_zero_theta_zero_bias():
    learner = PlayerLearner()
    phi = context_features(np.ones(24))
    assert np.allclose(learner.bias(phi), 0.0)


# ── the update ───────────────────────────────────────────────────────

def test_positive_advantage_raises_chosen_intent():
    learner = PlayerLearner(eta=0.1, decay=1.0)
    phi = context_features(np.ones(24))
    probs = np.full(INTENT_COUNT, 0.1)
    learner.update(phi, 3, probs, reward=0.5)
    bias = learner.bias(phi)
    assert bias[3] > 0.0
    assert all(bias[j] < 0.0 for j in range(INTENT_COUNT) if j != 3)


def test_negative_advantage_lowers_chosen_intent():
    learner = PlayerLearner(eta=0.1, decay=1.0)
    phi = context_features(np.ones(24))
    probs = np.full(INTENT_COUNT, 0.1)
    learner.update(phi, 7, probs, reward=-0.5)
    bias = learner.bias(phi)
    assert bias[7] < 0.0
    assert bias[0] > 0.0


def test_eta_zero_does_not_learn():
    learner = PlayerLearner(eta=0.0)
    phi = context_features(np.ones(24))
    for _ in range(50):
        learner.update(phi, 0, np.full(INTENT_COUNT, 0.1), reward=1.0)
    assert np.allclose(learner.theta, 0.0)


def test_trust_region_bounds_theta():
    learner = PlayerLearner(eta=0.5, max_norm=1.5, decay=1.0)
    phi = context_features(np.ones(24))
    for i in range(2000):
        learner.update(phi, i % INTENT_COUNT, np.full(INTENT_COUNT, 0.1),
                       reward=1.0)
    assert np.linalg.norm(learner.theta) <= 1.5 + 1e-9


def test_forgetting_shrinks_an_unreinforced_habit():
    learner = PlayerLearner(eta=0.1, decay=0.9)
    phi = context_features(np.ones(24))
    learner.update(phi, 2, np.full(INTENT_COUNT, 0.1), reward=1.0)
    norm_after = np.linalg.norm(learner.theta)
    # zero advantage (reward == baseline) -> no gradient, only decay
    for _ in range(5):
        learner.update(phi, 2, np.full(INTENT_COUNT, 0.1),
                       reward=learner.baseline)
    assert np.linalg.norm(learner.theta) < norm_after


def test_invalid_inputs_do_not_poison_theta():
    learner = PlayerLearner(eta=0.1)
    phi = context_features(np.ones(24))
    learner.update(phi, 0, np.full(INTENT_COUNT, 0.1), reward=1.0)
    before = learner.theta.copy()
    n_before = learner.n
    assert learner.update(phi, 0, np.full(INTENT_COUNT, 0.1), reward=float("nan")) == 0.0
    assert learner.update(phi, 99, np.full(INTENT_COUNT, 0.1), reward=1.0) == 0.0
    assert learner.update(phi, 0, np.full(3, 0.3), reward=1.0) == 0.0
    assert learner.update([1.0, 2.0], 0, np.full(INTENT_COUNT, 0.1), reward=1.0) == 0.0
    assert np.array_equal(learner.theta, before)
    assert learner.n == n_before


def test_faster_learner_learns_faster():
    """A higher eta adapts quicker in a fixed contextual bandit."""
    phi = context_features(np.ones(24))
    rng = np.random.default_rng(0)

    def run(eta: float, steps: int = 300) -> float:
        learner = PlayerLearner(eta=eta, decay=1.0)
        for _ in range(steps):
            p = _softmax(learner.bias(phi))
            a = int(rng.choice(INTENT_COUNT, p=p))
            reward = 1.0 if a == 0 else -0.5
            learner.update(phi, a, p, reward)
        return float(_softmax(learner.bias(phi))[0])

    fast = run(0.15)
    slow = run(0.015)
    none = run(0.0)
    assert fast > slow > none
    assert none == pytest.approx(0.1, abs=1e-9)


def test_update_is_deterministic():
    phi = context_features(np.linspace(0, 1, 24))
    p = np.full(INTENT_COUNT, 0.1)
    a = PlayerLearner(eta=0.05)
    b = PlayerLearner(eta=0.05)
    for i in range(20):
        a.update(phi, i % 10, p, 0.3 if i % 2 else -0.1)
        b.update(phi, i % 10, p, 0.3 if i % 2 else -0.1)
    assert np.array_equal(a.theta, b.theta)
    assert a.baseline == b.baseline


# ── the seam: stage + observe_event ──────────────────────────────────

def test_disarmed_layer_is_a_noop(monkeypatch):
    monkeypatch.delenv("PLOFA_PLAYER_LEARNING", raising=False)
    player = _player()
    assert pl.armed() is False
    assert pl.stage(player, np.ones(24), 1, np.full(INTENT_COUNT, 0.1),
                    10.0, True, 0) is None
    assert pl.observe_event(_event()) is False
    assert pl.learners() == {}


def test_stage_and_observe_event_updates_the_learner(monkeypatch):
    monkeypatch.setenv("PLOFA_PLAYER_LEARNING", "1")
    player = _player()
    state = np.zeros(24)
    state[12] = 1.0
    probs = np.full(INTENT_COUNT, 0.1)
    pend = pl.stage(player, state, 1, probs, minute=10.0,
                    attacks_right=True, score_diff=0)
    assert pend is not None
    learner = get_learner(player)
    assert learner.n == 0
    # a non-matching event is ignored and the pending survives
    assert pl.observe_event(_event(intent="SHOOT")) is False
    assert learner.n == 0
    # the matching action event updates and consumes the pending
    assert pl.observe_event(_event(intent="SAFE_PASS")) is True
    assert learner.n == 1
    assert np.any(learner.theta != 0.0)
    # the same event again is not learned twice
    assert pl.observe_event(_event(intent="SAFE_PASS")) is False
    assert learner.n == 1


def test_wrong_minute_does_not_match(monkeypatch):
    monkeypatch.setenv("PLOFA_PLAYER_LEARNING", "1")
    player = _player()
    pl.stage(player, np.ones(24), 1, np.full(INTENT_COUNT, 0.1), 10.0, True, 0)
    assert pl.observe_event(_event(minute=40)) is False
    assert get_learner(player).n == 0


def test_shot_marker_does_not_consume_pending(monkeypatch):
    monkeypatch.setenv("PLOFA_PLAYER_LEARNING", "1")
    player = _player()
    labels = intent_labels()
    shoot_idx = labels.index("SHOOT")
    pl.stage(player, np.ones(24), shoot_idx, np.full(INTENT_COUNT, 0.1),
             10.0, True, 0)
    marker = _event(intent="SHOOT", event_type="CARRY", shot_intent=True,
                    x=80.0, end_x=80.0, y=30.0, end_y=30.0)
    assert pl.observe_event(marker) is False
    shot = _event(intent="SHOOT", event_type="SHOT_ON_TARGET",
                  x=80.0, end_x=None, y=30.0, end_y=None)
    shot.xg = 0.25
    assert pl.observe_event(shot) is True
    assert get_learner(player).n == 1


def test_stale_pending_expires(monkeypatch):
    monkeypatch.setenv("PLOFA_PLAYER_LEARNING", "1")
    player = _player()
    pl.stage(player, np.ones(24), 1, np.full(INTENT_COUNT, 0.1), 10.0, True, 0)
    for _ in range(pl.PENDING_TTL_EVENTS + 5):
        pl.observe_event(SimpleNamespace(player="someone", team="X",
                                         minute=10, metadata={}))
    assert pl.observe_event(_event(intent="SAFE_PASS")) is False
    assert get_learner(player).n == 0


def test_reset_pending_drops_the_staged_decision(monkeypatch):
    monkeypatch.setenv("PLOFA_PLAYER_LEARNING", "1")
    player = _player()
    pl.stage(player, np.ones(24), 1, np.full(INTENT_COUNT, 0.1), 10.0, True, 0)
    pl.reset_pending()
    assert pl.observe_event(_event(intent="SAFE_PASS")) is False


# ── the decision seam arithmetic ─────────────────────────────────────

def test_apply_player_learning_is_identity_when_disarmed(monkeypatch):
    from situational_decision import _apply_player_learning
    monkeypatch.delenv("PLOFA_PLAYER_LEARNING", raising=False)
    player = _player()
    logits = np.arange(INTENT_COUNT, dtype=np.float64)
    out = _apply_player_learning(player, logits, np.ones(24))
    assert np.array_equal(out, logits)


def test_apply_player_learning_adds_the_bias_when_armed(monkeypatch):
    from situational_decision import _apply_player_learning
    monkeypatch.setenv("PLOFA_PLAYER_LEARNING", "1")
    player = _player()
    learner = get_learner(player)
    learner.theta[0, 0] = 0.5  # bias on the intercept row
    logits = np.zeros(INTENT_COUNT)
    out = _apply_player_learning(player, logits, np.ones(24))
    expected = learner.bias(context_features(np.ones(24)))
    assert np.allclose(out, expected)
    assert out[0] > out[1]


def test_armed_with_a_zero_adapter_returns_the_SAME_object(monkeypatch):
    """The identity pin: no copy, no dtype change, nothing to sample differently.

    An earlier seam returned ``np.asarray(logits, float64) + 0.0``.  The values
    were identical, the dtype was not, and a float32 match played with eta = 0
    diverged from the disarmed one at event 33 of 2284 — every A/B against the
    off arm was confounded by a sampling boundary, not by learning.
    """
    from situational_decision import _apply_player_learning
    monkeypatch.setenv("PLOFA_PLAYER_LEARNING", "1")
    player = _player()
    get_learner(player)                      # theta is all zeros at birth
    logits = np.arange(INTENT_COUNT, dtype=np.float32)
    out = _apply_player_learning(player, logits, np.ones(24))
    assert out is logits
    assert out.dtype == np.float32


def test_eta_scale_env_multiplies_the_trait_without_changing_it(monkeypatch):
    monkeypatch.delenv("PLOFA_LEARNING_ETA_SCALE", raising=False)
    one = pl.learning_rate_for(_player().dna)
    monkeypatch.setenv("PLOFA_LEARNING_ETA_SCALE", "0")
    assert pl.learning_rate_for(_player().dna) == 0.0
    monkeypatch.setenv("PLOFA_LEARNING_ETA_SCALE", "2")
    assert abs(pl.learning_rate_for(_player().dna) - 2.0 * one) < 1e-12
    monkeypatch.setenv("PLOFA_LEARNING_ETA_SCALE", "not-a-number")
    assert abs(pl.learning_rate_for(_player().dna) - one) < 1e-12


# ── persistence ──────────────────────────────────────────────────────

def test_learner_roundtrip_and_store(tmp_path, monkeypatch):
    monkeypatch.setenv("PLOFA_PLAYER_LEARNING", "1")
    player = _player(name="ST1", team="Probe FC")
    pl.stage(player, np.ones(24), 1, np.full(INTENT_COUNT, 0.1), 10.0, True, 0)
    pl.observe_event(_event(player="ST1", intent="SAFE_PASS"))
    learner = get_learner(player)
    assert learner.n == 1

    path = str(tmp_path / "learners.json")
    save_learners(path)
    pl.clear_learners()
    assert pl.learners() == {}
    assert load_learners(path) == 1
    again = get_learner(player)
    assert np.allclose(again.theta, learner.theta)
    assert again.n == learner.n
    assert again.eta == learner.eta


def test_eta_override_controls_new_learners():
    pl.set_eta_override(0.25)
    learner = get_learner(_player())
    assert learner.eta == 0.25
    pl.set_eta_override(None)


def test_advantage_scale_normalises_small_rewards():
    """Corpus-scale rewards (|r| ~ 0.01-0.02) still produce O(1) advantages."""
    phi = context_features(np.ones(24))
    p = np.full(INTENT_COUNT, 0.1)
    small = PlayerLearner(eta=0.05, decay=1.0)
    big = PlayerLearner(eta=0.05, decay=1.0)
    for _ in range(30):
        small.update(phi, 0, p, reward=0.02)   # corpus-scale reward
        big.update(phi, 0, p, reward=1.0)      # unit-scale reward
    # both saturate the advantage clip, so the learned bias agrees
    assert np.allclose(small.theta, big.theta)
    assert small.adv_scale < big.adv_scale


def test_two_staged_decisions_for_one_player_both_learn(monkeypatch):
    monkeypatch.setenv("PLOFA_PLAYER_LEARNING", "1")
    player = _player()
    probs = np.full(INTENT_COUNT, 0.1)
    pl.stage(player, np.ones(24), 1, probs, 10.0, True, 0)   # SAFE_PASS
    pl.stage(player, np.ones(24), 4, probs, 10.0, True, 0)   # CARRY
    learner = get_learner(player)
    assert pl.pending_count() == 2
    assert pl.observe_event(_event(intent="SAFE_PASS")) is True
    assert pl.observe_event(_event(intent="CARRY")) is True
    assert learner.n == 2
    assert pl.pending_count() == 0


# ── consolidation (the "sleep" analogue) ─────────────────────────────

def _feed(learner, n=40, reward=0.5, idx=0, prob=0.1):
    phi = context_features(np.ones(24))
    p = np.full(INTENT_COUNT, prob)
    for _ in range(n):
        learner.update(phi, idx, p, reward)
    return phi


def test_rehearsal_buffer_is_bounded():
    learner = PlayerLearner(eta=0.05, decay=1.0)
    _feed(learner, n=pl.RECENT_CAPACITY + 50)
    assert len(learner.recent) == pl.RECENT_CAPACITY


def test_consolidation_strengthens_the_days_signal_and_clears():
    """A decisive day is rehearsed; the buffer is then dropped."""
    learner = PlayerLearner(eta=0.01, decay=1.0)
    _feed(learner, n=12, reward=0.9)
    before = learner.theta.copy()
    count = learner.consolidate(passes=1, eta_scale=0.5, adv_min=0.5)
    assert count > 0
    assert learner.consolidated == count
    assert len(learner.recent) == 0
    # rehearsal pushes in the same direction as the day did (chosen intent up)
    delta = learner.theta - before
    assert delta[0].sum() > 0.0


def test_consolidation_skips_an_ordinary_day():
    """Advantage near the average taught nothing worth repeating."""
    learner = PlayerLearner(eta=0.05, decay=1.0)
    _feed(learner, n=30, reward=0.0)       # baseline-neutral touches
    before = learner.theta.copy()
    assert learner.consolidate() == 0
    assert np.array_equal(learner.theta, before)
    assert len(learner.recent) == 0


def test_consolidation_is_deterministic_and_quiet_when_empty():
    a = PlayerLearner(eta=0.05, decay=1.0)
    b = PlayerLearner(eta=0.05, decay=1.0)
    for learner in (a, b):
        _feed(learner, n=12, reward=0.8)
    a.consolidate()
    b.consolidate()
    assert np.array_equal(a.theta, b.theta)
    empty = PlayerLearner(eta=0.05)
    assert empty.consolidate() == 0


def test_rehearsal_pays_the_same_forgetting_as_a_live_decision():
    """A rehearsed night must not escape the forgetting a live night pays.

    ``consolidate`` used to apply decay ONCE PER PASS while ``update`` applies
    it per transition, so rehearsing 200 stored transitions cost one decay
    step instead of 200 — rehearsal was cheaper than experience rather than
    equivalent to it, and the consolidation probe measured exactly that
    loophole (224 half-rate rehearsals matched 224 full-rate live decisions on
    reward AND ||theta||).  The two paths now go through the same ``_apply``.
    """
    import copy

    live = PlayerLearner(eta=0.02, decay=0.99)
    _feed(live, n=8, reward=0.9)
    stored = copy.deepcopy(live.recent)

    rehearsed = copy.deepcopy(live)
    rehearsed.consolidate(passes=1, eta_scale=0.5, adv_min=0.0)

    replay = copy.deepcopy(live)
    replay.recent.clear()
    for phi, idx, q, adv in stored:
        replay._apply(float(adv), int(idx), q, phi, eta_scale=0.5)

    assert np.allclose(rehearsed.theta, replay.theta)
    # The old behaviour (one decay for the whole night) is distinguishable.
    one_decay = copy.deepcopy(live)
    one_decay.recent.clear()
    for phi, idx, q, adv in stored:
        one_decay._apply(float(adv), int(idx), q, phi, eta_scale=0.5)
    # Undo the per-transition decay and re-apply a single one: that is what
    # consolidate() used to do, and it must NOT match the shipped path.
    budget = copy.deepcopy(live)
    budget.recent.clear()
    for phi, idx, q, adv in stored:
        budget.theta += (budget.eta * 0.5) * float(adv) * budget.gain * np.outer(
            np.eye(budget.n_intents)[int(idx)] - q, phi)
    budget.theta *= budget.decay
    assert not np.allclose(rehearsed.theta, budget.theta)


def test_consolidate_all_covers_every_learner(monkeypatch):
    monkeypatch.setenv("PLOFA_PLAYER_LEARNING", "1")
    for name in ("LW1", "CB1"):
        learner = get_learner(_player(name=name))
        _feed(learner, n=20, reward=0.9)
    out = pl.consolidate_all()
    assert set(out) == {"LW1", "CB1"}
    assert all(v > 0 for v in out.values())


# ── the season store: persistence and transfer ───────────────────────

def test_export_import_roundtrip_preserves_the_habit(monkeypatch):
    monkeypatch.setenv("PLOFA_PLAYER_LEARNING", "1")
    player = _player()
    learner = get_learner(player)
    _feed(learner, n=15, reward=0.6)
    snapshot = pl.export_learners()
    assert set(snapshot) == {"LW1"}
    assert "theta" in snapshot["LW1"] and "eta" in snapshot["LW1"]

    pl.clear_learners()
    assert pl.import_learners(snapshot, merge=False) == 1
    again = get_learner(player)
    assert np.allclose(again.theta, learner.theta)
    assert again.n == learner.n
    assert np.allclose(again.phi_sum, learner.phi_sum)
    assert again.consolidated == learner.consolidated


def test_a_habit_travels_with_the_player_across_clubs(monkeypatch):
    """A transfer keeps the adapter: the man is learned, not the badge."""
    monkeypatch.setenv("PLOFA_PLAYER_LEARNING", "1")
    old = _player(name="LW1", team="Probe FC")
    learner = get_learner(old)
    _feed(learner, n=10, reward=0.7)
    theta = learner.theta.copy()

    moved = _player(name="LW1", team="Rival FC")
    same = get_learner(moved)
    assert same is learner                       # moved, not duplicated
    assert np.array_equal(same.theta, theta)
    assert pl.learners() == {("Rival FC", "LW1"): learner}
    assert pl.export_learners()["LW1"]["team"] == "Rival FC"


def test_import_replaces_a_previous_squad(monkeypatch):
    monkeypatch.setenv("PLOFA_PLAYER_LEARNING", "1")
    get_learner(_player(name="old", team="A"))
    pl.import_learners({"new": {"name": "new", "team": "B",
                                "eta": 0.02, "n": 3}}, merge=False)
    assert set(pl.learners()) == {("B", "new")}


def test_profile_reports_the_learned_preference(monkeypatch):
    monkeypatch.setenv("PLOFA_PLAYER_LEARNING", "1")
    player = _player()
    learner = get_learner(player)
    _feed(learner, n=25, reward=0.9, idx=1)      # SAFE_PASS reinforced
    prof = learner.profile()
    assert prof["n"] == 25
    assert prof["norm"] > 0.0
    assert prof["top"][0]["intent"] == "SAFE_PASS"
    assert prof["top"][0]["bias"] > 0.0


def test_a_career_accumulates_across_matches(monkeypatch):
    """Three 'matchdays' through the season-store boundary: the habit grows."""
    monkeypatch.setenv("PLOFA_PLAYER_LEARNING", "1")
    player = _player()
    probs = np.full(INTENT_COUNT, 0.1)
    store: dict = {}
    norms, counts = [], []
    for _ in range(3):
        pl.clear_learners()
        pl.import_learners(store, merge=False)          # kickoff
        learner = get_learner(player)
        for _ in range(5):                              # five touches
            pl.stage(player, np.ones(24), 1, probs, 10.0, True, 0)
            assert pl.observe_event(_event(intent="SAFE_PASS")) is True
        pl.consolidate_all()                            # the night
        store = pl.export_learners()                    # the season store
        norms.append(float(np.linalg.norm(learner.theta)))
        counts.append(learner.n)
    assert counts == [5, 10, 15]
    assert norms[0] < norms[1] <= norms[2]
    assert store["LW1"]["n"] == 15


def test_season_state_carries_the_learning_section(tmp_path, monkeypatch):
    from season_manager import SeasonState
    monkeypatch.setenv("PLOFA_PLAYER_LEARNING", "1")
    path = str(tmp_path / "season_state.json")
    state = SeasonState("2026-2027", path)
    learner = get_learner(_player())
    _feed(learner, n=8, reward=0.5)
    state.set_player_learners(pl.export_learners())
    state.save()

    again = SeasonState("2026-2027", path)
    row = again.get_player_learning("LW1")
    assert row is not None and "theta" in row
    pl.clear_learners()
    pl.import_learners(again.learning, merge=False)
    assert np.allclose(get_learner(_player()).theta, learner.theta)
