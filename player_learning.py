"""Per-player continuous learning — the habit layer.

WHAT THIS IS
------------
The distilled ``SituationalBrain`` is what every player of a position family
CAN do: the system's football, shared and frozen.  What it cannot express is
that a player CHANGES — that after a season a winger stops forcing the early
cross, a striker who keeps missing across the keeper starts going near post,
a centre-back who has been pressed all year stops dwelling on the ball.

This module is that change: a small per-player preference model over the ten
intents, updated online from the same threat-return reward the training
pipeline uses (``threat_reward.threat_return``), and persisted with the
player's career.

    logits' = logits + gain * (theta @ phi(state))

``theta`` is ``(10, d)`` — one row per intent, one column per context
feature — and ``phi(state)`` is a compact vector of the situational state
(slots of the 24-d sensor vector: pressure, third, zone, scoreline, ...).

WHY A RESIDUAL ADAPTER AND NOT FINE-TUNING THE BRAIN
----------------------------------------------------
1. The brain is shared PER POSITION FAMILY.  Eleven players read one file.
   A per-player fine-tune means eleven copies of a recurrent net per match —
   expensive, and every copy drifts away from the distilled policy.
2. A small residual on top of the frozen brain is the textbook safe form of
   continual learning: what the system taught stays the floor, and the
   adapter only moves the preference on top of it (a trust region, below).
3. It is auditable: 10 x 13 numbers per player say exactly what he has
   learned, and they can be inspected, compared, and reset.

THE UPDATE — policy gradient on the softmax over intents
--------------------------------------------------------
    A     = clip(reward - baseline, -adv_clip, +adv_clip)
    grad  = (e_chosen - probs) outer phi
    theta += eta * A * gain * grad

Because the score is ``(e_a - p) outer phi``, it raises the chosen intent's
logit where the policy under-weighted it and lowers the others in proportion
to their probability — the standard score-function (REINFORCE) gradient for
a categorical policy, with a running baseline to cut variance.  ``reward``
is the threat return of the action event the decision caused.

WHAT KEEPS IT REALISTIC
-----------------------
* **Bounded** — every update is clipped, and ``||theta||`` is projected back
  into a trust region after each step.  A player can acquire a habit; he
  cannot unlearn football.
* **Forgetting** — ``theta *= decay`` on every update, so a habit that stops
  being reinforced fades instead of hardening forever.
* **Slow** — ``eta`` is small (order 0.01–0.05) and comes from the player's
  own trait, so learning is a curve over matches, not a step on one ball.
* **Anchored** — the shared brain is never touched; the adapter is a residual
  on top of the system.
* **Situational, not system-bound** — ``phi`` is the football situation
  (pressure, third, zone, scoreline), never the opponent's name or the
  formation.  What a player learns in one system is therefore available in
  the next one.

THE LEARNING-RATE TRAIT ("who learns faster")
---------------------------------------------
``learning_rate_for(dna)`` derives ``eta`` from the player's age and mental
attributes: younger players are more plastic (an age curve decaying from the
early twenties), and within an age the more attentive / decision-strong
player adapts faster.  It is deterministic from DNA — no RNG, no
regeneration — so the same player always has the same learning speed and
the trait is a stable, measurable individual difference.

TWO TIMESCALES INSIDE THE LAYER
-------------------------------
* **in-match** — every absorbed action event updates ``theta`` from the
  threat return of the choice that caused it;
* **between matches** — ``consolidate_all()`` rehearses the day's decisive
  decisions at half rate and drops the buffer (the "sleep" analogue), then
  ``export_learners()`` hands the snapshot to the season store, so the habit
  is on the pitch next matchday and survives a transfer (the registry moves a
  known name to its new club instead of duplicating him).

OFF BY DEFAULT
--------------
Everything here is gated on ``PLOFA_PLAYER_LEARNING`` (ON by default since
2026-12-19, ``=0`` disarms) at the decision
seam (``situational_decision``).  With the variable unset nothing in this
module runs and the decision path is byte-identical to the shipped one.
``PLOFA_LEARNING_TRACE=1`` records every staged decision for A/B probes.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


#: The ten intents, in the order the brain's output layer uses them.
#: Imported lazily to avoid any import cycle; this fallback must match
#: ``situational_brain.INTENT_LABELS`` exactly (there is a test for it).
_INTENT_LABELS_FALLBACK = (
    "PROGRESSIVE_PASS", "SAFE_PASS", "THROUGH_BALL", "SWITCH",
    "CARRY", "DRIBBLE", "CROSS", "SHOOT", "RECYCLE", "PROTECT_POSSESSION",
)

INTENT_COUNT = 10
STATE_D = 24

#: State slots (see ``brain_sensors``) the habit layer reads, plus a constant
#: intercept.  Chosen for meaning, not by fitting: these are the features a
#: player could plausibly form a habit around.
FEATURE_SLOTS: Tuple[int, ...] = (
    12,  # is_final_third
    13,  # is_own_half
    16,  # under_pressure
    4,   # nearest_defender_dist
    9,   # space_ahead
    10,  # is_in_crossing_zone
    11,  # is_near_goal
    15,  # central_lane
    8,   # best_forward_openness
    18,  # score_diff (player frame)
    19,  # minute_norm
    17,  # fatigue
)
PHI_DIM = len(FEATURE_SLOTS) + 1  # + intercept

#: Defaults.  eta is overwritten per player by ``learning_rate_for``.
#:
#: CALIBRATED FOR A CAREER, NOT FOR ONE MATCH (measured 2026-12-15).
#: ``tools/diag/_diag_learning_saturation.py`` runs the production learner
#: (decay ON) for 1200 decisions — a regular starter's on-ball touches over a
#: season — and reports when ||theta|| stops growing.  At the original
#: eta 0.03 / decay 0.999 the adapter reached 90 % of its final size by
#: **225 decisions** (match 4-7) and sat on the trust region (99 % of it),
#: i.e. the habit was a one-time rewrite and a "career" of learning was a
#: fiction.  The measured grid (1200 decisions, 3 seeds):
#:
#:     eta   decay   ||theta|| end   %ceiling   90% at   half-life
#:     0.03  0.999        1.982          99%        225    693 decisions
#:     0.02  0.995        1.434          72%        375    138
#:     0.01  0.998        1.574          79%        825    346
#:     0.01  0.995        0.809          40%        550    138
#:
#: 0.01 / 0.998 is the chosen point: learning is still visibly growing at
#: decision 825, the adapter keeps ~20 % of the trust region in reserve, and a
#: habit survives ~350 unreinforced decisions (8-10 matches) before fading.
#: The *shape* of the trait (age x mental) is unchanged; only its scale moved.
DEFAULT_BASE_ETA = 0.01
DEFAULT_GAIN = 1.0
DEFAULT_DECAY = 0.998
DEFAULT_MAX_NORM = 2.0
DEFAULT_ADV_CLIP = 1.0
DEFAULT_BASELINE_RATE = 0.02

#: The threat-return reward is SMALL in absolute terms (xT changes are
#: ~0.001-0.02, |reward| mean 0.008 in the v9 corpus) and its spread differs
#: by position (FitnessSurrogate.scales: GK 0.0097, RB 0.034).  The advantage
#: is therefore divided by a running scale of the player's own |advantage|,
#: exactly as the surrogate divides its reward by the position scale, so an
#: update is O(1) regardless of role.  Starts at the corpus-typical 0.02.
DEFAULT_ADV_SCALE = 0.02
ADV_SCALE_RATE = 0.05
ADV_SCALE_MIN = 0.005
ADV_SCALE_MAX = 0.5

#: A staged decision that never sees its action event is dropped after this
#: many observed events (a match is ~2-3k events; a decision's own action
#: event arrives within the same chain call).
PENDING_TTL_EVENTS = 200

#: Rehearsal buffer: the day's decisions, kept only until the between-match
#: consolidation pass.  Bounded so a long match cannot grow without limit.
RECENT_CAPACITY = 96

#: Consolidation (the "sleep" analogue).  Only the decisive moments of the
#: day are rehearsed — a touch whose credit was near the average taught
#: nothing worth repeating — and the rehearsal is at half the learning rate,
#: so a night strengthens the day's signal without inventing a second day.
CONSOLIDATE_ADV_MIN = 0.5
CONSOLIDATE_ETA_SCALE = 0.5
CONSOLIDATE_PASSES = 1

#: A player can decide more than once inside one chain call before the
#: chain's events are absorbed; each decision is queued and matched to its
#: own event by intent.  A short cap keeps a stuck queue bounded.
MAX_PENDING_PER_PLAYER = 8


def intent_labels() -> Tuple[str, ...]:
    """The intent vocabulary, taken from the brain when importable."""
    try:
        from situational_brain import INTENT_LABELS
        if len(INTENT_LABELS) == INTENT_COUNT:
            return tuple(INTENT_LABELS)
    except Exception:
        pass
    return _INTENT_LABELS_FALLBACK


def armed() -> bool:
    """The plasticity layer is ON by default since 2026-12-19.

    ``PLOFA_PLAYER_LEARNING=0`` disarms it and restores the byte-identical
    pre-learning decision path.
    """
    return os.environ.get("PLOFA_PLAYER_LEARNING", "1") != "0"


def context_features(state: Any) -> np.ndarray:
    """Compact context vector from the 24-d sensor state.

    Pure and total: a short vector is zero-padded, a long one truncated to
    the slots read.  Never raises on a bad shape — a learner must not be
    able to break a match.
    """
    s = np.asarray(state, dtype=np.float64).reshape(-1)
    if s.size < STATE_D:
        s = np.concatenate([s, np.zeros(STATE_D - s.size, dtype=np.float64)])
    out = np.empty(PHI_DIM, dtype=np.float64)
    out[0] = 1.0
    out[1:] = s[list(FEATURE_SLOTS)]
    return out


def learning_rate_for(dna: Any, base: float = DEFAULT_BASE_ETA) -> float:
    """The player's plasticity — the ``eta`` of his habit layer.

    Two stable, human-plausible inputs, both already on the DNA:

      * **age** — plasticity decays from the early twenties:
        1.0 at 21 and below, 0.5 at 33, floor 0.25 at 45+;
      * **attention to feedback** — the mean of ``decisions``,
        ``anticipation`` and ``concentration`` mapped to a 0.4..1.6
        multiplier around the population average of 60.

    Deterministic, no RNG.  A player always has the same learning speed.
    """
    try:
        age = float(getattr(dna, "age", 24) or 24)
    except (TypeError, ValueError):
        age = 24.0
    age_factor = max(0.25, 1.0 - max(0.0, age - 21.0) / 24.0)

    mental = getattr(dna, "mental", None)
    vals = []
    for attr in ("decisions", "anticipation", "concentration"):
        try:
            vals.append(float(getattr(mental, attr, 60.0) or 60.0))
        except (TypeError, ValueError):
            vals.append(60.0)
    coachability = (sum(vals) / len(vals)) / 100.0
    mental_factor = 0.4 + 1.2 * coachability

    return float(base) * age_factor * mental_factor * eta_scale()


#: Calibration knob: multiplies every player's eta without touching the trait's
#: SHAPE (age x attention).  ``PLOFA_LEARNING_ETA_SCALE=0`` makes the layer
#: byte-identical to off, which is the identity check every A/B needs; other
#: values run the eta grid against real matches.
def eta_scale() -> float:
    try:
        return float(os.environ.get("PLOFA_LEARNING_ETA_SCALE", "1.0"))
    except (TypeError, ValueError):
        return 1.0


class PlayerLearner:
    """One player's habit layer: ``theta`` (10 x d) + a running baseline."""

    def __init__(
        self,
        name: str = "",
        eta: float = DEFAULT_BASE_ETA,
        gain: float = DEFAULT_GAIN,
        decay: float = DEFAULT_DECAY,
        max_norm: float = DEFAULT_MAX_NORM,
        adv_clip: float = DEFAULT_ADV_CLIP,
        baseline_rate: float = DEFAULT_BASELINE_RATE,
        adv_scale: float = DEFAULT_ADV_SCALE,
        n_intents: int = INTENT_COUNT,
        phi_dim: int = PHI_DIM,
    ) -> None:
        self.name = str(name)
        self.eta = float(eta)
        self.gain = float(gain)
        self.decay = float(decay)
        self.max_norm = float(max_norm)
        self.adv_clip = float(adv_clip)
        self.baseline_rate = float(baseline_rate)
        self.adv_scale = float(adv_scale)
        self.n_intents = int(n_intents)
        self.phi_dim = int(phi_dim)
        self.theta = np.zeros((self.n_intents, self.phi_dim), dtype=np.float64)
        self.baseline = 0.0
        self.n = 0
        self.reward_sum = 0.0
        self.recent_reward = 0.0
        #: Running mean of the contexts this player has actually decided in.
        #: Used only for the readable profile ("in his typical situation he
        #: now prefers X"); the update itself never reads it.
        self.phi_sum = np.zeros(self.phi_dim, dtype=np.float64)
        #: The day's decisions, kept for the between-match consolidation.
        #: Entries are ``(phi, chosen_idx, probs, advantage)`` — the advantage
        #: as it was experienced, not recomputed against a later baseline.
        self.recent: List[Tuple[np.ndarray, int, np.ndarray, float]] = []
        self.consolidated = 0

    # ── the decision seam ────────────────────────────────────────────
    def bias(self, phi: Any) -> np.ndarray:
        """Logit-space preference for this context: shape (n_intents,)."""
        p = np.asarray(phi, dtype=np.float64).reshape(-1)
        if p.size != self.phi_dim:
            return np.zeros(self.n_intents, dtype=np.float64)
        return self.gain * (self.theta @ p)

    # ── the learning update ──────────────────────────────────────────
    def update(
        self,
        phi: Any,
        chosen_idx: int,
        probs: Any,
        reward: float,
    ) -> float:
        """One policy-gradient step; returns the advantage used (0 if skipped).

        Pure arithmetic: no RNG, no I/O.  Invalid input is ignored rather
        than allowed to poison ``theta``.
        """
        try:
            reward_f = float(reward)
        except (TypeError, ValueError):
            return 0.0
        if not np.isfinite(reward_f):
            return 0.0
        p = np.asarray(phi, dtype=np.float64).reshape(-1)
        if p.size != self.phi_dim or not np.all(np.isfinite(p)):
            return 0.0
        try:
            idx = int(chosen_idx)
        except (TypeError, ValueError):
            return 0.0
        if idx < 0 or idx >= self.n_intents:
            return 0.0
        q = np.asarray(probs, dtype=np.float64).reshape(-1)
        if q.size != self.n_intents or not np.all(np.isfinite(q)):
            return 0.0

        raw_adv = reward_f - self.baseline
        scale = float(np.clip(self.adv_scale, ADV_SCALE_MIN, ADV_SCALE_MAX))
        adv = float(np.clip(raw_adv / scale, -self.adv_clip, self.adv_clip))

        self._apply(adv, idx, q, p, eta_scale=1.0)

        # Keep the day's decisive moments for the between-match rehearsal.
        self.recent.append((p.copy(), idx, q.copy(), adv))
        if len(self.recent) > RECENT_CAPACITY:
            del self.recent[0]

        self.baseline += self.baseline_rate * raw_adv
        self.adv_scale += ADV_SCALE_RATE * (abs(raw_adv) - self.adv_scale)
        self.recent_reward += 0.05 * (reward_f - self.recent_reward)
        self.reward_sum += reward_f
        self.phi_sum += p
        self.n += 1
        return adv

    def _apply(
        self,
        adv: float,
        chosen_idx: int,
        probs: np.ndarray,
        phi: np.ndarray,
        eta_scale: float = 1.0,
    ) -> None:
        """The score-function step: push the chosen intent up where it was
        under-weighted, push the rest down in proportion to their mass.

        One shared implementation for the live update and the rehearsal, so
        the two can never drift apart.  ``adv`` is already clipped.
        """
        onehot = np.zeros(self.n_intents, dtype=np.float64)
        onehot[chosen_idx] = 1.0
        grad = np.outer(onehot - probs, phi)
        self.theta += (self.eta * float(eta_scale)) * adv * self.gain * grad
        self._decay_and_project()

    def _decay_and_project(self) -> None:
        # Forgetting, then the trust region (projection onto the ball).
        if self.decay != 1.0:
            self.theta *= self.decay
        norm = float(np.linalg.norm(self.theta))
        if norm > self.max_norm > 0.0:
            self.theta *= self.max_norm / norm

    # ── between matches: consolidation (the "sleep" analogue) ────────
    def consolidate(
        self,
        passes: int = CONSOLIDATE_PASSES,
        eta_scale: float = CONSOLIDATE_ETA_SCALE,
        adv_min: float = CONSOLIDATE_ADV_MIN,
    ) -> int:
        """Rehearse the day's decisive decisions; clears the buffer.

        A real night does not replay every second — it replays what mattered.
        Only transitions whose experienced advantage cleared ``adv_min`` are
        rehearsed, at ``eta_scale`` of the live rate, once per pass.  The
        buffer is then dropped: consolidation is a per-match event, not an
        accumulating memory.

        Returns the number of rehearsed transitions (0 for a quiet day).
        """
        if not self.recent:
            return 0
        selected = [t for t in self.recent if abs(float(t[3])) >= float(adv_min)]
        self.recent.clear()
        if not selected:
            return 0
        for _ in range(max(1, int(passes))):
            for phi, idx, q, adv in selected:
                # Same step as the live update, including its per-transition
                # forgetting and projection.  Charging decay once per pass
                # instead would let a rehearsed night escape the forgetting
                # that a live decision pays — rehearsal would then be cheaper
                # than experience rather than equivalent to it (measured: the
                # loophole made 224 half-rate rehearsals match 224 full-rate
                # live decisions on both reward AND ||theta||).
                self._apply(float(adv), int(idx), q, phi, eta_scale=eta_scale)
        self.consolidated += len(selected) * max(1, int(passes))
        return len(selected)

    # ── the readable record of what he has learned ───────────────────
    def profile(self, labels: Optional[Tuple[str, ...]] = None) -> Dict[str, Any]:
        """What this player now prefers, in his own typical situation.

        The profile is the habit's intercept view: ``theta @ phi_mean`` is the
        logit bias he carries on an average touch.  It is the number a scout
        (or the app) reads, and the number that must move for learning to be
        real rather than decorative.
        """
        labels = labels or intent_labels()
        n = max(1, self.n)
        phi = self.phi_sum / n
        bias = self.gain * (self.theta @ phi)
        order = np.argsort(-bias)
        top = [
            {"intent": labels[int(i)], "bias": float(bias[int(i)])}
            for i in order[:3]
        ]
        return {
            "n": self.n,
            "eta": self.eta,
            "norm": float(np.linalg.norm(self.theta)),
            "consolidated": self.consolidated,
            "top": top,
        }

    # ── persistence ──────────────────────────────────────────────────
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "eta": self.eta,
            "gain": self.gain,
            "decay": self.decay,
            "max_norm": self.max_norm,
            "adv_clip": self.adv_clip,
            "baseline_rate": self.baseline_rate,
            "adv_scale": self.adv_scale,
            "n_intents": self.n_intents,
            "phi_dim": self.phi_dim,
            "theta": self.theta.tolist(),
            "baseline": self.baseline,
            "n": self.n,
            "reward_sum": self.reward_sum,
            "recent_reward": self.recent_reward,
            "phi_sum": self.phi_sum.tolist(),
            "consolidated": self.consolidated,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PlayerLearner":
        theta = np.asarray(data.get("theta", []), dtype=np.float64)
        if theta.ndim != 2:
            theta = np.zeros((INTENT_COUNT, PHI_DIM), dtype=np.float64)
        learner = cls(
            name=str(data.get("name", "")),
            eta=float(data.get("eta", DEFAULT_BASE_ETA)),
            gain=float(data.get("gain", DEFAULT_GAIN)),
            decay=float(data.get("decay", DEFAULT_DECAY)),
            max_norm=float(data.get("max_norm", DEFAULT_MAX_NORM)),
            adv_clip=float(data.get("adv_clip", DEFAULT_ADV_CLIP)),
            baseline_rate=float(data.get("baseline_rate", DEFAULT_BASELINE_RATE)),
            adv_scale=float(data.get("adv_scale", DEFAULT_ADV_SCALE)),
            n_intents=int(data.get("n_intents", theta.shape[0] or INTENT_COUNT)),
            phi_dim=int(data.get("phi_dim", theta.shape[1] or PHI_DIM)),
        )
        if theta.shape == learner.theta.shape:
            learner.theta = theta.copy()
        learner.baseline = float(data.get("baseline", 0.0))
        learner.n = int(data.get("n", 0))
        learner.reward_sum = float(data.get("reward_sum", 0.0))
        learner.recent_reward = float(data.get("recent_reward", 0.0))
        phi_sum = np.asarray(data.get("phi_sum", []), dtype=np.float64).reshape(-1)
        if phi_sum.size == learner.phi_dim:
            learner.phi_sum = phi_sum.copy()
        learner.consolidated = int(data.get("consolidated", 0))
        return learner


# ─────────────────────────────────────────────────────────────
# REGISTRY — one learner per (team, player name)
# ─────────────────────────────────────────────────────────────

_LEARNERS: Dict[Tuple[str, str], PlayerLearner] = {}
#: name -> current registry key.  The season store is keyed by player name
#: (exactly like the cognition store), so a player who changes club must keep
#: his habit: on a name hit under a new team the learner MOVES to the new
#: key instead of being duplicated.  A habit travels with the man, not the
#: badge — that is what makes a trained adapter usable in another system.
_NAME_INDEX: Dict[str, Tuple[str, str]] = {}
_ETA_OVERRIDE: Optional[float] = None


def _player_key(player: Any) -> Tuple[str, str]:
    name = getattr(player, "name", "") or ""
    team = (getattr(player, "team_name", "") or getattr(player, "team", "") or "")
    return (str(team), str(name))


def _remember(key: Tuple[str, str], learner: PlayerLearner) -> None:
    _LEARNERS[key] = learner
    _NAME_INDEX[key[1]] = key


def get_learner(player: Any) -> PlayerLearner:
    """The player's learner, created on first sight from his DNA trait."""
    key = _player_key(player)
    learner = _LEARNERS.get(key)
    if learner is None:
        # A habit follows its player across clubs.  If the name is known under
        # another team, that is a transfer, not a new player: move the record.
        old = _NAME_INDEX.get(key[1])
        if old is not None and old != key:
            learner = _LEARNERS.pop(old, None)
            if learner is not None:
                _remember(key, learner)
    if learner is None:
        if _ETA_OVERRIDE is not None:
            eta = float(_ETA_OVERRIDE)
        else:
            eta = learning_rate_for(getattr(player, "dna", None))
        learner = PlayerLearner(name=key[1], eta=eta)
        _remember(key, learner)
    return learner


def get_learner_by_key(team: str, name: str) -> Optional[PlayerLearner]:
    return _LEARNERS.get((str(team), str(name)))


def register_learner(team: str, name: str, learner: PlayerLearner) -> None:
    _remember((str(team), str(name)), learner)


def learners() -> Dict[Tuple[str, str], PlayerLearner]:
    return dict(_LEARNERS)


def clear_learners() -> None:
    _LEARNERS.clear()
    _NAME_INDEX.clear()
    _PENDING.clear()


def set_eta_override(eta: Optional[float]) -> None:
    """Probes/tests only: force every newly created learner's eta."""
    global _ETA_OVERRIDE
    _ETA_OVERRIDE = None if eta is None else float(eta)


def save_learners(path: str) -> None:
    rows = []
    for (team, name), learner in _LEARNERS.items():
        row = learner.to_dict()
        row["team"] = team
        rows.append(row)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"version": 1, "learners": rows}, f)
    os.replace(tmp, path)


def load_learners(path: str, merge: bool = True) -> int:
    if not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not merge:
        _LEARNERS.clear()
        _NAME_INDEX.clear()
    n = 0
    for row in data.get("learners", []):
        team = str(row.get("team", ""))
        learner = PlayerLearner.from_dict(row)
        _remember((team, learner.name), learner)
        n += 1
    return n


# ─────────────────────────────────────────────────────────────
# SEASON STORE — name-keyed, like the cognition store
# ─────────────────────────────────────────────────────────────

def export_learners() -> Dict[str, Dict[str, Any]]:
    """A name-keyed snapshot for ``SeasonState``.

    Keyed by player name (the same key the cognition store uses), with the
    club carried inside the row so a transfer can find its owner.
    """
    out: Dict[str, Dict[str, Any]] = {}
    for (team, name), learner in _LEARNERS.items():
        row = learner.to_dict()
        row["team"] = team
        out[name] = row
    return out


def import_learners(rows: Dict[str, Dict[str, Any]], merge: bool = True) -> int:
    """Hydrate the registry from a name-keyed season store.

    ``merge=False`` clears the registry first (a new match must not inherit a
    previous match's squad); ``merge=True`` adds to what is there.
    """
    if not rows:
        return 0
    if not merge:
        _LEARNERS.clear()
        _NAME_INDEX.clear()
    n = 0
    for name, row in rows.items():
        if not isinstance(row, dict):
            continue
        team = str(row.get("team", ""))
        learner = PlayerLearner.from_dict({**row, "name": row.get("name", name)})
        _remember((team, learner.name), learner)
        n += 1
    return n


def consolidate_all(
    passes: int = CONSOLIDATE_PASSES,
    eta_scale: float = CONSOLIDATE_ETA_SCALE,
    adv_min: float = CONSOLIDATE_ADV_MIN,
) -> Dict[str, int]:
    """One rehearsal pass for every learner; returns ``{name: rehearsed}``.

    Called between matches (the end of a matchday), never during play.
    """
    return {
        name: learner.consolidate(passes=passes, eta_scale=eta_scale,
                                 adv_min=adv_min)
        for (team, name), learner in _LEARNERS.items()
    }


def profile_all() -> Dict[str, Dict[str, Any]]:
    """The readable learning record: one row per player."""
    labels = intent_labels()
    return {
        name: learner.profile(labels)
        for (team, name), learner in _LEARNERS.items()
    }


# ─────────────────────────────────────────────────────────────
# STAGING — a decision waits for the action event it caused
# ─────────────────────────────────────────────────────────────

_PENDING: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
_EVENT_SEQ = 0

#: Counters for a match-level smoke: staged / learned / expired / mismatched.
#: A diagnostic reads these to prove the seam is wired, not just unit-tested.
#: ``unstamped_events`` counts EVENTS absorbed without a decision stamp — a
#: ball receipt, a tackle, a referee call — which is most of a match's timeline
#: and says nothing about coverage.  It used to be called ``no_active_brain``,
#: which read as "a non-situational brain decided" and was quoted that way;
#: the only coverage numbers that matter are ``staged`` vs ``learned``.
_STATS: Dict[str, int] = {
    "staged": 0, "learned": 0, "expired": 0, "shot_marker": 0,
    "intent_mismatch": 0, "minute_mismatch": 0, "unstamped_events": 0,
}


def stats() -> Dict[str, int]:
    return dict(_STATS)


def reset_stats() -> None:
    for k in _STATS:
        _STATS[k] = 0


#: Optional a/b trace of every staged decision (``PLOFA_LEARNING_TRACE=1``).
#: Off by default so a normal match pays nothing and stores nothing.
_TRACE_ROWS: List[Dict[str, Any]] = []


def tracing() -> bool:
    return os.environ.get("PLOFA_LEARNING_TRACE", "") == "1"


def trace_rows() -> List[Dict[str, Any]]:
    return list(_TRACE_ROWS)


def clear_trace() -> None:
    _TRACE_ROWS.clear()


def stage(
    player: Any,
    state: Any,
    chosen_idx: int,
    probs: Any,
    minute: float,
    attacks_right: bool,
    score_diff: int,
) -> Optional[Dict[str, Any]]:
    """Remember the decision so its outcome can update the learner.

    Called at the decision seam.  No-op unless armed.
    """
    global _EVENT_SEQ
    if not armed():
        return None
    labels = intent_labels()
    try:
        idx = int(chosen_idx)
        intent = labels[idx]
    except Exception:
        return None
    key = _player_key(player)
    learner = get_learner(player)
    phi = context_features(state)
    q = np.asarray(probs, dtype=np.float64).reshape(-1).copy()
    if q.size != learner.n_intents:
        return None
    if tracing():
        _TRACE_ROWS.append({
            "team": key[0], "player": key[1], "intent": intent,
            "minute": float(minute), "max_prob": float(q.max()),
            "chosen_prob": float(q[idx]),
        })
    pending = {
        "phi": phi,
        "chosen_idx": idx,
        "intent": intent,
        "probs": q,
        "minute": float(minute),
        "attacks_right": bool(attacks_right),
        "score_diff": int(score_diff),
        "seq": _EVENT_SEQ,
    }
    _PENDING.setdefault(key, []).append(pending)
    queue = _PENDING[key]
    if len(queue) > MAX_PENDING_PER_PLAYER:
        queue.pop(0)
        _STATS["expired"] += 1
    _STATS["staged"] += 1
    return pending


def pending_count() -> int:
    """How many staged decisions are waiting for their action event."""
    return sum(len(q) for q in _PENDING.values())


def reset_pending() -> None:
    """Drop every staged decision — called at the start of a match."""
    global _EVENT_SEQ
    _PENDING.clear()
    _EVENT_SEQ = 0


def _reward_for(ev: Any, attacks_right: bool, score_diff: int, minute: float) -> float:
    try:
        from threat_reward import threat_return, stakes_pair
        raw = float(threat_return(ev, attacks_right=attacks_right))
        gain, loss = stakes_pair(int(score_diff), float(minute))
        return raw * (float(gain) if raw >= 0.0 else float(loss))
    except Exception:
        return 0.0


def observe_event(event: Any) -> bool:
    """Feed an absorbed match event to the learners; True if one learned.

    An event updates a learner only when it is the action caused by a staged
    decision: same team, same player, the ``active_brain`` intent matches,
    and the minute agrees.  A SHOOT decision's zero-length marker carry
    (``shot_intent``) is skipped — the shot event it triggers is the outcome.
    """
    global _EVENT_SEQ
    _EVENT_SEQ += 1
    if not _PENDING:
        return False

    # expire stale pending decisions
    for key in list(_PENDING.keys()):
        q = [p for p in _PENDING[key]
             if _EVENT_SEQ - p["seq"] <= PENDING_TTL_EVENTS]
        _STATS["expired"] += len(_PENDING[key]) - len(q)
        if q:
            _PENDING[key] = q
        else:
            _PENDING.pop(key, None)

    md = getattr(event, "metadata", None) or {}
    ab = md.get("active_brain")
    if not isinstance(ab, dict):
        _STATS["unstamped_events"] += 1
        return False
    intent = ab.get("intent")
    if not intent:
        _STATS["unstamped_events"] += 1
        return False
    player = getattr(event, "player", "") or ""
    team = getattr(event, "team", "") or ""
    key = (str(team), str(player))
    queue = _PENDING.get(key)
    if not queue:
        return False
    if md.get("shot_intent"):
        # the SHOOT decision's zero-length marker carry; the shot follows
        _STATS["shot_marker"] += 1
        return False
    try:
        ev_minute = float(getattr(event, "minute", 0.0) or 0.0)
    except (TypeError, ValueError):
        ev_minute = 0.0

    # Find the first queued decision whose intent matches and whose minute
    # agrees.  (A player can decide twice inside one chain call before the
    # events are absorbed; the queue keeps both and matches each to its own
    # event instead of overwriting the first.)
    match_idx = None
    minute_seen = False
    for i, pend in enumerate(queue):
        if str(intent) != str(pend["intent"]):
            continue
        if abs(ev_minute - float(pend["minute"])) > 1.0:
            minute_seen = True
            continue
        match_idx = i
        break
    if match_idx is None:
        if minute_seen:
            _STATS["minute_mismatch"] += 1
        else:
            _STATS["intent_mismatch"] += 1
        return False
    pend = queue.pop(match_idx)
    if not queue:
        _PENDING.pop(key, None)
    learner = _LEARNERS.get(key)
    if learner is None:
        return False
    reward = _reward_for(event, pend["attacks_right"], pend["score_diff"],
                         pend["minute"])
    learner.update(pend["phi"], pend["chosen_idx"], pend["probs"], reward)
    _STATS["learned"] += 1
    return True
