# Continuous learning — the plasticity layer (2026-12-15)

## 0. The question

"Like humans who can learn continuously: it learns during training, then also
during matches… and we would know who learns faster and slower… this makes
training matter under different systems."

This document is the design and the first working rung of that idea in PLOFA.

## 1. What exists today, and what is missing

| what | where | what it changes | limitation |
|---|---|---|---|
| shared situational brain | `brains/<POS>.json` (v8, v9 after retrain) | the intents every player of a position family can choose | shared per position family, frozen after distill; identical for all players of a family |
| mind memory + temperament | `cognition/` (`PlayerMind`, `ExperienceModel`) | 3 scalar biases (risk_in_box, tackle_aggression, confidence) from event counts | hand-written formulas, not outcome learning; `temper` only applied with `PLOFA_TEMPER=1` |
| between-match training | `training_system.py` | DNA attributes (finishing, stamina…) from personality + manager emphasis | attributes, not decision policy; no notion of learning speed |
| match reward | `threat_reward.py` (xT change, stakes split) | the label used by collection / distillation | not fed back to any player during play |

So the players **play what they were distilled to play**. Nothing in a match
makes the individual better at choosing. The one existing "learning" path is
three hand-tuned scalars behind a flag.

## 2. The design — three timescales

| timescale | mechanism | what changes | cadence |
|---|---|---|---|
| **training** (offline) | corpus collection + distillation (`situational_distill.py`) | the shared brain weights: the system's football | retrain cycle (v9, v10, …) |
| **in-match** (online) | the habit layer (`player_learning.py`) | the player's own preference bias `theta_p` on top of the brain | every decision, from its outcome reward |
| **between matches** (consolidation) | persist `theta_p`; forgetting; (next) replay | the player's career record | season state / learner store |

The key split: the **shared brain is what the system teaches**; the **adapter
is what the individual learned**. They never mix weights.

## 3. The habit layer (implemented today)

### Decision seam

```
logits' = logits + gain * (theta_p @ phi(state))
```

- `theta_p`: `(10 intents x 13 features)` per player, starts at zero.
- `phi(state)`: constant intercept + 12 state slots from the 24-d sensor
  vector — final third, own half, under pressure, nearest defender distance,
  space ahead, crossing zone, near goal, central lane, best forward openness,
  score difference, minute, fatigue (`FEATURE_SLOTS` in `player_learning.py`).
- Applied after the brain forward + shot read-out, before the softmax.  The
  temperament / coach / consequence seams still act on top of it.

### Update — policy gradient with a baseline

```
A    = clip(reward - baseline, -1, +1)
grad = (e_chosen - probs) outer phi
theta_p += eta_p * A * gain * grad
theta_p *= decay            # forgetting (0.999 per update)
||theta_p|| <= max_norm     # trust region (2.0)
```

- `reward` = `threat_return(event, attacks_right)` scaled by `stakes_pair`
  (gain/loss split) — the same objective the brains are trained on.
- `probs` = the decision distribution before temperature sampling.
- `baseline` = running EWMA of the player's reward (0.02 rate).
- The update runs **when the action event the decision caused is absorbed**
  by the match engine (`match_engine._absorb_chain` → `observe_event`).
  A staged decision carries `(phi, chosen_idx, probs, minute,
  attacks_right, score_diff)`; it is consumed by the first event with the
  same team, player, `active_brain.intent` and minute.  A SHOOT decision's
  zero-length marker carry (`shot_intent`) is skipped; the shot event it
  triggers is the outcome.  Unmatched pending decisions expire after 200
  events and are cleared at every `simulate()` start.

### Learning-rate trait — who learns faster

`learning_rate_for(dna)` = `base (0.03) * age_factor * mental_factor`

- `age_factor`: 1.0 at ≤21, 0.5 at 33, floor 0.25 at 45+ — plasticity decays.
- `mental_factor`: mean of `decisions`, `anticipation`, `concentration`
  mapped to 0.4..1.6 around the population average of 60.
- Deterministic from DNA, no RNG, no regeneration — a stable individual
  difference.

Measured on a `TEMPLATE_ATT` squad (`tools/diag/_diag_learning_curve.py`):

```
CDM  age 21  attention 62.3  eta 0.0344
CAM  age 24  attention 67.2  eta 0.0317
CF   age 20  attention 51.2  eta 0.0304
ST   age 22  attention 54.3  eta 0.0302
LW   age 27  attention 65.7  eta 0.0267
CB2  age 26  attention 57.8  eta 0.0260
CB1  age 25  attention 52.9  eta 0.0259
LB   age 28  attention 61.9  eta 0.0243
GK   age 30  attention 62.5  eta 0.0216
RB   age 30  attention 58.7  eta 0.0207
RW   age 30  attention 56.7  eta 0.0203
```

### Why this is realistic

- **Bounded** — clipped update and norm projection: can acquire a habit, cannot
  unlearn football.
- **Forgetting** — `theta *= 0.999` each update: unreinforced habits fade.
- **Slow** — `eta` of order 0.01–0.05: a curve over hundreds of decisions, not
  a step on one ball.
- **Anchored** — the shared brain is never touched; the adapter is a residual.
- **Situational, not system-bound** — `phi` is the football situation, never
  the opponent or the formation; what is learned in one system is available
  in the next.
- **Individual** — two players with the same brain diverge because their
  `theta` and `eta` differ.

### The readable record — what he now prefers

`PlayerLearner.profile()` returns the intercept view of the habit:
`theta @ phi_mean` — the logit bias the player carries on an *average touch
he actually had*.  `phi_mean` is the running mean of his decision contexts, so
the profile is "in the situations this player lives, he now prefers X".
`profile_all()` returns one row per player: `n` decisions learned from, `eta`,
`|theta|`, `consolidated`, and the top three intents with their bias.  That is
the number the app or a scout reads, and the number that must move for
learning to be real rather than decorative.

## 3b. Consolidation — the between-match "sleep" (added 2026-12-15)

A match is a day.  The habit layer keeps the day's decisions in a bounded
buffer (`RECENT_CAPACITY = 96`) and, between matches, **rehearses only the
decisive ones**:

| knob | default | meaning |
|---|---|---|
| `CONSOLIDATE_ADV_MIN` | 0.5 | a touch whose credit was near the average taught nothing worth repeating |
| `CONSOLIDATE_ETA_SCALE` | 0.5 | rehearsal is at half the live learning rate |
| `CONSOLIDATE_PASSES` | 1 | one rehearsal pass per matchday |
| `RECENT_CAPACITY` | 96 | the day's buffer; bounded so a long match cannot grow |

Then the buffer is dropped: consolidation is a per-match event, not an
accumulating memory.  Mechanically it is the same score-function step
(`PlayerLearner._apply`) applied to the stored `(phi, chosen, probs,
advantage)` — one shared implementation **including its per-transition
forgetting and projection**, so the live update and the rehearsal cannot drift
apart.

`consolidate_all()` runs it for every learner and returns
`{player: rehearsed}`.  It never runs during play.

### The measured verdict on consolidation (2026-12-15)

`tools/diag/_diag_consolidation.py`, 600 real v9 states, a hand-built true
preference, 5 seeds, 300 live decisions in four 75-decision "matchdays".  Two
claims, two arms each:

| arm | what it does | greedy E[r] | \|theta\| |
|---|---|---|---|
| A | no rehearsal | 0.319 | 0.767 |
| B | decisive rehearsal (the shipped rule) | 0.339 | 0.924 |
| C | same **eta budget** as B, spent on fresh experience | 0.353 | 1.017 |
| D | same count as B, drawn at random | 0.330 | 0.835 |

* **Budget (B vs C)**: rehearsal is worth 96 % of fresh experience of the same
  learning-rate budget — 0.339 vs 0.353, C ahead on **0/5 seeds**, −0.014.  It
  is not better than experience, and that is the correct expectation: replay
  pushes on probabilities stored at decision time, so its gradient is stale by
  construction.  It is still the only way to learn *between* matches, which is
  why it stays.
* **Selection (B vs D)**: rehearsing the decisive transitions beats rehearsing
  a random sample of the same size by +0.010, but only 3/5 seeds.  The mean
  |advantage| rehearsed is 0.862 (B) vs 0.755 (D), so the rule does select
  stronger credit; the *effect* is small.  Keep it — it costs nothing — but do
  not credit "sleep" with a benefit larger than a few percent.
* **A → B is the real gain**: +0.020 (A 0.319 → B 0.339), i.e. a night of
  rehearsal is worth roughly a seventh of a day of decisions.

Two traps the probe itself fell into first, both now fixed and documented in
the probe:

1. **Saturation.**  At the old eta 0.03 / decay 0.999 every rehearsing arm
   ended pinned on the trust region (|theta| = 2.000) and all four arms read
   0.452 to three decimals.  The probe was measuring the projection, not the
   update.  It now runs the production learner and prints |theta|.
2. **Unequal budget.**  The first "equal budget" control gave C as many fresh
   steps as B had rehearsals, ignoring that rehearsal runs at half eta — C
   spent twice the learning rate and beat B by construction (0.376 vs 0.339).
   C is now eta-budget matched.

**A real defect found by the probe:** `consolidate()` charged forgetting once
per pass while `update()` charges it per transition, so a rehearsed night paid
1 decay step for 228 rehearsals.  That loophole made 224 half-rate rehearsals
match 224 full-rate live decisions on both reward and |theta| — rehearsal was
*cheaper* than experience rather than equivalent.  Fixed: both paths go
through `_apply`.  Pinned by
`test_rehearsal_pays_the_same_forgetting_as_a_live_decision`.

### Eta is calibrated for a career, not a match (changed 2026-12-15)

`tools/diag/_diag_learning_saturation.py` runs the production learner for 1200
decisions — a regular starter's on-ball touches in a season — and asks when
|theta| stops growing.

| eta | decay | \|theta\| @1200 | % of trust region | 90 % of final at | half-life |
|---|---|---|---|---|---|
| **0.03** | **0.999** (old) | 1.982 | **99 %** | **225 decisions** | 693 |
| 0.03 | 0.990 | 1.315 | 66 % | 350 | 69 |
| 0.02 | 0.995 | 1.434 | 72 % | 375 | 138 |
| **0.01** | **0.998** (new) | 1.574 | **79 %** | **825** | 346 |
| 0.01 | 0.995 | 0.809 | 40 % | 550 | 138 |

The old defaults finished 90 % of the adapter's life in **225 decisions** —
match 4 to 7 — and then sat on the ceiling.  A "career" of learning was a
fiction, and every A/B in that regime was measuring the projection.  The new
point (0.01 / 0.998) is still visibly growing at decision 825, keeps ~20 % of
the trust region in reserve, and lets an unreinforced habit survive ~350
decisions (8-10 matches, i.e. two months) before it fades.  The *shape* of the
trait is untouched; only its scale moved.  `PLOFA_LEARNING_ETA_SCALE`
multiplies every player's eta without touching the shape (0 = the identity
arm).

## 3c. A habit travels with the player, not the badge

The season store is keyed by **player name** (the same key the cognition store
uses).  The in-memory registry is keyed by `(club, name)`; when a known name
appears under a new club, the learner **moves** to the new key instead of being
duplicated.  Two consequences:

* a transfer keeps the career record (what he learned at Avada Zenith is on the
  pitch at Pearls);
* `phi` is football situation only — never the opponent, the formation or the
  club — so the adapter is meaningful in a new system by construction, which is
  exactly the "training matters under different systems" property.

## 4. Wiring and switches

| file | change |
|---|---|
| `player_learning.py` (new) | `PlayerLearner` (theta, baseline, rehearsal buffer, profile), `context_features`, `learning_rate_for`, registry + name index, `stage`/`observe_event`/`reset_pending`, `consolidate_all`, `export_learners`/`import_learners`, `profile_all`, optional `PLOFA_LEARNING_TRACE` decision trace |
| `situational_decision.py` | `_apply_player_learning(player, logits, base_vec)` after the shot head; `stage(...)` after sampling |
| `match_engine.py` | `_player_learning_tap(event)` in `_absorb_chain` after the cognition tap; `reset_pending()` at `simulate()` start |
| `season_manager.py` | `SeasonState.learning` section (`get_player_learning`, `set_player_learning`, `set_player_learners`); `LeagueRunner.run_matchday` hydrates before a fixture and rehearses+persists after |
| `auto_run_match.py` | same hydrate/rehearse/persist boundary for a standalone fixture, with a one-screen habit summary after the match |
| `tests/test_player_learning.py` (new) | 35 tests: math, trust region, forgetting, determinism, trait, seam, SHOOT marker, expiry, persistence, armed/disarmed, rehearsal buffer, consolidation selection, export/import, transfer identity, profile, `SeasonState` round trip |

**OFF by default**: everything is gated on `PLOFA_PLAYER_LEARNING=1`.
Unset → no learner is created, no pending is staged, the decision path is
byte-identical to the shipped one.  `PLOFA_LEARNING_TRACE=1` additionally
records every staged decision (team, player, intent, minute, probabilities)
for A/B probes; it is off by default.

## 5. Measurement so far

`tools/diag/_diag_learning_curve.py` — a controlled contextual bandit on 600
real state vectors from `brains_trainer/corpus_v9_a.sequences.json`, with a
hand-built "true" preference `theta*` and Gaussian noise 0.05, 3 seeds:

```
eta    | w0-100 | w400-500 | w900-1000 | w1400-1500 | final greedy E[r]
0.000  |  0.213 |    0.162 |     0.204 |      0.233 | 0.226
0.005  |  0.226 |    0.199 |     0.282 |      0.501 | 0.401
0.015  |  0.226 |    0.254 |     0.383 |      0.729 | 0.520
0.030  |  0.228 |    0.337 |     0.381 |      0.726 | 0.520
0.060  |  0.246 |    0.321 |     0.391 |      0.725 | 0.519
0.120  |  0.282 |    0.342 |     0.389 |      0.728 | 0.515
```

Steps to 80 % of the best final greedy E[r]: eta 0.015 → 906, 0.03 → 491,
0.06 → 135, 0.12 → 107; eta 0 and 0.005 do not reach it within 1500 steps.
`eta = 0` is flat.  Larger eta learns faster; all sufficiently large eta
saturate at the same trust-region ceiling (~0.52).

This is a **controlled** task (linear preference, one fixed context set), not
a match.  It shows the update and the trait behave as designed; it does not
claim match-level improvement.

**The ceiling in that table is an artifact of `decay = 1.0`.**  The curve probe
switches forgetting off, so every eta >= 0.015 runs into the trust region and
the differences between them shrink to "how soon".  With production decay the
ceiling is a *balance*, not a wall, and the honest question becomes whether
|theta| is still growing at decision 1000 (see the saturation table in §3b —
it was not, at the original eta, and is now).

### One armed match (seed 777, TEMPLATE_ATT)

`tools/diag/_diag_learning_match.py`, second run, production defaults
(eta 0.01 base, decay 0.998):

| counter | value |
|---|---|
| staged | 649 |
| learned (matched to their action event) | 649 |
| expired / intent mismatch / minute mismatch | 0 / 0 / 0 |
| rehearsed after the match | 138 transitions over 14 players (GK 62, CB1 24, CB2 23, LB 20 …) |

Every staged decision was consumed by the action event it caused, and one match
leaves |theta| far below the trust region — the earlier run at eta 0.03 peaked
at 0.21 for the busiest player, and the lower eta scales that down again.

(The same printout showed `no_active_brain 659`, which reads like "half the
decisions had no brain".  It does not: that counter increments on every event
absorbed without a decision stamp — receipts, tackles, referee calls — i.e.
most of a 2.2k-event timeline.  It is now called `unstamped_events`, and the
only coverage numbers that mean anything are `staged` vs `learned`.)

## 6. What is NOT claimed yet / falsifiers

- **Real-match gate not run.**  Need a 7-seed arm against off on the standing
  gates (goals, shots, xG, conversion, completion).  The one-match smoke above
  proves the seam is wired; it does not prove better football.
- ~~**eta = 0 must be byte-identical to off**~~ — **PASSED 2026-12-16, one
  process per arm.**  `tools/diag/_diag_learning_identity.py`, seed 777:

  | arm | events | fingerprint | staged / learned |
  |---|---|---|---|
  | OFF | 2,284 | `d3fa75bce4874470` | 0 / 0 |
  | OFF-REPEAT | 2,284 | `d3fa75bce4874470` | 0 / 0 |
  | ARMED-ETA0 | 2,284 | `d3fa75bce4874470` | **639 / 639** |
  | ARMED | 2,175 | `af0e50c409fea160` | 649 / 649 |

  An armed layer that cannot learn changes nothing, byte for byte, on a full
  2,284-event timeline — while really staging and "learning" 639 decisions.
  Production eta diverges at event 770: that is the layer working.  **Every A/B
  against `PLOFA_PLAYER_LEARNING=0` now measures learning, not the RNG stream.**

  Two instrument defects had to be fixed first, and the first reading of the
  old FAIL was wrong:
  1. The fingerprint read `MatchEvent.primary_player` (the attribute is
     `player`, so every event compared an empty string) and omitted `second`,
     the one field `make_event` draws from the shared RNG.
  2. The first version ran all four arms in ONE process, and even
     OFF-vs-OFF-REPEAT diverged at event 33 of 2,284.  That is a **warm-process
     defect of the engine**, not the layer, and it is where the earlier claim
     "the float64 logit copy caused the divergence at event 33" came from.  The
     same event is simply where two runs part company regardless of the layer.
     The zero-bias early return (`if not np.any(bias): return logits`) remains
     correct on its own terms; it was never proven to be the cause.

  **Consequence, now a rule for every probe and gate in this repo:** a second
  match in one process is not reproducible today, so A/B work runs **one
  process per match**.  `tests/test_determinism.py` records in-process replay as
  byte-identical on 2026-10-04, so something added since then broke it;
  `tools/diag/_diag_determinism.py` bisects cold vs warm.
- **Consolidation is measured on a controlled task, not in a match** (§3b): it
  is worth ~96 % of fresh experience at the same eta budget, and the decisive-
  selection rule adds ~+0.010 (3/5 seeds).  The "a lesson settles overnight"
  claim is NOT supported beyond that; the mechanism survives because it is the
  only way to learn between matches.
- **Transfer is not measured yet in a match.**  The transfer test is: train
  `theta` in system A (template A), freeze, play system B with vs without the
  trained adapter.  The probe is written:
  `tools/diag/_diag_learning_transfer.py --seed-a 11 --seed-b 77` (three
  matches: A, B fresh, B carried; prints per-player intent TV distance and
  whether the A-favoured intent is chosen more often when carried).
- **The credit horizon is one action.**  A decision is scored by the threat
  return of the event it caused, not by what happened three passes later.  A
  habit that is only good in combination (the switch that creates the
  isolation two passes on) is therefore under-credited.  An n-step eligibility
  trace is the next mechanism, not a parameter tweak; do not claim PLOFA
  players learn "team moves" until it exists.
- **Do not claim "who learns faster" from match data yet** — the bandit probe
  demonstrates it on the controlled task, and
  `tools/diag/_diag_learning_speed.py` is the match-level version (N fixtures,
  persisted, prints each player's `|theta|` curve and the `corr(eta, |theta|)`);
  it has not been run.  Treat a positive correlation as a direction, not a gate.

## 7. Next rungs

1. ~~**Real-match smoke**~~ — done twice (seed 777): 619/619 and 649/649 staged
   decisions matched, 0 expired, 0 mismatched, |theta| far below the trust
   region.  **Needs a rerun at the new eta 0.01** to record the per-player norms
   (the numbers above are the old eta).
2. ~~**Calibrate eta**~~ — done, and it changed the defaults (§3b): 0.03/0.999
   finished 90 % of the adapter by decision 225, so it was a one-game rewrite.
   Now 0.01/0.998.
3. ~~**Consolidation A/B**~~ — done and largely falsified (§3b): equal eta
   budget favours fresh experience on 0/5 seeds (0.339 vs 0.353); the decisive
   selection adds +0.010 (3/5).  It earned a bug fix (per-transition
   forgetting), not a claim.
4. ~~**Identity rerun**~~ — done 2026-12-16 and it PASSES (§6): OFF ==
   OFF-REPEAT == ARMED-ETA0 on the full 2,284-event timeline, one process per
   arm.  The gate below is now open.
5. **Match-level learning curve** — `_diag_learning_speed.py`, 3-4 matches at
   the new eta: does `|theta|` grow monotonically, does the habit change the
   intent mix, and does `corr(eta, |theta|)` agree with the DNA trait?
6. **Transfer experiment** — `_diag_learning_transfer.py`: system A -> B,
   carried vs fresh, 7 seeds once the 1-seed probe shows any signal.
7. **Real-match gate** — 7 seeds, armed vs off, on the standing gates.
8. **Meta-learning (later)** — if the trait should itself be learned from
   data, fit the age/attention mapping against observed learning curves.

## 8. One-line summary

Training teaches the system's football to everyone; the habit layer lets each
player learn his own preferences from the outcomes he actually lived, at his
own speed, bounded so he stays a footballer, and in a form that travels with
him to the next system.
