# ATTACK PENETRATION — scoped work package

**Status:** OPEN · **Opened:** 2026-12-07 · **Predecessor:** the clearance-lever
investigation (see `AGENTS.md` → "CLEARANCE VOLUME: CONCENTRATION SOLVED,
VOLUME NOT").

This is a handoff brief. It exists so the next agent does **not** repeat
measurement that has already been paid for. Roughly **4 hours of match
simulation** have already been spent on this question. Every result below is
measured, with the command that produced it. If you find yourself about to
re-run one of those gates, stop and read §2.

---

## 0. Environment — get this wrong and nothing runs

| item | value |
|---|---|
| interpreter | `.venv\Scripts\python.exe` — bare `python` on PATH is a global 3.15 **without numpy** and dies on import |
| encoding | set `$env:PYTHONIOENCODING='utf-8'` in PowerShell; player names contain non-cp1252 characters (e.g. `Sŷson`, `Vviķ`) |
| match wiring | `tests/duel_audit.build_match(seed)` — returns `(engine, squads)`; `HOME="Oxton"`, `AWAY="Natrican"` |
| **never** | a bare `MatchEngine.simulate()` probe. It produces 6-9 shots/team instead of the real ~12 and will mislead you. Always use `build_match` |
| cost | one match ≈ **3-5 minutes**; one 4-arm × 3-seed gate ≈ **45-60 minutes**; plan accordingly and use `background: true` with a large timeout (≥ 9000000 ms) |
| background shells | are killed if the launch timeout is short. Pass a large timeout |
| absolute numbers | are wiring-dependent. Only compare **paired arms** inside one run |

Two pre-existing test failures exist in `tests/test_attacking_matrix.py`
(`test_possession_chain_policy_target_beats_matrix_target`,
`test_shot_origin_binds_to_shooter_real_position`). They reproduce on a clean
HEAD with `attacking_matrix.py` stashed. **They are not yours.** Do not chase
them; do not "fix" them as part of this work.

---

## 1. The objective, stated as a measurement

The ask: one player reaching **~18 clearances in a match** (the Chris Richards
game).

Derived requirement, from measured quantities:

```
clearances per cross            ≈ 1.53        (107-match fit, reproduced by gate)
clearance concentration         ≈ 60-72% CB   (ACHIEVED)
individual 18                   → ~28 team clearances at 65% share
                                → ~36 team clearances at 50% share
therefore                       → ~18-25 open-play crosses per TEAM per match
today                           → 0.5-1.5 crosses/team, 8-9 clearances/team
```

The fit `clearances ≈ 1.11*corners + 1.53*crosses + 12` was tested **causally**,
not assumed: raising crosses from 0.3 to 14.3 per match lifted clearances from
6.33 to 13.67 per team, with aerials rising 14.3 → 23.7 in lockstep. A cross is
contested and headed away. **Cross volume is the only attacking behaviour that
buys clearance volume.**

So the whole problem reduces to: **produce 15-20 crosses per team per match.**
Everything else (concentration, aerial resolution, clearance attribution) is
already working.

---

## 2. DO NOT RE-RUN — the measurement ledger

Every row is complete. Re-running any row costs the stated wall clock and will
not change the answer.

| # | gate | command | scope | cost | result |
|---|---|---|---|---|---|
| 1 | 5-arm lever gate | `_gate_clearance_levers.py --seeds 123 223 323` | 15 matches | ~55 min | conc works; ball inert; box share-only |
| 2 | cross-option weight | `_gate_cross_weight.py` | 12 matches | ~45 min | **NEGATIVE** — crosses flat 1.0/1.3/0.7/1.0 |
| 3 | cross zone × rate | `_gate_cross_volume.py` | 12 matches | ~45 min | causal, but **capped at 14.3/match** |
| 4 | wide-push weight | `_gate_wide_push.py --seeds 123 223 323` | 12 matches | ~45 min | **NEGATIVE** — crosses ~1, shots collapse |
| 5 | option blockers | `_diag_wide_option_blockers.py --seeds 123 223` | 2 matches | ~8 min | scarcity 0.38, value 0.073 vs 0.595 |
| 6 | cross funnel / depth | `_diag_cross_zone_touches.py` | 1-2 matches | ~6 min | wide>65 = 15.5/team |
| 7 | base vs ship regression | `_gate_clearance_levers.py --arms base ship --seeds 123 223 323 423 523 623 723` | 14 matches | ~55 min | **PASS** — goals 5-18 → 5-17 |
| 8 | box-occupation diagnostics | `_diag_box_occupy.py`, `_diag_box_run.py` | 2 each | ~8 min each | steer arrives; travel 6.3 → 10.0 m |
| 9 | cross zones | `_diag_cross_zones.py` | 2 | ~8 min | zone 8.67, policy 0.00, roll 0.00 |

### 2.1 The numbers you must not re-derive

**Five-arm lever gate** (6 team-matches per arm, seeds 123/223/323):

| arm | clear/team | top man | top share | CB/FB/CDM/other | crosses |
|---|---|---|---|---|---|
| base | 8.83 | 4.00 | 38.8% | 39.6/28.3/20.8/11.3 | 0.3 |
| conc | 7.50 | 3.67 | 43.5% | 64.4/8.9/11.1/15.6 | 1.7 |
| ball | 7.50 | 4.00 | 54.2% | 57.8/13.3/11.1/17.8 | 0.3 |
| box | 7.50 | 3.33 | 60.0% | 42.2/28.9/8.9/20.0 | 0.7 |
| ship | 9.50 | 5.00 | 51.0% | **71.9/10.5/7.0/10.5** | **2.7** |

**Cross volume gate** (means per match, both teams, concentration stack ON):

| arm | corridor | rate | crosses | clear/team | top man | top share | aerials |
|---|---|---|---|---|---|---|---|
| base | x>80 | 1× | 0.3 | 6.33 | 4.67 | 65.1% | 14.3 |
| z72r4 | x>72 | 4× | 3.0 | 7.67 | 4.33 | 52.4% | 15.7 |
| z65r8 | x>65 | 8× | 5.7 | 9.50 | 4.67 | 46.1% | 17.3 |
| z65r16 | x>65 | 16× | 14.3 | 13.67 | 6.33 | 41.5% | 23.7 |

**Rate 16 is a ceiling, not a setting.** At 16 the fallback probability
saturates (`0.07×16 > 1`, winger instinct already 1.0, carry-on 0.64) — i.e.
"cross on nearly every wide final-third touch" — and still yields only ~7
crosses/team, because the attack gives a wide player ~15.5 final-third touches.

**Depth census** (both teams/match): wide-role touches x>80 = 9.0, x>72 = 18.7,
x>65 = 31.0; all touches x>80 = 19.0, x>72 = 39.3, x>65 = 75.3.

**Blocker diagnostic** (2 matches, 2868 option sets):

| metric | value |
|---|---|
| high-wide options per decision | **0.38** |
| ... killed by `lane == 0` | 31.5% |
| ... valued 0 overall | 31.1% |
| best option is high-wide | 5.0% of decisions |
| mean best value (all options) | 0.595 |
| mean best high-wide value | **0.073** |

**7-seed regression** (base vs ship, seeds 123…723):

| arm | clear/team | top man | top share | CB share | crosses | corners | shots | xG/match | goals |
|---|---|---|---|---|---|---|---|---|---|
| base | 8.29 | 3.86 | 40.4% | 42.2% | 0.9 | 4.3 | 20.6 | 1.43 | 5-18 |
| ship | 8.79 | 5.00 | **61.3%** | **71.5%** | 1.1 | 6.4 | 24.7 | 1.52 | **5-17** |

---

## 3. Already ruled out — do not retry these

| thing | verdict | evidence |
|---|---|---|
| `w_cross_option` (matrix cross option weight) | **no response** | 0 → 4.0 left crosses at 1.0/1.3/0.7/1.0. The matrix option is not the generator |
| `w_wide_push` (high-wide receiver bonus) | **rejected** | wide>80 9.3 → 10.3 but crosses stay ~1; concentration degrades 61% → 46%; shots fall to 17 on one seed |
| second-ball clearance site | **inert, keep** | 2 events across 18 team-matches. Correct behaviour, no volume |
| box occupation as a *volume* lever | **share only** | 60% share in its arm, no clearance volume. It is a concentration lever |
| raising `PLOFA_CROSS_RATE` | **saturated** | 16× = cross on nearly every wide touch, still ~7/team |

`w_wide_push` remains in `attacking_matrix.py` at default **0.0**
(byte-identical). Leave it there as the recorded negative. Do not delete it and
do not re-tune it.

---

## 4. The two remaining defects

### D1 — the cross trigger is dead (stale intent)

`active_decision` is computed **once per possession** at
`event_chain.py:2245`. The cross branch at `event_chain.py:3903-3967` reads
`policy_cross = active_decision.intent is PlayerIntent.CROSS` (`:3952`) — an
intent decided deep in midfield, before the carrier ever reached the byline.

Measured funnel in the shipped config: `zone 8.67 / policy 0.00 / roll 0.00 /
emit 0.00`. **The brain never selects `CROSS` at the byline.** The only
remaining generator is a 4-25% per-touch fallback roll.

This is the *same defect class* already fixed once for through balls.

### D2 — penetration

Even with a perfect trigger, the ball reaches a wide player in the final third
only ~15.5 times per team-match (x>65). Real sides deliver 15-20 crosses, which
needs ~30-40 wide final-third touches, i.e. **2-2.5× more penetration**.

**`_build_options` has NO distance filter** (`attacking_matrix.py:658-676`
iterates every teammate and builds an option unconditionally). Therefore 0.38
high-wide options per decision means the wide attackers are *genuinely not in
that zone at decision time* — not that they were filtered out. `w_wide_push`
was multiplying a zone that is mostly **empty**. That is why it could not work.

---

## 5. WORK PACKAGE A — revive the cross trigger

**Do this first. It is cheap, it has a precedent, and Package B's success
criterion depends on a working trigger.**

### A.1 The change

Mirror `PLOFA_TB_ANY_STEP` exactly:

```python
# event_chain.py:3553-3556 — the precedent
_tb_step_ok = is_final_step or (
    PLOFA_TB_ANY_STEP
    and active_decision.intent is PlayerIntent.THROUGH_BALL
)
```

Apply the same shape to the cross branch: allow a `CROSS` intent to fire on
**any step** of the possession, not only when the geometry and the stale intent
happen to coincide. Suggested gate name: `PLOFA_CROSS_ANY_STEP`, default `1`,
`=0` restores today's behaviour byte-for-byte.

**Constraints:**
- env-gated, default-on but A/B-able;
- must not consume an extra `random.random()` draw — the branch already
  evaluates the roll once (`_cross_fires`, `:3956-3965`) precisely to keep the
  RNG stream stable. Preserve that;
- one cross per possession maximum;
- the existing `detect_cross` validation (`:3972-3977`) must still stamp only
  genuine crosses.

### A.2 The gate (NEW — this one you DO run)

```
tools/diag/_gate_cross_intent.py  (you write it, model it on _gate_cross_volume.py)
--seeds 123 223 --arms off on
```

2 seeds × 2 arms = **4 matches ≈ 16-20 min.** Do not run 3 seeds until the
2-seed result is positive.

Report per arm: `_CROSS_PROBE` (`zone/policy/roll/emit`), crosses, clear/team,
top man, top share, CB share, shots, goals, xG.

### A.3 Success / abort

- **Success:** `policy` > 0, crosses ≥ 3/team, clearances ≥ 10/team, shots not
  down more than ~10%, goals not materially worse.
- **Abort:** if `policy` stays 0, the intent is never `CROSS` anywhere in the
  possession — then the fix belongs in `NeuralDecisionBrain` intent selection,
  not the branch, and you should stop and report rather than widen the fallback.

---

## 6. WORK PACKAGE B — the penetration census

**RUN THIS BEFORE WRITING ANY CODE. One match, ~5 minutes. It decides which of
three mutually exclusive fixes applies.**

Write `tools/diag/_diag_penetration_census.py`, wrapping
`AttackingMatrix._build_options` the same way `_diag_wide_option_blockers.py`
does (it is a **staticmethod** — the wrapper must NOT take `cls`; that bug cost
one run already).

### B.1 Measure exactly three things

1. **Where are the wide attackers at decision time?** For every decision, take
   each of `LW, RW, LB, RB, ST` and record attack-frame `x` and raw `y`,
   bucketed:
   - high-wide: `x > 65` and (`y < 24` or `y > 44`)
   - high-central: `x > 65` and `24 <= y <= 44`
   - deep: `x <= 65`
   Report a mean count per decision per bucket, **per role**.
2. **Conditional selection rate:** of decisions that offered ≥1 high-wide
   option, what fraction *chose* one? (The 5.0% figure in §2 is unconditional
   and therefore misleading — most decisions had nothing to choose.)
3. **Carrier context:** attack-frame `x` of the carrier, bucketed by third.

### B.2 The decision table — this is the whole point

| census result | diagnosis | fix | where |
|---|---|---|---|
| wingers mostly **deep** (`x ≤ 65`) | shape: they are not holding the attacking-third anchor in possession | raise/repair the in-possession anchor | `position_engine.py` (`BASE_HOME_POSITIONS` LW/RW = `(82.0, 6.0)` / `(82.0, 62.0)`, `:354-355`; winger forward anchor `:2061-2088`) |
| wingers **high but central** (`24 ≤ y ≤ 44`) | drift: the cut-inside behaviour is eating the flank | repair the channel discipline | `winger_behavior.py`, `position_engine` channel bands |
| wingers **high and wide**, but selected rarely | valuation, and *only then* | a **structural** valuation change, not a weight (see §8) | `attacking_matrix._build_options` |

### B.3 Explicitly forbidden until B reports

- adding any new `MATRIX_WEIGHTS` entry;
- raising `PLOFA_CROSS_RATE` above 1.0;
- touching `PLOFA_CROSS_ZONE_X`;
- re-running any gate in §2.

If you cannot resist adding a weight, re-read §3: two weights have already been
tried and both failed for the same structural reason.

---

## 7. WORK PACKAGE C — shape fix (only if B says "deep" or "central")

The winger anchor is *already* `(82.0, 6.0)` in `BASE_HOME_POSITIONS`
(`position_engine.py:354-355`), i.e. the home post is correct. If the census
shows them deep, the anchor is being overridden by movement, not mis-set.
Look, in this order:

1. `position_engine.py:2061-2088` — the winger forward anchor.
2. `position_engine.py:2090` — frontline tracking-back (a winger who tracks
   back is a winger who is not a pass option).
3. `match_engine._offball_move_player` (`:3126`) — the movement ladder. Note
   the box-occupation steer already outranks the run blend and only yields to
   `_pending_active` / `_dead_ball_owner`; reuse that precedence rather than
   inventing a new one.
4. `match_engine._striker_runs` (`:2235`) — adjacent run logic, for reference.

Gate: 2 seeds × 2 arms (~16 min), same report as §5.2. Only if that passes,
extend to 7 seeds.

---

## 8. WORK PACKAGE D — valuation (only if B says "high and wide, rarely chosen")

**Do not add a coefficient.** The measured reason a weight fails is that the
high-wide option is worth 0.073 against a best alternative of 0.595 — a ~8×
gap — and a weight large enough to close it distorts the attack into wide
possession and kills shots (measured: shots 37 → 17).

If the census says the option exists but loses, the honest hypotheses are
structural, and each needs its own cheap discriminating measurement first:

1. **The ground lane gate.** `lane_clearance` (`attacking_matrix.py:342-382`)
   returns 0 whenever any defender is within **1.2 m** of the carrier→target
   segment. 31.5% of high-wide options die here. A 30-40 m diagonal to a wide
   forward is not a ground corridor a defender can intercept. The cross option
   already solved the identical problem with `_delivery_lane`
   (`attacking_matrix.py:403`). Consider a lofted/switch lane for **long**
   passes (> 25 m) only. Measure the distance distribution of killed options
   before choosing a threshold.
2. **Circulation never progresses.** If the ball recycles in midfield, the
   high-wide option is never *offered* because the carrier is never in the
   attacking half. Measure the carrier's third distribution (B.1 item 3). The
   fix then belongs in phase/possession progression, not the matrix.
3. **`receive_option_quality` dominance.** It still governs a share of receiver
   selection (`event_chain.py:4835`) and has its own wide-outlet floor
   (`position_engine.py:5499-5520`, `WIDE_OUTLET_CHANNEL_HALF`). Measure what
   fraction of receivers come from each path before changing either.

Each of these is one 1-2 match diagnostic (~8 min) before any code.

---

## 9. New tests to write (fast, no match)

Existing pins you must not duplicate: `tests/test_clearance_concentration.py`
(15 tests — unit/aerial/zonal weights, reach fallback, second-ball site, box
geometry, delivery lane) and the `w_wide_push` pins in
`tests/test_ball_centric_ellipse.py` (P11, 3 tests).

Add these, all pure-unit or 1-match:

1. `test_build_options_offers_every_teammate` — a teammate 60 m away still
   yields an option. Pins the §4 finding that scarcity is **positional, not
   filtered**, so nobody "fixes" a non-existent distance cap.
2. `test_cross_any_step_fires_at_the_byline` — possession-level intent `CROSS`,
   carrier arrives at x>80 on a later step ⇒ a cross is emitted. The pin for
   Package A.
3. `test_cross_any_step_off_is_final_step_only` — `PLOFA_CROSS_ANY_STEP=0`
   reproduces today's behaviour exactly.
4. `test_cross_any_step_does_not_consume_extra_rng` — assert the number of
   `random.random()` draws is unchanged between arms (RNG-stream stability).
5. `test_winger_home_anchor_is_attacking_third` — `FormationEngine.compute_home`
   for LW/RW under a neutral profile lands at attack-frame x ≥ 80 and
   |y−34| ≥ 24. Guards Package C's premise.

Write them **red first** where the behaviour does not yet exist, then make them
green.

---

## 10. Guardrails

- **No default change without a 7-seed paired regression.** 2 seeds to screen,
  7 seeds to ship. §2 row 7 is the template.
- **Every new behaviour is env-gated and default-preserving.** The shipped
  default must be byte-identical when the gate is off.
- **Never change the RNG draw count** in an existing branch. Evaluate a roll
  once and reuse it (`_cross_fires` is the pattern).
- **Do not benchmark against the 25/26 workbook.** Those numbers are generated
  constants, not measured play (`AGENTS.md`, "The lesson for future stat
  comparisons").
- **Do not touch** `PLOFA_CLEAR_CONC`, `PLOFA_CLEAR_REACH`,
  `PLOFA_SECOND_BALL`, `PLOFA_BOX_OCCUPY`, `PLOFA_CROSS_OPTION`,
  `PLOFA_CROSS_RATE`, `PLOFA_CROSS_ZONE_X`, `PLOFA_WIDE_PUSH`. They are at
  their measured values.
- **Do not commit runtime state** (`season_state.json`, `referee_state.json`,
  `manager_state.json`, `manager_brains/**`). They change on every match run.
- `w_wide_push` stays at `0.0`. It is a recorded negative, not dead code.

---

## 11. Definition of done

The work is complete when **one** of these is true and recorded in `AGENTS.md`:

- **Promoted:** crosses ≥ 8/team, clearances ≥ 14/team, top man ≥ 8, goals and
  shots not worse than base across 7 seeds, all gates default-preserving.
- **Rejected with evidence:** the census or the gate disproves the hypothesis,
  and the negative result is written down with its numbers so it is never
  retried.

A partial result is not done. If you run out of time, write down exactly which
of §5/§6/§7/§8 you completed and which numbers you have, in `AGENTS.md`, so the
next session starts where you stopped.

---

## 12. Anchor index

| symbol | file | line (may drift — grep the symbol) |
|---|---|---|
| `active_decision = NeuralDecisionBrain.decide` | `event_chain.py` | 2245 |
| cross branch / `policy_cross` | `event_chain.py` | 3903-3967 (`policy_cross` 3952) |
| `_cross_env`, `_CROSS_PROBE` | `event_chain.py` | 153-180 |
| `PLOFA_TB_ANY_STEP` precedent | `event_chain.py` | 98, 3553-3556 |
| `_clearance_pick_weight` | `event_chain.py` | 9836 |
| `_within_reach` | `event_chain.py` | 9880 |
| `_pick_defender` | `event_chain.py` | 9891 |
| `MATRIX_WEIGHTS`, `w_wide_push` | `attacking_matrix.py` | 68, 125 |
| `_build_options` | `attacking_matrix.py` | 658 |
| `lane_clearance` | `attacking_matrix.py` | 342 |
| `_cross_delivery` / `_delivery_lane` | `attacking_matrix.py` | 385 / 403 |
| `BASE_HOME_POSITIONS` LW/RW | `position_engine.py` | 354-355 |
| winger forward anchor | `position_engine.py` | 2061-2088 |
| frontline tracking-back | `position_engine.py` | 2090 |
| `box_occupation` / `BOX_OCCUPATION_ROLES` | `position_engine.py` | 5297 / 5295 |
| `receive_option_quality` | `position_engine.py` | 5456 |
| `ball_centric_weight` | `position_engine.py` | 5554 |
| `_offball_move_player` | `match_engine.py` | 3126 |
| `_maybe_loose_ball` | `match_engine.py` | 4366 |
| `_maybe_second_ball_clearance` | `match_engine.py` | 4438 |
| `_defensive_act_at` | `match_engine.py` | 6809 |
| `should_cross` / `CROSS_ZONE_X_ATTACKING` | `winger_behavior.py` | — |
| `detect_cross` | `cross_detector.py` | — |
| real-wiring harness | `tests/duel_audit.py` | `build_match(seed)` |
