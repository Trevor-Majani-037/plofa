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
| 10 | **penetration census** | `_diag_penetration_census.py --seeds 123` | 1 match | ~5 min | **carrier in attacking third only 9.7%** — see §4 |
| 11 | progression vetoes | `_diag_progression_vetoes.py --seeds 123` | 1 match | ~5 min | 67.9% backward-ish directives, 4.0 decisions/possession, but **42.2% of possessions reach x>65**; see §6.2 |
| 12 | **transition run gate** | `_gate_transition_run.py --seeds 123 223 --arms off on` | 4 matches | ~16 min | fires 6.8k/match; w72 12.0 -> 18.5; clear flat 8.00; share 66.7 -> 53.6%; wide km/90 10.56 -> 11.05 — see §6.4 |
| 13 | **census with the run ON** | `_diag_penetration_census.py --seeds 123` (`PLOFA_TRANSITION_RUN=1`) | 1 match | ~5 min | winger x at decision UNCHANGED 49; CROSS at x>65 = 1 — see §6.5 |
| 14 | **decision-use probe** | `_diag_decision_use.py --seeds 123` | 1 match | ~5 min | `decide` is PER STEP (1027 calls / 334 possessions); ax>65 picks RECYCLE 27.2% and CROSS 0% - see §4 D1 |
| 15 | **RECYCLE option probe** | `_diag_recycle_options.py --seeds 123` | 1 match | ~5 min | only **14.9%** of ax>65 RECYCLEs had ANY forward target (10.6% with a clear lane); **95% of all options are >15 m away** - see §6.6 |
| 16 | **season clearance census by matchday** | `_diag_season_clearances.py` | 0 matches (reads `plofa_output/`) | <5 s | MD13: top share 33.6% -> **51.7%**, CB share 34.1% -> **79.7%**, volume 12.81 -> 11.22 (inside noise) - see §6.7 |
| 17 | **box-entry conversion census** | `_diag_box_entry_conversion.py` | 0 matches (reads `plofa_output/`) | <5 s | 20.4 opponent box touches/team, 0.62 clearances per entry, r=+0.83..0.85 with box carries/corner crosses - see §6.8 |
| 18 | **volume vs share gradient** | `_diag_season_clearances.py` | 0 matches | <5 s | top share 43.4% at 0-9 team clearances -> **23.8% at 25+**; sieges exist (max 47) but at 25% share - see §6.8 |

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

### D1 — the cross trigger is dead (INTENT SCARCITY, not staleness)

> **CORRECTED 2026-12-08 by measurement.** This section originally said
> `active_decision` is "computed once per possession" and that the cross
> branch therefore reads a stale midfield intent. **That is false**, and
> `tools/diag/_diag_decision_use.py` (seed 123) proves it: `decide` is called
> **1,027 times over 334 possessions (3.1 per possession)** and **0 of 1,027
> decisions are followed by zero events**. The call is inside
> `for step in range(sequence_length)` (`event_chain.py:1781` / `:2304`) in
> this tree and in `0bcdbfb`. Do not repeat the stale-intent story.

The real defect, measured by the same probe:

| measure | value |
|---|---|
| `decide` calls / possessions | **1,027 / 334 = 3.1 per possession** |
| decisions with no event after them | **0 of 1,027** |
| attacking-third (ax>65) intent mix | RECYCLE **27.2%**, SAFE_PASS 20.8%, PROGRESSIVE_PASS 17.9%, PROTECT 12.7%, SHOOT 11.0%, CARRY 4.6% |
| `CROSS` intents at ax>65 | **0** |
| all `CROSS` intents | 28, every one at ax<=65 |
| fate of those 28 | a PASS event in **28/28**, a `CROSS_ATTEMPT` in **0/28** |

So `policy 0` is not a dead branch. The brain's **first choice in the final
third is to go backwards**, and when it does select `CROSS` it does so 35-65 m
from goal, where a delivery is a diagonal that `detect_cross` correctly
refuses to stamp. Honouring those intents (which is what §5's step rule does
when the flag is on) would be wrong football, which is why the flag ships OFF.

**Consequence:** no step rule can create cross volume. The lever must act on
the attacking-third policy itself (the brain's verb) or on the role fallback
(the coach's standing instruction). That is a §10-guardrail change: it must be
gated, default-preserving, and gated on a real match measurement.

### D2 — penetration

Even with a perfect trigger, the ball reaches a wide player in the final third
only ~15.5 times per team-match (x>65). Real sides deliver 15-20 crosses, which
needs ~30-40 wide final-third touches, i.e. **2-2.5× more penetration**.

**MEASURED 2026-12-08 — and it is not the receiver.** The census
(`_diag_penetration_census.py`, seed 123, 1337 option sets) found:

| measure | value |
|---|---|
| carrier's third at decision time | own 16.9% / middle **73.4%** / attacking **9.7%** |
| carrier mean attack-frame x | 49.1 |
| mean attack-frame x: LW / RW / LB / RB / ST | 49.3 / 50.2 / 33.1 / 32.3 / 53.9 |
| high-wide options per decision | 0.36 |
| decisions offering >=1 high-wide option | 22.4% |
| ... chose one | 11.4% conditional (2.5% unconditional) |
| `CROSS` intents sampled / at x>65 / at x>80 | 28 / **0** / **0** |

So the wingers are **33 m behind their own home post at decision time** (home
82, tracked 49) not because the anchor is wrong, but because possession never
travels: three quarters of on-ball touches happen in the MIDDLE THIRD. The
matrix is choosing between players who are all standing in the same band.

`_build_options` has no distance filter (§4, verified by
`test_build_options_offers_every_teammate`), so 0.36 is a real positional
shortage, not a filter. `w_wide_push` was multiplying an almost empty zone —
that is why it failed structurally rather than numerically.

### D2.1 — the open question this creates

**Why does possession stay in the middle third?** Two candidates, separated by
`_diag_progression_vetoes.py` (one match):

1. **The phase engine vetoes forward play.** `_tactical_phase_step`
   (`event_chain.py:4502`) can order RECYCLE_BACKWARD, RELEASE_TO_GK,
   EMERGENCY_DROP_TO_GK, SUSTAIN_CIRCULATION and WING_SWITCH. Every one of
   those pushes the ball back. If they dominate, progression is being vetoed
   by design.
2. **Possessions are too short to travel.** A chain averaging ~4 decisions
   cannot move the ball 30 m. Measured as the max attack-frame x each
   possession actually reaches.

Do not guess between them. Run the probe.

---

## 5. WORK PACKAGE A — revive the cross trigger

**Do this first. It is cheap, it has a precedent, and Package B's success
criterion depends on a working trigger.**

> **STATUS 2026-12-08 — IMPLEMENTED, DEFAULT OFF, MEASURED INERT.**
> `PLOFA_CROSS_ANY_STEP` exists in `event_chain.py` (`_cross_delivery_ok`,
> `_cross_roll_fires`, `_cross_done`) and is pinned by
> `tests/test_attack_penetration.py`. It is default **OFF**, against this
> plan's original "default 1", because the census (§4) showed the abort
> condition is already met: the brain samples `CROSS` 28×/match and **0** of
> them at x>65, so the any-step path can never fire. Leaving it ON would
> change behaviour only through the one-cross-per-possession cap — a real
> edit with no measured benefit. **Do not run the 4-match gate in §5.2 to
> "confirm" this**: the census already measured it. Turn the flag on once
> D2.1 makes the ball reach the attacking third.
>
> **UPDATE 2026-12-08 — "once the ball reaches the attacking third" is NOT
> sufficient, and the step rule must not be turned on to force it.** The
> decision-use probe (§4 D1) shows the brain samples **0 CROSS intents at
> ax>65**, so the any-step path has nothing to honour. The 28 CROSS intents it
> does sample are at ax<=65 and become PASS events. Turning the flag on would
> convert those into 35-65 m diagonals that `detect_cross` refuses to stamp.
> The flag stays OFF until the attacking-third policy itself changes.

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
| **carrier never reaches the attacking third** | **progression — measured 2026-12-08, own 16.9 / middle 73.4 / attacking 9.7** | **see §4.1 and §6.1** | `_tactical_phase_step`, chain length |
| wingers mostly **deep** (`x ≤ 65`) | shape: they are not holding the attacking-third anchor in possession | raise/repair the in-possession anchor | `position_engine.py` (`BASE_HOME_POSITIONS` LW/RW = `(82.0, 6.0)` / `(82.0, 62.0)`, `:354-355`; winger forward anchor `:2061-2088`) |
| wingers **high but central** (`24 ≤ y ≤ 44`) | drift: the cut-inside behaviour is eating the flank | repair the channel discipline | `winger_behavior.py`, `position_engine` channel bands |
| wingers **high and wide**, but selected rarely | valuation, and *only then* | a **structural** valuation change, not a weight (see §8) | `attacking_matrix._build_options` |

> **The census landed on the FIRST row.** The wingers are not the missing
> piece; the carrier is. Do not run the shape (§7) or valuation (§8) packages
> until `_diag_progression_vetoes.py` says which of §4.1's two candidates is
> binding.

### 6.1 The next measurement (already scripted, ~5 min)

`tools/diag/_diag_progression_vetoes.py --seeds 123` wraps `_tactical_phase_step`
and `_build_options`, and reports:

- how often the phase engine issues each **backward/circulation** directive;
- **mean decisions per possession** (are chains too short to travel?);
- the **max attack-frame x each possession reaches**, and what fraction reach
  x>65 and x>80.

Interpretation:

| result | fix |
|---|---|
| backward/circulation directives dominate (>=60% of phase steps) | the phase engine is vetoing forward play: audit `_tactical_phase_step` thresholds before touching the matrix |
| most possessions never pass x>65 and chains are ≤4 decisions | possessions are too short: the fix is chain length / progression per step, not valuation |
| possessions reach x>65 often but the carrier still decides in midfield | the decisions are being taken too EARLY — re-check when `active_decision` is sampled (`event_chain.py:2245`) |

### 6.2 MEASURED 2026-12-08 — both candidates are true, and they compose

`_diag_progression_vetoes.py --seeds 123`, same match as the census:

| measure | value |
|---|---|
| phase steps | 1042 |
| SUSTAIN_CIRCULATION | 505 (48.5%) |
| PROGRESS | 335 (32.1%) |
| RECYCLE_BACKWARD | 102 (9.8%) |
| WING_SWITCH | 71 (6.8%) |
| RELEASE_TO_GK / EMERGENCY_DROP_TO_GK | 26 (2.5%) / 3 (0.3%) |
| **backward/circulation total** | **707 (67.9%)** |
| possessions | 334 |
| decisions | 1337 |
| **mean decisions per possession** | **4.0** |
| possessions with ≤4 decisions | 231 (69.2%) |
| max attack-frame x reached, p10/p25/median/p75/p90 | 39.6 / 49.5 / **60.5** / 71.7 / 91.6 |
| possessions reaching x>65 | 141 (**42.2%**) |
| possessions reaching x>80 | 60 (**18.0%**) |

Read the last two rows against the census. **42% of possessions DO reach the
attacking third**, yet the carrier is only there on 9.7% of touches. The
possessions that arrive are the long tail (p90 91.6); the median dies at 60.5.

So the binding constraint is not "the phase engine is broken" (PROGRESS is
issued on 32.1% of steps, and recycling on a 68/32 split is plausible
football). It is that **a possession lasts ~4 decisions and the winger is
jogging a 33 m recovery the whole time**. The ball arrives; the winger does
not. That is why the census found him at x≈49 while the ball was at 62+.

**The fix is therefore movement speed on the recovery, not the matrix, not the
phase thresholds, and not chain length.** `PLOFA_TRANSITION_RUN` (see §6.3).

Do NOT read this as licence to suppress SUSTAIN_CIRCULATION: that would be a
flow change to the phase engine, which the user explicitly ruled out for the
selection lever and which no measurement has asked for yet.

### 6.3 WORK PACKAGE C' — the transition run (IMPLEMENTED, default OFF)

`_offball_move_player` already targets `home_x` in possession, but the
movement ladder runs that target down to a role JOG (`_JOG_SPEED`, ~1.8 m/s;
0.54 m/s once the far-side involvement gate fires). A 33 m recovery therefore
takes 18-60 s while the possession lasts 10-15 s — the comment at
`match_engine.py:3212` says exactly this ("the jog to a new post takes the ~30 s
a real one does") and it is right about the jog and wrong about the football.

The fix mirrors the box-run floor that was already promoted for the identical
defect (§3, lever 3):

```python
def needs_transition_run(has_ball, position, me_attack_x, ball_attack_x) -> bool:
    return (has_ball and position in ("LW", "RW")
            and me_attack_x < TRANSITION_RUN_MAX_X              # 65.0
            and ball_attack_x > me_attack_x + TRANSITION_RUN_BALL_AHEAD_M)  # 5.0
```

then `jog = max(jog, tgt * TRANSITION_RUN_FLOOR)` (0.60). Pure predicate,
pinned by 7 unit tests, mirror-invariant, and **off by default** — with the
flag off the ladder is byte-identical.

Gate: `tools/diag/_gate_transition_run.py --seeds 123 223 --arms off on`. The
decisive numbers are the penetration counters `w65/w72/w80` and `any65`, not
the cross count; `dist_km` is the guard (wide roles must stay near the real
11.5-12.5 km/90).

### 6.4 MEASURED 2026-12-08 — the run works, the clearances do not follow

Paired, 2 seeds x 2 arms, clearance stack ON in both arms, means per match:

| arm | w65 | w72 | w80 | any65 | wide km/90 | clear/team | top man | top share | CB share | shots | xG | goals |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| off | 20.0 | 12.0 | 5.0 | 52.0 | 10.56 | 7.75 | 5.00 | 66.7% | 80.6% | 28.5 | 1.98 | 1-6 |
| on  | **24.5** | **18.5** | **8.0** | **62.0** | 11.05 | 8.00 | 4.50 | 53.6% | 78.1% | 31.0 | 2.60 | 0-8 |

**The mechanism is live, not assumed.** The funnel counter
(`match_engine._TRANSITION_PROBE`) records **6,845 / 6,855 player-ticks per
match** — about 11 minutes of winger time — with a mean distance-to-target of
**31 m**, i.e. exactly the 33 m recovery the census measured. The rule is not
an occasional nudge; it is engaged for most of the match.

**The guard passes.** Total distance 183.8 -> 185.9 km (+1.1%), wide roles
10.56 -> 11.05 km/90. The base is already a little under the real 11.5-12.5
band, but the change does not inflate it: a run-speed floor covers the SAME
31 m, just sooner.

**Per-seed, and why the mean must be read as variance:** seed 123 went
w72 17 -> 15 and clear 15 -> 12 (WORSE); seed 223 went w72 7 -> 22 and
clear 16 -> 20 (BETTER). That is not a contradiction — once the rule fires
6,800 times the two arms are different matches, so single seeds are noise.
Even so, 2 seeds cannot establish the effect.

**Verdict: NOT PROMOTED. Default stays OFF.** The gain is real for the
sub-goal (penetration, the first lever ever to move `w72`) and the cost in
distance is negligible, but the actual objective — clearances — is flat
(7.75 -> 8.00) and concentration DILUTES (share 66.7% -> 53.6%), which is the
non-additivity AGENTS.md already records: more deliveries spread clearances
across more defenders. Promoting this on 2 seeds would be the exact "another
knob" error §3 warns about.

**What is owed before promotion:** the 7-seed paired regression
(`tests/duel_audit.build_match`, seeds 123..723) reporting clear/team, top
man, top share, CB share, shots, xG, goals AND wide km/90. Do not run it until
the next link is known (§6.5).

### 6.5 THE CHAIN ENDS HERE — the decision point, not the winger, is binding

`_diag_penetration_census.py --seeds 123` re-run with `PLOFA_TRANSITION_RUN=1`
(one match, ~5 min) against the same match with it off:

| measure | off | on |
|---|---|---|
| high-wide options per decision | 0.36 | **0.43** |
| decisions offering >=1 high-wide option | 22.4% | 23.4% |
| ... chose one (conditional) | 11.4% | **15.3%** |
| carrier's third: attacking | 9.7% | **10.5%** |
| **mean attack-frame x of LW / RW at decision time** | 49.3 / 50.2 | **49.4 / 50.4** |
| `CROSS` intents sampled | 28 | 35 |
| `CROSS` intents at x>65 | **0** | **1** |
| `_CROSS_PROBE` zone / policy / roll / **emit** | 7 / 0 / 0 / **0** | 2 / 0 / 1 / **1** |

Read the middle rows together. The winger now spends materially more of the
match in the final third (`w72` +54%, §6.4) — yet his position **at the moment
a pass is chosen is unchanged**, and `CROSS` becomes reachable exactly once.

**Why:** 73.0-73.4% of on-ball decisions still happen with the carrier in the
MIDDLE third. The winger's recovery run is measured from where the ball is,
and the ball is in midfield. Speeding up the follower does not move the
leader.

**Therefore the remaining lever is PROGRESSION of the carrier**, not winger
shape, not receiver valuation, and not movement speed. The measured candidates
(in order of cost) are:

1. ~~**Where `active_decision` is sampled** — computed once per possession, so
   the intent is stale.~~ **REFUTED 2026-12-08 by `_diag_decision_use.py`:
   3.1 decisions per possession, 0 of 1,027 with no following event.** There is
   no staleness. Replaced by the measured item below.
1b. ~~**The attacking-third POLICY.**~~ **RESOLVED 2026-12-08 (§6.6): the
   lanes are SHUT.** Only 14.9% of ax>65 RECYCLE decisions had any forward
   target (10.6% with a clear lane), and 95% of all options were to a teammate
   >15 m away. Recycling is correct football; the final third is empty. No
   intent override - that would force the verb to disagree with the nouns.
   The remaining candidate is a **support-run floor** for the attacking unit,
   gated on `close` options/decision and wide km/90.
2. **`AttackingMatrix` progression per step** — how many metres a completed
   pass actually advances, and whether backward options are valued above
   forward ones in the middle third. A structural valuation change, ~multi-
   session, and it needs its own cheap census first (`mean advance per
   completed pass`, split by third).
3. **`_tactical_phase_step` thresholds** — LAST, because 68/32 recycle-vs-
   progress is plausible football and suppressing it is a flow change no
   measurement has yet justified.

**Do not** spend the 7-seed regression on §6.4's transition run: a lever that
leaves the objective flat and dilutes concentration by 13 points is not a
candidate for promotion regardless of seed count.

**Objective status after all four levers (state it plainly):** clearances per
team have moved 8.29 -> 8.79 (7 seeds, §2 row 7) with concentration 40% -> 61%;
crosses remain ~1-3 per team against a real 15-20; an 18-clearance individual
still requires ~28-36 team clearances and none of the implemented levers
produces them. **The target is not met, and the measured reason is now known
end to end: the ball does not spend enough time in the attacking third because
the decisions are taken in the middle third.**

### 6.6 MEASURED 2026-12-08 — the RECYCLE is CORRECT FOOTBALL, the final third is EMPTY

`tools/diag/_diag_recycle_options.py --seeds 123` pairs every attacking-third
decision (carrier ax > 65) with the `AttackingMatrix._build_options` result
computed for the same touch, and separates the two hypotheses:

| | RECYCLE (n=47) | PROGRESSIVE_PASS (n=31) |
|---|---|---|
| options per decision | 9.00 | 8.94 |
| forward options per decision | **0.45** | 0.32 |
| decisions with >=1 forward option | **7 (14.9%)** | 3 (9.7%) |
| ... with a CLEAR forward lane (lane>0.5) | **5 (10.6%)** | 0 (0.0%) |
| best option is a forward | 7 (14.9%) | 2 (6.5%) |
| option distance bands | **far 402 / close 21** | far 234 / close 43 |

**Verdict: the policy is not the defect.** In 85% of RECYCLE decisions no
forward target existed at all; in 89% none existed with a clear lane. The
brain recycles because the matrix offered nothing better. Only 7 of 47 (15%)
recycled while a forward option was the best-valued one — a residue worth
watching, not a lever.

**The finding that matters is the last row.** `zone` is a distance band
(`CLOSE_NETWORK_M = 15.0`, `attacking_matrix.py:206`): **95% of the options at
an attacking-third decision are to a teammate more than 15 m away**. The
carrier in the final third is isolated. That is the same shortage the census
measured from the other side (0.36 high-wide options per decision), now
measured at the decision point itself.

**Consequence, and the only route left:** the attack needs SUPPORT RUNNERS
arriving with the ball, not a different verb. The measured candidate is the
same shape as the two movement floors already proven (`_box_run`, the
transition run): a support-run floor for the attacking unit while the ball is
in the attacking half, scored by `close` options per depth decision (target:
15% -> materially higher without crowding the carrier out). That is a
behaviour change, not a coefficient, and it needs its own paired gate on
`close options/decision`, `w72`, clearances, shots and wide km/90.

**Do NOT** implement an intent override for RECYCLE. It would be a rule
forcing the verb to disagree with the nouns, which the architecture section of
`AGENTS.md` explicitly forbids, and the measurement says the nouns are the
problem.

### B.3 Explicitly forbidden until B reports

- adding any new `MATRIX_WEIGHTS` entry;
- raising `PLOFA_CROSS_RATE` above 1.0;
- touching `PLOFA_CROSS_ZONE_X`;
- re-running any gate in §2.

If you cannot resist adding a weight, re-read §3: two weights have already been
tried and both failed for the same structural reason.

### 6.7 MEASURED 2026-12-08 - MD13, the first REAL matchday on the stack

The gates above are paired harness runs. MD13 is the first matchday produced by
the season runner after the concentration stack landed in the working tree, so
it is the out-of-sample check the gates cannot give.
`tools/diag/_diag_season_clearances.py` reads all 233 stored team-matches in
`plofa_output/` and aggregates by matchday:

| measure | MD1-12 mean | prior MD range | **MD13** |
|---|---|---|---|
| clearances/team | 12.81 | 9.44..17.72 | **11.22** |
| top man mean | 3.67 | 3.11..4.61 | **5.56** |
| top share | 33.6% | 27.4..41.4% | **51.7%** |
| CB share | 34.1% | 27.2..41.4% | **79.7%** |

- **Concentration: confirmed out of sample.** Top man, top share and CB share
  are each outside the whole prior range, and all 18 MD13 teams are topped by a
  CB. That is the mechanism the stack was built for.
- **Volume: NOT improved.** 11.22 sits inside the prior range and below its
  mean. Nothing here contradicts the gates; it repeats them on real fixtures.
- Best individual in the season is **11** (Lars Trovic, Seafcea, 55% of 20
  team clearances). The 12 season high predates the stack (MD5).
- Both MD13 batches show it (12/5 mean top 5.08 over 12 teams; 12/7 mean 6.5
  over 6), so the lever was live before its 12/7 commit - the commit did not
  cause the change.

Read this as the objective restated: an 11 needs 20 team clearances at 55%; an
18 needs either ~28-30 team clearances at 60-65%, or the Seafcea shape with a
~90% share. The stack moved the share. Nothing has yet moved the volume.

### 6.8 MEASURED 2026-12-08 - the volume/shares are DISJOINT, and that is the real blocker

The previous conclusion ("the box is never entered, so clearances cannot
happen") is **wrong**, and two season censuses say so. They read the stored
outputs only - no simulation, no seeds.

`_diag_box_entry_conversion.py` (233 team-matches), engine per team-match:

| measure | value |
|---|---|
| touches in the opponent box | **20.44** |
| clearances | 12.64 |
| aerial duels / won | 28.23 / 15.72 |
| blocks / interceptions | 5.33 / 12.35 |
| shots / shots in box | 14.50 / 10.01 |
| clearances per OPPONENT box touch | **0.62** (median 0.67) |
| opponent box carries -> own clearances, r | **+0.829** |
| opponent corner crosses -> own clearances, r | **+0.846** |
| opponent open-play crosses -> own clearances, r | **+0.743** |
| opponent aerials -> own clearances, r | +0.265 (weak) |

So the box is entered, aerial volume is in the real band, and clearances track
box entries almost linearly. **The engine also already stages real sieges:**
team-matches of **47, 44, 39, 36, 36, 31, 30** clearances exist in the season
(p95 = 30; 13 team-matches >= 30; 5.6%).

**What fails is the combination. Concentration collapses as volume rises:**

| team clearances | n | top man mean | top share |
|---|---|---|---|
| 0-9 | 95 | 2.18 | 43.4% * |
| 10-14 | 58 | 3.60 | 31.4% |
| 15-19 | 38 | 4.87 | 29.1% |
| 20-24 | 22 | 6.00 | 28.3% |
| **25+** | 20 | **7.75** | **23.8%** |

\* tiny denominators inflate this one.

The ten best individual performances in the season are **12, 12, 12, 11, 11,
10, 10, 9, 9, 9**, and the 12s are 25.5-38.7% of 31-47 clearance matches. The
stack's 52-60% share only ever appears in 15-20-clearance matches (Trovic 11 of
20; Rodgers 9 of 15). **The two levers act on disjoint matches.**

**Arithmetic for 18:** at the 25-30% share that sieges produce, you need 60-72
team clearances - never observed (max 47). At 55-60% share you need 30-33 team
clearances - observed 13 times, all at 25-30% share. So 18 requires the siege
AND the stack in the same match, and that has never happened in 233
team-matches or in any gate.

This is the same non-additivity the cross gate recorded from the other side
(§6.3: r16 lifted team clearances to 13.67 but dropped top share to 41.5%,
"more deliveries put clearances on the GK and full-backs too").

**Therefore the next measurement is NOT volume and NOT penetration.** It is
**who takes the clearances in a 30-47 clearance match, and from where**: the
position mix by ball location (central vs flank), the distance to the ball, and
whether the zonal CB is losing picks to the keeper or the full-backs. That is a
pick-distribution question, and it must be measured before any weight or steer
is changed.


---

## 7. WORK PACKAGE C — shape fix (only if B says "deep" or "central")

> **STATUS 2026-12-08 — SUPERSEDED by §6.3.** The census says "deep", but the
> probe in §6.2 shows the anchor is NOT the problem: the winger targets
> `home_x` correctly and is only deep because the ladder jogs the recovery.
> **Do not touch `BASE_HOME_POSITIONS`, the forward anchor, or
> frontline tracking-back.** The implemented fix is `PLOFA_TRANSITION_RUN`
> (§6.3), which changes SPEED on an existing target, nothing else. Items 1-4
> below are retained only as the audit trail of what was considered.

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

> **STATUS 2026-12-08 — NOT TRIGGERED.** The census found the carrier in the
> attacking third on only 9.7% of touches and the wingers 33 m behind their
> post. Receiver valuation is the wrong layer until the ball and the runners
> are in the same third at the same time. Re-read this package only if a later
> census shows high-wide options plentiful but still losing.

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

> **STATUS 2026-12-08 — 12 written, all green** in
> `tests/test_attack_penetration.py`: items 1-5 above plus 7 pins on
> `needs_transition_run` (default OFF, fires behind the play, needs
> possession, needs the ball ahead, stops in the final third, wingers only,
> mirror-invariant). `pytest tests/test_attack_penetration.py
> tests/test_clearance_concentration.py` → 20 passed.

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
