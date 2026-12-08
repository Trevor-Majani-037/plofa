## CLEARANCE VOLUME: CONCENTRATION SOLVED, VOLUME NOT (2026-12-07)

Question: can a player reach Chris Richards' 18 clearances in a game? Three
levers were requested, in this order: concentrate the pick, add a second-ball
site, and occupy the box before the cross. All three are implemented and
env-gated; only the first one does what it was asked to do.

### The paired gate (3 seeds x 5 arms, `tests/duel_audit.build_match`)

6 team-matches per arm. `PLOFA_CLEAR_CONC` / `PLOFA_SECOND_BALL` /
`PLOFA_BOX_OCCUPY` / `PLOFA_CROSS_OPTION`.

| arm | clear/team | top man | top share | CB/FB/CDM/other | crosses | corners | shots | goals |
|---|---|---|---|---|---|---|---|---|
| base | 8.83 | 4.00 | 38.8% | 39.6/28.3/20.8/11.3 | 0.3 | 6.0 | 21.7 | 1-8 |
| conc | 7.50 | 3.67 | 43.5% | 64.4/8.9/11.1/15.6 | 1.7 | 2.7 | 19.7 | 3-5 |
| ball | 7.50 | 4.00 | 54.2% | 57.8/13.3/11.1/17.8 | 0.3 | 6.0 | 30.3 | 4-14 |
| box  | 7.50 | 3.33 | 60.0% | 42.2/28.9/8.9/20.0 | 0.7 | 7.3 | 31.3 | 2-8 |
| ship | 9.50 | 5.00 | 51.0% | **71.9/10.5/7.0/10.5** | **2.7** | 5.7 | 25.3 | 1-8 |

**Concentration works, and on the right men.** Top share 38.8% -> 51.0% and
the clearance mix moves from 39.6% CB to 71.9% CB. That is the Richards
mechanism: one zonal centre-back takes half the team's clearances instead of
a fifth. `ship` is the shipped default.

**7-match paired regression (base vs ship, seeds 123/223/.../723).** The
3-seed sample above was too small to claim "no outcome regression"; this is
the owed check. Same wiring (`tests/duel_audit.build_match`), two arms:

| arm | clear/team | top man | top share | CB/FB/CDM/other | crosses | corners | shots | xG/match | goals |
|---|---|---|---|---|---|---|---|---|---|
| base | 8.29 | 3.86 | 40.4% | 42.2/31.0/8.6/18.1 | 0.9 | 4.3 | 20.6 | 1.43 | 5-18 |
| ship | 8.79 | 5.00 | 61.3% | **71.5/15.4/4.9/8.1** | 1.1 | 6.4 | 24.7 | 1.52 | **5-17** |

Goals FOR are identical (5) and goals against fall by one (18 -> 17), so the
stack carries no attacking cost over seven seeds. Shots (+20%) and corners
(+49%) rise because box occupation puts bodies in the box; 24.7 shots/match
is closer to real football than the base 20.6, not a distortion. Individual
ceiling in this sample: 7 clearances (Joe Berv, seed 623) — the concentration
gain is real but the volume is still short, as the sections below explain.
Runner: `tools/diag/_gate_clearance_levers.py --arms base ship --seeds ...`.

**First real matchday with the stack: MD13 confirms the concentration, not the
volume (measured 2026-12-08 from `plofa_output/`, 233 stored team-matches,
`tools/diag/_diag_season_clearances.py`):**

| measure | MD1-12 (mean) | prior MD range | **MD13** |
|---|---|---|---|
| clearances/team | 12.81 | 9.44..17.72 | **11.22** |
| top man mean | 3.67 | 3.11..4.61 | **5.56** |
| top share | 33.6% | 27.4..41.4% | **51.7%** |
| CB share | 34.1% | 27.2..41.4% | **79.7%** |

Every MD13 team's top clearance man is a CB (18/18). Top man, top share and CB
share all sit **outside the entire prior range** - a regime change, not noise.
Clearance volume sits **inside** the prior range and slightly below its mean,
so there is no volume gain to claim. Best individual in the season so far is
now **11 (Lars Trovic, Seafcea, 55% of 20)**; the 12 season high predates the
stack (MD5). An 18 would need that Seafcea shape (20 team clearances) with a
share near 90%, or ~28-30 team clearances at 60-65%.

Both MD13 batches show it (12/5 mean top 5.1 across 12 teams, 12/7 mean 6.5
across 6), so the lever was live in the working tree before its 12/7 commit.

**Volume did not follow.** Team clearances 8.83 -> 9.50, top man 4 -> 5. The
target needs ~20-25 team clearances in a siege; the engine does not produce
them. Crosses tripled (0.3 -> 2.7) but are still an order of magnitude below
the real 15-20/team, and the 107-match fit (`clearances ~= 1.11*corners +
1.53*crosses + 12`) says crossing is the only attacking behaviour that
predicts team clearance volume.

**Lever 2 (second ball) is nearly inert: 2 events across 18 team-matches.**
Saves/blocks struck from inside the box AND won back by the defence AND
passing a 0.55-0.80 roll is simply rarer than the football intuition. Keep it
(it is the correct behaviour and it is harmless), but do not count on it for
volume.

### Does cross volume buy clearance volume? YES — but the engine cannot supply it

The 107-match fit (`clearances ~= 1.11*corners + 1.53*crosses + 12`) was
tested directly by widening the delivery corridor (`PLOFA_CROSS_ZONE_X`) and
multiplying the role fallback rate (`PLOFA_CROSS_RATE`), with the
concentration stack ON. 3 seeds, `tests/duel_audit.build_match`, means per
match (both teams):

| arm | corridor | rate | crosses | clear/team | top man | top share | aerials | shots | goals |
|---|---|---|---|---|---|---|---|---|---|
| base | x>80 | 1x | 0.3 | 6.33 | 4.67 | 65.1% | 14.3 | 27.7 | 2-11 |
| z72r4 | x>72 | 4x | 3.0 | 7.67 | 4.33 | 52.4% | 15.7 | 28.3 | 1-8 |
| z65r8 | x>65 | 8x | 5.7 | 9.50 | 4.67 | 46.1% | 17.3 | 23.0 | 2-6 |
| z65r16 | x>65 | 16x | 14.3 | 13.67 | 6.33 | 41.5% | 23.7 | 28.3 | 4-9 |

Monotone in both columns: crosses 0.3 -> 14.3/match lift clearances 6.33 ->
13.67/team, and aerials 14.3 -> 23.7 confirm the mechanism (a cross is
contested and cleared in the air). **The fit is causal, not a correlate.**

**But rate 16 is a ceiling, not a setting.** At 16 the fallback probability
saturates (0.07x16 > 1; winger instinct already 1.0; carry-on 0.64), i.e.
"cross on nearly every wide final-third touch". It still produces only 14.3
crosses per MATCH (~7/team), because the attack gives a wide player only ~15.5
final-third touches (x>65) per team-match. Real sides deliver 15-20/team.

The funnel (`_diag_cross_zone_touches.py`, shipped config):

| attack-frame | wide-role touches/match | all touches/match |
|---|---|---|
| x>80 | 9.0 | 19.0 |
| x>72 | 18.7 | 39.3 |
| x>65 | 31.0 | 75.3 |

and `zone 8.67 / policy 0.00 / roll 0.00 / emit 0.00`: the brain NEVER selects
`PlayerIntent.CROSS` at the byline. ~~(`active_decision` is computed once per
possession, `event_chain.py:2235`, so the intent is stale by the time the
carrier arrives -- the same defect `PLOFA_TB_ANY_STEP` fixed for through
balls.)~~ **WRONG -- corrected 2026-12-08:** the decision is sampled PER STEP
(3.1 per possession, measured); the real reason is that the brain samples no
`CROSS` at all beyond ax 65. See the CORRECTION under "CREATIVE OUTPUTS". The
7% fallback roll then almost never passes.

**Volume is capped by PENETRATION, not eagerness.** Reaching 15-20
crosses/team needs the ball in the wide final third 2-3x more often.

**The penetration census (2026-12-08) says the blocker is PROGRESSION, not
receiver valuation.** One match, seed 123, `_diag_penetration_census.py`
(1337 option sets):

| measure | value |
|---|---|
| carrier's third at decision time | own 16.9% / middle **73.4%** / attacking **9.7%** |
| carrier mean attack-frame x | 49.1 |
| mean attack-frame x: LW / RW / LB / RB / ST | 49.3 / 50.2 / 33.1 / 32.3 / 53.9 |
| high-wide options per decision | 0.36 |
| decisions offering >=1 high-wide option | 22.4% |
| ... chose one | **11.4% conditional** (2.5% unconditional) |
| `CROSS` intents sampled / at x>65 / at x>80 | 28 / **0** / **0** |

This corrects an earlier claim in this file. The winger's home post is indeed
82 (`BASE_HOME_POSITIONS`), but his **tracked** position at the moment the pass
is chosen averages **49** — he is 33 m behind his post because possession
itself is stuck: three quarters of on-ball touches happen with the carrier in
the middle third. So `w_wide_push` was not merely mis-weighted; it was
multiplying a zone that is essentially empty at decision time (0.36 options
per decision). That is the mechanical reason it could not work.

The conditional selection rate matters too: when a high-wide option IS
offered, it is chosen 11.4% of the time — low, but not zero. The scarcity is
upstream of the choice, not in the choice.

**Consequence for the cross trigger:** the brain samples `CROSS` 28 times a
match and never once at x>65, so no step rule can revive it. `PLOFA_CROSS_ANY_STEP`
is therefore implemented and left **OFF by default** (`event_chain._cross_delivery_ok`,
`_cross_roll_fires`); switching it on changes only the one-cross-per-possession
cap, which is a real edit with no measured benefit. Turn it on when the ball
actually reaches the attacking third.

**Where the ball dies, measured (2026-12-08, `_diag_progression_vetoes.py`,
same seed-123 match):**

| measure | value |
|---|---|
| phase steps | 1042 |
| PROGRESS / SUSTAIN_CIRCULATION / RECYCLE_BACKWARD / WING_SWITCH | 32.1% / 48.5% / 9.8% / 6.8% |
| mean decisions per possession | **4.0** (69.2% of possessions <= 4) |
| median max attack-frame x per possession | 60.5 |
| possessions reaching x>65 / x>80 | **42.2%** / 18.0% |

So the phase engine is NOT vetoing forward play (PROGRESS fires on a third of
steps), and the ball DOES arrive: 42% of possessions reach the attacking
third. The failure is that **the winger is not there when it does**. He targets
`home_x` (82) correctly but the movement ladder runs the target down to a role
JOG (~1.8 m/s, 0.54 m/s on the far side), so a 33 m recovery takes 18-60 s
through a possession that lasts 10-15 s. `match_engine.py:3212` documents the
jog as if it were correct; it is right about the jog and wrong about the
football.

**`PLOFA_TRANSITION_RUN` (default OFF)** is the fix, same shape as the box-run
floor: `needs_transition_run()` gives a `tgt * 0.60` floor while the team has
the ball, the player is LW/RW, he is still short of x>65, and the ball is >5 m
ahead of him. Pure predicate, mirror-invariant, 7 unit pins. Gate:
`tools/diag/_gate_transition_run.py`, whose decisive numbers are the
penetration counters `w65/w72/w80`, not crosses; `dist_km` is the GPS guard.

**Measured 2026-12-08 (2 seeds x 2 arms, clearance stack ON in both):**

| arm | w65 | w72 | w80 | wide km/90 | clear/team | top man | top share | shots | xG | goals |
|---|---|---|---|---|---|---|---|---|---|---|
| off | 20.0 | 12.0 | 5.0 | 10.56 | 7.75 | 5.00 | 66.7% | 28.5 | 1.98 | 1-6 |
| on  | **24.5** | **18.5** | **8.0** | 11.05 | 8.00 | 4.50 | 53.6% | 31.0 | 2.60 | 0-8 |

`_TRANSITION_PROBE` records **6,845-6,855 fires per match** (mean 31 m to
target), so the rule is engaged for ~11 minutes of winger time, not
occasionally. Distance rises only +1.1% total and +0.49 km/90 for wide roles:
a run covers the same 31 m sooner, it does not invent ground. **This is the
first lever to move `w72` at all (12.0 -> 18.5).** It still does NOT buy
clearances (8.00 vs 7.75, inside noise) and it DILUTES concentration
(66.7% -> 53.6%) — the non-additivity recorded above. Kept default OFF;
promotion is owed a 7-seed regression.

Per seed the sign flips (123: w72 17 -> 15, clear 15 -> 12; 223: w72 7 -> 22,
clear 16 -> 20). That is divergence, not contradiction: 6,800 fires make the
two arms different matches, so a single seed is noise. Read only the paired
mean, and only across 7 seeds.

**THE CHAIN ENDS AT THE DECISION POINT, NOT THE WINGER (2026-12-08).** The
census re-run with `PLOFA_TRANSITION_RUN=1`:

| measure | off | on |
|---|---|---|
| high-wide options per decision | 0.36 | 0.43 |
| ... chose one (conditional) | 11.4% | 15.3% |
| carrier's third: attacking | 9.7% | 10.5% |
| **LW / RW mean attack-frame x AT DECISION TIME** | 49.3 / 50.2 | **49.4 / 50.4** |
| `CROSS` intents at x>65 | 0 | **1** |
| `_CROSS_PROBE` emit | 0 | **1** |

The winger gains a lot of final-third TIME (+54% `w72`) and his position **at
the moment a pass is chosen does not move at all**, because 73% of decisions
are still taken with the carrier in the MIDDLE third. A recovery run is
measured from the ball, and the ball is in midfield: speeding up the follower
does not move the leader. `CROSS` becomes reachable exactly once per match —
'the trigger is dead' is still true in practice.

So the last lever is **progression of the carrier**, in this order of cost:
(1) the **attacking-third policy of the brain** — in ax>65 it picks RECYCLE
27.2%, SAFE_PASS 20.8%, PROGRESSIVE_PASS 17.9%, PROTECT 12.7%, SHOOT 11.0%,
CARRY 4.6%, **CROSS 0%** (measured by `_diag_decision_use.py`); before changing
it, measure whether those RECYCLEs happen with forward lanes open or shut;
(2) `AttackingMatrix` metres-advanced-per-pass, measured before changed;
(3) `_tactical_phase_step` thresholds LAST, since 68/32 recycle-vs-progress is
plausible football. Do NOT promote the transition run (objective flat,
concentration −13 pts) and do not spend 7 seeds on it.
~~(1) where `active_decision` is sampled — once per possession, stale.~~
**Refuted:** it is sampled per step (3.1 per possession).

**Also rejected: `w_cross_option`.** The 0 -> 4.0 sweep left crosses flat
(1.0 / 1.3 / 0.7 / 1.0), so the matrix cross option is not the generator; the
role fallback above is. `_gate_cross_weight.py` records that negative result.

**Rejected: `w_wide_push`, the first penetration attempt.** `attacking_matrix`
gained a receiver bonus for targets that are BOTH wide (|y-34| > 10) and high
(attack-frame x > 52.5) and ahead of the carrier, scaling with depth. Default
0.0 is byte-identical. 3 seeds, cross knobs at shipped default:

| push | wide>65 | wide>80 | crosses | clear/team | CB share | top man | top share | shots |
|---|---|---|---|---|---|---|---|---|
| 0.00 | 26.3 | 9.3 | 1.0 | 9.50 | 82.5% | 6.67 | 61.0% | 29.0 |
| 0.15 | 25.0 | 9.0 | 1.3 | 8.83 | 81.1% | 6.00 | 64.5% | 28.3 |
| 0.30 | 27.0 | 10.3 | 1.0 | 8.00 | 64.6% | 4.00 | 45.8% | 27.7 |
| 0.50 | 30.0 | 10.3 | 0.7 | 7.00 | 73.8% | 4.67 | 59.7% | 28.3 |

It does not move wide touches or crosses, and it DEGRADES concentration (top
share 61% -> 46%) and clearances. Rewarding the high-wide RECEIVER changes
*who receives*, not *when the ball is delivered*. Keep the term (default off)
as the recorded negative; do not ship it. Gate: `_gate_wide_push.py`.

**Why a weight cannot fix penetration** (`_diag_wide_option_blockers.py`,
2 matches, 2868 option sets):

| metric | value |
|---|---|
| high-wide options per decision | 0.38 |
| ... killed by `lane == 0` | 31.5% |
| ... valued 0 overall | 31.1% |
| best option is high-wide | 5.0% of decisions |
| mean best value (all options) | 0.595 |
| mean best high-wide value | 0.073 |

The ground lane gate is real but secondary. The binding facts are SCARCITY
(0.38 high-wide options per decision) and VALUE (a high-wide option is worth
~8x less than the best alternative). A safe weight cannot outbid 0.595; a
weight large enough to try distorts the attack into wide possession and kills
shots. **Penetration is a structural attacking-shape problem, not a
coefficient.** Reaching 15-20 crosses and 20-25 clearances needs a redesign of
how the attack advances the ball (shape + valuation), which is a multi-session
change, not another knob.

**Ceiling of the whole route:** even r16 (13.67 clear/team) yields a top man of
6.33 at 41.5% share. An 18-clearance individual needs ~28 team clearances at a
65% share, or ~36 at 50%. **Volume and concentration are not additive for
free**: as cross volume rose, the top share FELL (65% -> 41%) because more
deliveries put clearances on the GK and full-backs too, not just the zonal CB.

### The recycle is CORRECT FOOTBALL: the final third is EMPTY (2026-12-08)

The obvious next move after the policy measurement was to override `RECYCLE`
in the attacking third. Measured first, and it is **wrong**.
`tools/diag/_diag_recycle_options.py` pairs every attacking-third decision with
the `_build_options` result computed for the same touch (the matrix runs before
the brain, so this is the option set the policy was reacting to):

| | RECYCLE (n=47) | PROGRESSIVE_PASS (n=31) |
|---|---|---|
| options per decision | 9.00 | 8.94 |
| forward options per decision | **0.45** | 0.32 |
| decisions with >=1 forward option | **7 (14.9%)** | 3 (9.7%) |
| ... with a CLEAR forward lane (lane>0.5) | **5 (10.6%)** | 0 (0.0%) |
| best option is a forward | 7 (14.9%) | 2 (6.5%) |
| option distance bands | **far 402 / close 21** | far 234 / close 43 |

In **85% of RECYCLE decisions there was no forward target at all**, and in 89%
none with a clear lane. The brain is not discarding open options; the matrix
gave it nothing better. The residue - 7 of 47 recycled while a forward was the
best-valued option - is worth watching, not worth a rule.

**The decisive row is the last one.** `zone` is a distance band
(`CLOSE_NETWORK_M = 15.0`, `attacking_matrix.py:206`): **95% of the options at
an attacking-third decision are to a teammate more than 15 m away.** The
carrier in the final third is isolated. That is the same shortage the census
found from the other side (0.36 high-wide options/decision), now measured at
the decision point.

The chain therefore closes: 73% of decisions are in the middle third; when a
decision IS at depth the carrier has 0.45 forward options and 5% of options
inside 15 m; so recycling is correct and crosses (which need a wide touch at
depth) never happen. **The brain is not the bug and the nouns are empty.**

Do NOT add a RECYCLE intent override: it would force the verb to disagree with
the nouns, which the architecture section forbids, and the measurement says the
nouns are the problem. The remaining candidate is **support runners arriving
with the ball** - the same shape as `_box_run` and `PLOFA_TRANSITION_RUN` - and
it must be gated on `close` options/decision (target: lift 10.6% materially)
with wide km/90 as the GPS guard.

### CORRECTION 2026-12-08 (season census): clearance volume is NOT
### blocked by penetration - the blocker is SHARE AT HIGH VOLUME

An earlier reading of this section concluded that 18 clearances is unreachable
because "attacks die in midfield, so the box is never entered". **That is wrong
for clearances** and the stored season says so. `_diag_box_entry_conversion.py`
and `_diag_season_clearances.py` (233 team-matches, no simulation):

| engine, per team-match | value |
|---|---|
| touches in the opponent box (the attacker's view) | **20.44** |
| clearances | 12.64 |
| aerial duels / won | 28.23 / 15.72 |
| blocks | 5.33 |
| shots / shots in box | 14.50 / 10.01 |
| clearances per OPPONENT box touch | **0.62** (median 0.67) |
| opponent box carries -> own clearances, r | **+0.829** |
| opponent corner crosses -> own clearances, r | **+0.846** |
| opponent open-play crosses -> own clearances, r | **+0.743** |

The box IS entered, aerial volume is in the real band, and clearances track box
entries almost linearly. The engine also already stages genuine sieges: the
season contains team-matches of **47, 44, 39, 36 and 36 clearances** (p95 = 30,
13 team-matches >= 30, 5.6%).

**The blocker is that concentration collapses exactly when volume rises:**

| team clearances | n | top man mean | top share |
|---|---|---|---|
| 0-9 | 95 | 2.18 | 43.4% * |
| 10-14 | 58 | 3.60 | 31.4% |
| 15-19 | 38 | 4.87 | 29.1% |
| 20-24 | 22 | 6.00 | 28.3% |
| **25+** | 20 | **7.75** | **23.8%** |

\* the 0-9 bucket's share is inflated by tiny denominators (2 clearances to one
man reads as 100%).

The top ten individual performances make the ceiling explicit: **12** clearances
is the season high, reached three times, at **25.5-38.7%** of a 31-47 clearance
match. The stack's 52-60% share appears only in 15-20-clearance matches (MD13:
11 of 20 = 55%; Play City 9 of 15 = 60%).

**So the two levers act on disjoint matches.** Sieges happen without
concentration; concentration happens without sieges. An 18 needs ~30-33 team
clearances at 55-60%, i.e. both at once, and that combination has never been
observed in 233 team-matches or in any gate.

This also explains the r16 arm: raising cross volume to the ceiling lifted team
clearances to 13.67 but the top share FELL to 41.5%, because more deliveries put
clearances on the keeper and full-backs too. **The remaining measurement is
therefore: in a 30-47 clearance match, who takes them and from where** - which
is a pick-distribution question at high volume, not a volume or penetration
question. Whoever picks this up should measure that before changing any weight.

Knobs (default = byte-identical): `PLOFA_CROSS_RATE` (1.0) and
`PLOFA_CROSS_ZONE_X` (80.0), read per touch by `event_chain._cross_env`;
`event_chain._CROSS_PROBE` is the funnel counter. Gate:
`tools/diag/_gate_cross_volume.py`.

**Next session starts here:** `PLAN_2026-12-07_ATTACK_PENETRATION.md` is the
scoped handoff for the remaining volume work. It carries the full measurement
ledger (with wall-clock costs) so none of the gates above are re-run, plus the
measured refutation of the "stale cross intent" (it was never stale), the
measured refutation of the "RECYCLE policy defect" (the final third is empty),
the penetration census, and the 12 new tests. The one live hypothesised lever
is a support-run floor for the attacking unit - gate it before believing it.

### Root causes found by measurement, each one a bug the lever had to fix first

1. **`_pick_defender` had no job description** (`event_chain.py:9770`). Old
   pick: `3.5 if position in (CB, LB, RB, CDM) else 0.8` times proximity, so a
   tracking CAM or striker standing two metres nearer the ball outdrew the CB
   who defends the six-yard box. Now: unit weight (CB 2.60 > CDM 1.60 >
   LB/RB 1.15 > 0.22), an aerial factor from `aerial_dominance` and
   `defending.clearances`, a zonal term (central balls to CBs, flank balls to
   full-backs), and a reach gate that keeps the pick inside the defensive unit
   when any unit player is within 14 m. Outside reach it falls back to the
   nearest tracked body, never a cross-pitch lottery.

2. **The box-occupation steer was firing into a movement ladder that never
   arrives** (`_diag_box_run.py`). 33,200 steers a match, mean
   distance-to-target 32.4 m, windows of ~40 ticks (4 s) moving 6.3 m — the
   role jog (1.8 m/s), not a run. Two causes: the steer yielded to the generic
   run blend (which answered every one of those steers with something else),
   and a striker attacking the box still trotted. It now outranks the run
   blend and gets a run-speed floor (`tgt * 0.72`). Result: travel per window
   6.3 -> 10.0 m, ticks inside the box while steered 25% -> 44%.

3. **A box target could never be valued** (`attacking_matrix.lane_clearance`).
   The gate returns 0 when any defender is within 1.2 m of the
   carrier->target segment, and `value` is multiplied by it, so every option
   into a crowded box was valued 0.0 before the Checkpoint-24 suppression even
   applied. Measured: 0 of 103 wide-final-third decisions offered a box target,
   and every box target that WAS offered carried lane 0.0. A cross is lofted,
   so box targets are now valued on a DELIVERY lane (only a defender close
   enough to the carrier to charge the kick down blocks it, 5 m). The
   suppression still applies to every non-cross box pass. After the fix:
   box occupancy at the decision 0/103 -> 17/52, box targets offered 0 -> 11.

4. **The trigger was in the wrong place.** With box occupation gated to the
   wide FINAL third the ball arrived with the whole forward line 40 m behind
   it (a pass covers 40 m in ~2 s; a runner needs 7-8 s), so occupancy at the
   moment of the decision was mechanically zero. The trigger now starts in the
   wide ATTACKING HALF, while the winger is still carrying up the line.

### Files

`event_chain.py` (`CLEARANCE_UNIT`, `_clearance_pick_weight`, `_within_reach`,
`_pick_defender`), `match_engine.py` (`box_occupation` call + `_box_run`
speed floor in `_offball_move_player`, `_defensive_act_at` factored out of
`_defensive_recovery`, `_maybe_second_ball_clearance`, `shot_from_box` guard),
`position_engine.py` (`box_occupation`, `BOX_OCCUPATION_ROLES`),
`attacking_matrix.py` (`_cross_delivery`, `_delivery_lane`, `w_cross_option`).

Gates/probes: `tools/diag/_gate_clearance_levers.py` (this table),
`_gate_cross_weight.py` (does cross volume buy clearance volume?),
`_diag_box_occupy.py`, `_diag_box_run.py`, `_diag_cross_zones.py`.
Pins: `tests/test_clearance_concentration.py` (15 tests — unit/aerial/zonal
weights, the reach fallback, the second-ball site and its long-range-save
guard, box-occupation geometry, and that a defender in the flight path blocks
a ground pass but not a cross).

**Note on the interpreter:** run everything with `.venv\Scripts\python.exe`.
Bare `python` on PATH is a global 3.15 without numpy and dies on import.

## CREATIVE OUTPUTS — ONE REJECTED, ONE PROMOTED (2026-11-26)

Question: can a player create 9-14 chances in a match (Wirtz/Ozil)? Measured, not guessed.

**Baseline.** Latest files from the real season runner (MD10-11, written 11/22, 36 team-matches): 12.08 shots/team/match, **4.83 chances created/team**, top man 1.78 (max 6), top share 45%. Even Lige-8 v Ganester MD10 — 42 shots, 22 team chances — topped out at 6 (a CB, Davis Vella). Volume is not the cap; concentration is. `chance_creation.py` defines CC as a completed pass whose receiver then shoots, so a "CREATE_CHANCE" verb would be a noun with a ~1.4% label rate — do not add it.

**1. Creator hub bias — REJECTED, OFF by default.** `attacking_matrix.py` gained `w_creator` (`PLOFA_CREATOR_BIAS`, default 0), applied only to receivers in the attacking third, plus `_creator_form` on the player object as the future learning hook (a learner writes that scalar; the vision+position fallback only covers unlearned players). Paired gate, 2 fixtures × 2 arms, seeds 123/223: shots 6.8 -> 5.2, CC/team 3.50 -> 2.75, top 1.75 -> 1.75. It concentrated a smaller pie. The bias only touched 5.2% of receiver options, so this is a weak test of the *idea*, not a strong rejection of it. Gate: `tools/diag/_gate_creator_bias.py`.

**2. Through-ball step rule — PROMOTED to ON by default 2026-11-26 (user decision), provisional.** `event_chain.py` gained `PLOFA_TB_ANY_STEP` (default now 1; `=0` restores old behaviour). Root cause was NOT the `tb_opportunity` geometry: measured 18/18 calls > 0, mean 0.652, median 0.657. The cap was that `active_decision` is computed once per possession (`:2204`) and a through ball could only be played on `is_final_step` (`:3512`), so intent, zone and step had to coincide. ~~The "once per possession" half of that is wrong — see the CORRECTION below; the real cap was the `is_final_step` gate.~~ Same paired gate: through balls **1 -> 11**, shots/team 6.75 -> **9.25**, CC/team 3.50 -> 3.25, top 1.75 -> 1.50. The user chose to ship the realism gain despite no CC/concentration gain. One through ball per possession; a failed attempt falls through to the old action path, and a completed one consumes the step. **Caveat:** the gate was 2 fixtures × 2 arms and did not record goals/xG — a larger goal-regression check is still owed. Gate: `tools/diag/_gate_tb_step.py`.

> **CORRECTION 2026-12-08 — the decision is NOT once per possession.**
> `tools/diag/_diag_decision_use.py` (seed 123) hooks
> `NeuralDecisionBrain.decide`: **1,027 calls over 334 possessions = 3.1 per
> possession**, and **0 of those 1,027 decisions are followed by zero events**.
> The call sits inside `for step in range(sequence_length)`
> (`event_chain.py:1781` / `:2304`) and always has — verified in `0bcdbfb`.
> The `:2204` line cited above is the wide-combo block, not the decision.
>
> This does NOT undo the through-ball gain: the real cap was the
> `is_final_step` gate, which is a genuine defect and is genuinely fixed. But
> the *stated mechanism* was wrong, so do not reuse "stale intent" as a
> premise. A step rule fixes a **step cap**. It does not fix staleness, and
> there is no staleness to fix.
>
> **What the same probe found instead** (this is the live blocker for crosses):
> in the attacking third (ax > 65, n=173) the brain's intent mix is
> **RECYCLE 27.2%**, SAFE_PASS 20.8%, PROGRESSIVE_PASS 17.9%,
> PROTECT_POSSESSION 12.7%, SHOOT 11.0%, CARRY 4.6% — **CROSS is not in the top
> six and there are 0 CROSS intents at ax > 65**. The 28 CROSS intents it does
> sample are all at ax <= 65, where a delivery is a 35-65 m diagonal that
> `detect_cross` correctly refuses to stamp, and in 28/28 of those steps a PASS
> event is emitted instead. So the cross funnel's `policy 0` is INTENT
> SCARCITY, not a dead branch: the brain's first choice in the final third is
> to go backwards. Any cross-volume lever must act on that policy (or on the
> role fallback), not on the branch's step rule.

**Harness trap:** a bare `MatchEngine.simulate()` (even with minds registered) produced 6-9 shots/team, not the season runner's ~12. Regressions to this metric must use `auto_run_match.py` wiring or a paired A/B, never absolute numbers from a bare probe.

**Still untried:** a *learned* hub — a per-player scalar updated by playing/training, consumed via `_creator_form`. Both hardcoded experiments failed to move concentration; the learning hook exists but has no learner yet.

## DEFENSIVE SITUATIONAL BRAIN PIPELINE (2026-10-24/25)

Built a complete pipeline for per-decision defensive action data with full situational context, culminating in a distilled FB brain and real-match gate.

### 1. CORPUS COLLECTOR (`defensive_situational_collect.py`)

Patches `_def_action_choice` and `DefensiveChain.generate` to capture per-decision defensive action data with full 51-dim situational context:

- **State (24-d)**: pressure, space, thirds, centrality, goal-closeness, danger
- **Role block (13-d)**: defensive action vocabulary per family
- **Memory block (8-d)**: episodic memory from `NeuralStateStore`
- **Plan block (6-d)**: team plan summary
- **Entity tokens (12-d)**: attention over nearby entities

Outputs sequences grouped by `(team, player)` for BPTT, with GRU hidden state carried touch-to-touch, reset on possession change/goal-line reset.

**Results (12 matches, seed 123)**: 23 sequences, 34 steps (FB only — Lewis Driutt 12 steps, Moffart Randier 11 steps). Saved to `brains_def/situational_sequences.json`.

### 2. SITUATIONAL SURROGATE (`build_defensive_situational_surrogate_v2.py`)

Merges situational corpus (34 entries) + legacy samples (forced 377, heuristic 191, natural 9 = 611 total):

- 4 families: CB, FB, DM, GK
- 4 actions: tackle, interception, clearance, block
- Bucket keys: `Z{zone}D{danger}A{attack}O{opp}E{engage}F{foul}M{momentum}`
- Per-family + global fallback tables with per-bucket action values
- Output: `brains_def/surrogate_situational.json` (FB: 49 buckets, 111 action entries)

**Key finding**: Surrogate is clearance-heavy (36/111 entries = clearance), reflecting the heuristic's bias.

### 3. DISTILLER (`tests/distill_defensive_brains.py`)

Pure numpy BPTT distillation (80 epochs, 64 hidden, cross-entropy vs surrogate's argmax):

- Architecture: 51 → 64 → 64 → 4 (tackle/interception/clearance/block)
- FB brain: 49 training samples, 80 epochs, ~45% accuracy on surrogate
- Output: `brains_def/situational/FB.npz` (51→64→64→4)

### 4. CENSUS GATE — FAIL

| Action | Count | % |
|---|---|---|
| clearance | 1380 | 69.0% |
| tackle | 411 | 20.5% |
| interception | 194 | 9.7% |
| block | 15 | 0.8% |

**FAIL**: clearance 69% > 40% limit; 4 active intents > 3 limit. Root cause: surrogate is clearance-heavy; distillation amplifies bias.

### 5. REAL-MATCH GATE — FAIL (3 matches per arm, seed 123)

| Metric | Incumbent | Challenger | Gate |
|---|---|---|---|
| Goals For | 1 | 2 | PASS |
| Goals Against | 10 | 12 | **FAIL** |
| Record | 0-0-3 | 0-0-3 | — |
| Home Poss | 43.8% | 46.1% | — |

**Why it failed**: Census showed clearance 69% — the brain just clears everything. The integration patch wasn't actually using the brain's decisions (just called original `_def_action_choice`). Challenger conceded 2 more goals in 3 matches.

### ROOT CAUSE & NEXT STEPS

1. **Surrogate bias**: Clearance 36/111 entries → distillation amplifies
2. **Integration incomplete**: Patch called original `_def_action_choice`, never queried brain
3. **Data coverage**: Only FB family has data (12 matches, 23 sequences)

**Next steps**:
1. Rebalance surrogate before distillation (reduce clearance, add diversity)
2. Fully wire brain decisions into `_def_action_choice` with 51-dim input
4. Collect ~12 more matches with diverse styles for CB/DM/GK families
5. Retry distillation + gate

### FILES ADDED/MODIFIED

**New files**:
- `defensive_situational_collect.py` — corpus collector
- `brains_def/situational_sequences.json` — corpus
- `brains_def/surrogate_situational.json` — situational surrogate
- `brains_def/situational/FB.npz` — distilled FB brain
- `tests/build_defensive_situational_surrogate.py` — v1 surrogate builder
- `tests/build_defensive_situational_surrogate_v2.py` — v2 surrogate builder
- `tests/distill_defensive_brains.py` — distiller
- `tests/gate_3matches.py` — 3-match gate runner
- `tests/quick_match.py` — quick match runner
- `tests/real_match_gate.py` — 7-match gate framework
- `tests/test_defensive_brain.py` — integration test
- `tests/test_zachery_match.py` — zachery test

**Modified**:
- `AGENTS.md` — this session documented
- `defensive_situational_collect.py` — final collector
- `brain_schema.py` — situational brain schema
- `surrogate_collect.py` — collector utilities
- `match_engine.py` — patch points
- `auto_run_match.py` — match runner
- Various manager brains/state files (season progression)

**Cleaned up**:
- Moved test files to `tests/`
- Deleted 100+ intermediate `_fix_*.py`, `_analyze_*.py`, `_find_*.py`, `_rewrite_*.py` debug scripts
- Root directory clean

## ARCHITECTURAL PRINCIPLE: THE BRAIN OWNS THE VERB, THE MATRIX OWNS THE NOUN (2026-10-25)

An explicit architectural consensus reached by user and developer on the division of responsibilities in match simulation:

### 1. Division of Responsibilities
* **The Attacking Matrix (AM) & Phase Regressions (PR) = The Coach's Tactical Plan (The Noun)**:
  - Governs structure, pitch geometry, positional balance, offensive spacing, and available passing receivers.
  - In real football, managers (Guardiola, Arteta, Ancelotti) drill where teammates run, who underlaps/overlaps, and where passing angles exist. The AM and PR perform exactly this role.
* **The Neural Decision Brain (v8 SituationalBrain / Soul Brains) = Player Agency (The Verb)**:
  - Evaluates the immediate situation (entity attention over 16 nearby players, recurrent GRU memory, pressure, pocket space, fatigue).
  - Selects the action intent (`SAFE_PASS`, `PROGRESSIVE_PASS`, `THROUGH_BALL`, `SWITCH`, `DRIBBLE`, `CARRY`, `RECYCLE`, `PROTECT_POSSESSION`).

### 2. Mandatory Directive for Future Agents
* **Do NOT criticize or attempt to bypass the Attacking Matrix (AM) or Phase Regressions (PR)** under the mistaken impression that pass maps or receiver selections "should be 100% generated by neural weights alone."
* Forcing a ~14k parameter neural net to invent whole-pitch 22-man coordinate geometry from scratch leads to structural collapse, tactical amnesia, and unrealistic passing chaos.
* The division between **Tactical Structure (AM/PR)** and **Cognitive Agency (Brain)** is fundamental, deliberate, and permanent. Respect this seam.

## THE GOAL IS A MOUTH, NOT A DISTANCE (2026-10-31)

### The gap
The on-ball 24-d vector (`brain_sensors.extract_sensors`) knew only three things about the goal: `[11] is_near_goal` (< 25 m), `[14] goal_distance_norm`, `[15] central_lane` (`|y - 34| < 18`). Two flags and a distance. It had no *angle*.

At (80, 20) and (80, 50) the old vector was nearly identical: goal distance 28.7 m vs 29.7 m, `is_near_goal = 0` both, `central_lane = 1` both. In truth one player sees the goal 29° to his RIGHT with the mouth 12.8° wide, the other sees it 33° to his LEFT with the mouth 11.9° wide. The brain could not tell a shooting angle from a crossing angle.

### The fix (no retrain, no width change)
Slots 2-3 were **exact duplicates of slots 0-1** for an on-ball carrier (the carrier stands at the ball: `s[2]-s[0] == 0.0`), so they carried literally zero information. They now carry the goal's visual geometry:

| slot | feature | meaning |
|---|---|---|
| `[2]` | `goal_angle_norm` | signed bearing to the goal CENTRE from the attacking direction, `/90°`, clamp ±1. 0 = dead ahead, +1 = goal line on the right |
| `[3]` | `goal_mouth_norm` | angle the two POSTS subtend, `/` the penalty-spot reference angle, clamp 0..1. 1.0 = a penalty-spot sight of goal, →0 on the byline |

Both come from `_goal_geometry()` in `brain_sensors.py`, using the SAME constants the tactical layer already uses (`attacking_matrix.POST_OFFSET_Y = 3.66`, `REFERENCE_ANGLE = 2·atan2(3.66, 11.0)` → `_REFERENCE_MOUTH_ANGLE`). The brain and the matrix now read the same goal.

Measured (attacking right, seed-independent, pure trigonometry):

| position | old `[2] [3]` | new `[2] [3]` | posts (deg) | width | goal dist |
|---|---|---|---|---|---|
| (80, 20) | 0.7619 0.2941 | **+0.3250 0.3469** | 35.24 / 22.47 | 12.77° | 28.65 m |
| (80, 50) | 0.7619 0.7353 | **−0.3624 0.3236** | −26.27 / −38.18 | 11.91° | 29.68 m |
| (85, 34) | 0.8095 0.5000 | 0.0000 0.5635 | 10.37 / −10.37 | 20.74° | 20.00 m |
| (94, 34) | 0.8952 0.5000 | 0.0000 1.0000 | 18.40 / −18.40 | 36.81° | 11.00 m (penalty spot reference) |
| (104, 20) | 0.9905 0.2941 | 0.9546 0.0620 | 86.76 / 84.48 | 2.28° | 14.04 m (byline: angle is gone) |

### Invariants that make the swap safe
* **Width unchanged** — still 24 inputs, so every 24-wide brain loads and runs; `slots 15 (central_lane), 11, 12, 13, 14` untouched, so `value_model._CENTRAL`, surrogate bucket keys and probe labels keep their meaning.
* **Off-ball vector is deliberately different** — `extract_offball_sensors` keeps runner_x/runner_y in slots 2-3, because a runner does not stand at the ball and that offset IS the off-ball decision. Documented in the function docstring.
* **Not routed through FOV/noise** — the goal is a fixed landmark, not another actor. Perception degrades what a player *decides* around the goal, not whether he knows where it is.
* **Deterministic and mirror-exact** — attacking right from (80,20) and attacking left from (25,48) produce bit-identical slots 2-3.

### Consumer migrated
`surrogate_collect.py` sequence-splitting read `sensors[2]` as the carrier's x to detect a goal-line reset. It now reads `sensors[0]` (slot 2 was only ever a copy of slot 0). Any future code that wants carrier x must use slot 0.

### Files
* `brain_sensors.py` — `_goal_geometry()`, `_GOAL_CENTER_Y`, `_GOAL_POST_HALF_WIDTH`, `_REFERENCE_MOUTH_ANGLE`; slots 2-3 rewritten; off-ball divergence documented.
* `surrogate_collect.py` — jump detector migrated slot 2 → slot 0.
* `value_model.py` — `_DROP_COLS` comment updated: 2-3 are no longer duplicates but are still dropped so the 37-wide phi stays valid for existing fits.
* `tests/test_goal_vision.py` — 9 new tests (real angles, peer example, byline collapse, equal-distance central vs wide, width invariant, mirror symmetry, determinism, brain still consumes).
* `tests/test_football_brain.py` — `_in_range()` helper; slot 2 is a legal signed slot (with slot 18).

## PRODUCTION BRAIN SET: v8 SITUATIONAL SHIPS, T1 IS RETIRED (verified 2026-10-31)

Earlier notes in this repo say the "shipped T1 set" is what plays matches. **That is stale.** T1 was replaced on 2026-10-23 by commit `c7b6918` (*PROMOTE v8 SITUATIONAL BRAINS TO PRODUCTION*). Verified from the working tree, not from the docs:

| check | result |
|---|---|
| `brain_integration.BRAIN_DIR` | `brains` (overridable via `PLOFA_BRAIN_DIR`) |
| `brains/_manifest_all.json` | `architecture: situational`, `sensor_schema: v5_situational`, `training_method: bptt_situational`, `input_size: 47`, `hidden_size: 32`, `params_per_position: 14000` |
| `_brain_for_position(<pos>)` for GK/CB/LB/CDM/CM/CAM/LW/ST/CF | **`SituationalBrain`** in all 9 cases (no `FootballBrain`) |
| `brains/<POS>.json` vs `brains_v8/<POS>.json` | **byte-identical**, SHA256 match 11/11 |
| file size | **~458 KB** each (11 files) |

### The size discriminator (this is the quick way to tell them apart)

| set | what it is | on-disk size | keys | meta |
|---|---|---|---|---|
| **v8 situational (SHIPPED)** | attention over 12-d entity tokens + GRU + memory + plan heads | **~458 KB** | `arch_version`, `meta`, `weights` | `arch_version 3`, `sensor_schema v5_situational`, `training_method bptt_situational` |
| T1 (`v2_role_features` MLP) | `32 → 32 → 32 → 10` dense, 24-d shared + role tail | **~62–70 KB** | `arch`, `w1..w3`, `b1..b3`, `meta` | `arch_version 1`, `sensor_schema v2_role_features`, `training_method ga_surrogate` |
| v1 24-d MLP | older 24 → 32 → 32 → 10 | ~62 KB | `arch, w1..w3, b1..b3` | `arch_version 1`, `sensor_schema v1_24d` |

So: a `brains/` file around **460 KB with a `weights` key is v8 situational**; anything around **62 KB with `w1/b1` keys is pre-v8**.

### Recovering T1
T1 is in git at `c7b6918^` (i.e. `a862acb`):

```
git checkout c7b6918^ -- brains/
```

Note the promotion commit message points at `brains_backup_T1_20261023/` — **that directory was never created.** The two `brains_backup_t1_*` directories on disk are the 2026-09-12/13 sets (`v1_24d` / pre-v2role), not the T1 set that shipped in October. Git history is the only reliable backup.

### Docs that still say "shipped T1" (all predate `c7b6918`)
* `_ag_section_final.md` — "SHIPPED SET REMAINS T1". This was the v8-vs-T1 gate draft; the user then promoted v8 anyway (fewer goals conceded, better xG, higher forward%). Kept for the numbers, corrected at the top.
* `PLAN_2026-10-21.md`, `PLOFA_ARCHITECTURE_AUDIT.md` — dated plans/audits, historical.

### Consequence of the 2026-10-31 sensor change for the shipped v8 brains
The v8 weights were BPTT-distilled while slots 2-3 were still duplicate positions, so the new goal geometry is information the network was **not fitted for**. Measured on the actual files (324 synthetic states per brain, role/memory/plan/`h_prev` zeroed so only slots 2-3 differ; old = position duplicated, new = goal geometry):

| brain | mean L1 Δprob | max Δprob | intent flips | mean ΔP(chosen) |
|---|---|---|---|---|
| GK | 0.0089 | 0.0177 | 0.0% | −0.0041 |
| CB | 0.0837 | 0.2207 | 7.4% | +0.0012 |
| LB | 0.0667 | 0.1279 | 13.9% | −0.0003 |
| CDM | 0.0915 | 0.1129 | 24.4% | −0.0084 |
| CM | 0.1065 | 0.1101 | 4.3% | −0.0266 |
| CAM | 0.1157 | 0.1879 | 18.8% | −0.0311 |
| LW | 0.2225 | 0.4199 | 19.4% | −0.0199 |
| ST / CF | 0.1716 | 0.3569 | 7.7% | +0.0085 |
| **mean** | **0.1154** | — | **11.5%** | — |

No information is lost — the carrier's position is still slots 0-1, which are untouched — but ~11.5% of intents flip on states where only slots 2-3 changed, and the chosen intent's confidence barely moves (|ΔP| ≤ 0.031). Read this as "the network is reacting to new inputs it was not trained on", not as a validated improvement. The next v8 retrain sees the geometry natively; until then, match-level validation of this change is the 7-match gate, not a single friendly.

## FLANK SELECTION: THE FOOT IS A PREFERENCE, THE TIE IS NOT ROW ORDER (2026-11-04)

`RosterLoader._pick_from_pool` chose flank players with
`key=lambda p: (foot_rank(p), -standing(p))`, where `foot_rank` was 0 both /
1 preferred / 2 opposite. Two defects, both visible in the 26/27 season:

1. **The foot was a hard gate.** An inverted winger (left foot on the right)
   could not outrank ANY same-foot winger at any market value. Perćy Luka —
   RW, left foot, 120.0M, club captain — was benched behind
   `Rayan Victor Jam¢s` (RW, left foot, 120.0M) because both landed on the
   identical sort key `(2, -120.0)` and Python's stable sort kept Excel row
   order. He played 535 of 810 minutes across nine matchdays.
2. **Fullbacks and wingers were treated the same**, even though a
   right-footed LB is a real liability while a left-footed RW is a modern
   standard.

**Now:** `LB`/`RB` keep the hard `foot_rank` gate. `LW`/`RW` apply
`INVERTED_WING_PENALTY = 0.15` to `standing` instead — an inverted winger has
to be worth ~18% more than the conventional alternative. Exact ties resolve on
`_authority_tiebreak` = captain, then seniority, then name (deterministic).

**Blast radius, measured HEAD vs the fix across all 18 clubs:** on the roster
as it stood when the fix was written, exactly one XI changed — Pearls, swapping
`Rayan Victor Jam¢s` out for `Perćy Luka`. NOTE: `PLOFA-2026-2027.xlsx` is a
live, untracked file and it was rewritten on 2026-11-04 22:47 (Rayan now reads
`LW`, so he and Percy are no longer competing for one shirt). Re-measured
against that state the diff is **0/18** — Percy starts under the old rule too.
The defect and the fix are unaffected; only the current trigger is, so do not
use "Percy was benched" as evidence about today's workbook without re-reading
his row and Rayan's `Pos` first.

Locked by `tests/test_flank_selection.py` (11 tests: the tax, the fullback
gate, order-independent ties, and the real Pearls squad).

### The lesson for future stat comparisons

Do NOT benchmark 26/27 against the 25/26 workbook. That season was produced by
`TEST6.py`, and its per-player lines are **generated constants, not measured
play**:

| stat | how 25/26 produced it | line |
|---|---|---|
| team chances | `random.randint(3, 20)` by style x possession/50 | 1325-1354 |
| who receives a chance | fixed table `ST/CF 5, LW/RW 4, CAM 3, CM 2, CDM 1, LB/RB 0.5, CB 0.1` | 1582-1587 |
| shots | "each chance received = 1 shot", 1:1 | 1366-1371 |
| touch thirds (attackers) | literal `own 0.20 / mid 0.30 / final 0.50` | 3072-3075 |
| touches in the box | `random.randint(1, min(10, touches_final_third))` | 3084 |
| progressive passes | `random.randint(0.5, 0.7) x passes_final_third` | 2103-2105 |
| goals | **typed in** by hand via `add_goal(scorer=...)` | 5852-5856 |
| xG | computed afterwards FROM the synthetic shots, then never reconciled with the goals | 1209 |

So "33 goals from 18.34 xG" is not an overperformance — the goals were an
input and the xG was a description of shots invented to justify them. Every
apparent 25/26-vs-26/27 gap must be re-read as *generator constant vs measured
simulation*, not *better vs worse*.

The engine can feed a winger regardless: `Farson Willord` (Claw LW) is at
3.11 shots/90, 7.25 box touches/90, 0.54 xG/90 in 26/27 — above the old
workbook's own 0.50 final-third constant. Volume is not capped; distribution
is.


## ATTENTION IS NOT PERCEPTION, AND PRODUCTION ONLY EVER FEEDS IT 4 TOKENS (2026-11-16)

Four gates sit between a player and his decision. Only one of them is a cone,
and they are applied in this order by `brain_integration._maybe_situational`:

| # | gate | file | tests | feeds |
|---|---|---|---|---|
| 1 | mind frame | `cognition/senses.py:88-95` | radius <= 25 m, nearest 2 mates + 2 opps, GKs skipped, **no angle** | the teammate/defender lists |
| 2 | token builder | `situation_tokens.py:148` | nearest 8 per kind of 16 slots, no radius, **no cone** | the 16 x 12 attention set |
| 3 | softmax | `situational_brain.py:332-341` | nothing; only distributes mass | alpha, ctx |
| 4 | the cone | `perception.py:574-591` | role FOV 130-200 deg, range, top-k | the 24-d state + role tail |

`PLOFA_COGNITION` defaults to 1 (`auto_run_match.py:144`) and a fresh
`PlayerMind` is engaged, so the shipped route is 1 -> 2, never the raw lists.
Measured over the 66 observatory states: the frame is **2-4 entities** (mean
3.42, never more than 4), and **80 of 226 attention tokens (35.4%) sit outside
the cone**. The 16 slots are capacity, not usage.

So alpha does not mean "he saw him", and a token can be a man the 24-d state
already threw out.

### CORRECTION (same day): the frame was NEVER the training diet

The paragraph above used to end "do not fix this by coning the tokens: the
shipped brains were distilled on the mind-frame route." **That was wrong**,
and the corpus says so directly. `surrogate_collect._situational_blocks`
builds the tokens from `scene` — the list `perceive` kept (cone + range +
top-k) — so the training token counts (v8 corpus, 6032 steps) reach **12 for
a GK, 10 for a CB, 8 for a CM, 6 for an ST, mean 4.76**, with only 416/6032
(6.9 %) empty. A 25 m / 2 + 2 frame cannot produce 12 tokens. Production was
feeding 3.75 (measured, 2026-11-16 gate) and, in the no-mind branch, the RAW
lists with no cone at all. Neither matched the corpus.

**The fix (2026-11-16, `situational_decision.py`):** one vision gate. The
tokens, the 24-d state, the role block and the receiver choice now all read
the scene `perceive` returned. `PLOFA_TOKEN_SOURCE=legacy` restores the old
feed for A/B work. 7 matches an arm, seeds 123/223/.../723, same squads:

| | legacy (frame/raw) | scene (corpus feed) |
|---|---|---|
| men per decision | 3.75 (max 4) | **5.67 (max 12)** |
| record | 0-0-7 | **0-2-5** |
| goals for / against | 3 / 18 | **6 / 13** |
| xG / xG conceded | 0.32 / 2.55 | **0.51 / 1.59** |
| shots / on target | 4.1 / 1.3 | **5.7 / 2.3** |
| passes / completion % | 365 / 87.9 | **437 / 89.3** |
| turnovers lost | 72.3 | **62.9** |
| possession % | 43.6 | 43.1 |

Paired by seed the challenger was better in 5 matches and identical in 2;
none got worse. Regressions to watch: progressive passes 25.6 -> 22.7,
through balls 1.6 -> 0.6, switches 32.1 -> 15.6 (that volume was not real
football either). Gate: `tests/gate_token_source.py`.


`brain_viz/build_brain_viz.py` now calls `register_mind()` for every carrier,
so the observatory runs the production order and renders both gates (frame ->
cone), the per-actor reason he was withheld, and a FRAME fact beside SEEN.
Before this it silently took the no-mind branch (`get_mind()` -> None, 12
tokens), which production only reaches with cognition switched off.

### Two measured defects that should gate any plan work

1. **The plan block is fed a distribution it was never trained on.**
   `surrogate_collect._teacher_forced_plan` pins the corpus block to
   `one_hot(possession_phase_for(x, y))` with confidence 1.0 and has_plan 1.0.
   Runtime feeds the hysteretic `TeamPlan`: confidence 0.50-0.99, and **all
   zeros on the first touch of every possession**. Zeroing the block moves the
   chosen intent by mean 18.1 pts (max 61.8) on 18 of 22 first touches, so the
   channel is live, not decorative - just mis-fed. Block ablations (mean
   |dP| over 66 states): attention 31.6, state 23.5, **plan 15.3**, role 11.8,
   memory 8.7.
2. **The consequence critic predates the sensor change.** `critic_v5.json` was
   trained 2026-09-20; slots 2-3 became goal bearing and mouth width on
   2026-10-31, so it reads two inputs whose meaning changed. It is on by
   default (blend 0.30) and is inert whenever a team is losing: `score_diff`
   explodes raw q to ~9,892 against a [0.20, 1.50] band, 33/33 losing states
   saturate, 0/33 level-or-leading states do.

The plan vocabulary is `PLAN_OUT_D = 4` outputs and a `PLAN_D = 6` block, and
both role widths are computed by *subtraction* from the literal 6
(`situational_brain.py:324`, `brain_integration.py:489`) - widening the plan
block silently steals role slots. Nothing but `summary()` consumes `plan_id`
today, so a wider vocabulary needs a consumer before it needs a retrain.

## DUEL LEDGER: ZERO-SUM REPAIRED, VOLUME IN THE OPTA BAND (2026-11-23)

User's model, confirmed against the code: Opta ground duels = dribbles +
tackles + genuine 50-50s; beating two men is TWO duels (two contests), not
two rolls on one touch; a dispossession is a duel lost with a duel won on the
other side. `exporter.py` already intended all of this (`_mirror_duel`), but
two streams never named the opponent.

### Measured diagnosis (`tests/duel_audit.py`, 3 matches, seeds 123/223/323)
| seed | ground: A won vs B lost | ground: B won vs A lost | aerial deltas |
|---|---|---|---|
| 123 | 75 vs 143 (−68) | 50 vs 83 (−33) | +6 / +2 |
| 223 | 76 vs 114 (−38) | 51 vs 75 (−24) | +4 / +3 |
| 323 | 79 vs 101 (−22) | 45 vs 68 (−23) | +5 / +3 |

Each ground gap equals to the unit that side's `DISPOSSESSED` count (208
one-sided losses over 3 matches): event_chain emitted dispossessions with NO
`secondary_player` even though `resolve_dribble` had already named the
tackler (`_mc_tackler`, `_carry_tackler`). Each aerial gap equals that side's
headed-`CLEARANCE` count (23 one-sided aerial wins): the exporter credited a
header won with no loser, and a lost header (`aerial_loss`) logged nothing.
Everything else paired perfectly; the replay of exporter rules matched the
shipped ledger exactly.

Volume: 146-193 ground duels attempted per team per match (real Opta ~90-140).
Tackles (26-31/match), dribbles (16-20), fouls (21-33) and aerials were in
range. The padding came from two streams: `DISPOSSESSED` 45-101/match (all
carry races, 32 micro + 43 main in the measured match) and branch-4
`GROUND_DUEL` 57-66/match won by the carrier 91-96% of the time — presses
from 6-10 m that never reached contact, so the carrier won by default. One
touch could roll a micro-carry race, a branch-4 50-50 AND a branch-6 take-on
against the same man.

### SHIPPED FIX: the ledger is a passive observer
* **Engine** (`event_chain.py`): the dispossession winner, the contested
  header's opponent and the branch-4 presser distance are written to event
  **metadata** (`duel_winner`, `presser_distance`). They are deliberately NOT
  written to `secondary_player`: `_absorb_chain` (match_engine.py:6970-7054)
  treats secondaries as on-ball (movement skip, position snap, stamina drain,
  injury roll). Naming them there — the obvious first fix — restored
  zero-sum but changed match outcomes (1-3 -> 0-2, 1-4 -> 0-2) and inflated
  volume to 190-209 duels/team because mirrored winners now counted.
* **Exporter** (`exporter.py`): `_duel_opponent(e)` reads metadata first;
  every zero-sum mirror uses it. Duels require a named opponent
  ("no opponent, no duel"). Volume filters are LEDGER-ONLY: a micro-carry
  loss stays a dispossession stat but is not a duel (movement layer, not a
  chosen contest), and a 50-50 with `presser_distance > 3.5 m` is not a duel
  (no contact). Set-piece aerials carry no distance and always count.
  Contested headers (attacker inside 2 m, the
  `clearance_failure_multiplier` threshold) now pair as aerial duels, win or
  lose; unopposed headers are clearances, not duels.

### Verification (3 matches, seeds 123/223/323, `gate_duel_calib.py --arm legacy`)
| seed | goals (pre-fix baseline) | ground duels/team | zero-sum ground + aerial |
|---|---|---|---|
| 123 | 1-3 (identical) | 107 | 0 / 0 |
| 223 | 1-4 (identical) | 86 | 0 / 0 |
| 323 | 0-1 (identical) | 93 | 0 / 0 |

Goals are byte-identical to the pre-fix baseline — no sim feedback. Volume
is inside the real Opta band. `tests/duel_audit.py` replays the final ledger
rules and asserts ground AND aerial totals; `tests/gate_duel_calib.py` is
retained as the record of the REJECTED sim-side calibration (its first two
paired matches were legacy 0-2/0-2 vs calib 0-7/2-4, possession -4 to -7 pts):
do NOT enable `PLOFA_DUEL_CALIB` — the levers behind it change match flow.

### Pre-existing bug found, NOT fixed here
`match_engine._absorb_chain` charges a secondary actor's stamina/injury with
`event.team` (the PRIMARY actor's team), so cross-team secondaries (tackled
carriers, fouled players) are booked to the wrong team. Fixing it changes
match outcomes, so it was reverted to keep the duel change provably inert;
it deserves its own gate.

### Files
`tests/duel_audit.py` (ledger census + replay + zero-sum gate),
`tests/gate_duel_calib.py` (rejected sim-side gate / verification runner),
`event_chain.py`, `exporter.py`.

## CARD BANS: ONE MATCH, NOT SIX - THE FILE ROUTE RE-BANNED THE SAME ROW (2026-11-30)

Hillary Monzade (Pearls) was sent off at MD6. He served the ban, and
`season_state.json` correctly reported `red_card_ban = 0`, yet he was still
excluded at MD12. Six more players were pinned identically - Carlos Salav
(Avada Zenith), Lesley Lehton (Justice), Marko Rovia (Play City), Doarley
(Triumpher), Charles Leston (Telbey), Ludo Tyler (Seafcea) - and every one of
them had `state ban = 0`.

### Root cause: a ban cannot expire while it is the reason the player has no new row
`squad_manager.AvailabilityChecker._assess_player` reads the player's match
history over a LOOKBACK WINDOW (`lookback_matchdays = 6`) and treated
"newest row has `red_cards >= 1`" as "suspended now". A banned player does not
play, so he never adds a newer row: the carded row re-triggered the ban every
matchday until it aged out of the window. One match became six.

    pre-fix, Monzade (red MD6): MD7 BAN MD8 BAN MD9 BAN MD10 BAN MD11 BAN MD12 BAN -> free MD13

`auto_run_match._build_availability` could not save him: it keeps a
file-derived hard status over `SeasonState` (`:548-552`), so the state's
correct `red_card_ban = 0` never reached the XI selector. The state machinery
itself was always correct - Ludo Tyler's ledger shows `ban=1` at MD10 then
`ban=0` at MD11, exactly as designed. Fix the file route, not the state.

Contributing: MD6 is missing from `fixture_ledger` entirely (keys jump 5 -> 7)
and 98 players, Monzade among them, have no `ending_stamina`/`last_match_date`
- so his MD6 never reached the state, and the disagreement was invisible.

### The fix
A card ban is served by the very next match, so the file route may only report
it when the carded match IS the immediately previous matchday:

    ban_is_due = last_md is None or last_md == current_md - 1

applied to both the red-card and the 5-yellow rules (the yellow rule had the
identical latent deadlock, with no live case this week). `last_md is None`
(a caller passing rows without `_matchday`) keeps the old trust-the-row
behaviour rather than silently un-banning every carded player. `SeasonState`
remains the authority for a ban carried across a missed fixture.

Measured after the fix, MD12 sweep across all 18 clubs: 0 suspensions from the
file route (was 7). The 7 affected players are released MD13 (red at MD6),
MD14 (Leston, MD7) and MD16 (Tyler, MD9) - i.e. 5 phantom matchdays each, 35
player-match absences this season - and each keeps exactly one true ban match.

### Files
`squad_manager.py` (`_assess_player`, class docstring), `tests/test_availability_suspension.py`
(10 tests: synthetic rows, the public `check()` API on a temp `plofa_output`,
the `_build_availability` merge, the live Monzade fixture, and a league-wide
phantom-suspension sweep). Verified red on HEAD (7 failures) and green after
the patch, with `tests/tests.py::test_season_state_suspension_*` still passing.

### Still stale, not fixed here
`matches_remaining_out: 4` sits on Monzade with `is_injured: false` and no
return date (leftover from an August ligament injury). Nothing reads it for
availability, but `build_app_data.py:503` exports it, so the app can show
"4 matches out" for a fit player.
