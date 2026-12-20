# THE THREE LINES - shape as depth rows, not a clump

*(design + first gate, 2026-12-20.  `PLOFA_LINE_DISCIPLINE`, OFF by default.)*

## 1. The football principle

A team in possession shows three depth rows on a 2D camera view:

    BACK   the defence line (CB/LB/RB)      widest, deepest
    MID    the midfield line (CDM/CM/CAM)   narrower
    FRONT  the attacking line (LW/RW/ST)    narrowest, highest

Within a line men share DEPTH and spread across the WIDTH.  A centre-back and a
striker both playing central is correct football - their y can be similar.
What must never happen is two different lines sharing the same depth, or one
line broken across many metres.  Real bands: a back four holds within ~3-5 m;
the gaps between lines are ~10-15 m.  The striker pins the last defender: he
stays on the shoulder, which forces the opposing line deeper and creates the
space between the lines for the 10.

Out of possession the shape belongs to the defensive block (which already
applies line cohesion) - the ladder and this rule are in-possession only.

## 2. Measured baseline (seed 123, full harness, in-possession standing x)

From the base-target ladder arm (`brains_v9/_gate_ladder_base` diagnostics):

| line | members | spread inside the line | gap to the line above |
|---|---|---|---|
| BACK | CB 38.0, LB 44.6, RB 46.1 | **8.1 m** | RB -> CDM **1.9 m** |
| MID | CDM 48.0, CM 52.5, CAM 56.3 | 8.3 m | ~9-11 m |
| FRONT | RW 65.5, LW 67.9, ST 72.9 | 7.4 m | - |

The back four is not a line and the midfield is standing on the defence.

## 3. What already exists (audited before building)

`PositionEngine._apply_line_cohesion` (Checkpoint 6) nudges defensive and
midfield lines toward their line-mates' average.  Its live callers:

* `defensive_block` - out of possession, applied with compactness.  Works.
* `drift_minute` - in possession, but `MatchEngine` never calls
  `drift_minute`, so **in possession during a match no line rule runs at all**.

The possession ladder (2026-12-17) holds each man to a rung, but rungs are
per-role bands with independent clamps, not one shared line depth - which is
how a back four ends up 8 m apart.

## 4. The mechanism (`PLOFA_LINE_DISCIPLINE`, OFF by default)

Pure geometry in `position_engine.py`:

```python
LINE_GROUPS = {"BACK": ("CB","LB","RB"), "MID": ("CDM","CM","CAM"),
               "FRONT": ("LW","RW","ST","CF")}
LINE_MIN_GAP_M = 10.0     # between adjacent lines
LINE_COHESION_W = 0.35    # pull toward own line depth
LINE_GAP_W = 0.60         # share of a gap deficit taken per tick
```

`line_target_nx(role, nx, line_means)`:

1. **Cohesion**: `nx += (own_line_depth - nx) * 0.35` - the members of a line
   converge on one depth.
2. **Gap**: if the player's line is the HIGHER of two adjacent lines and the
   gap is under 10 m, lift by `(10 - gap) * 0.60`.  The LOWER line is never
   pushed back: a back four does not retreat to make room for its midfield
   while its team has the ball.
3. This is also the striker pin: the front line rises with the midfield
   instead of drifting back to the ball.

Wiring (`match_engine._offball_move_player`): applied to the TARGET after the
preference steers (depth anchor, runs, box, triangle, build-up, spread) and
before the constraints (rest defence, CB ceiling, cover, screen, striker
press), because the constraints are invariants and line structure is a
preference.  `_line_means(team)` is resolved once per tick per team (positions
move inside a tick as the roster loop integrates).  Lateral y is untouched.
The attacking frame is the only frame; a mirrored team gets mirrored means.

## 5. Tests

`tests/test_line_discipline.py`: disarmed identity; cohesion closed form; a
short gap lifts the higher line; the lower line never retreats; the front
line rises when the midfield rises; GK/unknown/absent-line untouched; the
engine applies the correction only when armed; the means are grouped and
mirror in the attacking frame.

## 6. Gate

7 seeds x 2 arms, `--full`, one process per match, ladder OFF in both arms,
`brains_v9/_gate_line_discipline`.

### v1 (no run-yield) - `brains_v9/_gate_line_discipline`

| metric | OFF | ON | note |
|---|---|---|---|
| receive x: ST / CB | 51.0 / 48.9 | 50.8 / 49.8 | spread 2.1 -> 1.0 (target >= 25) |
| receive x: LB / RB | 52.6 / 42.7 | **40.3 / 34.8** | fullbacks suppressed |
| standing x: CB | 23.6 | 25.2 | +1.6 |
| goals home / away | 2 / 25 | **7 / 17** | conceded -8 |
| goals (both) | 3.86 | 3.43 | in band |
| shots (both) | 23.9 | 25.4 | in band |
| pass completion % | 85.7 | 86.3 | better |
| paired GD | - | **net +3** (4 up / 2 down / 1 level) | best paired arm so far |

Wiring passed. Honest read: the outcomes improved (paired +3, goals against
down 8), but the receive-x table got WORSE for the fullbacks and the decisive
spread did not move. That is the flaw a football reader points out
immediately: an overlapping fullback is a DELIBERATE line break, and v1
fought it - cohesion pulled him back to the CB line every tick.

### v2 - the run-yield (the fix)

A player with a live run target is exempt from cohesion AND excluded from his
line's depth (`_line_means(team, exclude=runs.keys())`).  The line is what the
HOLDERS maintain; a runner is not part of it, and his run must not drag the
holders upfield.  Pinned by
`tests/test_line_discipline.py::test_runner_is_exempt_and_excluded_from_the_line`.

### v2 gate - `brains_v9/_gate_line_discipline_v2`

| metric | OFF | ON | v1 for comparison |
|---|---|---|---|
| receive x: LB / RB | 52.6 / 42.7 | 50.4 / 37.3 | v1 40.3 / 34.8 |
| receive x: ST / CB | 51.0 / 48.9 | 50.9 / 50.0 | spread 1.0 |
| ST-CB spread | 2.1 | 0.9 | (target >= 25) |
| standing x: CB | 23.6 | 25.8 | +1.6 |
| goals home / away | 2 / 25 | **3 / 20** | v1 7 / 17 |
| goals (both) | 3.86 | 3.29 | in band |
| shots (both) | 23.9 | 24.3 | in band |
| xG (both) | 2.77 | 2.73 | in band |
| pass completion % | 85.7 | 85.3 | v1 86.3 |
| paired GD | - | **net 0** (3 up / 3 down / 1 level) | v1 +3 |

Verdict: **keep OFF**.  The run-yield did its job - the fullback suppression
shrank from -12.3/-7.9 m to -2.2/-5.4 m - but the paired outcome edge went from
+3 to 0 (within noise at n=7), and the decisive spacing metric is still flat.

### The pattern across all five arms

The ladder (additive, base target), the forward delivery lane and the line
discipline all leave the ST-CB receive spread at 1-5 m against a 25 m target.
The shape rules move STANDING positions and can move goals conceded (25 ->
17/20 in the line arms), but the ball keeps being distributed among the men
near it.  That is consistent evidence that the binding constraint is the
passing selection and the support geometry around the carrier, not the shape
the off-ball players hold.

### What the matrix actually decides (seed 123, one match)

An earlier reading of a filtered probe suggested the matrix `decide` path ran
only 48 times a match.  That was a filter artifact (the output was filtered on
the string `forward_option`); the clean census is **1,086 decisions**:

| decisions | reason |
|---|---|
| 629 (58 %) | `RECYCLE_PASS` / `no_clear_option` — the default branch |
| 282 (26 %) | `PROGRESSIVE_PASS` |
| 62 (5.7 %) | back to keeper under pressure |
| 48 (4.4 %) | forward override over a close ball |
| 32 + 18 | panic / elite shots |
| 15 (1.4 %) | switch of play |

Two corrections follow:

1. The matrix is the dominant receiver selector, not a minority path.  The
   shape arms were not tuning a dead branch.
2. `no_clear_option` is a misnomer: it is the fall-through branch that plays
   `best_close if best_close is not None else best_far`, whether or not a good
   close option exists.  So 58 % of touches are "no specific trigger fired,
   play the best close ball" — the short-ball default the 2026-12-11 note
   already named.

The chain that keeps the receive spread flat: the far forward option exists on
~25 % of decisions, the override converts 48 of them a match, and the striker
is usually the most marked man so he loses the freedom term on the close ball.
Even perfect conversion of the 48 would not move a mean taken over all of a
striker's receptions by 14 m.  The receive spread is downstream of how often
the team reaches the final third at all (42 % of possessions reach x>65, 18 %
reach x>80 — `_diag_progression_vetoes.py`), not of the shape the off-ball men
hold.

### The sixth arm: pin the striker on the last line (2026-12-20)

The one lever left after the shape arms was the striker's own drop-to-link
run: `hold_up_target` returns `ball_x - 6` and fires whenever the ball is
outside the final third.  `PLOFA_STRIKER_PIN` floors his target at the
second-last opponent minus 1 m, with a run-speed floor so he actually arrives.
It works on the body: in-possession median x **81.6 m**, 53 % of ticks within
3 m of the line, binding 70 % of ticks.  It does NOT work on the ball:

| | pin0 | pin1 |
|---|---|---|
| ST receive x | 51.0 | 51.7 |
| ST-CB receive spread | 2.1 | 2.7 |
| LB receive x | 52.6 | 37.3 |
| goals / match | 3.86 | 2.0 |

In the pinned match 85 % of the striker's receptions still end below x = 70
(median 53.2).  The team does not pass to a striker standing 30 m from the
carrier, which is the same far-option valuation/lane finding from §7 of
`docs/POSSESSION_LADDER_2026-12-17.md`.  Full record:
`docs/STRIKER_PIN_2026-12-20.md`.  Keep OFF.  Six arms now agree that the
receive spread is a delivery/progression problem, not a standing-shape one.
