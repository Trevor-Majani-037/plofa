# CARRIER FACING — step 1 of "vision without looking" (2026-12-01)

> **OWNER OVERRIDE 2026-12-21.** The gates below FAILED and this document's
> conclusion was "keep OFF until a retrain". The owner has promoted it anyway:
> `PLOFA_CARRIER_FACING` now defaults to the `clamp` arm (ON), with `=0` as the
> off switch. This is a watched experiment, not a validated improvement - the
> measured costs in the gate tables below still stand.

## The gap being closed

`perception._facing_angle` returns the constant attacking direction whenever
the ball is within 2 m of the player ("ball at his feet: no look target").
The **on-ball actor gate** (`perceive` → `_visible_actor` → `_is_visible`) uses
that constant, so the one player who actually makes the decision was the only
player on the pitch whose cone could not inherit his last look.

Off-ball runners already turned their heads (`perceive_offball_actors`) and
ball vision already scanned (`ball_vision._BallTrack`). What was missing was
a **held heading state** that survives into the moment of reception.

## What changed (one seam, default OFF)

1. **`ball_vision._BallTrack.facing`** — an absolute world bearing, in radians.
   It is a held state, not a per-frame function:
   - while the ball is in view and more than 2 m away, the eyes track it;
   - a scan sweep leaves the head on the bearing that found the ball, or on
     the natural check toward the last-known ball if nothing was found;
   - a ball at the feet **freezes** the heading instead of spinning to zero.
2. **`ball_vision.facing_for(position_engine, name)`** — publishes the held
   heading under the match's *position engine*, which is the object the
   decision path already holds. No new plumbing into `decide()`.
   A player who never scanned (GK, fresh substitute) gets `None`.
3. **`perception._is_visible_bearing`** — the single cone test. The legacy
   forward cone and the held heading now go through the same geometry.
4. **`perception.perceive(..., facing=None)`** — optional keyword. `None`
   keeps the existing forward cone byte-identically; a supplied bearing
   replaces it for actor visibility.
5. **`situational_decision._carrier_facing_armed()`** — `PLOFA_CARRIER_FACING=1`,
   **OFF by default**. The shipped `decide()` computes `carrier_facing` and
   passes it to `perceive` only when armed and when `PLOFA_TOKEN_SOURCE=scene`.

### Deliberate guard
`movement_ball` calls `perceive_ball` with a name/position stub that has no
DNA. A stub must not overwrite a real player's heading with a default 60/60
neck, so facing is written only when the caller has `player.dna`.

## Why the switch is off

Same discipline as `PLOFA_TEMPER` and `PLOFA_SHOT_HEAD`: one change at a time,
measured, never a silent season-wide behaviour shift. The gate is
`tools/diag/_gate_carrier_facing.py` (one process per arm, 2 fixtures, seeds
123/223). It records both the wiring (decisions that actually received a
heading, and how far it was from dead ahead) and the football outcomes
(goals, shots, xG, chances, passes, turnovers).

**No promotion until the gate is read.** If the wiring count is zero the seam
is dead and must not ship; if outcomes regress the switch stays off.

The gate uses `build_pair` (the same wiring as `tools/diag/_gate_tb_step.py`),
so its absolute shot volume is probe-level, not the season runner's ~12/team.
Only the **paired A/B difference** is meaningful, exactly as the harness note
in `AGENTS.md` requires — never read these absolutes as season-level rates.

## GATE RESULT (2026-12-01) — FAIL. Switch stays OFF.

2 fixtures, seeds 123/223. `PLOFA_CARRIER_FACING=0` vs `=1`, one process each.

| metric (mean per team) | legacy OFF | held heading ON | delta |
|---|---:|---:|---:|
| decisions given a heading | 0 | **1849** | seam is LIVE |
| — of those, >20° off forward | 0 | **571** (30.9 %) | real rotation |
| goals (both fixtures, all teams) | 6 | 2 | −4 |
| shots / team | 9.25 | 8.00 | −1.25 |
| xG / team | 1.38 | 0.83 | −0.55 |
| chances created / team | 3.25 | 2.00 | −1.25 |
| passes / team | 410.5 | 397.75 | −12.75 |
| turnovers lost / team | 58.0 | 66.0 | +8.0 |

Paired by fixture: Oxton/Natrican 1-3 → 0-1; Red Wolves/Play City 2-0 → 1-0.
Through balls 6/5 → 3/2.

**Verdict: the wiring works and the football got worse.** The held heading is
a check toward the *ball's last-known position*; when the ball arrived from
behind, the carrier inherited a backward-looking cone, so forward receivers
fell out of the sensor block and the brain — distilled on a forward cone —
had no policy for that input. This is the same distribution-shift failure as
the 2026-10-31 slots 2-3 change, now measured at match level.

The switch therefore stays off. A larger gate (7 matches) would tighten the
estimate, but with five independent metrics moving the wrong way and a clear
mechanism, there is no case for promotion.

## SECOND GATE — `clamp` arm (same day): STILL FAIL

`PLOFA_CARRIER_FACING=clamp` inherits the check but clamps it to the role's
forward cone (CAM +/-55°, ST +/-55°, GK +/-90°), so forward cannot vanish.

| metric (mean per team) | legacy OFF | raw ON | clamp ON |
|---|---:|---:|---:|
| decisions given a heading | 0 | 1849 | 792 |
| goals (all teams, 2 fixtures) | 6 | 2 | 3 |
| shots / team | 9.25 | 8.00 | 7.50 |
| xG / team | 1.38 | 0.83 | 0.87 |
| chances created / team | 3.25 | 2.00 | 3.00 |
| passes / team | 410.5 | 397.8 | 427.3 |
| turnovers lost / team | 58.0 | 66.0 | **52.5** |

The clamp repaired the diagnosed mechanism: turnovers improved (58 -> 52.5)
and passes rose (410.5 -> 427.3), and chances recovered most of the raw arm's
loss. But shots, xG and goals still fall. So the problem was never *only* the
backward cone — **any rotation of the carrier's cone is an input-distribution
shift for brains distilled on an exactly-forward cone**. The corpus contains
no held-heading examples.

**Conclusion: keep `PLOFA_CARRIER_FACING` OFF.** Promotion requires a retrain
whose corpus includes the held-heading feed (the corpus is the arbiter), not a
further tweak to the runtime. The state machinery is correct and is retained
as inert, gated code; it is a foundation for that retrain and for step 2
(actor memory), not a shippable behaviour change today.

## STEP 2 — ACTOR MEMORY (`PLOFA_ACTOR_MEMORY=1`): also FAIL, switch OFF

`perception.py` now keeps a per-observer, per-target last sighting
(`_ActorRecall`: perceived x/y, time, sigma). A man who leaves the cone is
briefly restored into the scene at his remembered position with a growing
error. Two real bugs were found and fixed during the gate:

1. **Time base** — the decision layer passes only an INTEGER match minute
   (`GameState` is an Enum, no clock), so a 4 s recall window could never
   fire (ages were 0 s or >= 60 s). The window is now 65 s: honestly
   "seen in the previous minute", not "two seconds ago".
2. **Proxy actors crash the engine** — scene lists flow into
   `event_chain._moving_player`, which reads `player.dna`. The first gate
   died with `AttributeError: SimpleNamespace has no attribute 'dna'`.
   The restore now appends the ORIGINAL actor object and serves the
   remembered position through `_PerceivedEngine` overrides.

Gate (2 fixtures, seeds 123/223, `tools/diag/_gate_actor_memory.py`):

| metric (mean per team) | legacy OFF | actor memory ON |
|---|---:|---:|
| decisions with a recall | 0 | **620** (2126 actors) |
| goals (all teams) | 6 | 4 |
| shots / team | 9.25 | 6.75 |
| xG / team | 1.38 | 0.61 |
| chances created / team | 3.25 | 2.00 |
| passes / team | 410.5 | 435.75 |
| turnovers lost / team | 58.0 | **54.5** |

Again the seam is live and again turnovers/passing improve while chance
quality collapses. The unifying explanation is the corpus contract: the v8
brains were distilled on scenes containing only actors visible in the
current frame through a forward cone. Every new perceptual state — held
heading OR remembered actors — is an input distribution the weights never
saw, and the brain spends its decision budget differently.

**Verdict: both switches stay OFF.** These are working, tested, inert
foundations for a future retrain whose corpus includes them — not shippable
behaviour changes. The next real step is not another runtime tweak; it is
feeding these states into `surrogate_collect` and distilling new brains,
then gating the retrained policy against the same baselines.

## Verification already run

- `tests/test_carrier_facing.py` — 10 tests: default off, byte-identical
  `perceive`, a scan records a heading, a ball at the feet does not erase it,
  a DNA-less stub cannot overwrite it, a held heading reveals an actor the
  forward cone hides, honest `None` fallback, determinism, cache clearing,
  and a source guard against a dead seam. All pass.
- `tests/test_scanning.py` — 7 tests pass (unchanged).
- `tests/test_ball_vision.py` — 6/6 pass.
- `tests/test_perception.py` — 0 failures.

## What this is NOT

It is a held geometric state — a number describing where the head last
pointed. It is not awareness, attention chosen by the player, or memory of
*who* was seen. Those are steps 2 and 3:

- **step 2** — actor memory store (last-seen position + time + uncertainty),
  so a player can act on something he saw two seconds ago;
- **step 3** — scanning as a decision with a real cost/benefit, so scan
  frequency becomes a selectable skill rather than a metronome.

Step 1 only gives the carrier the same *kind* of eyes the other 21 players
already had.
