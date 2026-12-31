# Persistent Player Z + Visual Skeleton Plan

Status: design note only (no engine code changed).  
Date: 2026-12-28  
Context: Plofa is a stats-first sim (matches are not watched/controlled). The goal is more realistic outcomes via 3D, and (later) a human-skeleton visual layer for personal joy, even if it adds no stat value.

## 1. Goal

Add **full persistent player vertical state (`z`)** on top of the existing 2D match sim, while keeping the sim deterministic and stats-first. Later, drive a **visual human skeleton/mesh** from the authoritative sim state. The visual layer is non-authoritative and optional.

## 2. Non-goals

- Not a playable game, not a live 3D match viewer requirement.
- Not a MuJoCo/PyBullet replacement of the match engine.
- Not ragdoll/actuated human-body physics as the core sim.
- Not "mesh physics" and not making visuals affect outcomes.

## 3. Invariants (must keep)

- **One authoritative player state** (no parallel position truth). Today: 2D `x,y` in `position_engine` / kinematics.
- **Deterministic** given seed + inputs (A/B friendly).
- **One process per match** for A/B/gates; no OS threads for match logic.
- **Stats-first / calibrated**: changes land only behind flags and measured gates.
- **Ground play stays mostly 2D**; `z` is used where it matters.

## 4. Current state (code reality)

- Players are 2D: `physics/player_motion.KinematicState` has `x,y,vx,vy` (no `z`). `position_engine.PlayerSpatialState` tracks `current_x/y`, `home_x/y`, `velocity_x/y`.
- Possession physics is 2D for players: `possession_physics.PhysPlayer` has `x,y,vx,vy`; `MotionSnapshot` stores player `x,y` but already stores `ball_z`.
- Ball already has vertical motion: `physics/ball_physics.py` models `z(t)=z0 + vz*t - 0.5*g*t^2`, apex, landing, `Trajectory.position_at() -> (x,y,z)`, `GOAL_HEIGHT_M=2.44`.
- Aerial/height logic exists but is implicit/pointwise: `jump_height`, `standing_reach`, `vertical_reach_total`, GK dive extensions in `possession_physics.py`; `event_chain.py` carries `ball_z` for some aerial/clearance/shot paths.

This means the engine is "2D players on a 2D pitch with 3D ball/goal" today.

## 5. Target model

### 5.1 Authoritative player state (persistent)

Extend the kinematic player state (conceptually):

```text
KinematicState / player spatial state
  x, y, z
  vx, vy, vz
  grounded: bool
  vertical_mode: enum (grounded, jump_takeoff, airborne, landing, dive, fallen)  # minimal set
  last_support_t: float / tick
```

Rules:
- Default `z=0, vz=0, grounded=True`.
- `z > 0` only through explicit actions (jump, dive, fall/collision result, stumble) or ball-contact resolution rules; normal run/carry is grounded.
- Gravity applies only when not grounded; landing clamps `z=0`.
- Ground movement remains the existing 2D model (same speed/turn/arrival semantics) unless an action is airborne.

### 5.2 Body representation (sim, invisible)

Use **capsules** (or a small capsule set) as the collision/reach volume. No human mesh in sim.

Minimum:
- 1 body capsule: centerline from foot-point to head-point, radius `r_body`.
- Optional later: head sphere / foot contact point / GK arm reach volume.

Derived measurements (deterministic, from DNA/role):
- standing height / head height
- standing reach
- jump apex / jump reach
- GK dive reach envelope (reuses existing reach/dive logic, made z-explicit)

### 5.3 Visual skeleton (later, non-authoritative)

Visual-only layer driven by sim state:

```text
Sim state/event  ->  Pose solver (IK/FK rules)  ->  Skeleton bones  ->  Skinned human mesh
```

- Skeleton/mesh never writes sim state.
- Can be exported offline (per event/tick snapshot) since matches are not watched live.
- Initial "skeleton" can be stick/bone debug; mesh is optional cosmetic.

## 6. Touch points (expected)

Core state/motion:
- `physics/player_motion.py`: extend `KinematicState` (`z,vz`), `advanced()`, arrival/steering rules; preserve 2D behavior when grounded.
- `position_engine.py`: extend `PlayerSpatialState` with persistent `z/vz/grounded` (and minimal vertical mode); keep `current_x/y` as authority; include z in reset/snapshots where appropriate.
- `physics/world.py`: keep pass/ball resolution API compatible; expose z-aware candidate timing only where needed.

Ball/aerial/contest:
- `physics/ball_physics.py`: already supports ball z/arc (reuse; do not redesign).
- `possession_physics.py`: make `PhysPlayer`/`MotionSnapshot` carry player `z/vz/grounded`; convert jump/heading/clearance contests from "reach vs ball_z" to explicit player-body-vs-ball z; keep current defaults behind flags.
- `event_chain.py`: shot/clearance/header/block/GK-save/deflection paths should read/write explicit player z state (many already carry `ball_z`).
- `geometry_engine.py` / duel resolution paths: only where vertical reach/contact matters.

Export/telemetry/debug:
- `exporter.py`, `plofa_export.py`, match/possession traces: add optional `pz` / `player_z` / `airborne` fields.
- brain/viz/debug tools: ignore or display z; no behavior coupling.

Visual (separate module, later):
- new `visual/` or `replay_pose/` module (name TBD): `sim_state -> pose` mapping; no imports into match logic except reading exported/state snapshots.

## 7. Phasing

### Phase 1 - Data model & compatibility (flagged, default ON)
- Add `z,vz,grounded` fields with safe defaults (`0,0,True`).
- Wire through state copy/reset/serialization.
- `=0` restores the legacy 2D path for A/B work.
- Flag: `PLOFA_PLAYER_Z` (default `1`; `PLOFA_CONTACT_Z` and `PLOFA_VISUAL_SKELETON` also default `1`).

### Phase 2 - Vertical actions (stats realism)
- Jump/land for headers/aerial duels/contests.
- GK dive/jump uses explicit z envelope.
- Shot/block/deflection/crossbar interactions use player+ball z consistently.
- Flags (examples): `PLOFA_AERIAL_Z`, `PLOFA_GK_Z`, `PLOFA_BLOCK_Z` (or one master + subflags).

### Phase 3 - Contact/fall realism (optional, careful)
- Collision outcomes can produce brief airborne/fallen states (fouls, tackles, shoulder contact) only if measured.
- High regression risk; gate separately.

### Phase 4 - Visual skeleton (no stat impact)
- Build `pose_from_state(state, event_tags)` for a human rig.
- Export skeleton pose snapshots alongside replay/events.
- Add a simple offline viewer/exporter later (optional). No engine dependency.

## 8. Gates / acceptance

For every sim-affecting phase (not visual phase):

- **Determinism:** same seed => same result (or same under flag-off identity path).
- **A/B harness:** one process per match, paired seeds.
- **Metrics:** goals, xG, shots, shot types, headers, aerial duels won/lost, blocks, GK saves, fouls/cards, clearances, offsides (must not drift accidentally).
- **No-regression rule:** no stat-system break (zero-sum duels, shot accounting invariants preserved).
- **Perf:** batch match runtime within agreed budget.

Visual phase acceptance:
- Skeleton pose export is stable/deterministic from same input.
- No imports from visual code into match engine; flag-off/absence identical.

## 9. Risks

- **Tuning shock:** aerial/shot/block outcomes move a lot once z is explicit.
- **Hidden 2D assumptions:** many systems assume ground distance only; accidental 3D distance use can break pressing/marking.
- **Complexity creep:** full articulated body physics is a different project; keep to kinematic capsules.
- **Determinism:** physics-engine integrations/platform float drift; custom kinematics is safer.
- **Scope drift:** visual-skeleton work must not become a gameplay rewrite.

## 10. Recommended decision

Adopt **custom capsule kinematics with persistent player z** for the sim, and keep the **human skeleton/mesh as a non-authoritative visual layer**. This gives the realism path for stats now and the "wearing a human skeleton" dream later, without paying the motor-control/ragdoll cost. 

(If ever explored, MuJoCo/PyBullet should be an offline sandbox for validation, not the core match engine.)
