# Lane Defense — Asymmetric Self-Play RTS Design

**Date:** 2026-12-06
**Status:** Approved design, pre-implementation
**Repo:** new Godot project `~/GodotProjects/lane_defense` (name provisional) + Python side
`MLProjects/rl_lanes/`

## Goal

A small, original, lane-based tower-defense RTS with two asymmetric factions — a **Defender**
that builds towers and an **Attacker** that spawns units — designed as a two-player zero-sum
self-play RL environment. Both sides are learned commander policies. Faction theme is deferred;
all entities use abstract IDs.

## Decisions

| Topic | Decision |
|---|---|
| RL role | Both sides learned, self-play |
| Agent level | Commander only; towers/units run scripted behavior |
| Map | Fixed parallel lanes, lane-locked units |
| Sim | Deterministic fixed-tick C# rules engine; Godot 3D is a view only |
| Economy | Asymmetric income |
| Win | Defender base HP vs. match timer |
| Decision structure | Simultaneous fixed cadence, masked flat-discrete actions |
| Repo | Separate Godot project (not a mode in maze_bots) |
| Theme | Abstract placeholders for now |

## 1. Core rules

All numbers are starting tunables loaded from a JSON `MatchConfig`, never hard-coded.

### Board

- $L = 5$ lanes × $C = 9$ columns. Defender base sits just below column 0; attackers spawn at
  $x = C$ and walk toward $x = 0$.
- At most one tower per cell $(\ell, c)$. Units have a continuous lane position
  $x \in [0, C]$; any number of units may share a lane or cell.

### Time

- Sim tick $\Delta t = 50$ ms (20 Hz). Commanders decide every $k = 10$ ticks (0.5 s).
- Match length $T = 300$ s → 600 decisions per side. Headless runs are not real-time capped.
- Determinism: v1 rules contain no randomness, so the full match is a function of
  `(defender actions, attacker actions)`. A replay is exactly that pair. All simulation
  quantities are integers (milli-columns, milli-credits, ticks).

### Tick phase order (fixed)

1. Apply this tick's actions (decision ticks only): defender build/sell, attacker spawn.
2. Movement: each grounded unit advances $-v\,\Delta t$ unless the cell it is entering holds a
   tower, in which case it stops at the cell boundary and is **blocked** by that tower. Fliers
   never block.
3. Attacks: towers then units, each on its own cooldown. Ties broken by stable entity ID.
4. Deaths: remove entities with HP ≤ 0; sappers that detonated are removed here.
5. Breaches: units with $x \le 0$ deal `breach_damage` to the base, pay attacker bounty, are
   removed.
6. Economy accrual.
7. Terminal check.

### Targeting

- A tower's range $r$ is measured along its own lane from its column toward the spawn side:
  it covers $x \in [c, c + r]$. It targets the in-range unit with the smallest $x$ (closest to
  the base), ties by entity ID.
- A blocked unit attacks the tower blocking it.

### Economy (integers, fixed-point where rates are fractional)

- **Defender:** passive $+1$/s; each D1 Producer adds $+0.5$/s; selling refunds 50% of cost.
  Starting bank 50.
- **Attacker:** passive income $r(t) = 2 + 4t/T$ per second. Bounty: $+50\%$ of a unit's cost
  when it breaches. Starting bank 0.

### Win condition

- Base HP $H_0 = 20$. Attacker wins when base HP reaches 0; defender wins at $t = T$. No draws.

### Reward

- Zero-sum. Terminal $\pm 1$.
- Optional shaping, issued per decision (never per tick):
  $\pm \alpha \cdot \Delta(\text{base HP}) / H_0$ over that decision window, with $\alpha$
  annealed to 0 over training.

## 2. Rosters (v1: 5 + 5)

### Defender towers

| ID | Role | Cost | HP | Attack | Notes |
|---|---|---|---|---|---|
| D1 Producer | economy | 25 | 60 | — | $+0.5$/s income |
| D2 Shooter | single-target DPS | 50 | 80 | 10 dmg / 1.0 s, range 6 | the only tower that hits fliers |
| D3 Wall | blocker | 40 | 400 | — | stalls grounded units |
| D4 Splash | AoE | 75 | 100 | 6 dmg / 1.5 s, range 2, radius 0.75 col | ground only |
| D5 Lancer | anti-armor | 100 | 100 | 60 dmg / 3.0 s, range 4 | single target, ground only |

### Attacker units

| ID | Role | Cost | HP | Speed (col/s) | Damage vs towers | Breach dmg | Notes |
|---|---|---|---|---|---|---|---|
| A1 Runner | rush | 15 | 40 | 1.2 | 4 / 1 s | 1 | cheap pressure |
| A2 Brute | tank | 60 | 300 | 0.3 | 25 / 1 s | 3 | wall-breaker |
| A3 Swarm | numbers | 40 | 5 × 15 | 0.8 | 2 / 1 s each | 1 each | one spawn = 5 bodies, staggered 0.1 col |
| A4 Flier | bypass | 45 | 50 | 0.7 | — | 2 | never blocked; damaged only by D2 |
| A5 Sapper | demolition | 50 | 70 | 0.6 | on contact: 450 to blocker, 100 to towers in adjacent cells of the same lane; dies | 2 | |

### Intended counter graph

- Runner → beaten by Shooter, Splash.
- Brute → beaten by Lancer.
- Swarm → beaten by Splash; beats Lancer (one slow single-target shot per 3 s vs. 5 bodies).
- Flier → beaten only by Shooter; punishes defenders who skip D2.
- Sapper → killed before contact by long-range Shooter/Lancer; a Wall in front of a Producer
  absorbs the 450 hit so the Producer only takes the 100 splash.

Design intent: no dominant pure strategy. Every attacker has ≥1 hard counter and every tower is
weak to ≥1 unit. The balance harness (§4) verifies this empirically.

## 3. Architecture

Godot 4.7 Mono + C#, following maze_bots conventions (GdUnit4, `scripts/export.sh`, Sync node
created only when launched with `--port=`).

### `Rules/` — pure C# engine (own `.csproj`, no Godot references)

- `MatchConfig`: roster stats, economy, board size, timing; loaded from JSON.
- `MatchState`: board, towers, units, banks, base HP, tick.
- `Step(state, defenderAction?, attackerAction?) -> StepResult { events, done, winner }` —
  mutates `state` in place following the §1 phase order.
- `ActionMask(state, side)` and `Observe(state, side)` — the RL contract is defined and tested
  at the engine level.

### `View/` — Godot scenes

- Renders `MatchState` each tick: lanes, tower/unit meshes, HP bars, banks, base HP, clock.
- Read-only over engine state. Human input produces the same `Action` type, so
  human-vs-policy needs no engine changes.

### `Rl/` — bridge

- Two `AIController`s, `policy_name` = `defender` / `attacker`, each querying the engine's
  `Observe`/`ActionMask` and submitting actions on decision ticks.
- Reward and `done` derived from `StepResult`.

### `MLProjects/rl_lanes/` — Python

- Env wrapper, masked PPO, self-play opponent pool, evaluation/ELO.
- Reuses `rl_godot` launch, process-cleanup and RunPod code by import, not by copy.

### RL contract (per side)

- **Observation:** grid tensor $[F, L, C]$, $F = 12$, same layout for both sides — per-cell tower type one-hot + HP
  fraction; per-cell unit counts by type + summed HP fraction (units binned to cells by $x$) —
  plus a side-relative scalar vector (own values first): both banks, own income rate, base HP fraction, $t/T$. Full
  observability in v1.
- **Action:** single flat discrete index with a validity mask.
  - Defender: noop + build(type ∈ 5, lane, col) + sell(lane, col):
    $|A_D| = 1 + 5LC + LC = 271$.
  - Attacker: noop + spawn(type ∈ 5, lane): $|A_A| = 1 + 5L = 26$.
  - Masked: unaffordable builds/spawns, builds on occupied cells, sells on empty cells.
- **Cadence:** both act simultaneously every $k$ ticks.

### Open items to verify before the RL milestone

- Whether the vendored godot_rl_agents supports multiple policies in one env and exposes
  action masks to its Python wrappers. If not, masking and policy routing live in `rl_lanes`.
  Verify against the vendored addon source, not from memory.
- The Godot-free engine permits a future pure-.NET headless runner for throughput; out of
  scope for v1.

## 4. Testing and balance

### Engine tests (plain `dotnet test`, no Godot runtime)

- One unit test per mechanic: blocking, flier bypass, splash radius, lancer single-target,
  sapper contact damage, swarm spawn stagger, targeting order, breach + bounty, economy accrual,
  sell refund, phase ordering.
- Property tests (FsCheck):
  - Determinism: identical action streams ⇒ identical final state hash.
  - Bank conservation: Δbank = income − spend + refunds + bounties.
  - Mask soundness: every unmasked action is accepted by `Step`; every masked one is rejected.
- Golden replays: a few hand-scripted matches with asserted winners and end states, to catch
  balance-breaking config edits.

### View/bridge

- Thin integration tests only, run on request (same policy as maze_bots).

### Balance harness

- Scripted bot pool per side. Defender: shooters-only, econ-greedy, walls+lancers, mixed.
  Attacker: runner spam, brute push, flier rush, mixed.
- Headless round-robin win-rate matrix. Flag any pure strategy that beats every opponent with
  > 70% win rate.
- The same harness later scores RL checkpoints against the scripted baselines.

## 5. Milestones

Each milestone gets its own spec → plan → implementation cycle.

1. **Engine + config + tests** — matches run between scripted bots inside `dotnet test`.
2. **Balance harness** — scripted pool, win-rate matrix, first tuning pass.
3. **Godot view + human play** — watch/replay matches; human vs. scripted.
4. **RL bridge + `rl_lanes`** — single-side training vs. a scripted opponent (sanity check).
5. **Self-play** — opponent pool, ELO, RunPod runs.

## Out of scope (v1)

Fog of war, tower/unit upgrades, hero units, faction theme and art, non-rectangular maps,
pure-.NET headless runner.
