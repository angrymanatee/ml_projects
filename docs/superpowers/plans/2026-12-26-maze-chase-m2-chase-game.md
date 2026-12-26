# Maze Chase M2 — Chase Game Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A 1v1 runner-vs-defender game in maze_bots that a person can play against two scripted defenders, and that exposes both roles as RL agents.

**Architecture:** A new `ChaseGame` sits beside `GoalReachGame` and reuses its round flow, players and seeded layouts. Role stats come from a config file. Rules, sampling, encodings and pathfinding are pure C# covered by the fast suite; nodes only connect them. The solo game must stay bit-identical, which is checked by retraining baseline seed 0.

**Tech Stack:** Godot 4.8 Mono, C# / .NET 10, GDScript, GdUnit4; Python 3.14, godot-rl 0.8.2, typer, pytest.

**Spec:** `docs/superpowers/specs/2026-12-25-maze-chase-design.md` (milestone M2)

## Changes to the design

Approved by Seth on 2026-12-26. Task 7 copies them into the design doc.

| | Change | Why |
|---|---|---|
| 1 | Add a respawn countdown to both the `self` and `opponent` observations | A runner that gets a kill has 3 s to score. Without the countdown neither side can tell 2.9 s from 0.1 s, which is the partial observability the design rules out |
| 2 | Runner and defender physically block each other | Today players pass through each other, so a defender could not hold a gap |
| 3 | Walls stop melee as well as shots | The melee box reaches 1.25 m and walls are 0.5 m thick |
| 4 | New result `Defended` for a chase timeout | `TimedOut` is reported as a truncation. In the chase, running out of time is a real loss for the runner |
| 5 | Scripted defenders pick a new command every 8 physics ticks | Same reaction time as a policy |

## Global Constraints

- maze_bots work goes on branch `m2-chase` in a worktree cut from `main` (`8143f93` or later). MLProjects work goes on branch `m2-chase` in its own worktree too. Seth works in both main checkouts, so never edit, build or switch branches there. No pushes or merges without Seth's OK.
- C#: `namespace MazeBots;`. Tests touching Godot types get `[RequireGodotRuntime]` and `[TestCategory("Integration")]`.
- Fast suite: `dotnet test MazeBots.csproj`. Integration suite (~20 s): `GODOT_BIN=/Applications/Godot_mono.app/Contents/MacOS/Godot dotnet test MazeBots.csproj --settings integration.runsettings`. Seth approved running the integration suite for this plan on 2026-12-26. Never run two Godot test runs at once.
- Every gameplay `Timer` uses `process_callback = 0`.
- Rewards are charged per decision, never per physics frame.
- `GoStraight` and `GoStraightTrap` keep their observations, actions, rewards and layouts exactly. In particular they get no `attack` action, because SB3 can't mix continuous and discrete actions.
- Starting numbers, in `configs/chase.cfg`: health 10 / 10; speed 5 m/s / 5 m/s; runner ranged, 2 damage, 8 shots; defender melee, 4 damage; cooldown 0.5 s at half speed; respawn 3 s; round 30 s; win reward ±10.
- `Team.A` is the runner and `Team.B` the defender. Agent order is runner, defender. Policy names are `runner` and `defender`.
- Python: type hints and docstrings on public functions. Use the `precommit-check` skill before each MLProjects commit.
- RL algorithms, the chase env wrapper, the opponent pool, shaping-weight annealing and trainer flags are out of scope (M3 and M4).

## Findings that shape this plan

- **Shots can start on the far side of a wall.** The muzzle is 0.75 m ahead of the player's centre, so a player touching a 0.5 m wall fires from its far face.
- **Shots appear at the world origin first.** `BasicRangedAttack` adds the projectile to the tree and then positions it. The spike trap once had this bug with players.
- **Shots outlive the round.** They are children of the current scene, so one in flight at a reset could hit someone in the next episode.
- **The goal accepts anyone.** `GoalReachGame` would record a win when the defender steps on it.
- **Any death ends the episode.** `Player` tells its controller the game is over before the game has decided anything.
- **Sensors are shared.** `RLController` reads every sensor in the scene, so two agents would overwrite each other's observations.
- **Short walls float.** `Wall.tscn` fixes the box centre at y = 1.5. A 1.2 m block must sit at y = −0.9, or shots and rays pass underneath.
- **The HUD subscribes again every round.** Its handler count grows for the life of the process.
- **Stopping the countdown zeroes it.** `EndRound` stops the timer before the final observation is captured, so time left would always read 0 there.

## Review Focus

1. A held attack must hurt a stationary target once per swing, every swing. (Task 1)
2. A kill during a physics callback, or both players dying in the same tick, must end or continue the round exactly once. (Tasks 2 and 4)
3. A respawn when no sampled point is far enough from both goal and runner must still happen. (Task 3)
4. A mistyped `--runner`, `--defender` or `--chase-config` must stop the game, not silently play something else. (Task 4)
5. Scripted defenders must reach a runner who is hugging a block or standing in a corner. (Task 6)

## Files (maze_bots unless noted)

| File | Responsibility |
|---|---|
| `player/attacks/Hits.cs` (new) | Who may hit whom; wall check |
| `player/RoleStats.cs`, `game/ChaseConfig.cs`, `configs/chase.cfg` (new) | Tunable numbers |
| `player/Player.cs` | Role stats, death without ending the round, revive |
| `maps/LayoutSampler.cs`, `LayoutSpec.cs`, `LayoutSample.cs`, `MapBase.cs` | Obstacles, defender start, respawn points |
| `game/ChaseGame.cs/.tscn`, `game/ControllerSelection.cs`, `maps/Chase.cs/.tscn`, `configs/layout_Chase.cfg`, `configs/layout_Chase_eval.cfg` (new) | Rules, who controls whom, map |
| `player/controllers/sensors/SelfSensor.cs`, `OpponentSensor.cs`; `RunnerRLController.tscn`, `DefenderRLController.tscn` (new) | RL agents |
| `game/ChaseNavigator.cs`, `player/controllers/ScriptedController.cs`, `ChaserController`, `GuardController` (`.cs/.tscn`, new) | Scripted defenders |
| `scripts/play_chase.sh` (new) | Play against a defender |
| MLProjects `rl_godot/chase_check.py` (new) | Contract check over the real bridge |

---

### Task 1: Attacks hit opponents and stop at walls

**Files:**
- Create: `player/attacks/Hits.cs`; Test: `tests/HitsTests.cs`
- Modify: `player/attacks/{IDamageable,BasicMeleeAttack,BasicRangedAttack,Projectile}.cs`, `BasicMeleeAttack.tscn`, `Projectile.tscn`, `player/Player.cs`; Tests: `BasicMeleeAttackTests`, `BasicRangedAttackTests`, `ProjectileTests`

**Interfaces:**
- Produces: `static bool Hits.AreOpponents(Team attacker, Team target)`; `static bool Hits.WallBetween(Node3D from, Vector3 start, Vector3 end)`; `Team IDamageable.Team { get; }`; `Player.Team` becomes an exported property; `Team Projectile.Team`; projectiles join group `projectile`; `void Projectile.Cancel()`.

- [ ] **Step 1: Write the failing fast tests**

```csharp
[TestCase(Team.A, Team.B, true)]
[TestCase(Team.A, Team.A, false)]
[TestCase(Team.A, Team.NEUTRAL, false)]
[TestCase(Team.None, Team.B, false)]
public void AreOpponents_OnlyAcrossPlayingTeams(Team attacker, Team target, bool expected) =>
    AssertThat(Hits.AreOpponents(attacker, target)).IsEqual(expected);
```

- [ ] **Step 2: Write the failing integration tests.** Replace the `"Enemy"` group cases with team cases.
  - `Projectile_HitsOpponent_ThenIsFreed`, `Projectile_PassesThroughTeammate`
  - `Projectile_IsStoppedByWall`: a wall between shooter and target; target health unchanged, projectile freed
  - `Shot_FromAgainstAWall_DoesNotAppearBeyondIt`: player touching a 0.5 m wall, opponent 1 m behind it; health unchanged, ammo spent
  - `Projectile_EntersTheTreeAtTheMuzzle`: position on `TreeEntered` equals the muzzle, not the origin
  - `Melee_HeldAgainstAStationaryTarget_HitsOncePerSwing`: 2 s of swings at 0.5 s; damage equals 4 swings
  - `Melee_TargetLeavingAndReturningInOneSwing_IsHitOnce`
  - `Melee_ThroughAWall_DoesNothing`
- [ ] **Step 3:** Fast suite. Expected: build fails, `Hits` not found.
- [ ] **Step 4: Implement**
  - `AreOpponents`: both teams in A–D and different.
  - `WallBetween`: ray on layer 1 using `DirectSpaceState`.
  - Masks: projectile 3 (world + player), melee area 2 (player).
  - `BasicRangedAttack` sets team, damage and transform before `AddChild`. If `WallBetween(player centre, muzzle)`, it spends the ammo and spawns nothing.
  - `BasicMeleeAttack` keeps a set of targets hit this swing, cleared in `Run()`, and checks `WallBetween` per target. If toggling `Monitoring` misses a target that never left the box, read `GetOverlappingBodies()` on each physics tick of the swing instead of using the signal.
  - `Projectile.Cancel()` ignores later contacts and queues itself free.
- [ ] **Step 5:** Fast and integration suites. Expected: all pass.
- [ ] **Step 6: Commit** `Hit opponents by team and stop attacks at walls`

### Task 2: Roles, death and revival

**Files:**
- Create: `player/RoleStats.cs`, `game/ChaseConfig.cs`, `configs/chase.cfg`; Test: `tests/ChaseConfigTests.cs`
- Modify: `player/Player.cs`, `player/Player.tscn`, `player/attacks/BasicRangedAttack.cs`, `game/GoalReachGame.cs`; Tests: `PlayerTests`, `GoalReachGameTests`

**Interfaces:**
- Produces:

```csharp
public record RoleStats(float Health, float Speed, Action Attack, float Damage, int Ammo, float Cooldown);
public record ChaseConfig(RoleStats Runner, RoleStats Defender, float RoundSeconds,
    float RespawnSeconds, float RespawnMinGoalDistance, float RespawnMinRunnerDistance, float WinReward)
{ public static ChaseConfig Load(ConfigSource source); }
// Player
public bool Alive { get; }
public float HealthFraction { get; }   public float AmmoFraction { get; }   public float CooldownFraction { get; }
public void Configure(RoleStats stats);          // after AddChild, before AttachController
public void Revive(Vector3 position, float yaw); // full health and ammo, no cooldown, zero velocity
```

- [ ] **Step 1: Write the failing tests**
  - Integration, `ChaseConfig_ShippedFile_HasTheDesignNumbers`: loads `configs/chase.cfg` and asserts every number in Global Constraints, plus respawn distances of 4 m from the goal and 5 m from the runner.
  - Integration, `ChaseConfig_MissingKey_Throws`: the exception names the section and key. This file has no silent defaults.
  - `Configure_AppliesStats`, and `Configure_DisallowsTheOtherAttack`: a runner's `Action.Melee` does nothing and starts no cooldown.
  - `Death_EmitsDied_ButDoesNotEndTheControllersGame`
  - `DeadPlayer_IsInert`: hidden, `CollisionLayer` and `CollisionMask` 0, ignores commands, `Hit` returns false, does not fall, active swing cancelled.
  - `Revive_RestoresEverything`: position, yaw, layers, full health and ammo, `Alive`; a second death emits `Died` again.
  - `LivingPlayers_BlockEachOther`: two players walk into each other and stay at least 0.45 m apart.
  - `GoalReachGame`: `Death_StillReportsDiedToTheController`, with the controller's info outcome `Died`.
- [ ] **Step 2:** Fast suite. Expected: build fails, `RoleStats` not found.
- [ ] **Step 3: Implement**
  - Remove the `OnGameEnded(Died)` call from `Player`. `GoalReachGame.OnPlayerDied` makes that call for the dead player first, so solo behaviour and order are unchanged.
  - `Player.tscn` `collision_mask` becomes 7, adding the player layer.
  - Change layers directly, but set the melee area's `Monitoring` with `SetDeferred`, since deaths happen inside physics callbacks.
  - An unconfigured player (solo maps) keeps today's exports and both attacks.
- [ ] **Step 4:** Both suites. Expected: all pass.
- [ ] **Step 5: Commit** `Add role stats and let players die without ending the round`

### Task 3: Layouts with cover, a defender and respawn points

**Files:**
- Modify: `maps/{LayoutSampler,LayoutSpec,LayoutSample,MapBase}.cs`, `game/GameRunnerBase.cs`; Tests: `LayoutSamplerTests`, `LayoutSpecTests`, `MapBaseTests`

**Interfaces:**
- Produces:
  - `LayoutSpec`: `Rect2[] Obstacles` (XZ, default empty), `float SpawnClearance`, `float GoalClearance`, `bool RandomizeDefender`, `Aabb DefenderArea`, `float MinDefenderRunnerDistance`, `float MinDefenderGoalDistance`
  - `LayoutSample`: `Vector3? DefenderPosition`, `float DefenderYaw`
  - `static Vector3 LayoutSampler.SampleRespawn(Random rng, LayoutSpec spec, Vector3 goal, Vector3 runner, float minGoalDistance, float minRunnerDistance)`
  - `static bool LayoutSampler.IsClear(Vector3 point, Rect2[] obstacles, float clearance)`
  - `int GameRunnerBase.EpisodeSeed { get; set; }`, set by `MapBase` before every `Game.Reset()`

- [ ] **Step 1: Pin today's layouts.** Add `Sample_ExistingMaps_AreUnchanged`: for `DeriveSeed(0, 0..4)` and `DeriveSeed(10000, 0..4)` with the `layout_GoStraightTrap.cfg` values, assert goal, spawn, yaw and trap to 1e-6. Fill in the numbers by printing them from the current code. Run it. Expected: PASS before anything changes. The recorded baseline depends on this staying green.
- [ ] **Step 2: Write the failing fast tests**, each over 2,000 seeds with the Task 4 blocks:
  - `Sample_NothingOverlapsCover`: runner and defender ≥ 0.5 m from every block, goal ≥ 0.75 m
  - `Sample_RespectsAllDistances`: runner–goal ≥ 6, defender–runner ≥ 5, defender–goal ≥ 3
  - `SampleRespawn_IsClearAndFarEnough`: ≥ 4 m from the goal and ≥ 5 m from the runner
  - `SampleRespawn_WhenImpossible_ReturnsTheBestClearPoint`: minimum distances of 50 m; returns without throwing, clear of cover, maximizing the smaller of (distance − minimum) over the attempts
  - `SampleRespawn_SameSeed_SamePoint`
- [ ] **Step 3:** Fast suite. Expected: build fails on the missing members.
- [ ] **Step 4: Implement**
  - Draw order stays goal, spawn, yaw, trap, then defender position and defender yaw. With no obstacles no extra number may be drawn.
  - `MapBase` builds `Obstacles` from `Wall` nodes under a terrain child named `Cover`. The runner marker is the `Team.A` one and the defender marker the `Team.B` one; maps without a defender are unaffected.
  - Compute the episode seed on every reset, whether or not layouts are randomized, and pass it to the game.
- [ ] **Step 5:** Both suites. Expected: all pass, including Step 1's test untouched.
- [ ] **Step 6: Commit** `Sample layouts around cover and place a defender`

### Task 4: Chase rules and map

**Files:**
- Create: `game/ChaseGame.cs`, `game/ChaseGame.tscn`, `game/ControllerSelection.cs`, `maps/Chase.cs`, `maps/Chase.tscn`, `configs/layout_Chase.cfg`, `configs/layout_Chase_eval.cfg`; Tests: `tests/ControllerSelectionTests.cs`, `tests/ChaseGameTests.cs`
- Modify: `game/GameRunnerBase.cs`, `game/EpisodeOutcome.cs`, `ui/HUD.cs`; Tests: `EpisodeOutcomeTests`, `HUDTests`

**Interfaces:**
- Consumes: `ChaseConfig`, `Player.Configure/Revive/Alive`, `SampleRespawn`, `EpisodeSeed`, group `projectile`.
- Produces:
  - `GameResult.Defended`; `EpisodeOutcome.IsTimeLimit(Defended)` is false
  - `ChaseGame`: `Player Runner`, `Player Defender`, `float TimeFraction`, `float RespawnFraction` (1 at death, falling to 0 at respawn, 0 while alive), signal `RoundReady`, emitted at the end of every `Reset()`
  - `static string ControllerSelection.Resolve(IEnumerable<string> userArgs, string role, bool clientAttached)` returning a scene path; throws `ArgumentException` listing the valid names
  - `virtual void GameRunnerBase.ConfigurePlayer(SpawnMarker spawn, Player player)`, called between `AddChild` and `AttachController`; `virtual void GameRunnerBase.OnCountdownTimeout()`

- [ ] **Step 1: Write the failing fast tests**
  - `ControllerSelection`: `--runner=` accepts `manual`, `rl`, `idle`; `--defender=` accepts `idle`, `rl`. Defaults are `rl` for both with a client attached, otherwise `manual` and `idle`. Unknown names throw. Task 6 adds `chaser` and `guard` and makes `chaser` the default defender.
  - `EpisodeOutcome.IsTimeLimit(GameResult.Defended)` is false.
- [ ] **Step 2: Write the failing integration tests** in `ChaseGameTests`
  - `RunnerReachesGoal_Won`: runner reward +10, defender −10
  - `DefenderEntersGoal_NothingHappens`
  - `RunnerDies_Died`: runner −10, defender +10
  - `TimeRunsOut_Defended`: runner −10, defender +10, `TimeLimit.truncated` false
  - `DefenderDies_RoundContinues_AndItRespawnsAfterRespawnSeconds`: same `Player` instance, clear of cover and far enough away
  - `BothDieInTheSameTick_EndsOnceAsDied`
  - `RoundEndingWhileTheDefenderIsDead_NextRoundStartsWithBothAlive`, and the old respawn timer never fires
  - `Reset_RemovesShotsInFlight`
  - `HitsGiveNoReward`
  - `TimeFraction_IsStillCorrectWhenTheRoundEnds`: read inside a `GameEnded` handler
  - `ControllersSurviveRoundsInOrder`: runner then defender, same instances after 3 rounds
  - `HUD_SubscribesOnce`: after 5 resets a round end updates the result label once
  - `Chase_CoverStopsAShot`: a shot fired through each block at the real muzzle height does no damage
- [ ] **Step 3:** Fast suite. Expected: build fails on the missing types.
- [ ] **Step 4: Implement the rules**
  - `ChaseGame._EnterTree` resolves both controller scenes before the spawn markers are ready. On `ArgumentException`, or a `ChaseConfig` error, print it and `GetTree().Quit(1)`.
  - `RespawnTimer` is one-shot with `process_callback = 0`, stopped in `Reset()`. Respawn $n$ draws from `new Random(DeriveSeed(EpisodeSeed, n))`, with $n$ starting at 1 each round.
  - `EndRound` stops the countdown after notifying players instead of before.
  - `ConfigurePlayer` applies role stats and sets both attacks' `ActionReward` to 0.
  - HUD: subscribe to the game once and to each new player per round. The result stays up as `Last round: …`, since the next round starts immediately. `Defended` reads `Defender held out`.
- [ ] **Step 5: Build the map.** `Simple.tscn` terrain (10 × 20 m) with three blocks under `Simple/Cover`, each 1.2 m high at y = −0.9:

| Block | Centre (x, z) | Size (x, z) |
|---|---|---|
| Middle | (0, 0) | 3.0 × 1.0 |
| Goal side | (−2.5, −4.5) | 2.5 × 1.0 |
| Start side | (2.5, 4.5) | 2.5 × 1.0 |

  The middle block leaves a 3.25 m gap on each side, so there are always two routes. The narrowest gap is 1.0 m, twice a player's width. Scene defaults: runner (0, 8), goal (0, −8), defender (0, −3). Layout configs: the three areas as in `layout_GoStraightTrap.cfg`, the distances from Task 3, `map = "Chase"`; the eval file is identical and relies on seeds from 10000.
- [ ] **Step 6:** Both suites. Expected: all pass.
- [ ] **Step 7:** Play one round against the idle defender in the worktree. Check by eye that cover sits on the floor, shots stop at it, and a kill leads to a respawn after 3 s.
- [ ] **Step 8: Commit** `Add the runner-vs-defender chase game and map`

### Task 5: RL agents for both roles

**Files:**
- Create: `player/controllers/sensors/{SelfSensor,OpponentSensor}.cs`, `player/controllers/{RunnerRLController,DefenderRLController}.tscn`; Tests: `tests/sensors/{SelfSensorTests,OpponentSensorTests}.cs`, `tests/ChaseAgentTests.cs`
- Modify: `RLController.cs`, `rl_agent.gd`, `IObservation.cs`, `rewards/DistanceShaping.cs`; Test: `RLControllerTests`

**Interfaces:**
- Consumes: `ChaseGame` members and `RoundReady` from Task 4.
- Produces, per agent:

| Key | Values |
|---|---|
| `rays` (48), `goalbearing` (3) | unchanged |
| `self` (6) | health, ammo, cooldown, alive, time left, respawn; fractions in [0, 1] |
| `opponent` (10) | cos, sin, log(1 + range); relative velocity (forward, right) ÷ 5 m/s; facing (cos, sin) in the observer's frame; health; alive; respawn |

  - Actions: `movement` (2, continuous), `rotation` (1, continuous), `attack` (discrete, size 2)
  - `static float[] OpponentSensor.Encode(Vector3 bodyOffset, Vector3 bodyRelativeVelocity, Vector3 bodyFacing, float health)`; `Action RLController.AttackAction` (export, default `None`); `Node3D DistanceShaping.Subject`, default itself

- [ ] **Step 1: Write the failing fast tests** for `Encode`: opponent dead ahead at 3 m gives (1, 0, ln 4); an opponent to the right has positive sin, matching `goalbearing`; facing the observer gives (−1, 0); closing at 5 m/s head-on gives −1 forward.
- [ ] **Step 2: Write the failing integration tests**
  - `EachAgent_SeesOnlyItsOwnSensors`: two agents at different places report different `goalbearing`
  - `SoloAgent_ObservationsAndActionsUnchanged`: keys exactly `rays`, `goalbearing`; actions exactly `movement`, `rotation`
  - `DeadOpponent_LeaksNothing`: every `opponent` value is 0 except respawn
  - `AttackAction_FiresTheRolesWeapon`, `NoAttack_DoesNothing`
  - `Rewards_SumToZeroEveryDecision`: 200 decisions of scripted movement including a kill, a respawn and a round end; |sum| < 1e-5 each time
  - `DefenderShaping_FollowsTheRunnersDistance`: the defender's own movement changes neither reward
- [ ] **Step 3:** Fast suite. Expected: build fails, `OpponentSensor` not found.
- [ ] **Step 4: Implement**
  - `CollectObservations` keeps only sensors below this controller. Order stays tree order.
  - `rl_agent.gd` declares `attack` only when the controller's `AttackAction` isn't `None`.
  - The two chase scenes contain both sensors, the ray fan, the goal bearing and `DistanceShaping`, and no `StepPenalty`. The defender's shaping uses the runner as `Subject` and the opposite sign. Its $\gamma$ stays 0.99, from `rl_config.cfg`.
  - Players are recreated each round, so sensors and shaping rebind on `RoundReady`.
  - Set `policy_name` to `runner` and `defender`.
- [ ] **Step 5:** Both suites. Expected: all pass.
- [ ] **Step 6: Commit** `Expose runner and defender as RL agents`

### Task 6: Scripted defenders

**Files:**
- Create: `game/ChaseNavigator.cs`, `player/controllers/ScriptedController.cs`, `player/controllers/{ChaserController,GuardController}.cs/.tscn`, `scripts/play_chase.sh`; Tests: `tests/ChaseNavigatorTests.cs`, `tests/ScriptedDefenderTests.cs`
- Modify: `game/ControllerSelection.cs`

**Interfaces:**
- Consumes: `LayoutSpec.Obstacles`, `ChaseGame.Runner`, `Hits.WallBetween`, `ManualController.AimToTurnRate`.
- Produces: `static Vector2 ChaseNavigator.NextWaypoint(Vector2 from, Vector2 to, Rect2[] obstacles, float clearance)`; `abstract Command ScriptedController.Decide()`, called every 8 physics ticks with the command held in between.

- [ ] **Step 1: Write the failing fast tests**
  - `ClearLine_ReturnsTheTarget`
  - `BlockedLine_GoesRoundTheShorterSide`
  - `FollowingWaypoints_AlwaysArrives`: 2,000 random clear pairs on the Chase blocks, stepping 0.67 m (8 ticks at 5 m/s) at a time; arrives within 60 steps and never enters a block
  - `TargetHuggingABlock_IsReached`, `StartHuggingABlock_Escapes`: points 0.25 m from a face and at a corner
- [ ] **Step 2: Write the failing integration tests**, each on 20 seeded layouts at 0.5 s cooldown:
  - `Chaser_KillsAnIdleRunner_OnEveryLayout` within 15 s
  - `Guard_StaysNearTheGoal_WhileTheRunnerIsFar`: within 2.5 m of the goal after 5 s, and not standing on it
  - `Guard_KillsARunnerThatStopsNearTheGoal`
  - `Guard_ReturnsAfterTheRunnerLeaves`
- [ ] **Step 3:** Fast suite. Expected: build fails, `ChaseNavigator` not found.
- [ ] **Step 4: Implement**
  - Navigator: shortest path over the corners of each block grown by `clearance` = 0.35 m (0.25 m radius plus margin), using Dijkstra on at most 14 points. Corners sit 1 cm outside the grown block so its edges stay walkable. A start or target inside a grown block is first moved to its nearest edge.
  - Shared attack rule: swing when the runner is within 1.4 m, within 30° of straight ahead, and no wall is between them. Within 1.4 m with a clear line, head straight for the runner rather than the waypoint.
  - Chaser: always head for the runner; face them once visible, otherwise face the direction of travel.
  - Guard: stand 1.5 m from the goal toward the runner. Chase while the runner is within 4 m of the goal; go back once they are beyond 5 m.
  - `scripts/play_chase.sh [chaser|guard]` starts the game with `--map=Chase`, the chosen defender, `layout_Chase.cfg` and a random `--env_seed`, and prints the controls: WASD to move, IJKL to aim, E or right-click to shoot.
- [ ] **Step 5:** Both suites. Expected: all pass.
- [ ] **Step 6: Commit** `Add chaser and guard scripted defenders`

### Task 7: Check the bridge, protect the baseline, hand over

**Files:**
- Create: `rl_godot/chase_check.py`; Test: `tests/rl_godot/test_chase_check.py`
- Modify: `docs/rl_godot_project.md`, the design doc, maze_bots `CLAUDE.md` (Godot 4.8, how to play)

**Interfaces:**
- Consumes: the agent contract from Task 5; `_GodotEnvWithUserArgs` in `rl_godot/env_launch.py`, which already supports several agents and mixed actions.
- Produces: `check_step(rewards, dones, infos) -> list[str]` and `ChaseHeuristic`, which turns toward the opponent, approaches and attacks.

- [ ] **Step 1: Write the failing tests** for `check_step`: an accepted normal step; a reported problem for rewards summing to more than 1e-5, for one agent done without the other, for an outcome outside `Won`, `Died`, `Defended`, and for `TimeLimit.truncated` being true.
- [ ] **Step 2:** `uv run pytest tests/rl_godot/test_chase_check.py`. Expected: FAIL, module not found.
- [ ] **Step 3: Implement** the CLI. It launches `Chase` with both roles as RL agents and `layout_Chase`, plays `ChaseHeuristic`, and checks agent count, policy names, observation shapes, action spaces and every step. It prints outcome counts, respawns seen and decisions/s, and exits 1 on any problem. `--compare-real-time` plays the same episodes at `--speedup 1` alongside and reports the first difference, as `speed_check` does.
- [ ] **Step 4:** Export from the worktree with `rl_godot.export_env`, then run the check for 5,000 decisions at 8 processes, and 400 decisions with `--compare-real-time`. Expected: no problems, at least one respawn, real time identical. Record decisions/s.
- [ ] **Step 5: Protect the baseline.** On the same build retrain seed 0 with the documented baseline command, experiment `GodotMazeBots_Smoke`, and evaluate it. Expected: every `heldout/*` metric equals the recorded seed 0 run exactly. If not, stop and find out why before going on.
- [ ] **Step 6:** Update the docs: how to play, the agent contract, the chase speed, the design changes above. Commit both repos.
- [ ] **Step 7:** Final review by one fresh reviewer, one round of fixes, both suites again.
- [ ] **Step 8: Hand over to Seth:** play full rounds against `chaser` and `guard`. **M2 is done when both are playable from start to finish.** Note anything that feels wrong about the numbers, but leave tuning until both sides are trained.

## Known limits

- **Shots in flight and the opponent's ammo aren't observed.** Accepted for now; revisit if training stalls.
- **A chaser never catches a runner who only flees,** because speeds are equal. That runner loses on time.
- **The scripted defenders don't dodge or lead their target.** They are opponents for early training, not a strength benchmark.
