# Lane Defense M1 — Rules Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A pure C# deterministic lane-defense rules engine, configured from JSON, with action
masks, observations, minimal scripted bots, and a test suite that plays whole matches in
`dotnet test`.

**Architecture:** A Godot-free class library `LaneDefense.Rules` owns all game state and rules;
an xUnit project `LaneDefense.Rules.Tests` exercises it. All simulation quantities are integers
(positions in milli-columns, money in milli-credits, time in ticks) so results are bit-identical
across macOS and Linux. The Godot project shell is not created in M1 (that is M3).

**Tech Stack:** .NET 8 (`net8.0`, matching maze_bots), System.Text.Json, xUnit, FsCheck.Xunit.
Add packages with `dotnet add package <name>` (latest stable at implementation time); do not
hand-pin versions.

**Spec:** `/Users/sauron/MLProjects/docs/superpowers/specs/2026-12-06-lane-defense-design.md`
(§1 core rules, §2 rosters, §3 `Rules/` and RL contract, §4 engine tests).

## Global Constraints

- Repo root: `~/GodotProjects/lane_defense` (new; `git init`, branch `main`).
- Namespace: `LaneDefense.Rules` for library code, `LaneDefense.Rules.Tests` for tests;
  file-scoped namespaces.
- `Rules/` has **no** Godot package references.
- No floating point in simulation state or rule evaluation. Floats appear only in
  `Observation` output.
- Unit conventions: 1 col = 1000 mcol; 1 credit = 1000 mc; 20 ticks/s; decision interval
  $k = 10$ ticks; $T = 300$ s = 6000 ticks.
- Board $L = 5$, $C = 9$. Base HP 20. Defender start bank 50 cr, attacker 0 cr.
- Tie-breaks always by ascending entity ID. Entity IDs are assigned from one monotonically
  increasing counter in `MatchState`.
- All roster numbers come from `default_match.json`; no roster constant appears in C# code.
- Variable names: full words (`tower`, `lane_index` style → C# `laneIndex`), no 1–3 letter names
  except loop indices over lanes/cols are still `lane`/`col`.
- Comments only for non-obvious WHY.

## Spec deltas made by this plan

Update the spec in the same commit as Task 1:
- §1 Determinism: v1 rules contain no randomness, so a replay is exactly the two action
  streams; drop "seed" from the replay tuple and from `MatchState`. (Seeds remain for bots.)
- §3 RL contract: both sides share one grid feature layout ($F = 12$, Task 6); only the scalar
  vector is side-relative (own values first).

## Review Focus

1. **Tower built on a cell that already contains grounded units** — those units are blocked
   in place immediately, not allowed to walk out. Test in Task 3.
2. **Bank exactly equal to cost** — action is legal and leaves bank at 0; bank never negative.
   Test in Task 2.
3. **Selling the tower that blocks units** — they resume walking on the next tick. Test in
   Task 3.
4. **Base HP reaches 0 on the final tick** — attacker wins (base-HP check precedes timer).
   Multiple breaches in one tick clamp base HP at 0. Test in Task 5.
5. **Swarm bodies** — each body is targeted, killed, breaches and pays bounty independently
   (bounty = 50% of per-body cost = 4 cr). Test in Task 5.

---

## File Structure

```
lane_defense/
  LaneDefense.sln
  .gitignore                         # bin/ obj/ .vs/ *.user
  README.md                          # one paragraph + build/test commands
  Rules/
    LaneDefense.Rules.csproj
    Types.cs                         # Side, TowerType, UnitType enums
    Config/
      MatchConfig.cs                 # JSON DTOs, human units
      RulesTable.cs                  # compiled integer tables + TowerStats/UnitStats
      ConfigLoader.cs                # Load/LoadDefault, ConfigException
      default_match.json             # EmbeddedResource
    State/
      Tower.cs  Unit.cs  MatchState.cs
    Actions/
      Actions.cs                     # DefenderAction, AttackerAction
      ActionCodec.cs                 # flat index <-> action
      ActionMasks.cs
    Engine/
      MatchEngine.cs                 # Tick, AdvanceDecision, phase orchestration
      ActionPhase.cs  MovementPhase.cs  CombatPhase.cs  EconomyPhase.cs
      MatchEvents.cs  StepResult.cs
    Observation/
      Observation.cs  Observer.cs
    Bots/
      Policies.cs                    # IDefenderPolicy, IAttackerPolicy
      RandomLegalPolicies.cs
      ScriptedBots.cs                # ShootersOnlyDefender, RunnerSpamAttacker
      MatchRunner.cs
  Rules.Tests/
    LaneDefense.Rules.Tests.csproj
    (one *Tests.cs per Rules file under test, same folders)
```

---

### Task 1: Repo scaffold + config loading

**Files:**
- Create: everything under `lane_defense/` root listed above except `State/`, `Actions/`,
  `Engine/`, `Observation/`, `Bots/`.
- Create: `Rules/Types.cs`, `Rules/Config/*`
- Test: `Rules.Tests/Config/ConfigLoaderTests.cs`
- Modify: spec (deltas above)

**Interfaces:**
- Produces:
  - `enum Side { Defender, Attacker }`
  - `enum TowerType { Producer, Shooter, Wall, Splash, Lancer }` (this order is the codec order)
  - `enum UnitType { Runner, Brute, Swarm, Flier, Sapper }` (codec order)
  - `sealed record TowerStats(int CostMc, int MaxHp, int Damage, int PeriodTicks, int RangeMcol, int SplashRadiusMcol, bool HitsGround, bool HitsAir, int IncomeMcPerTick)`
  - `sealed record UnitStats(int CostMc, int MaxHp, int SpeedMcolPerTick, int Damage, int PeriodTicks, int BreachDamage, int BodyCount, int SpawnStaggerMcol, bool Flying, int ContactDamage, int ContactSplashDamage)` — `CostMc` is for the whole spawn; per-body cost is `CostMc / BodyCount`.
  - `sealed class RulesTable` with `int Lanes, Cols, TicksPerSecond, DecisionIntervalTicks, TotalTicks, BaseHp; long DefenderStartBankMc, AttackerStartBankMc; int DefenderPassiveMcPerTick, AttackerIncomeBaseMcPerTick, AttackerIncomeRampMcPerTick, SellRefundPermille, BountyPermille; IReadOnlyDictionary<TowerType, TowerStats> Towers; IReadOnlyDictionary<UnitType, UnitStats> Units`
  - `static class ConfigLoader { RulesTable Load(string json); RulesTable LoadDefault(); }`
  - `sealed class ConfigException : Exception`

JSON is in human units (credits, seconds, col/s, cols); `Load` converts to integers and throws
`ConfigException` if any converted value is non-integral (e.g. a speed that is not a multiple of
0.02 col/s), any tower/unit type is missing or unknown, or any size/count/period ≤ 0.

Attacker income per tick at tick $n$: `AttackerIncomeBaseMcPerTick + AttackerIncomeRampMcPerTick * n / TotalTicks` (integer division), i.e. base 100, ramp 200 for $r(t) = 2 + 4t/T$ cr/s.

- [ ] **Step 1: Scaffold**
  `git init`, `dotnet new sln -n LaneDefense`, `dotnet new classlib -o Rules -n LaneDefense.Rules -f net8.0`, `dotnet new xunit -o Rules.Tests -n LaneDefense.Rules.Tests -f net8.0`, add both to the sln, project reference Tests → Rules, `dotnet add Rules.Tests package FsCheck.Xunit`. Delete template `Class1.cs`/`UnitTest1.cs`. Mark `default_match.json` as `EmbeddedResource`.
- [ ] **Step 2: Write failing tests** in `ConfigLoaderTests`:

```csharp
[Fact] public void LoadDefault_CompilesBoardAndTiming()
{
    var rules = ConfigLoader.LoadDefault();
    Assert.Equal((5, 9), (rules.Lanes, rules.Cols));
    Assert.Equal(20, rules.TicksPerSecond);
    Assert.Equal(10, rules.DecisionIntervalTicks);
    Assert.Equal(6000, rules.TotalTicks);
    Assert.Equal(20, rules.BaseHp);
    Assert.Equal(50_000, rules.DefenderStartBankMc);
    Assert.Equal(0, rules.AttackerStartBankMc);
    Assert.Equal(50, rules.DefenderPassiveMcPerTick);
    Assert.Equal((100, 200), (rules.AttackerIncomeBaseMcPerTick, rules.AttackerIncomeRampMcPerTick));
    Assert.Equal((500, 500), (rules.SellRefundPermille, rules.BountyPermille));
}

[Fact] public void LoadDefault_CompilesTowers()
{
    var towers = ConfigLoader.LoadDefault().Towers;
    Assert.Equal(new TowerStats(25_000, 60, 0, 1, 0, 0, false, false, 25), towers[TowerType.Producer]);
    Assert.Equal(new TowerStats(50_000, 80, 10, 20, 6000, 0, true, true, 0), towers[TowerType.Shooter]);
    Assert.Equal(new TowerStats(40_000, 400, 0, 1, 0, 0, false, false, 0), towers[TowerType.Wall]);
    Assert.Equal(new TowerStats(75_000, 100, 6, 30, 2000, 750, true, false, 0), towers[TowerType.Splash]);
    Assert.Equal(new TowerStats(100_000, 100, 60, 60, 4000, 0, true, false, 0), towers[TowerType.Lancer]);
}

[Fact] public void LoadDefault_CompilesUnits()
{
    var units = ConfigLoader.LoadDefault().Units;
    Assert.Equal(new UnitStats(15_000, 40, 60, 4, 20, 1, 1, 0, false, 0, 0), units[UnitType.Runner]);
    Assert.Equal(new UnitStats(60_000, 300, 15, 25, 20, 3, 1, 0, false, 0, 0), units[UnitType.Brute]);
    Assert.Equal(new UnitStats(40_000, 15, 40, 2, 20, 1, 5, 100, false, 0, 0), units[UnitType.Swarm]);
    Assert.Equal(new UnitStats(45_000, 50, 35, 0, 1, 2, 1, 0, true, 0, 0), units[UnitType.Flier]);
    Assert.Equal(new UnitStats(50_000, 70, 30, 0, 1, 2, 1, 0, false, 450, 100), units[UnitType.Sapper]);
}

[Theory]
[InlineData("missing_tower")]      // Lancer entry removed
[InlineData("unknown_unit")]       // extra "Dragon" entry
[InlineData("non_integral_speed")] // Runner speed 1.23 col/s
[InlineData("zero_lanes")]
public void Load_InvalidConfig_Throws(string mutation)
    => Assert.Throws<ConfigException>(() => ConfigLoader.Load(MutateDefaultJson(mutation)));
```

`MutateDefaultJson` is a private test helper that parses the embedded default with
`JsonNode` and applies the named mutation. A period of 1 tick with damage 0 is the convention
for "does not attack".

- [ ] **Step 3: Run** `dotnet test` → FAIL (types missing).
- [ ] **Step 4: Implement** `Types.cs`, `MatchConfig.cs` (DTOs mirroring the JSON), `RulesTable.cs`, `ConfigLoader.cs`, `default_match.json` with spec §1/§2 values.
- [ ] **Step 5: Run** `dotnet test` → PASS.
- [ ] **Step 6: Commit** in `lane_defense`: `Scaffold rules engine and JSON config loading`. Commit the spec deltas separately in MLProjects: `Align lane-defense spec with M1 plan decisions`.

---

### Task 2: State, actions, codec, masks, action phase

**Files:**
- Create: `State/Tower.cs`, `State/Unit.cs`, `State/MatchState.cs`, `Actions/*`, `Engine/ActionPhase.cs`, `Engine/MatchEvents.cs`
- Test: `Rules.Tests/Actions/ActionCodecTests.cs`, `Rules.Tests/Actions/ActionMasksTests.cs`, `Rules.Tests/Engine/ActionPhaseTests.cs`

**Interfaces:**
- Consumes: Task 1 types.
- Produces:
  - `sealed class Tower { int Id; TowerType Type; int Lane; int Col; int Hp; int CooldownTicks; }`
  - `sealed class Unit { int Id; UnitType Type; int Lane; int PositionMcol; int Hp; int CooldownTicks; long BodyCostMc; }`
  - `sealed class MatchState { RulesTable Rules; Tower?[,] Grid /*[lane, col]*/; List<Unit> Units /*ascending Id*/; long DefenderBankMc; long AttackerBankMc; int BaseHp; int Tick; Side? Winner; int NextEntityId; static MatchState New(RulesTable rules); IEnumerable<Tower> Towers(); }` — `Towers()` yields in ascending Id.
  - `enum DefenderActionKind { Noop, Build, Sell }`; `readonly record struct DefenderAction(DefenderActionKind Kind, TowerType Type, int Lane, int Col)` with static `Noop`.
  - `enum AttackerActionKind { Noop, Spawn }`; `readonly record struct AttackerAction(AttackerActionKind Kind, UnitType Type, int Lane)` with static `Noop`.
  - `static class ActionCodec { int DefenderActionCount(RulesTable); int AttackerActionCount(RulesTable); DefenderAction DecodeDefender(int index, RulesTable); int Encode(DefenderAction, RulesTable); AttackerAction DecodeAttacker(int index, RulesTable); int Encode(AttackerAction, RulesTable); }`
    Layout: defender `0` noop; `1 + type*L*C + lane*C + col` build; `1 + 5*L*C + lane*C + col` sell. Attacker `0` noop; `1 + type*L + lane` spawn.
  - `static class ActionMasks { bool[] Defender(MatchState); bool[] Attacker(MatchState); }`
  - `abstract record MatchEvent`; `record ActionRejected(Side Side) : MatchEvent`; `record MoneyChanged(Side Side, long DeltaMc, MoneyReason Reason) : MatchEvent`; `enum MoneyReason { Income, Build, Sell, Spawn, Bounty }`; `record TowerBuilt(int TowerId)`, `record TowerSold(int TowerId)`, `record UnitSpawned(int UnitId)` (all `: MatchEvent`).
  - `internal static class ActionPhase { void Apply(MatchState, DefenderAction?, AttackerAction?, List<MatchEvent>); }`

Legality: noop always; build iff cell empty and bank ≥ cost; sell iff cell occupied; spawn iff
bank ≥ cost. Illegal action → `ActionRejected`, treated as noop, no state change. Sell refunds
`cost * SellRefundPermille / 1000`. Spawn creates `BodyCount` units at
`PositionMcol = Cols*1000 + i*SpawnStaggerMcol`, `BodyCostMc = CostMc / BodyCount`. New entities
start with `CooldownTicks = 0`. Defender action is applied before attacker action.

- [ ] **Step 1: Write failing tests**

```csharp
// ActionCodecTests
[Fact] public void Counts_MatchSpec()
{ var rules = ConfigLoader.LoadDefault();
  Assert.Equal(271, ActionCodec.DefenderActionCount(rules));
  Assert.Equal(26, ActionCodec.AttackerActionCount(rules)); }
[Fact] public void Defender_RoundTripsEveryIndex()   // for i in [0,271): Encode(Decode(i)) == i
[Fact] public void Attacker_RoundTripsEveryIndex()   // for i in [0,26)
[Fact] public void Defender_KnownIndices()
{ var rules = ConfigLoader.LoadDefault();
  Assert.Equal(new DefenderAction(DefenderActionKind.Build, TowerType.Shooter, 2, 3), ActionCodec.DecodeDefender(67, rules));
  Assert.Equal(new DefenderAction(DefenderActionKind.Sell, default, 0, 0), ActionCodec.DecodeDefender(226, rules));
  Assert.Equal(new AttackerAction(AttackerActionKind.Spawn, UnitType.Flier, 4), ActionCodec.DecodeAttacker(1 + 3*5 + 4, rules)); }

// ActionMasksTests
[Fact] public void FreshMatch_DefenderCanAffordOnlyProducerShooterWall()  // bank 50: Producer, Shooter, Wall builds true on all 45 cells; Splash, Lancer false; all sells false; noop true
[Fact] public void FreshMatch_AttackerOnlyNoop()                         // bank 0
[Fact] public void BankExactlyCost_IsLegal_AndLeavesZero()                // ReviewFocus 2: attacker bank 15_000 → Runner legal; apply → bank 0, never negative
[Fact] public void OccupiedCell_BuildMaskedSellUnmasked()

// ActionPhaseTests
[Fact] public void Build_DeductsCostAndPlacesTower()
[Fact] public void Sell_RefundsHalfAndClearsCell()                        // Shooter → +25_000
[Fact] public void SwarmSpawn_CreatesFiveStaggeredBodies()                // positions 9000,9100,...,9400; BodyCostMc 8000; Hp 15
[Fact] public void IllegalAction_EmitsRejectedAndChangesNothing()
```

- [ ] **Step 2: Run** `dotnet test` → FAIL.
- [ ] **Step 3: Implement** listed files.
- [ ] **Step 4: Run** `dotnet test` → PASS.
- [ ] **Step 5: Commit** `Add match state, action codec, masks and action phase`.

---

### Task 3: Movement and blocking

**Files:**
- Create: `Engine/MovementPhase.cs`
- Test: `Rules.Tests/Engine/MovementPhaseTests.cs`

**Interfaces:**
- Consumes: `MatchState`, `Unit`, `Tower`.
- Produces: `internal static class MovementPhase { void Apply(MatchState); static Tower? BlockingTower(MatchState, Unit); }` — `BlockingTower` is reused by `CombatPhase`.

Cell of a position: `col = PositionMcol / 1000` (half-open cells; positions ≥ `Cols*1000` are
off-board, no tower). Flying units move freely, never blocked. For a grounded unit at $x$ with
next position $x' = \max(0, x - v)$, scan cells from `cell(x)` down to `cell(x')`:
- tower in `cell(x)` itself → unit stays at $x$, blocked by it (covers a tower built on top of
  units);
- first tower in a lower cell $c$ → unit moves to $x = (c+1)\cdot 1000$, blocked by it;
- none → unit moves to $x'$.

`BlockingTower(unit)` returns the tower in `cell(x)` if any, else the tower in `cell(x-1)` when
$x$ is exactly a cell boundary $(c+1)\cdot 1000$, else null. Fliers always return null.

- [ ] **Step 1: Write failing tests** (`InternalsVisibleTo` the test assembly):

```csharp
[Fact] public void Runner_AdvancesSixtyMcolPerTick()               // 9000 → 8940
[Fact] public void Runner_StopsAtBoundaryOfToweredCell()           // wall at col 5; runner at 6030 → 6000, BlockingTower = wall
[Fact] public void BlockedRunner_StaysBlocked()                    // second tick still 6000
[Fact] public void TowerBuiltOnUnitsCell_BlocksInPlace()           // ReviewFocus 1: runner at 5500, wall built at col 5 → stays 5500, blocked
[Fact] public void SellingBlocker_ReleasesNextTick()               // ReviewFocus 3: blocked at 6000, remove wall → 5940
[Fact] public void Flier_PassesOverTowers()                        // wall at col 5; flier at 6020 → 5985; BlockingTower null
[Fact] public void Position_ClampsAtZero()                         // runner at 30 → 0
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `Add unit movement and tower blocking`.

---

### Task 4: Combat and deaths

**Files:**
- Create: `Engine/CombatPhase.cs`
- Modify: `Engine/MatchEvents.cs` (add `UnitKilled(int UnitId)`, `TowerDestroyed(int TowerId)`)
- Test: `Rules.Tests/Engine/CombatPhaseTests.cs`

**Interfaces:**
- Consumes: `MovementPhase.BlockingTower`.
- Produces: `internal static class CombatPhase { void ApplyAttacks(MatchState, List<MatchEvent>); void ApplyDeaths(MatchState, List<MatchEvent>); }`

Rules:
- Every entity's `CooldownTicks` decrements by 1 (floor 0) at the start of `ApplyAttacks`.
- Towers (ascending Id) then units (ascending Id) act. An entity with `Damage > 0`, cooldown 0
  and a valid target attacks and sets cooldown to `PeriodTicks`.
- Tower targets: units in its lane with `col*1000 ≤ x ≤ col*1000 + RangeMcol`, filtered by
  `HitsGround`/`HitsAir`; pick smallest $x$, then smallest Id. Splash: primary target as above,
  then every unit in the same lane satisfying the hit filter with $|x - x_\text{primary}| \le$
  `SplashRadiusMcol` takes `Damage` (primary included once).
- Units attack only their `BlockingTower`. Sapper (`ContactDamage > 0`): on first tick it has a
  blocking tower, deals `ContactDamage` to it and `ContactSplashDamage` to towers in the same lane
  at cols `c-1` and `c+1`, then sets its own Hp to 0. Cooldown does not gate the sapper.
- Damage applies immediately (a unit killed by an earlier attacker in the same tick still takes
  no further action because entities with Hp ≤ 0 skip acting).
- `ApplyDeaths`: remove towers and units with Hp ≤ 0, emitting `TowerDestroyed`/`UnitKilled`.
  Killed units pay no bounty.

- [ ] **Step 1: Write failing tests**

```csharp
[Fact] public void Shooter_HitsNearestInRange_ThenWaitsPeriod()       // two runners at 5000/7000, shooter col 2 → runner@5000 hp 30; next 19 ticks no damage; tick 20 → 20
[Fact] public void Shooter_IgnoresUnitsBehindIt()                     // runner at 1500, shooter col 2 → no shot
[Fact] public void Shooter_RangeIsInclusive()                         // shooter col 2, runner at 8000 hit; at 8001 not
[Fact] public void Splash_HitsGroundInRadius_NotFliers()              // splash col 3; swarm bodies at 4000..4400 & flier at 4100 → all 5 bodies 15→9, flier untouched; body at 4800 (>750 from 4000) untouched
[Fact] public void Lancer_SingleTargetHeavyHit()                      // brute 300 → 240; second unit untouched
[Fact] public void OnlyShooterDamagesFlier()                          // flier in range of splash/lancer only → full hp
[Fact] public void BlockedBrute_DamagesBlocker()                      // wall 400 → 375 → after 20 more ticks 350
[Fact] public void Sapper_DetonatesOnContact()                        // walls lane 0 cols 3,4,5; sapper blocked by col 5 → col5 destroyed (400-450), col4 hp 300, col3 hp 400, sapper hp 0
[Fact] public void Sapper_WallAndProducerBehindItBothDie()            // wall col 3, producer col 2 → wall destroyed, producer destroyed (60-100); asserts spec numbers as written
```

The second sapper test pins a known spec inconsistency (§2 claims a Wall shields a Producer,
but 100 splash > 60 Producer HP). Assert what the numbers produce; the fix is a config change.

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `Add tower and unit combat with deaths`.

---

### Task 5: Breaches, economy, terminal, tick orchestration

**Files:**
- Create: `Engine/EconomyPhase.cs`, `Engine/StepResult.cs`, `Engine/MatchEngine.cs`
- Modify: `Engine/MatchEvents.cs` (add `UnitBreached(int UnitId, int Damage)`)
- Test: `Rules.Tests/Engine/MatchEngineTests.cs`

**Interfaces:**
- Consumes: all phases.
- Produces:
  - `sealed record StepResult(IReadOnlyList<MatchEvent> Events, bool Done, Side? Winner, int BaseHpBefore, int BaseHpAfter)`
  - `static class MatchEngine { StepResult Tick(MatchState, DefenderAction? defender, AttackerAction? attacker); StepResult AdvanceDecision(MatchState, DefenderAction defender, AttackerAction attacker); }`
  - `public static class EconomyPhase { internal void ApplyBreaches(MatchState, List<MatchEvent>); internal void ApplyIncome(MatchState, List<MatchEvent>); public int IncomeMcPerTick(MatchState, Side); }` — `IncomeMcPerTick` evaluates the income formula at the current `state.Tick`; `ApplyIncome` uses it and `Observer` reuses it.

`Tick` runs phases 1–7 in spec order, then increments `state.Tick`. Terminal check: `BaseHp ≤ 0`
→ `Winner = Attacker` (checked first); else `Tick == TotalTicks` → `Winner = Defender`. Calling
`Tick` on a finished match throws `InvalidOperationException`.

`AdvanceDecision` requires `state.Tick % DecisionIntervalTicks == 0` (else throws), applies the
actions on the first tick and `null` on the rest, runs up to `DecisionIntervalTicks` ticks,
stops early on done, and returns one `StepResult` concatenating events with `BaseHpBefore` from
the first tick and `BaseHpAfter` from the last.

Breach: unit with `PositionMcol == 0` after movement and Hp > 0 → base loses `BreachDamage`
(clamp at 0), attacker gains `BodyCostMc * BountyPermille / 1000`, unit removed. Income: defender
`DefenderPassiveMcPerTick + Σ producers IncomeMcPerTick`; attacker per Task 1 formula with the
pre-increment tick. Every bank change emits `MoneyChanged`.

- [ ] **Step 1: Write failing tests**

```csharp
[Fact] public void UndefendedRunner_BreachesAfterExpectedTicks()   // 9000/60 = 150 ticks → base 19, attacker gets +7_500 bounty
[Fact] public void SwarmBodies_BreachAndPayBountyIndividually()    // ReviewFocus 5: 5 breaches, base 15, bounty 5×4_000
[Fact] public void DefenderIncome_IncludesProducers()              // 2 producers → +100 mc/tick
[Fact] public void AttackerIncome_RampsWithTick()                  // tick 0 → +100; tick 3000 → +200; tick 5999 → +299
[Fact] public void MultipleBreachesClampBaseHpAtZero()             // ReviewFocus 4: base 2, two brutes breach same tick → 0, attacker wins
[Fact] public void BaseDiesOnFinalTick_AttackerWins()              // ReviewFocus 4: state.Tick = 5999, breach kills base → Winner Attacker
[Fact] public void SurvivingToTotalTicks_DefenderWins()
[Fact] public void AdvanceDecision_RunsTenTicks_AppliesActionOnce()
[Fact] public void AdvanceDecision_OffCadence_Throws()
[Fact] public void Tick_AfterDone_Throws()
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `Add breaches, economy, terminal check and tick loop`.

---

### Task 6: Observation

**Files:**
- Create: `Observation/Observation.cs`, `Observation/Observer.cs`
- Test: `Rules.Tests/Observation/ObserverTests.cs`

**Interfaces:**
- Produces:
  - `sealed record Observation(float[] Grid, float[] Scalars)` — `Grid` is row-major `[F, L, C]`, `F = 12`; `Scalars` length 5.
  - `static class Observer { const int FeatureCount = 12; Observation Observe(MatchState, Side side); }`

Grid channels: 0–4 tower type one-hot (codec order); 5 tower Hp / MaxHp; 6–10 unit count by
type in that cell; 11 Σ(unit Hp / unit MaxHp) in that cell. Unit cell = `min(PositionMcol/1000, Cols-1)`.
Scalars (side-relative): `[ownBankMc/100_000, opponentBankMc/100_000, EconomyPhase.IncomeMcPerTick(state, side)*TicksPerSecond/10_000, BaseHp/Rules.BaseHp, Tick/TotalTicks]` (banks in units of 100 cr; income in units of 10 cr/s, so defender's passive 1 cr/s → 0.1).

- [ ] **Step 1: Write failing tests**

```csharp
[Fact] public void Shapes() // Grid.Length == 12*5*9, Scalars.Length == 5
[Fact] public void TowerChannels() // shooter at (1,4), hp 40/80 → Grid[idx(1,1,4)] == 1, Grid[idx(5,1,4)] == 0.5
[Fact] public void UnitChannels_SpawnedSwarmLandsInLastCol() // fresh swarm in lane 3 → Grid[idx(8,3,8)] == 5, Grid[idx(11,3,8)] == 5
[Fact] public void Scalars_AreSideRelative() // defender bank 50cr, attacker 30cr → defender scalars[0]=0.5, [1]=0.3; attacker reversed
```

`idx(f, lane, col) = (f*L + lane)*C + col` (private helper in the test).

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `Add side-relative match observation`.

---

### Task 7: Policies, match runner, property tests

**Files:**
- Create: `Bots/Policies.cs`, `Bots/RandomLegalPolicies.cs`, `Bots/MatchRunner.cs`, `State/MatchState.cs` (add `ComputeHash`)
- Test: `Rules.Tests/Properties/EngineProperties.cs`

**Interfaces:**
- Produces:
  - `interface IDefenderPolicy { DefenderAction Act(MatchState state); }`; `interface IAttackerPolicy { AttackerAction Act(MatchState state); }` — called only on decision ticks.
  - `sealed class RandomLegalDefender(int seed) : IDefenderPolicy`; `sealed class RandomLegalAttacker(int seed) : IAttackerPolicy` — uniform over unmasked indices via `System.Random(seed)`.
  - `sealed record MatchRecord(Side Winner, int FinalTick, IReadOnlyList<int> DefenderActions, IReadOnlyList<int> AttackerActions, long FinalHash)`
  - `static class MatchRunner { MatchRecord Run(RulesTable, IDefenderPolicy, IAttackerPolicy); MatchRecord Replay(RulesTable, IReadOnlyList<int> defenderActions, IReadOnlyList<int> attackerActions); }` — actions recorded as codec indices, one per decision.
  - `long MatchState.ComputeHash()` — FNV-1a over Tick, banks, BaseHp, Winner, every tower's (Id, Type, Lane, Col, Hp, Cooldown) and every unit's (Id, Type, Lane, Position, Hp, Cooldown) in Id order.

Properties use `[Property(MaxTest = 20)]` from FsCheck.Xunit with `int` seed arguments only, so
only the attribute API of FsCheck is relied on.

- [ ] **Step 1: Write failing properties**

```csharp
[Property(MaxTest = 20)]
public bool Determinism_ReplayReproducesHash(int defenderSeed, int attackerSeed)
// Run with RandomLegal pair → Replay(actions) → FinalHash and Winner equal

[Property(MaxTest = 20)]
public bool MaskSoundness(int defenderSeed, int attackerSeed)
// Drive with RandomLegal; at each decision also pick one random MASKED index per side (if any)
// on a cloned-by-replay state: unmasked → no ActionRejected; masked → exactly one ActionRejected for that side

[Property(MaxTest = 20)]
public bool BankConservation(int defenderSeed, int attackerSeed)
// Per AdvanceDecision: Δbank(side) == Σ MoneyChanged(side).DeltaMc, and bank ≥ 0 after every tick

[Fact]
public void RandomVsRandom_AlwaysTerminatesWithinTotalTicks()
// 10 seeded matches: FinalTick ≤ 6000 and Winner set
```

Cloning for mask soundness: rebuild the state by `Replay` of the action prefix (no `Clone`
method is added — replay is the clone).

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS (all properties).
- [ ] **Step 5: Commit** `Add policies, match runner and engine property tests`.

---

### Task 8: Scripted bots and golden replays

**Files:**
- Create: `Bots/ScriptedBots.cs`
- Test: `Rules.Tests/Bots/GoldenMatchTests.cs`

**Interfaces:**
- Consumes: Task 7 interfaces and `MatchRunner`.
- Produces:
  - `sealed class ShootersOnlyDefender : IDefenderPolicy` — builds a Shooter in the lowest-index empty cell of the lane with the fewest Shooters, preferring col 0, whenever affordable; otherwise noop.
  - `sealed class RunnerSpamAttacker : IAttackerPolicy` — spawns a Runner in lane `(decisionIndex % L)` whenever affordable.
  - `sealed class FlierRushAttacker : IAttackerPolicy` — saves until it can afford a Flier, spawns it in the lane with the fewest defender Shooters (ties: lowest lane).
  - `sealed class WallsOnlyDefender : IDefenderPolicy` — builds Walls at col 0, lanes in order.

- [ ] **Step 1: Write golden tests** that assert winners, then pin exact `FinalTick` and `FinalHash` once observed:

```csharp
[Fact] public void ShootersOnly_Vs_FlierRush_DefenderWins()   // shooters hit air
[Fact] public void WallsOnly_Vs_RunnerSpam_AttackerWins()     // walls deal no damage
[Fact] public void WallsOnly_Vs_FlierRush_AttackerWins()      // fliers bypass walls
[Fact] public void ShootersOnly_Vs_RunnerSpam_PinnedOutcome() // winner + tick + hash pinned from first green run
```

For each test, assert `Winner` first. If a winner assertion fails, stop and report the observed
result rather than changing bot logic or config — it is a balance finding for M2, and the
expected winner may be wrong. Then pin `FinalTick` and `FinalHash` (regression guard against
silent rule changes; re-pinning requires a commit message saying why).

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement bots.** **Step 4: Run** → PASS; pin values; run again → PASS.
- [ ] **Step 5: Write `README.md`** (purpose, `dotnet build`, `dotnet test`, pointer to the spec).
- [ ] **Step 6: Commit** `Add scripted bots and golden match replays`.

---

## Done criteria

- `dotnet build` clean with no warnings in `Rules/`.
- `dotnet test` green: all unit tests, properties, golden replays.
- No `using Godot` anywhere; no `float`/`double` in `State/`, `Engine/`, `Actions/`.

```bash
grep -rnE "float|double|using Godot" Rules/State Rules/Engine Rules/Actions || echo clean
```
