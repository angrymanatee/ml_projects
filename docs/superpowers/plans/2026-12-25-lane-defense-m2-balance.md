# Lane Defense M2 — Balance Harness Implementation Plan

> **For agentic workers:** execute inline with superpowers:executing-plans.

**Goal:** A headless round-robin between scripted bots that prints a win-rate matrix, flags
dominant strategies, and drives a first config tuning pass.

**Architecture:** Bots stay in `Rules/Bots/`. A new `Balance/` console project owns the
tournament and report; `Rules.Tests` references it. Bot code never changes in response to
tuning results, only `default_match.json` does.

**Tech Stack:** .NET 8 (`RollForward=Major`), xUnit. No new packages.

**Spec:** `docs/superpowers/specs/2026-12-06-lane-defense-design.md` §2 (counter graph), §4
(balance harness).

## Global Constraints

- Repo `~/GodotProjects/lane_defense`, branch `m2-balance-harness`; `main` is not touched.
- Roster and economy numbers come only from JSON.
- A match is a pure function of (config, bots, seed).
- M1's six deferred review findings are out of scope.

## Decisions the spec leaves open

- **Where win *rates* come from.** Rules and simple bots are deterministic, so each pairing
  would be 0% or 100%. Each side is wrapped in a seeded `Hesitant*` policy that replaces its
  action with a noop with probability 0.25 per decision: the strategy is kept, the timing is
  perturbed.
- **Dominant** = win rate > 70% in *every* pairing against the opposing pool.
- **Extra attackers.** SwarmSpam and SapperPush join the spec's four, because §2 claims a hard
  counter for every unit type and the four-bot pool never isolates those two.

## Tuning targets (fixed before tuning)

1. No dominant strategy on either side.
2. ShootersOnly beats RunnerSpam and FlierRush (> 50%), per the §2 counter graph.
3. Every attacker loses (< 50%) to at least one defender.
4. Pool-wide defender win rate in 40–60%.

Economy knobs first; roster stats only if economy alone cannot meet the targets.

## Review Focus

1. Same seed twice gives an identical matrix, regardless of parallel scheduling. (Task 2)
2. A bot must never emit an illegal action, over whole matches. (Task 1)
3. Full board or lane: defenders noop, not throw. (Task 1)
4. Win rate exactly 70% is not flagged. (Task 2)
5. Bad CLI arguments or a bad config path exit non-zero with a message. (Task 2)

### Task 1: Bot pool

**Files:** modify `Rules/Bots/ScriptedBots.cs`; create `Rules/Bots/HesitantPolicies.cs`; test
`Rules.Tests/Bots/ScriptedBotTests.cs`.

**Produces:** (all sealed; defenders `IDefenderPolicy`, attackers `IAttackerPolicy`)
- `EconGreedyDefender`: Producers in column 0 of every lane, then ShootersOnly behavior.
- `WallsAndLancersDefender`: per lane Lancer at column 0 then Wall at column 1; lanes ordered by
  threat, i.e. summed HP of grounded units in the lane, ties by lane.
- `MixedDefender`: two Producers (col 0), then a Shooter (col 1) in every lane, then Splash (col 3),
  Wall (col 4) and Lancer (col 2) in turn; within each stage, lanes ordered by summed HP of all
  units, fliers included.
- `BrutePushAttacker`: Brutes into the lane with the least summed tower HP.
- `SwarmSpamAttacker`: Swarms, cycling lanes by decision index.
- `SapperPushAttacker`: Sappers into the lane with the most summed tower HP.
- `MixedAttacker(int seed)`: draws a uniform unit type and lane, saves for it, spawns, redraws.
- `HesitantDefender(IDefenderPolicy inner, int seed, double noopProbability)` and
  `HesitantAttacker(...)`.

- [x] Tests: each bot's opening choice; every bot pair plays a full match with no
  `ActionRejected`; probability 0 is identical to the inner bot; probability 1 is always noop.
- [x] Implement, `dotnet test` green.

### Task 2: Tournament, flags and CLI

**Files:** create `Balance/LaneDefense.Balance.csproj`, `Balance/Tournament.cs`,
`Balance/Report.cs`, `Balance/Program.cs`; modify `LaneDefense.slnx`, test csproj; test
`Rules.Tests/Balance/TournamentTests.cs`.

**Produces:**
- `WinRateMatrix(IReadOnlyList<string> Defenders, IReadOnlyList<string> Attackers, double[,] DefenderWinRates)`
  with `DominantDefenders(threshold)`, `DominantAttackers(threshold)`, `OverallDefenderWinRate`.
- `Tournament.Run(RulesTable rules, int matchesPerPairing, int baseSeed) -> WinRateMatrix`.
- CLI: `dotnet run -c Release --project Balance -- [--config PATH] [--matches N] [--seed N]`.

- [x] Tests: Review Focus 1 and 4, plus dominance on hand-built matrices for both sides.
- [x] Implement, `dotnet test` green, run on the M1 config and record the baseline matrix.

### Task 3: Tuning pass

**On hold** until the design discussion with Seth settles what to tune towards.


- [ ] Sweep economy knobs with a throwaway script outside the repo; choose the smallest change
  from M1 that meets the targets.
- [ ] Update `default_match.json` and tests that pin its values; re-pin golden matches and replace
  the M1 balance note in `GoldenMatchTests`.
- [ ] Add a test asserting the tuning targets on the default config.
- [ ] Confirm at a larger match count, with seeds not used for tuning.
- [ ] Update the spec's numbers, the README, and the results section below.

## Findings so far

Defender win rates, 200 matches per pairing, M1 config:

| Defender | RunnerSpam | BrutePush | SwarmSpam | FlierRush | SapperPush | Mixed |
|---|---:|---:|---:|---:|---:|---:|
| ShootersOnly | 10.0% | 0.0% | 1.0% | 0.0% | 100.0% | 0.5% |
| EconGreedy | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 11.5% |
| WallsAndLancers | 0.0% | 0.0% | 0.0% | 0.0% | 3.0% | 0.0% |
| Mixed | 52.0% | 0.0% | 86.0% | 100.0% | 100.0% | 8.0% |

Overall 28.0%; BrutePush and Mixed attackers are dominant.

Economy variants (100 matches per pairing, one change each):

- Defender passive 1 to 2 cr/s: overall 51%; ShootersOnly beats RunnerSpam and FlierRush at 100%.
  BrutePush still wins every match.
- Producer 0.5 to 1.0 cr/s: overall 41%; ShootersOnly unchanged. At 2.0, EconGreedy is dominant.
- Attacker ramp 2-to-6 down to 2-to-4 cr/s: overall 35%; ShootersOnly still loses to both.
- BrutePush stays dominant in 11 of the 14 variants tried, so it looks like a roster problem.
  Sappers lose nearly every match outside WallsAndLancers.
