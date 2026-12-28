# Maze Chase — Runner vs. Defender Design

**Date:** 2026-12-25
**Status:** Approved by Seth 2026-12-25; five changes approved 2026-12-26 (see below)
**Repos:** game in `~/GodotProjects/maze_bots`; training in `MLProjects`
**Companion:** [`docs/rl_learning_path.md`](../../rl_learning_path.md) (algorithm track in detail)

Items marked **(C)** are Claude's calls, not Seth's decisions. Change any of them.

## Intent

Learn to implement and tune RL by writing the algorithms, then use them on a game that needs
multi-agent training, asymmetric balance and, later, learned map generation.

**Goals**
1. Seth writes the algorithms from tabular up to PPO, and matches SB3 on maze_bots.
2. A 1v1 chase where runner and defender are both learned through self-play.
3. A game whose balance can be measured and tuned.
4. Room to grow into teams and RL map generation.

**Non-goals for now:** teams, map generation, DQN/SAC **(C)**, recurrent policies, partial
observability, art. Lane Defense is parked with its branch untouched.

**Anti-goals**
- Claude writing the algorithms. Claude reviews them and helps debug on request.
- A deathmatch where the goal barely matters.
- A defender whose best strategy is standing on the goal.

## Changes approved for M2 (2026-12-26)

1. Both the `self` and `opponent` observations include a respawn countdown. Without it neither side
   can tell a respawn 2.9 s away from one 0.1 s away.
2. Runner and defender physically block each other, so a defender can hold a gap.
3. Walls stop melee as well as shots.
4. A chase that runs out of time ends as `Defended`, not `TimedOut`, because it is a real loss for
   the runner rather than a truncation.
5. Scripted defenders pick a new command every 8 physics ticks, the same reaction time as a policy.

## Approaches considered

| | What | Tradeoff |
|---|---|---|
| **A. Two tracks (chosen)** | Seth writes algorithms on toy environments while Claude builds the game | Seth reviews game code rather than writing it |
| B. Game first | Full 1v1 trained with SB3, then own PPO | Delays the learning; SB3 PPO can't mix continuous and discrete actions |
| C. Simulator first | NumPy version for all RL, ported to Godot later | Two rule sets to maintain; policies may not transfer |

A was chosen because the time goes into RL. C remains the fallback if Godot is too slow (see M1).

## The game

**Decided by Seth**
- Runners try to reach the goal; defenders try to stop them. 1v1 first, teams later.
- Runners fight back, with an attack that outranges defenders.
- A killed defender respawns after a delay. The delay is a balance knob.

**Rules**
- Runner wins by reaching the goal. Defender wins if the runner dies or time runs out.
- Runner death is permanent for the round.
- The defender respawns away from both the goal and the runner **(C)**, at a point drawn from the
  episode seed.
- Shots and melee are blocked by walls **(C)**, so cover matters.
- Players block each other.
- No friendly fire **(C)**.

**Starting numbers (C)** — all read from a config file, none hard-coded:

| | Runner | Defender |
|---|---|---|
| Health | 10 | 10 |
| Speed | 5 m/s | 5 m/s |
| Attack | ranged, 2 damage, 8 shots | melee, 4 damage, unlimited |
| Cooldown | 0.5 s, half speed during it (existing behavior) | same |
| Respawn | never | 3 s |

- Round limit: 30 s. The runner needs 5 of 8 hits for a kill; the defender needs 3.
- 3 s covers about 15 m at full speed, more than the current map's average spawn-to-goal
  distance of 9.9 m, so a kill opens a real chance to score.

**Map (C):** a new `Chase` map about the size of the current one (10 × 20 m), with a few blocks for
cover and at least two routes to the goal. Runner start, goal and defender start are sampled per
episode through the existing seeded layout system.

## What exists and what changes

**Reused:** `Health`, melee and ranged attacks, `Team`, `SpawnMarker`, round flow in
`GoalReachGame`, seeded layouts, the launcher, MLflow logging.

**Changes in maze_bots**

| Area | Today | Needed |
|---|---|---|
| Attacks | Hit only the `Enemy` group and layer, which no player is in | Hit opponents by `Team`; shots stop at walls |
| RL actions | `RLController` always sends `Action.None` | Add a binary `attack` action |
| Observations | Each controller collects every sensor in the scene | Collect only its own |
| Defender death | A player that dies ends the round if none are left | Per-team win logic and respawn |
| Hit rewards | +1 per hit | None in the chase |
| Episode end | Map resets immediately, so the final state is lost | Report outcome, timeout flag and final observation in `info` |

**Fixed agent count.** Godot's sync script lists its agents once, at startup. Dead defenders are
therefore disabled and moved, never freed. Agent order and policy name (`runner`, `defender`) stay
fixed for the process.

## RL interface

Same shapes for both roles **(C)**, though each role trains its own policy. This keeps the stock
Python wrapper's single observation space valid.

**Observation**

| Key | Contents |
|---|---|
| `rays` | 16 rays × world / enemy / trap (unchanged; enemy stays zero) |
| `goalbearing` | cos, sin, log(1 + range) (unchanged) |
| `self` | health, ammo and cooldown fractions, alive, time-left fraction, respawn countdown |
| `opponent` | cos, sin, log(1 + range), relative velocity, relative facing, health fraction, alive, respawn countdown |

- Opponents get their own sensor because 16 rays are 22.5° apart: at 5 m that leaves gaps of
  about 2 m, and a player is 0.5 m wide.
- The opponent is always visible in 1v1 **(C)**. Hiding behind walls would call for memory; add it
  later as its own experiment.

**Action:** `movement` (2 continuous), `rotation` (1 continuous), `attack` (binary). The attack
depends on role.

**Reward (C)**
- Zero-sum: +10 to the winner, −10 to the loser.
- Shaping: the existing distance term for the runner, with the opposite sign for the defender.
  Its $\gamma$ must equal the trainer's. Anneal its weight to 0.
- No step penalty, hit reward or trap penalty. Time and health already carry those costs, and hit
  rewards would encourage hunting.
- All terms are charged per decision, never per physics frame.

**Episode ends**
- Chase timeouts are true terminals, because the defender wins and time left is observed.
- On the current solo navigation task, timeouts are truncations and must be bootstrapped.
- While a defender waits to respawn, its steps count toward returns but not the policy loss.

## Python side

| Piece | Owner | Notes |
|---|---|---|
| `rl_algos/` + tests | Seth | Algorithms, buffers, networks |
| `Agent` protocol: `learn`, `predict`, `save`, `load` | Claude proposes, Seth approves | Lets SB3 and Seth's PPO run on the same env |
| `--algo {sb3,own}` in `simple_ppo_train.py`, loader in `play_model.py` | Claude | Same metric names, so curves overlay |
| Chase env wrapper | Claude | Handles mixed actions and per-policy rows; SB3's wrapper can't |
| Opponent pool, win-rate matrix | Claude | Seth writes the self-play update |

- SB3 is the baseline on the **solo navigation task only (C)**. No workaround gets built to train it
  on the chase.
- PPO choices that prepare for self-play are in §6 of the learning path: `[time, env, agent]`
  buffers with an alive mask, stored behavior log-probs, and observation/action specs per policy.

## Milestones

Weeks assume 3–4 evenings each. Each Claude milestone gets its own implementation plan.

| | Weeks | Seth | Claude | Done when |
|---|---|---|---|---|
| **M1** | 1–2 | Tabular, REINFORCE, A2C | `--speedup`, outcome and config logging, truncation, SB3 baseline | Baseline: 5 training seeds, success rate on held-out layouts |
| **M2** | 3–4 | PPO on CartPole, Pendulum, NumPy navigation | Chase rules, map, sensors, two scripted defenders | A person can play a full round against each scripted defender |
| **M3** | 5 | PPO on solo maze_bots | `--algo` switch, fixes | Success-rate difference from SB3: 95% CI within ±5 points |
| **M4** | 6–7 | Mixed-action PPO, then self-play | Env wrapper, opponent pool, evaluation | See below |
| Later | | | | Balance, then teams, then map generation; each gets its own design |

**M1 speed check**
- A fixed action sequence must give the same trajectory at 1× and at the chosen speed. If exact
  equality fails because of physics, compare success rate and episode length instead.
- Target **(C)**: 400 decisions/s per training run including updates, so 10M steps take about 7 h.
  Recorded runs manage about 155.
- If it falls short, extend Seth's NumPy navigation task into a small chase for self-play, and use
  Godot for the final evaluation.

**M2 scripted defenders:** a **chaser** that heads for the runner and attacks, and a **guard** that
stays near the goal and attacks whoever comes close. Neither may get stuck on cover.

**M4 order and pass criteria (C)**
1. Runner beats each scripted defender in ≥70% of held-out rounds.
2. Defender beats that frozen runner in ≥60%.
3. Self-play against a pool of past checkpoints. The final pair must beat the average pool member,
   shown as a full win-rate matrix rather than a single rating.

## Measuring balance

Logged from M4, tuned afterward:
- **Win rate** of trained runner vs. trained defender. Target 40–60% **(C)**, averaged over at
  least 3 training seeds.
- **Camping:** share of time the defender spends within 2 m of the goal.
- **Goal focus:** kills per round, and time from a kill to reaching the goal.

Knobs, in order: respawn delay, ammo, damage, speed, map layout. Retrain both sides after a change;
old policies only show how they cope with new numbers.

## Testing

- **C#:** pure logic (targeting, win rules, respawn choice, sensor encoding) in the fast unit suite.
  Godot-runtime tests only when Seth asks, per the repo's rule.
- **Python:** pytest under `tests/`. Rewards must sum to zero at every chase step.
- **Contract test:** observation and action shapes agree on both sides.

## Risks

| Risk | Response |
|---|---|
| Godot too slow for self-play | M1 speed check, NumPy fallback |
| Self-play cycles | Opponent pool, full win-rate matrix |
| Camping survives the ranged attack | More routes or goals, then a no-defender zone |
| Runners hunt instead of scoring | Shorter respawn, less ammo |

## Before M1 starts

- maze_bots has an uncommitted upgrade to Godot 4.8 / .NET 10 across many scene files. It needs to
  be committed first, since Claude's work would branch from the last commit and miss it.
- M1 also corrects `docs/rl_godot_project.md`, which still says PPO doesn't learn and that training
  runs faster than real time.
- The SB3 baseline uses the step penalty as committed, 0.1 **(C)**.

## Left to the builder

File layout within each repo, config format, exact map geometry, how scripted defenders avoid
obstacles, and network sizes beyond matching SB3 for the M3 comparison.
