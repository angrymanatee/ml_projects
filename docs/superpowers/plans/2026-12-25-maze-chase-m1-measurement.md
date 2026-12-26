# Maze Chase M1 — Speed, Logging and SB3 Baseline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make maze_bots training fast and measurable, then record a 5-seed SB3 PPO baseline that Seth's own PPO can be compared against.

**Architecture:** maze_bots reports how each episode ended, plus its final observation, through the bridge's existing `info` channel. A Python VecEnv wrapper turns that into the keys SB3 already understands. Speed settings are chosen by measurement, and held-out evaluation is a separate CLI that writes back to the training run.

**Tech Stack:** Godot 4.8 Mono / C# / GDScript, GdUnit4; Python 3.14, SB3 2.3.2, godot-rl 0.8.2, MLflow, typer, pytest.

**Spec:** `docs/superpowers/specs/2026-12-25-maze-chase-design.md` (milestone M1)

## Global Constraints

- **Do not start until Seth's Godot 4.8 / .NET 10 upgrade in maze_bots is committed.** Tasks 1 and 4 edit files it touches.
- maze_bots work goes on branch `m1-measurement` in its own worktree, cut from that commit. Pass the worktree as `--maze-bots-path`. MLProjects work stays on the current branch. No pushes.
- C#: `namespace MazeBots;`. Tests touching Godot types get `[RequireGodotRuntime]` and `[TestCategory("Integration")]`.
- Fast C# suite: `DOTNET_ROLL_FORWARD=Major dotnet test MazeBots.csproj`. **Integration tests are written but run only with Seth's OK.** Never run two Godot test runs at once.
- Python: type hints and docstrings on public functions, descriptive names. Use the `precommit-check` skill before each MLProjects commit.
- Training seeds stay in 0–999; held-out seeds start at 10000.
- Worker $p$ launches with `seed + p`, so training seeds must differ by at least the env count: use **0, 100, 200, 300, 400** with 32 envs.
- Step penalty stays 0.1, as committed. Rewards are not changed in this milestone.
- Speed target: 400 decisions/s per training run, updates included.

## Findings that shape this plan

- **Two timers would break under speedup.** `CountdownTimer` (in both game scenes) and `SpikeTrap/DamageTimer` run on Godot's idle callback, which fires at most once per rendered frame. With many physics ticks per frame the trap (0.05 s interval) would deal less damage. The player's timers already use the physics callback.
- **`PPO(seed=...)` crashes today.** SB3 calls `env.seed()`, and `StableBaselinesGodotEnv.seed` raises `NotImplementedError`.
- **SB3 needs only three `info` keys.** It bootstraps timeouts from `TimeLimit.truncated` + `terminal_observation`, and logs `rollout/success_rate` from `is_success`.
- **`env.reset()` does not restart the Godot episode.** `needs_reset` is set, but maze_bots never reads it. Evaluation must therefore launch fresh processes.
- **Two ways to go faster.** `--speedup=N` raises tick rate and time scale. `--fixed-fps 60` should drop real-time pacing altogether while keeping one tick per frame; the launcher supports it as `framerate`. Task 4 measures both.

## Review Focus

1. A timeout must bootstrap; reaching the goal or dying must not. (Task 2)
2. Environments that finish episodes quickly must not be over-represented in the success rate. (Task 5)
3. A mistyped `--rl-config` or `--layout-config` must fail, not silently train on defaults. (Task 3)
4. `--speedup` or `--framerate` without `--env-path` must be rejected, since there is no process to pass it to. (Task 3)
5. Trap damage and the round timer must behave the same at any speed. (Tasks 1 and 4)

## Files

| File | Responsibility |
|---|---|
| maze_bots `game/EpisodeOutcome.cs` (new) | Which results count as time limits |
| maze_bots `player/controllers/RLController.cs`, `rl_agent.gd` | Capture and hand over episode-end info |
| maze_bots `game/*.tscn`, `terrain/traps/SpikeTrap.tscn` | Physics-callback timers |
| `rl_godot/vec_env.py` (new) | Env wrapper, moved out of the trainer and extended |
| `rl_godot/simple_ppo_train.py` | Speed flags, seeding, provenance |
| `rl_godot/speed_check.py` (new) | Trajectory equivalence |
| `rl_godot/evaluation.py` (new) | Fixed-episode-count evaluation, pure Python |
| `rl_godot/evaluate_model.py` (new) | CLI: evaluate an MLflow run on held-out layouts |

---

### Task 1: Report how episodes end (maze_bots)

**Files:**
- Create: `game/EpisodeOutcome.cs`; Test: `tests/EpisodeOutcomeTests.cs`
- Modify: `player/controllers/RLController.cs`, `player/controllers/rl_agent.gd`, `game/GameRunnerBase.tscn`, `game/GoalReachGame.tscn`, `terrain/traps/SpikeTrap.tscn`
- Test: `tests/RLControllerTests.cs`, `tests/GameRunnerBaseTests.cs`, `tests/SpikeTrapTests.cs`

**Interfaces — Produces:** on the step where `done` is true, `info` is
`{"outcome": "Won"|"Died"|"TimedOut", "TimeLimit.truncated": bool, "terminal_observation": {same keys as obs}}`. On every other step it is `{}`.

- [ ] **Step 1: Write the failing unit tests**

```csharp
[TestCase] public void TimedOut_IsATimeLimit() =>
    AssertThat(EpisodeOutcome.IsTimeLimit(GameResult.TimedOut)).IsTrue();
[TestCase] public void WonAndDied_AreNotTimeLimits()
{
    AssertThat(EpisodeOutcome.IsTimeLimit(GameResult.Won)).IsFalse();
    AssertThat(EpisodeOutcome.IsTimeLimit(GameResult.Died)).IsFalse();
}
```

- [ ] **Step 2: Write the integration tests**
  - `PopInfo_AfterGameEnded_ReturnsOutcomeOnce`: after `OnGameEnded(TimedOut, null)`, the first `PopInfo()` has `outcome == "TimedOut"`, `TimeLimit.truncated == true` and a `terminal_observation` containing `rays` and `goalbearing`; the second is empty.
  - `PopInfo_KeepsFirstResult`: `OnGameEnded(Died, null)` twice, as the death path really does, still gives one `Died` info.
  - `RoundTimersUsePhysicsCallback`: `CountdownTimer` and `DamageTimer` have `ProcessCallback == Timer.TimerProcessCallback.Physics`.
- [ ] **Step 3: Run the fast suite.** Expected: build fails, `EpisodeOutcome` not defined.
- [ ] **Step 4: Implement**
  - `public static class EpisodeOutcome { public static bool IsTimeLimit(GameResult result); }`
  - `RLController.OnGameEnded` builds the info dictionary immediately, because `MapBase` resets the round synchronously right after. Keep the first result if one is already pending.
  - `public Godot.Collections.Dictionary PopInfo()` returns the pending info and clears it.
  - `init_bridge` takes a fourth callable, `pop_info_func`; `rl_agent.gd` overrides `get_info()` to call it. Sync reads `get_info()` before `get_done()`, so neither may depend on the other being popped.
  - Set `process_callback = 0` on both `CountdownTimer` nodes and on `DamageTimer`.
- [ ] **Step 5: Run the fast suite.** Expected: PASS. Ask Seth before running the integration suite.
- [ ] **Step 6: Commit** — `Report episode outcome and final observation to RL clients`

### Task 2: Env wrapper with outcomes and seeding

**Files:**
- Create: `rl_godot/vec_env.py`; Test: `tests/rl_godot/test_vec_env.py`
- Modify: `rl_godot/simple_ppo_train.py`, `rl_godot/play_model.py` (imports)

**Interfaces**
- Consumes: Task 1's `info`.
- Produces: `class GodotVecEnvWrapper(VecEnvWrapper)`, replacing `Float32ObsVecEnvWrapper` everywhere. It casts observations to float32, adds `is_success: bool`, converts `terminal_observation` to `dict[str, np.ndarray]` (float32), and defines `seed(seed: int | None = None) -> list[None]`.

- [ ] **Step 1: Write the failing tests** against a minimal fake `VecEnv`
  - `test_won_episode_is_success`: `is_success is True`
  - `test_died_and_timed_out_are_not_success`: `is_success is False` for both
  - `test_terminal_observation_is_float32_arrays`
  - `test_mid_episode_info_is_untouched`: `{}` stays `{}`
  - `test_seed_does_not_reach_godot_env`: `wrapper.seed(3) == [None] * num_envs` although the inner `seed` raises
  - `test_ppo_accepts_a_seed`: `PPO("MultiInputPolicy", wrapper, seed=0)` constructs
  - `test_only_timeouts_bootstrap`: run one SB3 rollout where every env ends on the first step, with `predict_values` patched to return 1.0, raw reward 0 and `gamma=0.99`. The buffered reward is 0.99 for `TimedOut` and 0.0 for `Won` and `Died`.
- [ ] **Step 2: Run** `uv run pytest tests/rl_godot/test_vec_env.py -v`. Expected: FAIL, module not found.
- [ ] **Step 3: Implement** the wrapper. `seed` is a no-op because Godot takes its seed at launch; say so in the docstring.
- [ ] **Step 4: Run** `uv run pytest tests/rl_godot -v`. Expected: PASS.
- [ ] **Step 5: Commit** — `Add Godot env wrapper with outcomes and seeding`

### Task 3: Trainer flags and provenance

**Files:**
- Modify: `rl_godot/simple_ppo_train.py`, `common/git.py`
- Test: `tests/rl_godot/test_simple_ppo_train.py`, create `tests/common/test_git.py`

**Interfaces — Produces**
- `--speedup INT` and `--framerate INT`, both default unset, passed to `StableBaselinesGodotEnv`.
- `--seed` also seeds PPO.
- `config_digest(maze_bots_path: Path, config: str) -> str`, replacing `_layout_config_digest`.
- `require_config_exists(maze_bots_path: Path, config: str | None, flag: str) -> None`
- `get_sha(short: bool = True, repo: Path | None = None) -> str`; `is_dirty` gains the same `repo` parameter.
- New MLflow params: `map`, `rl_config`, `rl_config_sha256`, `speedup`, `framerate`, `maze_bots_sha`.

- [ ] **Step 1: Write the failing tests**
  - `test_speed_flags_reach_the_env_constructor`: 8 and 60 arrive as `speedup` and `framerate`
  - `test_speed_flags_require_env_path`: each exits non-zero without `--env-path`
  - `test_missing_config_is_rejected`: `--rl-config typo` and `--layout-config typo` exit non-zero when `maze_bots_path/configs` exists
  - `test_missing_checkout_is_allowed`: no error when `maze_bots_path` itself is absent, as on a RunPod pod
  - `test_unset_rl_config_logs_the_default`: `rl_config == "rl_config"`, with that file's digest
  - `test_get_sha_reads_the_given_repo`: a temporary git repo's SHA, not this repo's
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** Unset map logs as `GoStraight`. Unset speed flags log as `default`. Pass `seed=seed` to `PPO`.
- [ ] **Step 4: Run** `uv run pytest tests/rl_godot tests/common -v`. Expected: PASS.
- [ ] **Step 5: Smoke run** from a fresh export, with no other training running:

```bash
uv run python -m rl_godot.simple_ppo_train --env-path <worktree>/build/macos/MazeBots --maze-bots-path <worktree> --map GoStraightTrap --layout-config layout_GoStraightTrap --parallel 4 --total-timesteps 5000 --experiment GodotMazeBots_Smoke
```

  Expected: finishes, and MLflow shows `rollout/success_rate` plus every new param. This is also the end-to-end check of Task 1.
- [ ] **Step 6: Commit** — `Log training provenance and expose Godot speed flags`

### Task 4: Choose the speed setting

**Files:**
- Create: `rl_godot/speed_check.py`; Test: `tests/rl_godot/test_speed_check.py`
- Modify: `rl_godot/simple_ppo_train.py` (defaults), `docs/rl_godot_project.md`

**Interfaces — Produces**
- `@dataclass(frozen=True) class Trajectory: observations: dict[str, np.ndarray]; rewards: np.ndarray; dones: np.ndarray`
- `record_trajectory(env: VecEnv, actions: np.ndarray) -> Trajectory`
- `first_divergence(reference: Trajectory, candidate: Trajectory, tolerance: float = 1e-4) -> int | None`
- CLI: `python -m rl_godot.speed_check --env-path PATH [--speedup N | --framerate N] [--n-steps 2000] [--seed 0]`. It records a reference at default speed and a candidate with one env each, using the same seeded random actions, and prints the first divergent step or `identical`.

- [ ] **Step 1: Write the failing tests:** identical trajectories give `None`; an observation, reward or done mismatch at step 7 gives `7`; a difference of 1e-5 gives `None`.
- [ ] **Step 2: Run them (FAIL), implement, run again (PASS).**
- [ ] **Step 3: Check that the reference repeats itself** by running the CLI with neither speed flag. If two default-speed runs diverge, exact comparison is impossible, so use the fallback in Step 5 for every candidate.
- [ ] **Step 4: Check each candidate:** `--framerate 60`, `--speedup 8`, `--speedup 32`.
- [ ] **Step 5: Fallback for a candidate that isn't identical (needs Task 5).** Evaluate one frozen policy for 320 held-out episodes at default speed and at the candidate. Accept if success rate is within 3 points and mean episode length within 5%.
- [ ] **Step 6: Measure throughput** for each accepted candidate. Train 50k steps with 32 envs and read `time/fps` from MLflow, with `--device cpu` and `--device mps`. Run one at a time.
- [ ] **Step 7: Decide.** The fastest accepted combination becomes the trainer default, applied only with `--env-path`. Record the full table in `docs/rl_godot_project.md`, including rejected settings and why. **If nothing reaches 400/s, stop and tell Seth**: the spec's fallback is to extend the NumPy navigation task.
- [ ] **Step 8: Commit** — `Run training at the fastest verified speed`

### Task 5: Held-out evaluation

**Files:**
- Create: `rl_godot/evaluation.py`, `rl_godot/evaluate_model.py`
- Test: `tests/rl_godot/test_evaluation.py`, `tests/rl_godot/test_evaluate_model.py`

**Interfaces — Produces**
- `@dataclass(frozen=True) class EpisodeRecord: env_index: int; outcome: str; episode_return: float; length: int`
- `class Policy(Protocol)`: `predict(self, observation, deterministic: bool = ...) -> tuple[np.ndarray, Any]`. SB3 models satisfy it, and Seth's PPO will too.
- `evaluate_policy(env: VecEnv, policy: Policy, episodes_per_env: int) -> list[EpisodeRecord]`
- `summarize(records: list[EpisodeRecord]) -> dict[str, float]` with keys `success_rate`, `death_rate`, `timeout_rate`, `mean_return`, `mean_length`, `mean_length_won` (left out when nothing was won), `num_episodes`.
- CLI: `python -m rl_godot.evaluate_model --run-id ID --env-path PATH [--seed 10000] [--parallel 32] [--episodes-per-env 10]`, plus the trainer's map, config, device and speed options.

- [ ] **Step 1: Write the failing tests** with a fake env whose workers have different episode lengths
  - `test_each_env_contributes_equally`: with lengths 2 and 20 and `episodes_per_env=3`, each env gives exactly 3 records. Stopping after a fixed step count would over-count short episodes.
  - `test_summary_rates_sum_to_one`
  - `test_no_wins_omits_mean_length_won`
  - `test_policy_is_called_deterministically`
  - `test_metrics_go_to_the_training_run`: metrics are logged to `--run-id` as `heldout/<key>` and no new run is created
  - `test_training_seed_band_is_rejected`: `--seed 999` exits non-zero
- [ ] **Step 2: Run them (FAIL), implement, run again (PASS).** Reuse `resolve_model_path` from `play_model.py`. Read returns and lengths from `VecMonitor`'s `info["episode"]`.
- [ ] **Step 3: Evaluate the Task 3 smoke run.** Expected: 320 episodes, and `heldout/*` metrics on that run.
- [ ] **Step 4: Commit** — `Add held-out policy evaluation`

### Task 6: SB3 baseline and docs

**Files:** Modify `docs/rl_godot_project.md`, `CLAUDE.md` (stale PyTorch version only)

- [ ] **Step 1: Export once** from a committed maze_bots worktree, so `maze_bots_sha` has no `-dirty` suffix.
- [ ] **Step 2: Train five seeds, one after another, in the background:**

```bash
for seed in 0 100 200 300 400; do uv run python -m rl_godot.simple_ppo_train --no-build --env-path <worktree>/build/macos/MazeBots --maze-bots-path <worktree> --map GoStraightTrap --layout-config layout_GoStraightTrap --parallel 32 --n-steps 64 --total-timesteps 200000 --seed $seed --experiment GodotMazeBots_Baseline --run-name sb3-baseline-seed$seed || break; done
```

  About 42 minutes in total at 400 steps/s, or 1.8 hours at the old speed.
- [ ] **Step 3: Evaluate each run** with `evaluate_model`, `--layout-config layout_GoStraightTrap_eval` and the default seed 10000, so every policy sees the same held-out layouts.
- [ ] **Step 4: Check the results.** All five runs have 320 held-out episodes and share the same config digests, maze_bots SHA and speed settings. If mean success is below 80%, report that to Seth before calling this a baseline.
- [ ] **Step 5: Update `docs/rl_godot_project.md`**
  - Add a baseline table: success, death and timeout rate, mean return and mean winning length per seed, plus mean and standard deviation across seeds.
  - Add the exact commands, so Seth's PPO can be run under the same conditions.
  - Correct the claims that PPO doesn't learn and that leaving `--speedup` unset runs as fast as possible. The same speed claim is in `play_model.py`'s `--speedup` help.
  - Describe the new flags, `info` keys and evaluation CLI. Update the Godot version to 4.8.
- [ ] **Step 6: Commit** — `Record SB3 baseline on maze_bots`
- [ ] **Step 7: Ask Seth** whether to merge `m1-measurement` into maze_bots `main`.

## Done when

- The trainer runs at the fastest setting shown to preserve behavior, with throughput recorded.
- Every run logs outcomes and enough provenance to reproduce it.
- Five baseline seeds have held-out success rates in MLflow and in the project doc.

**Known limitation:** `DistanceShaping` pays nothing on an episode's last step, so a bootstrapped timeout misses one shaping term of at most about one step's travel. Fixing it would change the reward, so it stays as is, equally for SB3 and Seth's PPO.
