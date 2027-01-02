# RL from scratch: basics → PPO → self-play

> Algorithm track for the [maze chase design](superpowers/specs/2026-12-25-maze-chase-design.md).
> That design takes the defaults suggested in §8, self-play before DQN/SAC,
> Claude makes the maze_bots fixes, step penalty 0.1, held-out success rate as the main metric.

## Status

**Updated 2027-01-01. Stages 0–4 are done. Next: Stage 5, PPO on maze_bots.**
Update this section whenever a stage lands. The sections below are the original plan from
2026-12-25, apart from notes marked *Update*.

| Stage | Status | Result |
|---|---|---|
| 0. Tabular | Done | `rl_algos/tabular/`: TD(0) on FrozenLake; SARSA and Q-learning on CliffWalking. TD(0) came close to the exact values, but the 0.02 bar wasn't confirmed; moved on by choice |
| 1. REINFORCE ± baseline | Done | MDP gradient within 3 s.e. of the exact one. CartPole 4/5 seeds, with and without the baseline |
| 2. A2C + GAE | Done | CartPole 5/5 in 500k steps. GAE matches the double sum |
| 3. PPO, categorical | Done | CartPole 500 on 5/5 in 200k steps |
| 4a. PPO, Gaussian: Pendulum | Done | −153 to −200 on 5/5 in 300k steps |
| 4b. PPO, Gaussian: PointNav | Done | 100% success on 5/5 in 100k steps, with mean returns within 0.03 of SB3's. Dict observations moved to Stage 5 |
| **5. PPO on maze_bots** | **Next** | The §3 gates are done. SB3 baseline to match: 98.2 ± 0.7% held-out success (see [`rl_godot_project.md`](rl_godot_project.md)) |
| 6. Self-play | Not started | |
| A. DQN, B. SAC | Optional, not started | |

**Working split:** Seth writes the algorithms. Claude reviews and debugs, and writes tests and
boilerplate when asked.

**How the code is set up** (stages 1–4)
- `rl_algos/policy_opt/reinforce.py` holds sampling, advantages, losses, evaluation and `train`.
  Each notebook defines its own policy and baseline networks and passes them in.
- A policy only needs `get_policy(obs)`, returning a torch distribution whose `log_prob` is one
  number per step (`Independent` for vector actions). `evaluate_greedy` also needs its `mode`.
- Vector envs work only with `A2C_GAE`, with or without PPO, because rollouts cut episodes short.
- `sample_episode` (single env) is discrete-only. Use a vector env for continuous actions, with
  `gym.wrappers.ClipAction` so the unclipped sample is what gets stored.
- `rl_algos/environments/point_nav.py` copies solo maze_bots' actions, goal observation, rewards and
  speeds, without walls, traps or rays. If PPO passes there and fails on maze_bots, suspect the
  environment or the adapter.
- Tune on seeds 100–104. Seeds 0–4 are for the final result.

**Learned along the way**
- Pendulum is sensitive to the policy learning rate: at 1e-3, some seeds learned and then
  collapsed (KL up to 1.8). 3e-4 passed 5/5 tuning seeds. Tanh and ReLU did equally well.
- Advantage normalization made no measurable difference on CartPole.
- 8 parallel envs sample about 3.5× faster than one. `SyncVectorEnv` beats `AsyncVectorEnv` on
  envs as cheap as CartPole.
- `torchrl` doesn't resolve with Python 3.14 and `tensordict`. `pytorchrl` is an unrelated package.

**Not built yet, and likely needed by Stage 5:** entropy bonus, gradient clipping, orthogonal
initialization, learning-rate decay, observation normalization, Dict observations and checkpoints.

## Recommendation

- **Spine: tabular → REINFORCE → A2C+GAE → PPO (discrete, then Gaussian) → PPO on maze_bots → self-play.** Each step changes one thing, and most of the code survives into PPO.
- **Value-based methods are a side branch.** Do tabular TD/Q up front, because the critic is TD. DQN, then SAC, come after your PPO works, and are optional.
- **Effort (my estimate):** 13–18 evenings to your own PPO matched against SB3 on maze_bots; +4–5 for self-play; +4–6 for the DQN/SAC branch. At 3–4 evenings/week, PPO takes about 4–5 weeks.
- **The premise "SB3 PPO isn't learning on maze_bots" looks out of date.** All 5 recorded runs climb from about −6…−10 to a mean return of 18–19 within roughly 20–50k steps (§3).
- **maze_bots' real problems are measurement and speed.** Success rate is never logged, and training almost certainly runs at real-time game speed.

## 1. Sequence

Pass rule: final greedy policy, 100 evaluation episodes per seed, on seeds not used for tuning. Thresholds are mine, anchored to the published results under the table.

| Stage | New idea | Validate on | Pass | Evenings |
|---|---|---|---|---|
| **0. Tabular + harness** | Bootstrapping; on- vs off-policy targets; seeding, logging and evaluation code reused later | FrozenLake-v1, CliffWalking-v0 | TD(0): $\lVert V-V^\pi\rVert_\infty<0.02$ against the exact solve $(I-\gamma P^\pi)^{-1}r^\pi$. Q-learning: greedy return −13 on CliffWalking, 5/5 seeds | 1–2 |
| **1. REINFORCE ± baseline** | Score-function gradient; variance as the main enemy | 2-state MDP you write, then CartPole-v1 | Gradient within 3 s.e. of the analytic one. CartPole ≥475 on 4/5 seeds in 500k steps | 2 |
| **2. A2C + GAE** | Learned critic, $\lambda$ bias/variance trade, vectorized rollouts, terminated vs truncated | CartPole-v1, 8 envs | ≥475, 5/5 seeds, 500k steps. GAE matches an $O(T^2)$ reference to 1e-6 | 2–3 |
| **3. PPO, categorical** | Reusing data off-policy; clipping; minibatch epochs | CartPole-v1 | ≥475, 5/5 seeds, 200k steps | 2–3 |
| **4. PPO, Gaussian + Dict obs** | Continuous densities, action bounds, observation scaling | Pendulum-v1, then **PointNav** (below) | Pendulum ≥ −250, 5/5 seeds, 300k steps. PointNav: ≥95% success, 5/5 seeds, and level with SB3 | 3–4 |
| **5. PPO on maze_bots** | Real env, IPC, tuning, honest comparison | maze_bots, after the §3 gates | Success-rate difference vs SB3: 95% CI inside ±5 points, 5 seeds each, held-out layouts | 3–4 |
| **6. Self-play** | Non-stationarity, cycling, opponent pools, payoff matrices | Biased rock-paper-scissors, then 2-player PointNav pursuit | RPS: *time-averaged* policy exploitability <0.05. Pursuit: beats every pool member ≥55% | 4–5 |
| *A. DQN (optional)* | Replay, target nets, max-operator bias | CartPole-v1 | ≥475, 4/5 seeds, 100k steps | 2 |
| *B. SAC (optional)* | Reparameterized gradient, twin critics, entropy tuning | Pendulum-v1 | ≥ −200, 5/5 seeds, 20–30k steps | 2–4 |

- Published anchors ([rl-zoo benchmark](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/benchmark.md)), CartPole: A2C 500 @500k, PPO 500 @100k, DQN 500 @50k. Pendulum: PPO −172±104 @100k, SAC −157±89 @20k. These are tuned: PPO on Pendulum uses $\gamma=0.9$, lr 1e-3 and gSDE, so start from $\gamma=0.9$ there.
- **PointNav** is a ~100-line vectorized NumPy env you write: 2-D point body, maze_bots' goal-bearing encoding, 3-D Box action, same shaping, optional disc hazard. It has no Godot or IPC, so if PPO passes here and fails on maze_bots, suspect the env.

### Bugs and the diagnostics that expose them

| Stage | Where bugs hide | Diagnostic |
|---|---|---|
| 0 | Bootstrapping through terminals; random tie-breaking missing | Compare with the exact solution, state by state |
| 1 | Reward-to-go off by one; `(N,)` minus `(N,1)` broadcasting to `(N,N)`; gradient flowing into the baseline | Shape asserts; empirical vs analytic gradient; gradient variance with and without baseline |
| 2 | `done` misaligned by one step in GAE; truncation treated as termination; reset obs used as the bootstrap state | $\lambda=1$ equals Monte Carlo and $\lambda=0$ equals the TD error; explained variance should rise |
| 3 | Old log-probs recomputed instead of stored; advantages normalized over the wrong axis; entropy sign | On the first minibatch of epoch 1, ratio $\equiv1$ and KL $=0$ exactly |
| 4 | Log-prob not summed over action dims; clipped action stored instead of the sampled one; MPS float64 crash | Compare log-prob with `torch.distributions`; track $\sigma$ and the fraction of actions clipped |
| 5 | Scoring training layouts; unequal seeds or configs | Held-out seed band; log every config digest |
| 6 | Reading Elo while the pool cycles; training on frozen opponents' data | Full payoff matrix, not a scalar rating |
| A/B | Terminal mask; target net never syncs; missing $\tanh$ Jacobian | Q-values vs realized returns; $\mathbb{E}[-\log\pi]$ vs target entropy |

- Pendulum only ever truncates (200 steps) and never terminates, so it is the right test for truncation bootstrapping.
- **A diagnostic suited to your background:** PPO's ratio is a per-decision importance weight $w=\pi_\theta/\pi_{\text{old}}$. Log $\mathrm{ESS}/N=(\sum w)^2/(N\sum w^2)$ per epoch next to clip fraction and $\widehat{KL}=\mathbb{E}[w-1-\log w]$. Falling ESS says you have run too many epochs. Clipping deliberately biases the estimator to bound weight variance.

### References

| Stage | Primary |
|---|---|
| 0–1 | [Sutton & Barto, 2nd ed.](http://incompleteideas.net/book/the-book-2nd.html); [Spinning Up: policy optimization](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html) |
| 2 | [GAE](https://arxiv.org/abs/1506.02438); [Time Limits in RL](https://arxiv.org/abs/1712.00378) |
| 3–4 | [PPO](https://arxiv.org/abs/1707.06347); [PPO implementation details](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) |
| 5 | [What Matters in On-Policy RL](https://arxiv.org/abs/2006.05990) (tuning); [Statistical Precipice](https://arxiv.org/abs/2108.13264) (few-seed comparison) |
| 6 | [Emergent Complexity via Multi-Agent Competition](https://arxiv.org/abs/1710.03748); [PSRO](https://arxiv.org/abs/1711.00832) |
| A/B | [Double DQN](https://arxiv.org/abs/1509.06461); [SAC with tuned temperature](https://arxiv.org/abs/1812.05905) |

### Skip

- **TRPO:** read the surrogate and the KL constraint. The conjugate-gradient machinery teaches little that carries into PPO.
- **A3C:** asynchrony was a hardware workaround; A2C keeps the idea.
- **DDPG/TD3:** SAC covers replay, twin critics and deterministic-style gradients in one implementation.
- **Rainbow/distributional DQN, Atari:** heavy compute, no path to your goals.
- **Model-based (MuZero, Dreamer):** separate project.

## 2. What continuous control changes

- maze_bots reaches Python as one `Box(-1, 1, (3,))`: godot_rl concatenates movement (2) and rotation (1).
- **DQN can't apply directly:** $\arg\max_a Q(s,a)$ is intractable over a Box. It could run through a Python-side table, e.g. 3 bins per dimension = 27 actions. That is a side experiment, not a stage.
- **PPO applies directly.** Only the policy head changes between stages 3 and 4. Keep the categorical head: grid-based map generation (goal 4) will want it.
- **SAC is the correct off-policy counterpart, but optional.**
  - For: envs currently yield ~155 steps/s, so sample efficiency has real value.
  - Against: PPO already plateaus in minutes; the case weakens further if `--speedup` works; self-play makes replay data stale.
  - Blocker: the bridge returns the *next* episode's first observation on `done`, so replay would store a wrong $s'$ on timeouts.

## 3. maze_bots: current state and gates

> *Update 2027-01-01:* all five gates are done, so this section is history. Current behavior, the
> SB3 baseline and how to reproduce it are in [`rl_godot_project.md`](rl_godot_project.md).

### What the runs show (verified in MLflow, `GodotMazeBots_PPO`)

All runs: 32 envs, `n_steps` 64, MPS, SB3 defaults otherwise.

| Run | Date | Steps | Layouts | Final train return | Final ep. length | Eval return |
|---|---|---|---|---|---|---|
| caring-mole-681 | 09-05 | 100k | fixed | 18.9 | 14.1 | 19.0 |
| nervous-auk-300 | 09-05 | 50k | fixed | 19.1 | 21.0 | 18.5 |
| smiling-squirrel-604 | 09-06 | 100k | random | 19.3 | 19.8 | 18.6 |
| orderly-skink-883 | 09-07 | 100k | random | 17.9 | 18.2 | 17.7 |
| nervous-skink-889 | 09-07 | 200k | random | 17.8 | 16.7 | 17.3 |

- The "doesn't learn" line in `docs/rl_godot_project.md` was written 2026-09-05 16:49 (`103cf5a`), 39 minutes before the first of these runs. It should be corrected.
- **Near the ceiling (my calculation):** the goal pays 10 and mean spawn–goal distance under the layout config is 9.9 m. A straight run at full speed, ignoring turning and the trap, returns about 19.2 at step penalty 0.01, or 18.0 at 0.1.
- **The drop from 19.3 to 17.9 is probably the penalty change, not worse learning (inferred).** $0.09\times18\approx1.6$ explains it. The 0.1 config was committed on 09-07 *after* both runs, so they may have used uncommitted edits. Neither `rl_config` nor `map` is logged, so this can't be confirmed.
- **Not established:** success rate, held-out performance and seed variance. The three random-layout runs all use env seed 0, and PPO itself is never seeded (`simple_ppo_train.py:274`).

### Gates before your PPO touches maze_bots

1. **Log outcomes.** Send `GameResult` (won/died/timed out) through `get_info()`, which returns `{}` today, and record success rate.
2. **Log provenance.** Record `rl_config` + digest and `map`.
3. **Separate truncation from termination.** godot_rl returns `done` for both and SB3 only bootstraps if `info` carries `TimeLimit.truncated` and `terminal_observation`. Rare once trained, since episodes run ~18 decisions against a 450-decision limit, but probably more common early.
4. **Freeze an SB3 baseline.** 5 seeds with `PPO(seed=…)`, evaluated at `--seed 10000`+.
5. **Settle speed (§4).** Do this before the baseline, since it could alter dynamics.

- Keep time-dependent rewards on `Decision` cadence; `StepPenalty` and `DistanceShaping` already are. Shaping $\gamma$ must equal the trainer's $\gamma$, so **a $\gamma$ sweep must change both**.

### Is it the algorithm or the environment?

| PointNav | SB3 on maze_bots | Yours on maze_bots | Conclusion |
|---|---|---|---|
| fail | – | – | Algorithm bug. Stay on toys |
| pass | pass | fail | Your adapter: obs order, dtype, action clipping, done handling |
| pass | fail | fail | Env or reward. Try a scripted go-to-goal controller; if it can't score, fix the env |
| pass | pass | pass | Tune, then compare |

Only PPO needs maze_bots. Stages 0–3 and DQN stay on toys; SAC may visit after gate 3.

## 4. Throughput

> *Update 2027-01-01:* fixed. Training runs at about 1,500 steps/s with 8 envs on CPU, so the times
> below are roughly 10× too long.

**No dedicated benchmark is recorded**, but MLflow's timings are informative:

- Overall 152–158 env steps/s. One iteration (2,048 steps) takes a median ~13.1 s.
- The first iteration, before any update, runs at 195–224 steps/s. So roughly 10 s is rollout and 3 s is the update.
- **The env is almost certainly running in real time (inferred).** `simple_ppo_train.py` never passes `speedup`, and `sync.gd:15,75` then defaults to 60 physics ticks/s. With action_repeat 8 the cap is $32\times60/8=240$ steps/s, just above what is observed. The doc and `play_model.py:196` say the opposite ("as fast as the engine will go").
- **Cheapest win available:** expose `--speedup`, then check that a fixed action sequence gives the same trajectory at 1× and N×. The gain is unmeasured. With the current update cost, throughput tops out near 600 steps/s however fast the env gets.
- Also try `--device cpu`: small MLPs with batch 64 often run faster there than on MPS (not measured here).

| Experiment at ~155 steps/s | Time |
|---|---|
| One 100k run | 11 min |
| Yours vs SB3, 5 seeds each, 100k | 1.8 h |
| 40-config sweep, 50k each | 3.6 h (overnight) |
| One 10M self-play run | 18 h, so self-play needs the speedup fix or PointNav |

- 32 Godot processes already share 10 cores, so run seeds one after another.

## 5. Replacing SB3

**Yes, you can write your own, and the swap is small. Keep the env stack and replace the learner.**

| Piece | Where | Action |
|---|---|---|
| Env + launch patch | `simple_ppo_train.py:18,27,259-272`; `play_model.py:16,21,243-258`; `env_launch.py:193` | **Keep.** SB3's `VecEnv` is a fine interface |
| `GodotVecEnvWrapper` (`rl_godot/vec_env.py`), `VecMonitor` | `simple_ppo_train.py` | **Keep.** Episode returns arrive in `info["episode"]` |
| `PPO(...)`, `.learn` | `simple_ppo_train.py:274-281,334-341` | **Replace** |
| Hyperparameter logging from `model.*` | `simple_ppo_train.py:311-321` (`get_schedule_fn` at 318) | Replace with your config dataclass |
| `MLflowWriter`, `set_logger` | `simple_ppo_train.py:62-84,328-333` | Call `mlflow.log_metrics` directly; **reuse SB3's metric names** so curves overlay |
| `MLflowCheckpointCallback` | `simple_ppo_train.py:116-134` | Replace with a plain `on_rollout_end` hook |
| Checkpoint `.zip` | `simple_ppo_train.py:87-98,344`; `play_model.py:28,259` | Own format: state dicts, config, obs/action spec, step count |
| `.predict(obs, deterministic)` | `simple_ppo_train.py:353`; `play_model.py:267` | Keep the signature, return `(actions, None)` |

- **Smallest seam:** one `Agent` protocol with `learn`, `predict`, `save` and `load`, an `--algo {sb3,own}` flag, and an `algo` tag that `play_model` uses to pick the loader. Wrap SB3 in the same protocol.
- **Match these before comparing** (SB3 2.3.2, checked in source): separate 64-64 tanh nets, orthogonal init, state-independent $\log\sigma$ starting at 0, Adam `eps=1e-5`, per-minibatch advantage normalization, `vf_coef=0.5`, `max_grad_norm=0.5`, no value clipping, 10 epochs, batch 64. SB3 clips the action sent to the env but stores the unclipped one.
- **Don't use godot_rl's CleanRL wrapper:** it expects a single `"obs"` key, and `env_launch.py` patches only the SB3 wrapper, so `--map` and `--rl-config` would break.

## 6. Building PPO with self-play in mind

**Do now (cheap):**
- Index the buffer `[time, env, agent]` with an alive mask, even when there is one agent.
- Store the behaviour log-prob and a policy ID with each transition. Train only on the learner's own rows.
- Keep the policy a pure `act(obs, params)`, so frozen opponents are just other parameter sets.
- Give the critic its own observation input, allowing a centralized critic later ([MAPPO](https://arxiv.org/abs/2103.01955)).
- Take obs/action specs per policy, never one global spec. Asymmetric roles will differ.
- Make checkpoints loadable without an env.

**Don't build yet:** leagues, Elo services, recurrent policies.

**Env blockers for later:**
- `RLController.cs:34` gathers *every* sensor in the scene, so two agents would overwrite each other's observations.
- `StableBaselinesGodotEnv` exposes only agent 0's spaces. That works for symmetric agents only.

**Sketch of goals 2–4**
- **Multi-agent:** pursuit in PointNav, then maze_bots with a pool of past checkpoints.
- **Asymmetric balance:** train both roles, fill a payoff matrix, and tune a game parameter until the *equilibrium* value is near 50%. Balancing on one matchup mostly measures training luck.
- **Map generation:** treat it as an MDP whose actions edit a seeded map ([PCGRL](https://arxiv.org/abs/2001.09212)). Then reward the solver's regret rather than failure, so maps are hard but solvable ([PAIRED](https://arxiv.org/abs/2012.02096)). Your PPO trains the generator too.

## 7. Library facts (checked 2026-12-25, installed metadata and PyPI)

| Package | Installed | Latest | Python 3.14 |
|---|---|---|---|
| gymnasium | 0.29.1 | 1.4.0 | Latest lists it. Installed version ran CartPole, Pendulum, FrozenLake and CliffWalking here; Acrobot fails on NumPy 2 |
| stable-baselines3 | 2.3.2 | 2.9.2 | Not listed for either, but 2.3.2 imports, and it trained the runs above (Python version then not checked) |
| godot-rl | 0.8.2 | 0.8.2 | Not listed; pins SB3 ≤2.4.0 and gymnasium ≤1.0.0 |
| PettingZoo | none | 1.28.0 | Listed, but needs gymnasium ≥1.0, which SB3 2.3.2 forbids |
| CleanRL | none | 1.2.0 | No (<3.11). Read it as reference code; don't install |

- torch is 2.16.0 here, not the 2.12 in CLAUDE.md. MuJoCo and Box2D are not installed, and this path doesn't need them.
- SB3 2.4.0 requires NumPy <2 while the repo needs ≥2.4.6, so godot-rl's pin holds you at 2.3.2. **No new dependency is needed for stages 0–6.** (*Update:* `tensordict` was added in Stage 3 by choice.)

## 8. Decisions for you

> *Update 2027-01-01:* settled. Self-play comes before DQN/SAC, Claude made the maze_bots fixes, the
> step penalty is 0.1, and held-out success rate is the main metric.

1. **DQN/SAC branch:** do it, or go straight to self-play? I'd go to self-play and return if curious.
2. **maze_bots gates 1, 3 and speedup need edits in both repos.** Do them yourself or delegate? They teach little RL, so I'd delegate.
3. **Step penalty 0.01 or 0.1?** Choose before freezing the baseline; returns aren't comparable across it.
4. **What counts as "good" on maze_bots?** I'd use held-out success rate first, then time to goal.
