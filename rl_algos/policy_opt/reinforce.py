"""REINFORCE with an optional learned baseline, for discrete-action environments.

Observations may be scalars (state indices) or 1-D vectors; networks always see them
as float tensors of shape (batch, obs_dim).
"""

import itertools
import math
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from enum import StrEnum, auto
from typing import Any, Protocol, cast

import gymnasium as gym
import mlflow
import numpy as np
import torch
from tensordict import TensorClass
from torch import Tensor, nn
from torch.distributions import Categorical, Distribution
from torch.utils.data import DataLoader, Dataset

from common.git import get_branch, get_sha

# ---------------------------------------------------------------- Networks


class Policy(Protocol):
    """Maps (batch, obs_dim) observations to a distribution over actions."""

    def get_policy(self, obs: Tensor) -> Distribution: ...
    def sample_action(self, obs: Tensor) -> Tensor: ...


def make_mlp(n_layers: int, n_layer_nodes: int, n_output: int) -> nn.Sequential:
    """Build a ReLU MLP whose input size is set by the first batch it sees."""
    network = []
    for layer_i in range(n_layers):
        network.append((f"layer{layer_i}", nn.LazyLinear(n_layer_nodes)))
        network.append((f"activation{layer_i}", nn.ReLU()))
    network.append(("output", nn.LazyLinear(n_output)))
    return nn.Sequential(OrderedDict(network))


class MLPPolicy(nn.Module):
    """Categorical policy with MLP logits."""

    def __init__(self, n_layers: int, n_layer_nodes: int, n_output: int) -> None:
        super().__init__()
        self.network = make_mlp(n_layers, n_layer_nodes, n_output)

    def forward(self, input: Tensor) -> Tensor:
        return self.network(input)

    def get_policy(self, obs: Tensor) -> Categorical:
        return Categorical(logits=self.forward(obs))

    def sample_action(self, obs: Tensor) -> Tensor:
        return self.get_policy(obs).sample()

    def greedy_action(self, obs: Tensor) -> Tensor:
        return self.forward(obs).argmax(dim=-1)


class MLPBaseline(nn.Module):
    """State-value estimate; returns shape (batch, 1)."""

    def __init__(self, n_layers: int, n_layer_nodes: int) -> None:
        super().__init__()
        self.network = make_mlp(n_layers, n_layer_nodes, 1)

    def forward(self, input: Tensor) -> Tensor:
        return self.network(input)


# ---------------------------------------------------------------- Sampling


class Steps(TensorClass):
    """T environment steps. Indexing, splitting and `Steps.cat` act on every field."""

    states: Tensor  # (T, obs_dim)
    actions: Tensor  # (T,)
    rewards: Tensor  # (T,)
    next_states: Tensor  # (T, obs_dim)
    terminated: Tensor  # (T,) bool
    truncated: Tensor  # (T,) bool
    policy_log_probs: Tensor  # (T,), under the policy that sampled the actions
    weights: Tensor | None = None  # (T,), advantages; filled in after sampling


def states_to_tensor(states: list[Any] | np.ndarray) -> Tensor:
    """Stack scalar or vector states into a float tensor of shape (N, obs_dim)."""
    return torch.as_tensor(np.asarray(states), dtype=torch.float32).reshape(
        len(states), -1
    )


@torch.no_grad
def sample_episode(env: gym.Env, policy: Policy) -> Steps:
    states = []
    actions = []
    rewards = []
    terminated_flags = []
    truncated_flags = []
    policy_log_probs = []

    done = False
    state, _ = env.reset()
    while not done:
        cur_policy = policy.get_policy(states_to_tensor([state]))
        action_tensor = cur_policy.sample()
        policy_log_prob = cur_policy.log_prob(action_tensor)
        action = action_tensor.item()
        next_state, reward, terminated, truncated, _ = env.step(action)

        states.append(state)
        actions.append(action)
        rewards.append(float(reward))
        terminated_flags.append(bool(terminated))
        truncated_flags.append(bool(truncated))
        policy_log_probs.append(policy_log_prob.item())

        state = next_state
        done = terminated or truncated

    return Steps(
        states=states_to_tensor(states),
        actions=torch.tensor(actions),
        rewards=torch.tensor(rewards),
        next_states=states_to_tensor([*states[1:], state]),
        terminated=torch.tensor(terminated_flags),
        truncated=torch.tensor(truncated_flags),
        policy_log_probs=torch.tensor(policy_log_probs),
        batch_size=[len(states)],
    )


def sample_batch(env: gym.Env, policy: Policy, min_steps: int) -> list[Steps]:
    """Sample whole episodes until they hold at least `min_steps` steps in total."""
    episodes = []
    n_steps = 0
    while n_steps < min_steps:
        episodes.append(sample_episode(env, policy))
        n_steps += len(episodes[-1])
    return episodes


class ParallelSampler:
    """Samples fixed-length rollouts from parallel environments.

    The environments carry on from one batch to the next, so a long episode can span
    several batches.
    """

    def __init__(self, env: gym.vector.VectorEnv, seed: int) -> None:
        self.env = env
        # Spaced out so that runs with neighboring seeds share no environment seeds
        first_seed = seed * env.num_envs
        self.states, _ = env.reset(
            seed=[first_seed + env_i for env_i in range(env.num_envs)]
        )
        self.running_returns = np.zeros(env.num_envs)

    @torch.no_grad
    def sample(self, policy: Policy, min_steps: int) -> tuple[list[Steps], list[float]]:
        """Take at least `min_steps` steps, split equally between the environments.

        Returns:
            One `Steps` per episode, or per part of one. A part cut off by the end of
            the rollout is not `terminated`, so its value estimate is bootstrapped.
            The undiscounted returns of the episodes that finished.
        """
        rollout = []
        finished_returns = []
        for _ in range(math.ceil(min_steps / self.env.num_envs)):
            states = states_to_tensor(self.states)
            cur_policy = policy.get_policy(states)
            actions = cur_policy.sample()
            self.states, rewards, terminated, truncated, infos = self.env.step(
                actions.numpy()
            )
            done = terminated | truncated

            # Finished environments have already reset, so `self.states` holds the
            # first state of their next episode
            next_states = states_to_tensor(self.states).clone()
            for env_i in np.flatnonzero(done):
                final_state = infos["final_observation"][env_i]
                next_states[env_i] = states_to_tensor([final_state])[0]

            rollout.append(
                Steps(
                    states=states,
                    actions=actions,
                    rewards=torch.as_tensor(rewards, dtype=torch.float32),
                    next_states=next_states,
                    terminated=torch.as_tensor(terminated),
                    truncated=torch.as_tensor(truncated),
                    policy_log_probs=cur_policy.log_prob(actions),
                    batch_size=[self.env.num_envs],
                )
            )
            self.running_returns += rewards
            finished_returns.extend(self.running_returns[done].tolist())
            self.running_returns[done] = 0.0

        episodes = []
        for env_steps in Steps.stack(rollout, dim=1):  # (n_envs, T)
            episodes.extend(split_episodes(env_steps))
        return episodes, finished_returns


def split_episodes(steps: Steps) -> list[Steps]:
    """Split one environment's consecutive steps after each finished episode."""
    last_steps = (steps.terminated | steps.truncated).nonzero().squeeze(-1)
    bounds = [0, *(last_steps + 1).tolist(), len(steps)]
    return [
        steps[start:end] for start, end in itertools.pairwise(bounds) if end > start
    ]


# ---------------------------------------------------------------- Learning


def sum_future_discount(rewards: Tensor, discount: float = 1) -> Tensor:
    output = []
    cur_value = 0.0
    # Python floats: indexing a tensor one element at a time is slow
    for reward in reversed(rewards.tolist()):
        cur_value = reward + discount * cur_value
        output.append(cur_value)
    return torch.tensor(output[::-1])


def get_td_errors(network: nn.Module, episode: Steps, discount: float) -> Tensor:
    """One-step TD errors for consecutive steps of a single episode."""
    states = torch.cat([episode.states, episode.next_states[-1:]])
    values = network(states).squeeze(-1)
    next_values = values[1:] * ~episode.terminated
    return episode.rewards + discount * next_values - values[:-1]


class ValueNetworkTrainer:
    def __init__(
        self,
        network: nn.Module,
        discount: float,
        learning_rate: float = 0.01,
    ) -> None:
        self.network = network
        self.discount = discount
        self.optimizer = torch.optim.AdamW(self.network.parameters(), lr=learning_rate)
        self.loss_func = nn.MSELoss()

    def _training_target(self, episode: Steps) -> Tensor:
        return sum_future_discount(episode.rewards, self.discount)

    def step_training(self, episodes: list[Steps], n_steps: int = 1) -> Tensor:
        """Take `n_steps` full-batch gradient steps on the same episodes.

        Returns the targets it fitted to, one per step. Recomputing them afterwards
        would give different values if they depend on the network.
        """
        inputs = torch.cat([episode.states for episode in episodes])
        targets = torch.cat([self._training_target(episode) for episode in episodes])
        for _ in range(n_steps):
            self.optimizer.zero_grad()
            loss = self.loss_func(self.network(inputs).squeeze(-1), targets)
            loss.backward()
            self.optimizer.step()
        return targets

    @torch.no_grad
    def get_advantage(self, episode: Steps) -> Tensor:
        raise NotImplementedError


class CostToGoTrainer:
    def __init__(self, discount: float):
        self.discount = discount

    def get_advantage(self, episode: Steps) -> Tensor:
        return sum_future_discount(episode.rewards, self.discount)


class BaselineTrainer(ValueNetworkTrainer):
    @torch.no_grad
    def get_advantage(self, episode: Steps) -> Tensor:
        """Return G_t - b(s_t) for each step."""
        returns = sum_future_discount(episode.rewards, self.discount)
        return returns - self.network(episode.states).squeeze(-1)


class A2CTD0Trainer(ValueNetworkTrainer):
    """Fits a baseline network to discounted reward-to-go."""

    @torch.no_grad
    def get_advantage(self, episode: Steps) -> Tensor:
        """TD errors for A2C Advantage function."""
        return get_td_errors(self.network, episode, self.discount)


class GAETrainer(ValueNetworkTrainer):
    def __init__(self, *args, gae_lambda: float = 0.95, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.gae_lambda = gae_lambda

    @torch.no_grad
    def _training_target(self, episode: Steps) -> Tensor:
        values = self.network(episode.states).squeeze(-1)
        advantage = self.get_advantage(episode)
        return advantage + values

    @torch.no_grad
    def get_advantage(self, episode: Steps) -> Tensor:
        """TD errors for A2C Advantage function."""
        td_errors = get_td_errors(self.network, episode, self.discount)
        return sum_future_discount(td_errors, self.discount * self.gae_lambda)


def compute_loss(
    steps: Steps,
    policy: Policy,
    use_ppo_loss: bool = False,
    ppo_epsilon: float = 0.0,
    normalize_advantage: bool = False,
) -> Tensor:
    if use_ppo_loss:
        return compute_ppo_loss(steps, policy, ppo_epsilon, normalize_advantage)
    else:
        return compute_simple_loss(steps, policy)


def compute_simple_loss(steps: Steps, policy: Policy) -> Tensor:
    assert steps.weights is not None
    log_probs = policy.get_policy(steps.states).log_prob(steps.actions)
    return -(log_probs * steps.weights).mean()


def compute_ppo_loss(
    steps: Steps,
    policy: Policy,
    epsilon: float = 0.0,
    normalize_advantage: bool = False,
) -> Tensor:
    assert steps.weights is not None
    cur_policy_log_probs = policy.get_policy(steps.states).log_prob(steps.actions)
    importance = torch.exp(cur_policy_log_probs - steps.policy_log_probs)
    clipped_importance = torch.clamp(importance, 1.0 - epsilon, 1.0 + epsilon)

    weights = steps.weights
    if normalize_advantage:
        # correction=0 because the last minibatch can be one step, where std() is NaN
        std = weights.std(correction=0)
        weights = (weights - weights.mean()) / (std + 1e-8)
    clipped_weights = torch.minimum(importance * weights, clipped_importance * weights)

    return -clipped_weights.mean()


# ---------------------------------------------------------------- Evaluation


@torch.no_grad
def evaluate_baseline(
    baseline_network: nn.Module, steps: Steps, targets: Tensor
) -> dict[str, float]:
    """Score the baseline on the targets it was fitted to.

    Explained variance is 1 for a perfect fit and 0 for one no better than a constant.
    It is unreliable when the targets barely vary; go by the loss then.
    """
    residuals = targets - baseline_network(steps.states).squeeze(-1)
    return {
        "baseline/loss": residuals.square().mean().item(),
        "baseline/explained_variance": (1 - residuals.var() / targets.var()).item(),
    }


@torch.no_grad
def evaluate_ppo_update(
    steps: Steps, policy: Policy, epsilon: float
) -> dict[str, float]:
    """Measure how far `policy` has moved from the one that sampled the steps.

    With importance weights w = pi / pi_old:
        approx_kl: mean of w - 1 - log(w), estimating KL(pi_old || pi).
        clip_fraction: share of steps with w outside 1 +- epsilon.
        ess_fraction: effective sample size over batch size; 1 if all weights are equal.
    """
    log_probs = policy.get_policy(steps.states).log_prob(steps.actions)
    log_importance = log_probs - steps.policy_log_probs
    importance = log_importance.exp()
    return {
        "ppo/approx_kl": (importance - 1 - log_importance).mean().item(),
        "ppo/clip_fraction": ((importance - 1).abs() > epsilon).float().mean().item(),
        "ppo/ess_fraction": (
            importance.mean().square() / importance.square().mean()
        ).item(),
    }


@torch.no_grad
def evaluate_greedy(
    env: gym.Env, policy: MLPPolicy, n_episodes: int, seed: int
) -> dict[str, float]:
    """Run the greedy policy without learning and summarize its undiscounted returns.

    Pass a seed not used in training, so the start states are held out.
    """
    returns = []
    for episode_i in range(n_episodes):
        state, _ = env.reset(seed=seed if episode_i == 0 else None)
        episode_return = 0.0
        done = False
        while not done:
            action = policy.greedy_action(states_to_tensor([state])).item()
            state, reward, terminated, truncated, _ = env.step(action)
            episode_return += float(reward)
            done = terminated or truncated
        returns.append(episode_return)
    return {
        "eval/mean_episode_return": float(np.mean(returns)),
        "eval/min_episode_return": float(np.min(returns)),
    }


# ---------------------------------------------------------------- Training


class AlgorithmType(StrEnum):
    CostHistory = auto()
    Baseline = auto()
    A2C = auto()
    A2C_GAE = auto()


@dataclass(frozen=True)
class ReinforceConfig:
    """Hyperparameters for one run; all step counts are environment steps."""

    n_total_steps: int
    n_steps_per_batch: int
    discount: float
    learning_rate: float
    n_layers: int
    n_layer_nodes: int
    algorithm_type: AlgorithmType = AlgorithmType.Baseline
    baseline_learning_rate: float = 0.01
    n_baseline_layers: int = 1
    n_baseline_layer_nodes: int = 32
    n_baseline_updates: int = 1  # gradient steps per batch
    log_every: int = 10  # batches
    gae_lambda: float = 0.95
    use_ppo: bool = False
    n_policy_epochs: int = 1
    ppo_epsilon: float = 0.2
    opt_minibatch_size: int | None = None  # steps; None for the full batch
    normalize_advantage: bool = False  # per minibatch, in the PPO loss only

    def __post_init__(self) -> None:
        has_repeated_updates = (
            self.n_policy_epochs > 1 or self.opt_minibatch_size is not None
        )
        if has_repeated_updates and not self.use_ppo:
            raise ValueError(
                "n_policy_epochs > 1 and opt_minibatch_size need use_ppo: the plain "
                "loss is only valid for the policy that sampled the batch"
            )
        if self.normalize_advantage and not self.use_ppo:
            raise ValueError("normalize_advantage only applies with use_ppo")


Evaluator = Callable[[MLPPolicy, MLPBaseline], dict[str, float]]


def train(
    env: gym.Env,
    config: ReinforceConfig,
    seed: int,
    evaluate: Evaluator | None = None,
    evaluate_final: Evaluator | None = None,
) -> MLPPolicy:
    """Train one seed in its own MLflow run, with environment steps as the x-axis.

    Args:
        env: A vector environment is sampled in fixed-length rollouts, which cut
            episodes off. Only A2C_GAE supports that; the others need full returns.
        evaluate: Extra metrics to log every `config.log_every` batches; keep it cheap.
        evaluate_final: Metrics to log once, for the final policy.
    """
    torch.manual_seed(seed)
    if isinstance(env, gym.vector.VectorEnv):
        if config.algorithm_type != AlgorithmType.A2C_GAE:
            raise ValueError(
                f"{config.algorithm_type} needs whole episodes, which a vector "
                "environment doesn't give; use A2C_GAE"
            )
        n_envs = env.num_envs
        action_space = env.single_action_space
        parallel_sampler = ParallelSampler(env, seed)
    else:
        n_envs = 1
        action_space = env.action_space
        parallel_sampler = None
        env.reset(seed=seed)
    n_actions = int(cast(gym.spaces.Discrete, action_space).n)
    policy = MLPPolicy(config.n_layers, config.n_layer_nodes, n_actions)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=config.learning_rate)
    # Unused by CostHistory, which has no baseline to fit
    baseline_network = MLPBaseline(
        config.n_baseline_layers, config.n_baseline_layer_nodes
    )
    match config.algorithm_type:
        case AlgorithmType.CostHistory:
            advantage_trainer = CostToGoTrainer(config.discount)
        case AlgorithmType.Baseline:
            advantage_trainer = BaselineTrainer(
                baseline_network, config.discount, config.baseline_learning_rate
            )
        case AlgorithmType.A2C:
            advantage_trainer = A2CTD0Trainer(
                baseline_network, config.discount, config.baseline_learning_rate
            )
        case AlgorithmType.A2C_GAE:
            advantage_trainer = GAETrainer(
                baseline_network,
                config.discount,
                config.baseline_learning_rate,
                gae_lambda=config.gae_lambda,
            )

    algorithm = "PPO" if config.use_ppo else "REINFORCE"
    with mlflow.start_run(
        run_name=f"{algorithm}-{config.algorithm_type:s}-seed{seed}",
        tags={"git_branch": get_branch(), "git_sha": get_sha()},
    ):
        mlflow.log_params(
            {"algorithm": algorithm, "seed": seed, "n_envs": n_envs, **asdict(config)}
        )
        n_steps = 0
        batch_i = 0
        # Since the last log, because a short rollout may not finish any episode
        finished_returns = []
        while n_steps < config.n_total_steps:
            if parallel_sampler is not None:
                episodes, returns = parallel_sampler.sample(
                    policy, config.n_steps_per_batch
                )
            else:
                episodes = sample_batch(env, policy, config.n_steps_per_batch)
                returns = [episode.rewards.sum().item() for episode in episodes]
            finished_returns.extend(returns)
            n_steps += sum(len(episode) for episode in episodes)
            batch_i += 1

            for episode in episodes:
                episode.weights = advantage_trainer.get_advantage(episode)
            # After the weights, so the baseline isn't fitted to the returns it scores
            baseline_targets = None
            if isinstance(advantage_trainer, ValueNetworkTrainer):
                baseline_targets = advantage_trainer.step_training(
                    episodes, config.n_baseline_updates
                )

            steps = Steps.cat(episodes)
            step_loader = DataLoader(
                cast(Dataset[Steps], steps),  # has the same interface
                batch_size=config.opt_minibatch_size or len(steps),
                shuffle=True,
                # Steps are fetched a whole minibatch at a time, already stacked
                collate_fn=lambda minibatch: minibatch,
            )
            for _ in range(config.n_policy_epochs):
                for minibatch in step_loader:
                    optimizer.zero_grad()
                    loss = compute_loss(
                        minibatch,
                        policy,
                        use_ppo_loss=config.use_ppo,
                        ppo_epsilon=config.ppo_epsilon,
                        normalize_advantage=config.normalize_advantage,
                    )
                    loss.backward()
                    optimizer.step()

            if batch_i % config.log_every == 0:
                assert steps.weights is not None
                mlflow.log_metrics(
                    {
                        **(
                            {"rollout/ep_rew_mean": float(np.mean(finished_returns))}
                            if finished_returns
                            else {}
                        ),
                        "rollout/weight_std": steps.weights.std(correction=0).item(),
                        **(
                            evaluate_baseline(baseline_network, steps, baseline_targets)
                            if baseline_targets is not None
                            else {}
                        ),
                        **(
                            evaluate_ppo_update(steps, policy, config.ppo_epsilon)
                            if config.use_ppo
                            else {}
                        ),
                        **(evaluate(policy, baseline_network) if evaluate else {}),
                    },
                    step=n_steps,
                )
                finished_returns.clear()
        if evaluate_final:
            mlflow.log_metrics(evaluate_final(policy, baseline_network), step=n_steps)
    return policy
