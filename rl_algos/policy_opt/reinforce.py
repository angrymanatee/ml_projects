"""REINFORCE with an optional learned baseline, for discrete-action environments.

Observations may be scalars (state indices) or 1-D vectors; networks always see them
as float tensors of shape (batch, obs_dim).
"""

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from typing import Any, Protocol, cast

import gymnasium as gym
import mlflow
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, Distribution

from common.git import get_branch, get_sha

# ---------------------------------------------------------------- Networks


class Policy(Protocol):
    """Maps (batch, obs_dim) observations to a distribution over actions."""

    def get_policy(self, obs: torch.Tensor) -> Distribution: ...
    def sample_action(self, obs: torch.Tensor) -> torch.Tensor: ...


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

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.network(input)

    def get_policy(self, obs: torch.Tensor) -> Categorical:
        return Categorical(logits=self.forward(obs))

    def sample_action(self, obs: torch.Tensor) -> torch.Tensor:
        return self.get_policy(obs).sample()

    def greedy_action(self, obs: torch.Tensor) -> torch.Tensor:
        return self.forward(obs).argmax(dim=-1)


class MLPBaseline(nn.Module):
    """State-value estimate; returns shape (batch, 1)."""

    def __init__(self, n_layers: int, n_layer_nodes: int) -> None:
        super().__init__()
        self.network = make_mlp(n_layers, n_layer_nodes, 1)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.network(input)


# ---------------------------------------------------------------- Sampling


class EndState(IntEnum):
    Unknown = 0
    Terminated = 1
    Truncated = 2


@dataclass(slots=True)
class EpisodeResult:
    """One episode; `weights` multiply the log-probs and are filled in after sampling."""

    states: list[Any] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)
    end_state: EndState = EndState.Unknown


def states_to_tensor(states: list[Any]) -> torch.Tensor:
    """Stack scalar or vector states into a float tensor of shape (N, obs_dim)."""
    return torch.as_tensor(np.asarray(states), dtype=torch.float32).reshape(
        len(states), -1
    )


@torch.no_grad()
def sample_episode(env: gym.Env, policy: Policy) -> EpisodeResult:
    result = EpisodeResult()

    done = False
    state, _ = env.reset()
    terminated = False
    while not done:
        action = policy.sample_action(states_to_tensor([state])).item()
        next_state, reward, terminated, truncated, _ = env.step(action)

        result.states.append(state)
        result.actions.append(cast(int, action))
        result.rewards.append(float(reward))

        state = next_state
        done = terminated or truncated

    result.end_state = EndState.Terminated if terminated else EndState.Truncated
    return result


def sample_batch(env: gym.Env, policy: Policy, min_steps: int) -> list[EpisodeResult]:
    """Sample whole episodes until they hold at least `min_steps` steps in total."""
    results = []
    n_steps = 0
    while n_steps < min_steps:
        results.append(sample_episode(env, policy))
        n_steps += len(results[-1].rewards)
    return results


# ---------------------------------------------------------------- Learning


def reward_to_go(rewards: list[float], discount: float = 1) -> list[float]:
    output = []
    cur_value = 0
    for reward in reversed(rewards):
        cur_value = reward + discount * cur_value
        output.append(cur_value)
    return list(reversed(output))


class BaselineTrainer:
    """Fits a baseline network to discounted reward-to-go."""

    def __init__(
        self,
        baseline_network: nn.Module,
        discount: float,
        learning_rate: float = 0.01,
    ) -> None:
        self.baseline_network = baseline_network
        self.discount = discount
        self.optimizer = torch.optim.AdamW(
            self.baseline_network.parameters(), lr=learning_rate
        )
        self.loss_func = nn.MSELoss()

    def step_training(
        self, episode_results: list[EpisodeResult], n_steps: int = 1
    ) -> None:
        """Take `n_steps` full-batch gradient steps on the same episodes."""
        states = []
        future_rewards = []
        for result in episode_results:
            states.extend(result.states)
            future_rewards.extend(reward_to_go(result.rewards, self.discount))
        inputs = states_to_tensor(states)
        targets = torch.as_tensor(future_rewards, dtype=torch.float32)
        for _ in range(n_steps):
            self.optimizer.zero_grad()
            loss = self.loss_func(self.baseline_network(inputs).squeeze(-1), targets)
            loss.backward()
            self.optimizer.step()

    @torch.no_grad()
    def get_baseline_reward_to_go(self, episode_result: EpisodeResult) -> list[float]:
        """Return G_t - b(s_t) for each step."""
        returns = reward_to_go(episode_result.rewards, self.discount)
        baseline = self.baseline_network(states_to_tensor(episode_result.states))
        return (torch.tensor(returns) - baseline.squeeze(-1)).tolist()


def compute_loss(results: list[EpisodeResult], policy: Policy) -> torch.Tensor:
    states = []
    actions = []
    weights = []
    for result in results:
        states.extend(result.states)
        actions.extend(result.actions)
        weights.extend(result.weights)
    log_probs = policy.get_policy(states_to_tensor(states)).log_prob(
        torch.as_tensor(actions)
    )
    return -(log_probs * torch.as_tensor(weights)).mean()


# ---------------------------------------------------------------- Evaluation


@torch.no_grad()
def evaluate_baseline(
    baseline_network: nn.Module, episode_results: list[EpisodeResult], discount: float
) -> dict[str, float]:
    """Score the baseline on a batch's discounted returns.

    Explained variance is 1 for a perfect fit and 0 for one no better than a constant.
    """
    states = [state for result in episode_results for state in result.states]
    returns = torch.tensor(
        [
            value
            for result in episode_results
            for value in reward_to_go(result.rewards, discount)
        ]
    )
    residuals = returns - baseline_network(states_to_tensor(states)).squeeze(-1)
    return {
        "baseline/loss": residuals.square().mean().item(),
        "baseline/explained_variance": (1 - residuals.var() / returns.var()).item(),
    }


@torch.no_grad()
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


@dataclass(frozen=True)
class ReinforceConfig:
    """Hyperparameters for one run; all step counts are environment steps."""

    n_total_steps: int
    n_steps_per_batch: int
    discount: float
    learning_rate: float
    n_layers: int
    n_layer_nodes: int
    use_baseline: bool = True
    baseline_learning_rate: float = 0.01
    n_baseline_layers: int = 1
    n_baseline_layer_nodes: int = 32
    n_baseline_updates: int = 1  # gradient steps per batch
    log_every: int = 10  # batches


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
        evaluate: Extra metrics to log every `config.log_every` batches; keep it cheap.
        evaluate_final: Metrics to log once, for the final policy.
    """
    torch.manual_seed(seed)
    env.reset(seed=seed)
    n_actions = int(cast(gym.spaces.Discrete, env.action_space).n)
    policy = MLPPolicy(config.n_layers, config.n_layer_nodes, n_actions)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=config.learning_rate)
    # Without use_baseline it is still fitted, so its metrics stay comparable
    baseline_network = MLPBaseline(
        config.n_baseline_layers, config.n_baseline_layer_nodes
    )
    baseline_trainer = BaselineTrainer(
        baseline_network, config.discount, config.baseline_learning_rate
    )

    with mlflow.start_run(
        run_name=f"REINFORCE{'-baseline' if config.use_baseline else ''}-seed{seed}",
        tags={"git_branch": get_branch(), "git_sha": get_sha()},
    ):
        mlflow.log_params({"algorithm": "REINFORCE", "seed": seed, **asdict(config)})
        n_steps = 0
        batch_i = 0
        while n_steps < config.n_total_steps:
            episode_results = sample_batch(env, policy, config.n_steps_per_batch)
            n_steps += sum(len(result.rewards) for result in episode_results)
            batch_i += 1

            for result in episode_results:
                if config.use_baseline:
                    result.weights = baseline_trainer.get_baseline_reward_to_go(result)
                else:
                    result.weights = reward_to_go(result.rewards, config.discount)
            # After the weights, so the baseline isn't fitted to the returns it scores
            baseline_trainer.step_training(episode_results, config.n_baseline_updates)

            optimizer.zero_grad()
            loss = compute_loss(episode_results, policy)
            loss.backward()
            optimizer.step()

            if batch_i % config.log_every == 0:
                returns = [sum(result.rewards) for result in episode_results]
                weights = [w for result in episode_results for w in result.weights]
                mlflow.log_metrics(
                    {
                        "rollout/ep_rew_mean": float(np.mean(returns)),
                        "rollout/weight_std": float(np.std(weights)),
                        **evaluate_baseline(
                            baseline_network, episode_results, config.discount
                        ),
                        **(evaluate(policy, baseline_network) if evaluate else {}),
                    },
                    step=n_steps,
                )
        if evaluate_final:
            mlflow.log_metrics(evaluate_final(policy, baseline_network), step=n_steps)
    return policy
