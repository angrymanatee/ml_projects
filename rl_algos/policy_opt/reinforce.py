"""REINFORCE with an optional learned baseline, for discrete-action environments.

Observations may be scalars (state indices) or 1-D vectors; networks always see them
as float tensors of shape (batch, obs_dim).
"""

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from enum import IntEnum, StrEnum, auto
from typing import Any, Protocol, cast

import gymnasium as gym
import mlflow
import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Categorical, Distribution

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


class EndState(IntEnum):
    Unknown = 0
    Terminated = 1
    Truncated = 2


@dataclass(slots=True)
class EpisodeResult:
    """One episode of T steps; `weights` multiply the log-probs, filled in later."""

    states: Tensor  # (T, obs_dim)
    actions: Tensor  # (T,)
    rewards: Tensor  # (T,)
    final_state: Tensor  # (1, obs_dim), state after the last action
    end_state: EndState
    policy_log_probs: Tensor  # (T,), under the policy that sampled the actions
    weights: Tensor = field(default_factory=lambda: torch.empty(0))  # (T,)


def states_to_tensor(states: list[Any]) -> Tensor:
    """Stack scalar or vector states into a float tensor of shape (N, obs_dim)."""
    return torch.as_tensor(np.asarray(states), dtype=torch.float32).reshape(
        len(states), -1
    )


@torch.no_grad
def sample_episode(env: gym.Env, policy: Policy) -> EpisodeResult:
    states = []
    actions = []
    rewards = []
    policy_log_probs = []

    done = False
    state, _ = env.reset()
    terminated = False
    while not done:
        cur_policy = policy.get_policy(states_to_tensor([state]))
        action_tensor = cur_policy.sample()
        policy_log_prob = cur_policy.log_prob(action_tensor)
        action = action_tensor.item()
        next_state, reward, terminated, truncated, _ = env.step(action)

        states.append(state)
        actions.append(action)
        rewards.append(float(reward))
        policy_log_probs.append(policy_log_prob.item())

        state = next_state
        done = terminated or truncated

    return EpisodeResult(
        states=states_to_tensor(states),
        actions=torch.tensor(actions),
        rewards=torch.tensor(rewards),
        final_state=states_to_tensor([state]),
        end_state=EndState.Terminated if terminated else EndState.Truncated,
        policy_log_probs=torch.tensor(policy_log_probs),
    )


def sample_batch(env: gym.Env, policy: Policy, min_steps: int) -> list[EpisodeResult]:
    """Sample whole episodes until they hold at least `min_steps` steps in total."""
    results = []
    n_steps = 0
    while n_steps < min_steps:
        results.append(sample_episode(env, policy))
        n_steps += len(results[-1].rewards)
    return results


# ---------------------------------------------------------------- Learning


def sum_future_discount(rewards: Tensor, discount: float = 1) -> Tensor:
    output = []
    cur_value = 0.0
    # Python floats: indexing a tensor one element at a time is slow
    for reward in reversed(rewards.tolist()):
        cur_value = reward + discount * cur_value
        output.append(cur_value)
    return torch.tensor(output[::-1])


def get_td_errors(
    network: nn.Module, episode_result: EpisodeResult, discount: float
) -> Tensor:
    states = torch.cat([episode_result.states, episode_result.final_state])
    values = network(states).squeeze(-1)
    if episode_result.end_state == EndState.Terminated:
        values[-1] = 0.0
    return episode_result.rewards + discount * values[1:] - values[:-1]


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

    def _training_target(self, episode_result: EpisodeResult) -> Tensor:
        return sum_future_discount(episode_result.rewards, self.discount)

    def step_training(
        self, episode_results: list[EpisodeResult], n_steps: int = 1
    ) -> Tensor:
        """Take `n_steps` full-batch gradient steps on the same episodes.

        Returns the targets it fitted to, one per step. Recomputing them afterwards
        would give different values if they depend on the network.
        """
        inputs = torch.cat([result.states for result in episode_results])
        targets = torch.cat(
            [self._training_target(result) for result in episode_results]
        )
        for _ in range(n_steps):
            self.optimizer.zero_grad()
            loss = self.loss_func(self.network(inputs).squeeze(-1), targets)
            loss.backward()
            self.optimizer.step()
        return targets

    @torch.no_grad
    def get_advantage(self, episode_result: EpisodeResult) -> Tensor:
        raise NotImplementedError


class CostToGoTrainer:
    def __init__(self, discount: float):
        self.discount = discount

    def get_advantage(self, episode_result: EpisodeResult) -> Tensor:
        return sum_future_discount(episode_result.rewards, self.discount)


class BaselineTrainer(ValueNetworkTrainer):
    @torch.no_grad
    def get_advantage(self, episode_result: EpisodeResult) -> Tensor:
        """Return G_t - b(s_t) for each step."""
        returns = sum_future_discount(episode_result.rewards, self.discount)
        return returns - self.network(episode_result.states).squeeze(-1)


class A2CTD0Trainer(ValueNetworkTrainer):
    """Fits a baseline network to discounted reward-to-go."""

    @torch.no_grad
    def get_advantage(self, episode_result: EpisodeResult) -> Tensor:
        """TD errors for A2C Advantage function."""
        return get_td_errors(self.network, episode_result, self.discount)


class GAETrainer(ValueNetworkTrainer):
    def __init__(self, *args, gae_lambda: float = 0.95, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.gae_lambda = gae_lambda

    @torch.no_grad
    def _training_target(self, episode_result: EpisodeResult) -> Tensor:
        values = self.network(episode_result.states).squeeze(-1)
        advantage = self.get_advantage(episode_result)
        return advantage + values

    @torch.no_grad
    def get_advantage(self, episode_result: EpisodeResult) -> Tensor:
        """TD errors for A2C Advantage function."""
        td_errors = get_td_errors(self.network, episode_result, self.discount)
        return sum_future_discount(td_errors, self.discount * self.gae_lambda)


def compute_loss(
    results: list[EpisodeResult],
    policy: Policy,
    use_ppo_loss: bool = False,
    ppo_epsilon: float = 0.0,
) -> Tensor:
    if use_ppo_loss:
        return compute_ppo_loss(results, policy, ppo_epsilon)
    else:
        return compute_simple_loss(results, policy)


def compute_simple_loss(results: list[EpisodeResult], policy: Policy) -> Tensor:
    states = torch.cat([result.states for result in results])
    actions = torch.cat([result.actions for result in results])
    weights = torch.cat([result.weights for result in results])
    return -(policy.get_policy(states).log_prob(actions) * weights).mean()


def compute_ppo_loss(
    results: list[EpisodeResult], policy: Policy, epsilon: float = 0.0
) -> Tensor:
    states = torch.cat([result.states for result in results])
    actions = torch.cat([result.actions for result in results])
    weights = torch.cat([result.weights for result in results])

    orig_policy_log_probs = torch.cat([result.policy_log_probs for result in results])
    cur_policy_log_probs = policy.get_policy(states).log_prob(actions)
    importance = torch.exp(cur_policy_log_probs - orig_policy_log_probs)
    clipped_importance = torch.clamp(importance, 1.0 - epsilon, 1.0 + epsilon)
    clipped_weights = torch.minimum(importance * weights, clipped_importance * weights)

    return -clipped_weights.mean()


# ---------------------------------------------------------------- Evaluation


@torch.no_grad
def evaluate_baseline(
    baseline_network: nn.Module, episode_results: list[EpisodeResult], targets: Tensor
) -> dict[str, float]:
    """Score the baseline on the targets it was fitted to.

    Explained variance is 1 for a perfect fit and 0 for one no better than a constant.
    It is unreliable when the targets barely vary; go by the loss then.
    """
    states = torch.cat([result.states for result in episode_results])
    residuals = targets - baseline_network(states).squeeze(-1)
    return {
        "baseline/loss": residuals.square().mean().item(),
        "baseline/explained_variance": (1 - residuals.var() / targets.var()).item(),
    }


@torch.no_grad
def evaluate_ppo_update(
    episode_results: list[EpisodeResult], policy: Policy, epsilon: float
) -> dict[str, float]:
    """Measure how far `policy` has moved from the one that sampled the episodes.

    With importance weights w = pi / pi_old:
        approx_kl: mean of w - 1 - log(w), estimating KL(pi_old || pi).
        clip_fraction: share of steps with w outside 1 +- epsilon.
        ess_fraction: effective sample size over batch size; 1 if all weights are equal.
    """
    states = torch.cat([result.states for result in episode_results])
    actions = torch.cat([result.actions for result in episode_results])
    old_log_probs = torch.cat([result.policy_log_probs for result in episode_results])
    log_importance = policy.get_policy(states).log_prob(actions) - old_log_probs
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

    def __post_init__(self) -> None:
        if self.n_policy_epochs > 1 and not self.use_ppo:
            raise ValueError(
                "n_policy_epochs > 1 needs use_ppo: the plain loss is only valid for "
                "the policy that sampled the batch"
            )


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
        mlflow.log_params({"algorithm": algorithm, "seed": seed, **asdict(config)})
        n_steps = 0
        batch_i = 0
        while n_steps < config.n_total_steps:
            episode_results = sample_batch(env, policy, config.n_steps_per_batch)
            n_steps += sum(len(result.rewards) for result in episode_results)
            batch_i += 1

            for result in episode_results:
                result.weights = advantage_trainer.get_advantage(result)
            # After the weights, so the baseline isn't fitted to the returns it scores
            baseline_targets = None
            if isinstance(advantage_trainer, ValueNetworkTrainer):
                baseline_targets = advantage_trainer.step_training(
                    episode_results, config.n_baseline_updates
                )

            for _ in range(config.n_policy_epochs):
                optimizer.zero_grad()
                loss = compute_loss(
                    episode_results,
                    policy,
                    use_ppo_loss=config.use_ppo,
                    ppo_epsilon=config.ppo_epsilon,
                )
                loss.backward()
                optimizer.step()

            if batch_i % config.log_every == 0:
                returns = [result.rewards.sum().item() for result in episode_results]
                weights = torch.cat([result.weights for result in episode_results])
                mlflow.log_metrics(
                    {
                        "rollout/ep_rew_mean": float(np.mean(returns)),
                        "rollout/weight_std": weights.std(correction=0).item(),
                        **(
                            evaluate_baseline(
                                baseline_network, episode_results, baseline_targets
                            )
                            if baseline_targets is not None
                            else {}
                        ),
                        **(
                            evaluate_ppo_update(
                                episode_results, policy, config.ppo_epsilon
                            )
                            if config.use_ppo
                            else {}
                        ),
                        **(evaluate(policy, baseline_network) if evaluate else {}),
                    },
                    step=n_steps,
                )
        if evaluate_final:
            mlflow.log_metrics(evaluate_final(policy, baseline_network), step=n_steps)
    return policy
