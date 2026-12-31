"""Tests for rl_algos/policy_opt/reinforce.py."""

from contextlib import nullcontext
from typing import Any
from unittest.mock import Mock

import gymnasium as gym
import mlflow
import numpy as np
import pytest
import torch
from torch import Tensor, nn

from rl_algos.policy_opt import reinforce
from rl_algos.policy_opt.reinforce import (
    A2CTD0Trainer,
    AlgorithmType,
    BaselineTrainer,
    CostToGoTrainer,
    EndState,
    EpisodeResult,
    GAETrainer,
    MLPBaseline,
    MLPPolicy,
    ReinforceConfig,
    compute_loss,
    compute_ppo_loss,
    compute_simple_loss,
    evaluate_baseline,
    evaluate_greedy,
    evaluate_ppo_update,
    get_td_errors,
    sample_batch,
    sample_episode,
    states_to_tensor,
    sum_future_discount,
    train,
)

DISCOUNT = 0.9
END_STATES = [EndState.Terminated, EndState.Truncated]


class CountingEnv(gym.Env):
    """Observes the step count; reward is the count plus the action taken."""

    def __init__(self, n_steps: int, end_state: EndState) -> None:
        self.observation_space = gym.spaces.Box(0, np.inf, (1,))
        self.action_space = gym.spaces.Discrete(2)
        self.n_steps = n_steps
        self.end_state = end_state
        self.step_i = 0

    def reset(self, *, seed: int | None = None, options: Any = None):
        super().reset(seed=seed)
        self.step_i = 0
        return np.array([0.0]), {}

    def step(self, action: int):
        reward = float(self.step_i + action)
        self.step_i += 1
        done = self.step_i == self.n_steps
        return (
            np.array([float(self.step_i)]),
            reward,
            done and self.end_state == EndState.Terminated,
            done and self.end_state == EndState.Truncated,
            {},
        )


def make_value_network() -> nn.Linear:
    """V(s) = 2s + 1."""
    network = nn.Linear(1, 1)
    nn.init.constant_(network.weight, 2.0)
    nn.init.constant_(network.bias, 1.0)
    return network


def make_episode(
    end_state: EndState, states: tuple[float, ...] = (0.0, 1.0, 2.0)
) -> EpisodeResult:
    """Rewards are 1, 2, 3, ...; the final state is 5, where V = 11."""
    return EpisodeResult(
        states=torch.tensor(states).reshape(-1, 1),
        actions=torch.zeros(len(states), dtype=torch.int64),
        rewards=torch.arange(1.0, len(states) + 1),
        final_state=torch.tensor([[5.0]]),
        end_state=end_state,
        policy_log_probs=torch.zeros(len(states)),
    )


def make_constant_policy(logits: Tensor) -> tuple[MLPPolicy, nn.Linear]:
    """Policy that ignores the state, and the layer whose bias holds its logits."""
    policy = MLPPolicy(0, 0, len(logits))
    policy(torch.zeros(1, 1))
    output = policy.network.output
    assert isinstance(output, nn.Linear)
    nn.init.zeros_(output.weight)
    output.bias.data = logits
    return policy, output


def make_ppo_episode(
    importance: list[float],
) -> tuple[EpisodeResult, MLPPolicy, Tensor]:
    """Episode and policy with the given importance weights, and the policy's bias.

    Every action is 1, which the policy takes with probability 3/4.
    """
    policy, output = make_constant_policy(torch.tensor([1.0, 3.0]).log())
    episode = make_episode(EndState.Terminated, states=(0.0,) * len(importance))
    episode.actions = torch.ones(len(importance), dtype=torch.int64)
    episode.policy_log_probs = (0.75 / torch.tensor(importance)).log()
    return episode, policy, output.bias


def end_value(end_state: EndState) -> float:
    return 0.0 if end_state == EndState.Terminated else 11.0


def expected_td_errors(end_state: EndState) -> Tensor:
    # V = 1, 3, 5 at the three states
    return torch.tensor(
        [
            1 + DISCOUNT * 3 - 1,
            2 + DISCOUNT * 5 - 3,
            3 + DISCOUNT * end_value(end_state) - 5,
        ]
    )


# ---------------------------------------------------------------- Sampling


@pytest.mark.parametrize(
    ("states", "shape"),
    [([0, 1, 1], (3, 1)), ([np.zeros(4), np.ones(4)], (2, 4))],
)
def test_states_to_tensor_shape(states: list[Any], shape: tuple[int, int]) -> None:
    result = states_to_tensor(states)
    assert result.shape == shape
    assert result.dtype == torch.float32


@pytest.mark.parametrize("end_state", END_STATES)
def test_sample_episode_aligns_each_step(end_state: EndState) -> None:
    torch.manual_seed(0)
    result = sample_episode(CountingEnv(20, end_state), MLPPolicy(1, 8, 2))
    assert torch.equal(result.states, torch.arange(20.0).reshape(-1, 1))
    assert torch.equal(result.rewards, torch.arange(20.0) + result.actions)
    assert set(result.actions.tolist()) == {0, 1}
    assert torch.equal(result.final_state, torch.tensor([[20.0]]))
    assert result.end_state == end_state


def test_sample_episode_stores_the_sampling_policys_log_probs() -> None:
    torch.manual_seed(0)
    policy = MLPPolicy(1, 8, 2)
    result = sample_episode(CountingEnv(20, EndState.Terminated), policy)
    expected = policy.get_policy(result.states).log_prob(result.actions)
    assert not result.policy_log_probs.requires_grad
    torch.testing.assert_close(result.policy_log_probs, expected.detach())


def test_sample_batch_stops_once_it_has_enough_steps() -> None:
    env = CountingEnv(3, EndState.Terminated)
    assert len(sample_batch(env, MLPPolicy(1, 8, 2), min_steps=6)) == 2
    assert len(sample_batch(env, MLPPolicy(1, 8, 2), min_steps=7)) == 3


# ---------------------------------------------------------------- Learning


@pytest.mark.parametrize(
    ("discount", "expected"),
    [(0.0, [1.0, 2.0, 3.0]), (0.5, [2.75, 3.5, 3.0]), (1.0, [6.0, 5.0, 3.0])],
)
def test_sum_future_discount(discount: float, expected: list[float]) -> None:
    result = sum_future_discount(torch.tensor([1.0, 2.0, 3.0]), discount)
    torch.testing.assert_close(result, torch.tensor(expected))


@pytest.mark.parametrize("end_state", END_STATES)
def test_td_errors_bootstrap_only_past_truncation(end_state: EndState) -> None:
    result = get_td_errors(make_value_network(), make_episode(end_state), DISCOUNT)
    torch.testing.assert_close(result, expected_td_errors(end_state))


def test_cost_to_go_advantage_is_the_discounted_return() -> None:
    result = CostToGoTrainer(0.5).get_advantage(make_episode(EndState.Terminated))
    torch.testing.assert_close(result, torch.tensor([2.75, 3.5, 3.0]))


def test_baseline_advantage_subtracts_the_value() -> None:
    trainer = BaselineTrainer(make_value_network(), 0.5)
    result = trainer.get_advantage(make_episode(EndState.Terminated))
    torch.testing.assert_close(result, torch.tensor([1.75, 0.5, -2.0]))


@pytest.mark.parametrize("end_state", END_STATES)
def test_a2c_advantage_is_the_td_error(end_state: EndState) -> None:
    trainer = A2CTD0Trainer(make_value_network(), DISCOUNT)
    result = trainer.get_advantage(make_episode(end_state))
    torch.testing.assert_close(result, expected_td_errors(end_state))


@pytest.mark.parametrize("end_state", END_STATES)
@pytest.mark.parametrize("gae_lambda", [0.0, 0.7, 1.0])
def test_gae_matches_the_double_sum(end_state: EndState, gae_lambda: float) -> None:
    trainer = GAETrainer(make_value_network(), DISCOUNT, gae_lambda=gae_lambda)
    td_errors = expected_td_errors(end_state).tolist()
    expected = [
        sum(
            (DISCOUNT * gae_lambda) ** (k - t) * td_errors[k]
            for k in range(t, len(td_errors))
        )
        for t in range(len(td_errors))
    ]
    result = trainer.get_advantage(make_episode(end_state))
    torch.testing.assert_close(result, torch.tensor(expected))


@pytest.mark.parametrize("end_state", END_STATES)
def test_gae_target_at_lambda_one_is_the_bootstrapped_return(
    end_state: EndState,
) -> None:
    trainer = GAETrainer(make_value_network(), DISCOUNT, gae_lambda=1.0)
    episode = make_episode(end_state)
    targets = trainer.step_training([episode])
    steps_left = torch.tensor([3.0, 2.0, 1.0])
    expected = sum_future_discount(episode.rewards, DISCOUNT) + (
        DISCOUNT**steps_left * end_value(end_state)
    )
    torch.testing.assert_close(targets, expected)


@pytest.mark.parametrize("trainer_type", [BaselineTrainer, A2CTD0Trainer, GAETrainer])
def test_advantage_handles_a_one_step_episode(
    trainer_type: type[BaselineTrainer | A2CTD0Trainer | GAETrainer],
) -> None:
    trainer = trainer_type(make_value_network(), DISCOUNT)
    result = trainer.get_advantage(make_episode(EndState.Terminated, states=(0.0,)))
    torch.testing.assert_close(result, torch.tensor([0.0]))  # r - V(s) = 1 - 1


@pytest.mark.parametrize("trainer_type", [BaselineTrainer, A2CTD0Trainer])
def test_other_trainers_fit_discounted_returns(
    trainer_type: type[BaselineTrainer | A2CTD0Trainer],
) -> None:
    trainer = trainer_type(make_value_network(), 0.5)
    targets = trainer.step_training([make_episode(EndState.Truncated)])
    torch.testing.assert_close(targets, torch.tensor([2.75, 3.5, 3.0]))


def test_gae_training_holds_its_targets_fixed() -> None:
    """The gradient must treat the targets as constants, though they depend on V."""
    network = make_value_network()
    trainer = GAETrainer(network, DISCOUNT)
    episode = make_episode(EndState.Truncated)
    with torch.no_grad():
        values = network(episode.states).squeeze(-1)
    expected_targets = trainer.get_advantage(episode) + values

    targets = trainer.step_training([episode], n_steps=1)

    assert not targets.requires_grad
    torch.testing.assert_close(targets, expected_targets)
    # d/db of mean((V - target)^2), where dV/db = 1
    assert network.bias.grad is not None
    torch.testing.assert_close(
        network.bias.grad, 2 * (values - expected_targets).mean().reshape(1)
    )


def test_repeated_training_steps_reduce_the_loss() -> None:
    torch.manual_seed(0)
    network = MLPBaseline(1, 16)
    episodes = [make_episode(EndState.Truncated), make_episode(EndState.Terminated)]
    trainer = GAETrainer(network, DISCOUNT)
    targets = trainer.step_training(episodes, n_steps=1)
    before = evaluate_baseline(network, episodes, targets)["baseline/loss"]
    targets = trainer.step_training(episodes, n_steps=200)
    after = evaluate_baseline(network, episodes, targets)["baseline/loss"]
    assert after < before


def test_compute_loss_is_the_negative_weighted_mean_log_prob() -> None:
    policy, _ = make_constant_policy(torch.tensor([1.0, 3.0]).log())  # P = 1/4, 3/4

    first = make_episode(EndState.Terminated, states=(0.0, 1.0))
    first.actions = torch.tensor([0, 1])
    first.weights = torch.tensor([1.0, 2.0])
    second = make_episode(EndState.Terminated, states=(0.0,))
    second.actions = torch.tensor([1])
    second.weights = torch.tensor([-4.0])

    log_probs = torch.tensor([0.25, 0.75, 0.75]).log()
    expected = -(log_probs * torch.tensor([1.0, 2.0, -4.0])).mean()
    torch.testing.assert_close(compute_loss([first, second], policy), expected)


def test_ppo_gradient_equals_the_plain_one_before_any_update() -> None:
    torch.manual_seed(0)
    policy = MLPPolicy(1, 8, 2)
    episode = sample_episode(CountingEnv(20, EndState.Terminated), policy)
    episode.weights = torch.randn(20)
    parameters = list(policy.parameters())
    ppo = torch.autograd.grad(compute_ppo_loss([episode], policy, 0.2), parameters)
    plain = torch.autograd.grad(compute_simple_loss([episode], policy), parameters)
    for ppo_gradient, plain_gradient in zip(ppo, plain, strict=True):
        torch.testing.assert_close(ppo_gradient, plain_gradient)


def test_ppo_loss_clips_only_the_side_that_already_improved() -> None:
    episode, policy, _ = make_ppo_episode([1.5, 0.5, 1.5, 0.5])
    episode.weights = torch.tensor([2.0, 2.0, -2.0, -2.0])
    # Clipped at 1.2, not clipped, not clipped, clipped at 0.8
    expected = -torch.tensor([1.2 * 2, 0.5 * 2, 1.5 * -2, 0.8 * -2]).mean()
    torch.testing.assert_close(compute_ppo_loss([episode], policy, 0.2), expected)


@pytest.mark.parametrize(
    ("importance", "advantage", "is_clipped"),
    [
        (1.5, 2.0, True),  # good action, already much more likely
        (0.5, 2.0, False),  # good action, moved the wrong way
        (0.5, -2.0, True),  # bad action, already much less likely
        (1.5, -2.0, False),  # bad action, moved the wrong way
        (1.1, 2.0, False),  # inside the clip range
    ],
)
def test_ppo_gradient_vanishes_only_when_clipped(
    importance: float, advantage: float, is_clipped: bool
) -> None:
    episode, policy, bias = make_ppo_episode([importance])
    episode.weights = torch.tensor([advantage])
    compute_ppo_loss([episode], policy, 0.2).backward()
    # d log P(1) / d logits = (0, 1) - (1/4, 3/4)
    expected = -importance * advantage * torch.tensor([-0.25, 0.25])
    assert bias.grad is not None
    torch.testing.assert_close(bias.grad, torch.zeros(2) if is_clipped else expected)


def test_compute_loss_selects_the_loss() -> None:
    episode, policy, _ = make_ppo_episode([1.5, 0.5])
    episode.weights = torch.tensor([1.0, 3.0])
    assert torch.equal(
        compute_loss([episode], policy, use_ppo_loss=True, ppo_epsilon=0.2),
        compute_ppo_loss([episode], policy, 0.2),
    )
    assert torch.equal(
        compute_loss([episode], policy), compute_simple_loss([episode], policy)
    )


# ---------------------------------------------------------------- Evaluation


def test_evaluate_ppo_update_matches_hand_computed_values() -> None:
    importance = [1.1, 0.5, 1.5, 1.0]
    episode, policy, _ = make_ppo_episode(importance)
    metrics = evaluate_ppo_update([episode], policy, 0.2)
    expected_kl = np.mean([w - 1 - np.log(w) for w in importance])
    assert metrics["ppo/approx_kl"] == pytest.approx(expected_kl, abs=1e-6)
    assert metrics["ppo/clip_fraction"] == pytest.approx(0.5)
    # (sum w)^2 / (N sum w^2)
    assert metrics["ppo/ess_fraction"] == pytest.approx(4.1**2 / (4 * 4.71))


def test_evaluate_ppo_update_before_any_update() -> None:
    torch.manual_seed(0)
    policy = MLPPolicy(1, 8, 2)
    episode = sample_episode(CountingEnv(20, EndState.Terminated), policy)
    metrics = evaluate_ppo_update([episode], policy, 0.2)
    assert metrics["ppo/approx_kl"] == pytest.approx(0, abs=1e-6)
    assert metrics["ppo/clip_fraction"] == 0
    assert metrics["ppo/ess_fraction"] == pytest.approx(1)


def test_evaluate_baseline_scores_against_the_given_targets() -> None:
    network = make_value_network()
    episodes = [make_episode(EndState.Terminated)]
    values = torch.tensor([1.0, 3.0, 5.0])

    perfect = evaluate_baseline(network, episodes, values)
    assert perfect["baseline/loss"] == pytest.approx(0)
    assert perfect["baseline/explained_variance"] == pytest.approx(1)

    # A constant offset shows up in the loss only
    offset = evaluate_baseline(network, episodes, values + 2)
    assert offset["baseline/loss"] == pytest.approx(4)
    assert offset["baseline/explained_variance"] == pytest.approx(1)

    # Residuals 4, 0, -4 against targets 5, 3, 1
    reversed_targets = evaluate_baseline(network, episodes, values.flip(0))
    assert reversed_targets["baseline/explained_variance"] == pytest.approx(-3)


def test_evaluate_greedy_takes_the_most_likely_action() -> None:
    policy, _ = make_constant_policy(torch.tensor([0.0, 0.1]))
    metrics = evaluate_greedy(CountingEnv(3, EndState.Truncated), policy, 5, seed=0)
    # Action 1 on every step: (0 + 1) + (1 + 1) + (2 + 1)
    assert metrics == {"eval/mean_episode_return": 6.0, "eval/min_episode_return": 6.0}


# ---------------------------------------------------------------- Training


def test_config_rejects_repeated_epochs_without_ppo() -> None:
    def make_config(use_ppo: bool) -> ReinforceConfig:
        return ReinforceConfig(
            n_total_steps=40,
            n_steps_per_batch=10,
            discount=DISCOUNT,
            learning_rate=0.01,
            n_layers=1,
            n_layer_nodes=8,
            use_ppo=use_ppo,
            n_policy_epochs=2,
        )

    make_config(use_ppo=True)
    with pytest.raises(ValueError, match="use_ppo"):
        make_config(use_ppo=False)


@pytest.mark.parametrize("use_ppo", [False, True])
@pytest.mark.parametrize("algorithm_type", list(AlgorithmType))
def test_train_runs_and_logs(
    algorithm_type: AlgorithmType, use_ppo: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    logged: list[tuple[int, dict[str, float]]] = []
    monkeypatch.setattr(mlflow, "start_run", lambda **_: nullcontext())
    monkeypatch.setattr(mlflow, "log_params", lambda _: None)
    monkeypatch.setattr(
        mlflow, "log_metrics", lambda metrics, step: logged.append((step, metrics))
    )
    ppo_loss = Mock(wraps=compute_ppo_loss)
    monkeypatch.setattr(reinforce, "compute_ppo_loss", ppo_loss)
    config = ReinforceConfig(
        n_total_steps=40,
        n_steps_per_batch=10,
        discount=DISCOUNT,
        learning_rate=0.01,
        n_layers=1,
        n_layer_nodes=8,
        algorithm_type=algorithm_type,
        n_baseline_updates=3,
        log_every=2,
        use_ppo=use_ppo,
        n_policy_epochs=3 if use_ppo else 1,
    )
    train(
        CountingEnv(5, EndState.Truncated),
        config,
        seed=0,
        evaluate_final=lambda *_: {"eval/final": 1.0},
    )

    assert ppo_loss.call_count == (4 * 3 if use_ppo else 0)  # batches * epochs
    assert [step for step, _ in logged] == [20, 40, 40]
    assert logged[-1][1] == {"eval/final": 1.0}
    has_baseline = algorithm_type != AlgorithmType.CostHistory
    for _, metrics in logged[:-1]:
        assert ("baseline/loss" in metrics) == has_baseline
        assert ("ppo/approx_kl" in metrics) == use_ppo
        # Zero would mean the epochs never moved the policy
        assert not use_ppo or metrics["ppo/approx_kl"] > 0
        assert all(np.isfinite(value) for value in metrics.values())
