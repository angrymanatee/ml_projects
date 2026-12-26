from typing import Any

import numpy as np
import pytest

from rl_godot.speed_check import (
    GoToGoalPolicy,
    Trajectory,
    first_divergence,
    record_trajectory,
)


def make_trajectory(n_steps: int = 10) -> Trajectory:
    return Trajectory(
        observations={
            "goalbearing": np.zeros((n_steps, 1, 3)),
            "rays": np.zeros((n_steps, 1, 48)),
        },
        rewards=np.zeros((n_steps, 1)),
        dones=np.zeros((n_steps, 1), dtype=bool),
    )


def test_identical_trajectories_do_not_diverge() -> None:
    assert first_divergence(make_trajectory(), make_trajectory()) is None


def test_observation_mismatch_is_found() -> None:
    candidate = make_trajectory()
    candidate.observations["rays"][7, 0, 5] = 0.01
    assert first_divergence(make_trajectory(), candidate) == 7


def test_reward_mismatch_is_found() -> None:
    candidate = make_trajectory()
    candidate.rewards[7, 0] = 0.01
    assert first_divergence(make_trajectory(), candidate) == 7


def test_done_mismatch_is_found() -> None:
    candidate = make_trajectory()
    candidate.dones[7, 0] = True
    assert first_divergence(make_trajectory(), candidate) == 7


def test_earliest_mismatch_wins() -> None:
    candidate = make_trajectory()
    candidate.dones[7, 0] = True
    candidate.observations["rays"][3, 0, 0] = 1.0
    assert first_divergence(make_trajectory(), candidate) == 3


def test_float_noise_is_tolerated() -> None:
    candidate = make_trajectory()
    candidate.rewards[7, 0] = 1e-5
    assert first_divergence(make_trajectory(), candidate) is None


@pytest.mark.parametrize(
    ("bearing", "movement"), [((1.0, 0.0), (1.0, 0.0)), ((0.0, -1.0), (0.0, -1.0))]
)
def test_go_to_goal_moves_along_the_bearing(
    bearing: tuple[float, float], movement: tuple[float, float]
) -> None:
    # goalbearing is (cos, sin, log range) and movement is (forward, strafe).
    observation = {"goalbearing": np.array([[*bearing, 2.0]])}
    actions, _ = GoToGoalPolicy().predict(observation)
    np.testing.assert_allclose(actions, [[*movement, 0.0]])


class CountingEnv:
    """Reports its step count everywhere, so recording order is visible."""

    num_envs = 1
    step_count = 0

    def reset(self) -> dict[str, np.ndarray]:
        return {"goalbearing": np.full((1, 3), float(self.step_count))}

    def step(self, actions: np.ndarray) -> tuple[Any, ...]:
        self.step_count += 1
        reward = np.array([float(self.step_count)])
        return self.reset(), reward, np.array([self.step_count == 2]), [{}]


def test_record_trajectory_keeps_every_step() -> None:
    env: Any = CountingEnv()
    trajectory = record_trajectory(env, GoToGoalPolicy(), n_steps=3)
    assert trajectory.rewards.reshape(-1).tolist() == [1.0, 2.0, 3.0]
    assert trajectory.dones.reshape(-1).tolist() == [False, True, False]
    assert trajectory.observations["goalbearing"].shape == (3, 1, 3)
