"""Tests for rl_algos/environments/point_nav.py."""

import numpy as np
import pytest

from rl_algos.environments.point_nav import MIN_START_DISTANCE, PointNav

STEP_DISTANCE = 5.0 * 8 / 60  # m, at full speed


def make_env(
    heading: float, goal: tuple[float, float], max_steps: int = 100
) -> PointNav:
    """Environment with the point at the origin."""
    env = PointNav(max_steps=max_steps)
    env.reset(seed=0)
    env.state[:] = [0.0, 0.0, heading]
    env.goal_position = np.array(goal)
    return env


@pytest.mark.parametrize(
    ("action", "position"),
    [
        ([1, 0, 0], (0.0, STEP_DISTANCE)),
        ([0, 1, 0], (STEP_DISTANCE, 0.0)),
        ([5, 0, 0], (0.0, STEP_DISTANCE)),
        ([1, 1, 0], (STEP_DISTANCE / 2**0.5, STEP_DISTANCE / 2**0.5)),
    ],
)
def test_moves_in_the_body_frame_at_capped_speed(
    action: list[float], position: tuple[float, float]
) -> None:
    env = make_env(heading=np.pi / 2, goal=(0.0, 9.0))  # facing +y
    env.step(np.array(action))
    assert env.state[:2] == pytest.approx(position, abs=1e-9)


def test_observes_the_goal_in_the_body_frame() -> None:
    env = make_env(heading=0.0, goal=(8.0, 0.0))
    observation, *_ = env.step(np.array([0.0, 0.0, 1.0]))
    # Turned left by 3 rad/s for 8/60 s, so the goal is now that far to the right
    expected = [np.cos(0.4), np.sin(0.4), np.log(9.0)]
    assert observation == pytest.approx(expected, abs=1e-6)


def test_rewards_progress_with_discounted_shaping() -> None:
    env = make_env(heading=0.0, goal=(8.0, 0.0))
    _, reward, terminated, truncated, info = env.step(np.array([1.0, 0.0, 0.0]))
    assert reward == pytest.approx(8.0 - 0.99 * (8.0 - STEP_DISTANCE) - 0.1)
    assert not terminated and not truncated and info == {}


def test_reaching_the_goal_terminates_even_when_a_step_would_pass_it() -> None:
    env = make_env(heading=0.0, goal=(0.3, 0.74), max_steps=1)
    env.state[0] = -0.1  # starts outside the goal and would end outside it
    _, reward, terminated, truncated, info = env.step(np.array([1.0, 0.0, 0.0]))
    assert (terminated, truncated, info) == (True, False, {"is_success": True})
    assert reward == pytest.approx(9.9)


def test_running_out_of_steps_truncates() -> None:
    env = make_env(heading=0.0, goal=(8.0, 0.0), max_steps=2)
    assert not env.step(np.zeros(3))[3]
    _, reward, terminated, truncated, info = env.step(np.zeros(3))
    assert (terminated, truncated, info) == (False, True, {"is_success": False})
    assert reward == pytest.approx(-0.1)


def test_starts_are_far_from_the_goal_varied_and_reproducible() -> None:
    def start_states(seed: int) -> list[list[float]]:
        env = PointNav()
        starts = []
        for episode_i in range(50):
            env.reset(seed=seed if episode_i == 0 else None)
            distance = np.linalg.norm(env.state[:2] - env.goal_position)
            assert distance >= MIN_START_DISTANCE
            starts.append([*env.state, *env.goal_position])
        return starts

    starts = start_states(0)
    assert starts == start_states(0)
    assert len(np.unique(starts, axis=0)) == 50


def test_rejects_an_area_too_small_for_the_start_distance() -> None:
    with pytest.raises(ValueError, match="can't fit"):
        PointNav(shape=(4.0, 4.0))
