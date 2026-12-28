from typing import Any

import numpy as np
import pytest

from rl_godot.chase_check import (
    ChaseHeuristic,
    check_observation,
    check_step,
    first_difference,
)

ENDED = {"outcome": "Won", "TimeLimit.truncated": False}


def test_an_ordinary_step_is_accepted() -> None:
    assert check_step([0.3, -0.3], [False, False], [{}, {}]) == []


def test_a_round_end_is_accepted() -> None:
    assert check_step([10.0, -10.0], [True, True], [ENDED, ENDED]) == []


@pytest.mark.parametrize(
    ("rewards", "dones", "infos", "expected"),
    [
        ([0.3, -0.2], [False, False], [{}, {}], "sum to"),
        ([0.0, 0.0], [True, False], [ENDED, {}], "only one agent"),
        ([0.0, 0.0], [True, True], [{}, {}], "outcome"),
        (
            [0.0, 0.0],
            [True, True],
            [{**ENDED, "outcome": "TimedOut"}] * 2,
            "outcome",
        ),
        ([0.0, 0.0], [True, True], [ENDED, {**ENDED, "outcome": "Died"}], "disagree"),
        (
            [0.0, 0.0],
            [True, True],
            [{**ENDED, "TimeLimit.truncated": True}] * 2,
            "truncated",
        ),
    ],
)
def test_problems_are_reported(
    rewards: list[float], dones: list[bool], infos: list[dict[str, Any]], expected: str
) -> None:
    problems = check_step(rewards, dones, infos)
    assert len(problems) >= 1
    assert expected in " ".join(problems)


def make_observation(**overrides: list[float]) -> dict[str, list[float]]:
    return {
        "rays": [0.0] * 48,
        "goalbearing": [1.0, 0.0, 1.0],
        "self": [1.0, 1.0, 0.0, 1.0, 0.5, 0.0],
        "opponent": [1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
        **overrides,
    }


def test_a_valid_observation_is_accepted() -> None:
    assert check_observation(make_observation()) == []


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"rays": [0.0] * 47}, "rays"),
        ({"goalbearing": [float("nan"), 0.0, 1.0]}, "finite"),
        ({"self": [1.0, 1.0, 0.0, 1.0, 1.5, 0.0]}, "self"),
        ({"extra": [0.0]}, "extra"),
    ],
)
def test_bad_observations_are_reported(
    overrides: dict[str, list[float]], expected: str
) -> None:
    assert expected in " ".join(check_observation(make_observation(**overrides)))


def test_heuristic_turns_toward_the_opponent_and_attacks_when_facing_it() -> None:
    facing = ChaseHeuristic().act(make_observation())
    to_the_right = make_observation()
    to_the_right["opponent"][:2] = [0.0, 1.0]
    sideways = ChaseHeuristic().act(to_the_right)

    assert facing.attack == 1
    assert facing.rotation[0] == pytest.approx(0.0)
    # Positive turn is anticlockwise in Godot, so turning right is negative.
    assert sideways.attack == 0
    assert sideways.rotation[0] == pytest.approx(-1.0)


def test_heuristic_heads_for_the_goal_while_the_opponent_is_dead() -> None:
    observation = make_observation(opponent=[0.0] * 9 + [0.5])
    observation["goalbearing"] = [0.0, 1.0, 1.0]
    action = ChaseHeuristic().act(observation)

    np.testing.assert_allclose(action.movement, [0.0, 1.0])
    assert action.attack == 0


def test_first_difference_finds_the_earliest_step() -> None:
    reference = [np.zeros(4), np.zeros(4), np.zeros(4)]
    candidate = [np.zeros(4), np.array([0.0, 0.0, 1.0, 0.0]), np.ones(4)]

    assert first_difference(reference, reference) is None
    assert first_difference(reference, candidate) == 1


def test_a_heuristic_that_keeps_its_distance_backs_away_when_close() -> None:
    runner = ChaseHeuristic(keep_distance=True)
    close = make_observation()
    far = make_observation()
    far["opponent"][2] = float(np.log1p(12.0))

    np.testing.assert_allclose(runner.act(close).movement, [-1.0, 0.0])
    assert runner.act(close).attack == 1
    np.testing.assert_allclose(runner.act(far).movement, [1.0, 0.0])
