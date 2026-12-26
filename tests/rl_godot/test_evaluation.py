from typing import Any

import numpy as np
import pytest

from rl_godot.evaluation import EpisodeRecord, evaluate_policy, summarize


class ScriptedEnv:
    """Env `i` ends an episode every `lengths[i]` steps, always with `outcomes[i]`."""

    def __init__(self, lengths: list[int], outcomes: list[str]) -> None:
        self.lengths = lengths
        self.outcomes = outcomes
        self.num_envs = len(lengths)
        self.step_count = 0

    def reset(self) -> dict[str, np.ndarray]:
        return {"goalbearing": np.zeros((self.num_envs, 3), np.float32)}

    def step(self, actions: np.ndarray) -> tuple[Any, ...]:
        self.step_count += 1
        ended = [self.step_count % length == 0 for length in self.lengths]
        infos = [
            (
                {"outcome": outcome, "episode": {"r": float(length), "l": length}}
                if done
                else {}
            )
            for done, outcome, length in zip(
                ended, self.outcomes, self.lengths, strict=True
            )
        ]
        return self.reset(), np.zeros(self.num_envs), np.array(ended), infos


class RecordingPolicy:
    def __init__(self, num_envs: int) -> None:
        self.num_envs = num_envs
        self.deterministic_flags: set[bool] = set()

    def predict(
        self, observation: Any, deterministic: bool = False
    ) -> tuple[np.ndarray, None]:
        self.deterministic_flags.add(deterministic)
        return np.zeros((self.num_envs, 3)), None


def record(outcome: str, length: int = 10, episode_return: float = 1.0) -> Any:
    return EpisodeRecord(0, outcome, episode_return, length)


def test_each_env_contributes_equally() -> None:
    # Stopping after a fixed number of steps would count ten wins per timeout here.
    env: Any = ScriptedEnv([2, 20], ["Won", "TimedOut"])
    records = evaluate_policy(env, RecordingPolicy(2), episodes_per_env=3)
    assert [r.env_index for r in records].count(0) == 3
    assert [r.env_index for r in records].count(1) == 3
    assert summarize(records)["success_rate"] == 0.5
    assert records[0] == EpisodeRecord(0, "Won", 2.0, 2)


def test_policy_is_called_deterministically() -> None:
    policy = RecordingPolicy(1)
    evaluate_policy(ScriptedEnv([2], ["Won"]), policy, episodes_per_env=1)  # type: ignore[arg-type]
    assert policy.deterministic_flags == {True}


def test_summary() -> None:
    summary = summarize(
        [record("Won", 10, 5.0), record("Won", 20, 3.0)]
        + [record("Died", 30, -2.0), record("TimedOut", 100, -10.0)]
    )
    assert summary == {
        "success_rate": 0.5,
        "death_rate": 0.25,
        "timeout_rate": 0.25,
        "mean_return": -1.0,
        "mean_length": 40.0,
        "mean_length_won": 15.0,
        "num_episodes": 4.0,
    }


def test_no_wins_omits_mean_length_won() -> None:
    assert "mean_length_won" not in summarize([record("Died")])


def test_no_records_is_an_error() -> None:
    with pytest.raises(ValueError, match="no episodes"):
        summarize([])
