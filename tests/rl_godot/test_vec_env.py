from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv

from rl_godot.vec_env import GodotVecEnvWrapper

OBSERVATION_SPACE = gym.spaces.Dict(
    {"goalbearing": gym.spaces.Box(-np.inf, np.inf, (3,), np.float32)}
)
ACTION_SPACE = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)


def ended_info(outcome: str) -> dict[str, Any]:
    """What maze_bots sends on the step an episode ends, as decoded from JSON."""
    return {
        "outcome": outcome,
        "TimeLimit.truncated": outcome == "TimedOut",
        "terminal_observation": {"goalbearing": [0.0, 1.0, 0.5]},
    }


class FakeGodotVecEnv(VecEnv):
    """Behaves like StableBaselinesGodotEnv: float64 obs, and `seed` raises."""

    def __init__(
        self, infos: list[dict[str, Any]], dones: list[bool] | None = None
    ) -> None:
        self.infos = infos
        self.dones = dones or [bool(info) for info in infos]
        super().__init__(len(infos), OBSERVATION_SPACE, ACTION_SPACE)

    def _observation(self) -> dict[str, np.ndarray]:
        return {"goalbearing": np.zeros((self.num_envs, 3), dtype=np.float64)}

    def reset(self) -> dict[str, np.ndarray]:
        return self._observation()

    def step_async(self, actions: np.ndarray) -> None:
        pass

    def step_wait(self) -> Any:
        dones = np.array(self.dones)
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        return self._observation(), rewards, dones, self.infos

    def seed(self, seed: int | None = None) -> Any:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def get_attr(self, attr_name: str, indices: Any = None) -> list[Any]:
        return [None] * self.num_envs

    def set_attr(self, attr_name: str, value: Any, indices: Any = None) -> None:
        raise NotImplementedError

    def env_method(self, method_name: str, *args: Any, **kwargs: Any) -> list[Any]:
        raise NotImplementedError

    def env_is_wrapped(self, wrapper_class: Any, indices: Any = None) -> list[bool]:
        return [False] * self.num_envs


def step_infos(*infos: dict[str, Any]) -> list[dict[str, Any]]:
    env = GodotVecEnvWrapper(FakeGodotVecEnv(list(infos)))
    return env.step(np.zeros((len(infos), 2)))[3]


def test_observations_are_float32() -> None:
    env = GodotVecEnvWrapper(FakeGodotVecEnv([{}]))
    reset_observation = env.reset()
    step_observation = env.step(np.zeros((1, 2)))[0]
    assert isinstance(reset_observation, dict) and isinstance(step_observation, dict)
    assert reset_observation["goalbearing"].dtype == np.float32
    assert step_observation["goalbearing"].dtype == np.float32


def test_won_episode_is_success() -> None:
    assert step_infos(ended_info("Won"))[0]["is_success"] is True


@pytest.mark.parametrize("outcome", ["Died", "TimedOut"])
def test_died_and_timed_out_are_not_success(outcome: str) -> None:
    assert step_infos(ended_info(outcome))[0]["is_success"] is False


def test_terminal_observation_is_float32_arrays() -> None:
    terminal = step_infos(ended_info("TimedOut"))[0]["terminal_observation"]
    assert terminal["goalbearing"].dtype == np.float32
    np.testing.assert_allclose(terminal["goalbearing"], [0.0, 1.0, 0.5])


def test_mid_episode_info_is_untouched() -> None:
    assert step_infos({}, ended_info("Won"))[0] == {}


def test_seed_does_not_reach_godot_env() -> None:
    env = GodotVecEnvWrapper(FakeGodotVecEnv([{}, {}]))
    assert env.seed(3) == [None, None]


def test_ppo_accepts_a_seed() -> None:
    env = GodotVecEnvWrapper(FakeGodotVecEnv([{}]))
    PPO("MultiInputPolicy", env, seed=0, n_steps=2, batch_size=2, device="cpu")


def test_only_timeouts_bootstrap(monkeypatch: pytest.MonkeyPatch) -> None:
    infos = [ended_info("TimedOut"), ended_info("Won"), ended_info("Died")]
    env = GodotVecEnvWrapper(FakeGodotVecEnv(infos))
    model = PPO(
        "MultiInputPolicy",
        env,
        n_steps=1,
        batch_size=3,
        n_epochs=1,
        gamma=0.99,
        device="cpu",
    )
    monkeypatch.setattr(model.policy, "predict_values", lambda obs: torch.ones((1, 1)))
    model.learn(total_timesteps=3)
    np.testing.assert_allclose(
        model.rollout_buffer.rewards.reshape(-1), [0.99, 0.0, 0.0], rtol=1e-6
    )


def test_episode_end_without_an_outcome_is_an_error() -> None:
    # A maze_bots build from before outcomes were reported: SB3 would train happily and
    # treat every timeout as a true ending.
    env = GodotVecEnvWrapper(FakeGodotVecEnv([{}, {}], dones=[False, True]))
    with pytest.raises(RuntimeError, match="re-export maze_bots"):
        env.step(np.zeros((2, 2)))
