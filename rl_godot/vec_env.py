"""Adapts maze_bots' Godot environments to what Stable-Baselines3 expects."""

from __future__ import annotations

from typing import Any

import numpy as np
from stable_baselines3.common.vec_env import VecEnv, VecEnvWrapper
from stable_baselines3.common.vec_env.base_vec_env import VecEnvObs, VecEnvStepReturn


class GodotVecEnvWrapper(VecEnvWrapper):
    """Casts observations to float32 and translates episode-end info for SB3.

    `StableBaselinesGodotEnv` builds obs arrays with plain `np.array(v)` on
    JSON-decoded Python floats, so they come back float64 regardless of the
    declared (float32) observation_space dtype. PyTorch's MPS backend rejects
    float64 tensors outright, so training on `--device mps` crashes on the first
    rollout step without the cast.

    On the step an episode ends, maze_bots sends `outcome`, `TimeLimit.truncated`
    and `terminal_observation`. This adds `is_success`, which SB3 averages into
    `rollout/success_rate`, and converts `terminal_observation` to arrays so SB3 can
    bootstrap timeouts from it. Other steps' infos pass through unchanged.
    """

    def __init__(self, venv: VecEnv) -> None:
        super().__init__(venv)

    def reset(self) -> VecEnvObs:
        """Return the current observations. This does not restart Godot's episode."""
        return self._cast(self.venv.reset())

    def step_wait(self) -> VecEnvStepReturn:
        """Return the step results with float32 observations and SB3-ready infos."""
        obs, rewards, dones, infos = self.venv.step_wait()
        if any(
            done and "outcome" not in info
            for done, info in zip(dones, infos, strict=True)
        ):
            raise RuntimeError(
                "an episode ended without saying how, so timeouts can't be told apart "
                "from real endings; re-export maze_bots from a version that reports "
                "outcomes"
            )
        return self._cast(obs), rewards, dones, [self._convert(info) for info in infos]

    def seed(self, seed: int | None = None) -> list[None]:
        """Do nothing: Godot takes its seed at launch, through `--env_seed`.

        SB3 calls this whenever PPO is given a seed, and the wrapped env raises.
        """
        return [None] * self.num_envs

    @staticmethod
    def _cast(obs: VecEnvObs) -> dict[str, np.ndarray]:
        assert isinstance(obs, dict)
        return {key: np.asarray(value, np.float32) for key, value in obs.items()}

    @classmethod
    def _convert(cls, info: dict[str, Any]) -> dict[str, Any]:
        if "outcome" not in info:
            return info
        return {
            **info,
            "is_success": info["outcome"] == "Won",
            "terminal_observation": cls._cast(info["terminal_observation"]),
        }
