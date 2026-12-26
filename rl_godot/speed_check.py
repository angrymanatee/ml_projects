"""Check that a faster Godot setting plays out the same episodes as real time.

Run with:
    uv run python -m rl_godot.speed_check --framerate 60 \
        --env-path /Users/sauron/GodotProjects/maze_bots/build/macos/MazeBots
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import typer
from godot_rl.wrappers.stable_baselines_wrapper import StableBaselinesGodotEnv
from stable_baselines3.common.vec_env import VecEnv

import rl_godot.env_launch  # noqa: F401 — patches StableBaselinesGodotEnv for user args
from rl_godot.evaluation import Policy
from rl_godot.vec_env import GodotVecEnvWrapper

app = typer.Typer(add_completion=False)


class GoToGoalPolicy:
    """Moves straight at the goal, ignoring traps, so episodes end in wins and deaths."""

    def predict(
        self, observation: Any, *, deterministic: bool = False
    ) -> tuple[np.ndarray, None]:
        """Return (forward, strafe, turn) actions along each goal bearing."""
        bearing = observation["goalbearing"][:, :2]
        return np.concatenate([bearing, np.zeros((len(bearing), 1))], axis=1), None


@dataclass(frozen=True)
class Trajectory:
    """What each step returned. Every array is indexed [step, env, ...]."""

    observations: dict[str, np.ndarray]
    rewards: np.ndarray
    dones: np.ndarray


def record_trajectory(env: VecEnv, policy: Policy, n_steps: int) -> Trajectory:
    """Run `policy` for `n_steps` and keep everything the env returned."""
    observation: Any = env.reset()
    observations, rewards, dones = [], [], []
    for _ in range(n_steps):
        actions, _ = policy.predict(observation, deterministic=True)
        observation, reward, done, _ = env.step(actions)
        observations.append(observation)
        rewards.append(reward)
        dones.append(done)
    return Trajectory(
        observations={
            key: np.stack([step[key] for step in observations])
            for key in observations[0]
        },
        rewards=np.stack(rewards),
        dones=np.stack(dones),
    )


def first_divergence(
    reference: Trajectory, candidate: Trajectory, tolerance: float = 1e-4
) -> int | None:
    """Return the first step where the two differ, or None if they never do."""
    differs = np.any(reference.dones != candidate.dones, axis=1)
    differs |= np.any(np.abs(reference.rewards - candidate.rewards) > tolerance, axis=1)
    for key, values in reference.observations.items():
        gap = np.abs(values - candidate.observations[key]) > tolerance
        differs |= np.any(gap, axis=(1, 2))
    steps = np.flatnonzero(differs)
    return int(steps[0]) if len(steps) else None


@app.command()
def main(
    env_path: str = typer.Option(
        ...,
        "--env-path",
        help="Path (no platform suffix) to an exported maze_bots binary",
    ),
    speedup: int | None = typer.Option(None, "--speedup", min=1),
    framerate: int | None = typer.Option(None, "--framerate", min=1),
    n_steps: int = typer.Option(
        400,
        "--n-steps",
        help="Decisions to compare. The real-time reference plays 7.5 per second.",
    ),
    seed: int = typer.Option(0, "--seed"),
    map_name: str = typer.Option("GoStraightTrap", "--map"),
    layout_config: str = typer.Option("layout_GoStraightTrap", "--layout-config"),
    port: int = typer.Option(11008, "--port", help="Uses this port and the next."),
) -> None:
    """Play the same episodes in real time and at the given setting, then compare.

    With neither --speedup nor --framerate, both runs are real time, which shows
    whether the simulation repeats itself at all.
    """
    settings = [(None, None), (speedup, framerate)]
    envs = [
        GodotVecEnvWrapper(
            StableBaselinesGodotEnv(
                env_path=env_path,
                port=port + index,
                seed=seed,
                map_name=map_name,
                layout_config=layout_config,
                speedup=run_speedup,
                framerate=run_framerate,
            )
        )
        for index, (run_speedup, run_framerate) in enumerate(settings)
    ]
    with ThreadPoolExecutor(max_workers=len(envs)) as pool:
        reference, candidate = pool.map(
            lambda env: record_trajectory(env, GoToGoalPolicy(), n_steps), envs
        )
    for env in envs:
        env.close()

    step = first_divergence(reference, candidate)
    print(f"episodes: {int(reference.dones.sum())} vs {int(candidate.dones.sum())}")
    print("identical" if step is None else f"diverged at step {step} of {n_steps}")


if __name__ == "__main__":
    app()
