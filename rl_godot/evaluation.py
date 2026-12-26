"""Scores a policy over a fixed number of episodes per environment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from stable_baselines3.common.vec_env import VecEnv

# Env seeds from here up are for evaluation only; the trainer rejects them.
HELD_OUT_SEED_START = 10_000


class Policy(Protocol):
    """Anything that maps batched observations to batched actions.

    SB3 models satisfy this. The second return value is SB3's recurrent state and is
    ignored here.
    """

    def predict(
        self, observation: Any, *, deterministic: bool = False
    ) -> tuple[np.ndarray, Any]: ...


@dataclass(frozen=True)
class EpisodeRecord:
    """One finished episode. `length` counts agent decisions, not physics frames."""

    env_index: int
    outcome: str
    episode_return: float
    length: int


def evaluate_policy(
    env: VecEnv, policy: Policy, episodes_per_env: int
) -> list[EpisodeRecord]:
    """Run `policy` deterministically until every env has finished its episodes.

    Each env contributes exactly `episodes_per_env` records and its later episodes are
    ignored. Stopping after a fixed number of steps instead would over-count short
    episodes, which are mostly wins.

    `env` must be freshly launched and wrapped in `VecMonitor`: resetting doesn't
    restart Godot's episode, so a used env would start partway through one.
    """
    records: list[EpisodeRecord] = []
    remaining = [episodes_per_env] * env.num_envs
    observation = env.reset()
    while any(remaining):
        actions, _ = policy.predict(observation, deterministic=True)
        observation, _, _, infos = env.step(actions)
        for env_index, info in enumerate(infos):
            if "episode" not in info or remaining[env_index] == 0:
                continue
            remaining[env_index] -= 1
            records.append(
                EpisodeRecord(
                    env_index=env_index,
                    outcome=info["outcome"],
                    episode_return=float(info["episode"]["r"]),
                    length=int(info["episode"]["l"]),
                )
            )
    return records


def summarize(records: list[EpisodeRecord]) -> dict[str, float]:
    """Return outcome rates and means. `mean_length_won` is absent without a win."""
    if not records:
        raise ValueError("no episodes to summarize")
    outcomes = [record.outcome for record in records]
    summary = {
        "success_rate": outcomes.count("Won") / len(records),
        "death_rate": outcomes.count("Died") / len(records),
        "timeout_rate": outcomes.count("TimedOut") / len(records),
        "mean_return": float(np.mean([record.episode_return for record in records])),
        "mean_length": float(np.mean([record.length for record in records])),
        "num_episodes": float(len(records)),
    }
    won_lengths = [record.length for record in records if record.outcome == "Won"]
    if won_lengths:
        summary["mean_length_won"] = float(np.mean(won_lengths))
    return summary
