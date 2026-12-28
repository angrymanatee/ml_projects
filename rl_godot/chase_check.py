"""Check that the chase game keeps its contract over the real Godot bridge.

Run with:
    uv run python -m rl_godot.chase_check \
        --env-path /Users/sauron/GodotProjects/maze_bots/build/macos/MazeBots
"""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import typer
from godot_rl.core.godot_env import GodotEnv
from gymnasium import spaces

from rl_godot.env_launch import UNPACED_FRAMERATE, _GodotEnvWithUserArgs

app = typer.Typer(add_completion=False)

AGENTS = ["runner", "defender"]
DEFENDER = 1
OBSERVATION_SIZES = {"rays": 48, "goalbearing": 3, "self": 6, "opponent": 10}
OUTCOMES = {"Won", "Died", "Defended"}
REWARD_TOLERANCE = 1e-5

# Indices into the `self` and `opponent` observations.
SELF_ALIVE = 3
OPPONENT_ALIVE = 8

# Radians a player can turn in one decision: 3 rad/s for 8 ticks at 60 Hz.
TURN_PER_DECISION = 0.4

# Metres within which the heuristic runner backs away.
RETREAT_RANGE = 8.0

Observation = Mapping[str, Sequence[float]]


def check_step(
    rewards: Sequence[float], dones: Sequence[bool], infos: Sequence[Mapping[str, Any]]
) -> list[str]:
    """Return what is wrong with one step's results for both agents, if anything."""
    problems = []
    if abs(sum(rewards)) > REWARD_TOLERANCE:
        problems.append(f"rewards {list(rewards)} sum to {sum(rewards)}, not 0")
    if any(dones) and not all(dones):
        problems.append(f"only one agent is done: {list(dones)}")
    if not any(dones):
        return problems
    outcomes = [info.get("outcome") for info in infos]
    if any(outcome not in OUTCOMES for outcome in outcomes):
        problems.append(f"unexpected outcome: {outcomes}")
    if len(set(outcomes)) > 1:
        problems.append(f"the agents disagree on the outcome: {outcomes}")
    if any(info.get("TimeLimit.truncated") for info in infos):
        problems.append("a chase round was reported as truncated")
    return problems


def check_observation(observation: Observation) -> list[str]:
    """Return what is wrong with one agent's observation, if anything."""
    sizes = {key: len(values) for key, values in observation.items()}
    if sizes != OBSERVATION_SIZES:
        return [f"observation sizes are {sizes}, expected {OBSERVATION_SIZES}"]
    problems = [
        f"{key} is not finite: {list(values)}"
        for key, values in observation.items()
        if not np.all(np.isfinite(values))
    ]
    own_state = np.asarray(observation["self"])
    if np.any((own_state < 0.0) | (own_state > 1.0)):
        problems.append(f"self is outside [0, 1]: {list(own_state)}")
    return problems


@dataclass(frozen=True)
class AgentAction:
    """One agent's action, with fields in the order the game declares them."""

    movement: np.ndarray
    rotation: np.ndarray
    attack: int


class ChaseHeuristic:
    """Closes on the opponent and attacks it, or goes for the goal while it is dead.

    With `keep_distance` it backs away from a close opponent instead, which lets a ranged
    runner win some fights, so that respawns get checked too.
    """

    def __init__(self, keep_distance: bool = False) -> None:
        self.keep_distance = keep_distance

    def act(self, observation: Observation) -> AgentAction:
        """Return the action for one agent's observation."""
        opponent = observation["opponent"]
        hunting = opponent[OPPONENT_ALIVE] > 0.0
        target = opponent if hunting else observation["goalbearing"]
        forward, right = target[0], target[1]
        # Positive turns are anticlockwise, and `right` is clockwise.
        turn = -math.atan2(right, forward) / TURN_PER_DECISION
        retreating = (
            self.keep_distance and hunting and opponent[2] < math.log1p(RETREAT_RANGE)
        )
        direction = -1.0 if retreating else 1.0
        return AgentAction(
            movement=direction * np.array([forward, right], dtype=np.float32),
            rotation=np.clip([turn], -1.0, 1.0).astype(np.float32),
            attack=int(hunting and forward > 0.95),
        )


@dataclass
class Report:
    """What one environment did."""

    problems: list[str] = field(default_factory=list)
    outcomes: Counter[str] = field(default_factory=Counter)
    respawns: int = 0
    trace: list[np.ndarray] = field(default_factory=list)


def check_spaces(env: GodotEnv) -> list[str]:
    """Return how the agents the game declares differ from the contract, if they do."""
    if list(env.agent_policy_names) != AGENTS:
        return [f"agents are {env.agent_policy_names}, expected {AGENTS}"]
    problems = []
    for name, action_space in zip(AGENTS, env.action_spaces, strict=True):
        shapes = {
            key: int(space.n) if isinstance(space, spaces.Discrete) else space.shape
            for key, space in action_space.items()
        }
        if shapes != {"movement": (2,), "rotation": (1,), "attack": 2}:
            problems.append(f"{name}'s actions are {shapes}")
    return problems


def run(env: GodotEnv, n_steps: int) -> Report:
    """Play the heuristic against itself for `n_steps`, checking every step."""
    report = Report(problems=check_spaces(env))
    if report.problems:
        return report
    policies = [ChaseHeuristic(keep_distance=True), ChaseHeuristic()]
    observations, _ = env.reset()
    for step in range(n_steps):
        actions = [
            policy.act(observation)
            for policy, observation in zip(policies, observations, strict=True)
        ]
        was_alive = observations[DEFENDER]["self"][SELF_ALIVE] > 0.0
        observations, rewards, dones, _, infos = env.step(
            [[action.movement, action.rotation, action.attack] for action in actions],
            order_ij=True,
        )
        problems = check_step(rewards, dones, infos)
        for observation in observations:
            problems += check_observation(observation)
        report.problems += [f"step {step}: {problem}" for problem in problems]
        if dones[0]:
            report.outcomes[str(infos[0].get("outcome"))] += 1
        elif not was_alive and observations[DEFENDER]["self"][SELF_ALIVE] > 0.0:
            report.respawns += 1
        report.trace.append(
            np.concatenate(
                [
                    np.asarray(observation[key], dtype=np.float64)
                    for observation in observations
                    for key in OBSERVATION_SIZES
                ]
                + [np.asarray(rewards), np.asarray(dones, dtype=np.float64)]
            )
        )
    return report


def first_difference(
    reference: Sequence[np.ndarray],
    candidate: Sequence[np.ndarray],
    tolerance: float = 1e-4,
) -> int | None:
    """Return the first step where two traces differ, or None if they never do."""
    for step, (expected, actual) in enumerate(zip(reference, candidate, strict=True)):
        if np.any(np.abs(expected - actual) > tolerance):
            return step
    return None


@app.command()
def main(
    env_path: str = typer.Option(
        ...,
        "--env-path",
        help="Path (no platform suffix) to an exported maze_bots binary",
    ),
    n_steps: int = typer.Option(625, "--n-steps", help="Decisions per process."),
    n_parallel: int = typer.Option(8, "--parallel", min=1),
    compare_real_time: bool = typer.Option(
        False,
        "--compare-real-time",
        help="Instead play the same rounds fast and in real time, and compare them. "
        "Real time plays 7.5 decisions per second.",
    ),
    seed: int = typer.Option(0, "--seed"),
    port: int = typer.Option(11008, "--port", help="First of the ports used."),
) -> None:
    """Play both roles with a simple heuristic and check every step."""
    # (seed, speedup, framerate) of each process.
    settings: list[tuple[int, int | None, int | None]] = (
        [(seed, None, UNPACED_FRAMERATE), (seed, 1, None)]
        if compare_real_time
        else [(seed + index, None, UNPACED_FRAMERATE) for index in range(n_parallel)]
    )
    envs = [
        _GodotEnvWithUserArgs(
            env_path=env_path,
            port=port + index,
            seed=env_seed,
            speedup=speedup,
            framerate=framerate,
            map_name="Chase",
            layout_config="layout_Chase",
        )
        for index, (env_seed, speedup, framerate) in enumerate(settings)
    ]
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(envs)) as pool:
        reports = list(pool.map(lambda env: run(env, n_steps), envs))
    elapsed = time.perf_counter() - started
    for env in envs:
        env.close()

    problems = [problem for report in reports for problem in report.problems]
    if compare_real_time and not problems:
        step = first_difference(reports[0].trace, reports[1].trace)
        if step is not None:
            problems.append(f"fast and real time differ from step {step}")
        else:
            print(f"fast and real time are identical over {n_steps} decisions")
    print(f"outcomes: {dict(sum((r.outcomes for r in reports), Counter[str]()))}")
    print(f"respawns: {sum(report.respawns for report in reports)}")
    print(f"decisions per second: {n_steps * len(envs) / elapsed:.0f}")
    for problem in problems[:20]:
        print(f"PROBLEM: {problem}")
    if problems:
        print(f"{len(problems)} problems")
        raise typer.Exit(1)
    print("no problems")


if __name__ == "__main__":
    app()
