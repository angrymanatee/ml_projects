"""Score a trained policy on held-out layouts and log the result to its MLflow run.

Run with:
    uv run python -m rl_godot.evaluate_model --run-id <id> \
        --env-path /Users/sauron/GodotProjects/maze_bots/build/macos/MazeBots \
        --map GoStraightTrap --layout-config layout_GoStraightTrap_eval
"""

from __future__ import annotations

from pathlib import Path

import typer
from godot_rl.wrappers.stable_baselines_wrapper import StableBaselinesGodotEnv
from mlflow.tracking import MlflowClient
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecMonitor

from common.model_registry import TRACKING_URI

# Importing env_launch also patches StableBaselinesGodotEnv for user args.
from rl_godot.env_launch import resolve_framerate
from rl_godot.evaluation import HELD_OUT_SEED_START, evaluate_policy, summarize
from rl_godot.export_env import MAZE_BOTS_PATH_OPTION, ExportType, build_env
from rl_godot.maze_bots_config import (
    config_params,
    load_build_info,
    require_config_exists,
    require_layout_matches_map,
)
from rl_godot.play_model import DEFAULT_EXPERIMENT, resolve_model_path
from rl_godot.vec_env import GodotVecEnvWrapper

app = typer.Typer(add_completion=False)


def match_training(params: dict[str, str], name: str, value: str | None) -> str | None:
    """Return the run's own setting for `name`, rejecting a different explicit one.

    `params` are the training run's MLflow params. Runs from before `name` was logged
    fall back to `value`.
    """
    trained = params.get(name)
    if value is not None and trained is not None and value != trained:
        flag = "--" + name.replace("_", "-")
        raise typer.BadParameter(f"{flag}: the run was trained with {trained!r}")
    return value or trained


@app.command()
def main(
    run_id: str = typer.Option(
        ..., "--run-id", help="MLflow run to load the model from and log metrics to."
    ),
    env_path: str = typer.Option(
        ...,
        "--env-path",
        help="Path (no platform suffix) to an exported maze_bots binary",
    ),
    artifact_path: str | None = typer.Option(
        None, "--artifact-path", help="Model artifact within the run."
    ),
    build: bool = typer.Option(
        True, "--build/--no-build", help="Export a fresh maze_bots binary first."
    ),
    maze_bots_path: Path = MAZE_BOTS_PATH_OPTION,
    export_type: ExportType = ExportType.DEBUG,
    port: int = typer.Option(11008, "--port"),
    n_parallel: int = typer.Option(8, "--parallel", min=1),
    episodes_per_env: int = typer.Option(40, "--episodes-per-env", min=1),
    seed: int = typer.Option(
        HELD_OUT_SEED_START,
        "--seed",
        min=HELD_OUT_SEED_START,
        help="Base env seed, from the held-out band. Compare policies on the same one.",
    ),
    map_name: str | None = typer.Option(
        None, "--map", help="Defaults to the run's map, which it must match."
    ),
    rl_config: str | None = typer.Option(
        None,
        "--rl-config",
        help="Defaults to the run's config, which it must match.",
    ),
    layout_config: str | None = typer.Option(
        None, "--layout-config", help="Defaults to the run's layout config."
    ),
    speedup: int | None = typer.Option(None, "--speedup", min=1),
    framerate: int | None = typer.Option(None, "--framerate", min=1),
    device: str = typer.Option("cpu", "--device"),
) -> None:
    """Evaluate a run's model and log `heldout/*` metrics back to that same run."""
    client = MlflowClient(tracking_uri=TRACKING_URI)
    trained_params = client.get_run(run_id).data.params
    map_name = match_training(trained_params, "map", map_name)
    rl_config = match_training(trained_params, "rl_config", rl_config)
    if layout_config is None:
        trained_layout = trained_params.get("layout_config", "scene-defaults")
        layout_config = None if trained_layout == "scene-defaults" else trained_layout

    if build:
        build_env(maze_bots_path, export_type)
    build_info = load_build_info(env_path, maze_bots_path)
    require_config_exists(build_info, rl_config, "--rl-config")
    require_config_exists(build_info, layout_config, "--layout-config")
    require_layout_matches_map(build_info, layout_config, map_name)
    model_path = resolve_model_path(
        None, run_id, None, artifact_path, DEFAULT_EXPERIMENT
    )
    model = PPO.load(model_path, device=device)

    env = VecMonitor(
        GodotVecEnvWrapper(
            StableBaselinesGodotEnv(
                env_path=env_path,
                port=port,
                n_parallel=n_parallel,
                seed=seed,
                map_name=map_name,
                rl_config=rl_config,
                layout_config=layout_config,
                speedup=speedup,
                framerate=resolve_framerate(speedup, framerate),
            )
        )
    )
    try:
        summary = summarize(evaluate_policy(env, model, episodes_per_env))
    finally:
        env.close()

    setup = {
        "seed": seed,
        "num_envs": n_parallel,
        "map": map_name or "unknown",
        "maze_bots_sha": build_info.maze_bots_sha,
        **config_params(build_info, rl_config, layout_config),
    }
    for name, value in setup.items():
        client.set_tag(run_id, f"heldout_{name}", str(value))
    for name, value in summary.items():
        client.log_metric(run_id, f"heldout/{name}", value)
        print(f"{name}: {value:.3f}")


if __name__ == "__main__":
    app()
