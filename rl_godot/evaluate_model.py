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
from rl_godot.evaluation import evaluate_policy, summarize
from rl_godot.export_env import MAZE_BOTS_PATH_OPTION, ExportType, build_env
from rl_godot.maze_bots_config import require_config_exists
from rl_godot.play_model import DEFAULT_EXPERIMENT, resolve_model_path
from rl_godot.vec_env import GodotVecEnvWrapper

app = typer.Typer(add_completion=False)

# Training seeds stay below this, so held-out layouts are never trained on.
HELD_OUT_SEED_START = 10_000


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
    map_name: str | None = typer.Option(None, "--map"),
    rl_config: str | None = typer.Option(
        None,
        "--rl-config",
        help="Must match the config the policy was trained under.",
    ),
    layout_config: str | None = typer.Option(None, "--layout-config"),
    speedup: int | None = typer.Option(None, "--speedup", min=1),
    framerate: int | None = typer.Option(None, "--framerate", min=1),
    device: str = typer.Option("cpu", "--device"),
) -> None:
    """Evaluate a run's model and log `heldout/*` metrics back to that same run."""
    require_config_exists(maze_bots_path, rl_config, "--rl-config")
    require_config_exists(maze_bots_path, layout_config, "--layout-config")
    model_path = resolve_model_path(
        None, run_id, None, artifact_path, DEFAULT_EXPERIMENT
    )
    model = PPO.load(model_path, device=device)
    if build:
        build_env(maze_bots_path, export_type)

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

    client = MlflowClient(tracking_uri=TRACKING_URI)
    client.set_tag(run_id, "heldout_seed", str(seed))
    client.set_tag(run_id, "heldout_layout_config", layout_config or "scene-defaults")
    for name, value in summary.items():
        client.log_metric(run_id, f"heldout/{name}", value)
        print(f"{name}: {value:.3f}")


if __name__ == "__main__":
    app()
