"""Checks and fingerprints the maze_bots config files a run uses."""

from __future__ import annotations

import hashlib
from pathlib import Path

import typer

# What RLConfig.cs loads when no --rl-config is passed.
DEFAULT_RL_CONFIG = "rl_config"


def _config_path(maze_bots_path: Path, config: str) -> Path:
    return maze_bots_path / "configs" / f"{config}.cfg"


def require_config_exists(maze_bots_path: Path, config: str | None, flag: str) -> None:
    """Reject a config name with no file behind it.

    Godot only logs a warning and falls back to its defaults, so a typo would train
    on the wrong settings. Skipped when there is no checkout to look in, as on a
    RunPod pod.
    """
    if config is None or not (maze_bots_path / "configs").is_dir():
        return
    path = _config_path(maze_bots_path, config)
    if not path.is_file():
        raise typer.BadParameter(f"{flag}: no config file at {path}")


def config_digest(maze_bots_path: Path, config: str) -> str:
    """Return the config file's SHA-256, or "missing" when it can't be read here.

    A config's name doesn't identify a run's settings, because the file can be
    edited between runs.
    """
    path = _config_path(maze_bots_path, config)
    if not path.is_file():
        return "missing"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def config_params(
    maze_bots_path: Path, rl_config: str | None, layout_config: str | None
) -> dict[str, str]:
    """Return the MLflow params naming and fingerprinting both configs."""
    rl_config = rl_config or DEFAULT_RL_CONFIG
    return {
        "rl_config": rl_config,
        "rl_config_sha256": config_digest(maze_bots_path, rl_config),
        "layout_config": layout_config or "scene-defaults",
        "layout_config_sha256": (
            config_digest(maze_bots_path, layout_config) if layout_config else "none"
        ),
    }
