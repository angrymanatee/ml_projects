"""Records what a maze_bots binary was built from, and checks runs against it."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import typer

from common.git import get_sha

# What RLConfig.cs and MapSelection.cs use when no override is passed.
DEFAULT_RL_CONFIG = "rl_config"
DEFAULT_MAP = "GoStraight"

_STAMP_NAME = "build_info.json"


@dataclass(frozen=True)
class ConfigInfo:
    """One config file. `map_name` is the map a layout config declares, if any."""

    sha256: str
    map_name: str | None


@dataclass(frozen=True)
class BuildInfo:
    """The maze_bots source behind a run.

    `configs` is empty when nothing is known about it, as on a RunPod pod, and the
    checks below then pass.
    """

    maze_bots_sha: str
    configs: dict[str, ConfigInfo]


def _describe_checkout(maze_bots_path: Path) -> BuildInfo:
    configs = {}
    for path in sorted((maze_bots_path / "configs").glob("*.cfg")):
        declared_map = re.search(
            r'^map\s*=\s*"([^"]*)"', path.read_text(), re.MULTILINE
        )
        configs[path.stem] = ConfigInfo(
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            map_name=declared_map.group(1) if declared_map else None,
        )
    return BuildInfo(get_sha(repo=maze_bots_path), configs)


def write_build_info(maze_bots_path: Path, binary: Path) -> None:
    """Write a stamp beside a just-exported binary saying what it was built from.

    maze_bots' export.sh deletes the stamp, so one can't outlive its binary when
    someone exports by hand.
    """
    stamp = json.dumps(asdict(_describe_checkout(maze_bots_path)), indent=2)
    (binary.parent / _STAMP_NAME).write_text(stamp)


def load_build_info(env_path: str | None, maze_bots_path: Path) -> BuildInfo:
    """Return what the binary at `env_path` was built from.

    A binary without a stamp gets the checkout's configs as the best guess, and the
    SHA "unverified". With no `env_path` the editor runs the checkout itself.
    """
    if env_path is None:
        return _describe_checkout(maze_bots_path)
    stamp_path = Path(env_path).parent / _STAMP_NAME
    if not stamp_path.is_file():
        return BuildInfo("unverified", _describe_checkout(maze_bots_path).configs)
    stamp = json.loads(stamp_path.read_text())
    configs = {name: ConfigInfo(**config) for name, config in stamp["configs"].items()}
    return BuildInfo(stamp["maze_bots_sha"], configs)


def require_config_exists(build_info: BuildInfo, config: str | None, flag: str) -> None:
    """Reject a config name the build doesn't contain.

    Godot only logs a warning and falls back to its defaults, so a typo would train
    on the wrong settings.
    """
    if config is not None and build_info.configs and config not in build_info.configs:
        known = ", ".join(build_info.configs)
        raise typer.BadParameter(f"{flag}: no config named {config!r}; found {known}")


def require_layout_matches_map(
    build_info: BuildInfo, layout_config: str | None, map_name: str | None
) -> None:
    """Reject a layout config written for a different map than the one being loaded.

    Godot logs an error and turns randomization off, so every episode would use the
    same layout.
    """
    if layout_config is None or layout_config not in build_info.configs:
        return
    expected = build_info.configs[layout_config].map_name
    actual = Path(map_name or DEFAULT_MAP).stem
    if expected and expected != actual:
        raise typer.BadParameter(
            f"--layout-config {layout_config} is for map {expected}, not {actual}; "
            f"pass --map {expected}"
        )


def config_params(
    build_info: BuildInfo, rl_config: str | None, layout_config: str | None
) -> dict[str, str]:
    """Return the MLflow params naming and fingerprinting both configs.

    A name alone doesn't identify a run's settings, because files get edited. The
    digest is "missing" when the build's contents are unknown.
    """

    def digest(config: str) -> str:
        info = build_info.configs.get(config)
        return info.sha256 if info else "missing"

    rl_config = rl_config or DEFAULT_RL_CONFIG
    return {
        "rl_config": rl_config,
        "rl_config_sha256": digest(rl_config),
        "layout_config": layout_config or "scene-defaults",
        "layout_config_sha256": digest(layout_config) if layout_config else "none",
    }
