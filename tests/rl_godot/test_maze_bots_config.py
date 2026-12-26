import hashlib
import json
from pathlib import Path

import pytest
import typer

from rl_godot.maze_bots_config import (
    BuildInfo,
    config_params,
    load_build_info,
    require_config_exists,
    require_layout_matches_map,
    write_build_info,
)


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    configs = tmp_path / "maze_bots" / "configs"
    configs.mkdir(parents=True)
    (configs / "rl_config.cfg").write_text("default sensors")
    (configs / "layout_a.cfg").write_text('[layout]\nmap = "GoStraightTrap"\n')
    return configs.parent


def test_stamp_describes_the_binary_not_the_checkout(
    checkout: Path, tmp_path: Path
) -> None:
    binary = tmp_path / "build" / "MazeBots"
    binary.parent.mkdir()
    write_build_info(checkout, binary)
    (checkout / "configs" / "rl_config.cfg").write_text("edited after the build")
    (checkout / "configs" / "new.cfg").write_text("added after the build")

    info = load_build_info(str(binary), checkout)

    built = hashlib.sha256(b"default sensors").hexdigest()
    assert info.configs["rl_config"].sha256 == built
    assert "new" not in info.configs


def test_unstamped_binary_is_unverified(checkout: Path, tmp_path: Path) -> None:
    info = load_build_info(str(tmp_path / "MazeBots"), checkout)
    assert info.maze_bots_sha == "unverified"
    assert "rl_config" in info.configs


def test_stamp_is_plain_json(checkout: Path, tmp_path: Path) -> None:
    write_build_info(checkout, tmp_path / "MazeBots")
    stamp = json.loads((tmp_path / "build_info.json").read_text())
    assert stamp["configs"]["layout_a"]["map_name"] == "GoStraightTrap"


def test_missing_config_is_rejected(checkout: Path) -> None:
    info = load_build_info(None, checkout)
    require_config_exists(info, None, "--rl-config")
    require_config_exists(info, "rl_config", "--rl-config")
    with pytest.raises(typer.BadParameter, match="typo"):
        require_config_exists(info, "typo", "--rl-config")


def test_unknown_configs_are_not_rejected() -> None:
    # A RunPod pod has neither a stamp nor a checkout to check against.
    info = BuildInfo("unverified", {})
    require_config_exists(info, "typo", "--rl-config")
    require_layout_matches_map(info, "typo", None)


@pytest.mark.parametrize(
    "map_name", ["GoStraightTrap", "res://maps/GoStraightTrap.tscn"]
)
def test_layout_for_this_map_is_accepted(checkout: Path, map_name: str) -> None:
    require_layout_matches_map(load_build_info(None, checkout), "layout_a", map_name)


@pytest.mark.parametrize("map_name", [None, "GoStraight"])
def test_layout_for_another_map_is_rejected(
    checkout: Path, map_name: str | None
) -> None:
    # Godot would log an error and train on one fixed layout.
    with pytest.raises(typer.BadParameter, match="GoStraightTrap"):
        require_layout_matches_map(
            load_build_info(None, checkout), "layout_a", map_name
        )


def test_config_params(checkout: Path) -> None:
    info = load_build_info(None, checkout)
    sensors = hashlib.sha256(b"default sensors").hexdigest()
    assert config_params(info, None, None) == {
        "rl_config": "rl_config",
        "rl_config_sha256": sensors,
        "layout_config": "scene-defaults",
        "layout_config_sha256": "none",
    }
    named = config_params(info, "rl_config", "layout_a")
    assert named["layout_config"] == "layout_a"
    assert named["layout_config_sha256"] == info.configs["layout_a"].sha256
    unknown = config_params(BuildInfo("unverified", {}), None, "layout_a")
    assert unknown["rl_config_sha256"] == "missing"
    assert unknown["layout_config_sha256"] == "missing"
