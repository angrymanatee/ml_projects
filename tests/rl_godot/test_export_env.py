from pathlib import Path
from unittest.mock import patch

from rl_godot.export_env import ExportType, build_env
from rl_godot.maze_bots_config import load_build_info


def test_build_stamps_the_binary(tmp_path: Path) -> None:
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "export.sh").touch()
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "rl_config.cfg").touch()
    with (
        patch("rl_godot.export_env.subprocess.run"),
        patch("rl_godot.export_env.sys.platform", "darwin"),
    ):
        (tmp_path / "build" / "macos").mkdir(parents=True)
        binary = build_env(tmp_path, ExportType.DEBUG)
    info = load_build_info(str(binary), tmp_path / "elsewhere")
    assert "rl_config" in info.configs
