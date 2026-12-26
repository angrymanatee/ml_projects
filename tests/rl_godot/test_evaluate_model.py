from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from rl_godot.evaluate_model import app
from rl_godot.evaluation import EpisodeRecord

runner = CliRunner()
MODULE = "rl_godot.evaluate_model"
RECORDS = [EpisodeRecord(0, "Won", 18.0, 12), EpisodeRecord(1, "Died", -3.0, 8)]


@pytest.fixture
def mocks(monkeypatch: pytest.MonkeyPatch) -> dict[str, MagicMock]:
    """Replace everything that would launch Godot or reach the MLflow server."""
    replaced = {
        name: MagicMock()
        for name in (
            "StableBaselinesGodotEnv",
            "GodotVecEnvWrapper",
            "VecMonitor",
            "PPO",
            "MlflowClient",
            "resolve_model_path",
            "evaluate_policy",
        )
    }
    replaced["evaluate_policy"].return_value = RECORDS
    for name, mock in replaced.items():
        monkeypatch.setattr(f"{MODULE}.{name}", mock)
    return replaced


def invoke(*args: str) -> int:
    return runner.invoke(
        app, ["--run-id", "abc123", "--env-path", "x", "--no-build", *args]
    ).exit_code


def test_metrics_go_to_the_training_run(mocks: dict[str, MagicMock]) -> None:
    assert invoke() == 0
    client = mocks["MlflowClient"].return_value
    logged = {call.args[1]: call.args[2] for call in client.log_metric.call_args_list}
    assert {call.args[0] for call in client.log_metric.call_args_list} == {"abc123"}
    assert logged["heldout/success_rate"] == 0.5
    assert logged["heldout/num_episodes"] == 2.0
    client.create_run.assert_not_called()


def test_defaults_use_held_out_seeds(
    mocks: dict[str, MagicMock], tmp_path: Path
) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "layout_a.cfg").touch()
    checkout = ["--maze-bots-path", str(tmp_path)]
    assert invoke(*checkout, "--layout-config", "layout_a", "--speedup", "8") == 0
    kwargs = mocks["StableBaselinesGodotEnv"].call_args.kwargs
    assert kwargs["seed"] == 10000
    assert kwargs["n_parallel"] == 8
    assert kwargs["layout_config"] == "layout_a"
    assert kwargs["speedup"] == 8
    assert mocks["evaluate_policy"].call_args.args[2] == 40


def test_evaluation_is_not_paced_to_the_clock(mocks: dict[str, MagicMock]) -> None:
    assert invoke() == 0
    assert mocks["StableBaselinesGodotEnv"].call_args.kwargs["framerate"] == 60


def test_training_seed_band_is_rejected(mocks: dict[str, MagicMock]) -> None:
    assert invoke("--seed", "999") == 2
    mocks["StableBaselinesGodotEnv"].assert_not_called()


def test_missing_config_is_rejected(
    mocks: dict[str, MagicMock], tmp_path: Path
) -> None:
    (tmp_path / "configs").mkdir()
    exit_code = invoke("--maze-bots-path", str(tmp_path), "--layout-config", "typo")
    assert exit_code == 2
    mocks["StableBaselinesGodotEnv"].assert_not_called()


def test_env_is_closed_when_evaluation_fails(mocks: dict[str, MagicMock]) -> None:
    mocks["evaluate_policy"].side_effect = RuntimeError("bridge dropped")
    with patch(f"{MODULE}.build_env"):
        assert invoke() == 1
    mocks["VecMonitor"].return_value.close.assert_called_once()
