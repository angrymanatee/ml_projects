from unittest.mock import patch

import pytest

from remote.config import RunPodConfig
from remote.pod import (
    create_mlflow_pod,
    create_pod,
    get_pod,
    get_ssh_target,
    list_pods,
    stop_pod,
    terminate_pod,
    wait_for_running,
)
from remote.ssh import SSHTarget


@pytest.fixture
def config() -> RunPodConfig:
    return RunPodConfig(api_key="test_key")


def _running_pod(pod_id: str = "abc123") -> dict:
    return {
        "id": pod_id,
        "name": "mlprojects-run",
        "status": "RUNNING",
        "ssh": {
            "proxy": None,
            "direct": {
                "host": "1.2.3.4",
                "port": 22345,
                "username": "root",
                "command": "ssh root@1.2.3.4 -p 22345",
            },
        },
    }


def test_create_pod_returns_id(config: RunPodConfig) -> None:
    with patch("remote.pod.runpod_sdk") as mock_sdk:
        mock_sdk.create_pod.return_value = {"id": "abc123"}
        pod_id = create_pod(config, name_suffix="run1")
    assert pod_id == "abc123"


def test_create_pod_sets_api_key(config: RunPodConfig) -> None:
    with patch("remote.pod.runpod_sdk") as mock_sdk:
        mock_sdk.create_pod.return_value = {"id": "xyz"}
        create_pod(config)
    assert mock_sdk.api_key == "test_key"


def test_create_pod_passes_gpu_type(config: RunPodConfig) -> None:
    with patch("remote.pod.runpod_sdk") as mock_sdk:
        mock_sdk.create_pod.return_value = {"id": "xyz"}
        create_pod(config)
    kwargs = mock_sdk.create_pod.call_args[1]
    assert kwargs["gpu_type_id"] == config.gpu_type
    assert "22/tcp" in kwargs["ports"]


def test_create_mlflow_pod_returns_id(config: RunPodConfig) -> None:
    with patch("remote.pod.runpod_sdk") as mock_sdk:
        mock_sdk.create_pod.return_value = {"id": "mlflow-pod-1"}
        pod_id = create_mlflow_pod(config)
    assert pod_id == "mlflow-pod-1"
    # verify mlflow port is included in exposed ports
    kwargs = mock_sdk.create_pod.call_args[1]
    assert str(config.mlflow_port) in kwargs["ports"]


def test_create_pods_send_valid_rest_requests(config: RunPodConfig) -> None:
    """Runs the real SDK with only its transport stubbed.

    Mocking the whole SDK hides arguments that a new version rejects.
    """
    with patch(
        "runpod.api.ctl_commands.run_rest_request", return_value={"id": "x"}
    ) as mock_request:
        create_pod(config)
        create_pod(config, cpu_instance_id="cpu3c-2-4")
        create_mlflow_pod(config)
    gpu_body, cpu_body, mlflow_body = [
        call.kwargs["json"] for call in mock_request.call_args_list
    ]
    assert gpu_body["gpu"] == {"id": config.gpu_type, "count": config.gpu_count}
    assert cpu_body["cpu"] == {"id": "cpu3c", "vcpuCount": 2}
    assert "gpu" not in mlflow_body
    assert mlflow_body["cpu"] == {"id": "cpu3g", "vcpuCount": 2}
    assert mlflow_body["ports"] == ["22/tcp", f"{config.mlflow_port}/http"]


def test_wait_for_running_returns_ssh_target(config: RunPodConfig) -> None:
    with patch("remote.pod.runpod_sdk") as mock_sdk:
        mock_sdk.get_pod.return_value = _running_pod()
        target = wait_for_running(config, "abc123")
    assert isinstance(target, SSHTarget)
    assert target.host == "1.2.3.4"
    assert target.port == 22345


def test_wait_for_running_polls_until_running(config: RunPodConfig) -> None:
    not_yet = {
        "id": "x",
        "status": "PROVISIONING",
        "ssh": {"proxy": None, "direct": None},
    }
    with patch("remote.pod.runpod_sdk") as mock_sdk, patch("remote.pod.time.sleep"):
        mock_sdk.get_pod.side_effect = [not_yet, not_yet, _running_pod()]
        target = wait_for_running(config, "x")
    assert mock_sdk.get_pod.call_count == 3
    assert isinstance(target, SSHTarget)


def test_wait_for_running_handles_none_response(config: RunPodConfig) -> None:
    """get_pod returns None briefly after pod creation before it registers."""
    with patch("remote.pod.runpod_sdk") as mock_sdk, patch("remote.pod.time.sleep"):
        mock_sdk.get_pod.side_effect = [None, None, _running_pod()]
        target = wait_for_running(config, "abc123")
    assert mock_sdk.get_pod.call_count == 3
    assert isinstance(target, SSHTarget)


def test_wait_for_running_waits_for_direct_ssh(config: RunPodConfig) -> None:
    """A RUNNING pod has no direct SSH endpoint until its port is mapped."""
    starting = {"id": "x", "status": "RUNNING", "ssh": {"proxy": None, "direct": None}}
    with patch("remote.pod.runpod_sdk") as mock_sdk, patch("remote.pod.time.sleep"):
        mock_sdk.get_pod.side_effect = [starting, _running_pod()]
        target = wait_for_running(config, "x")
    assert isinstance(target, SSHTarget)


def test_wait_for_running_times_out(config: RunPodConfig) -> None:
    not_running = {
        "id": "x",
        "status": "PROVISIONING",
        "ssh": {"proxy": None, "direct": None},
    }
    with patch("remote.pod.runpod_sdk") as mock_sdk, patch("remote.pod.time.sleep"):
        mock_sdk.get_pod.return_value = not_running
        with pytest.raises(TimeoutError):
            wait_for_running(config, "x", timeout=10)


def test_get_ssh_target_extracts_port(config: RunPodConfig) -> None:
    with patch("remote.pod.runpod_sdk") as mock_sdk:
        mock_sdk.get_pod.return_value = _running_pod()
        target = get_ssh_target(config, "abc123")
    assert target.host == "1.2.3.4"
    assert target.port == 22345


def test_get_ssh_target_raises_when_no_port(config: RunPodConfig) -> None:
    pod = {"id": "x", "status": "RUNNING", "ssh": {"proxy": None, "direct": None}}
    with patch("remote.pod.runpod_sdk") as mock_sdk:
        mock_sdk.get_pod.return_value = pod
        with pytest.raises(RuntimeError, match="No public SSH port"):
            get_ssh_target(config, "x")


def test_get_ssh_target_raises_when_pod_not_found(config: RunPodConfig) -> None:
    with patch("remote.pod.runpod_sdk") as mock_sdk:
        mock_sdk.get_pod.return_value = None
        with pytest.raises(RuntimeError, match="not found"):
            get_ssh_target(config, "missing-pod")


def test_get_pod_returns_raw_dict(config: RunPodConfig) -> None:
    pod_data = {"id": "abc123", "status": "RUNNING"}
    with patch("remote.pod.runpod_sdk") as mock_sdk:
        mock_sdk.get_pod.return_value = pod_data
        result = get_pod(config, "abc123")
    assert result == pod_data
    mock_sdk.get_pod.assert_called_once_with("abc123")


def test_get_pod_raises_when_not_found(config: RunPodConfig) -> None:
    with patch("remote.pod.runpod_sdk") as mock_sdk:
        mock_sdk.get_pod.return_value = None
        with pytest.raises(RuntimeError, match="not found"):
            get_pod(config, "missing-pod")


def test_list_pods(config: RunPodConfig) -> None:
    with patch("remote.pod.runpod_sdk") as mock_sdk:
        mock_sdk.get_pods.return_value = [
            {"id": "a1", "name": "mlprojects-1", "status": "RUNNING"},
            {"id": "b2", "name": "mlprojects-2", "status": "EXITED"},
        ]
        pods = list_pods(config)
    assert len(pods) == 2
    assert pods[0].pod_id == "a1"
    assert pods[1].status == "EXITED"


def test_stop_pod(config: RunPodConfig) -> None:
    with patch("remote.pod.runpod_sdk") as mock_sdk:
        stop_pod(config, "abc123")
    mock_sdk.stop_pod.assert_called_once_with("abc123")


def test_terminate_pod(config: RunPodConfig) -> None:
    with patch("remote.pod.runpod_sdk") as mock_sdk:
        terminate_pod(config, "abc123")
    mock_sdk.terminate_pod.assert_called_once_with("abc123")
