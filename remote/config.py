from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class RunPodConfig:
    """Configuration for remote RunPod training.

    api_key is always sourced from RUNPOD_API_KEY env var at load time.
    All other fields can be overridden in runpod_config.yaml or via CLI flags.
    """

    api_key: str
    gpu_type: str = "NVIDIA GeForce RTX 4090"
    gpu_count: int = 1
    cloud_type: str = "SECURE"  # SECURE | COMMUNITY (community is cheaper)
    docker_image: str = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
    mlflow_cpu_image: str = "runpod/base:0.6.2-cpu"
    mlflow_cpu_instance_id: str = "cpu3g-2-8"  # general purpose, 2 vCPU / 8GB RAM
    # runpod/base:0.6.2-cpu doesn't have RunPod's SSH key setup wired up (not an
    # "official template" per their docs) — reuse the proven-working PyTorch image
    # instead, just on a CPU-only instance.
    godot_docker_image: str = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
    godot_cpu_instance_id: str = "cpu3c-2-4"  # compute-optimized, 2 vCPU / 4GB RAM
    pod_name_prefix: str = "mlprojects"
    remote_project_dir: str = "/workspace/mlprojects"
    remote_data_dir: str = "/workspace/mlprojects/data"
    remote_mlruns_dir: str = "/workspace/mlruns"
    remote_godot_build_dir: str = "/workspace/maze_bots_build"
    maze_bots_repo_path: str = "/Users/sauron/GodotProjects/maze_bots"
    default_datasets: list[str] = field(default_factory=list)
    on_complete: str = "terminate"  # terminate | stop | keep
    mlflow_port: int = 5002
    ssh_key_path: str | None = (
        None  # e.g. ~/.ssh/id_ed25519; None uses SSH agent defaults
    )


def load_config(config_path: Path = Path("runpod_config.yaml")) -> RunPodConfig:
    """Load RunPodConfig from YAML file with RUNPOD_API_KEY injected from env.

    Args:
        config_path: Path to the YAML config file. Missing file is allowed;
            defaults are used for all fields except api_key.

    Returns:
        Populated RunPodConfig.

    Raises:
        RuntimeError: If RUNPOD_API_KEY is not set in the environment.
    """
    api_key = os.environ.get("RUNPOD_API_KEY")
    if not api_key:
        raise RuntimeError(
            "RUNPOD_API_KEY environment variable not set.\n"
            "Store it in Keychain: security add-generic-password -a $USER -s RUNPOD_API_KEY -w <key>\n"
            "Load it in .zshrc: export RUNPOD_API_KEY=$(security find-generic-password -a $USER -s RUNPOD_API_KEY -w)"
        )

    data: dict[str, Any] = {}
    if config_path.exists():
        with open(config_path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

    valid_fields = {f.name for f in fields(RunPodConfig)}
    valid_fields.discard("api_key")  # api_key comes from env, not YAML
    unknown = set(data) - valid_fields
    if unknown:
        raise ValueError(f"Unknown keys in runpod_config.yaml: {unknown}")

    return RunPodConfig(api_key=api_key, **data)
