from __future__ import annotations

from pathlib import Path

import yaml

from distributed_rag.schemas import NetworkConfig


def load_yaml(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_network_profiles(path: str | Path) -> dict[str, NetworkConfig]:
    data = load_yaml(path)
    profiles = data.get("profiles", {})
    return {name: NetworkConfig.model_validate(config) for name, config in profiles.items()}
