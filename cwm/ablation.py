from __future__ import annotations

import json
from pathlib import Path

from .working_graph import AblationConfig


def load_ablation(path: Path | None, name: str) -> AblationConfig:
    if path is None:
        return AblationConfig(name=name)
    with path.open(encoding="utf-8") as handle:
        configurations = json.load(handle)
    if name not in configurations:
        raise KeyError(f"unknown ablation: {name}")
    return AblationConfig(name=name, **configurations[name])
