from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping


def load_location_metadata(path: Path | None) -> dict[str, dict]:
    if path is None:
        return {}
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("location metadata must be a city-keyed JSON object")
    return {str(city): dict(values) for city, values in payload.items()}


def resolve_location_metadata(
    city: str,
    metadata: Mapping[str, Mapping],
    default_region: str = "",
    default_regimes: tuple[str, ...] = (),
) -> tuple[str, frozenset[str]]:
    values = metadata.get(city, {})
    region = str(values.get("region", default_region))
    regimes = frozenset(values.get("regimes", default_regimes))
    return region, regimes
