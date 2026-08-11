from __future__ import annotations

from typing import Iterable

from .adapter import WeatherSynAdapter
from .schema import Node


def evidence_requirements_text(node: Node) -> str:
    groups = node.attributes.get("evidence_variable_groups", [])
    rendered_groups = ["(" + " OR ".join(str(item) for item in group) + ")" for group in groups]
    parts = [" AND ".join(rendered_groups)] if rendered_groups else ["unspecified"]
    timestamps = int(node.attributes.get("minimum_distinct_timestamps", 1))
    if timestamps > 1:
        parts.append(f"at least {timestamps} distinct timestamps")
    if node.attributes.get("proxy_only"):
        parts.append("proxy only; use conservative confidence")
    return "; ".join(parts)


def validate_observation_evidence(node: Node, evidence_refs: Iterable[str]) -> None:
    refs = tuple(str(item) for item in evidence_refs)
    if not refs:
        raise ValueError(f"observation {node.id} has no evidence")
    groups = tuple(
        frozenset(str(variable) for variable in group)
        for group in node.attributes.get("evidence_variable_groups", [])
    )
    if not groups:
        raise ValueError(f"observation node {node.id} has no evidence-variable policy")

    parsed = []
    for ref in refs:
        try:
            parsed.append(WeatherSynAdapter.parse_image_filename(ref))
        except ValueError as exc:
            raise ValueError(f"observation {node.id} cites an unparsable evidence file: {ref}") from exc
    cities = {city for city, _, _ in parsed}
    if len(cities) != 1:
        raise ValueError(f"observation {node.id} mixes evidence from multiple cities")
    variables = {variable for _, variable, _ in parsed}
    allowed_variables = frozenset().union(*groups)
    unexpected = variables.difference(allowed_variables)
    if unexpected:
        raise ValueError(
            f"observation {node.id} cites incompatible variables: {sorted(unexpected)}"
        )
    missing_groups = [sorted(group) for group in groups if not variables.intersection(group)]
    if missing_groups:
        raise ValueError(
            f"observation {node.id} lacks required variable groups: {missing_groups}"
        )
    distinct_timestamps = len({timestamp for _, _, timestamp in parsed})
    minimum_timestamps = int(node.attributes.get("minimum_distinct_timestamps", 1))
    if distinct_timestamps < minimum_timestamps:
        raise ValueError(
            f"observation {node.id} requires {minimum_timestamps} distinct timestamps, "
            f"found {distinct_timestamps}"
        )
