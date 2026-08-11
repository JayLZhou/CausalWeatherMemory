from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from .memory import CausalMemory, RuleMemoryStatistics
from .schema import CausalRule, Conditions, Node, NodeKind


def _conditions(data: Mapping[str, Any] | None) -> Conditions:
    values = data or {}
    return Conditions(
        regions=frozenset(values.get("regions", [])),
        seasons=frozenset(values.get("seasons", [])),
        regimes=frozenset(values.get("regimes", [])),
        min_horizon=int(values.get("min_horizon", 1)),
        max_horizon=int(values.get("max_horizon", 4)),
    )


def load_rule_bundle(path: str | Path, memory: CausalMemory | None = None) -> CausalMemory:
    """Load a versioned physics-informed starter schema from JSON."""

    target = memory or CausalMemory()
    with Path(path).open(encoding="utf-8") as handle:
        bundle = json.load(handle)
    if bundle.get("schema_version") != "1.0":
        raise ValueError("unsupported causal rule schema_version")
    target.inference_defaults.update(
        {
            str(key): float(value)
            for key, value in bundle.get("inference_defaults", {}).items()
        }
    )

    for item in bundle.get("nodes", []):
        kind = NodeKind(item["kind"])
        if kind == NodeKind.OBSERVATION and not item.get("attributes", {}).get(
            "evidence_variable_groups"
        ):
            raise ValueError(f"observation node lacks evidence policy: {item['id']}")
        target.add_node(
            Node(
                id=item["id"],
                kind=kind,
                label=item["label"],
                attributes=item.get("attributes", {}),
            )
        )
    for item in bundle.get("rules", []):
        target.add_rule(
            CausalRule(
                id=item["id"],
                premises=tuple(item["premises"]),
                target=item["target"],
                relation=item.get("relation", "supports"),
                sign=int(item.get("sign", 1)),
                confidence=float(item["confidence"]),
                conditions=_conditions(item.get("conditions")),
                lag_days=tuple(item.get("lag_days", [0, 0])),
                provenance=tuple(item.get("provenance", [])),
            )
        )
        statistics = item.get("memory_statistics")
        if statistics is not None:
            target.set_rule_memory(
                str(item["id"]),
                RuleMemoryStatistics(
                    path_exposures=int(statistics.get("path_exposures", 0)),
                    interventional_exposures=int(
                        statistics.get("interventional_exposures", 0)
                    ),
                    necessity_rate=(
                        float(statistics["necessity_rate"])
                        if statistics.get("necessity_rate") is not None
                        else None
                    ),
                    mean_score_effect=(
                        float(statistics["mean_score_effect"])
                        if statistics.get("mean_score_effect") is not None
                        else None
                    ),
                    empirical_precision=(
                        float(statistics["empirical_precision"])
                        if statistics.get("empirical_precision") is not None
                        else None
                    ),
                ),
            )
    return target
