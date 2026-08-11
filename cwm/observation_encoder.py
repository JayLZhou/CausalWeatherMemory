from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

from .memory import CausalMemory
from .evidence_policy import evidence_requirements_text, validate_observation_evidence
from .schema import NodeKind, ObservationSeed


def build_observation_prompt(
    memory: CausalMemory,
    image_paths: Iterable[str],
    max_horizon: int = 4,
) -> str:
    """Build the constrained first-stage VLM prompt for meteorological diagnosis."""

    image_paths = tuple(str(path) for path in image_paths)
    observations = sorted(
        (node for node in memory.nodes.values() if node.kind == NodeKind.OBSERVATION),
        key=lambda node: node.id,
    )
    vocabulary = "\n".join(
        f"- {node.id}: {node.label}; evidence={evidence_requirements_text(node)}"
        for node in observations
    )
    evidence = "\n".join(f"- {Path(path).name}" for path in image_paths)
    return f"""You are the diagnostic stage of a weather forecasting system.
Inspect only the supplied meteorological figures. Return a JSON object and no prose.
Select only observation IDs from the closed vocabulary. Do not infer report claims.
Each observation must cite one or more filenames from AVAILABLE EVIDENCE.
Use horizon 1 for the initialization/current field; use 2-{max_horizon} only when the
corresponding forecast-day field is explicitly supplied. Confidence must be in [0,1].

CLOSED OBSERVATION VOCABULARY
{vocabulary}

AVAILABLE EVIDENCE
{evidence}

JSON SCHEMA
{{
  "observations": [
    {{
      "node_id": "obs:...",
      "confidence": 0.0,
      "horizon": 1,
      "evidence_refs": ["exact_filename.png"]
    }}
  ]
}}
"""


def parse_observation_response(
    response: str,
    memory: CausalMemory,
    allowed_evidence: Iterable[str],
) -> tuple[ObservationSeed, ...]:
    """Strictly validate VLM output; unknown nodes/evidence are never admitted."""

    cleaned = response.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"observation model did not return valid JSON: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("observations"), list):
        raise ValueError("observation response must contain an observations list")

    allowed = {str(item) for item in allowed_evidence}
    allowed_basenames = {Path(item).name for item in allowed}
    seeds: dict[tuple[str, int], ObservationSeed] = {}
    for item in payload["observations"]:
        if not isinstance(item, dict):
            raise ValueError("each observation must be an object")
        node_id = str(item.get("node_id", ""))
        node = memory.nodes.get(node_id)
        if node is None or node.kind != NodeKind.OBSERVATION:
            raise ValueError(f"unknown or non-observation node: {node_id}")
        evidence_refs = tuple(str(ref) for ref in item.get("evidence_refs", []))
        if not evidence_refs:
            raise ValueError(f"observation {node_id} has no evidence")
        invalid_evidence = [
            ref for ref in evidence_refs if ref not in allowed and Path(ref).name not in allowed_basenames
        ]
        if invalid_evidence:
            raise ValueError(f"observation {node_id} cites unavailable evidence: {invalid_evidence}")
        validate_observation_evidence(node, evidence_refs)
        seed = ObservationSeed(
            node_id=node_id,
            confidence=float(item["confidence"]),
            evidence_refs=evidence_refs,
            horizon=int(item.get("horizon", 1)),
        )
        key = (seed.node_id, seed.horizon)
        existing = seeds.get(key)
        if existing is None or seed.confidence > existing.confidence:
            seeds[key] = seed
    return tuple(seeds[key] for key in sorted(seeds))
