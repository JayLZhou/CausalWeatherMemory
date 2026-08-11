from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

from .schema import ObservationSeed, QueryContext
from .working_graph import AblationConfig, DynamicReportGraphBuilder


@dataclass(frozen=True)
class MaskEffect:
    claim_key: str
    masked_seed_id: str
    seed_role: str
    baseline_causal_score: float
    masked_causal_score: float
    absolute_drop: float
    normalized_drop: float
    remains_accepted: bool


@dataclass(frozen=True)
class CounterfactualReport:
    accepted_baseline_claims: int
    mask_effects: tuple[MaskEffect, ...]
    required_seed_mean_normalized_drop: float | None
    required_seed_necessity_rate: float | None
    unused_seed_mean_absolute_change: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def audit_counterfactual_sensitivity(
    builder: DynamicReportGraphBuilder,
    query: QueryContext,
    observations: Iterable[ObservationSeed],
    ablation: AblationConfig = AblationConfig(),
) -> CounterfactualReport:
    observations = tuple(observations)
    baseline = builder.build(query, observations, ablation=ablation)
    baseline_claims = {
        (claim.horizon, claim.aspect, claim.label): claim
        for claim in baseline.claims
        if claim.status == "accepted"
    }
    effects: list[MaskEffect] = []

    for masked in observations:
        retained = tuple(item for item in observations if item is not masked)
        counterfactual = builder.build(query, retained, ablation=ablation)
        counterfactual_claims = {
            (claim.horizon, claim.aspect, claim.label): claim
            for claim in counterfactual.claims
        }
        for key, baseline_claim in baseline_claims.items():
            changed = counterfactual_claims.get(key)
            masked_score = changed.causal_score if changed else 0.0
            drop = baseline_claim.causal_score - masked_score
            role = "required" if masked.node_id in baseline_claim.seed_ids else "unused_control"
            effects.append(
                MaskEffect(
                    claim_key=f"day{key[0]}:{key[1]}:{key[2]}",
                    masked_seed_id=masked.node_id,
                    seed_role=role,
                    baseline_causal_score=baseline_claim.causal_score,
                    masked_causal_score=masked_score,
                    absolute_drop=drop,
                    normalized_drop=(drop / baseline_claim.causal_score)
                    if baseline_claim.causal_score
                    else 0.0,
                    remains_accepted=bool(changed and changed.status == "accepted"),
                )
            )

    required = [item for item in effects if item.seed_role == "required"]
    controls = [item for item in effects if item.seed_role == "unused_control"]
    return CounterfactualReport(
        accepted_baseline_claims=len(baseline_claims),
        mask_effects=tuple(effects),
        required_seed_mean_normalized_drop=(
            sum(item.normalized_drop for item in required) / len(required) if required else None
        ),
        required_seed_necessity_rate=(
            sum(not item.remains_accepted for item in required) / len(required) if required else None
        ),
        unused_seed_mean_absolute_change=(
            sum(abs(item.absolute_drop) for item in controls) / len(controls) if controls else None
        ),
    )
