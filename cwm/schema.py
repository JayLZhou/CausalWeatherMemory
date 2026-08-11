from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Mapping


class NodeKind(str, Enum):
    OBSERVATION = "observation"
    DIAGNOSTIC = "diagnostic"
    PHENOMENON = "phenomenon"
    CLAIM = "claim"
    DISCOURSE_SLOT = "discourse_slot"


@dataclass(frozen=True)
class Conditions:
    """Applicability of a causal dependency.

    Empty categorical sets are wildcards. Horizons are inclusive report-day
    indices, where day 1 is the first forecast day.
    """

    regions: frozenset[str] = frozenset()
    seasons: frozenset[str] = frozenset()
    regimes: frozenset[str] = frozenset()
    min_horizon: int = 1
    max_horizon: int = 4

    def matches(self, query: "QueryContext", horizon: int | None = None) -> bool:
        requested_horizon = query.horizon if horizon is None else horizon
        return (
            (not self.regions or query.region in self.regions or query.city in self.regions)
            and (not self.seasons or query.season in self.seasons)
            and (not self.regimes or bool(self.regimes.intersection(query.regimes)))
            and self.min_horizon <= requested_horizon <= self.max_horizon
        )

    def overlaps(self, other: "Conditions") -> bool:
        def categorical_overlap(left: frozenset[str], right: frozenset[str]) -> bool:
            return not left or not right or bool(left.intersection(right))

        return (
            categorical_overlap(self.regions, other.regions)
            and categorical_overlap(self.seasons, other.seasons)
            and categorical_overlap(self.regimes, other.regimes)
            and max(self.min_horizon, other.min_horizon)
            <= min(self.max_horizon, other.max_horizon)
        )


@dataclass(frozen=True)
class Node:
    id: str
    kind: NodeKind
    label: str
    attributes: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CausalEdge:
    id: str
    source: str
    target: str
    relation: str
    sign: int
    confidence: float
    conditions: Conditions = Conditions()
    lag_days: tuple[int, int] = (0, 0)
    provenance: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.sign not in {-1, 0, 1}:
            raise ValueError("edge sign must be -1, 0, or 1")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("edge confidence must be in [0, 1]")
        if self.lag_days[0] > self.lag_days[1]:
            raise ValueError("invalid lag range")


@dataclass(frozen=True)
class CausalRule:
    """A conjunctive, directed causal gate.

    Unlike a collection of pairwise graph edges, the rule fires only when every
    premise has positive support. ``sign=-1`` represents counterevidence for the
    target and cannot activate downstream premises.
    """

    id: str
    premises: tuple[str, ...]
    target: str
    relation: str
    sign: int
    confidence: float
    conditions: Conditions = Conditions()
    lag_days: tuple[int, int] = (0, 0)
    provenance: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.premises:
            raise ValueError("causal rule must have at least one premise")
        if len(set(self.premises)) != len(self.premises):
            raise ValueError("causal rule premises must be unique")
        if self.sign not in {-1, 1}:
            raise ValueError("causal rule sign must be -1 or 1")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("causal rule confidence must be in [0, 1]")
        if self.lag_days[0] < 0 or self.lag_days[0] > self.lag_days[1]:
            raise ValueError("invalid causal rule lag range")


@dataclass(frozen=True)
class Evidence:
    id: str
    episode_id: str
    city: str
    timestamp: datetime
    variable: str
    source_path: str
    summary: str = ""


@dataclass(frozen=True)
class Claim:
    id: str
    episode_id: str
    aspect: str
    label: str
    horizon: int
    confidence: float = 1.0
    evidence_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class EpisodeClaimTrace:
    claim_id: str
    horizon: int
    aspect: str
    label: str
    rule_motifs: tuple[tuple[int, str], ...]
    seed_motifs: tuple[tuple[int, str], ...]

    def __post_init__(self) -> None:
        if not 1 <= self.horizon <= 4:
            raise ValueError("episode claim trace horizon must be in [1, 4]")
        if not self.rule_motifs:
            raise ValueError("episode claim trace requires at least one causal rule")
        if len(set(self.rule_motifs)) != len(self.rule_motifs):
            raise ValueError("episode claim trace rule motifs must be unique")
        if len(set(self.seed_motifs)) != len(self.seed_motifs):
            raise ValueError("episode claim trace seed motifs must be unique")
        invalid_horizons = [
            item
            for item in (*self.rule_motifs, *self.seed_motifs)
            if not 1 <= item[0] <= 4 or not item[1]
        ]
        if invalid_horizons:
            raise ValueError(f"invalid episode claim trace motifs: {invalid_horizons}")


@dataclass(frozen=True)
class Episode:
    id: str
    city: str
    timestamp: datetime
    season: str
    evidence_ids: tuple[str, ...]
    claim_ids: tuple[str, ...]
    observed_states: frozenset[str] = frozenset()
    report_digest: str = ""
    region: str = ""
    regimes: frozenset[str] = frozenset()
    aspect_coverage: frozenset[tuple[int, str]] = frozenset()
    causal_claim_traces: tuple[EpisodeClaimTrace, ...] = ()

    def __post_init__(self) -> None:
        claim_ids = [trace.claim_id for trace in self.causal_claim_traces]
        if len(set(claim_ids)) != len(claim_ids):
            raise ValueError("episode causal claim traces must have unique claim IDs")
        invalid_coverage = sorted(
            (horizon, aspect)
            for horizon, aspect in self.aspect_coverage
            if not 1 <= horizon <= 4 or not aspect
        )
        if invalid_coverage:
            raise ValueError(
                f"invalid episode day-aspect coverage: {invalid_coverage}"
            )

    @property
    def causal_rule_motifs(self) -> frozenset[tuple[int, str]]:
        return frozenset(
            motif
            for trace in self.causal_claim_traces
            for motif in trace.rule_motifs
        )

    @property
    def grounded_claim_ids(self) -> frozenset[str]:
        return frozenset(trace.claim_id for trace in self.causal_claim_traces)


@dataclass(frozen=True)
class QueryContext:
    city: str
    timestamp: datetime
    season: str
    horizon: int
    region: str = ""
    regimes: frozenset[str] = frozenset()
    observed_states: frozenset[str] = frozenset()


@dataclass(frozen=True)
class ObservationSeed:
    node_id: str
    confidence: float
    evidence_refs: tuple[str, ...] = ()
    horizon: int = 1

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("observation confidence must be in [0, 1]")
        if not 1 <= self.horizon <= 4:
            raise ValueError("observation horizon must be in [1, 4]")


@dataclass(frozen=True)
class CausalPath:
    node_ids: tuple[str, ...]
    edge_ids: tuple[str, ...]
    score: float


@dataclass(frozen=True)
class AuditResult:
    accepted: bool
    reasons: tuple[str, ...]
    support_paths: tuple[CausalPath, ...] = ()
    provenance: tuple[str, ...] = ()
