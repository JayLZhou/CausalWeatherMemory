from __future__ import annotations

import heapq
from collections import defaultdict
from dataclasses import dataclass

from .adapter import AdaptedSample
from .schema import (
    CausalEdge,
    CausalRule,
    Claim,
    Episode,
    Evidence,
    Node,
    NodeKind,
    QueryContext,
)


_CAUSAL_LAYER = {
    NodeKind.OBSERVATION: 0,
    NodeKind.DIAGNOSTIC: 1,
    NodeKind.PHENOMENON: 1,
    NodeKind.CLAIM: 2,
}


@dataclass(frozen=True)
class ConflictRecord:
    edge_ids: tuple[str, str]
    reason: str


@dataclass(frozen=True)
class RuleConflictRecord:
    rule_ids: tuple[str, str]
    reason: str


@dataclass(frozen=True)
class RuleMemoryStatistics:
    """Train-only causal responsibility retained for inference-time retrieval."""

    path_exposures: int
    interventional_exposures: int
    necessity_rate: float | None
    mean_score_effect: float | None
    empirical_precision: float | None


class CausalMemory:
    """Persistent causal schema + episodic fact/evidence memory."""

    def __init__(self, allowed_years: frozenset[int] = frozenset(range(2017, 2022))) -> None:
        self.allowed_years = allowed_years
        self.nodes: dict[str, Node] = {}
        self.edges: dict[str, CausalEdge] = {}
        self.outgoing: dict[str, list[str]] = defaultdict(list)
        self.incoming: dict[str, list[str]] = defaultdict(list)
        self.episodes: dict[str, Episode] = {}
        self.evidence: dict[str, Evidence] = {}
        self.claims: dict[str, Claim] = {}
        self.conflicts: list[ConflictRecord] = []
        self.rules: dict[str, CausalRule] = {}
        self.rule_memory: dict[str, RuleMemoryStatistics] = {}
        self.rule_conflicts: list[RuleConflictRecord] = []
        self.rule_adjudications: dict[frozenset[str], str | None] = {}
        self.inference_defaults: dict[str, float] = {"lag_decay": 0.85}

    def add_node(self, node: Node) -> None:
        existing = self.nodes.get(node.id)
        if existing and existing != node:
            raise ValueError(f"node id collision: {node.id}")
        self.nodes[node.id] = node

    def add_edge(self, edge: CausalEdge) -> None:
        if edge.source not in self.nodes or edge.target not in self.nodes:
            raise KeyError("causal edge endpoints must be registered nodes")
        existing = self.edges.get(edge.id)
        if existing and existing != edge:
            raise ValueError(f"edge id collision: {edge.id}")
        if existing:
            return

        self._validate_hierarchical_dependencies(((edge.source, edge.target),), edge.id)

        for candidate in self.edges.values():
            same_dependency = (
                candidate.source == edge.source
                and candidate.target == edge.target
                and candidate.relation == edge.relation
            )
            if (
                same_dependency
                and candidate.sign != edge.sign
                and candidate.conditions.overlaps(edge.conditions)
            ):
                self.conflicts.append(
                    ConflictRecord(
                        edge_ids=(candidate.id, edge.id),
                        reason="opposite signs under overlapping conditions",
                    )
                )
        self.edges[edge.id] = edge
        self.outgoing[edge.source].append(edge.id)
        self.incoming[edge.target].append(edge.id)

    def add_rule(self, rule: CausalRule) -> None:
        missing = [node_id for node_id in (*rule.premises, rule.target) if node_id not in self.nodes]
        if missing:
            raise KeyError(f"causal rule references missing nodes: {missing}")
        existing = self.rules.get(rule.id)
        if existing and existing != rule:
            raise ValueError(f"rule id collision: {rule.id}")
        if existing:
            return
        self._validate_hierarchical_dependencies(
            tuple((premise, rule.target) for premise in rule.premises), rule.id
        )
        for candidate in self.rules.values():
            same_gate = (
                set(candidate.premises) == set(rule.premises)
                and candidate.target == rule.target
                and candidate.relation == rule.relation
            )
            if (
                same_gate
                and candidate.sign != rule.sign
                and candidate.conditions.overlaps(rule.conditions)
            ):
                self.rule_conflicts.append(
                    RuleConflictRecord(
                        rule_ids=(candidate.id, rule.id),
                        reason="opposite rule conclusions under overlapping conditions",
                    )
                )
        self.rules[rule.id] = rule

    def _validate_hierarchical_dependencies(
        self, new_pairs: tuple[tuple[str, str], ...], dependency_id: str
    ) -> None:
        for source, target in new_pairs:
            source_kind = self.nodes[source].kind
            target_kind = self.nodes[target].kind
            if source_kind not in _CAUSAL_LAYER or target_kind not in _CAUSAL_LAYER:
                raise ValueError(
                    f"causal dependency {dependency_id} cannot use discourse nodes"
                )
            if source_kind == NodeKind.CLAIM:
                raise ValueError(
                    f"causal dependency {dependency_id} violates claim terminality"
                )
            if target_kind == NodeKind.OBSERVATION:
                raise ValueError(
                    f"causal dependency {dependency_id} cannot target an observation"
                )
            if _CAUSAL_LAYER[source_kind] > _CAUSAL_LAYER[target_kind]:
                raise ValueError(
                    f"causal dependency {dependency_id} reverses the module hierarchy"
                )

        adjacency: dict[str, set[str]] = defaultdict(set)
        for edge in self.edges.values():
            adjacency[edge.source].add(edge.target)
        for rule in self.rules.values():
            for premise in rule.premises:
                adjacency[premise].add(rule.target)
        for source, target in new_pairs:
            adjacency[source].add(target)

        indegree = {node_id: 0 for node_id in self.nodes}
        for targets in adjacency.values():
            for target_id in targets:
                indegree[target_id] += 1
        ready = [node_id for node_id, degree in indegree.items() if degree == 0]
        heapq.heapify(ready)
        visited = 0
        while ready:
            node_id = heapq.heappop(ready)
            visited += 1
            for target_id in sorted(adjacency.get(node_id, ())):
                indegree[target_id] -= 1
                if indegree[target_id] == 0:
                    heapq.heappush(ready, target_id)
        if visited != len(indegree):
            raise ValueError(
                f"causal dependency {dependency_id} creates a directed cycle"
            )

    def set_rule_memory(self, rule_id: str, statistics: RuleMemoryStatistics) -> None:
        if rule_id not in self.rules:
            raise KeyError(f"rule memory references unknown rule: {rule_id}")
        if statistics.path_exposures < 0 or statistics.interventional_exposures < 0:
            raise ValueError("rule-memory exposures must be non-negative")
        if statistics.interventional_exposures > statistics.path_exposures:
            raise ValueError("interventional exposures cannot exceed path exposures")
        expected_necessity = (
            statistics.interventional_exposures / statistics.path_exposures
            if statistics.path_exposures
            else None
        )
        if statistics.necessity_rate is not None and expected_necessity is None:
            raise ValueError("necessity_rate requires at least one path exposure")
        if (
            statistics.necessity_rate is not None
            and expected_necessity is not None
            and abs(statistics.necessity_rate - expected_necessity) > 1e-9
        ):
            raise ValueError("necessity_rate is inconsistent with exposure counts")
        if statistics.interventional_exposures > 0 and statistics.necessity_rate is None:
            raise ValueError("interventional exposures require necessity_rate")
        for name, value in (
            ("necessity_rate", statistics.necessity_rate),
            ("empirical_precision", statistics.empirical_precision),
        ):
            if value is not None and not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if statistics.mean_score_effect is not None and statistics.mean_score_effect < 0:
            raise ValueError("mean_score_effect must be non-negative")
        self.rule_memory[rule_id] = statistics

    def active_rule_conflict_for(self, rule: CausalRule, query: QueryContext, horizon: int) -> bool:
        for conflict in self.rule_conflicts:
            if rule.id not in conflict.rule_ids:
                continue
            other_id = conflict.rule_ids[0] if conflict.rule_ids[1] == rule.id else conflict.rule_ids[1]
            other = self.rules.get(other_id)
            if other and other.conditions.matches(query, horizon=horizon):
                decision = self.rule_adjudications.get(frozenset(conflict.rule_ids), "missing")
                if decision == rule.id:
                    continue
                return True
        return False

    def rule_adjudication_status(
        self, rule_id: str, query: QueryContext, horizon: int
    ) -> str:
        for conflict in self.rule_conflicts:
            if rule_id not in conflict.rule_ids:
                continue
            other_id = conflict.rule_ids[0] if conflict.rule_ids[1] == rule_id else conflict.rule_ids[1]
            other = self.rules[other_id]
            if not other.conditions.matches(query, horizon=horizon):
                continue
            key = frozenset(conflict.rule_ids)
            if key not in self.rule_adjudications or self.rule_adjudications[key] is None:
                return "unresolved"
            return "winner" if self.rule_adjudications[key] == rule_id else "loser"
        return "none"

    def record_rule_adjudication(
        self, first_rule_id: str, second_rule_id: str, winner_rule_id: str | None
    ) -> None:
        key = frozenset({first_rule_id, second_rule_id})
        if len(key) != 2:
            raise ValueError("adjudication requires two distinct rules")
        known_conflict = any(frozenset(item.rule_ids) == key for item in self.rule_conflicts)
        if not known_conflict:
            raise KeyError("cannot adjudicate a rule pair that is not an active conflict record")
        if winner_rule_id is not None and winner_rule_id not in key:
            raise ValueError("adjudication winner must belong to the conflict pair")
        self.rule_adjudications[key] = winner_rule_id

    def add_adapted_sample(self, sample: AdaptedSample) -> None:
        if sample.episode.timestamp.year not in self.allowed_years:
            raise ValueError("episode would leak outside the training-memory split")
        self._validate_episode_causal_traces(sample)
        if sample.episode.id in self.episodes:
            return
        self.episodes[sample.episode.id] = sample.episode
        self.evidence.update({item.id: item for item in sample.evidence})
        self.claims.update({item.id: item for item in sample.claims})

    def _validate_episode_causal_traces(self, sample: AdaptedSample) -> None:
        claims = {claim.id: claim for claim in sample.claims}
        episode = sample.episode
        query = QueryContext(
            city=episode.city,
            timestamp=episode.timestamp,
            season=episode.season,
            horizon=4,
            region=episode.region,
            regimes=episode.regimes,
            observed_states=episode.observed_states,
        )
        for trace in episode.causal_claim_traces:
            claim = claims.get(trace.claim_id)
            if claim is None:
                raise KeyError(
                    f"episode causal trace references unknown claim: {trace.claim_id}"
                )
            trace_key = (trace.horizon, trace.aspect, trace.label)
            claim_key = (claim.horizon, claim.aspect, claim.label)
            if trace_key != claim_key:
                raise ValueError("episode causal trace metadata does not match its claim")

            unknown_rules = sorted(
                {
                    rule_id
                    for _, rule_id in trace.rule_motifs
                    if rule_id not in self.rules
                }
            )
            if unknown_rules:
                raise KeyError(
                    f"episode causal motif references unknown rules: {unknown_rules}"
                )

            selected = tuple(
                (horizon, self.rules[rule_id])
                for horizon, rule_id in trace.rule_motifs
            )
            for horizon, rule in selected:
                if not rule.conditions.matches(query, horizon=horizon):
                    raise ValueError(
                        f"episode causal trace uses inapplicable rule: {rule.id}"
                    )

            terminal = tuple(
                (horizon, rule)
                for horizon, rule in selected
                if self.nodes[rule.target].kind == NodeKind.CLAIM
            )
            if not terminal:
                raise ValueError("episode causal trace has no terminal claim rule")
            for horizon, rule in terminal:
                node = self.nodes[rule.target]
                node_key = (
                    horizon,
                    str(node.attributes.get("aspect", "Unknown")),
                    str(node.attributes.get("label", node.label)),
                )
                if rule.sign != 1 or node_key != trace_key:
                    raise ValueError(
                        "episode causal trace terminates in a different claim"
                    )

            seed_motifs = set(trace.seed_motifs)
            for seed_horizon, seed_id in seed_motifs:
                if seed_id not in self.nodes:
                    raise KeyError(
                        f"episode causal trace references unknown seed: {seed_id}"
                    )
                if self.nodes[seed_id].kind != NodeKind.OBSERVATION:
                    raise ValueError("episode causal trace seed is not an observation")
                if seed_id not in episode.observed_states:
                    raise ValueError(
                        "episode causal trace seed is absent from episode observations"
                    )

            def supports_premise(
                target_horizon: int, rule: CausalRule, premise_id: str
            ) -> bool:
                for source_horizon, source_rule in selected:
                    lag = target_horizon - source_horizon
                    if (
                        source_rule.target == premise_id
                        and rule.lag_days[0] <= lag <= rule.lag_days[1]
                    ):
                        return True
                for seed_horizon, seed_id in seed_motifs:
                    lag = target_horizon - seed_horizon
                    if (
                        seed_id == premise_id
                        and rule.lag_days[0] <= lag <= rule.lag_days[1]
                    ):
                        return True
                return False

            for horizon, rule in selected:
                missing = [
                    premise
                    for premise in rule.premises
                    if not supports_premise(horizon, rule, premise)
                ]
                if missing:
                    raise ValueError(
                        f"episode causal trace is disconnected at {rule.id}: {missing}"
                    )

            for seed_horizon, seed_id in seed_motifs:
                consumed = any(
                    seed_id in rule.premises
                    and rule.lag_days[0] <= horizon - seed_horizon <= rule.lag_days[1]
                    for horizon, rule in selected
                )
                if not consumed:
                    raise ValueError(
                        f"episode causal trace has unused seed: {seed_id}"
                    )

            for horizon, rule in selected:
                if self.nodes[rule.target].kind == NodeKind.CLAIM:
                    continue
                consumed = any(
                    rule.target in downstream.premises
                    and downstream.lag_days[0]
                    <= downstream_horizon - horizon
                    <= downstream.lag_days[1]
                    for downstream_horizon, downstream in selected
                )
                if not consumed:
                    raise ValueError(
                        f"episode causal trace has dangling rule: {rule.id}"
                    )

    def active_edges(self, query: QueryContext, horizon: int | None = None) -> tuple[CausalEdge, ...]:
        return tuple(
            edge
            for edge in self.edges.values()
            if edge.conditions.matches(query, horizon=horizon)
        )

    def active_conflict_for(self, edge: CausalEdge, query: QueryContext, horizon: int) -> bool:
        for conflict in self.conflicts:
            if edge.id not in conflict.edge_ids:
                continue
            other_id = conflict.edge_ids[0] if conflict.edge_ids[1] == edge.id else conflict.edge_ids[1]
            other = self.edges.get(other_id)
            if other and other.conditions.matches(query, horizon=horizon):
                return True
        return False

    def assert_leak_free(self) -> None:
        leaked = [episode.id for episode in self.episodes.values() if episode.timestamp.year not in self.allowed_years]
        if leaked:
            raise AssertionError(f"out-of-split episodes in memory: {leaked}")
