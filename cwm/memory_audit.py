from __future__ import annotations

import heapq
from collections import defaultdict
from dataclasses import asdict, dataclass

from .memory import CausalMemory


@dataclass(frozen=True)
class MemoryAuditReport:
    hierarchy_valid: bool
    nodes: int
    nodes_by_kind: dict[str, int]
    pairwise_edges: int
    conjunctive_rules: int
    multi_premise_rules: int
    inhibitory_rules: int
    conditioned_rules: int
    cross_module_rules: int
    max_dependency_depth: int
    edge_conflicts: int
    rule_conflicts: int
    rule_memory_records: int
    rule_memory_coverage: float
    interventional_rule_records: int
    mean_necessity_rate: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def audit_memory(memory: CausalMemory) -> MemoryAuditReport:
    nodes_by_kind: dict[str, int] = defaultdict(int)
    for node in memory.nodes.values():
        nodes_by_kind[node.kind.value] += 1

    adjacency: dict[str, set[str]] = defaultdict(set)
    for edge in memory.edges.values():
        adjacency[edge.source].add(edge.target)
    for rule in memory.rules.values():
        for premise in rule.premises:
            adjacency[premise].add(rule.target)

    indegree = {node_id: 0 for node_id in memory.nodes}
    for targets in adjacency.values():
        for target in targets:
            indegree[target] += 1
    ready = [node_id for node_id, degree in indegree.items() if degree == 0]
    heapq.heapify(ready)
    depth = {node_id: 0 for node_id in memory.nodes}
    visited = 0
    while ready:
        node_id = heapq.heappop(ready)
        visited += 1
        for target in sorted(adjacency.get(node_id, ())):
            depth[target] = max(depth[target], depth[node_id] + 1)
            indegree[target] -= 1
            if indegree[target] == 0:
                heapq.heappush(ready, target)
    if visited != len(memory.nodes):
        raise AssertionError("memory audit encountered a directed cycle")

    conditioned_rules = sum(
        bool(rule.conditions.regions)
        or bool(rule.conditions.seasons)
        or bool(rule.conditions.regimes)
        or rule.conditions.min_horizon != 1
        or rule.conditions.max_horizon != 4
        for rule in memory.rules.values()
    )
    cross_module_rules = sum(
        any(
            memory.nodes[premise].kind != memory.nodes[rule.target].kind
            for premise in rule.premises
        )
        for rule in memory.rules.values()
    )
    necessity_values = [
        item.necessity_rate
        for item in memory.rule_memory.values()
        if item.necessity_rate is not None
    ]
    rule_count = len(memory.rules)
    return MemoryAuditReport(
        hierarchy_valid=True,
        nodes=len(memory.nodes),
        nodes_by_kind=dict(sorted(nodes_by_kind.items())),
        pairwise_edges=len(memory.edges),
        conjunctive_rules=rule_count,
        multi_premise_rules=sum(len(rule.premises) > 1 for rule in memory.rules.values()),
        inhibitory_rules=sum(rule.sign < 0 for rule in memory.rules.values()),
        conditioned_rules=conditioned_rules,
        cross_module_rules=cross_module_rules,
        max_dependency_depth=max(depth.values(), default=0),
        edge_conflicts=len(memory.conflicts),
        rule_conflicts=len(memory.rule_conflicts),
        rule_memory_records=len(memory.rule_memory),
        rule_memory_coverage=(len(memory.rule_memory) / rule_count if rule_count else 0.0),
        interventional_rule_records=sum(
            item.interventional_exposures > 0 for item in memory.rule_memory.values()
        ),
        mean_necessity_rate=(
            sum(necessity_values) / len(necessity_values)
            if necessity_values
            else None
        ),
    )
