from __future__ import annotations

from .memory import CausalMemory
from .retrieval import CausalRetriever
from .schema import AuditResult, QueryContext


class ClaimAuditor:
    """Reject report claims without a directed and condition-compatible support path."""

    def __init__(self, memory: CausalMemory, retriever: CausalRetriever | None = None) -> None:
        self.memory = memory
        self.retriever = retriever or CausalRetriever(memory)

    def audit(
        self,
        claim_node_id: str,
        seed_node_ids: set[str],
        query: QueryContext,
        minimum_score: float = 0.20,
    ) -> AuditResult:
        paths = self.retriever.find_paths(
            seed_node_ids,
            claim_node_id,
            query,
            horizon=query.horizon,
        )
        if not paths:
            return AuditResult(False, ("unsupported_claim",))

        valid_paths = []
        conflict_seen = False
        for path in paths:
            if path.score < minimum_score:
                continue
            conflicted = any(
                self.memory.active_conflict_for(self.memory.edges[edge_id], query, query.horizon)
                for edge_id in path.edge_ids
            )
            if conflicted:
                conflict_seen = True
                continue
            valid_paths.append(path)

        if not valid_paths:
            reasons = ("causal_conflict",) if conflict_seen else ("weak_support",)
            return AuditResult(False, reasons, support_paths=paths)

        provenance = tuple(
            sorted(
                {
                    source
                    for path in valid_paths
                    for edge_id in path.edge_ids
                    for source in self.memory.edges[edge_id].provenance
                }
            )
        )
        return AuditResult(
            True,
            ("directed_conditioned_support",),
            support_paths=tuple(valid_paths),
            provenance=provenance,
        )
