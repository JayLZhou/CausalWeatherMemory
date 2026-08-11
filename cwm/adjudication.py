from __future__ import annotations

from dataclasses import dataclass

from .memory import CausalMemory


@dataclass(frozen=True)
class ConflictDecision:
    rule_ids: tuple[str, str]
    status: str
    winner_rule_id: str | None
    loser_rule_id: str | None
    confidence_margin: float
    rationale: str


class ConflictAdjudicator:
    """LegalGraphRAG-style explicit adjudication without destructive rule deletion."""

    def __init__(
        self,
        minimum_margin: float = 0.15,
        minimum_winner_confidence: float = 0.65,
        require_provenance: bool = True,
    ) -> None:
        if not 0 <= minimum_margin <= 1:
            raise ValueError("minimum_margin must be in [0, 1]")
        self.minimum_margin = minimum_margin
        self.minimum_winner_confidence = minimum_winner_confidence
        self.require_provenance = require_provenance

    def adjudicate(self, memory: CausalMemory) -> tuple[ConflictDecision, ...]:
        decisions: list[ConflictDecision] = []
        for conflict in memory.rule_conflicts:
            first = memory.rules[conflict.rule_ids[0]]
            second = memory.rules[conflict.rule_ids[1]]
            winner, loser = (
                (first, second) if first.confidence >= second.confidence else (second, first)
            )
            margin = winner.confidence - loser.confidence
            provenance_ready = bool(winner.provenance) and (
                bool(loser.provenance) or not self.require_provenance
            )
            if (
                winner.confidence >= self.minimum_winner_confidence
                and margin >= self.minimum_margin
                and provenance_ready
            ):
                status = "resolved"
                winner_id = winner.id
                loser_id = loser.id
                rationale = "confidence/provenance margin clears adjudication policy"
            else:
                status = "unresolved"
                winner_id = loser_id = None
                rationale = "insufficient confidence margin or provenance"
            memory.record_rule_adjudication(first.id, second.id, winner_id)
            decisions.append(
                ConflictDecision(
                    rule_ids=conflict.rule_ids,
                    status=status,
                    winner_rule_id=winner_id,
                    loser_rule_id=loser_id,
                    confidence_margin=margin,
                    rationale=rationale,
                )
            )
        return tuple(decisions)
