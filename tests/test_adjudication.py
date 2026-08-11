from __future__ import annotations

import sys
import unittest
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from cwm.adjudication import ConflictAdjudicator
from cwm.memory import CausalMemory
from cwm.schema import CausalRule, Node, NodeKind, ObservationSeed, QueryContext
from cwm.working_graph import DynamicReportGraphBuilder


def make_memory(positive_confidence: float, negative_confidence: float) -> CausalMemory:
    memory = CausalMemory()
    memory.add_node(Node("obs:x", NodeKind.OBSERVATION, "observed x"))
    memory.add_node(
        Node(
            "claim:y",
            NodeKind.CLAIM,
            "outcome y",
            {"aspect": "Event", "label": "Y"},
        )
    )
    memory.add_rule(
        CausalRule(
            "rule:positive",
            ("obs:x",),
            "claim:y",
            "supports",
            1,
            positive_confidence,
            lag_days=(0, 0),
            provenance=("calibration:positive",),
        )
    )
    memory.add_rule(
        CausalRule(
            "rule:negative",
            ("obs:x",),
            "claim:y",
            "supports",
            -1,
            negative_confidence,
            lag_days=(0, 0),
            provenance=("calibration:negative",),
        )
    )
    return memory


def query() -> QueryContext:
    return QueryContext(
        city="Seattle",
        timestamp=datetime(2022, 2, 3, 10),
        season="winter",
        horizon=1,
    )


def claim_status(memory: CausalMemory) -> str:
    pack = DynamicReportGraphBuilder(memory).build(
        query(), [ObservationSeed("obs:x", 1.0, ("x.png",))]
    )
    return next(claim.status for claim in pack.claims if claim.node_id == "claim:y")


class AdjudicationTests(unittest.TestCase):
    def test_clear_positive_winner_changes_unresolved_to_accepted(self) -> None:
        memory = make_memory(0.90, 0.55)
        self.assertEqual(claim_status(memory), "uncertain")
        decisions = ConflictAdjudicator().adjudicate(memory)
        self.assertEqual(decisions[0].winner_rule_id, "rule:positive")
        self.assertEqual(claim_status(memory), "accepted")

    def test_close_conflict_remains_unresolved(self) -> None:
        memory = make_memory(0.90, 0.82)
        decisions = ConflictAdjudicator().adjudicate(memory)
        self.assertEqual(decisions[0].status, "unresolved")
        self.assertEqual(claim_status(memory), "uncertain")

    def test_clear_negative_winner_rejects_positive_claim(self) -> None:
        memory = make_memory(0.60, 0.95)
        decisions = ConflictAdjudicator().adjudicate(memory)
        self.assertEqual(decisions[0].winner_rule_id, "rule:negative")
        self.assertEqual(claim_status(memory), "rejected")


if __name__ == "__main__":
    unittest.main()
