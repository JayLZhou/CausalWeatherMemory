from __future__ import annotations

import sys
import unittest
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from cwm.adapter import WeatherSynAdapter
from cwm.generation_audit import (
    audit_generated_claims,
    audit_generated_claims_from_mapping,
)
from cwm.rule_loader import load_rule_bundle
from cwm.schema import ObservationSeed, QueryContext
from cwm.working_graph import DynamicReportGraphBuilder


class GenerationAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        memory = load_rule_bundle(PROJECT / "assets" / "weather_causal_rules.v1.json")
        query = QueryContext(
            city="Seattle",
            timestamp=datetime(2022, 2, 3, 10),
            season="winter",
            horizon=4,
        )
        observations = [
            ObservationSeed(
                "obs:low_pressure_center",
                0.9,
                ("Seattle_mean_sea_level_pressure-2022-02-03T10.png",),
            )
        ]
        self.pack = DynamicReportGraphBuilder(memory).build(query, observations)
        self.adapter = WeatherSynAdapter(
            {
                "Pressure_System": {"low_pressure": ["low pressure"]},
                "Event": {"Snow": ["snow"]},
            }
        )
        self.initialization = query.timestamp

    def test_unsupported_generated_weather_claim_fails(self) -> None:
        report = "<<20220203, Thursday>> Report: Low pressure brings snow."
        audit = audit_generated_claims(
            report, self.pack, self.adapter, self.initialization
        )
        self.assertFalse(audit.passed)
        self.assertIn("day1:Event:Snow", audit.unsupported_claims)
        self.assertIn("day1:Pressure_System:low_pressure", audit.supported_claims)

    def test_missing_planned_claim_is_recorded_but_not_hallucination(self) -> None:
        report = "<<20220203, Thursday>> Report: Evidence is limited."
        audit = audit_generated_claims(
            report, self.pack, self.adapter, self.initialization
        )
        self.assertTrue(audit.passed)
        self.assertIn(
            "day1:Pressure_System:low_pressure", audit.missing_planned_claims
        )

    def test_serialized_pack_audit_matches_object_audit(self) -> None:
        report = "<<20220203, Thursday>> Report: Low pressure brings snow."
        object_audit = audit_generated_claims(
            report, self.pack, self.adapter, self.initialization
        )
        mapping_audit = audit_generated_claims_from_mapping(
            report, self.pack.to_dict(), self.adapter, self.initialization
        )
        self.assertEqual(mapping_audit, object_audit)


if __name__ == "__main__":
    unittest.main()
