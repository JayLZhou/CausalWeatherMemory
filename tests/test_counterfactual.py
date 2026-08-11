from __future__ import annotations

import json
import sys
import unittest
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from cwm.counterfactual import audit_counterfactual_sensitivity
from cwm.rule_loader import load_rule_bundle
from cwm.schema import ObservationSeed, QueryContext
from cwm.working_graph import DynamicReportGraphBuilder


class CounterfactualTests(unittest.TestCase):
    def test_required_weather_seed_changes_claim_but_unused_control_does_not(self) -> None:
        record = json.loads((PROJECT / "examples" / "sample_observations.json").read_text())
        query = QueryContext(
            city=record["city"],
            timestamp=datetime.fromisoformat(record["timestamp"]),
            season=record["season"],
            horizon=record["max_horizon"],
            region=record["region"],
            regimes=frozenset(record["regimes"]),
        )
        observations = tuple(
            ObservationSeed(
                item["node_id"],
                item["confidence"],
                tuple(item["evidence_refs"]),
            )
            for item in record["observations"]
        )
        memory = load_rule_bundle(PROJECT / "assets" / "weather_causal_rules.v1.json")
        report = audit_counterfactual_sensitivity(
            DynamicReportGraphBuilder(memory), query, observations
        )
        rain_effects = [
            item for item in report.mask_effects if item.claim_key == "day1:Event:Precipitation"
        ]
        moisture = next(
            item for item in rain_effects if item.masked_seed_id == "obs:high_moisture"
        )
        wind = next(
            item for item in rain_effects if item.masked_seed_id == "obs:strong_wind_field"
        )
        self.assertEqual(moisture.seed_role, "required")
        self.assertGreater(moisture.normalized_drop, 0.9)
        self.assertFalse(moisture.remains_accepted)
        self.assertEqual(wind.seed_role, "unused_control")
        self.assertAlmostEqual(wind.absolute_drop, 0.0)


if __name__ == "__main__":
    unittest.main()
