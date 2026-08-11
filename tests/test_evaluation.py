from __future__ import annotations

import sys
import unittest
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from cwm.adapter import WeatherSynAdapter
from cwm.evaluation import ReportPair, evaluate_reports


KEYWORDS = {
    "Pressure_System": {"low_pressure": ["low pressure"]},
    "Temperature": {
        "hot_temperature": ["warm"],
        "cool_temperature": ["cold"],
    },
    "Event": {"Precipitation": ["rain"]},
}


class EvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.adapter = WeatherSynAdapter(KEYWORDS)
        self.base = datetime(2022, 2, 3, 10)

    def test_perfect_claim_and_grounding_scores(self) -> None:
        report = "<<20220203, Thursday>> Report: Low pressure brings rain."
        approved = frozenset(
            {
                (1, "Pressure_System", "low_pressure"),
                (1, "Event", "Precipitation"),
            }
        )
        metrics = evaluate_reports(
            [ReportPair(report, report, self.base, approved, approved)], self.adapter
        )
        self.assertEqual(metrics["claim_micro"]["f1"], 1.0)
        self.assertEqual(metrics["aspect_selection"]["f1"], 1.0)
        self.assertEqual(metrics["grounding"]["unsupported_claim_rate"], 0.0)
        self.assertEqual(metrics["grounding"]["provenance_accuracy"], 1.0)

    def test_unsupported_and_contradictory_claims_are_counted(self) -> None:
        gold = "<<20220203, Thursday>> Report: Cold conditions."
        prediction = "<<20220203, Thursday>> Report: Cold then warm with rain."
        approved = frozenset({(1, "Temperature", "cool_temperature")})
        metrics = evaluate_reports(
            [ReportPair(gold, prediction, self.base, approved, approved)], self.adapter
        )
        self.assertGreater(metrics["grounding"]["unsupported_claim_rate"], 0.0)
        self.assertEqual(metrics["temporal_contradiction_pairs_per_predicted_day"], 1.0)

    def test_structured_weather_syn_gold_overrides_phrase_extraction(self) -> None:
        gold = "<<20220203, Thursday>> Report: Warm conditions."
        prediction = "<<20220203, Thursday>> Report: Warm conditions."
        structured_gold = frozenset(
            {(1, "Temperature", "cool_temperature")}
        )
        metrics = evaluate_reports(
            [
                ReportPair(
                    gold,
                    prediction,
                    self.base,
                    gold_claims=structured_gold,
                )
            ],
            self.adapter,
        )
        self.assertEqual(metrics["claim_micro"]["precision"], 0.0)
        self.assertEqual(metrics["claim_micro"]["recall"], 0.0)
        self.assertEqual(metrics["claim_micro"]["f1"], 0.0)


if __name__ == "__main__":
    unittest.main()
