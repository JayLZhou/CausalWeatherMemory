from __future__ import annotations

import json
import sys
import unittest
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from cwm.rule_loader import load_rule_bundle
from cwm.adapter import WeatherSynAdapter
from cwm.schema import ObservationSeed
from cwm.two_pass import TwoPassWeatherPipeline, validate_weather_report


class FakeBackend:
    def __init__(self, observation_response: str, reports: list[str]) -> None:
        self.observation_response = observation_response
        self.reports = reports
        self.calls: list[tuple[str, str]] = []

    def generate(self, prompt, image_paths, stage):
        self.calls.append((stage, prompt))
        if stage == "observation":
            return self.observation_response
        return self.reports.pop(0)


def valid_report() -> str:
    return "\n".join(
        [
            "<<20220203, Thursday>> Report: Rain and strong winds are supported.",
            "<<20220204, Friday>> Report: Rain remains possible.",
            "<<20220205, Saturday>> Report: Rain remains possible.",
            "<<20220206, Sunday>> Report: Insufficient evidence for a specific signal.",
        ]
    )


class TwoPassTests(unittest.TestCase):
    def setUp(self) -> None:
        self.memory = load_rule_bundle(PROJECT / "assets" / "weather_causal_rules.v1.json")
        self.images = [
            "Seattle_mean_sea_level_pressure-2022-02-03T10.png",
            "Seattle_total_column_water_vapour-2022-02-03T10.png",
            "Seattle_total_cloud_cover-2022-02-03T10.png",
            "Seattle_total_precipitation_6hr-2022-02-03T10.png",
        ]
        self.observations = json.dumps(
            {
                "observations": [
                    {"node_id": "obs:low_pressure_center", "confidence": 0.9, "evidence_refs": [self.images[0]]},
                    {"node_id": "obs:high_moisture", "confidence": 0.9, "evidence_refs": [self.images[1]]},
                    {"node_id": "obs:high_cloud_cover", "confidence": 0.9, "evidence_refs": [self.images[2]]},
                    {"node_id": "obs:precip_signal", "confidence": 0.9, "evidence_refs": [self.images[3]]}
                ]
            }
        )

    def test_two_pass_separates_diagnosis_and_composition(self) -> None:
        backend = FakeBackend(self.observations, [valid_report()])
        result = TwoPassWeatherPipeline(self.memory, backend).run(
            self.images,
            city="Seattle",
            initialization=datetime(2022, 2, 3, 10),
            season="winter",
            original_question="Generate a forecast.",
        )
        self.assertEqual([stage for stage, _ in backend.calls], ["observation", "report"])
        self.assertIn("CLOSED OBSERVATION VOCABULARY", backend.calls[0][1])
        self.assertNotIn("VERIFIED CLAIMS", backend.calls[0][1])
        self.assertIn("VERIFIED CLAIMS", backend.calls[1][1])
        self.assertEqual(result.report_attempts, 1)

    def test_cached_observations_skip_the_visual_observation_call(self) -> None:
        backend = FakeBackend("this response must not be consumed", [valid_report()])
        cached = (
            ObservationSeed(
                node_id="obs:low_pressure_center",
                confidence=0.9,
                evidence_refs=(self.images[0],),
                horizon=1,
            ),
            ObservationSeed(
                node_id="obs:high_moisture",
                confidence=0.9,
                evidence_refs=(self.images[1],),
                horizon=1,
            ),
            ObservationSeed(
                node_id="obs:high_cloud_cover",
                confidence=0.9,
                evidence_refs=(self.images[2],),
                horizon=1,
            ),
            ObservationSeed(
                node_id="obs:precip_signal",
                confidence=0.9,
                evidence_refs=(self.images[3],),
                horizon=1,
            ),
        )
        result = TwoPassWeatherPipeline(self.memory, backend).run(
            self.images,
            city="Seattle",
            initialization=datetime(2022, 2, 3, 10),
            season="winter",
            original_question="Generate a forecast.",
            cached_observations=cached,
        )
        self.assertEqual([stage for stage, _ in backend.calls], ["report"])
        self.assertEqual(result.observations, cached)

    def test_invalid_report_is_retried_with_deterministic_errors(self) -> None:
        backend = FakeBackend(self.observations, ["bad report", valid_report()])
        result = TwoPassWeatherPipeline(self.memory, backend).run(
            self.images,
            city="Seattle",
            initialization=datetime(2022, 2, 3, 10),
            season="winter",
            original_question="Generate a forecast.",
        )
        self.assertEqual(result.report_attempts, 2)
        self.assertIn("failed deterministic validation", backend.calls[-1][1])

    def test_validator_detects_wrong_date_and_empty_block(self) -> None:
        report = valid_report().replace("20220204", "20220209").replace(
            "Rain remains possible.", "", 1
        )
        errors = validate_weather_report(report, datetime(2022, 2, 3, 10))
        self.assertTrue(any("expected date" in error for error in errors))
        self.assertTrue(any("empty" in error for error in errors))

    def test_content_hallucination_triggers_report_retry(self) -> None:
        hallucinated = valid_report().replace(
            "Rain and strong winds are supported.", "Snow is expected."
        )
        backend = FakeBackend(self.observations, [hallucinated, valid_report()])
        adapter = WeatherSynAdapter({"Event": {"Snow": ["snow"]}})
        result = TwoPassWeatherPipeline(self.memory, backend).run(
            self.images,
            city="Seattle",
            initialization=datetime(2022, 2, 3, 10),
            season="winter",
            original_question="Generate a forecast.",
            claim_adapter=adapter,
        )
        self.assertEqual(result.report_attempts, 2)
        self.assertTrue(result.generated_claim_audit.passed)
        self.assertIn("unsupported generated claim", backend.calls[-1][1])


if __name__ == "__main__":
    unittest.main()
