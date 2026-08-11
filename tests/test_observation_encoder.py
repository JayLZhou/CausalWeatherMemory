from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from cwm.observation_encoder import build_observation_prompt, parse_observation_response
from cwm.rule_loader import load_rule_bundle


class ObservationEncoderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.memory = load_rule_bundle(PROJECT / "assets" / "weather_causal_rules.v1.json")
        self.images = ["Seattle_mean_sea_level_pressure-2022-02-03T10.png"]

    def test_prompt_uses_closed_vocabulary(self) -> None:
        prompt = build_observation_prompt(self.memory, self.images)
        self.assertIn("CLOSED OBSERVATION VOCABULARY", prompt)
        self.assertIn("obs:pressure_falling", prompt)
        self.assertIn(self.images[0], prompt)

    def test_parser_accepts_fenced_json_and_deduplicates(self) -> None:
        payload = {
            "observations": [
                {
                    "node_id": "obs:low_pressure_center",
                    "confidence": 0.8,
                    "horizon": 1,
                    "evidence_refs": self.images,
                },
                {
                    "node_id": "obs:low_pressure_center",
                    "confidence": 0.9,
                    "horizon": 1,
                    "evidence_refs": self.images,
                },
            ]
        }
        response = "```json\n" + json.dumps(payload) + "\n```"
        seeds = parse_observation_response(response, self.memory, self.images)
        self.assertEqual(len(seeds), 1)
        self.assertEqual(seeds[0].confidence, 0.9)

    def test_parser_rejects_hallucinated_node_and_evidence(self) -> None:
        unknown_node = json.dumps(
            {
                "observations": [
                    {
                        "node_id": "obs:invented",
                        "confidence": 0.9,
                        "evidence_refs": self.images,
                    }
                ]
            }
        )
        with self.assertRaisesRegex(ValueError, "unknown"):
            parse_observation_response(unknown_node, self.memory, self.images)

        unknown_evidence = json.dumps(
            {
                "observations": [
                    {
                        "node_id": "obs:low_pressure_center",
                        "confidence": 0.9,
                        "evidence_refs": ["made_up.png"],
                    }
                ]
            }
        )
        with self.assertRaisesRegex(ValueError, "unavailable evidence"):
            parse_observation_response(unknown_evidence, self.memory, self.images)

    def test_parser_rejects_wrong_variable_for_observation(self) -> None:
        precipitation = "Seattle_total_precipitation_6hr-2022-02-03T10.png"
        response = json.dumps(
            {
                "observations": [
                    {
                        "node_id": "obs:low_pressure_center",
                        "confidence": 0.9,
                        "evidence_refs": [precipitation],
                    }
                ]
            }
        )
        with self.assertRaisesRegex(ValueError, "incompatible variables"):
            parse_observation_response(response, self.memory, self.images + [precipitation])

    def test_trend_requires_multiple_distinct_timestamps(self) -> None:
        one_time = json.dumps(
            {
                "observations": [
                    {
                        "node_id": "obs:pressure_falling",
                        "confidence": 0.8,
                        "evidence_refs": self.images,
                    }
                ]
            }
        )
        with self.assertRaisesRegex(ValueError, "distinct timestamps"):
            parse_observation_response(one_time, self.memory, self.images)

        earlier = "Seattle_mean_sea_level_pressure-2022-02-03T04.png"
        two_times = json.dumps(
            {
                "observations": [
                    {
                        "node_id": "obs:pressure_falling",
                        "confidence": 0.8,
                        "evidence_refs": [earlier, self.images[0]],
                    }
                ]
            }
        )
        seeds = parse_observation_response(
            two_times, self.memory, [earlier, self.images[0]]
        )
        self.assertEqual(seeds[0].node_id, "obs:pressure_falling")

    def test_vector_wind_requires_both_components(self) -> None:
        u_wind = "Seattle_10m_u_component_of_wind-2022-02-03T10.png"
        response = json.dumps(
            {
                "observations": [
                    {
                        "node_id": "obs:strong_wind_field",
                        "confidence": 0.9,
                        "evidence_refs": [u_wind],
                    }
                ]
            }
        )
        with self.assertRaisesRegex(ValueError, "required variable groups"):
            parse_observation_response(response, self.memory, [u_wind])


if __name__ == "__main__":
    unittest.main()
