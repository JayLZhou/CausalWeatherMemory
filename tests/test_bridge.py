from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from cwm.rule_loader import load_rule_bundle
from cwm.weathersyn_bridge import augment_samples


class BridgeTests(unittest.TestCase):
    def test_bridge_preserves_gold_but_never_places_it_in_user_prompt(self) -> None:
        gold = "A private gold report that the model must never see."
        samples = [
            {
                "id": 17,
                "image": ["Seattle_mean_sea_level_pressure-2022-02-03T10.png"],
                "conversations": [
                    {"from": "human", "value": "Generate a forecast."},
                    {"from": "gpt", "value": gold},
                ],
            }
        ]
        observations = [
            {
                "sample_id": "17",
                "city": "Seattle",
                "timestamp": "2022-02-03T10:00:00",
                "season": "winter",
                "region": "pacific_northwest",
                "max_horizon": 4,
                "observations": [
                    {
                        "node_id": "obs:low_pressure_center",
                        "confidence": 0.9,
                        "evidence_refs": [
                            "Seattle_mean_sea_level_pressure-2022-02-03T10.png"
                        ],
                    }
                ],
            }
        ]
        memory = load_rule_bundle(PROJECT / "assets" / "weather_causal_rules.v1.json")
        augmented, packs = augment_samples(samples, observations, memory)
        user_prompt = augmented[0]["conversations"][0]["value"]
        self.assertIn("<CAUSAL_MEMORY>", user_prompt)
        self.assertNotIn(gold, user_prompt)
        self.assertEqual(augmented[0]["conversations"][1]["value"], gold)
        self.assertEqual(packs[0]["sample_id"], "17")

    def test_bridge_requires_one_observation_record_per_sample(self) -> None:
        memory = load_rule_bundle(PROJECT / "assets" / "weather_causal_rules.v1.json")
        with self.assertRaisesRegex(KeyError, "missing observation"):
            augment_samples(
                [
                    {
                        "id": 99,
                        "image": [
                            "Seattle_mean_sea_level_pressure-2022-02-03T10.png"
                        ],
                        "conversations": [],
                    }
                ],
                [],
                memory,
            )


if __name__ == "__main__":
    unittest.main()
