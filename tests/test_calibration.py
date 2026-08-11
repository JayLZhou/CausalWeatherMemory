from __future__ import annotations

import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from cwm.adapter import WeatherSynAdapter
from cwm.calibration import (
    apply_calibration,
    build_calibration_examples,
    calibrate_rules,
    export_calibrated_bundle,
)
from cwm.memory import RuleMemoryStatistics
from cwm.rule_loader import load_rule_bundle


class CalibrationTests(unittest.TestCase):
    def setUp(self) -> None:
        keyword_path = PROJECT / "examples" / "sample_keywords_map.json"
        self.adapter = WeatherSynAdapter.from_keyword_file(keyword_path)
        self.memory = load_rule_bundle(PROJECT / "assets" / "weather_causal_rules.v1.json")
        self.samples = json.loads((PROJECT / "examples" / "sample_weathersyn.json").read_text())
        self.observations = json.loads(
            (PROJECT / "examples" / "sample_train_observations.json").read_text()
        )

    def test_train_only_calibration_updates_exposed_rules(self) -> None:
        examples = build_calibration_examples(
            self.samples, self.observations, self.adapter
        )
        report = calibrate_rules(
            self.memory,
            examples,
            prior_strength=1.0,
            minimum_rule_exposures=1,
            minimum_bucket_exposures=1,
        )
        by_rule = {item.rule_id: item for item in report.rule_statistics}
        rain = by_rule["r:rain_setup_to_precip"]
        self.assertGreater(rain.exposures, 0)
        self.assertEqual(rain.exposures, rain.interventional_exposures)
        self.assertGreaterEqual(rain.path_exposures, rain.interventional_exposures)
        self.assertGreater(rain.mean_score_effect, 0.0)
        self.assertNotEqual(rain.calibrated_confidence, rain.base_confidence)
        unused = by_rule["r:snow_setup_to_snow"]
        self.assertEqual(unused.exposures, 0)
        self.assertEqual(unused.calibrated_confidence, unused.base_confidence)
        self.assertEqual(report.allowed_years[-1], 2021)
        self.assertEqual(len(report.lag_decay_scores), 5)
        self.assertEqual(
            report.selected_lag_decay,
            min(
                report.lag_decay_scores,
                key=lambda item: (item.balanced_brier, item.lag_decay),
            ).lag_decay,
        )
        before = self.memory.rules["r:rain_setup_to_precip"].confidence
        apply_calibration(self.memory, report)
        self.assertNotEqual(self.memory.rules["r:rain_setup_to_precip"].confidence, before)
        self.assertEqual(
            self.memory.inference_defaults["lag_decay"], report.selected_lag_decay
        )
        self.assertEqual(
            self.memory.rule_memory["r:rain_setup_to_precip"].interventional_exposures,
            rain.interventional_exposures,
        )

    def test_redundant_rule_is_seen_on_path_but_not_interventionally_credited(self) -> None:
        duplicate_id = "r:00_duplicate_rain_setup_to_precip"
        self.memory.add_rule(
            replace(
                self.memory.rules["r:rain_setup_to_precip"],
                id=duplicate_id,
                provenance=("test:redundant-alternative",),
            )
        )
        examples = build_calibration_examples(
            self.samples, self.observations, self.adapter
        )
        report = calibrate_rules(
            self.memory,
            examples,
            prior_strength=1.0,
            minimum_rule_exposures=1,
        )
        duplicate = {
            item.rule_id: item for item in report.rule_statistics
        }[duplicate_id]
        self.assertGreater(duplicate.path_exposures, 0)
        self.assertEqual(duplicate.interventional_exposures, 0)
        self.assertEqual(duplicate.exposures, 0)
        self.assertEqual(duplicate.calibrated_confidence, duplicate.base_confidence)

        path_report = calibrate_rules(
            self.memory,
            examples,
            prior_strength=1.0,
            minimum_rule_exposures=1,
            attribution_mode="path",
        )
        path_duplicate = {
            item.rule_id: item for item in path_report.rule_statistics
        }[duplicate_id]
        self.assertEqual(path_report.attribution_method, "selected_path_membership")
        self.assertEqual(path_duplicate.exposures, path_duplicate.path_exposures)
        self.assertEqual(path_duplicate.interventional_exposures, 0)
        self.assertNotEqual(
            path_duplicate.calibrated_confidence, path_duplicate.base_confidence
        )

    def test_calibrated_bundle_round_trips_and_contains_no_gold_prose(self) -> None:
        examples = build_calibration_examples(
            self.samples, self.observations, self.adapter
        )
        report = calibrate_rules(
            self.memory, examples, prior_strength=1.0, minimum_rule_exposures=1
        )
        bundle = export_calibrated_bundle(self.memory, report)
        rendered = json.dumps(bundle)
        self.assertNotIn("Low pressure brings rain", rendered)
        self.assertIn("dataset_fingerprint", rendered)
        self.assertEqual(
            bundle["inference_defaults"]["lag_decay"], report.selected_lag_decay
        )
        self.assertTrue(bundle["hierarchy"]["claim_terminal"])
        self.assertTrue(bundle["hierarchy"]["directed_acyclic"])
        rain_memory = next(
            item["memory_statistics"]
            for item in bundle["rules"]
            if item["id"] == "r:rain_setup_to_precip"
        )
        self.assertGreater(rain_memory["interventional_exposures"], 0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calibrated.json"
            path.write_text(json.dumps(bundle), encoding="utf-8")
            reloaded = load_rule_bundle(path)
        loaded_memory = reloaded.rule_memory["r:rain_setup_to_precip"]
        self.assertEqual(
            loaded_memory.interventional_exposures,
            rain_memory["interventional_exposures"],
        )
        self.assertEqual(loaded_memory.necessity_rate, rain_memory["necessity_rate"])

    def test_test_year_is_rejected_from_calibration(self) -> None:
        sample = json.loads(json.dumps(self.samples[0]))
        sample["image"] = [name.replace("2021", "2022") for name in sample["image"]]
        observations = json.loads(json.dumps(self.observations))
        observations[0]["timestamp"] = "2022-02-03T10:00:00"
        for item in observations[0]["observations"]:
            item["evidence_refs"] = [name.replace("2021", "2022") for name in item["evidence_refs"]]
        with self.assertRaisesRegex(ValueError, "outside train years"):
            build_calibration_examples([sample], observations, self.adapter)

    def test_unavailable_calibration_evidence_is_rejected(self) -> None:
        observations = json.loads(json.dumps(self.observations))
        observations[0]["observations"][0]["evidence_refs"] = ["invented.png"]
        with self.assertRaisesRegex(ValueError, "unavailable evidence"):
            build_calibration_examples(self.samples, observations, self.adapter)

    def test_inconsistent_persisted_necessity_memory_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            self.memory.set_rule_memory(
                "r:rain_setup_to_precip",
                RuleMemoryStatistics(
                    path_exposures=10,
                    interventional_exposures=5,
                    necessity_rate=0.9,
                    mean_score_effect=0.2,
                    empirical_precision=0.8,
                ),
            )


if __name__ == "__main__":
    unittest.main()
