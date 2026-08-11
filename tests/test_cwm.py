from __future__ import annotations

import json
import sys
import unittest
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from cwm.adapter import WeatherSynAdapter
from cwm.audit import ClaimAuditor
from cwm.memory import CausalMemory
from cwm.retrieval import CausalRetriever
from cwm.schema import CausalEdge, CausalRule, Conditions, Node, NodeKind, QueryContext


KEYWORDS = {
    "Pressure_System": {"low_pressure": ["low pressure"]},
    "Event": {"Precipitation": ["rain", "showers"]},
    "wind": {"strong_wind": ["strong winds"]},
}


def make_sample(year: int = 2021) -> dict:
    return {
        "id": 17,
        "image": [
            f"Seattle_mean_sea_level_pressure-{year}-02-03T10.png",
            f"Seattle_total_precipitation_6hr-{year}-02-03T10.png",
        ],
        "conversations": [
            {"from": "human", "value": "Generate a forecast."},
            {
                "from": "gpt",
                "value": (
                    f"<<{year}0203, Wednesday>> Report: Low pressure brings rain and strong winds.\n"
                    f"<<{year}0204, Thursday>> Report: Showers continue."
                ),
            },
        ],
    }


class AdapterTests(unittest.TestCase):
    def test_parse_official_station_variable_date_hhmm_filename(self) -> None:
        city, variable, timestamp = WeatherSynAdapter.parse_image_filename(
            "ABQ_land_sea_mask_20170102_1700.png"
        )
        self.assertEqual(city, "ABQ")
        self.assertEqual(variable, "land_sea_mask")
        self.assertEqual(timestamp, datetime(2017, 1, 2, 17, 0))

    def test_parse_public_filename_shape_and_structured_claims(self) -> None:
        adapter = WeatherSynAdapter(KEYWORDS)
        adapted = adapter.adapt(make_sample())
        self.assertEqual(adapted.episode.city, "Seattle")
        self.assertEqual(adapted.episode.timestamp, datetime(2021, 2, 3, 10))
        self.assertEqual(len(adapted.evidence), 2)
        labels = {(claim.label, claim.horizon) for claim in adapted.claims}
        self.assertIn(("low_pressure", 1), labels)
        self.assertIn(("Precipitation", 2), labels)
        self.assertFalse(hasattr(adapted.episode, "report_text"))
        raw_report = make_sample()["conversations"][1]["value"]
        self.assertNotIn(raw_report, json.dumps(adapted.episode.__dict__, default=str))

    def test_adapter_persists_official_day_aspect_coverage(self) -> None:
        sample = make_sample()
        sample["daily_forecast"] = [
            {
                "date": "20210203",
                "keywords": ["low_pressure", "Precipitation"],
                "keyword_groups": ["Pressure_System", "Event"],
            },
            {
                "date": "20210204",
                "keywords": ["Precipitation"],
                "keyword_groups": ["Event"],
            },
        ]
        adapted = WeatherSynAdapter(KEYWORDS).adapt(sample)
        self.assertEqual(
            adapted.episode.aspect_coverage,
            frozenset({(1, "Pressure_System"), (1, "Event"), (2, "Event")}),
        )
        self.assertIn(
            (2, "Event", "Precipitation"),
            {
                (claim.horizon, claim.aspect, claim.label)
                for claim in adapted.claims
            },
        )

    def test_adapter_rejects_unknown_official_coverage_group(self) -> None:
        sample = make_sample()
        sample["daily_forecast"] = [
            {"keywords": [], "keyword_groups": ["NotAWeatherSynAspect"]}
        ]
        with self.assertRaisesRegex(ValueError, "unknown daily_forecast"):
            WeatherSynAdapter(KEYWORDS).adapt(sample)

    def test_adapter_rejects_test_year(self) -> None:
        with self.assertRaisesRegex(ValueError, "outside the training-memory split"):
            WeatherSynAdapter(KEYWORDS).adapt(make_sample(2022))

    def test_memory_rechecks_split(self) -> None:
        adapted = WeatherSynAdapter(KEYWORDS, frozenset({2022})).adapt(make_sample(2022))
        with self.assertRaisesRegex(ValueError, "leak"):
            CausalMemory().add_adapted_sample(adapted)


class CausalGraphTests(unittest.TestCase):
    def setUp(self) -> None:
        self.memory = CausalMemory()
        for node in (
            Node("obs:pressure_fall", NodeKind.OBSERVATION, "pressure falling"),
            Node("diag:low", NodeKind.DIAGNOSTIC, "low pressure"),
            Node("claim:rain", NodeKind.CLAIM, "precipitation likely"),
            Node("claim:snow", NodeKind.CLAIM, "snow likely"),
        ):
            self.memory.add_node(node)

    @staticmethod
    def query(season: str = "winter", horizon: int = 2) -> QueryContext:
        return QueryContext(
            city="Seattle",
            region="pacific_northwest",
            timestamp=datetime(2022, 2, 3, 10),
            season=season,
            horizon=horizon,
            regimes=frozenset({"maritime"}),
        )

    def add_support_path(self) -> None:
        self.memory.add_edge(
            CausalEdge(
                "e1",
                "obs:pressure_fall",
                "diag:low",
                "indicates",
                1,
                0.95,
                Conditions(regions=frozenset({"pacific_northwest"}), min_horizon=1, max_horizon=4),
                lag_days=(0, 3),
                provenance=("era5:mslp:2022-02-03T10",),
            )
        )
        self.memory.add_edge(
            CausalEdge(
                "e2",
                "diag:low",
                "claim:rain",
                "supports",
                1,
                0.9,
                Conditions(seasons=frozenset({"winter"}), min_horizon=1, max_horizon=3),
                lag_days=(0, 2),
                provenance=("rule:low-moisture-lift",),
            )
        )

    def test_directed_conditioned_path_and_provenance(self) -> None:
        self.add_support_path()
        result = ClaimAuditor(self.memory).audit(
            "claim:rain", {"obs:pressure_fall"}, self.query()
        )
        self.assertTrue(result.accepted)
        self.assertEqual(result.support_paths[0].node_ids[-1], "claim:rain")
        self.assertIn("rule:low-moisture-lift", result.provenance)

    def test_direction_and_condition_gates(self) -> None:
        self.add_support_path()
        retriever = CausalRetriever(self.memory)
        self.assertEqual(
            retriever.find_paths({"claim:rain"}, "obs:pressure_fall", self.query(), 2),
            (),
        )
        self.assertEqual(
            retriever.find_paths({"obs:pressure_fall"}, "claim:rain", self.query("summer"), 2),
            (),
        )
        self.assertEqual(
            retriever.find_paths({"obs:pressure_fall"}, "claim:rain", self.query(horizon=4), 4),
            (),
        )

    def test_different_regimes_coexist_without_conflict(self) -> None:
        self.memory.add_edge(
            CausalEdge(
                "warm",
                "diag:low",
                "claim:rain",
                "supports",
                1,
                0.8,
                Conditions(regimes=frozenset({"warm_sector"})),
                lag_days=(0, 3),
            )
        )
        self.memory.add_edge(
            CausalEdge(
                "cold",
                "diag:low",
                "claim:rain",
                "supports",
                -1,
                0.7,
                Conditions(regimes=frozenset({"dry_cold_sector"})),
                lag_days=(0, 3),
            )
        )
        self.assertEqual(self.memory.conflicts, [])

    def test_overlapping_opposite_signs_trigger_audit_conflict(self) -> None:
        self.add_support_path()
        self.memory.add_edge(
            CausalEdge(
                "e2-opposite",
                "diag:low",
                "claim:rain",
                "supports",
                -1,
                0.85,
                Conditions(seasons=frozenset({"winter"}), min_horizon=1, max_horizon=3),
                lag_days=(0, 2),
                provenance=("contradictory-study",),
            )
        )
        result = ClaimAuditor(self.memory).audit(
            "claim:rain", {"obs:pressure_fall"}, self.query()
        )
        self.assertFalse(result.accepted)
        self.assertEqual(result.reasons, ("causal_conflict",))

    def test_unsupported_claim_is_rejected(self) -> None:
        result = ClaimAuditor(self.memory).audit(
            "claim:snow", {"obs:pressure_fall"}, self.query()
        )
        self.assertFalse(result.accepted)
        self.assertEqual(result.reasons, ("unsupported_claim",))

    def test_hierarchy_rejects_claim_sources_and_observation_targets(self) -> None:
        with self.assertRaisesRegex(ValueError, "claim terminality"):
            self.memory.add_edge(
                CausalEdge(
                    "backward-edge",
                    "claim:rain",
                    "diag:low",
                    "causes",
                    1,
                    0.8,
                )
            )
        with self.assertRaisesRegex(ValueError, "target an observation"):
            self.memory.add_rule(
                CausalRule(
                    "backward-rule",
                    ("diag:low",),
                    "obs:pressure_fall",
                    "causes",
                    1,
                    0.8,
                )
            )

    def test_same_module_directed_cycle_is_rejected(self) -> None:
        self.memory.add_node(Node("diag:a", NodeKind.DIAGNOSTIC, "A"))
        self.memory.add_node(Node("diag:b", NodeKind.DIAGNOSTIC, "B"))
        self.memory.add_rule(
            CausalRule("a-to-b", ("diag:a",), "diag:b", "causes", 1, 0.8)
        )
        with self.assertRaisesRegex(ValueError, "directed cycle"):
            self.memory.add_rule(
                CausalRule("b-to-a", ("diag:b",), "diag:a", "causes", 1, 0.8)
            )


if __name__ == "__main__":
    unittest.main()
