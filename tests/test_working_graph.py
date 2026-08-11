from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from cwm.adapter import AdaptedSample, WeatherSynAdapter
from cwm.composer import build_report_prompt
from cwm.memory import RuleMemoryStatistics
from cwm.rule_loader import load_rule_bundle
from cwm.schema import (
    CausalRule,
    Claim,
    Episode,
    EpisodeClaimTrace,
    ObservationSeed,
    QueryContext,
)
from cwm.working_graph import AblationConfig, DynamicReportGraphBuilder


RULES = PROJECT / "assets" / "weather_causal_rules.v1.json"


def query(season: str = "winter") -> QueryContext:
    return QueryContext(
        city="Seattle",
        timestamp=datetime(2022, 2, 3, 10),
        season=season,
        horizon=4,
        region="pacific_northwest",
        regimes=frozenset({"maritime"}),
    )


EVIDENCE = {
    "obs:low_pressure_center": ("Seattle_mean_sea_level_pressure-2022-02-03T10.png",),
    "obs:high_pressure_center": ("Seattle_mean_sea_level_pressure-2022-02-03T10.png",),
    "obs:high_moisture": ("Seattle_total_column_water_vapour-2022-02-03T10.png",),
    "obs:low_moisture": ("Seattle_total_column_water_vapour-2022-02-03T10.png",),
    "obs:high_cloud_cover": ("Seattle_total_cloud_cover-2022-02-03T10.png",),
    "obs:precip_signal": ("Seattle_total_precipitation_6hr-2022-02-03T10.png",),
    "obs:strong_pressure_gradient": ("Seattle_mean_sea_level_pressure-2022-02-03T10.png",),
    "obs:weak_pressure_gradient": ("Seattle_mean_sea_level_pressure-2022-02-03T10.png",),
    "obs:strong_wind_field": (
        "Seattle_10m_u_component_of_wind-2022-02-03T10.png",
        "Seattle_10m_v_component_of_wind-2022-02-03T10.png",
    ),
    "obs:cold_advection": (
        "Seattle_2m_temperature-2022-02-03T10.png",
        "Seattle_10m_u_component_of_wind-2022-02-03T10.png",
        "Seattle_10m_v_component_of_wind-2022-02-03T10.png",
    ),
    "obs:low_temperature": ("Seattle_2m_temperature-2022-02-03T10.png",),
    "obs:moderate_temperature": (
        "Seattle_2m_temperature-2022-02-03T10.png",
    ),
    "obs:snow_signal": ("Seattle_snow_depth-2022-02-03T10.png",),
}


def seed(node_id: str, confidence: float = 0.9) -> ObservationSeed:
    return ObservationSeed(node_id, confidence, EVIDENCE[node_id])


RAIN_SEEDS = (
    seed("obs:low_pressure_center"),
    seed("obs:high_moisture"),
    seed("obs:high_cloud_cover"),
    seed("obs:precip_signal"),
)


class WorkingGraphTests(unittest.TestCase):
    def setUp(self) -> None:
        self.memory = load_rule_bundle(RULES)
        self.builder = DynamicReportGraphBuilder(self.memory)

    def accepted_keys(self, observations, **kwargs) -> set[tuple[int, str]]:
        pack = self.builder.build(query(), observations, **kwargs)
        return {
            (claim.horizon, claim.node_id)
            for claim in pack.claims
            if claim.status == "accepted"
        }

    def add_grounded_snow_history(
        self, aspect_coverage: frozenset[tuple[int, str]]
    ) -> None:
        snow_seeds = RAIN_SEEDS + (
            seed("obs:cold_advection"),
            seed("obs:low_temperature"),
            seed("obs:snow_signal"),
        )
        historical_pack = self.builder.build(
            query(),
            snow_seeds,
            ablation=AblationConfig(
                name="snow_consolidation", episodic_memory=False
            ),
        )
        snow = next(
            claim
            for claim in historical_pack.claims
            if claim.node_id == "claim:snow"
            and claim.horizon == 1
            and claim.status == "accepted"
        )
        episode_id = f"snow:{len(self.memory.episodes)}"
        claim_id = f"{episode_id}:claim"
        historical_claim = Claim(
            id=claim_id,
            episode_id=episode_id,
            aspect="Event",
            label="Snow",
            horizon=1,
        )
        self.memory.add_adapted_sample(
            AdaptedSample(
                Episode(
                    id=episode_id,
                    city="Seattle",
                    timestamp=datetime(2021, 2, 3, 10),
                    season="winter",
                    evidence_ids=(),
                    claim_ids=(claim_id,),
                    observed_states=frozenset(
                        item.node_id for item in snow_seeds
                    ),
                    region="pacific_northwest",
                    regimes=frozenset({"maritime"}),
                    aspect_coverage=aspect_coverage,
                    causal_claim_traces=(
                        EpisodeClaimTrace(
                            claim_id=claim_id,
                            horizon=1,
                            aspect="Event",
                            label="Snow",
                            rule_motifs=snow.rule_motifs,
                            seed_motifs=snow.seed_motifs,
                        ),
                    ),
                ),
                (),
                (historical_claim,),
            )
        )

    def test_conjunctive_gate_requires_every_rain_premise(self) -> None:
        full = self.accepted_keys(RAIN_SEEDS)
        missing_moisture = self.accepted_keys(
            tuple(item for item in RAIN_SEEDS if item.node_id != "obs:high_moisture")
        )
        self.assertIn((1, "claim:precipitation"), full)
        self.assertNotIn((1, "claim:precipitation"), missing_moisture)

    def test_gate_ablation_creates_false_positive_from_one_seed(self) -> None:
        ablation = AblationConfig(name="w/o_conjunctive_gates", conjunctive_gates=False)
        keys = self.accepted_keys((seed("obs:low_pressure_center"),), ablation=ablation)
        self.assertIn((1, "claim:precipitation"), keys)

    def test_counterevidence_marks_claim_uncertain(self) -> None:
        pack = self.builder.build(
            query(),
            RAIN_SEEDS + (seed("obs:low_moisture", 0.99),),
        )
        rain = next(
            claim
            for claim in pack.claims
            if claim.node_id == "claim:precipitation" and claim.horizon == 1
        )
        self.assertEqual(rain.status, "uncertain")
        self.assertGreater(rain.counter_score, 0.0)

    def test_controlled_aspect_filters_content_plan(self) -> None:
        observations = RAIN_SEEDS + (
            seed("obs:strong_pressure_gradient"),
            seed("obs:strong_wind_field"),
        )
        pack = self.builder.build(query(), observations, controlled_aspects={"wind"})
        self.assertTrue(pack.claims)
        self.assertEqual({claim.aspect for claim in pack.claims}, {"wind"})
        self.assertEqual(pack.mode, "controlled_aspect")

    def test_official_controlled_aspects_are_horizon_specific(self) -> None:
        observations = RAIN_SEEDS + (
            seed("obs:strong_pressure_gradient"),
            seed("obs:strong_wind_field"),
        )
        pack = self.builder.build(
            query(),
            observations,
            controlled_aspects={1: {"Event"}, 2: {"wind"}},
        )
        self.assertEqual(pack.mode, "controlled_day_aspect")
        self.assertEqual(
            pack.controlled_day_aspects,
            ("day1:Event", "day2:wind"),
        )
        self.assertEqual(
            {(claim.horizon, claim.aspect) for claim in pack.claims},
            {(1, "Event"), (2, "wind")},
        )

    def test_official_moderate_temperature_label_has_a_causal_path(self) -> None:
        pack = self.builder.build(
            query(),
            (seed("obs:moderate_temperature"),),
            controlled_aspects={1: {"Temperature"}},
        )
        moderate = next(
            claim
            for claim in pack.claims
            if claim.node_id == "claim:moderate_temperature"
        )
        self.assertEqual(moderate.status, "accepted")
        self.assertEqual(moderate.label, "moderate_temperature")
        self.assertEqual(
            moderate.rule_ids,
            (
                "r:moderate_temperature_to_temperate",
                "r:temperate_to_moderate_claim",
            ),
        )

    def test_light_wind_requires_observed_weak_gradient_not_static_city_regime(self) -> None:
        high = seed("obs:high_pressure_center")
        without_gradient = self.builder.build(
            query(), (high,), controlled_aspects={1: {"wind"}}
        )
        self.assertFalse(
            any(claim.node_id == "claim:light_wind" for claim in without_gradient.claims)
        )
        with_gradient = self.builder.build(
            query(),
            (high, seed("obs:weak_pressure_gradient")),
            controlled_aspects={1: {"wind"}},
        )
        light = next(
            claim
            for claim in with_gradient.claims
            if claim.node_id == "claim:light_wind"
        )
        self.assertEqual(light.status, "accepted")
        self.assertIn("r:high_pressure_to_light_wind", light.rule_ids)

    def test_prompt_contains_verified_evidence_not_historical_report(self) -> None:
        pack = self.builder.build(query(), RAIN_SEEDS)
        prompt = build_report_prompt(pack)
        self.assertIn("VERIFIED CLAIMS", prompt)
        self.assertIn("causal_rules=", prompt)
        self.assertIn("Seattle_total_precipitation_6hr-2022-02-03T10.png", prompt)
        self.assertIn("<<20220203, Thursday>> Report:", prompt)
        self.assertIn("<<20220206, Sunday>> Report:", prompt)
        self.assertNotIn("Low pressure brings rain", prompt)

    def test_structured_episode_analogue_has_no_report_text(self) -> None:
        adapter = WeatherSynAdapter(
            {"Event": {"Precipitation": ["rain"]}},
        )
        sample = {
            "id": 3,
            "image": ["Seattle_total_precipitation_6hr-2021-02-03T10.png"],
            "causal_observations": ["obs:precip_signal", "obs:high_moisture"],
            "conversations": [
                {"from": "human", "value": "forecast"},
                {"from": "gpt", "value": "Secret historical prose with rain."},
            ],
        }
        self.memory.add_adapted_sample(adapter.adapt(sample))
        pack = self.builder.build(query(), RAIN_SEEDS)
        self.assertEqual(len(pack.episode_analogues), 1)
        rendered = str(pack.to_dict())
        self.assertNotIn("Secret historical prose", rendered)
        self.assertNotIn("Event:Precipitation", rendered)
        self.assertEqual(pack.episode_analogues[0].grounded_claim_count, 0)
        rain = next(
            claim
            for claim in pack.claims
            if claim.node_id == "claim:precipitation" and claim.horizon == 1
        )
        self.assertEqual(rain.episodic_prior, 0.0)

        legacy = self.builder.build(
            query(),
            RAIN_SEEDS,
            ablation=AblationConfig(
                name="w/o_causal_claim_grounding",
                causal_claim_grounding=False,
            ),
        )
        self.assertIn("Event:Precipitation", str(legacy.to_dict()))
        legacy_rain = next(
            claim
            for claim in legacy.claims
            if claim.node_id == "claim:precipitation" and claim.horizon == 1
        )
        self.assertGreater(legacy_rain.episodic_prior, 0.0)

    def test_episode_prior_boosts_only_an_already_supported_claim(self) -> None:
        baseline = self.builder.build(query(), RAIN_SEEDS)
        baseline_rain = next(
            claim
            for claim in baseline.claims
            if claim.node_id == "claim:precipitation" and claim.horizon == 1
        )
        adapter = WeatherSynAdapter({"Event": {"Precipitation": ["rain"]}})
        history = {
            "id": 51,
            "image": ["Seattle_total_precipitation_6hr-2021-02-03T10.png"],
            "causal_observations": [item.node_id for item in RAIN_SEEDS],
            "conversations": [
                {"from": "human", "value": "forecast"},
                {"from": "gpt", "value": "Rain is expected."},
            ],
        }
        adapted = adapter.adapt(history)
        historical_claim = adapted.claims[0]
        grounded = replace(
            adapted,
            episode=replace(
                adapted.episode,
                causal_claim_traces=(
                    EpisodeClaimTrace(
                        claim_id=historical_claim.id,
                        horizon=historical_claim.horizon,
                        aspect=historical_claim.aspect,
                        label=historical_claim.label,
                        rule_motifs=baseline_rain.rule_motifs,
                        seed_motifs=baseline_rain.seed_motifs,
                    ),
                ),
            ),
        )
        self.memory.add_adapted_sample(grounded)
        with_history = self.builder.build(query(), RAIN_SEEDS)
        history_rain = next(
            claim
            for claim in with_history.claims
            if claim.node_id == "claim:precipitation" and claim.horizon == 1
        )
        self.assertGreater(history_rain.episodic_prior, 0.0)
        self.assertGreater(history_rain.score, history_rain.causal_score)
        self.assertEqual(history_rain.causal_score, baseline_rain.causal_score)
        self.assertFalse(any(claim.node_id == "claim:snow" for claim in with_history.claims))

        without_history = self.builder.build(
            query(),
            RAIN_SEEDS,
            ablation=AblationConfig(name="w/o_episodic_memory", episodic_memory=False),
        )
        ablated_rain = next(
            claim
            for claim in without_history.claims
            if claim.node_id == "claim:precipitation" and claim.horizon == 1
        )
        self.assertEqual(ablated_rain.episodic_prior, 0.0)
        self.assertEqual(ablated_rain.score, ablated_rain.causal_score)

    def test_open_ended_missing_aspect_abstains_instead_of_countering(self) -> None:
        self.add_grounded_snow_history(frozenset())
        pack = self.builder.build(query(), RAIN_SEEDS)
        rain = next(
            claim
            for claim in pack.claims
            if claim.node_id == "claim:precipitation" and claim.horizon == 1
        )
        self.assertEqual(rain.episodic_support_weight, 0.0)
        self.assertEqual(rain.episodic_counter_weight, 0.0)
        self.assertGreater(rain.episodic_abstain_weight, 0.0)
        self.assertEqual(rain.episodic_prior, 0.0)
        self.assertEqual(rain.status, "accepted")

    def test_controlled_same_aspect_alternative_is_signed_counterevidence(self) -> None:
        self.add_grounded_snow_history(frozenset({(1, "Event")}))
        pack = self.builder.build(
            query(),
            RAIN_SEEDS,
            episodic_counter_threshold=0.01,
            episodic_counter_effect_threshold=0.0,
        )
        rain = next(
            claim
            for claim in pack.claims
            if claim.node_id == "claim:precipitation" and claim.horizon == 1
        )
        self.assertEqual(rain.pre_memory_status, "accepted")
        self.assertGreater(rain.episodic_counter_weight, 0.0)
        self.assertLess(rain.episodic_prior, 0.0)
        self.assertLess(rain.score, rain.causal_score)
        self.assertEqual(rain.status, "uncertain")
        self.assertEqual(rain.reason, "matched_historical_counterexamples")
        self.assertEqual(pack.episode_analogues[0].aspect_coverage, ("day1:Event",))

        positive_only = self.builder.build(
            query(),
            RAIN_SEEDS,
            episodic_counter_threshold=0.01,
            episodic_counter_effect_threshold=0.0,
            ablation=AblationConfig(
                name="w/o_signed_episodic_memory",
                signed_episodic_memory=False,
            ),
        )
        legacy_rain = next(
            claim
            for claim in positive_only.claims
            if claim.node_id == "claim:precipitation" and claim.horizon == 1
        )
        self.assertEqual(legacy_rain.episodic_counter_weight, 0.0)
        self.assertEqual(legacy_rain.episodic_prior, 0.0)
        self.assertEqual(legacy_rain.status, "accepted")

    def test_builder_retrieves_history_after_forming_current_causal_plan(self) -> None:
        observed_states = frozenset(item.node_id for item in RAIN_SEEDS)

        def add_episode(episode_id: str, label: str) -> None:
            claim_id = f"{episode_id}:claim"
            self.memory.add_adapted_sample(
                AdaptedSample(
                    Episode(
                        id=episode_id,
                        city="Seattle",
                        timestamp=datetime(2021, 2, 3, 10),
                        season="winter",
                        evidence_ids=(),
                        claim_ids=(claim_id,),
                        observed_states=observed_states,
                        region="pacific_northwest",
                        regimes=frozenset({"maritime"}),
                    ),
                    (),
                    (
                        Claim(
                            id=claim_id,
                            episode_id=episode_id,
                            aspect="Event",
                            label=label,
                            horizon=1,
                        ),
                    ),
                )
            )

        add_episode("a:snow", "Snow")
        add_episode("z:rain", "Precipitation")

        full = self.builder.build(
            query(),
            RAIN_SEEDS,
            episode_limit=1,
            ablation=AblationConfig(causal_claim_grounding=False),
        )
        self.assertTrue(full.claim_motif_retrieval)
        self.assertEqual(full.episode_analogues[0].episode_id, "z:rain")
        self.assertGreater(full.episode_analogues[0].claim_motif_similarity, 0.0)

        without_motif = self.builder.build(
            query(),
            RAIN_SEEDS,
            episode_limit=1,
            ablation=AblationConfig(
                name="w/o_claim_motif_retrieval",
                claim_motif_retrieval=False,
                causal_claim_grounding=False,
            ),
        )
        self.assertFalse(without_motif.claim_motif_retrieval)
        self.assertEqual(without_motif.episode_analogues[0].episode_id, "a:snow")

    def test_builder_matches_causal_mechanism_for_the_same_report_claim(self) -> None:
        observed_states = frozenset(item.node_id for item in RAIN_SEEDS)
        self.memory.add_rule(
            CausalRule(
                id="r:direct_precip_alt",
                premises=("obs:precip_signal",),
                target="claim:precipitation",
                relation="supports",
                sign=1,
                confidence=0.20,
                lag_days=(0, 0),
                provenance=("test:alternate-valid-mechanism",),
            )
        )
        baseline = self.builder.build(query(), RAIN_SEEDS)
        baseline_rain = next(
            claim
            for claim in baseline.claims
            if claim.node_id == "claim:precipitation" and claim.horizon == 1
        )

        def add_episode(
            episode_id: str,
            rule_motifs: tuple[tuple[int, str], ...],
            seed_motifs: tuple[tuple[int, str], ...],
        ) -> None:
            claim_id = f"{episode_id}:claim"
            claim = Claim(
                id=claim_id,
                episode_id=episode_id,
                aspect="Event",
                label="Precipitation",
                horizon=1,
            )
            self.memory.add_adapted_sample(
                AdaptedSample(
                    Episode(
                        id=episode_id,
                        city="Seattle",
                        timestamp=datetime(2021, 2, 3, 10),
                        season="winter",
                        evidence_ids=(),
                        claim_ids=(claim_id,),
                        observed_states=observed_states,
                        region="pacific_northwest",
                        regimes=frozenset({"maritime"}),
                        causal_claim_traces=(
                            EpisodeClaimTrace(
                                claim_id=claim_id,
                                horizon=1,
                                aspect="Event",
                                label="Precipitation",
                                rule_motifs=rule_motifs,
                                seed_motifs=seed_motifs,
                            ),
                        ),
                    ),
                    (),
                    (claim,),
                )
            )

        add_episode(
            "a:alternate_mechanism",
            ((1, "r:direct_precip_alt"),),
            ((1, "obs:precip_signal"),),
        )
        add_episode(
            "z:rain_mechanism",
            baseline_rain.rule_motifs,
            baseline_rain.seed_motifs,
        )

        full = self.builder.build(query(), RAIN_SEEDS, episode_limit=1)
        self.assertTrue(full.causal_mechanism_retrieval)
        self.assertEqual(
            full.episode_analogues[0].episode_id, "z:rain_mechanism"
        )
        self.assertGreater(
            full.episode_analogues[0].causal_mechanism_similarity, 0.0
        )

        without_mechanism = self.builder.build(
            query(),
            RAIN_SEEDS,
            episode_limit=1,
            ablation=AblationConfig(
                name="w/o_causal_mechanism_retrieval",
                causal_mechanism_retrieval=False,
            ),
        )
        self.assertFalse(without_mechanism.causal_mechanism_retrieval)
        self.assertEqual(
            without_mechanism.episode_analogues[0].episode_id,
            "a:alternate_mechanism",
        )

    def test_best_first_expansion_respects_budget_and_emits_trace(self) -> None:
        pack = self.builder.build(query(), RAIN_SEEDS, expansion_budget=2)
        self.assertEqual(pack.expansion_budget, 2)
        self.assertEqual(len(pack.expansion_trace), 2)
        self.assertEqual([step.step for step in pack.expansion_trace], [1, 2])
        self.assertEqual(pack.expansion_trace[0].premise_kinds, ("observation",))
        self.assertEqual(pack.expansion_trace[0].target_kind, "diagnostic")
        self.assertFalse(any(claim.node_id == "claim:precipitation" for claim in pack.claims))

    def test_interventional_memory_guides_budget_without_changing_claim_scores(self) -> None:
        self.memory.set_rule_memory(
            "r:high_moisture_available",
            RuleMemoryStatistics(10, 0, 0.0, None, None),
        )
        self.memory.set_rule_memory(
            "r:low_center_to_low",
            RuleMemoryStatistics(10, 10, 1.0, 0.4, 0.9),
        )
        guided_trace = []
        self.builder.activate(
            query(), RAIN_SEEDS, expansion_budget=1, trace=guided_trace
        )
        self.assertEqual(guided_trace[0].rule_id, "r:low_center_to_low")
        self.assertEqual(guided_trace[0].memory_guidance_factor, 1.0)

        unguided_trace = []
        self.builder.activate(
            query(),
            RAIN_SEEDS,
            expansion_budget=1,
            trace=unguided_trace,
            ablation=AblationConfig(
                name="w/o_interventional_memory_guidance",
                interventional_memory_guidance=False,
            ),
        )
        self.assertEqual(unguided_trace[0].rule_id, "r:high_moisture_available")
        self.assertEqual(unguided_trace[0].memory_guidance_factor, 1.0)

        guided = self.builder.build(query(), RAIN_SEEDS)
        unguided = self.builder.build(
            query(),
            RAIN_SEEDS,
            ablation=AblationConfig(interventional_memory_guidance=False),
        )
        guided_scores = {
            (claim.node_id, claim.horizon): claim.causal_score
            for claim in guided.claims
        }
        unguided_scores = {
            (claim.node_id, claim.horizon): claim.causal_score
            for claim in unguided.claims
        }
        self.assertEqual(guided_scores, unguided_scores)

    def test_lag_kernel_decays_longer_horizon_claims(self) -> None:
        pack = self.builder.build(query(), RAIN_SEEDS)
        rain = {
            claim.horizon: claim.causal_score
            for claim in pack.claims
            if claim.node_id == "claim:precipitation"
        }
        self.assertGreater(rain[1], rain[2])
        self.assertGreater(rain[2], rain[3])
        lagged_steps = [
            step
            for step in pack.expansion_trace
            if step.rule_id == "r:rain_setup_to_precip"
        ]
        self.assertEqual(
            [(step.effective_lag_days, step.temporal_factor) for step in lagged_steps],
            [(0, 1.0), (1, 0.85), (2, 0.85**2)],
        )

    def test_temporal_decay_ablation_removes_horizon_penalty(self) -> None:
        pack = self.builder.build(
            query(),
            RAIN_SEEDS,
            ablation=AblationConfig(name="w/o_temporal_decay", temporal_decay=False),
        )
        rain = [
            claim.causal_score
            for claim in pack.claims
            if claim.node_id == "claim:precipitation"
        ]
        self.assertEqual(len(set(rain)), 1)

    def test_invalid_event_exclusion_policy_is_rejected_without_episode_memory(self) -> None:
        with self.assertRaisesRegex(ValueError, "episode_exclusion_days"):
            self.builder.build(
                query(),
                RAIN_SEEDS,
                episode_exclusion_days=-1,
                ablation=AblationConfig(episodic_memory=False),
            )


if __name__ == "__main__":
    unittest.main()
