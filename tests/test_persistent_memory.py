from __future__ import annotations

import sys
import unittest
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from cwm.adapter import AdaptedSample
from cwm.retrieval import CausalRetriever
from cwm.schema import CausalRule, Claim, Episode, EpisodeClaimTrace, QueryContext
from cwm.weathersyn_bridge import build_memory


class PersistentMemoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rules = PROJECT / "assets" / "weather_causal_rules.v1.json"
        self.history = PROJECT / "examples" / "sample_weathersyn.json"
        self.observations = PROJECT / "examples" / "sample_train_observations.json"
        self.keywords = PROJECT / "examples" / "sample_keywords_map.json"

    def test_history_cache_populates_semantic_episode_states(self) -> None:
        memory = build_memory(
            self.rules,
            [self.history],
            self.keywords,
            [self.observations],
        )
        episode = next(iter(memory.episodes.values()))
        self.assertIn("obs:low_pressure_center", episode.observed_states)
        self.assertIn("obs:high_moisture", episode.observed_states)
        self.assertFalse(any(item.startswith("available:") for item in episode.observed_states))
        self.assertEqual(episode.region, "pacific_northwest")
        self.assertEqual(episode.regimes, frozenset({"maritime"}))
        self.assertIn(
            (1, "r:rain_setup_to_precip"), episode.causal_rule_motifs
        )
        self.assertIn(
            (2, "r:rain_setup_to_precip"), episode.causal_rule_motifs
        )
        day_two_rain = next(
            trace
            for trace in episode.causal_claim_traces
            if trace.horizon == 2
            and trace.aspect == "Event"
            and trace.label == "Precipitation"
        )
        self.assertIn((1, "r:high_moisture_available"), day_two_rain.rule_motifs)
        self.assertNotIn((2, "r:high_moisture_available"), day_two_rain.rule_motifs)
        self.assertIn((2, "r:rain_setup_to_precip"), day_two_rain.rule_motifs)

        query = QueryContext(
            city="Seattle",
            timestamp=datetime(2022, 2, 3, 10),
            season="winter",
            horizon=4,
            region="pacific_northwest",
            regimes=frozenset({"maritime"}),
            observed_states=episode.observed_states,
        )
        retrieved = CausalRetriever(memory).retrieve_episodes(query, limit=1)
        self.assertEqual(retrieved[0].score, 1.0)
        self.assertEqual(retrieved[0].context_tier, "city_season")

    def test_history_without_cache_uses_only_availability_fallback(self) -> None:
        memory = build_memory(self.rules, [self.history], self.keywords)
        episode = next(iter(memory.episodes.values()))
        self.assertTrue(all(item.startswith("available:") for item in episode.observed_states))
        self.assertEqual(episode.causal_rule_motifs, frozenset())

    def test_event_disjoint_retrieval_excludes_nearby_same_city_episode(self) -> None:
        memory = build_memory(
            self.rules,
            [self.history],
            self.keywords,
            [self.observations],
        )
        episode = next(iter(memory.episodes.values()))
        query = QueryContext(
            city=episode.city,
            timestamp=episode.timestamp.replace(day=episode.timestamp.day + 1),
            season=episode.season,
            horizon=4,
            observed_states=episode.observed_states,
        )
        retriever = CausalRetriever(memory)
        self.assertEqual(len(retriever.retrieve_episodes(query)), 1)
        self.assertEqual(
            retriever.retrieve_episodes(query, event_exclusion_days=2), ()
        )

        other_city_query = QueryContext(
            city="Boston",
            timestamp=query.timestamp,
            season=query.season,
            horizon=4,
            observed_states=query.observed_states,
        )
        self.assertEqual(
            len(
                retriever.retrieve_episodes(
                    other_city_query,
                    event_exclusion_days=2,
                    event_exclusion_scope="same_city",
                )
            ),
            1,
        )
        self.assertEqual(
            retriever.retrieve_episodes(
                other_city_query,
                event_exclusion_days=2,
                event_exclusion_scope="global",
            ),
            (),
        )

    def test_hierarchical_retrieval_backfills_context_cohorts_in_order(self) -> None:
        memory = build_memory(self.rules)

        def add_episode(
            episode_id: str,
            city: str,
            region: str,
            season: str,
            day: int,
        ) -> None:
            memory.add_adapted_sample(
                AdaptedSample(
                    Episode(
                        id=episode_id,
                        city=city,
                        timestamp=datetime(2021, 1, day, 10),
                        season=season,
                        evidence_ids=(),
                        claim_ids=(),
                        observed_states=frozenset(
                            {"obs:low_moisture"}
                            if episode_id == "city"
                            else {"obs:high_moisture"}
                        ),
                        region=region,
                        regimes=(
                            frozenset()
                            if episode_id == "city"
                            else frozenset({"maritime"})
                        ),
                    ),
                    (),
                    (),
                )
            )

        add_episode("city", "Seattle", "pacific_northwest", "winter", 1)
        add_episode("region", "Portland", "pacific_northwest", "winter", 2)
        add_episode("season", "Boston", "northeast", "winter", 3)
        add_episode("global", "Boston", "northeast", "summer", 4)
        query = QueryContext(
            city="Seattle",
            timestamp=datetime(2022, 1, 10, 10),
            season="winter",
            horizon=4,
            region="pacific_northwest",
            regimes=frozenset({"maritime"}),
            observed_states=frozenset({"obs:high_moisture"}),
        )
        retrieved = CausalRetriever(memory).retrieve_episodes(query, limit=4)
        self.assertEqual(
            [item.context_tier for item in retrieved],
            ["city_season", "region_season", "season", "global"],
        )
        self.assertTrue(retrieved[1].region_match)
        self.assertEqual(retrieved[1].regime_similarity, 1.0)
        flat = CausalRetriever(memory).retrieve_episodes(
            query, limit=4, hierarchical=False
        )
        self.assertEqual(flat[0].episode.id, "region")
        self.assertEqual(flat[0].context_tier, "region_season")

    def test_horizon_aware_claim_motif_reranks_same_context_episodes(self) -> None:
        memory = build_memory(self.rules)

        def add_episode(episode_id: str, label: str) -> None:
            claim_id = f"{episode_id}:claim"
            memory.add_adapted_sample(
                AdaptedSample(
                    Episode(
                        id=episode_id,
                        city="Seattle",
                        timestamp=datetime(2021, 1, 1, 10),
                        season="winter",
                        evidence_ids=(),
                        claim_ids=(claim_id,),
                        observed_states=frozenset({"obs:high_moisture"}),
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
        query = QueryContext(
            city="Seattle",
            timestamp=datetime(2022, 1, 10, 10),
            season="winter",
            horizon=4,
            region="pacific_northwest",
            regimes=frozenset({"maritime"}),
            observed_states=frozenset({"obs:high_moisture"}),
        )

        without_motif = CausalRetriever(memory).retrieve_episodes(
            query, limit=2, grounded_claims_only=False
        )
        self.assertEqual(without_motif[0].episode.id, "a:snow")
        with_motif = CausalRetriever(memory).retrieve_episodes(
            query,
            limit=2,
            claim_motif=frozenset({(1, "Event", "Precipitation")}),
            grounded_claims_only=False,
        )
        self.assertEqual(with_motif[0].episode.id, "z:rain")
        self.assertEqual(with_motif[0].context_score, 1.0)
        self.assertEqual(with_motif[0].claim_motif_similarity, 1.0)
        self.assertEqual(with_motif[1].claim_motif_similarity, 0.0)

    def test_causal_mechanism_reranks_episodes_with_the_same_claim(self) -> None:
        memory = build_memory(self.rules)
        memory.add_rule(
            CausalRule(
                id="r:direct_precip_alt",
                premises=("obs:precip_signal",),
                target="claim:precipitation",
                relation="supports",
                sign=1,
                confidence=0.40,
                lag_days=(0, 0),
                provenance=("test:alternate-valid-mechanism",),
            )
        )

        main_rules = (
            (1, "r:high_moisture_available"),
            (1, "r:low_center_to_low"),
            (1, "r:low_cloud_to_lift"),
            (1, "r:moist_lift_to_rain_setup"),
            (1, "r:rain_setup_to_precip"),
        )
        main_seeds = (
            (1, "obs:high_cloud_cover"),
            (1, "obs:high_moisture"),
            (1, "obs:low_pressure_center"),
            (1, "obs:precip_signal"),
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
            memory.add_adapted_sample(
                AdaptedSample(
                    Episode(
                        id=episode_id,
                        city="Seattle",
                        timestamp=datetime(2021, 1, 1, 10),
                        season="winter",
                        evidence_ids=(),
                        claim_ids=(claim_id,),
                        observed_states=frozenset(
                            seed_id for _, seed_id in main_seeds
                        ),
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
            "a:alternate_path",
            ((1, "r:direct_precip_alt"),),
            ((1, "obs:precip_signal"),),
        )
        add_episode("z:rain_path", main_rules, main_seeds)
        query = QueryContext(
            city="Seattle",
            timestamp=datetime(2022, 1, 10, 10),
            season="winter",
            horizon=4,
            region="pacific_northwest",
            regimes=frozenset({"maritime"}),
            observed_states=frozenset(seed_id for _, seed_id in main_seeds),
        )
        claim_motif = frozenset({(1, "Event", "Precipitation")})

        claim_only = CausalRetriever(memory).retrieve_episodes(
            query, limit=2, claim_motif=claim_motif
        )
        self.assertEqual(claim_only[0].episode.id, "a:alternate_path")
        with_mechanism = CausalRetriever(memory).retrieve_episodes(
            query,
            limit=2,
            claim_motif=claim_motif,
            causal_mechanism_motif=frozenset(main_rules),
        )
        self.assertEqual(with_mechanism[0].episode.id, "z:rain_path")
        self.assertEqual(with_mechanism[0].causal_mechanism_similarity, 1.0)
        self.assertEqual(with_mechanism[1].causal_mechanism_similarity, 0.0)
        self.assertAlmostEqual(with_mechanism[0].context_weight, 0.60)
        self.assertAlmostEqual(with_mechanism[0].claim_motif_weight, 0.15)
        self.assertAlmostEqual(with_mechanism[0].causal_mechanism_weight, 0.25)

    def test_episode_causal_motif_rejects_unknown_rule_ids(self) -> None:
        memory = build_memory(self.rules)
        claim = Claim(
            id="bad:claim",
            episode_id="bad:mechanism",
            aspect="Event",
            label="Precipitation",
            horizon=1,
        )
        with self.assertRaisesRegex(KeyError, "unknown rules"):
            memory.add_adapted_sample(
                AdaptedSample(
                    Episode(
                        id="bad:mechanism",
                        city="Seattle",
                        timestamp=datetime(2021, 1, 1, 10),
                        season="winter",
                        evidence_ids=(),
                        claim_ids=(claim.id,),
                        observed_states=frozenset({"obs:precip_signal"}),
                        causal_claim_traces=(
                            EpisodeClaimTrace(
                                claim_id=claim.id,
                                horizon=1,
                                aspect="Event",
                                label="Precipitation",
                                rule_motifs=((1, "r:not_in_schema"),),
                                seed_motifs=((1, "obs:precip_signal"),),
                            ),
                        ),
                    ),
                    (),
                    (claim,),
                )
            )

    def test_episode_causal_trace_rejects_a_disconnected_rule_path(self) -> None:
        memory = build_memory(self.rules)
        claim = Claim(
            id="disconnected:claim",
            episode_id="disconnected:episode",
            aspect="Event",
            label="Precipitation",
            horizon=1,
        )
        with self.assertRaisesRegex(ValueError, "disconnected"):
            memory.add_adapted_sample(
                AdaptedSample(
                    Episode(
                        id="disconnected:episode",
                        city="Seattle",
                        timestamp=datetime(2021, 1, 1, 10),
                        season="winter",
                        evidence_ids=(),
                        claim_ids=(claim.id,),
                        observed_states=frozenset({"obs:precip_signal"}),
                        causal_claim_traces=(
                            EpisodeClaimTrace(
                                claim_id=claim.id,
                                horizon=1,
                                aspect="Event",
                                label="Precipitation",
                                rule_motifs=((1, "r:rain_setup_to_precip"),),
                                seed_motifs=((1, "obs:precip_signal"),),
                            ),
                        ),
                    ),
                    (),
                    (claim,),
                )
            )


if __name__ == "__main__":
    unittest.main()
