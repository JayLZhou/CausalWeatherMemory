from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

from .memory import CausalMemory
from .schema import CausalPath, Episode, QueryContext


ClaimMotifKey = tuple[int, str, str]
RuleMotifKey = tuple[int, str]


@dataclass(frozen=True)
class RetrievedEpisode:
    episode: Episode
    score: float
    context_score: float
    context_tier: str
    city_match: bool
    region_match: bool
    season_match: bool
    state_similarity: float
    regime_similarity: float
    claim_motif_similarity: float
    causal_mechanism_similarity: float
    context_weight: float
    claim_motif_weight: float
    causal_mechanism_weight: float


class CausalRetriever:
    def __init__(self, memory: CausalMemory) -> None:
        self.memory = memory

    def retrieve_episodes(
        self,
        query: QueryContext,
        limit: int = 5,
        event_exclusion_days: int = 0,
        event_exclusion_scope: str = "same_city",
        hierarchical: bool = True,
        claim_motif: frozenset[ClaimMotifKey] = frozenset(),
        causal_mechanism_motif: frozenset[RuleMotifKey] = frozenset(),
        grounded_claims_only: bool = True,
    ) -> tuple[RetrievedEpisode, ...]:
        if event_exclusion_days < 0:
            raise ValueError("event_exclusion_days must be non-negative")
        if event_exclusion_scope not in {"same_city", "global"}:
            raise ValueError("event_exclusion_scope must be 'same_city' or 'global'")
        cohorts: dict[str, list[RetrievedEpisode]] = {
            "city_season": [],
            "region_season": [],
            "season": [],
            "global": [],
        }
        ranked: list[RetrievedEpisode] = []
        for episode in self.memory.episodes.values():
            if episode.timestamp >= query.timestamp:
                continue
            time_gap_days = (
                query.timestamp - episode.timestamp
            ).total_seconds() / 86400.0
            same_event_scope = (
                event_exclusion_scope == "global" or episode.city == query.city
            )
            if (
                event_exclusion_days > 0
                and same_event_scope
                and time_gap_days <= event_exclusion_days
            ):
                continue
            state_union = query.observed_states.union(episode.observed_states)
            state_overlap = query.observed_states.intersection(episode.observed_states)
            jaccard = len(state_overlap) / len(state_union) if state_union else 0.0
            city_match = episode.city == query.city
            region_match = bool(
                query.region and episode.region and episode.region == query.region
            )
            season_match = episode.season == query.season
            regime_union = query.regimes.union(episode.regimes)
            regime_overlap = query.regimes.intersection(episode.regimes)
            regime_similarity = (
                len(regime_overlap) / len(regime_union) if regime_union else 0.0
            )
            if city_match and season_match:
                context_tier = "city_season"
            elif region_match and season_match:
                context_tier = "region_season"
            elif season_match:
                context_tier = "season"
            else:
                context_tier = "global"
            context_score = (
                0.35 * float(city_match)
                + 0.15 * float(season_match)
                + 0.35 * jaccard
                + 0.15 * regime_similarity
            )
            eligible_claim_ids = (
                episode.grounded_claim_ids
                if grounded_claims_only
                else frozenset(episode.claim_ids)
            )
            episode_motif = frozenset(
                (claim.horizon, claim.aspect, claim.label)
                for claim_id in eligible_claim_ids
                if (claim := self.memory.claims.get(claim_id)) is not None
            )
            motif_union = claim_motif.union(episode_motif)
            motif_similarity = (
                len(claim_motif.intersection(episode_motif)) / len(motif_union)
                if motif_union
                else 0.0
            )
            mechanism_union = causal_mechanism_motif.union(
                episode.causal_rule_motifs
            )
            mechanism_similarity = (
                len(
                    causal_mechanism_motif.intersection(
                        episode.causal_rule_motifs
                    )
                )
                / len(mechanism_union)
                if mechanism_union
                else 0.0
            )
            raw_context_weight = 0.60
            raw_claim_weight = 0.15 if claim_motif else 0.0
            raw_mechanism_weight = 0.25 if causal_mechanism_motif else 0.0
            weight_total = (
                raw_context_weight + raw_claim_weight + raw_mechanism_weight
            )
            context_weight = raw_context_weight / weight_total
            claim_weight = raw_claim_weight / weight_total
            mechanism_weight = raw_mechanism_weight / weight_total
            score = (
                context_weight * context_score
                + claim_weight * motif_similarity
                + mechanism_weight * mechanism_similarity
            )
            retrieved = RetrievedEpisode(
                episode=episode,
                score=score,
                context_score=context_score,
                context_tier=context_tier,
                city_match=city_match,
                region_match=region_match,
                season_match=season_match,
                state_similarity=jaccard,
                regime_similarity=regime_similarity,
                claim_motif_similarity=motif_similarity,
                causal_mechanism_similarity=mechanism_similarity,
                context_weight=context_weight,
                claim_motif_weight=claim_weight,
                causal_mechanism_weight=mechanism_weight,
            )
            cohorts[context_tier].append(retrieved)
            ranked.append(retrieved)

        if not hierarchical:
            ranked.sort(
                key=lambda item: (
                    -item.score,
                    item.episode.timestamp,
                    item.episode.id,
                )
            )
            return tuple(ranked[:limit])

        selected: list[RetrievedEpisode] = []
        for tier in ("city_season", "region_season", "season", "global"):
            cohort = cohorts[tier]
            cohort.sort(
                key=lambda item: (
                    -item.score,
                    -item.causal_mechanism_similarity,
                    -item.claim_motif_similarity,
                    -item.state_similarity,
                    -item.regime_similarity,
                    item.episode.timestamp,
                    item.episode.id,
                )
            )
            selected.extend(cohort[: max(0, limit - len(selected))])
            if len(selected) >= limit:
                break
        return tuple(selected)

    def find_paths(
        self,
        seed_ids: set[str],
        target_id: str,
        query: QueryContext,
        horizon: int,
        max_hops: int = 4,
        limit: int = 5,
    ) -> tuple[CausalPath, ...]:
        """Best-first directed expansion with condition gates and hub penalty."""

        if target_id not in self.memory.nodes:
            return ()
        heap: list[tuple[float, tuple[str, ...], tuple[str, ...]]] = []
        for seed in sorted(seed_ids):
            if seed in self.memory.nodes:
                heapq.heappush(heap, (-1.0, (seed,), ()))

        results: list[CausalPath] = []
        while heap and len(results) < limit:
            negative_score, node_path, edge_path = heapq.heappop(heap)
            score = -negative_score
            current = node_path[-1]
            if current == target_id and edge_path:
                results.append(CausalPath(node_path, edge_path, score))
                continue
            if len(edge_path) >= max_hops:
                continue

            degree_penalty = 1.0 / math.sqrt(max(1, len(self.memory.outgoing[current])))
            for edge_id in sorted(self.memory.outgoing[current]):
                edge = self.memory.edges[edge_id]
                if not edge.conditions.matches(query, horizon=horizon):
                    continue
                if not (edge.lag_days[0] <= horizon - 1 <= edge.lag_days[1]):
                    continue
                if edge.target in node_path:
                    continue
                next_score = score * edge.confidence * 0.9 * degree_penalty
                heapq.heappush(
                    heap,
                    (-next_score, node_path + (edge.target,), edge_path + (edge.id,)),
                )
        return tuple(results)

    def build_working_memory(
        self,
        seed_ids: set[str],
        target_ids: set[str],
        query: QueryContext,
        max_hops: int = 4,
    ) -> dict[str, tuple[CausalPath, ...]]:
        return {
            target: self.find_paths(
                seed_ids,
                target,
                query,
                horizon=query.horizon,
                max_hops=max_hops,
            )
            for target in sorted(target_ids)
        }
