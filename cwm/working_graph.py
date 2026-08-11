from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Iterable, Mapping

from .memory import CausalMemory
from .evidence_policy import validate_observation_evidence
from .retrieval import CausalRetriever
from .schema import NodeKind, ObservationSeed, QueryContext


@dataclass(frozen=True)
class Activation:
    node_id: str
    horizon: int
    polarity: int
    score: float
    depth: int
    rule_ids: tuple[str, ...] = ()
    rule_motifs: tuple[tuple[int, str], ...] = ()
    seed_ids: tuple[str, ...] = ()
    seed_motifs: tuple[tuple[int, str], ...] = ()
    provenance: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExpansionStep:
    step: int
    rule_id: str
    premise_ids: tuple[str, ...]
    premise_kinds: tuple[str, ...]
    target_id: str
    target_kind: str
    horizon: int
    polarity: int
    support_score: float
    priority: float
    effective_lag_days: int
    temporal_factor: float
    memory_necessity_rate: float | None
    memory_guidance_factor: float


@dataclass(frozen=True)
class CandidateClaim:
    node_id: str
    horizon: int
    aspect: str
    label: str
    score: float
    causal_score: float
    episodic_prior: float
    episodic_support_weight: float
    episodic_counter_weight: float
    episodic_abstain_weight: float
    counter_score: float
    pre_memory_status: str
    status: str
    reason: str
    rule_ids: tuple[str, ...]
    rule_motifs: tuple[tuple[int, str], ...]
    seed_ids: tuple[str, ...]
    seed_motifs: tuple[tuple[int, str], ...]
    evidence_refs: tuple[str, ...]
    provenance: tuple[str, ...]


@dataclass(frozen=True)
class EpisodeAnalogue:
    episode_id: str
    city: str
    timestamp: str
    season: str
    score: float
    retrieval_tier: str
    context_score: float
    state_similarity: float
    regime_similarity: float
    claim_motif_similarity: float
    causal_mechanism_similarity: float
    context_weight: float
    claim_motif_weight: float
    causal_mechanism_weight: float
    total_claim_count: int
    grounded_claim_count: int
    eligible_claim_count: int
    aspect_coverage: tuple[str, ...]
    claim_motif: tuple[str, ...]
    causal_mechanism_motif: tuple[str, ...]


@dataclass(frozen=True)
class AblationConfig:
    name: str = "full"
    conjunctive_gates: bool = True
    condition_gates: bool = True
    auditor: bool = True
    counterevidence: bool = True
    episodic_memory: bool = True
    dynamic_expansion: bool = True
    temporal_decay: bool = True
    interventional_memory_guidance: bool = True
    hierarchical_episode_retrieval: bool = True
    claim_motif_retrieval: bool = True
    causal_mechanism_retrieval: bool = True
    causal_claim_grounding: bool = True
    signed_episodic_memory: bool = True


@dataclass(frozen=True)
class ReportEvidencePack:
    city: str
    timestamp: str
    region: str
    season: str
    regimes: tuple[str, ...]
    max_horizon: int
    mode: str
    controlled_day_aspects: tuple[str, ...]
    ablation: str
    expansion_budget: int
    episode_retrieval_mode: str
    claim_motif_retrieval: bool
    causal_mechanism_retrieval: bool
    causal_claim_grounding: bool
    signed_episodic_memory: bool
    episodic_prior_strength: float
    episodic_counter_threshold: float
    episodic_counter_effect_threshold: float
    episode_exclusion_days: int
    episode_exclusion_scope: str
    claims: tuple[CandidateClaim, ...]
    episode_analogues: tuple[EpisodeAnalogue, ...]
    expansion_trace: tuple[ExpansionStep, ...]

    def to_dict(self) -> dict:
        return asdict(self)


class DynamicReportGraphBuilder:
    """Instantiate a query-specific causal report graph by forward gate firing."""

    def __init__(self, memory: CausalMemory) -> None:
        self.memory = memory

    @staticmethod
    def _merge_unique(groups: Iterable[Iterable[str]]) -> tuple[str, ...]:
        return tuple(sorted({item for group in groups for item in group}))

    @staticmethod
    def _motif_similarity(
        current: tuple[tuple[int, str], ...],
        historical: tuple[tuple[int, str], ...],
    ) -> float:
        left = frozenset(current)
        right = frozenset(historical)
        union = left.union(right)
        return len(left.intersection(right)) / len(union) if union else 0.0

    def _episode_signal_for_candidate(
        self,
        candidate: CandidateClaim,
        retrieved,
        causal_claim_grounding: bool,
    ) -> tuple[float, float, float]:
        """Classify one episode as mechanism-matched support/counter/abstain."""

        episode = retrieved.episode
        eligible_claim_ids = (
            episode.grounded_claim_ids
            if causal_claim_grounding
            else frozenset(episode.claim_ids)
        )
        eligible_claims = tuple(
            self.memory.claims[claim_id]
            for claim_id in eligible_claim_ids
            if claim_id in self.memory.claims
        )
        target_key = (candidate.horizon, candidate.aspect, candidate.label)
        exact_claims = tuple(
            claim
            for claim in eligible_claims
            if (claim.horizon, claim.aspect, claim.label) == target_key
        )
        alternative_claims = tuple(
            claim
            for claim in eligible_claims
            if claim.horizon == candidate.horizon
            and claim.aspect == candidate.aspect
            and claim.label != candidate.label
        )
        traces = {
            trace.claim_id: trace for trace in episode.causal_claim_traces
        }

        def mechanism_similarity(claim_ids: Iterable[str]) -> float:
            scores: list[float] = []
            for claim_id in claim_ids:
                trace = traces.get(claim_id)
                if trace is None:
                    if not causal_claim_grounding:
                        scores.append(1.0)
                    continue
                scores.append(
                    self._motif_similarity(
                        candidate.rule_motifs, trace.rule_motifs
                    )
                )
            return max(scores, default=0.0)

        if exact_claims:
            similarity = mechanism_similarity(claim.id for claim in exact_claims)
            support = retrieved.score * similarity
            return support, 0.0, retrieved.score - support

        covered = (
            candidate.horizon,
            candidate.aspect,
        ) in episode.aspect_coverage
        if covered and alternative_claims:
            similarity = mechanism_similarity(
                claim.id for claim in alternative_claims
            )
            counter = retrieved.score * similarity
            return 0.0, counter, retrieved.score - counter

        return 0.0, 0.0, retrieved.score

    def activate(
        self,
        query: QueryContext,
        observations: Iterable[ObservationSeed],
        max_depth: int = 5,
        expansion_budget: int = 128,
        lag_decay: float | None = None,
        ablation: AblationConfig = AblationConfig(),
        trace: list[ExpansionStep] | None = None,
        disabled_rule_ids: frozenset[str] = frozenset(),
    ) -> dict[tuple[str, int, int], Activation]:
        if not 1 <= query.horizon <= 4:
            raise ValueError("WeatherSyn report horizon must be in [1, 4]")

        activations: dict[tuple[str, int, int], Activation] = {}
        for observation in observations:
            if observation.node_id not in self.memory.nodes:
                raise KeyError(f"unknown observation node: {observation.node_id}")
            observation_node = self.memory.nodes[observation.node_id]
            if observation_node.kind != NodeKind.OBSERVATION:
                raise ValueError(f"seed is not an observation node: {observation.node_id}")
            if observation_node.attributes.get("evidence_variable_groups"):
                validate_observation_evidence(observation_node, observation.evidence_refs)
            if observation.horizon > query.horizon:
                raise ValueError("observation horizon exceeds requested report horizon")
            activations[(observation.node_id, observation.horizon, 1)] = Activation(
                node_id=observation.node_id,
                horizon=observation.horizon,
                polarity=1,
                score=observation.confidence,
                depth=0,
                seed_ids=(observation.node_id,),
                seed_motifs=((observation.horizon, observation.node_id),),
                provenance=observation.evidence_refs,
            )

        effective_depth = max_depth if ablation.dynamic_expansion else 1
        if expansion_budget < 1:
            raise ValueError("expansion_budget must be positive")
        if lag_decay is None:
            lag_decay = float(self.memory.inference_defaults.get("lag_decay", 0.85))
        if not 0 < lag_decay <= 1:
            raise ValueError("lag_decay must be in (0, 1]")
        target_frequency: dict[str, int] = {}
        for rule in self.memory.rules.values():
            target_frequency[rule.target] = target_frequency.get(rule.target, 0) + 1

        for step_index in range(1, expansion_budget + 1):
            ready: list[
                tuple[
                    float,
                    float,
                    str,
                    int,
                    Activation,
                    tuple[str, ...],
                    int,
                    float,
                    float | None,
                    float,
                ]
            ] = []
            for rule in sorted(self.memory.rules.values(), key=lambda item: item.id):
                if rule.id in disabled_rule_ids:
                    continue
                for target_horizon in range(1, query.horizon + 1):
                    if ablation.condition_gates and not rule.conditions.matches(
                        query, horizon=target_horizon
                    ):
                        continue
                    premise_activations: list[Activation] = []
                    target_offset = target_horizon - 1
                    for premise in rule.premises:
                        compatible = [
                            activation
                            for (node_id, _, polarity), activation in activations.items()
                            if node_id == premise
                            and polarity == 1
                            and rule.lag_days[0]
                            <= target_offset - (activation.horizon - 1)
                            <= rule.lag_days[1]
                            and rule.id not in activation.rule_ids
                        ]
                        if not compatible:
                            premise_activations = []
                            break
                        premise_activations.append(
                            max(compatible, key=lambda item: (item.score, -item.depth, item.node_id))
                        )
                    if not ablation.conjunctive_gates and not premise_activations:
                        compatible_any = [
                            activation
                            for (node_id, _, polarity), activation in activations.items()
                            if node_id in rule.premises
                            and polarity == 1
                            and rule.lag_days[0]
                            <= target_offset - (activation.horizon - 1)
                            <= rule.lag_days[1]
                            and rule.id not in activation.rule_ids
                        ]
                        if compatible_any:
                            premise_activations = [max(compatible_any, key=lambda item: item.score)]
                    if not premise_activations:
                        continue

                    if not ablation.conjunctive_gates:
                        premise_activations = [max(premise_activations, key=lambda item: item.score)]

                    candidate_depth = max(item.depth for item in premise_activations) + 1
                    if candidate_depth > effective_depth:
                        continue

                    geometric_support = math.prod(item.score for item in premise_activations) ** (
                        1.0 / len(premise_activations)
                    )
                    effective_lag = max(
                        target_offset - (item.horizon - 1) for item in premise_activations
                    )
                    temporal_factor = (
                        lag_decay**effective_lag if ablation.temporal_decay else 1.0
                    )
                    score = (
                        geometric_support
                        * rule.confidence
                        * (0.96 ** (candidate_depth - 1))
                        * temporal_factor
                    )
                    key = (rule.target, target_horizon, rule.sign)
                    candidate = Activation(
                        node_id=rule.target,
                        horizon=target_horizon,
                        polarity=rule.sign,
                        score=score,
                        depth=candidate_depth,
                        rule_ids=self._merge_unique(
                            [*(item.rule_ids for item in premise_activations), (rule.id,)]
                        ),
                        rule_motifs=tuple(
                            sorted(
                                {
                                    motif
                                    for item in premise_activations
                                    for motif in item.rule_motifs
                                }
                                | {(target_horizon, rule.id)}
                            )
                        ),
                        seed_ids=self._merge_unique(item.seed_ids for item in premise_activations),
                        seed_motifs=tuple(
                            sorted(
                                {
                                    motif
                                    for item in premise_activations
                                    for motif in item.seed_motifs
                                }
                            )
                        ),
                        provenance=self._merge_unique(
                            [*(item.provenance for item in premise_activations), rule.provenance]
                        ),
                    )
                    previous = activations.get(key)
                    if previous is not None and candidate.score <= previous.score + 1e-12:
                        continue
                    kind_weight = {
                        NodeKind.DIAGNOSTIC: 1.12,
                        NodeKind.PHENOMENON: 1.08,
                        NodeKind.CLAIM: 1.00,
                    }.get(self.memory.nodes[rule.target].kind, 1.0)
                    hub_penalty = math.sqrt(max(1, target_frequency[rule.target]))
                    rule_memory = self.memory.rule_memory.get(rule.id)
                    necessity_rate = (
                        rule_memory.necessity_rate if rule_memory is not None else None
                    )
                    memory_guidance_factor = (
                        0.5 + 0.5 * necessity_rate
                        if ablation.interventional_memory_guidance
                        and necessity_rate is not None
                        else 1.0
                    )
                    priority = (
                        score
                        * kind_weight
                        * memory_guidance_factor
                        / hub_penalty
                    )
                    ready.append(
                        (
                            priority,
                            score,
                            rule.id,
                            target_horizon,
                            candidate,
                            tuple(item.node_id for item in premise_activations),
                            effective_lag,
                            temporal_factor,
                            necessity_rate,
                            memory_guidance_factor,
                        )
                    )
            if not ready:
                break
            ready.sort(key=lambda item: (-item[0], -item[1], item[2], item[3]))
            (
                priority,
                _,
                rule_id,
                target_horizon,
                selected,
                premise_ids,
                effective_lag,
                temporal_factor,
                necessity_rate,
                memory_guidance_factor,
            ) = ready[0]
            activations[(selected.node_id, target_horizon, selected.polarity)] = selected
            if trace is not None:
                trace.append(
                    ExpansionStep(
                        step=step_index,
                        rule_id=rule_id,
                        premise_ids=premise_ids,
                        premise_kinds=tuple(
                            self.memory.nodes[node_id].kind.value
                            for node_id in premise_ids
                        ),
                        target_id=selected.node_id,
                        target_kind=self.memory.nodes[selected.node_id].kind.value,
                        horizon=target_horizon,
                        polarity=selected.polarity,
                        support_score=selected.score,
                        priority=priority,
                        effective_lag_days=effective_lag,
                        temporal_factor=temporal_factor,
                        memory_necessity_rate=necessity_rate,
                        memory_guidance_factor=memory_guidance_factor,
                    )
                )
        return activations

    def build(
        self,
        query: QueryContext,
        observations: Iterable[ObservationSeed],
        controlled_aspects: set[str] | Mapping[int, Iterable[str]] | None = None,
        minimum_score: float = 0.20,
        conflict_ratio: float = 0.85,
        episode_limit: int = 3,
        expansion_budget: int = 128,
        episodic_weight: float = 0.20,
        episodic_prior_strength: float = 2.0,
        episodic_counter_threshold: float = 1.0,
        episodic_counter_effect_threshold: float = -0.25,
        episode_exclusion_days: int = 0,
        episode_exclusion_scope: str = "same_city",
        lag_decay: float | None = None,
        ablation: AblationConfig = AblationConfig(),
    ) -> ReportEvidencePack:
        if episode_exclusion_days < 0:
            raise ValueError("episode_exclusion_days must be non-negative")
        if episode_exclusion_scope not in {"same_city", "global"}:
            raise ValueError("episode_exclusion_scope must be 'same_city' or 'global'")
        if episodic_weight < 0:
            raise ValueError("episodic_weight must be non-negative")
        if episodic_prior_strength <= 0:
            raise ValueError("episodic_prior_strength must be positive")
        if episodic_counter_threshold < 0:
            raise ValueError("episodic_counter_threshold must be non-negative")
        if not -1.0 <= episodic_counter_effect_threshold <= 0.0:
            raise ValueError(
                "episodic_counter_effect_threshold must be in [-1, 0]"
            )
        observations = tuple(observations)
        evidence_by_seed = {item.node_id: item.evidence_refs for item in observations}
        expansion_trace: list[ExpansionStep] = []
        activations = self.activate(
            query,
            observations,
            expansion_budget=expansion_budget,
            lag_decay=lag_decay,
            ablation=ablation,
            trace=expansion_trace,
        )
        candidates: list[CandidateClaim] = []

        for node in sorted(self.memory.nodes.values(), key=lambda item: item.id):
            if node.kind != NodeKind.CLAIM:
                continue
            aspect = str(node.attributes.get("aspect", "Unknown"))
            label = str(node.attributes.get("label", node.label))
            for horizon in range(1, query.horizon + 1):
                if controlled_aspects is not None:
                    if isinstance(controlled_aspects, Mapping):
                        allowed_aspects = frozenset(
                            controlled_aspects.get(horizon, ())
                        )
                    else:
                        allowed_aspects = frozenset(controlled_aspects)
                    if aspect not in allowed_aspects:
                        continue
                positive = activations.get((node.id, horizon, 1))
                negative = activations.get((node.id, horizon, -1))
                if positive is None and negative is None:
                    continue
                positive_score = positive.score if positive else 0.0
                negative_score = negative.score if negative and ablation.counterevidence else 0.0
                positive_loses_adjudication = bool(positive) and any(
                    self.memory.rule_adjudication_status(rule_id, query, horizon) == "loser"
                    for rule_id in positive.rule_ids
                    if rule_id in self.memory.rules
                )
                if positive_score < minimum_score:
                    status, reason = "rejected", "weak_or_missing_support"
                elif ablation.auditor and positive_loses_adjudication:
                    status, reason = "rejected", "adjudicated_counterrule_wins"
                elif ablation.auditor and negative_score >= positive_score * conflict_ratio:
                    status, reason = "uncertain", "material_counterevidence"
                else:
                    conflicted_rule = ablation.auditor and any(
                        self.memory.rule_adjudication_status(rule_id, query, horizon)
                        == "unresolved"
                        for rule_id in positive.rule_ids
                        if rule_id in self.memory.rules
                    )
                    if conflicted_rule:
                        status, reason = "uncertain", "unresolved_rule_conflict"
                    else:
                        status, reason = "accepted", "verified_causal_gate"

                support = positive or negative
                evidence_refs = self._merge_unique(
                    evidence_by_seed.get(seed_id, ()) for seed_id in support.seed_ids
                )
                candidates.append(
                    CandidateClaim(
                        node_id=node.id,
                        horizon=horizon,
                        aspect=aspect,
                        label=label,
                        score=positive_score,
                        causal_score=positive_score,
                        episodic_prior=0.0,
                        episodic_support_weight=0.0,
                        episodic_counter_weight=0.0,
                        episodic_abstain_weight=0.0,
                        counter_score=negative_score,
                        pre_memory_status=status,
                        status=status,
                        reason=reason,
                        rule_ids=positive.rule_ids if positive else (),
                        rule_motifs=positive.rule_motifs if positive else (),
                        seed_ids=support.seed_ids,
                        seed_motifs=support.seed_motifs,
                        evidence_refs=evidence_refs,
                        provenance=positive.provenance if positive else negative.provenance,
                    )
                )

        candidates.sort(key=lambda item: (item.horizon, item.aspect, -item.score, item.label))
        current_motif = frozenset(
            (item.horizon, item.aspect, item.label)
            for item in candidates
            if item.status == "accepted"
        )
        current_mechanism_motif = frozenset(
            motif
            for item in candidates
            if item.status == "accepted"
            for motif in item.rule_motifs
        )
        episode_query = QueryContext(
            city=query.city,
            timestamp=query.timestamp,
            season=query.season,
            horizon=query.horizon,
            region=query.region,
            regimes=query.regimes,
            observed_states=frozenset(item.node_id for item in observations),
        )
        retrieval_motif = (
            current_motif if ablation.claim_motif_retrieval else frozenset()
        )
        retrieval_mechanism_motif = (
            current_mechanism_motif
            if ablation.causal_mechanism_retrieval
            else frozenset()
        )
        base_episodes = (
            CausalRetriever(self.memory).retrieve_episodes(
                episode_query,
                limit=max(episode_limit * 4, episode_limit),
                event_exclusion_days=episode_exclusion_days,
                event_exclusion_scope=episode_exclusion_scope,
                hierarchical=ablation.hierarchical_episode_retrieval,
                claim_motif=retrieval_motif,
                causal_mechanism_motif=retrieval_mechanism_motif,
                grounded_claims_only=ablation.causal_claim_grounding,
            )
            if ablation.episodic_memory
            else ()
        )
        episode_weight_total = sum(item.score for item in base_episodes)
        revised_candidates: list[CandidateClaim] = []
        for item in candidates:
            support_weight = 0.0
            counter_weight = 0.0
            abstain_weight = 0.0
            if ablation.signed_episodic_memory:
                for retrieved in base_episodes:
                    support, counter, abstain = self._episode_signal_for_candidate(
                        item,
                        retrieved,
                        ablation.causal_claim_grounding,
                    )
                    support_weight += support
                    counter_weight += counter
                    abstain_weight += abstain
                episodic_prior = (
                    (support_weight - counter_weight)
                    / (
                        episodic_prior_strength
                        + support_weight
                        + counter_weight
                    )
                )
            else:
                for retrieved in base_episodes:
                    eligible_claim_ids = (
                        retrieved.episode.grounded_claim_ids
                        if ablation.causal_claim_grounding
                        else frozenset(retrieved.episode.claim_ids)
                    )
                    exact_match = any(
                        (
                            claim.horizon,
                            claim.aspect,
                            claim.label,
                        )
                        == (item.horizon, item.aspect, item.label)
                        for claim_id in eligible_claim_ids
                        if (claim := self.memory.claims.get(claim_id)) is not None
                    )
                    if exact_match:
                        support_weight += retrieved.score
                    else:
                        abstain_weight += retrieved.score
                episodic_prior = (
                    support_weight / episode_weight_total
                    if episode_weight_total > 0
                    else 0.0
                )

            status = item.status
            reason = item.reason
            if (
                ablation.signed_episodic_memory
                and ablation.auditor
                and item.pre_memory_status == "accepted"
                and counter_weight >= episodic_counter_threshold
                and episodic_prior <= episodic_counter_effect_threshold
            ):
                status = "uncertain"
                reason = "matched_historical_counterexamples"
            revised_candidates.append(
                replace(
                    item,
                    episodic_prior=episodic_prior,
                    episodic_support_weight=support_weight,
                    episodic_counter_weight=counter_weight,
                    episodic_abstain_weight=abstain_weight,
                    score=max(
                        0.0,
                        min(
                            1.0,
                            item.causal_score
                            * (1.0 + episodic_weight * episodic_prior),
                        ),
                    ),
                    status=status,
                    reason=reason,
                )
            )
        candidates = revised_candidates
        candidates.sort(key=lambda item: (item.horizon, item.aspect, -item.score, item.label))

        analogues: list[EpisodeAnalogue] = []
        for retrieved in base_episodes:
            eligible_claim_ids = (
                retrieved.episode.grounded_claim_ids
                if ablation.causal_claim_grounding
                else frozenset(retrieved.episode.claim_ids)
            )
            episode_claims = [
                self.memory.claims[claim_id]
                for claim_id in eligible_claim_ids
                if claim_id in self.memory.claims
            ]
            analogues.append(
                EpisodeAnalogue(
                    episode_id=retrieved.episode.id,
                    city=retrieved.episode.city,
                    timestamp=retrieved.episode.timestamp.isoformat(),
                    season=retrieved.episode.season,
                    score=retrieved.score,
                    retrieval_tier=retrieved.context_tier,
                    context_score=retrieved.context_score,
                    state_similarity=retrieved.state_similarity,
                    regime_similarity=retrieved.regime_similarity,
                    claim_motif_similarity=retrieved.claim_motif_similarity,
                    causal_mechanism_similarity=(
                        retrieved.causal_mechanism_similarity
                    ),
                    context_weight=retrieved.context_weight,
                    claim_motif_weight=retrieved.claim_motif_weight,
                    causal_mechanism_weight=retrieved.causal_mechanism_weight,
                    total_claim_count=len(retrieved.episode.claim_ids),
                    grounded_claim_count=len(retrieved.episode.grounded_claim_ids),
                    eligible_claim_count=len(eligible_claim_ids),
                    aspect_coverage=tuple(
                        sorted(
                            f"day{horizon}:{aspect}"
                            for horizon, aspect in retrieved.episode.aspect_coverage
                        )
                    ),
                    claim_motif=tuple(
                        sorted(f"day{claim.horizon}:{claim.aspect}:{claim.label}" for claim in episode_claims)
                    ),
                    causal_mechanism_motif=tuple(
                        sorted(
                            f"day{horizon}:{rule_id}"
                            for horizon, rule_id in retrieved.episode.causal_rule_motifs
                        )
                    ),
                )
            )
        analogues.sort(key=lambda item: (-item.score, item.timestamp, item.episode_id))
        return ReportEvidencePack(
            city=query.city,
            timestamp=query.timestamp.isoformat(),
            region=query.region,
            season=query.season,
            regimes=tuple(sorted(query.regimes)),
            max_horizon=query.horizon,
            mode=(
                "controlled_day_aspect"
                if isinstance(controlled_aspects, Mapping)
                else "controlled_aspect"
                if controlled_aspects is not None
                else "free_report"
            ),
            controlled_day_aspects=(
                tuple(
                    sorted(
                        f"day{horizon}:{aspect}"
                        for horizon, aspects in controlled_aspects.items()
                        for aspect in aspects
                    )
                )
                if isinstance(controlled_aspects, Mapping)
                else tuple(
                    sorted(
                        f"all_days:{aspect}" for aspect in controlled_aspects
                    )
                )
                if controlled_aspects is not None
                else ()
            ),
            ablation=ablation.name,
            expansion_budget=expansion_budget,
            episode_retrieval_mode=(
                "hierarchical"
                if ablation.hierarchical_episode_retrieval
                else "flat_weighted"
            ),
            claim_motif_retrieval=ablation.claim_motif_retrieval,
            causal_mechanism_retrieval=ablation.causal_mechanism_retrieval,
            causal_claim_grounding=ablation.causal_claim_grounding,
            signed_episodic_memory=ablation.signed_episodic_memory,
            episodic_prior_strength=episodic_prior_strength,
            episodic_counter_threshold=episodic_counter_threshold,
            episodic_counter_effect_threshold=(
                episodic_counter_effect_threshold
            ),
            episode_exclusion_days=episode_exclusion_days,
            episode_exclusion_scope=episode_exclusion_scope,
            claims=tuple(candidates),
            episode_analogues=tuple(analogues[:episode_limit]),
            expansion_trace=tuple(expansion_trace),
        )
