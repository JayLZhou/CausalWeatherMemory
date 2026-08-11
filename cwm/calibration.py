from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from typing import Iterable, Mapping

from .adapter import WeatherSynAdapter
from .memory import CausalMemory, RuleMemoryStatistics
from .schema import ObservationSeed, QueryContext
from .sample_identity import ObservationRecordIndex
from .working_graph import DynamicReportGraphBuilder


ClaimKey = tuple[int, str, str]


@dataclass(frozen=True)
class CalibrationExample:
    sample_id: str
    query: QueryContext
    observations: tuple[ObservationSeed, ...]
    gold_claims: frozenset[ClaimKey]
    gold_report_digest: str


@dataclass(frozen=True)
class RuleStatistics:
    rule_id: str
    base_confidence: float
    calibrated_confidence: float
    path_exposures: int
    interventional_exposures: int
    exposures: int
    successes: int
    failures: int
    empirical_precision: float | None
    wilson_lower_bound: float | None
    necessity_rate: float | None
    mean_score_effect: float | None


@dataclass(frozen=True)
class ConditionalVariantSuggestion:
    rule_id: str
    region: str
    season: str
    regimes: tuple[str, ...]
    horizon: int
    exposures: int
    successes: int
    calibrated_confidence: float
    delta_from_global: float


@dataclass(frozen=True)
class LagDecayScore:
    lag_decay: float
    balanced_brier: float
    positive_examples: int
    negative_examples: int


@dataclass(frozen=True)
class CalibrationReport:
    schema_version: str
    dataset_fingerprint: str
    allowed_years: tuple[int, ...]
    examples: int
    prior_strength: float
    minimum_rule_exposures: int
    attribution_method: str
    attribution_effect_threshold: float
    selected_lag_decay: float
    lag_decay_scores: tuple[LagDecayScore, ...]
    rule_statistics: tuple[RuleStatistics, ...]
    conditional_variant_suggestions: tuple[ConditionalVariantSuggestion, ...]

    def to_dict(self) -> dict:
        return asdict(self)


def _posterior(base: float, successes: int, exposures: int, prior_strength: float) -> float:
    alpha = base * prior_strength + successes
    total = prior_strength + exposures
    return alpha / total if total else base


def _wilson(successes: int, exposures: int, z: float = 1.96) -> float | None:
    if exposures == 0:
        return None
    proportion = successes / exposures
    denominator = 1 + z * z / exposures
    center = proportion + z * z / (2 * exposures)
    radius = z * math.sqrt(
        proportion * (1 - proportion) / exposures + z * z / (4 * exposures * exposures)
    )
    return (center - radius) / denominator


def _answer(sample: Mapping) -> str:
    for turn in sample.get("conversations", []):
        if turn.get("from") in {"gpt", "assistant"}:
            return str(turn.get("value", ""))
    return ""


def build_calibration_examples(
    samples: Iterable[Mapping],
    observation_records: Iterable[Mapping],
    adapter: WeatherSynAdapter,
) -> tuple[CalibrationExample, ...]:
    observation_index = ObservationRecordIndex(observation_records)
    examples: list[CalibrationExample] = []
    for sample in samples:
        sample_id = str(sample.get("id"))
        image_paths = sample.get("image", [])
        if isinstance(image_paths, str):
            image_paths = [image_paths]
        if not image_paths:
            raise ValueError(f"calibration sample {sample_id} has no images")
        city, _, timestamp = adapter.parse_image_filename(str(image_paths[0]))
        record = observation_index.resolve(sample_id, city, timestamp)
        if timestamp.year not in adapter.allowed_years:
            raise ValueError(f"calibration sample {sample_id} is outside train years")
        record_time = datetime.fromisoformat(str(record["timestamp"]))
        if str(record["city"]) != city or record_time != timestamp:
            raise ValueError(f"calibration observation metadata mismatch for sample {sample_id}")
        allowed_evidence = {str(path) for path in image_paths}
        allowed_basenames = {str(path).rsplit("/", 1)[-1] for path in image_paths}
        for observation in record["observations"]:
            cited = [str(item) for item in observation.get("evidence_refs", [])]
            if not cited:
                raise ValueError(f"calibration observation has no evidence for sample {sample_id}")
            unavailable = [
                item
                for item in cited
                if item not in allowed_evidence and item.rsplit("/", 1)[-1] not in allowed_basenames
            ]
            if unavailable:
                raise ValueError(
                    f"calibration observation cites unavailable evidence for sample {sample_id}: "
                    f"{unavailable}"
                )
        query = QueryContext(
            city=city,
            timestamp=timestamp,
            season=str(record.get("season", adapter.season_for(timestamp))),
            horizon=int(record.get("max_horizon", 4)),
            region=str(record.get("region", "")),
            regimes=frozenset(record.get("regimes", [])),
        )
        observations = tuple(
            ObservationSeed(
                node_id=str(item["node_id"]),
                confidence=float(item["confidence"]),
                evidence_refs=tuple(item.get("evidence_refs", [])),
                horizon=int(item.get("horizon", 1)),
            )
            for item in record["observations"]
        )
        report = _answer(sample)
        claims = adapter.extract_claims(report, f"calibration:{sample_id}", timestamp)
        examples.append(
            CalibrationExample(
                sample_id=sample_id,
                query=query,
                observations=observations,
                gold_claims=frozenset(
                    (claim.horizon, claim.aspect, claim.label) for claim in claims
                ),
                gold_report_digest=hashlib.sha256(report.encode()).hexdigest(),
            )
        )
    return tuple(examples)


def calibrate_rules(
    memory: CausalMemory,
    examples: Iterable[CalibrationExample],
    prior_strength: float = 20.0,
    minimum_rule_exposures: int = 20,
    minimum_bucket_exposures: int = 10,
    variant_delta: float = 0.15,
    lag_decay_candidates: tuple[float, ...] = (0.70, 0.80, 0.85, 0.90, 1.0),
    attribution_effect_threshold: float = 1e-6,
    attribution_mode: str = "interventional",
) -> CalibrationReport:
    if prior_strength <= 0:
        raise ValueError("prior_strength must be positive")
    if attribution_effect_threshold < 0:
        raise ValueError("attribution_effect_threshold must be non-negative")
    if attribution_mode not in {"interventional", "path"}:
        raise ValueError("attribution_mode must be 'interventional' or 'path'")
    examples = tuple(examples)
    for example in examples:
        if example.query.timestamp.year not in memory.allowed_years:
            raise ValueError("calibration contains an out-of-split example")

    selected_lag_decay, lag_decay_scores = select_lag_decay(
        memory, examples, lag_decay_candidates
    )
    path_counts: dict[str, list[int]] = {rule_id: [0, 0] for rule_id in memory.rules}
    causal_counts: dict[str, list[float]] = {
        rule_id: [0.0, 0.0, 0.0] for rule_id in memory.rules
    }
    bucket_counts: dict[tuple[str, str, str, tuple[str, ...], int], list[int]] = {}
    builder = DynamicReportGraphBuilder(memory)
    fingerprint_parts: list[str] = []

    for example in examples:
        activations = builder.activate(
            example.query, example.observations, lag_decay=selected_lag_decay
        )
        fingerprint_parts.append(
            f"{example.sample_id}|{example.query.timestamp.isoformat()}|{example.gold_report_digest}"
        )
        exposed_claims: dict[
            str, list[tuple[tuple[str, int, int], bool, int]]
        ] = {}
        for (node_id, horizon, polarity), activation in activations.items():
            node = memory.nodes[node_id]
            if node.kind.value != "claim":
                continue
            key = (
                horizon,
                str(node.attributes.get("aspect", "Unknown")),
                str(node.attributes.get("label", node.label)),
            )
            gold_present = key in example.gold_claims
            for rule_id in activation.rule_ids:
                rule = memory.rules[rule_id]
                if polarity == 1 and rule.sign != 1:
                    continue
                if polarity == -1 and rule.sign != -1:
                    continue
                success = gold_present if polarity == 1 else not gold_present
                path_counts[rule_id][0] += 1
                path_counts[rule_id][1] += int(success)
                exposed_claims.setdefault(rule_id, []).append(
                    ((node_id, horizon, polarity), success, horizon)
                )

        # Internal do(remove-rule) attribution: a rule updates persistent memory
        # only when its removal materially reduces the score of a claim activation
        # that used it. This distinguishes path membership from causal necessity
        # inside the current graph and discounts redundant alternative paths.
        for rule_id, affected_claims in sorted(exposed_claims.items()):
            if attribution_mode == "path":
                for _, success, horizon in affected_claims:
                    causal_counts[rule_id][0] += 1
                    causal_counts[rule_id][1] += int(success)
                    bucket_key = (
                        rule_id,
                        example.query.region or example.query.city,
                        example.query.season,
                        tuple(sorted(example.query.regimes)),
                        horizon,
                    )
                    bucket = bucket_counts.setdefault(bucket_key, [0, 0])
                    bucket[0] += 1
                    bucket[1] += int(success)
                continue
            counterfactual = builder.activate(
                example.query,
                example.observations,
                lag_decay=selected_lag_decay,
                disabled_rule_ids=frozenset({rule_id}),
            )
            for activation_key, success, horizon in affected_claims:
                factual_score = activations[activation_key].score
                counterfactual_activation = counterfactual.get(activation_key)
                counterfactual_score = (
                    counterfactual_activation.score if counterfactual_activation else 0.0
                )
                score_effect = max(0.0, factual_score - counterfactual_score)
                if score_effect <= attribution_effect_threshold:
                    continue
                causal_counts[rule_id][0] += 1
                causal_counts[rule_id][1] += int(success)
                causal_counts[rule_id][2] += score_effect
                bucket_key = (
                    rule_id,
                    example.query.region or example.query.city,
                    example.query.season,
                    tuple(sorted(example.query.regimes)),
                    horizon,
                )
                bucket = bucket_counts.setdefault(bucket_key, [0, 0])
                bucket[0] += 1
                bucket[1] += int(success)

    statistics: list[RuleStatistics] = []
    global_confidence: dict[str, float] = {}
    for rule_id, rule in sorted(memory.rules.items()):
        path_exposures, _ = path_counts[rule_id]
        exposures = int(causal_counts[rule_id][0])
        successes = int(causal_counts[rule_id][1])
        effect_sum = causal_counts[rule_id][2]
        calibrated = (
            _posterior(rule.confidence, successes, exposures, prior_strength)
            if exposures >= minimum_rule_exposures
            else rule.confidence
        )
        global_confidence[rule_id] = calibrated
        statistics.append(
            RuleStatistics(
                rule_id=rule_id,
                base_confidence=rule.confidence,
                calibrated_confidence=calibrated,
                path_exposures=path_exposures,
                interventional_exposures=(
                    exposures if attribution_mode == "interventional" else 0
                ),
                exposures=exposures,
                successes=successes,
                failures=exposures - successes,
                empirical_precision=successes / exposures if exposures else None,
                wilson_lower_bound=_wilson(successes, exposures),
                necessity_rate=(
                    exposures / path_exposures
                    if attribution_mode == "interventional" and path_exposures
                    else None
                ),
                mean_score_effect=(
                    effect_sum / exposures
                    if attribution_mode == "interventional" and exposures
                    else None
                ),
            )
        )

    suggestions: list[ConditionalVariantSuggestion] = []
    for (rule_id, region, season, regimes, horizon), (exposures, successes) in sorted(
        bucket_counts.items()
    ):
        if exposures < minimum_bucket_exposures:
            continue
        base = memory.rules[rule_id].confidence
        confidence = _posterior(base, successes, exposures, prior_strength)
        delta = confidence - global_confidence[rule_id]
        if abs(delta) < variant_delta:
            continue
        suggestions.append(
            ConditionalVariantSuggestion(
                rule_id=rule_id,
                region=region,
                season=season,
                regimes=regimes,
                horizon=horizon,
                exposures=exposures,
                successes=successes,
                calibrated_confidence=confidence,
                delta_from_global=delta,
            )
        )

    fingerprint = hashlib.sha256("\n".join(sorted(fingerprint_parts)).encode()).hexdigest()
    return CalibrationReport(
        schema_version="1.0",
        dataset_fingerprint=fingerprint,
        allowed_years=tuple(sorted(memory.allowed_years)),
        examples=len(examples),
        prior_strength=prior_strength,
        minimum_rule_exposures=minimum_rule_exposures,
        attribution_method=(
            "do_remove_rule_score_drop"
            if attribution_mode == "interventional"
            else "selected_path_membership"
        ),
        attribution_effect_threshold=attribution_effect_threshold,
        selected_lag_decay=selected_lag_decay,
        lag_decay_scores=lag_decay_scores,
        rule_statistics=tuple(statistics),
        conditional_variant_suggestions=tuple(suggestions),
    )


def export_calibrated_bundle(memory: CausalMemory, report: CalibrationReport) -> dict:
    statistics_by_rule = {item.rule_id: item for item in report.rule_statistics}
    calibrated = {
        rule_id: item.calibrated_confidence
        for rule_id, item in statistics_by_rule.items()
    }

    def conditions_dict(conditions) -> dict:
        return {
            "regions": sorted(conditions.regions),
            "seasons": sorted(conditions.seasons),
            "regimes": sorted(conditions.regimes),
            "min_horizon": conditions.min_horizon,
            "max_horizon": conditions.max_horizon,
        }

    return {
        "schema_version": "1.0",
        "status": "train-only calibrated physics-informed hypotheses",
        "hierarchy": {
            "layers": [["observation"], ["diagnostic", "phenomenon"], ["claim"]],
            "claim_terminal": True,
            "directed_acyclic": True,
        },
        "calibration": {
            "dataset_fingerprint": report.dataset_fingerprint,
            "allowed_years": list(report.allowed_years),
            "examples": report.examples,
            "prior_strength": report.prior_strength,
            "minimum_rule_exposures": report.minimum_rule_exposures,
            "attribution_method": report.attribution_method,
            "attribution_effect_threshold": report.attribution_effect_threshold,
            "selected_lag_decay": report.selected_lag_decay,
        },
        "inference_defaults": {"lag_decay": report.selected_lag_decay},
        "nodes": [
            {
                "id": node.id,
                "kind": node.kind.value,
                "label": node.label,
                "attributes": dict(node.attributes),
            }
            for node in sorted(memory.nodes.values(), key=lambda item: item.id)
        ],
        "rules": [
            {
                "id": rule.id,
                "premises": list(rule.premises),
                "target": rule.target,
                "relation": rule.relation,
                "sign": rule.sign,
                "confidence": calibrated[rule.id],
                "memory_statistics": {
                    "path_exposures": statistics_by_rule[rule.id].path_exposures,
                    "interventional_exposures": statistics_by_rule[
                        rule.id
                    ].interventional_exposures,
                    "necessity_rate": statistics_by_rule[rule.id].necessity_rate,
                    "mean_score_effect": statistics_by_rule[
                        rule.id
                    ].mean_score_effect,
                    "empirical_precision": statistics_by_rule[
                        rule.id
                    ].empirical_precision,
                },
                "conditions": conditions_dict(rule.conditions),
                "lag_days": list(rule.lag_days),
                "provenance": list(rule.provenance)
                + [f"calibration:{report.dataset_fingerprint[:16]}"],
            }
            for rule in sorted(memory.rules.values(), key=lambda item: item.id)
        ],
    }


def apply_calibration(memory: CausalMemory, report: CalibrationReport) -> None:
    """Apply a verified report in place while retaining graph/episode indexes."""

    if tuple(sorted(memory.allowed_years)) != report.allowed_years:
        raise ValueError("calibration split does not match memory split")
    for item in report.rule_statistics:
        if item.rule_id not in memory.rules:
            raise KeyError(f"calibration references unknown rule: {item.rule_id}")
        memory.rules[item.rule_id] = replace(
            memory.rules[item.rule_id], confidence=item.calibrated_confidence
        )
        memory.set_rule_memory(
            item.rule_id,
            RuleMemoryStatistics(
                path_exposures=item.path_exposures,
                interventional_exposures=item.interventional_exposures,
                necessity_rate=item.necessity_rate,
                mean_score_effect=item.mean_score_effect,
                empirical_precision=item.empirical_precision,
            ),
        )
    memory.inference_defaults["lag_decay"] = report.selected_lag_decay


def select_lag_decay(
    memory: CausalMemory,
    examples: tuple[CalibrationExample, ...],
    candidates: tuple[float, ...],
) -> tuple[float, tuple[LagDecayScore, ...]]:
    if not candidates:
        raise ValueError("at least one lag_decay candidate is required")
    if any(not 0 < value <= 1 for value in candidates):
        raise ValueError("lag_decay candidates must be in (0, 1]")
    builder = DynamicReportGraphBuilder(memory)
    results: list[LagDecayScore] = []
    claim_nodes = [node for node in memory.nodes.values() if node.kind.value == "claim"]
    for lag_decay in sorted(set(candidates)):
        positive_errors: list[float] = []
        negative_errors: list[float] = []
        for example in examples:
            activations = builder.activate(
                example.query,
                example.observations,
                lag_decay=lag_decay,
            )
            for node in claim_nodes:
                aspect = str(node.attributes.get("aspect", "Unknown"))
                label = str(node.attributes.get("label", node.label))
                for horizon in range(1, example.query.horizon + 1):
                    activation = activations.get((node.id, horizon, 1))
                    prediction = activation.score if activation else 0.0
                    target = float((horizon, aspect, label) in example.gold_claims)
                    error = (prediction - target) ** 2
                    (positive_errors if target else negative_errors).append(error)
        positive_mean = (
            sum(positive_errors) / len(positive_errors) if positive_errors else None
        )
        negative_mean = (
            sum(negative_errors) / len(negative_errors) if negative_errors else None
        )
        means = [value for value in (positive_mean, negative_mean) if value is not None]
        balanced = sum(means) / len(means) if means else 0.0
        results.append(
            LagDecayScore(
                lag_decay=lag_decay,
                balanced_brier=balanced,
                positive_examples=len(positive_errors),
                negative_examples=len(negative_errors),
            )
        )
    selected = min(results, key=lambda item: (item.balanced_brier, item.lag_decay))
    return selected.lag_decay, tuple(results)
