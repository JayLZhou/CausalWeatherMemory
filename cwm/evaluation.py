from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, Mapping, Sequence

from .adapter import WeatherSynAdapter


ClaimKey = tuple[int, str, str]


@dataclass(frozen=True)
class ReportPair:
    gold: str
    prediction: str
    base_time: datetime
    approved_claims: frozenset[ClaimKey] | None = None
    provenance_claims: frozenset[ClaimKey] | None = None
    gold_claims: frozenset[ClaimKey] | None = None


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def extract_claim_keys(
    report: str,
    adapter: WeatherSynAdapter,
    base_time: datetime,
) -> frozenset[ClaimKey]:
    claims = adapter.extract_claims(report, "eval", base_time)
    return frozenset((claim.horizon, claim.aspect, claim.label) for claim in claims)


def approved_claims_from_pack(pack: Mapping) -> tuple[frozenset[ClaimKey], frozenset[ClaimKey]]:
    approved: set[ClaimKey] = set()
    with_provenance: set[ClaimKey] = set()
    for claim in pack.get("claims", []):
        if claim.get("status") != "accepted":
            continue
        key = (int(claim["horizon"]), str(claim["aspect"]), str(claim["label"]))
        approved.add(key)
        if claim.get("provenance") and claim.get("evidence_refs"):
            with_provenance.add(key)
    return frozenset(approved), frozenset(with_provenance)


def evaluate_reports(
    pairs: Sequence[ReportPair],
    adapter: WeatherSynAdapter,
    rare_labels: frozenset[tuple[str, str]] = frozenset(),
) -> dict:
    micro_tp = micro_fp = micro_fn = 0
    aspect_tp = aspect_fp = aspect_fn = 0
    class_counts: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0, 0])
    horizon_counts: dict[int, list[int]] = defaultdict(lambda: [0, 0, 0])
    unsupported = supported_predictions = approved_total = provenance_supported = 0
    contradiction_pairs = 0
    prediction_day_count = 0
    exclusive_aspects = {
        "Pressure_System",
        "Temperature",
        "wind",
        "Wind_Flow_System",
        "Frontal_System",
        "Synoptic_Feature",
        "Humidity",
    }

    for pair in pairs:
        gold = (
            pair.gold_claims
            if pair.gold_claims is not None
            else extract_claim_keys(pair.gold, adapter, pair.base_time)
        )
        prediction = extract_claim_keys(pair.prediction, adapter, pair.base_time)
        tp_set = gold.intersection(prediction)
        fp_set = prediction.difference(gold)
        fn_set = gold.difference(prediction)
        micro_tp += len(tp_set)
        micro_fp += len(fp_set)
        micro_fn += len(fn_set)

        for key in tp_set:
            class_counts[(key[1], key[2])][0] += 1
            horizon_counts[key[0]][0] += 1
        for key in fp_set:
            class_counts[(key[1], key[2])][1] += 1
            horizon_counts[key[0]][1] += 1
        for key in fn_set:
            class_counts[(key[1], key[2])][2] += 1
            horizon_counts[key[0]][2] += 1

        gold_aspects = {(horizon, aspect) for horizon, aspect, _ in gold}
        predicted_aspects = {(horizon, aspect) for horizon, aspect, _ in prediction}
        aspect_tp += len(gold_aspects.intersection(predicted_aspects))
        aspect_fp += len(predicted_aspects.difference(gold_aspects))
        aspect_fn += len(gold_aspects.difference(predicted_aspects))

        grouped: dict[tuple[int, str], set[str]] = defaultdict(set)
        for horizon, aspect, label in prediction:
            grouped[(horizon, aspect)].add(label)
        prediction_day_count += len({horizon for horizon, _, _ in prediction})
        contradiction_pairs += sum(
            len(labels) * (len(labels) - 1) // 2
            for (_, aspect), labels in grouped.items()
            if aspect in exclusive_aspects and len(labels) > 1
        )

        if pair.approved_claims is not None:
            approved_total += len(pair.approved_claims)
            current_supported = prediction.intersection(pair.approved_claims)
            supported_predictions += len(current_supported)
            unsupported += len(prediction.difference(pair.approved_claims))
            if pair.provenance_claims is not None:
                provenance_supported += len(prediction.intersection(pair.provenance_claims))

    per_class = {
        f"{aspect}/{label}": _prf(*counts)
        for (aspect, label), counts in sorted(class_counts.items())
    }
    macro_f1 = _safe_div(sum(item["f1"] for item in per_class.values()), len(per_class))
    rare_values = [
        per_class[f"{aspect}/{label}"]["f1"]
        for aspect, label in rare_labels
        if f"{aspect}/{label}" in per_class
    ]
    grounding_available = any(pair.approved_claims is not None for pair in pairs)
    grounding = None
    if grounding_available:
        grounding = {
            "evidence_claim_precision": _safe_div(supported_predictions, supported_predictions + unsupported),
            "evidence_claim_recall": _safe_div(supported_predictions, approved_total),
            "unsupported_claim_rate": _safe_div(unsupported, supported_predictions + unsupported),
            "provenance_accuracy": _safe_div(provenance_supported, supported_predictions + unsupported),
        }

    return {
        "samples": len(pairs),
        "claim_micro": _prf(micro_tp, micro_fp, micro_fn),
        "claim_macro_f1": macro_f1,
        "rare_claim_macro_f1": _safe_div(sum(rare_values), len(rare_values)) if rare_values else None,
        "aspect_selection": _prf(aspect_tp, aspect_fp, aspect_fn),
        "per_horizon": {
            str(horizon): _prf(*counts) for horizon, counts in sorted(horizon_counts.items())
        },
        "per_claim_class": per_class,
        "temporal_contradiction_pairs_per_predicted_day": _safe_div(
            contradiction_pairs, prediction_day_count
        ),
        "grounding": grounding,
    }
