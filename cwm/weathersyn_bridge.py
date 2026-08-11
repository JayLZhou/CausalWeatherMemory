from __future__ import annotations

import argparse
import copy
import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Iterable, Mapping

from .adapter import AdaptedSample, WeatherSynAdapter
from .ablation import load_ablation
from .composer import build_report_prompt
from .memory import CausalMemory
from .rule_loader import load_rule_bundle
from .schema import EpisodeClaimTrace, ObservationSeed, QueryContext
from .working_graph import AblationConfig, DynamicReportGraphBuilder
from .sample_identity import ObservationRecordIndex


def load_json_records(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in handle if line.strip()]
        payload = json.load(handle)
    return payload if isinstance(payload, list) else [payload]


def build_memory(
    rules: Path,
    history_paths: Iterable[Path] = (),
    keywords: Path | None = None,
    history_observation_paths: Iterable[Path] = (),
) -> CausalMemory:
    memory = load_rule_bundle(rules)
    history_paths = tuple(history_paths)
    history_observation_paths = tuple(history_observation_paths)
    observation_index = (
        ObservationRecordIndex(
            record
            for observation_path in history_observation_paths
            for record in load_json_records(observation_path)
        )
        if history_observation_paths
        else None
    )
    if history_paths:
        if keywords is None:
            raise ValueError("keywords are required when loading historical episodes")
        adapter = WeatherSynAdapter.from_keyword_file(keywords)
        for history_path in history_paths:
            for sample in load_json_records(history_path):
                enriched = copy.deepcopy(sample)
                history_query: QueryContext | None = None
                history_seeds: tuple[ObservationSeed, ...] = ()
                if observation_index is not None:
                    images = enriched.get("image", [])
                    if isinstance(images, str):
                        images = [images]
                    if not images:
                        raise ValueError(f"historical sample {enriched.get('id')} has no images")
                    city, _, timestamp = WeatherSynAdapter.parse_image_filename(str(images[0]))
                    record = observation_index.resolve(enriched.get("id"), city, timestamp)
                    history_query, history_seeds = _record_query(record)
                    if history_query.city != city or history_query.timestamp != timestamp:
                        raise ValueError("historical observation metadata mismatch")
                    enriched["causal_observations"] = [
                        {"node_id": seed.node_id} for seed in history_seeds
                    ]
                    enriched["region"] = history_query.region
                    enriched["regimes"] = sorted(history_query.regimes)
                adapted = adapter.adapt(enriched)
                if history_query is not None:
                    adapted = _consolidate_episode_causal_motifs(
                        memory, adapted, history_query, history_seeds
                    )
                memory.add_adapted_sample(adapted)
        memory.assert_leak_free()
    return memory


def _consolidate_episode_causal_motifs(
    memory: CausalMemory,
    adapted: AdaptedSample,
    query: QueryContext,
    seeds: tuple[ObservationSeed, ...],
) -> AdaptedSample:
    """Persist train-only rule paths that support an expert-labelled episode claim."""

    pack = DynamicReportGraphBuilder(memory).build(
        query,
        seeds,
        ablation=AblationConfig(name="episode_consolidation", episodic_memory=False),
    )
    accepted = {
        (candidate.horizon, candidate.aspect, candidate.label): candidate
        for candidate in pack.claims
        if candidate.status == "accepted"
    }
    traces = tuple(
        EpisodeClaimTrace(
            claim_id=claim.id,
            horizon=claim.horizon,
            aspect=claim.aspect,
            label=claim.label,
            rule_motifs=candidate.rule_motifs,
            seed_motifs=candidate.seed_motifs,
        )
        for claim in adapted.claims
        if (
            candidate := accepted.get((claim.horizon, claim.aspect, claim.label))
        )
        is not None
    )
    return replace(
        adapted,
        episode=replace(adapted.episode, causal_claim_traces=traces),
    )


def _record_query(record: Mapping) -> tuple[QueryContext, tuple[ObservationSeed, ...]]:
    query = QueryContext(
        city=str(record["city"]),
        timestamp=datetime.fromisoformat(str(record["timestamp"])),
        season=str(record["season"]),
        horizon=int(record.get("max_horizon", 4)),
        region=str(record.get("region", "")),
        regimes=frozenset(record.get("regimes", [])),
    )
    seeds = tuple(
        ObservationSeed(
            node_id=str(item["node_id"]),
            confidence=float(item["confidence"]),
            evidence_refs=tuple(item.get("evidence_refs", [])),
            horizon=int(item.get("horizon", 1)),
        )
        for item in record["observations"]
    )
    return query, seeds


def augment_samples(
    samples: Iterable[Mapping],
    observation_records: Iterable[Mapping],
    memory: CausalMemory,
    ablation: AblationConfig = AblationConfig(),
    episode_exclusion_days: int = 0,
    episode_exclusion_scope: str = "same_city",
    expansion_budget: int = 128,
) -> tuple[list[dict], list[dict]]:
    """Inject causal packs into WeatherSyn user turns without exposing gold reports."""

    observation_index = ObservationRecordIndex(observation_records)
    builder = DynamicReportGraphBuilder(memory)
    augmented: list[dict] = []
    packs: list[dict] = []

    for sample in samples:
        sample_id = str(sample.get("id"))
        sample_images = sample.get("image", [])
        if isinstance(sample_images, str):
            sample_images = [sample_images]
        if not sample_images:
            raise ValueError(f"WeatherSyn sample {sample_id} has no image paths")
        sample_city, _, sample_time = WeatherSynAdapter.parse_image_filename(str(sample_images[0]))
        record = observation_index.resolve(sample_id, sample_city, sample_time)
        query, seeds = _record_query(record)
        if sample_city != query.city or sample_time != query.timestamp:
            raise ValueError(
                f"observation metadata does not match WeatherSyn sample {sample_id}: "
                f"sample=({sample_city}, {sample_time.isoformat()}), "
                f"observations=({query.city}, {query.timestamp.isoformat()})"
            )
        controlled = record.get("controlled_aspects")
        pack = builder.build(
            query,
            seeds,
            controlled_aspects=set(controlled) if controlled is not None else None,
            ablation=ablation,
            episode_exclusion_days=episode_exclusion_days,
            episode_exclusion_scope=episode_exclusion_scope,
            expansion_budget=expansion_budget,
        )
        memory_prompt = build_report_prompt(pack)

        updated = copy.deepcopy(dict(sample))
        conversations = updated.get("conversations", [])
        user_turn = next(
            (turn for turn in conversations if turn.get("from") in {"human", "user"}),
            None,
        )
        if user_turn is None:
            raise ValueError(f"WeatherSyn sample {sample_id} has no user turn")
        original_question = str(user_turn.get("value", ""))
        user_turn["value"] = (
            original_question
            + "\n\n<CAUSAL_MEMORY>\n"
            + memory_prompt
            + "\n</CAUSAL_MEMORY>"
        )

        gold_report = ""
        for turn in conversations:
            if turn.get("from") in {"gpt", "assistant"}:
                gold_report = str(turn.get("value", ""))
                break
        if gold_report and gold_report in user_turn["value"]:
            raise AssertionError("gold WeatherSyn report leaked into the augmented user prompt")

        augmented.append(updated)
        packs.append({"sample_id": sample_id, **pack.to_dict()})
    return augmented, packs


def main() -> None:
    parser = argparse.ArgumentParser(description="Inject CausalWeatherMemory into WeatherSyn JSON")
    parser.add_argument("questions", type=Path)
    parser.add_argument("observations", type=Path)
    parser.add_argument("rules", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("packs_output", type=Path)
    parser.add_argument("--history-json", type=Path, action="append", default=[])
    parser.add_argument("--history-observations", type=Path, action="append", default=[])
    parser.add_argument("--keywords", type=Path)
    parser.add_argument("--ablation-config", type=Path)
    parser.add_argument("--ablation", default="full")
    parser.add_argument("--episode-exclusion-days", type=int, default=0)
    parser.add_argument("--expansion-budget", type=int, default=128)
    parser.add_argument(
        "--episode-exclusion-scope", choices=("same_city", "global"), default="same_city"
    )
    args = parser.parse_args()

    memory = build_memory(
        args.rules,
        args.history_json,
        args.keywords,
        args.history_observations,
    )
    ablation = load_ablation(args.ablation_config, args.ablation)
    augmented, packs = augment_samples(
        load_json_records(args.questions),
        load_json_records(args.observations),
        memory,
        ablation=ablation,
        episode_exclusion_days=args.episode_exclusion_days,
        episode_exclusion_scope=args.episode_exclusion_scope,
        expansion_budget=args.expansion_budget,
    )
    args.output.write_text(json.dumps(augmented, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.packs_output.write_text(json.dumps(packs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
