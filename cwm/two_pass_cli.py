from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Mapping

from .adapter import WeatherSynAdapter
from .ablation import load_ablation
from .location_metadata import load_location_metadata, resolve_location_metadata
from .qwen_vl_backend import OfficialQwenVLBackend
from .run_state import completed_keys, select_shard
from .sample_identity import ObservationRecordIndex, canonical_sample_key
from .schema import ObservationSeed
from .two_pass import TwoPassWeatherPipeline
from .weathersyn_bridge import build_memory, load_json_records


def _question_and_gold(sample: dict) -> tuple[str, str]:
    question = gold = ""
    for turn in sample.get("conversations", []):
        if turn.get("from") in {"human", "user"}:
            question = str(turn.get("value", ""))
        elif turn.get("from") in {"gpt", "assistant"}:
            gold = str(turn.get("value", ""))
    return question, gold


def _result_key(row: Mapping) -> str:
    if row.get("sample_key") is not None:
        return str(row["sample_key"])
    images = row.get("image_name", row.get("image", []))
    if isinstance(images, str):
        images = [images]
    if not images:
        raise ValueError("completed result row lacks sample_key and image identity")
    city, _, timestamp = WeatherSynAdapter.parse_image_filename(str(images[0]))
    return canonical_sample_key(row.get("id"), city, timestamp)


def _official_controlled_aspects(
    sample: dict,
    adapter: WeatherSynAdapter,
    initialization,
) -> dict[int, frozenset[str]]:
    _, coverage = adapter.extract_daily_forecast_annotations(
        sample, "controlled-aspect-only", initialization
    )
    return {
        horizon: frozenset(
            aspect for day, aspect in coverage if day == horizon
        )
        for horizon in range(1, 5)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run two-pass Qwen-VL CausalWeatherMemory")
    parser.add_argument("questions", type=Path)
    parser.add_argument("image_root", type=Path)
    parser.add_argument("rules", type=Path)
    parser.add_argument("output_jsonl", type=Path)
    parser.add_argument("--weathersyn-qwen-root", type=Path, required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-base")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--load-4bit", action="store_true")
    parser.add_argument("--load-8bit", action="store_true")
    parser.add_argument("--disable-flash-attention", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-new-tokens", type=int, default=700)
    parser.add_argument("--max-report-attempts", type=int, default=3)
    parser.add_argument("--region", default="")
    parser.add_argument("--regime", action="append", default=[])
    parser.add_argument("--location-metadata", type=Path)
    parser.add_argument("--controlled-aspect", action="append", default=None)
    parser.add_argument(
        "--task-mode",
        choices=("official_controlled", "free_report"),
        default="official_controlled",
    )
    parser.add_argument("--observation-cache", type=Path)
    parser.add_argument("--history-json", type=Path, action="append", default=[])
    parser.add_argument("--history-observations", type=Path, action="append", default=[])
    parser.add_argument("--keywords", type=Path, required=True)
    parser.add_argument("--ablation-config", type=Path)
    parser.add_argument("--ablation", default="full")
    parser.add_argument("--episode-exclusion-days", type=int, default=0)
    parser.add_argument("--expansion-budget", type=int, default=128)
    parser.add_argument(
        "--episode-exclusion-scope", choices=("same_city", "global"), default="same_city"
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    claim_adapter = WeatherSynAdapter.from_keyword_file(args.keywords)
    samples = load_json_records(args.questions)
    samples = list(select_shard(samples, args.num_shards, args.shard_index))
    if args.limit is not None:
        samples = samples[: args.limit]
    completed = (
        completed_keys(args.output_jsonl, _result_key)
        if args.resume
        else frozenset()
    )
    pending: list[dict] = []
    for sample in samples:
        images = sample.get("image", [])
        if isinstance(images, str):
            images = [images]
        if not images:
            raise ValueError(f"sample {sample.get('id')} has no images")
        city, _, timestamp = WeatherSynAdapter.parse_image_filename(str(images[0]))
        key = canonical_sample_key(sample.get("id"), city, timestamp)
        if key not in completed:
            pending.append(sample)
    if not pending:
        return

    memory = build_memory(
        args.rules,
        args.history_json,
        args.keywords,
        args.history_observations,
    )
    ablation = load_ablation(args.ablation_config, args.ablation)
    backend = OfficialQwenVLBackend(
        args.weathersyn_qwen_root,
        model_path=args.model_path,
        model_base=args.model_base,
        device=args.device,
        load_4bit=args.load_4bit,
        load_8bit=args.load_8bit,
        use_flash_attention=not args.disable_flash_attention,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
    )
    pipeline = TwoPassWeatherPipeline(
        memory,
        backend,
        ablation=ablation,
        episode_exclusion_days=args.episode_exclusion_days,
        episode_exclusion_scope=args.episode_exclusion_scope,
        expansion_budget=args.expansion_budget,
    )
    metadata = load_location_metadata(args.location_metadata)
    observation_index = (
        ObservationRecordIndex(load_json_records(args.observation_cache))
        if args.observation_cache
        else None
    )

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_mode = "a" if args.resume and args.output_jsonl.exists() else "w"
    with args.output_jsonl.open(output_mode, encoding="utf-8") as output:
        for sample in pending:
            image_names = sample.get("image", [])
            if isinstance(image_names, str):
                image_names = [image_names]
            image_paths = [str(args.image_root / name) for name in image_names]
            city, _, initialization = WeatherSynAdapter.parse_image_filename(image_names[0])
            season = WeatherSynAdapter.season_for(initialization)
            region, regimes = resolve_location_metadata(
                city, metadata, args.region, tuple(args.regime)
            )
            cached_observations = None
            if observation_index is not None:
                record = observation_index.resolve(
                    sample.get("id"), city, initialization
                )
                cached_region = str(record.get("region", ""))
                cached_regimes = frozenset(
                    str(item) for item in record.get("regimes", [])
                )
                if region and cached_region and region != cached_region:
                    raise ValueError("cached observation region mismatch")
                if regimes and cached_regimes and regimes != cached_regimes:
                    raise ValueError("cached observation regimes mismatch")
                region = cached_region or region
                regimes = cached_regimes or regimes
                cached_observations = tuple(
                    ObservationSeed(
                        node_id=str(item["node_id"]),
                        confidence=float(item["confidence"]),
                        evidence_refs=tuple(item.get("evidence_refs", [])),
                        horizon=int(item.get("horizon", 1)),
                    )
                    for item in record["observations"]
                )
            question, gold = _question_and_gold(sample)
            sample_controlled = sample.get("controlled_aspects")
            if sample_controlled is None and args.controlled_aspect is not None:
                sample_controlled = set(args.controlled_aspect)
            if (
                sample_controlled is None
                and args.task_mode == "official_controlled"
                and sample.get("daily_forecast") is not None
            ):
                sample_controlled = _official_controlled_aspects(
                    sample, claim_adapter, initialization
                )
            result = pipeline.run(
                image_paths=image_paths,
                city=city,
                initialization=initialization,
                season=season,
                original_question=question,
                region=region,
                regimes=regimes,
                controlled_aspects=sample_controlled,
                max_report_attempts=args.max_report_attempts,
                claim_adapter=claim_adapter,
                cached_observations=cached_observations,
            )
            sample_key = canonical_sample_key(
                sample.get("id"), city, initialization
            )
            row = {
                "id": sample.get("id"),
                "sample_key": sample_key,
                "image_name": image_names,
                "Q": question,
                "A": gold,
                "P": result.report,
                "daily_forecast": sample.get("daily_forecast", []),
                "gold_report_sha256": hashlib.sha256(gold.encode()).hexdigest(),
                "causal_artifact": result.to_dict(),
            }
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()


if __name__ == "__main__":
    main()
