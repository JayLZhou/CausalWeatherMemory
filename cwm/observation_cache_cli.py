from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Mapping

from .adapter import WeatherSynAdapter
from .location_metadata import load_location_metadata, resolve_location_metadata
from .observation_encoder import build_observation_prompt, parse_observation_response
from .qwen_vl_backend import OfficialQwenVLBackend
from .rule_loader import load_rule_bundle
from .run_state import completed_keys, select_shard
from .sample_identity import canonical_sample_key
from .weathersyn_bridge import load_json_records


def _observation_result_key(row: Mapping) -> str:
    if row.get("sample_key") is not None:
        return str(row["sample_key"])
    try:
        return canonical_sample_key(
            row["sample_id"],
            str(row["city"]),
            datetime.fromisoformat(str(row["timestamp"])),
        )
    except (KeyError, ValueError) as exc:
        raise ValueError(
            "completed observation row lacks a usable sample identity"
        ) from exc


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate strict WeatherSyn observation cache")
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
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=500)
    parser.add_argument("--max-horizon", type=int, default=4)
    parser.add_argument("--region", default="")
    parser.add_argument("--regime", action="append", default=[])
    parser.add_argument("--location-metadata", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    memory = load_rule_bundle(args.rules)
    metadata = load_location_metadata(args.location_metadata)
    samples = load_json_records(args.questions)
    samples = list(select_shard(samples, args.num_shards, args.shard_index))
    if args.limit is not None:
        samples = samples[: args.limit]
    completed = (
        completed_keys(args.output_jsonl, _observation_result_key)
        if args.resume
        else frozenset()
    )
    pending: list[dict] = []
    for sample in samples:
        image_names = sample.get("image", [])
        if isinstance(image_names, str):
            image_names = [image_names]
        if not image_names:
            raise ValueError(f"sample {sample.get('id')} has no images")
        city, _, initialization = WeatherSynAdapter.parse_image_filename(
            image_names[0]
        )
        key = canonical_sample_key(sample.get("id"), city, initialization)
        if key not in completed:
            pending.append(sample)
    if not pending:
        return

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
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_mode = "a" if args.resume and args.output_jsonl.exists() else "w"
    with args.output_jsonl.open(output_mode, encoding="utf-8") as output:
        for sample in pending:
            image_names = sample.get("image", [])
            if isinstance(image_names, str):
                image_names = [image_names]
            if not image_names:
                raise ValueError(f"sample {sample.get('id')} has no images")
            image_paths = [str(args.image_root / name) for name in image_names]
            city, _, initialization = WeatherSynAdapter.parse_image_filename(image_names[0])
            region, regimes = resolve_location_metadata(
                city, metadata, args.region, tuple(args.regime)
            )
            prompt = build_observation_prompt(memory, image_paths, args.max_horizon)
            raw = backend.generate(prompt, image_paths, stage="observation")
            observations = parse_observation_response(raw, memory, image_paths)
            row = {
                "sample_id": str(sample.get("id")),
                "sample_key": canonical_sample_key(sample.get("id"), city, initialization),
                "city": city,
                "timestamp": initialization.isoformat(),
                "region": region,
                "season": WeatherSynAdapter.season_for(initialization),
                "regimes": sorted(regimes),
                "max_horizon": args.max_horizon,
                "observations": [asdict(item) for item in observations],
                "raw_response_sha256": hashlib.sha256(raw.encode()).hexdigest(),
            }
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()


if __name__ == "__main__":
    main()
