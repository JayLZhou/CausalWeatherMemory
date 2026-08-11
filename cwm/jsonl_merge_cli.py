from __future__ import annotations

import argparse
import json
from pathlib import Path

from .adapter import WeatherSynAdapter
from .run_state import merge_jsonl_records
from .sample_identity import canonical_sample_key
from .weathersyn_bridge import load_json_records


def _reference_keys(path: Path) -> tuple[str, ...]:
    keys: list[str] = []
    for sample in load_json_records(path):
        images = sample.get("image", [])
        if isinstance(images, str):
            images = [images]
        if not images:
            raise ValueError(f"reference sample {sample.get('id')} has no images")
        city, _, timestamp = WeatherSynAdapter.parse_image_filename(str(images[0]))
        keys.append(canonical_sample_key(sample.get("id"), city, timestamp))
    return tuple(keys)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Atomically merge collision-safe CWM JSONL shards"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--reference-questions", type=Path)
    parser.add_argument("--expected-count", type=int)
    args = parser.parse_args()
    reference = (
        _reference_keys(args.reference_questions)
        if args.reference_questions
        else None
    )
    summary = merge_jsonl_records(
        args.inputs,
        args.output,
        reference_keys=reference,
        expected_count=args.expected_count,
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
