from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Mapping, Sequence

from .adapter import WeatherSynAdapter
from .eval_cli import load_records
from .generation_audit import audit_generated_claims_from_mapping


def validate_pack_alignment(
    images: Sequence[str], pack: Mapping, adapter: WeatherSynAdapter, row_index: int
) -> datetime:
    parsed = [adapter.parse_image_filename(image) for image in images]
    cities = {item[0] for item in parsed}
    timestamps = {item[2] for item in parsed}
    if len(cities) != 1 or len(timestamps) != 1:
        raise ValueError(
            f"result row {row_index} mixes cities or initialization timestamps"
        )
    city = parsed[0][0]
    initialization = parsed[0][2]
    pack_city = str(pack.get("city", ""))
    pack_timestamp = str(pack.get("timestamp", ""))
    if not pack_city or not pack_timestamp:
        raise ValueError(f"evidence pack row {row_index} lacks city/timestamp identity")
    try:
        expected_initialization = datetime.fromisoformat(pack_timestamp)
    except ValueError as exc:
        raise ValueError(
            f"evidence pack row {row_index} has invalid timestamp {pack_timestamp!r}"
        ) from exc
    if city != pack_city or initialization != expected_initialization:
        raise ValueError(
            "result/evidence-pack identity mismatch at row "
            f"{row_index}: result=({city}, {initialization.isoformat()}), "
            f"pack=({pack_city}, {expected_initialization.isoformat()})"
        )
    return initialization


def main() -> None:
    parser = argparse.ArgumentParser(description="Post-audit WeatherSyn generated claims")
    parser.add_argument("results", type=Path)
    parser.add_argument("packs", type=Path)
    parser.add_argument("keywords", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    adapter = WeatherSynAdapter.from_keyword_file(args.keywords)
    results = load_records(args.results)
    packs = load_records(args.packs)
    if len(results) != len(packs):
        raise ValueError("result rows and evidence packs must align one-to-one")
    rows: list[dict] = []
    failed = 0
    for index, (result, pack) in enumerate(zip(results, packs)):
        images = result.get("image_name", result.get("image", []))
        if isinstance(images, str):
            images = [images]
        if not images:
            raise ValueError(f"result row {index} has no image path")
        initialization = validate_pack_alignment(images, pack, adapter, index)
        prediction = str(result.get("P", result.get("prediction", "")))
        audit = audit_generated_claims_from_mapping(
            prediction, pack, adapter, initialization
        )
        failed += int(not audit.passed)
        rows.append(
            {
                "id": result.get("id", pack.get("sample_id", index)),
                **audit.to_dict(),
            }
        )
    args.output.write_text(
        json.dumps(
            {"samples": len(rows), "failed_samples": failed, "audits": rows},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    if failed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
