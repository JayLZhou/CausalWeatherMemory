from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Mapping, Sequence

from .adapter import WeatherSynAdapter
from .run_state import read_jsonl


def export_official_city_jsonl(
    predictions: Path,
    output_root: Path,
    run_name: str,
    expected_stations: Sequence[str] | None = None,
) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", run_name) or run_name in {".", ".."}:
        raise ValueError("run_name must be a safe filename component")
    rows_by_city: dict[str, list[Mapping]] = defaultdict(list)
    seen_keys: set[str] = set()
    for row in read_jsonl(predictions):
        sample_key = str(row.get("sample_key", ""))
        if not sample_key:
            raise ValueError("prediction row lacks sample_key")
        if sample_key in seen_keys:
            raise ValueError(f"duplicate prediction sample_key: {sample_key}")
        seen_keys.add(sample_key)
        images = row.get("image_name", [])
        if isinstance(images, str):
            images = [images]
        if not images:
            raise ValueError(f"prediction {sample_key} lacks image_name")
        city, _, _ = WeatherSynAdapter.parse_image_filename(str(images[0]))
        required = ("Q", "A", "P", "daily_forecast")
        missing = [field for field in required if field not in row]
        if missing:
            raise ValueError(f"prediction {sample_key} lacks fields {missing}")
        rows_by_city[city].append(
            {
                "image_name": list(images),
                "Q": row["Q"],
                "A": row["A"],
                "P": row["P"],
                "daily_forecast": row["daily_forecast"],
                "sample_key": sample_key,
            }
        )

    if expected_stations is not None:
        missing_stations = sorted(set(expected_stations).difference(rows_by_city))
        unexpected_stations = sorted(set(rows_by_city).difference(expected_stations))
        if missing_stations or unexpected_stations:
            raise ValueError(
                f"station mismatch; missing={missing_stations}, unexpected={unexpected_stations}"
            )
    output_dir = output_root / f"output_qwen_{run_name}"
    output_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    for city, rows in sorted(rows_by_city.items()):
        path = output_dir / f"output_test_{city}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        files[city] = str(path)
    manifest = {
        "schema_version": "cwm-official-export-v1",
        "run_name": run_name,
        "input": str(predictions),
        "output_dir": str(output_dir),
        "rows": len(seen_keys),
        "station_counts": {
            city: count for city, count in sorted(Counter({k: len(v) for k, v in rows_by_city.items()}).items())
        },
        "files": files,
        "official_claim_command": (
            "python evaluate/automatic_claim_evaluation/eval_llm_keyword_multi.py "
            f"--model qwen --dpo_type {run_name} --folder {output_root}"
        ),
    }
    manifest_path = output_dir / "cwm_export_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest
