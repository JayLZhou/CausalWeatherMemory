from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from .adapter import WeatherSynAdapter


OFFICIAL_STATIONS = (
    "ABQ", "AKQ", "ALY", "BGM", "BOX", "BTV", "BUF", "CAE", "CAR",
    "CLE", "CTP", "FGZ", "GSP", "GYX", "HFO", "ILM", "ILN", "LOX",
    "LWX", "MHX", "MTR", "OTX", "PHI", "PQR", "RAH", "RLX", "RNK",
    "SEW", "SGX", "TFX", "VEF",
)


@dataclass(frozen=True)
class SplitContract:
    directory: str
    merged_name: str
    per_city_prefix: str
    years: frozenset[int]
    official_rows: int
    official_unique_events: int
    official_max_event_multiplicity: int


SPLIT_CONTRACTS: Mapping[str, SplitContract] = {
    "sft": SplitContract(
        "sft", "annotation_train_merged.json", "annotation_train_",
        frozenset(range(2017, 2022)), 6344, 6344, 1,
    ),
    "rft": SplitContract(
        "rft", "annotation_train_merged.json", "annotation_train_",
        frozenset(range(2017, 2021)), 20412, 5103, 4,
    ),
    "dpo": SplitContract(
        "dpo", "annotation_train_merged.json", "annotation_train_",
        frozenset({2021}), 1241, 1241, 1,
    ),
    "test": SplitContract(
        "test", "annotation_test_merged.json", "annotation_test_",
        frozenset({2022}), 1292, 1292, 1,
    ),
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _row_digest(row: Mapping[str, Any]) -> str:
    payload = json.dumps(
        row, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _semantic_row_digest(row: Mapping[str, Any]) -> str:
    """Normalize packaging-only differences between city and merged releases.

    The official merged files renumber ``id`` globally. The DPO merged file also
    drops two precomputed keyword-debug fields while retaining chosen/rejected text.
    Neither difference changes the model input or target.
    """

    normalized = {
        key: value
        for key, value in row.items()
        if key not in {"id", "chosen_keyword", "rejected_keyword"}
    }
    return _row_digest(normalized)


def _load_list(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError(f"expected a JSON list: {path}")
    if not all(isinstance(item, dict) for item in payload):
        raise ValueError(f"expected only JSON objects: {path}")
    return payload


def resolve_annotation_root(dataset_root: Path) -> Path:
    direct = dataset_root
    nested = dataset_root / "json"
    if all((direct / name).is_dir() for name in SPLIT_CONTRACTS):
        return direct
    if all((nested / name).is_dir() for name in SPLIT_CONTRACTS):
        return nested
    raise FileNotFoundError(
        f"could not find sft/rft/dpo/test annotation directories below {dataset_root}"
    )


def _event_key(sample: Mapping[str, Any]) -> tuple[str, str]:
    images = sample.get("image", [])
    if isinstance(images, str):
        images = [images]
    if not images:
        raise ValueError("sample has no image identity")
    city, _, timestamp = WeatherSynAdapter.parse_image_filename(str(images[0]))
    return city, timestamp.isoformat()


def _audit_daily_forecast(sample: Mapping[str, Any]) -> None:
    days = sample.get("daily_forecast")
    if not isinstance(days, Sequence) or isinstance(days, (str, bytes)):
        raise ValueError("daily_forecast must be a list")
    if len(days) != 4:
        raise ValueError(f"daily_forecast must have four days, found {len(days)}")
    for day in days:
        date = datetime.strptime(str(day["date"]), "%Y%m%d")
        if str(day.get("weekday", "")) != date.strftime("%A"):
            raise ValueError(
                f"daily_forecast weekday mismatch for {day.get('date')}"
            )


def audit_wsinstruct(
    dataset_root: Path,
    keyword_map_path: Path,
    image_root: Path | None = None,
    enforce_official_contract: bool = True,
) -> dict:
    annotation_root = resolve_annotation_root(dataset_root)
    with keyword_map_path.open(encoding="utf-8") as handle:
        keyword_map = json.load(handle)
    if not isinstance(keyword_map, Mapping):
        raise ValueError("keyword map must be an object")

    expected_labels = {
        str(label)
        for labels in keyword_map.values()
        for label in labels
    }
    expected_groups = {str(group) for group in keyword_map}
    errors: list[str] = []
    warnings: list[str] = []
    split_reports: dict[str, dict] = {}
    event_sets: dict[str, set[tuple[str, str]]] = {}
    all_labels: set[str] = set()
    all_groups: set[str] = set()
    all_image_names: set[str] = set()
    total_image_references = 0

    for split_name, contract in SPLIT_CONTRACTS.items():
        split_dir = annotation_root / contract.directory
        merged_path = split_dir / contract.merged_name
        if not merged_path.exists():
            errors.append(f"{split_name}: missing merged file {merged_path}")
            continue
        per_city_paths = sorted(
            path
            for path in split_dir.glob(f"{contract.per_city_prefix}*.json")
            if path.name != contract.merged_name
        )
        per_city_counts: dict[str, int] = {}
        per_city_digests: Counter[str] = Counter()
        per_city_semantic_digests: Counter[str] = Counter()
        try:
            for path in per_city_paths:
                station = path.stem.removeprefix(contract.per_city_prefix)
                records = _load_list(path)
                per_city_counts[station] = len(records)
                for record in records:
                    per_city_digests[_row_digest(record)] += 1
                    per_city_semantic_digests[_semantic_row_digest(record)] += 1
                    try:
                        city, _ = _event_key(record)
                        if city != station:
                            errors.append(
                                f"{split_name}: {path.name} contains city {city}"
                            )
                    except (KeyError, TypeError, ValueError) as exc:
                        errors.append(f"{split_name}: invalid row in {path.name}: {exc}")
            merged = _load_list(merged_path)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            errors.append(f"{split_name}: cannot load annotations: {exc}")
            continue

        merged_digests = Counter(_row_digest(record) for record in merged)
        merged_semantic_digests = Counter(
            _semantic_row_digest(record) for record in merged
        )
        raw_exact_city_merge = merged_digests == per_city_digests
        semantic_exact_city_merge = (
            merged_semantic_digests == per_city_semantic_digests
        )
        if not semantic_exact_city_merge:
            errors.append(
                f"{split_name}: per-city files do not semantically reconstruct merged file"
            )
        elif not raw_exact_city_merge:
            warnings.append(
                f"{split_name}: merged packaging renumbers IDs and/or omits DPO keyword-debug fields"
            )

        adapter = WeatherSynAdapter(
            keyword_map, allowed_years=contract.years
        )
        cities: set[str] = set()
        years: set[int] = set()
        labels: Counter[str] = Counter()
        groups: Counter[str] = Counter()
        image_count_distribution: Counter[int] = Counter()
        event_counts: Counter[tuple[str, str]] = Counter()
        adapter_error_count = 0
        adapter_error_examples: list[str] = []
        for row_number, sample in enumerate(merged, start=1):
            try:
                adapted = adapter.adapt(sample)
                _audit_daily_forecast(sample)
                city = adapted.episode.city
                timestamp = adapted.episode.timestamp
                cities.add(city)
                years.add(timestamp.year)
                event_counts[(city, timestamp.isoformat())] += 1
                for day in sample["daily_forecast"]:
                    labels.update(str(item) for item in day.get("keywords", []))
                    groups.update(str(item) for item in day.get("keyword_groups", []))
                images = sample.get("image", [])
                if isinstance(images, str):
                    images = [images]
                image_count_distribution[len(images)] += 1
                total_image_references += len(images)
                all_image_names.update(str(item) for item in images)
            except (KeyError, TypeError, ValueError) as exc:
                adapter_error_count += 1
                if len(adapter_error_examples) < 20:
                    adapter_error_examples.append(f"row {row_number}: {exc}")

        if adapter_error_count:
            errors.append(
                f"{split_name}: {adapter_error_count} adapter errors"
            )
        unique_events = len(event_counts)
        max_multiplicity = max(event_counts.values(), default=0)
        event_sets[split_name] = set(event_counts)
        all_labels.update(labels)
        all_groups.update(groups)

        report = {
            "merged_file": str(merged_path),
            "merged_sha256": _sha256_file(merged_path),
            "rows": len(merged),
            "per_city_file_count": len(per_city_paths),
            "per_city_row_sum": sum(per_city_counts.values()),
            "per_city_counts": dict(sorted(per_city_counts.items())),
            "per_city_raw_rows_equal_merged": raw_exact_city_merge,
            "per_city_semantically_reconstructs_merged": semantic_exact_city_merge,
            "cities": sorted(cities),
            "years": sorted(years),
            "unique_events": unique_events,
            "max_event_multiplicity": max_multiplicity,
            "event_multiplicity_histogram": {
                str(multiplicity): count
                for multiplicity, count in sorted(Counter(event_counts.values()).items())
            },
            "image_count_distribution": {
                str(count): rows
                for count, rows in sorted(image_count_distribution.items())
            },
            "label_counts": dict(sorted(labels.items())),
            "group_counts": dict(sorted(groups.items())),
            "adapter_error_count": adapter_error_count,
            "adapter_error_examples": adapter_error_examples,
        }
        split_reports[split_name] = report

        if years != set(contract.years):
            errors.append(
                f"{split_name}: years {sorted(years)} != {sorted(contract.years)}"
            )
        if enforce_official_contract:
            official_checks = (
                (len(merged), contract.official_rows, "rows"),
                (len(per_city_paths), len(OFFICIAL_STATIONS), "per-city files"),
                (unique_events, contract.official_unique_events, "unique events"),
                (
                    max_multiplicity,
                    contract.official_max_event_multiplicity,
                    "max event multiplicity",
                ),
            )
            for actual, expected, label in official_checks:
                if actual != expected:
                    errors.append(
                        f"{split_name}: {label} {actual} != official {expected}"
                    )
            if cities != set(OFFICIAL_STATIONS):
                errors.append(f"{split_name}: station set differs from official 31")

    overlaps: dict[str, int] = {}
    split_names = tuple(SPLIT_CONTRACTS)
    for left_index, left in enumerate(split_names):
        for right in split_names[left_index + 1 :]:
            if left in event_sets and right in event_sets:
                overlaps[f"{left}__{right}"] = len(
                    event_sets[left].intersection(event_sets[right])
                )

    train_event_union = set().union(
        *(event_sets.get(name, set()) for name in ("sft", "rft", "dpo"))
    )
    test_overlap = len(train_event_union.intersection(event_sets.get("test", set())))
    if test_overlap:
        errors.append(f"test shares {test_overlap} city-time events with training")
    if all_labels != expected_labels:
        missing = sorted(expected_labels.difference(all_labels))
        unknown = sorted(all_labels.difference(expected_labels))
        errors.append(f"keyword label coverage mismatch; missing={missing}, unknown={unknown}")
    if all_groups != expected_groups:
        missing = sorted(expected_groups.difference(all_groups))
        unknown = sorted(all_groups.difference(expected_groups))
        errors.append(f"keyword group coverage mismatch; missing={missing}, unknown={unknown}")

    image_report: dict[str, Any] = {
        "checked": image_root is not None,
        "total_references": total_image_references,
        "unique_references": len(all_image_names),
    }
    if image_root is not None:
        missing_images = sorted(
            name for name in all_image_names if not (image_root / name).is_file()
        )
        image_report.update(
            {
                "image_root": str(image_root),
                "existing_unique_images": len(all_image_names) - len(missing_images),
                "missing_unique_images": len(missing_images),
                "missing_examples": missing_images[:20],
            }
        )
        if missing_images:
            errors.append(f"image root is missing {len(missing_images)} unique files")
    else:
        warnings.append("image existence was not checked; pass --image-root before inference")

    report = {
        "schema_version": "cwm-wsinstruct-audit-v1",
        "dataset_root": str(dataset_root),
        "annotation_root": str(annotation_root),
        "keyword_map": {
            "path": str(keyword_map_path),
            "sha256": _sha256_file(keyword_map_path),
            "groups": sorted(expected_groups),
            "labels": sorted(expected_labels),
        },
        "official_contract_enforced": enforce_official_contract,
        "splits": split_reports,
        "event_overlaps": overlaps,
        "test_event_overlap_with_training": test_overlap,
        "images": image_report,
        "persistent_memory_policy": {
            "allowed_history_split": "sft",
            "excluded_history_splits": ["rft", "dpo", "test"],
            "reason": (
                "RFT repeats SFT events across reward candidates and DPO is an SFT event "
                "subset; indexing them would overweight duplicate weather events. Test is held out."
            ),
        },
        "warnings": warnings,
        "errors": errors,
        "valid": not errors,
    }
    return report
