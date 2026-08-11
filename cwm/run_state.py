from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence, TypeVar


T = TypeVar("T")


def read_jsonl(path: Path) -> tuple[Mapping, ...]:
    if not path.exists():
        return ()
    rows: list[Mapping] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSONL at {path}:{line_number}: {exc.msg}"
                ) from exc
            if not isinstance(row, Mapping):
                raise ValueError(
                    f"JSONL row at {path}:{line_number} is not an object"
                )
            rows.append(row)
    return tuple(rows)


def completed_keys(
    path: Path, key_fn: Callable[[Mapping], str]
) -> frozenset[str]:
    keys: set[str] = set()
    for row in read_jsonl(path):
        key = key_fn(row)
        if key in keys:
            raise ValueError(f"duplicate completed sample key in {path}: {key}")
        keys.add(key)
    return frozenset(keys)


def select_shard(
    items: Iterable[T], num_shards: int, shard_index: int
) -> tuple[T, ...]:
    if num_shards <= 0:
        raise ValueError("num_shards must be positive")
    if not 0 <= shard_index < num_shards:
        raise ValueError("shard_index must be in [0, num_shards)")
    return tuple(
        item for index, item in enumerate(items) if index % num_shards == shard_index
    )


def merge_jsonl_records(
    input_paths: Sequence[Path],
    output_path: Path,
    reference_keys: Sequence[str] | None = None,
    expected_count: int | None = None,
) -> dict:
    if not input_paths:
        raise ValueError("at least one JSONL input is required")
    resolved_output = output_path.resolve()
    if any(path.resolve() == resolved_output for path in input_paths):
        raise ValueError("merged output must not also be an input")
    by_key: dict[str, Mapping] = {}
    input_rows = 0
    for path in input_paths:
        if not path.is_file():
            raise FileNotFoundError(f"missing JSONL shard: {path}")
        for row in read_jsonl(path):
            input_rows += 1
            key = row.get("sample_key")
            if key is None or not str(key):
                raise ValueError(f"JSONL row in {path} lacks sample_key")
            key = str(key)
            if key in by_key:
                raise ValueError(f"duplicate sample_key across JSONL shards: {key}")
            by_key[key] = row
    if expected_count is not None and len(by_key) != expected_count:
        raise ValueError(
            f"merged record count {len(by_key)} != expected {expected_count}"
        )
    if reference_keys is None:
        ordered_keys = sorted(by_key)
    else:
        ordered_keys = list(reference_keys)
        if len(ordered_keys) != len(set(ordered_keys)):
            raise ValueError("reference sample keys are not unique")
        missing = [key for key in ordered_keys if key not in by_key]
        unexpected = sorted(set(by_key).difference(ordered_keys))
        if missing or unexpected:
            raise ValueError(
                "JSONL shards do not match reference keys; "
                f"missing={missing[:5]}, unexpected={unexpected[:5]}"
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=output_path.name + ".", suffix=".tmp", dir=output_path.parent
    )
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as handle:
            for key in ordered_keys:
                handle.write(json.dumps(by_key[key], ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        Path(temporary_name).replace(output_path)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise
    return {
        "input_files": len(input_paths),
        "input_rows": input_rows,
        "output_rows": len(ordered_keys),
        "output": str(output_path),
    }
