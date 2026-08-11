from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Iterable, Mapping


def canonical_sample_key(sample_id: object, city: str, timestamp: datetime) -> str:
    return f"{sample_id}|{city}|{timestamp.isoformat()}"


class ObservationRecordIndex:
    """Collision-safe alignment for per-city WeatherSyn files."""

    def __init__(self, records: Iterable[Mapping]) -> None:
        self.by_key: dict[str, Mapping] = {}
        self.by_id: dict[str, list[Mapping]] = defaultdict(list)
        for record in records:
            sample_id = str(record["sample_id"])
            record_key = record.get("sample_key")
            if record_key is None:
                try:
                    record_key = canonical_sample_key(
                        sample_id,
                        str(record["city"]),
                        datetime.fromisoformat(str(record["timestamp"])),
                    )
                except (KeyError, ValueError):
                    record_key = None
            if record_key is not None:
                record_key = str(record_key)
                if record_key in self.by_key:
                    raise ValueError(f"duplicate observation sample_key: {record_key}")
                self.by_key[record_key] = record
            self.by_id[sample_id].append(record)

    def resolve(self, sample_id: object, city: str, timestamp: datetime) -> Mapping:
        sample_id = str(sample_id)
        expected_key = canonical_sample_key(sample_id, city, timestamp)
        if expected_key in self.by_key:
            return self.by_key[expected_key]
        candidates = self.by_id.get(sample_id, [])
        compatible = [
            record
            for record in candidates
            if str(record.get("city", "")) == city
            and datetime.fromisoformat(str(record.get("timestamp"))) == timestamp
        ]
        if len(compatible) == 1:
            return compatible[0]
        if len(compatible) > 1:
            raise ValueError(f"ambiguous observation records for {expected_key}")
        raise KeyError(f"missing observation record for {expected_key}")
