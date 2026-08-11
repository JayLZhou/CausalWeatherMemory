from __future__ import annotations

import sys
import unittest
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from cwm.sample_identity import ObservationRecordIndex, canonical_sample_key


class SampleIdentityTests(unittest.TestCase):
    def test_same_numeric_id_across_cities_resolves_by_composite_key(self) -> None:
        timestamp = datetime(2021, 2, 3, 10)
        records = [
            {
                "sample_id": "17",
                "sample_key": canonical_sample_key("17", "Seattle", timestamp),
                "city": "Seattle",
                "timestamp": timestamp.isoformat(),
            },
            {
                "sample_id": "17",
                "sample_key": canonical_sample_key("17", "Boston", timestamp),
                "city": "Boston",
                "timestamp": timestamp.isoformat(),
            },
        ]
        index = ObservationRecordIndex(records)
        self.assertEqual(index.resolve(17, "Seattle", timestamp)["city"], "Seattle")
        self.assertEqual(index.resolve(17, "Boston", timestamp)["city"], "Boston")

    def test_legacy_record_without_explicit_key_is_still_safe(self) -> None:
        timestamp = datetime(2021, 2, 3, 10)
        record = {"sample_id": "17", "city": "Seattle", "timestamp": timestamp.isoformat()}
        self.assertIs(ObservationRecordIndex([record]).resolve(17, "Seattle", timestamp), record)

    def test_wrong_city_does_not_fall_back_to_numeric_id(self) -> None:
        timestamp = datetime(2021, 2, 3, 10)
        record = {"sample_id": "17", "city": "Seattle", "timestamp": timestamp.isoformat()}
        with self.assertRaisesRegex(KeyError, "missing observation"):
            ObservationRecordIndex([record]).resolve(17, "Boston", timestamp)


if __name__ == "__main__":
    unittest.main()
