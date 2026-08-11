from __future__ import annotations

import sys
import unittest
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from cwm.adapter import WeatherSynAdapter
from cwm.generation_audit_cli import validate_pack_alignment


class GenerationAuditCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.adapter = WeatherSynAdapter({})
        self.images = [
            "Seattle_mean_sea_level_pressure-2022-02-03T10.png",
            "Seattle_total_column_water_vapour-2022-02-03T10.png",
        ]

    def test_matching_composite_identity_is_accepted(self) -> None:
        initialization = validate_pack_alignment(
            self.images,
            {"city": "Seattle", "timestamp": "2022-02-03T10:00:00"},
            self.adapter,
            0,
        )
        self.assertEqual(initialization, datetime(2022, 2, 3, 10))

    def test_same_row_with_wrong_city_pack_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            validate_pack_alignment(
                self.images,
                {"city": "Boston", "timestamp": "2022-02-03T10:00:00"},
                self.adapter,
                0,
            )


if __name__ == "__main__":
    unittest.main()
