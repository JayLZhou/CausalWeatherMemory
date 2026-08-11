from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from cwm.location_metadata import load_location_metadata, resolve_location_metadata


class LocationMetadataTests(unittest.TestCase):
    def test_city_metadata_overrides_defaults(self) -> None:
        metadata = load_location_metadata(PROJECT / "configs" / "location_metadata.example.json")
        region, regimes = resolve_location_metadata(
            "Seattle", metadata, "fallback", ("fallback",)
        )
        self.assertEqual(region, "pacific_northwest")
        self.assertEqual(regimes, frozenset({"maritime"}))

    def test_unknown_city_uses_defaults(self) -> None:
        region, regimes = resolve_location_metadata(
            "Unknown", {}, "fallback", ("continental",)
        )
        self.assertEqual(region, "fallback")
        self.assertEqual(regimes, frozenset({"continental"}))


if __name__ == "__main__":
    unittest.main()
