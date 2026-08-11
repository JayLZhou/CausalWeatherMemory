from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from cwm.official_export import export_official_city_jsonl


class OfficialExportTests(unittest.TestCase):
    def test_unsafe_run_name_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            predictions = root / "predictions.jsonl"
            predictions.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "safe filename"):
                export_official_city_jsonl(predictions, root, "../escape")

    def test_predictions_are_split_by_station_with_required_fields(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            predictions = root / "predictions.jsonl"
            rows = []
            for city in ("AAA", "BBB"):
                rows.append(
                    {
                        "sample_key": f"1|{city}|2022-01-02T17:00:00",
                        "image_name": [f"{city}_land_sea_mask_20220102_1700.png"],
                        "Q": "q",
                        "A": "a",
                        "P": "p",
                        "daily_forecast": [],
                        "causal_artifact": {"must_not_leak_into_official_file": True},
                    }
                )
            predictions.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            manifest = export_official_city_jsonl(
                predictions, root / "official", "cwm", expected_stations=("AAA", "BBB")
            )
            exported = Path(manifest["files"]["AAA"]).read_text(encoding="utf-8")
        row = json.loads(exported)
        self.assertEqual(set(row), {"image_name", "Q", "A", "P", "daily_forecast", "sample_key"})
        self.assertEqual(manifest["rows"], 2)


if __name__ == "__main__":
    unittest.main()
