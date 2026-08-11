from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from cwm.dataset_audit import audit_wsinstruct


def sample(sample_id: str, year: int) -> dict:
    initialization = datetime(year, 1, 2, 17)
    days = []
    for horizon in range(4):
        date = initialization + timedelta(days=horizon)
        days.append(
            {
                "date": date.strftime("%Y%m%d"),
                "weekday": date.strftime("%A"),
                "forecast": "Rain.",
                "keywords": ["Precipitation"],
                "keyword_groups": ["Event"],
            }
        )
    return {
        "id": sample_id,
        "image": [f"AAA_land_sea_mask_{year}0102_1700.png"],
        "conversations": [
            {"from": "human", "value": "Forecast."},
            {"from": "gpt", "value": "Rain."},
        ],
        "daily_forecast": days,
    }


class DatasetAuditTests(unittest.TestCase):
    def _fixture(self, root: Path) -> tuple[Path, Path]:
        annotation_root = root / "json"
        records = {
            "sft": [sample(f"sft-{year}", year) for year in range(2017, 2022)],
            "rft": [sample(f"rft-{year}", year) for year in range(2017, 2021)],
            "dpo": [sample("dpo-2021", 2021)],
            "test": [sample("test-2022", 2022)],
        }
        for split, rows in records.items():
            directory = annotation_root / split
            directory.mkdir(parents=True)
            prefix = "annotation_test_" if split == "test" else "annotation_train_"
            (directory / f"{prefix}AAA.json").write_text(
                json.dumps(rows), encoding="utf-8"
            )
            (directory / f"{prefix}merged.json").write_text(
                json.dumps(rows), encoding="utf-8"
            )
        keywords = root / "keywords.json"
        keywords.write_text(
            json.dumps({"Event": {"Precipitation": ["Rain"]}}),
            encoding="utf-8",
        )
        return root, keywords

    def test_structural_audit_detects_overlap_and_recommends_sft_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root, keywords = self._fixture(Path(directory))
            report = audit_wsinstruct(
                root, keywords, enforce_official_contract=False
            )
        self.assertTrue(report["valid"])
        self.assertEqual(report["event_overlaps"]["sft__rft"], 4)
        self.assertEqual(report["event_overlaps"]["sft__dpo"], 1)
        self.assertEqual(report["test_event_overlap_with_training"], 0)
        self.assertEqual(
            report["persistent_memory_policy"]["allowed_history_split"], "sft"
        )
        self.assertTrue(
            all(
                split["per_city_semantically_reconstructs_merged"]
                for split in report["splits"].values()
            )
        )

    def test_audit_rejects_a_merged_file_that_differs_from_city_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root, keywords = self._fixture(Path(directory))
            merged = root / "json" / "test" / "annotation_test_merged.json"
            rows = json.loads(merged.read_text(encoding="utf-8"))
            rows[0]["daily_forecast"][0]["forecast"] = "Changed only in merged."
            merged.write_text(json.dumps(rows), encoding="utf-8")
            report = audit_wsinstruct(
                root, keywords, enforce_official_contract=False
            )
        self.assertFalse(report["valid"])
        self.assertTrue(
            any("do not semantically reconstruct" in error for error in report["errors"])
        )


if __name__ == "__main__":
    unittest.main()
