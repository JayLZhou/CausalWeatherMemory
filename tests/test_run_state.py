from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from cwm.run_state import completed_keys, merge_jsonl_records, read_jsonl, select_shard


class RunStateTests(unittest.TestCase):
    def test_shards_are_stable_disjoint_and_complete(self) -> None:
        items = tuple(range(17))
        shards = [select_shard(items, 4, index) for index in range(4)]
        self.assertEqual(shards[0], (0, 4, 8, 12, 16))
        self.assertEqual(sorted(item for shard in shards for item in shard), list(items))
        self.assertEqual(
            sum(len(set(left).intersection(right)) for left in shards for right in shards if left is not right),
            0,
        )

    def test_invalid_shard_arguments_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive"):
            select_shard([1], 0, 0)
        with self.assertRaisesRegex(ValueError, "shard_index"):
            select_shard([1], 2, 2)

    def test_completed_keys_reject_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            path.write_text('{"sample_key":"a"}\n{"sample_key":"a"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate completed sample key"):
                completed_keys(path, lambda row: str(row["sample_key"]))

    def test_jsonl_reader_reports_corrupt_line(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            path.write_text('{"sample_key":"a"}\n{"sample_key":\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"results.jsonl:2"):
                read_jsonl(path)

    def test_missing_jsonl_is_an_empty_resume_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing.jsonl"
            self.assertEqual(read_jsonl(path), ())
            self.assertEqual(completed_keys(path, lambda row: str(row["id"])), frozenset())

    def test_merge_restores_reference_order_and_rejects_duplicate_keys(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            left = root / "left.jsonl"
            right = root / "right.jsonl"
            output = root / "merged.jsonl"
            left.write_text(
                '{"sample_key":"c","value":3}\n{"sample_key":"a","value":1}\n',
                encoding="utf-8",
            )
            right.write_text('{"sample_key":"b","value":2}\n', encoding="utf-8")
            summary = merge_jsonl_records(
                [left, right], output, reference_keys=("a", "b", "c"), expected_count=3
            )
            self.assertEqual(summary["output_rows"], 3)
            self.assertEqual(
                [row["sample_key"] for row in read_jsonl(output)], ["a", "b", "c"]
            )
            right.write_text('{"sample_key":"a","value":2}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate sample_key"):
                merge_jsonl_records([left, right], output)


if __name__ == "__main__":
    unittest.main()
