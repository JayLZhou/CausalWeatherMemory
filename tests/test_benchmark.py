from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from cwm.benchmark import execute_manifest


class BenchmarkExecutionTests(unittest.TestCase):
    def test_failed_job_recovers_and_completed_dependency_is_not_repeated(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first_output = root / "first.txt"
            second_output = root / "second.txt"
            sentinel = root / "retry.sentinel"
            manifest = {
                "project_root": str(root),
                "output_root": str(root / "run"),
                "jobs": [
                    {
                        "id": "first",
                        "stage": "fixture",
                        "command": [
                            sys.executable,
                            "-c",
                            f"from pathlib import Path; Path({str(first_output)!r}).write_text('done')",
                        ],
                        "dependencies": [],
                        "outputs": [str(first_output)],
                    },
                    {
                        "id": "second",
                        "stage": "fixture",
                        "command": [
                            sys.executable,
                            "-c",
                            (
                                "from pathlib import Path; import sys; "
                                f"s=Path({str(sentinel)!r}); o=Path({str(second_output)!r}); "
                                "exists=s.exists(); s.write_text('seen'); "
                                "o.write_text('recovered') if exists else None; "
                                "sys.exit(0 if exists else 7)"
                            ),
                        ],
                        "dependencies": ["first"],
                        "outputs": [str(second_output)],
                    },
                ],
            }
            first = execute_manifest(manifest)
            self.assertEqual(first["states"]["first"], "complete")
            self.assertEqual(first["states"]["second"], "failed")
            first_mtime = first_output.stat().st_mtime_ns
            time.sleep(0.001)
            second = execute_manifest(manifest)
            self.assertTrue(second["complete"])
            self.assertEqual(second["states"]["first"], "skipped")
            self.assertEqual(second["states"]["second"], "complete")
            self.assertEqual(first_output.stat().st_mtime_ns, first_mtime)
            self.assertEqual(second_output.read_text(), "recovered")


if __name__ == "__main__":
    unittest.main()
