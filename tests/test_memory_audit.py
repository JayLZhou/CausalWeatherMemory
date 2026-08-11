from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from cwm.memory import RuleMemoryStatistics
from cwm.memory_audit import audit_memory
from cwm.rule_loader import load_rule_bundle


class MemoryAuditTests(unittest.TestCase):
    def test_audit_reports_hierarchy_and_responsibility_coverage(self) -> None:
        memory = load_rule_bundle(PROJECT / "assets" / "weather_causal_rules.v1.json")
        starter = audit_memory(memory)
        self.assertTrue(starter.hierarchy_valid)
        self.assertGreater(starter.nodes_by_kind["observation"], 0)
        self.assertGreater(starter.cross_module_rules, 0)
        self.assertGreaterEqual(starter.max_dependency_depth, 3)
        self.assertEqual(starter.rule_memory_coverage, 0.0)

        memory.set_rule_memory(
            "r:rain_setup_to_precip",
            RuleMemoryStatistics(10, 5, 0.5, 0.2, 0.8),
        )
        calibrated = audit_memory(memory)
        self.assertGreater(calibrated.rule_memory_coverage, 0.0)
        self.assertEqual(calibrated.interventional_rule_records, 1)
        self.assertEqual(calibrated.mean_necessity_rate, 0.5)


if __name__ == "__main__":
    unittest.main()
