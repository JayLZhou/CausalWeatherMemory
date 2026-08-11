from __future__ import annotations

import argparse
import json
from pathlib import Path

from .memory_audit import audit_memory
from .rule_loader import load_rule_bundle


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit a CausalWeatherMemory rule bundle"
    )
    parser.add_argument("rules", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    report = audit_memory(load_rule_bundle(args.rules))
    args.output.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
