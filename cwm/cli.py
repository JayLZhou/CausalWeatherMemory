from __future__ import annotations

import argparse
import json
from pathlib import Path

from .adapter import WeatherSynAdapter
from .memory import CausalMemory


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a leak-checked WSInstruct episodic memory")
    parser.add_argument("samples", type=Path, help="WeatherSyn JSON list")
    parser.add_argument("keywords", type=Path, help="unique_keywords_map.json")
    args = parser.parse_args()

    adapter = WeatherSynAdapter.from_keyword_file(args.keywords)
    memory = CausalMemory()
    with args.samples.open(encoding="utf-8") as handle:
        rows = json.load(handle)
    for row in rows:
        memory.add_adapted_sample(adapter.adapt(row))
    memory.assert_leak_free()
    print(
        json.dumps(
            {
                "episodes": len(memory.episodes),
                "evidence": len(memory.evidence),
                "claims": len(memory.claims),
                "allowed_years": sorted(memory.allowed_years),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
