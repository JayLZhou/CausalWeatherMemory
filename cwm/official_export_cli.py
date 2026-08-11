from __future__ import annotations

import argparse
import json
from pathlib import Path

from .dataset_audit import OFFICIAL_STATIONS
from .official_export import export_official_city_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export merged CWM predictions to WeatherSyn per-city JSONL"
    )
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("run_name")
    parser.add_argument("--allow-nonofficial-stations", action="store_true")
    args = parser.parse_args()
    manifest = export_official_city_jsonl(
        args.predictions,
        args.output_root,
        args.run_name,
        expected_stations=None if args.allow_nonofficial_stations else OFFICIAL_STATIONS,
    )
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
