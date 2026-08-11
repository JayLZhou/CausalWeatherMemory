from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect named CWM metric artifacts")
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "metrics",
        nargs="+",
        help="NAME=metrics.json entries",
    )
    args = parser.parse_args()
    aggregated = {}
    for item in args.metrics:
        if "=" not in item:
            raise ValueError(f"metric input must be NAME=PATH: {item}")
        name, raw_path = item.split("=", 1)
        if not name or name in aggregated:
            raise ValueError(f"invalid or duplicate metric name: {name!r}")
        path = Path(raw_path)
        with path.open(encoding="utf-8") as handle:
            aggregated[name] = json.load(handle)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {"schema_version": "cwm-metrics-v1", "configurations": aggregated},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
