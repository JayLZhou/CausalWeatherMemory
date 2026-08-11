from __future__ import annotations

import argparse
import json
from pathlib import Path

from .dataset_audit import audit_wsinstruct


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit official WSInstruct splits before causal-memory experiments"
    )
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("keyword_map", type=Path)
    parser.add_argument("output_json", type=Path)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument(
        "--no-official-count-contract",
        action="store_true",
        help="validate structure without enforcing the published 31-city row counts",
    )
    args = parser.parse_args()

    report = audit_wsinstruct(
        args.dataset_root,
        args.keyword_map,
        image_root=args.image_root,
        enforce_official_contract=not args.no_official_count_contract,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "valid": report["valid"],
                "output": str(args.output_json),
                "errors": report["errors"],
                "warnings": report["warnings"],
            },
            ensure_ascii=False,
        )
    )
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
