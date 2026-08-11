from __future__ import annotations

import argparse
import json
from pathlib import Path

from .benchmark import (
    benchmark_preflight,
    build_benchmark_manifest,
    execute_manifest,
    load_benchmark_config,
)


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build, preflight and optionally execute the full CWM benchmark DAG"
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("--manifest-out", type=Path)
    parser.add_argument("--preflight-out", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--stage", action="append")
    args = parser.parse_args()

    config = load_benchmark_config(args.config)
    manifest = build_benchmark_manifest(config)
    preflight = benchmark_preflight(config)
    output_root = Path(str(config["output_root"]))
    manifest_path = args.manifest_out or output_root / "benchmark_manifest.json"
    preflight_path = args.preflight_out or output_root / "benchmark_preflight.json"
    _write(manifest_path, manifest)
    _write(preflight_path, preflight)
    payload: dict = {
        "ready": preflight["ready"],
        "manifest": str(manifest_path),
        "preflight": str(preflight_path),
        "job_count": manifest["job_count"],
    }
    if args.execute:
        if not preflight["ready"]:
            payload["execution"] = "refused: preflight has errors"
            print(json.dumps(payload, ensure_ascii=False))
            raise SystemExit(2)
        execution = execute_manifest(
            manifest,
            selected_stages=frozenset(args.stage) if args.stage else None,
        )
        payload["execution"] = execution
        if not execution["complete"]:
            print(json.dumps(payload, ensure_ascii=False))
            raise SystemExit(1)
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
