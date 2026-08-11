from __future__ import annotations

import argparse
import json
from pathlib import Path

from .adapter import WeatherSynAdapter
from .evaluation import ReportPair, approved_claims_from_pack, evaluate_reports


def load_records(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in handle if line.strip()]
        data = json.load(handle)
        return data if isinstance(data, list) else [data]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate WeatherSyn claims and causal grounding")
    parser.add_argument("results", type=Path, help="JSON/JSONL with A/P or gold/prediction")
    parser.add_argument("keywords", type=Path)
    parser.add_argument("--packs", type=Path, help="optional evidence-pack JSON/JSONL aligned by row")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--rare-label", action="append", default=[])
    args = parser.parse_args()

    adapter = WeatherSynAdapter.from_keyword_file(args.keywords)
    records = load_records(args.results)
    packs = (
        load_records(args.packs)
        if args.packs
        else [
            record.get("causal_artifact", {}).get("evidence_pack")
            for record in records
        ]
    )
    if len(packs) != len(records):
        raise ValueError("evidence packs and result rows must be aligned one-to-one")

    pairs: list[ReportPair] = []
    for record, pack in zip(records, packs):
        images = record.get("image_name", record.get("image", []))
        if isinstance(images, str):
            images = [images]
        if not images:
            raise ValueError("result row lacks image_name/image for base date")
        _, _, base_time = adapter.parse_image_filename(images[0])
        approved = provenance = None
        if pack is not None:
            approved, provenance = approved_claims_from_pack(pack)
        gold_claims = None
        if record.get("daily_forecast") is not None:
            structured, _ = adapter.extract_daily_forecast_annotations(
                {"daily_forecast": record["daily_forecast"]},
                "evaluation-gold",
                base_time,
            )
            gold_claims = frozenset(
                (claim.horizon, claim.aspect, claim.label)
                for claim in structured
            )
        pairs.append(
            ReportPair(
                gold=str(record.get("A", record.get("gold", ""))),
                prediction=str(record.get("P", record.get("prediction", ""))),
                base_time=base_time,
                gold_claims=gold_claims,
                approved_claims=approved,
                provenance_claims=provenance,
            )
        )

    rare_labels = frozenset(tuple(item.split("/", 1)) for item in args.rare_label)
    metrics = evaluate_reports(pairs, adapter, rare_labels=rare_labels)
    payload = json.dumps(metrics, indent=2, ensure_ascii=False)
    if args.out:
        args.out.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
