from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from .counterfactual import audit_counterfactual_sensitivity
from .ablation import load_ablation
from .rule_loader import load_rule_bundle
from .schema import ObservationSeed, QueryContext
from .working_graph import DynamicReportGraphBuilder


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit causal counterfactual sensitivity")
    parser.add_argument("observations", type=Path)
    parser.add_argument("rules", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--ablation-config", type=Path)
    parser.add_argument("--ablation", default="full")
    args = parser.parse_args()

    with args.observations.open(encoding="utf-8") as handle:
        record = json.load(handle)
    query = QueryContext(
        city=record["city"],
        timestamp=datetime.fromisoformat(record["timestamp"]),
        season=record["season"],
        horizon=int(record.get("max_horizon", 4)),
        region=record.get("region", ""),
        regimes=frozenset(record.get("regimes", [])),
    )
    seeds = tuple(
        ObservationSeed(
            node_id=item["node_id"],
            confidence=float(item["confidence"]),
            evidence_refs=tuple(item.get("evidence_refs", [])),
            horizon=int(item.get("horizon", 1)),
        )
        for item in record["observations"]
    )
    memory = load_rule_bundle(args.rules)
    ablation = load_ablation(args.ablation_config, args.ablation)
    report = audit_counterfactual_sensitivity(
        DynamicReportGraphBuilder(memory), query, seeds, ablation=ablation
    )
    payload = json.dumps(report.to_dict(), indent=2, ensure_ascii=False)
    if args.out:
        args.out.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
