from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from .ablation import load_ablation
from .composer import build_report_prompt
from .schema import ObservationSeed, QueryContext
from .weathersyn_bridge import build_memory
from .working_graph import DynamicReportGraphBuilder


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a causal WeatherSyn report evidence pack")
    parser.add_argument("observations", type=Path)
    parser.add_argument("rules", type=Path)
    parser.add_argument("--pack-out", type=Path)
    parser.add_argument("--prompt-out", type=Path)
    parser.add_argument("--controlled-aspect", action="append", default=None)
    parser.add_argument("--history-json", type=Path, action="append", default=[])
    parser.add_argument("--history-observations", type=Path, action="append", default=[])
    parser.add_argument("--keywords", type=Path)
    parser.add_argument("--ablation-config", type=Path)
    parser.add_argument("--ablation", default="full")
    parser.add_argument("--episode-exclusion-days", type=int, default=0)
    parser.add_argument("--expansion-budget", type=int, default=128)
    parser.add_argument(
        "--episode-exclusion-scope", choices=("same_city", "global"), default="same_city"
    )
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
    observations = tuple(
        ObservationSeed(
            node_id=item["node_id"],
            confidence=float(item["confidence"]),
            evidence_refs=tuple(item.get("evidence_refs", [])),
            horizon=int(item.get("horizon", 1)),
        )
        for item in record["observations"]
    )
    if args.history_json and args.keywords is None:
        parser.error("--keywords is required with --history-json")
    memory = build_memory(
        args.rules,
        args.history_json,
        args.keywords,
        args.history_observations,
    )
    ablation = load_ablation(args.ablation_config, args.ablation)
    pack = DynamicReportGraphBuilder(memory).build(
        query,
        observations,
        controlled_aspects=set(args.controlled_aspect) if args.controlled_aspect else None,
        ablation=ablation,
        episode_exclusion_days=args.episode_exclusion_days,
        episode_exclusion_scope=args.episode_exclusion_scope,
        expansion_budget=args.expansion_budget,
    )
    pack_json = json.dumps(pack.to_dict(), indent=2, ensure_ascii=False)
    prompt = build_report_prompt(pack)
    if args.pack_out:
        args.pack_out.write_text(pack_json + "\n", encoding="utf-8")
    else:
        print(pack_json)
    if args.prompt_out:
        args.prompt_out.write_text(prompt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
