from __future__ import annotations

import argparse
import json
from pathlib import Path

from .adapter import WeatherSynAdapter
from .calibration import (
    build_calibration_examples,
    calibrate_rules,
    export_calibrated_bundle,
)
from .rule_loader import load_rule_bundle
from .weathersyn_bridge import load_json_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate causal gates on WeatherSyn train years")
    parser.add_argument("train_samples", type=Path)
    parser.add_argument("train_observations", type=Path)
    parser.add_argument("keywords", type=Path)
    parser.add_argument("rules", type=Path)
    parser.add_argument("calibrated_rules_out", type=Path)
    parser.add_argument("calibration_report_out", type=Path)
    parser.add_argument("--prior-strength", type=float, default=20.0)
    parser.add_argument("--minimum-rule-exposures", type=int, default=20)
    parser.add_argument("--minimum-bucket-exposures", type=int, default=10)
    parser.add_argument("--variant-delta", type=float, default=0.15)
    parser.add_argument("--lag-decay-candidate", type=float, action="append")
    parser.add_argument("--attribution-effect-threshold", type=float, default=1e-6)
    parser.add_argument(
        "--attribution-mode",
        choices=("interventional", "path"),
        default="interventional",
        help="use do(remove-rule) responsibility or the observational path ablation",
    )
    args = parser.parse_args()

    adapter = WeatherSynAdapter.from_keyword_file(args.keywords)
    memory = load_rule_bundle(args.rules)
    examples = build_calibration_examples(
        load_json_records(args.train_samples),
        load_json_records(args.train_observations),
        adapter,
    )
    report = calibrate_rules(
        memory,
        examples,
        prior_strength=args.prior_strength,
        minimum_rule_exposures=args.minimum_rule_exposures,
        minimum_bucket_exposures=args.minimum_bucket_exposures,
        variant_delta=args.variant_delta,
        lag_decay_candidates=tuple(args.lag_decay_candidate)
        if args.lag_decay_candidate
        else (0.70, 0.80, 0.85, 0.90, 1.0),
        attribution_effect_threshold=args.attribution_effect_threshold,
        attribution_mode=args.attribution_mode,
    )
    calibrated_bundle = export_calibrated_bundle(memory, report)
    args.calibrated_rules_out.write_text(
        json.dumps(calibrated_bundle, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    args.calibration_report_out.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
