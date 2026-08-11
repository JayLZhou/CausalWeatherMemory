from __future__ import annotations

import argparse
import json
from pathlib import Path

from .run_state import read_jsonl
from .two_pass import report_block


def evaluate_official_lexical(predictions: Path) -> dict:
    try:
        from nltk.translate.meteor_score import meteor_score
        from rouge_score import rouge_scorer
        from sacrebleu import corpus_bleu
    except ImportError as exc:
        raise RuntimeError(
            "official lexical metrics require sacrebleu, rouge-score and nltk"
        ) from exc

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    sample_averages: list[dict[str, float]] = []
    skipped_gold_days = 0
    for row in read_jsonl(predictions):
        gold = [(date, day, text.strip()) for date, day, text in report_block.findall(str(row["A"]))]
        predicted = [(date, day, text.strip()) for date, day, text in report_block.findall(str(row["P"]))]
        scores = {"bleu1": [], "rouge_l": [], "distinct1": [], "meteor": []}
        for (_, _, answer), (_, _, prediction) in zip(gold, predicted):
            if answer == "No forecast available":
                skipped_gold_days += 1
                continue
            bleu = corpus_bleu([prediction], [[answer]]).precisions[0] / 100.0
            rouge = scorer.score(prediction, answer)["rougeL"].fmeasure
            tokens = prediction.split()
            distinct = len(set(tokens)) / len(tokens) if tokens else 0.0
            try:
                meteor = (
                    meteor_score([answer.split()], prediction.split())
                    if answer.split() and prediction.split()
                    else 0.0
                )
            except Exception:
                meteor = 0.0
            scores["bleu1"].append(bleu)
            scores["rouge_l"].append(rouge)
            scores["distinct1"].append(distinct)
            scores["meteor"].append(meteor)
        if scores["bleu1"]:
            sample_averages.append(
                {
                    name: round(sum(values) / len(values), 4)
                    for name, values in scores.items()
                }
            )
    overall = {
        name: round(
            sum(sample[name] for sample in sample_averages) / len(sample_averages),
            4,
        )
        if sample_averages
        else 0.0
        for name in ("bleu1", "rouge_l", "distinct1", "meteor")
    }
    return {
        "schema_version": "weathersyn-official-lexical-v1",
        "implementation": "algorithm-compatible with WeatherSyn score_bleu.py",
        "metrics": overall,
        "total_samples": len(sample_averages),
        "skipped_no_forecast_days": skipped_gold_days,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run WeatherSyn's official per-day lexical metric procedure"
    )
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = evaluate_official_lexical(args.predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
