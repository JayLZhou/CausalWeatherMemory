from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta

from .working_graph import ReportEvidencePack


def build_report_prompt(pack: ReportEvidencePack) -> str:
    """Render a content-only evidence pack for any chat/VLM report composer."""

    accepted = [claim for claim in pack.claims if claim.status == "accepted"]
    uncertain = [claim for claim in pack.claims if claim.status == "uncertain"]
    by_day: dict[int, list] = defaultdict(list)
    for claim in accepted:
        by_day[claim.horizon].append(claim)

    initialization = datetime.fromisoformat(pack.timestamp)
    day_headers = {
        day: (
            (initialization + timedelta(days=day - 1)).strftime("%Y%m%d"),
            (initialization + timedelta(days=day - 1)).strftime("%A"),
        )
        for day in range(1, pack.max_horizon + 1)
    }
    lines = [
        "You are a meteorological report composer.",
        f"Write a concise {pack.max_horizon}-day forecast for {pack.city}.",
        f"Forecast initialization: {pack.timestamp}.",
        "Use only VERIFIED CLAIMS below. Do not copy facts from historical reports.",
        "Do not state UNCERTAIN OR REJECTED CLAIMS as facts. Preserve forecast-day order.",
        "Every sentence must be supported by at least one listed evidence reference.",
        "",
        "VERIFIED CLAIMS",
    ]
    if not accepted:
        lines.append("- None. State that the supplied evidence is insufficient for a specific forecast.")
    for day in range(1, pack.max_horizon + 1):
        date_text, weekday = day_headers[day]
        lines.append(f"Day {day} ({date_text}, {weekday}):")
        day_claims = by_day.get(day, [])
        if not day_claims:
            lines.append("  - No verified claim")
        for claim in day_claims:
            evidence = ", ".join(claim.evidence_refs) or "rule-only provenance"
            rules = " -> ".join(
                f"day{horizon}:{rule_id}"
                for horizon, rule_id in claim.rule_motifs
            )
            lines.append(
                f"  - [{claim.aspect}] {claim.label}; confidence={claim.score:.3f}; "
                f"causal={claim.causal_score:.3f}; episodic_prior={claim.episodic_prior:.3f}; "
                f"memory_support={claim.episodic_support_weight:.3f}; "
                f"memory_counter={claim.episodic_counter_weight:.3f}; "
                f"evidence={evidence}; causal_rules={rules}"
            )

    lines.extend(["", "UNCERTAIN CLAIMS (exclude from factual report)"])
    if not uncertain:
        lines.append("- None")
    for claim in uncertain:
        lines.append(
            f"- Day {claim.horizon} [{claim.aspect}] {claim.label}: {claim.reason}; "
            f"support={claim.score:.3f}, causal_counter={claim.counter_score:.3f}, "
            f"memory_support={claim.episodic_support_weight:.3f}, "
            f"memory_counter={claim.episodic_counter_weight:.3f}"
        )
    lines.extend(
        [
            "",
            "STRUCTURED HISTORICAL ANALOGUES (context only; never copy as current facts)",
        ]
    )
    if not pack.episode_analogues:
        lines.append("- None")
    for episode in pack.episode_analogues:
        lines.append(
            f"- {episode.episode_id}; similarity={episode.score:.3f}; "
            f"coverage={', '.join(episode.aspect_coverage)}; "
            f"claim_motif={', '.join(episode.claim_motif)}; "
            f"causal_mechanism={', '.join(episode.causal_mechanism_motif)}"
        )
    lines.extend(
        [
            "",
            "OUTPUT FORMAT",
            "Produce exactly these four headers, filling only the report text:",
        ]
    )
    for day in range(1, pack.max_horizon + 1):
        date_text, weekday = day_headers[day]
        lines.append(f"<<{date_text}, {weekday}>> Report: <supported forecast text>")
    return "\n".join(lines)
