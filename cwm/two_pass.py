from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from typing import Iterable, Mapping, Protocol, Sequence

from .composer import build_report_prompt
from .adapter import WeatherSynAdapter
from .generation_audit import GeneratedClaimAudit, audit_generated_claims
from .memory import CausalMemory
from .observation_encoder import build_observation_prompt, parse_observation_response
from .schema import ObservationSeed, QueryContext
from .working_graph import AblationConfig, DynamicReportGraphBuilder, ReportEvidencePack


class MultimodalGenerator(Protocol):
    def generate(self, prompt: str, image_paths: Sequence[str], stage: str) -> str: ...


@dataclass(frozen=True)
class TwoPassResult:
    observations: tuple[ObservationSeed, ...]
    evidence_pack: ReportEvidencePack
    report_prompt: str
    report: str
    report_attempts: int
    generated_claim_audit: GeneratedClaimAudit | None

    def to_dict(self) -> dict:
        return {
            "observations": [asdict(item) for item in self.observations],
            "evidence_pack": self.evidence_pack.to_dict(),
            "report_prompt": self.report_prompt,
            "report": self.report,
            "report_attempts": self.report_attempts,
            "generated_claim_audit": self.generated_claim_audit.to_dict()
            if self.generated_claim_audit
            else None,
        }


report_block = re.compile(
    r"<<(\d{8}),\s*([A-Za-z]+)>>\s*Report:\s*(.*?)(?=<<\d{8},|\Z)",
    re.DOTALL,
)


def validate_weather_report(
    report: str,
    initialization: datetime,
    max_horizon: int = 4,
) -> tuple[str, ...]:
    matches = report_block.findall(report)
    errors: list[str] = []
    if len(matches) != max_horizon:
        errors.append(f"expected {max_horizon} report blocks, found {len(matches)}")
        return tuple(errors)
    for index, (actual_date, actual_weekday, text) in enumerate(matches):
        expected = initialization + timedelta(days=index)
        expected_date = expected.strftime("%Y%m%d")
        expected_weekday = expected.strftime("%A")
        if actual_date != expected_date:
            errors.append(f"block {index + 1}: expected date {expected_date}, found {actual_date}")
        if actual_weekday != expected_weekday:
            errors.append(
                f"block {index + 1}: expected weekday {expected_weekday}, found {actual_weekday}"
            )
        if not text.strip():
            errors.append(f"block {index + 1}: report text is empty")
    return tuple(errors)


class TwoPassWeatherPipeline:
    def __init__(
        self,
        memory: CausalMemory,
        backend: MultimodalGenerator,
        ablation: AblationConfig = AblationConfig(),
        episode_exclusion_days: int = 0,
        episode_exclusion_scope: str = "same_city",
        expansion_budget: int = 128,
    ) -> None:
        self.memory = memory
        self.backend = backend
        self.ablation = ablation
        self.episode_exclusion_days = episode_exclusion_days
        self.episode_exclusion_scope = episode_exclusion_scope
        self.expansion_budget = expansion_budget

    def run(
        self,
        image_paths: Sequence[str],
        city: str,
        initialization: datetime,
        season: str,
        original_question: str,
        region: str = "",
        regimes: frozenset[str] = frozenset(),
        max_horizon: int = 4,
        controlled_aspects: set[str] | Mapping[int, Iterable[str]] | None = None,
        max_report_attempts: int = 3,
        claim_adapter: WeatherSynAdapter | None = None,
        cached_observations: Sequence[ObservationSeed] | None = None,
    ) -> TwoPassResult:
        if not image_paths:
            raise ValueError("two-pass pipeline requires WeatherSyn images")
        if cached_observations is None:
            observation_prompt = build_observation_prompt(
                self.memory, image_paths, max_horizon=max_horizon
            )
            raw_observations = self.backend.generate(
                observation_prompt, image_paths, stage="observation"
            )
            observations = parse_observation_response(
                raw_observations, self.memory, allowed_evidence=image_paths
            )
        else:
            observations = tuple(cached_observations)
        query = QueryContext(
            city=city,
            timestamp=initialization,
            season=season,
            horizon=max_horizon,
            region=region,
            regimes=regimes,
            observed_states=frozenset(item.node_id for item in observations),
        )
        pack = DynamicReportGraphBuilder(self.memory).build(
            query,
            observations,
            controlled_aspects=controlled_aspects,
            ablation=self.ablation,
            episode_exclusion_days=self.episode_exclusion_days,
            episode_exclusion_scope=self.episode_exclusion_scope,
            expansion_budget=self.expansion_budget,
        )
        base_prompt = original_question + "\n\n<CAUSAL_MEMORY>\n" + build_report_prompt(pack) + "\n</CAUSAL_MEMORY>"

        report = ""
        errors: tuple[str, ...] = ()
        generated_audit: GeneratedClaimAudit | None = None
        attempts = 0
        for attempts in range(1, max_report_attempts + 1):
            correction = ""
            if errors:
                correction = (
                    "\n\nYour previous output failed deterministic validation:\n- "
                    + "\n- ".join(errors)
                    + "\nRegenerate all report blocks with the exact required headers."
                )
            report = self.backend.generate(
                base_prompt + correction, image_paths, stage="report"
            )
            errors = validate_weather_report(report, initialization, max_horizon=max_horizon)
            if not errors and claim_adapter is not None:
                generated_audit = audit_generated_claims(
                    report, pack, claim_adapter, initialization
                )
                if not generated_audit.passed:
                    errors = tuple(
                        "unsupported generated claim: " + claim
                        for claim in generated_audit.unsupported_claims
                    )
            if not errors:
                break
        if errors:
            raise ValueError(
                f"report failed validation after {attempts} attempts: {'; '.join(errors)}"
            )
        return TwoPassResult(
            observations=observations,
            evidence_pack=pack,
            report_prompt=base_prompt,
            report=report,
            report_attempts=attempts,
            generated_claim_audit=generated_audit,
        )
