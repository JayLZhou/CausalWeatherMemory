from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Mapping

from .adapter import WeatherSynAdapter
from .working_graph import ReportEvidencePack


ClaimKey = tuple[int, str, str]


@dataclass(frozen=True)
class GeneratedClaimAudit:
    passed: bool
    predicted_claims: tuple[str, ...]
    supported_claims: tuple[str, ...]
    unsupported_claims: tuple[str, ...]
    missing_planned_claims: tuple[str, ...]

    def to_dict(self) -> dict:
        return asdict(self)


def _render(key: ClaimKey) -> str:
    return f"day{key[0]}:{key[1]}:{key[2]}"


def audit_generated_claims(
    report: str,
    pack: ReportEvidencePack,
    adapter: WeatherSynAdapter,
    initialization: datetime,
) -> GeneratedClaimAudit:
    extracted = adapter.extract_claims(report, "generated-audit", initialization)
    predicted: set[ClaimKey] = {
        (claim.horizon, claim.aspect, claim.label) for claim in extracted
    }
    planned: set[ClaimKey] = {
        (claim.horizon, claim.aspect, claim.label)
        for claim in pack.claims
        if claim.status == "accepted"
    }
    return _audit_sets(predicted, planned)


def audit_generated_claims_from_mapping(
    report: str,
    pack: Mapping,
    adapter: WeatherSynAdapter,
    initialization: datetime,
) -> GeneratedClaimAudit:
    extracted = adapter.extract_claims(report, "generated-audit", initialization)
    predicted: set[ClaimKey] = {
        (claim.horizon, claim.aspect, claim.label) for claim in extracted
    }
    planned: set[ClaimKey] = {
        (int(claim["horizon"]), str(claim["aspect"]), str(claim["label"]))
        for claim in pack.get("claims", [])
        if claim.get("status") == "accepted"
    }
    return _audit_sets(predicted, planned)


def _audit_sets(predicted: set[ClaimKey], planned: set[ClaimKey]) -> GeneratedClaimAudit:
    supported = predicted.intersection(planned)
    unsupported = predicted.difference(planned)
    missing = planned.difference(predicted)
    return GeneratedClaimAudit(
        passed=not unsupported,
        predicted_claims=tuple(sorted(_render(item) for item in predicted)),
        supported_claims=tuple(sorted(_render(item) for item in supported)),
        unsupported_claims=tuple(sorted(_render(item) for item in unsupported)),
        missing_planned_claims=tuple(sorted(_render(item) for item in missing)),
    )
