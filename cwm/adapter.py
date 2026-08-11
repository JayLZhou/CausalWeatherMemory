from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from .schema import Claim, Episode, Evidence


SINGLE_LEVEL_VARIABLES = (
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_temperature",
    "land_sea_mask",
    "mean_sea_level_pressure",
    "sea_surface_temperature",
    "snow_depth",
    "surface_pressure",
    "total_cloud_cover",
    "total_column_water_vapour",
    "total_column_water",
    "total_precipitation_6hr",
)


@dataclass(frozen=True)
class AdaptedSample:
    episode: Episode
    evidence: tuple[Evidence, ...]
    claims: tuple[Claim, ...]


class WeatherSynAdapter:
    """Convert public WSInstruct JSON records into leak-resistant memory items."""

    report_block = re.compile(
        r"<<(\d{8}),\s*[A-Za-z]+>>\s*Report:\s*(.*?)(?=<<\d{8},|\Z)",
        re.DOTALL,
    )
    iso_timestamp = re.compile(r"-(\d{4}-\d{2}-\d{2}T\d{2})(?:\.[^.]+)?$")
    compact_timestamp = re.compile(
        r"[-_](\d{8})[_-](\d{2})(\d{2})?(?:\.[^.]+)?$"
    )

    def __init__(
        self,
        keyword_map: Mapping[str, Mapping[str, Sequence[str]]],
        allowed_years: frozenset[int] = frozenset(range(2017, 2022)),
    ) -> None:
        self.keyword_map = keyword_map
        self.allowed_years = allowed_years

    @classmethod
    def from_keyword_file(
        cls, path: str | Path, allowed_years: frozenset[int] = frozenset(range(2017, 2022))
    ) -> "WeatherSynAdapter":
        with Path(path).open(encoding="utf-8") as handle:
            return cls(json.load(handle), allowed_years=allowed_years)

    @staticmethod
    def _stable_id(prefix: str, *parts: object) -> str:
        payload = "|".join(str(part) for part in parts)
        return f"{prefix}:{hashlib.sha256(payload.encode()).hexdigest()[:16]}"

    @staticmethod
    def season_for(timestamp: datetime) -> str:
        if timestamp.month in {12, 1, 2}:
            return "winter"
        if timestamp.month in {3, 4, 5}:
            return "spring"
        if timestamp.month in {6, 7, 8}:
            return "summer"
        return "autumn"

    @classmethod
    def parse_image_filename(cls, image_path: str) -> tuple[str, str, datetime]:
        name = Path(image_path).name
        match = cls.iso_timestamp.search(name)
        if match:
            timestamp = datetime.strptime(match.group(1), "%Y-%m-%dT%H")
            stem = name[: match.start()]
        else:
            match = cls.compact_timestamp.search(name)
            if not match:
                raise ValueError(f"cannot parse WeatherSyn timestamp: {image_path}")
            date_text, hour, minute = match.groups()
            timestamp = datetime.strptime(
                date_text + hour + (minute or "00"), "%Y%m%d%H%M"
            )
            stem = name[: match.start()]

        for variable in sorted(SINGLE_LEVEL_VARIABLES, key=len, reverse=True):
            suffix = f"_{variable}"
            if stem.endswith(suffix):
                city = stem[: -len(suffix)]
                if city:
                    return city, variable, timestamp
        raise ValueError(f"cannot parse WeatherSyn city/variable: {image_path}")

    @staticmethod
    def _answer(sample: Mapping[str, Any]) -> str:
        for turn in sample.get("conversations", []):
            if turn.get("from") in {"gpt", "assistant"}:
                return str(turn.get("value", ""))
        return ""

    def extract_claims(self, report: str, episode_id: str, base_time: datetime) -> tuple[Claim, ...]:
        blocks = self.report_block.findall(report)
        day_texts: list[tuple[int, str]] = []
        if blocks:
            for date_text, text in blocks:
                report_date = datetime.strptime(date_text, "%Y%m%d")
                horizon = (report_date.date() - base_time.date()).days + 1
                if 1 <= horizon <= 4:
                    day_texts.append((horizon, text))
        else:
            day_texts.append((1, report))

        claims: list[Claim] = []
        seen: set[tuple[str, str, int]] = set()
        for horizon, text in day_texts:
            lowered = text.casefold()
            for aspect, labels in self.keyword_map.items():
                for label, phrases in labels.items():
                    if any(phrase.casefold() in lowered for phrase in phrases):
                        key = (aspect, label, horizon)
                        if key in seen:
                            continue
                        seen.add(key)
                        claim_id = self._stable_id("claim", episode_id, *key)
                        claims.append(
                            Claim(
                                id=claim_id,
                                episode_id=episode_id,
                                aspect=aspect,
                                label=label,
                                horizon=horizon,
                            )
                        )
        return tuple(claims)

    def extract_daily_forecast_annotations(
        self,
        sample: Mapping[str, Any],
        episode_id: str,
        base_time: datetime,
    ) -> tuple[tuple[Claim, ...], frozenset[tuple[int, str]]]:
        """Read official WSInstruct Day–Aspect coverage and structured labels.

        ``keyword_groups`` defines which label family was evaluated for a day. Its
        absence is deliberately not inferred from report prose, because an
        open-ended report can simply omit an aspect.
        """

        records = sample.get("daily_forecast")
        if records is None:
            return (), frozenset()
        if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
            raise ValueError("daily_forecast must be a list")

        label_to_aspect: dict[str, str] = {}
        for aspect, labels in self.keyword_map.items():
            for label in labels:
                existing = label_to_aspect.get(label)
                if existing is not None and existing != aspect:
                    raise ValueError(
                        f"WeatherSyn keyword {label!r} belongs to multiple aspects"
                    )
                label_to_aspect[label] = aspect

        claims: list[Claim] = []
        coverage: set[tuple[int, str]] = set()
        for index, record in enumerate(records):
            if not isinstance(record, Mapping):
                raise ValueError("daily_forecast entries must be objects")
            raw_date = record.get("date")
            if raw_date is None:
                horizon = index + 1
            else:
                try:
                    report_date = datetime.strptime(str(raw_date), "%Y%m%d")
                except ValueError as exc:
                    raise ValueError(
                        f"invalid daily_forecast date: {raw_date!r}"
                    ) from exc
                horizon = (report_date.date() - base_time.date()).days + 1
            if not 1 <= horizon <= 4:
                raise ValueError(
                    f"daily_forecast horizon must be in [1, 4], got {horizon}"
                )

            raw_groups = record.get("keyword_groups", [])
            if isinstance(raw_groups, str):
                raw_groups = [raw_groups]
            if not isinstance(raw_groups, Sequence) or isinstance(
                raw_groups, (str, bytes)
            ):
                raise ValueError("daily_forecast keyword_groups must be a list")
            groups = tuple(str(item) for item in raw_groups)
            unknown_groups = sorted(set(groups).difference(self.keyword_map))
            if unknown_groups:
                raise ValueError(
                    f"unknown daily_forecast keyword groups: {unknown_groups}"
                )
            coverage.update((horizon, group) for group in groups)

            raw_keywords = record.get("keywords", [])
            if isinstance(raw_keywords, str):
                raw_keywords = [raw_keywords]
            if not isinstance(raw_keywords, Sequence) or isinstance(
                raw_keywords, (str, bytes)
            ):
                raise ValueError("daily_forecast keywords must be a list")
            for raw_label in raw_keywords:
                label = str(raw_label)
                aspect = label_to_aspect.get(label)
                if aspect is None:
                    raise ValueError(
                        f"unknown daily_forecast keyword: {label!r}"
                    )
                if aspect not in groups:
                    raise ValueError(
                        f"daily_forecast keyword {label!r} is missing group {aspect!r}"
                    )
                claims.append(
                    Claim(
                        id=self._stable_id(
                            "claim", episode_id, aspect, label, horizon
                        ),
                        episode_id=episode_id,
                        aspect=aspect,
                        label=label,
                        horizon=horizon,
                    )
                )
        return tuple(claims), frozenset(coverage)

    def adapt(self, sample: Mapping[str, Any]) -> AdaptedSample:
        image_paths = sample.get("image", [])
        if isinstance(image_paths, str):
            image_paths = [image_paths]
        if not image_paths:
            raise ValueError("WeatherSyn sample has no images")

        parsed = [self.parse_image_filename(path) for path in image_paths]
        cities = {item[0] for item in parsed}
        timestamps = {item[2] for item in parsed}
        if len(cities) != 1 or len(timestamps) != 1:
            raise ValueError("all images in one sample must share city and timestamp")
        city = parsed[0][0]
        timestamp = parsed[0][2]
        if timestamp.year not in self.allowed_years:
            raise ValueError(f"year {timestamp.year} is outside the training-memory split")

        source_id = sample.get("id", "unknown")
        episode_id = self._stable_id("episode", source_id, city, timestamp.isoformat())
        evidence = tuple(
            Evidence(
                id=self._stable_id("evidence", episode_id, variable, path),
                episode_id=episode_id,
                city=city,
                timestamp=timestamp,
                variable=variable,
                source_path=str(path),
                summary=f"{variable} field available at initialization time",
            )
            for (_, variable, _), path in zip(parsed, image_paths)
        )
        report_claims = self.extract_claims(
            self._answer(sample), episode_id, timestamp
        )
        structured_claims, aspect_coverage = self.extract_daily_forecast_annotations(
            sample, episode_id, timestamp
        )
        claims_by_key = {
            (claim.horizon, claim.aspect, claim.label): claim
            for claim in (*report_claims, *structured_claims)
        }
        claims = tuple(
            claims_by_key[key]
            for key in sorted(claims_by_key)
        )
        digest = hashlib.sha256(self._answer(sample).encode()).hexdigest()
        causal_observations = frozenset(
            str(item.get("node_id", item)) if isinstance(item, Mapping) else str(item)
            for item in sample.get("causal_observations", [])
        )
        episode = Episode(
            id=episode_id,
            city=city,
            timestamp=timestamp,
            season=self.season_for(timestamp),
            evidence_ids=tuple(item.id for item in evidence),
            claim_ids=tuple(item.id for item in claims),
            observed_states=causal_observations
            or frozenset(f"available:{item.variable}" for item in evidence),
            report_digest=digest,
            region=str(sample.get("region", "")),
            regimes=frozenset(str(item) for item in sample.get("regimes", [])),
            aspect_coverage=aspect_coverage,
        )
        return AdaptedSample(episode=episode, evidence=evidence, claims=claims)
