"""The data structures shared by the checks and the reports."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import pandas as pd

from .config import Config


class AuditError(ValueError):
    """A problem with the input that the user can fix."""


class Severity(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"

    @property
    def rank(self) -> int:
        return {"high": 3, "medium": 2, "low": 1}[self.value]


@dataclass(frozen=True)
class Finding:
    check: str
    severity: Severity
    title: str
    detail: str
    advice: str
    columns: tuple[str, ...] = ()


@dataclass
class Context:
    """The prepared data that every check reads. Checks must not modify the frames."""

    df: pd.DataFrame
    kinds: dict[str, str]  # column -> "numeric", "datetime" or "text"
    config: Config
    target: str | None = None
    task: str | None = None  # "classification" or "regression"
    test: pd.DataFrame | None = None
    test_kinds: dict[str, str] = field(default_factory=dict)
    infinite: dict[str, int] = field(default_factory=dict)
    id_columns: list[str] = field(default_factory=list)

    @property
    def features(self) -> list[str]:
        return [c for c in self.df.columns if c != self.target]


@dataclass
class AuditReport:
    name: str
    rows: int
    columns: int
    target: str | None
    task: str | None
    test_name: str | None
    test_rows: int | None
    findings: list[Finding]
    profile: list[dict]
    class_counts: list[dict]
    target_scores: list[dict]
    score_name: str
    drift_scores: list[dict]
    skipped: list[str]
    notes: list[str]

    def count(self, severity: Severity) -> int:
        return sum(f.severity is severity for f in self.findings)

    def fails(self, fail_on: str) -> bool:
        if fail_on == "none":
            return False
        limit = Severity(fail_on).rank
        return any(f.severity.rank >= limit for f in self.findings)
