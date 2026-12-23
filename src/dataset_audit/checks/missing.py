"""Missing values, including ones written as ordinary-looking data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..model import Context, Finding, Severity
from .text import number, percent, plural

TOKENS = {"", "?", "-", "--", ".", "unknown", "missing", "not available", "not known", "tbc", "tbd"}
SENTINELS = (-99999, -9999, -999, -99, 999, 9999, 99999, 999999)


def check(ctx: Context) -> list[Finding]:
    findings = []
    limits = ctx.config.thresholds
    rows = len(ctx.df)
    for column in ctx.df.columns:
        series = ctx.df[column]
        gaps = int(series.isna().sum()) - ctx.infinite.get(column, 0)
        if gaps:
            share = gaps / rows
            severity = Severity.LOW
            if share >= limits.missing_high or column == ctx.target:
                severity = Severity.HIGH
            elif share >= limits.missing_medium:
                severity = Severity.MEDIUM
            is_target = column == ctx.target
            findings.append(
                Finding(
                    "missing",
                    severity,
                    f"{column} is {percent(share)} missing",
                    f"{plural(gaps, 'row')} of {rows:,} have no value."
                    + (" It's the target, so the other checks skip those rows." * is_target),
                    "Find out why the target is missing before dropping those rows."
                    if is_target
                    else "Decide whether to impute, add a was-missing flag, or drop the column.",
                    (column,),
                )
            )
        if column in ctx.infinite:
            findings.append(
                Finding(
                    "missing",
                    Severity.MEDIUM,
                    f"{column} contains infinite values",
                    f"{plural(ctx.infinite[column], 'row')}. They are treated as missing here.",
                    "Usually a division by zero upstream. Fix it at the source.",
                    (column,),
                )
            )
        disguised = _tokens(series) if ctx.kinds[column] == "text" else []
        if ctx.kinds[column] == "numeric":
            disguised = _sentinels(series)
        if disguised:
            count = sum(n for _, n in disguised)
            shown = ", ".join(f"{value!r}" if value == "" else value for value, _ in disguised)
            findings.append(
                Finding(
                    "missing",
                    Severity.MEDIUM,
                    f"{column} may hide missing values as {shown}",
                    f"{plural(count, 'row')} ({percent(count / rows)}).",
                    "If these mean 'no value', convert them to real missing values when loading.",
                    (column,),
                )
            )
    return findings


def _tokens(series: pd.Series) -> list[tuple[str, int]]:
    counts = series.value_counts()
    return [(v, int(n)) for v, n in counts.items() if v.lower() in TOKENS]


def _sentinels(series: pd.Series) -> list[tuple[str, int]]:
    """Placeholder numbers such as -999 that sit far outside the rest of the column."""
    found = []
    for value in SENTINELS:
        matches = series == value
        count = int(matches.sum())
        if count < 5:
            continue
        rest = series[~matches].dropna()
        if rest.empty:
            continue
        low, high = float(rest.min()), float(rest.max())
        gap = low - value if value < low else value - high
        if gap > 0.5 * max(high - low, float(np.finfo(float).eps)):
            found.append((number(value), count))
    return found
