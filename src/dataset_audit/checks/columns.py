"""Columns that carry no signal, or that look useful but aren't."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from ..load import as_numbers
from ..model import Context, Finding, Severity
from .text import names, percent, plural

ID_NAME = re.compile(r"(^|[\s_-])(id|uuid|guid|key|index|ref|reference)$", re.IGNORECASE)
MIN_ROWS_FOR_ID = 50


def find_id_columns(ctx: Context) -> list[str]:
    return [c for c in ctx.features if _is_id(c, ctx.df[c].dropna(), ctx.kinds[c])]


def _is_id(name: str, values: pd.Series, kind: str) -> bool:
    if len(values) < MIN_ROWS_FOR_ID or kind == "datetime":
        return False
    if values.nunique() / len(values) < 0.99:
        return False
    if kind == "text":
        return bool(values.str.count(r"\s").mean() < 2)  # otherwise it's free text
    if not (values % 1 == 0).all():
        return False
    # Whole numbers are often unique by chance, so ask for a row counter or a telling name.
    is_counter = values.max() - values.min() + 1 <= 1.01 * len(values)
    return bool(is_counter or _named_like_id(name))


def _named_like_id(name: str) -> bool:
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", name)  # customerId -> customer_Id
    return bool(ID_NAME.search(spaced))


def check(ctx: Context) -> list[Finding]:
    findings = []
    limits = ctx.config.thresholds
    for column in ctx.id_columns:
        findings.append(
            Finding(
                "columns",
                Severity.MEDIUM,
                f"{column} looks like an ID",
                f"{plural(ctx.df[column].nunique(), 'different value')} "
                f"in {plural(len(ctx.df), 'row')}.",
                "Drop it before training. A model can memorise it, and it means nothing for new "
                "rows.",
                (column,),
            )
        )

    varying = []
    for column in ctx.features:
        if column in ctx.id_columns:
            continue
        counts = ctx.df[column].value_counts(dropna=False)
        if len(counts) <= 1:
            findings.append(
                Finding(
                    "columns",
                    Severity.MEDIUM,
                    f"{column} never changes",
                    "Every row has the same value.",
                    "Drop it. If you expected it to vary, check how the file was filtered.",
                    (column,),
                )
            )
            continue
        varying.append(column)
        top_share = counts.iloc[0] / len(ctx.df)
        if top_share >= limits.near_constant:
            findings.append(
                Finding(
                    "columns",
                    Severity.LOW,
                    f"{column} almost never changes",
                    f"{percent(top_share)} of rows have the same value.",
                    "It may be a rare but useful flag. Otherwise drop it.",
                    (column,),
                )
            )
        levels = ctx.df[column].nunique()
        if ctx.kinds[column] == "text" and levels > limits.max_categories:
            findings.append(
                Finding(
                    "columns",
                    Severity.MEDIUM,
                    f"{column} has {levels:,} different text values",
                    "One-hot encoding it would add that many columns.",
                    "Group rare values, use target encoding inside cross-validation, or treat it "
                    "as text.",
                    (column,),
                )
            )

    for group in _same_information(ctx, varying):
        findings.append(
            Finding(
                "columns",
                Severity.LOW,
                f"{names(group)} carry the same information",
                "Each value in one always goes with the same value in the other.",
                "Keep one. Copies make linear models unstable and split feature importance.",
                tuple(group),
            )
        )
    return findings


def _same_information(ctx: Context, columns: list[str]) -> list[list[str]]:
    """Groups of columns that are copies, relabellings or linear rescalings of each other."""
    groups: list[list[str]] = []
    by_codes: dict[bytes, list[str]] = {}
    for column in columns:
        codes, levels = pd.factorize(ctx.df[column])
        # With nearly unique values, any two columns match one-to-one by accident.
        if len(levels) <= 0.5 * len(codes):
            by_codes.setdefault(codes.astype("int64").tobytes(), []).append(column)
    groups += [g for g in by_codes.values() if len(g) > 1]

    busy = [
        c
        for c in columns
        if ctx.kinds[c] != "text" and ctx.df[c].nunique() > 0.5 * len(ctx.df) and len(ctx.df) >= 10
    ]
    taken: set[str] = set()
    numbers = {c: as_numbers(ctx.df[c], ctx.kinds[c]) for c in busy}
    for i, first in enumerate(busy):
        if first in taken:
            continue
        group = [first]
        for second in busy[i + 1 :]:
            if second in taken or not (numbers[first].isna() == numbers[second].isna()).all():
                continue
            with np.errstate(all="ignore"):
                correlation = numbers[first].corr(numbers[second])
            if abs(correlation) > 0.999999:
                group.append(second)
        if len(group) > 1:
            taken.update(group)
            groups.append(group)
    return groups
