"""Differences between the training and test files."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..load import as_numbers
from ..model import Context, Finding, Severity
from ..stats import psi, psi_noise
from .balance import label_text
from .text import names, percent, plural

MAX_LEVELS = 20


def drift_scores(ctx: Context) -> list[dict]:
    """PSI for each comparable column, with the level that sampling noise could reach."""
    if ctx.test is None or ctx.test.empty:
        return []
    results = []
    for column in ctx.df.columns:
        if column in ctx.id_columns or ctx.test_kinds.get(column) != ctx.kinds[column]:
            continue
        if ctx.kinds[column] == "datetime":
            continue  # dates are compared by range instead
        is_label = column == ctx.target and ctx.task == "classification"
        if is_label and not ctx.test[column].isin(ctx.df[column].dropna().unique()).any():
            continue  # the labels themselves don't match, which is reported separately
        train, test = _histograms(ctx.df[column], ctx.test[column], ctx.kinds[column])
        if len(train) < 2:
            score, noise = 0.0, 0.0
        else:
            score = psi(train, test)
            noise = psi_noise(len(train), len(ctx.df), len(ctx.test))
        results.append({"column": column, "score": score, "noise": noise})
    return sorted(results, key=lambda r: -r["score"])


def _histograms(train: pd.Series, test: pd.Series, kind: str) -> tuple[np.ndarray, np.ndarray]:
    if kind == "numeric" and pd.concat([train, test]).nunique() > MAX_LEVELS:
        edges = np.unique(train.dropna().quantile(np.linspace(0, 1, 11)[1:-1]))
        counts = [
            np.append(
                np.bincount(
                    np.searchsorted(edges, s.dropna().to_numpy(), side="left"),
                    minlength=len(edges) + 1,
                ),
                s.isna().sum(),
            )
            for s in (train, test)
        ]
    else:
        levels = train.value_counts().index[:MAX_LEVELS]
        if kind == "numeric":
            levels = levels.union(test.dropna().unique())
        counts = []
        for s in (train, test):
            known = s.value_counts().reindex(levels, fill_value=0).to_numpy()
            gaps = int(s.isna().sum())
            counts.append(np.array([*known, len(s) - known.sum() - gaps, gaps]))
    used = (counts[0] + counts[1]) > 0
    return counts[0][used].astype(float), counts[1][used].astype(float)


def check(ctx: Context, scores: list[dict]) -> list[Finding]:
    if ctx.test is None:
        return []
    if ctx.test.empty:
        return [
            Finding("drift", Severity.HIGH, "The test file has no rows", "", "Check the split.")
        ]
    findings = _schema(ctx)
    limits = ctx.config.thresholds
    for row in scores:
        if row["score"] < max(limits.psi_medium, row["noise"]):
            continue
        column = row["column"]
        findings.append(
            Finding(
                "drift",
                Severity.HIGH if row["score"] >= limits.psi_high else Severity.MEDIUM,
                f"{column} is distributed differently in the test file",
                f"PSI {row['score']:.2f}. {_example(ctx, column)}",
                "Test scores will mix model quality with this shift. Check how the split was made.",
                (column,),
            )
        )
    findings += _unseen(ctx)
    findings += _dates(ctx)
    findings += _shared_rows(ctx)
    return findings


def _example(ctx: Context, column: str) -> str:
    train, test = ctx.df[column], ctx.test[column]
    if ctx.kinds[column] == "numeric":
        return f"The mean goes from {train.mean():.4g} to {test.mean():.4g}."
    before = train.value_counts(normalize=True)
    after = test.value_counts(normalize=True)
    change = after.sub(before, fill_value=0)
    if change.empty:
        return "One of the files has no values."
    value = change.abs().idxmax()
    return (
        f"{value} goes from {percent(before.get(value, 0))} to "
        f"{percent(after.get(value, 0))} of rows."
    )


def _schema(ctx: Context) -> list[Finding]:
    findings = []
    lost = [c for c in ctx.df.columns if c not in ctx.test.columns and c != ctx.target]
    extra = [c for c in ctx.test.columns if c not in ctx.df.columns]
    if lost:
        findings.append(
            Finding(
                "drift",
                Severity.HIGH,
                f"The test file is missing {names(lost)}",
                "A model trained on them can't run on the test file.",
                "Check for renamed columns.",
                tuple(lost),
            )
        )
    if extra:
        findings.append(
            Finding(
                "drift",
                Severity.LOW,
                f"The test file has extra columns: {names(extra)}",
                "They aren't in the training file.",
                "Check for renamed columns.",
                tuple(extra),
            )
        )
    for column in ctx.df.columns:
        train_kind, test_kind = ctx.kinds[column], ctx.test_kinds.get(column)
        empty = test_kind and (ctx.test[column].isna().all() or ctx.df[column].isna().all())
        if test_kind and test_kind != train_kind and not empty:
            findings.append(
                Finding(
                    "drift",
                    Severity.HIGH,
                    f"{column} is {train_kind} in one file and {test_kind} in the other",
                    "So its distributions weren't compared.",
                    "Look for stray text in a numeric column, or a different format.",
                    (column,),
                )
            )
    return findings


def _unseen(ctx: Context) -> list[Finding]:
    findings = []
    for column in ctx.df.columns:
        is_target = column == ctx.target and ctx.task == "classification"
        if column in ctx.id_columns or ctx.test_kinds.get(column) != ctx.kinds[column]:
            continue
        if ctx.kinds[column] != "text" and not is_target:
            continue
        test = ctx.test[column].dropna()
        new = test[~test.isin(ctx.df[column].dropna().unique())]
        if new.empty:
            continue
        share = len(new) / len(ctx.test)
        examples = [label_text(v) for v in new.value_counts().index]
        if is_target:
            severity = Severity.HIGH
            advice = "Fix the labels, or every one of these rows will be scored as wrong."
        else:
            severity = Severity.MEDIUM if share >= 0.01 else Severity.LOW
            advice = "Make sure the encoder can handle unknown values."
        findings.append(
            Finding(
                "drift",
                severity,
                f"{column} has values the training file never had",
                f"{names(examples)}, in {plural(len(new), 'test row')} ({percent(share)}).",
                advice,
                (column,),
            )
        )
    return findings


def _dates(ctx: Context) -> list[Finding]:
    findings = []
    for column in ctx.features:
        if ctx.kinds[column] != "datetime" or ctx.test_kinds.get(column) != "datetime":
            continue
        train = as_numbers(ctx.df[column], "datetime").dropna()
        test = as_numbers(ctx.test[column], "datetime").dropna()
        if train.empty or test.empty:
            continue
        spans = [
            f"{pd.Timestamp(s.min(), unit='s').date()} to {pd.Timestamp(s.max(), unit='s').date()}"
            for s in (train, test)
        ]
        detail = f"Train covers {spans[0]}, test covers {spans[1]}."
        if test.min() > train.max():
            title = f"The test file comes after the training file in {column}"
            severity = Severity.LOW
            advice = "Good for forecasting. Expect other columns to shift with the seasons."
        elif test.min() < train.max() and test.max() < train.min():
            title = f"The test file comes before the training file in {column}"
            severity = Severity.HIGH
            advice = "The model would be trained on the future. Swap the split around."
        else:
            continue
        findings.append(Finding("drift", severity, title, detail, advice, (column,)))
    return findings


def _shared_rows(ctx: Context) -> list[Finding]:
    shared = [
        c for c in ctx.features if c in ctx.test.columns and ctx.test_kinds[c] == ctx.kinds[c]
    ]
    usable = [c for c in shared if c not in ctx.id_columns]
    if not usable:
        return []
    train = pd.util.hash_pandas_object(ctx.df[usable], index=False)
    test = pd.util.hash_pandas_object(ctx.test[usable], index=False)
    overlap = int(test.isin(train).sum())
    if not overlap:
        return []
    share = overlap / len(test)
    severity = Severity.LOW
    if share >= 0.01:
        severity = Severity.HIGH if share >= 0.10 else Severity.MEDIUM
    return [
        Finding(
            "drift",
            severity,
            f"{plural(overlap, 'test row')} also in the training file",
            f"{percent(share)} of test rows match a training row on every feature"
            + (", ignoring ID columns." if len(usable) < len(shared) else "."),
            "The model has already seen these, so they inflate the test score. Remove them, "
            "unless the features are so coarse that matches are natural.",
        )
    ]
