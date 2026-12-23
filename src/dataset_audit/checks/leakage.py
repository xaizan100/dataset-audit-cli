"""Target leakage: columns that wouldn't be known, or wouldn't exist, at prediction time.

Statistics can't prove a leak. These checks find columns that are suspiciously good and say why, so
a person can decide. Three kinds are covered:

1. A column that predicts the target almost perfectly on its own.
2. A few values of a column that give the target away, though its overall score looks ordinary.
3. A numeric target that is an exact linear combination of other columns.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..load import as_numbers
from ..model import Context, Finding, Severity
from ..stats import (
    assign_folds,
    auc,
    out_of_fold_means,
    r_squared,
    to_codes,
    wilson_lower,
)
from .balance import label_text
from .text import names, number, percent, plural

ASK = "Ask when this value is recorded. If it's after the outcome, or derived from it, drop it."
MIN_CLASS_ROWS = 10


@dataclass
class Sample:
    """The rows with a target, possibly sampled down."""

    df: pd.DataFrame
    y: pd.Series
    sampled: bool


def take_sample(ctx: Context) -> Sample:
    df = ctx.df[ctx.df[ctx.target].notna()]
    limit = int(ctx.config.thresholds.leakage_max_rows)
    sampled = len(df) > limit
    if sampled:
        df = df.sample(limit, random_state=0)
    df = df.reset_index(drop=True)
    return Sample(df, df[ctx.target], sampled)


def target_scores(ctx: Context, sample: Sample) -> list[dict]:
    """How well each column predicts the target alone: AUC, or R-squared for regression."""
    columns = [c for c in ctx.features if c not in ctx.id_columns]
    if len(sample.df) < 50 or not columns:
        return []
    if ctx.task == "classification":
        score = _classification_scorer(ctx, sample)
    else:
        score = _regression_scorer(ctx, sample)
    results = [{"column": c, "score": score(c)} for c in columns]
    return sorted(results, key=lambda r: -r["score"])


def _classification_scorer(ctx: Context, sample: Sample):
    labels, classes = pd.factorize(sample.y)
    sizes = np.bincount(labels)
    usable = [i for i in range(len(classes)) if sizes[i] >= MIN_CLASS_ROWS]
    if len(classes) == 2:
        usable = usable[:1]  # the second class would give the same number
    folds = assign_folds(labels)

    def score(column: str) -> float:
        series, kind = sample.df[column], ctx.kinds[column]
        codes = to_codes(series, kind)
        raw = None
        if kind != "text":
            numbers = as_numbers(series, kind)
            raw = numbers.fillna(numbers.median()).to_numpy() if numbers.notna().any() else None
        per_class = []
        for index in usable:
            positive = labels == index
            best = auc(out_of_fold_means(codes, positive.astype(float), folds), positive)
            if raw is not None:  # finer than the bins when the relationship is monotonic
                ordered = auc(raw, positive)
                best = max(best, ordered, 1 - ordered)
            per_class.append(best)
        return max(0.5, float(np.mean(per_class))) if per_class else 0.5

    return score


def _regression_scorer(ctx: Context, sample: Sample):
    y = as_numbers(sample.y, "numeric").to_numpy()
    folds = assign_folds(np.zeros(len(y), dtype=int))

    def score(column: str) -> float:
        series, kind = sample.df[column], ctx.kinds[column]
        best = r_squared(out_of_fold_means(to_codes(series, kind), y, folds), y)
        if kind != "text":
            numbers = as_numbers(series, kind)
            if numbers.nunique() > 1 and np.ptp(y) > 0:
                filled = numbers.fillna(numbers.mean()).to_numpy()
                best = max(best, float(np.corrcoef(filled, y)[0, 1] ** 2))
        return max(0.0, best)

    return score


def check(ctx: Context, sample: Sample, scores: list[dict]) -> list[Finding]:
    if not scores:
        return []
    limits = ctx.config.thresholds
    is_classification = ctx.task == "classification"
    medium = limits.leak_auc_medium if is_classification else limits.leak_r2_medium
    high = limits.leak_auc_high if is_classification else limits.leak_r2_high
    metric = "AUC" if is_classification else "R²"
    findings, certain = [], set()
    for row in scores:
        if row["score"] < medium:
            continue
        severe = row["score"] >= high
        if severe:
            certain.add(row["column"])
        findings.append(
            Finding(
                "leakage",
                Severity.HIGH if severe else Severity.MEDIUM,
                f"{row['column']} predicts {ctx.target} "
                + ("almost perfectly" if severe else "suspiciously well"),
                f"On its own it scores {metric} {row['score']:.3f}.",
                ASK,
                (row["column"],),
            )
        )
    if is_classification:
        for row in scores:
            if row["column"] not in certain:
                findings += _giveaways(ctx, sample, row["column"])
    else:
        findings += _linear_combination(ctx, sample, certain)
    return findings


def _giveaways(ctx: Context, sample: Sample, column: str) -> list[Finding]:
    """Values that nearly always come with one class, when that class is in the minority."""
    limits = ctx.config.thresholds
    labels, classes = pd.factorize(sample.y)
    base = np.bincount(labels) / len(labels)
    series, kind = sample.df[column], ctx.kinds[column]
    values = series if kind == "text" else as_numbers(series, kind)

    groupings = [pd.factorize(values, use_na_sentinel=False)[0]]
    if kind != "text" and values.nunique() > 20:
        groupings.append(to_codes(series, kind))

    best = None
    for codes in groupings:
        table = np.zeros((codes.max() + 1, len(classes)), dtype=int)
        np.add.at(table, (codes, labels), 1)
        totals = table.sum(axis=1)
        for index in np.flatnonzero(base <= 0.5):
            hits = table[:, index]
            pure = (totals >= limits.giveaway_min_rows) & (hits >= limits.giveaway_purity * totals)
            chosen = [g for g in np.flatnonzero(pure) if wilson_lower(hits[g], totals[g]) >= 0.8]
            if not chosen:
                continue
            caught = int(hits[chosen].sum())
            coverage = caught / int((labels == index).sum())
            if best is None or coverage > best[0]:
                rows = int(totals[chosen].sum())
                biggest = max(chosen, key=lambda g: totals[g])
                example = values[codes == biggest]
                best = (coverage, caught, rows, len(chosen), example, index)
    if best is None:
        return []
    coverage, caught, rows, groups, example, index = best
    label = label_text(classes[index])
    more = f" (and {plural(groups - 1, 'other value')})" if groups > 1 else ""
    return [
        Finding(
            "leakage",
            Severity.HIGH if coverage >= 0.25 else Severity.MEDIUM,
            f"Some values of {column} give {ctx.target} away",
            f"When {column} is {_describe(example, kind)}{more}, {ctx.target} is {label} in "
            f"{caught:,} of {plural(rows, 'row')}, against {percent(base[index])} overall. That "
            f"covers {percent(coverage)} of the rows where {ctx.target} is {label}.",
            ASK + " It could also be a genuine rule.",
            (column,),
        )
    ]


def _describe(example: pd.Series, kind: str) -> str:
    if example.isna().all():
        return "missing"
    low, high = example.min(), example.max()
    if kind == "text":
        return str(low)
    if kind == "datetime":
        return f"between {pd.Timestamp(low, unit='s')} and {pd.Timestamp(high, unit='s')}"
    return number(low) if low == high else f"between {number(low)} and {number(high)}"


def _linear_combination(ctx: Context, sample: Sample, certain: set[str]) -> list[Finding]:
    """Is the target an exact sum of other columns, such as total = online + in-store?"""
    columns = [
        c
        for c in ctx.features
        if ctx.kinds[c] == "numeric"
        and c not in ctx.id_columns
        and c not in certain
        and sample.df[c].nunique() > 1
    ][:200]
    rows = sample.df[columns].notna().all(axis=1)
    if len(columns) < 2 or rows.sum() < max(50, 10 * len(columns)):
        return []
    x = sample.df.loc[rows, columns].to_numpy()
    y = sample.y[rows].to_numpy(dtype=float)
    spread = x.std(axis=0)
    if y.std() == 0 or (spread == 0).any():
        return []

    def fit(keep: list[int]) -> tuple[float, np.ndarray]:
        scaled = (x[:, keep] - x[:, keep].mean(axis=0)) / spread[keep]
        weights, *_ = np.linalg.lstsq(scaled, y - y.mean(), rcond=None)
        return r_squared(scaled @ weights + y.mean(), y), weights

    exact = 0.99999
    keep = list(range(len(columns)))
    quality, weights = fit(keep)
    if quality < exact:
        return []
    for index in [keep[i] for i in np.argsort(np.abs(weights))]:
        fewer = [k for k in keep if k != index]
        if fewer and fit(fewer)[0] >= exact:
            keep = fewer
    if len(keep) < 2:
        return []
    _, weights = fit(keep)
    constant = y.mean() - float((weights / spread[keep]) @ x[:, keep].mean(axis=0))
    if abs(constant) < 1e-6 * y.std():
        constant = 0.0
    used = [columns[k] for k in keep]
    terms = [f"{w / spread[k]:.3g} * {columns[k]}" for w, k in zip(weights, keep, strict=True)]
    return [
        Finding(
            "leakage",
            Severity.HIGH,
            f"{ctx.target} can be calculated from {names(used)}",
            f"{ctx.target} = {' + '.join(terms[:6])}"
            + (" + ..." if len(terms) > 6 else "")
            + (f" + {constant:.3g}" if constant else "")
            + " matches almost exactly.",
            "If these are parts of the target, they won't be known when you predict. Drop them.",
            tuple(used),
        )
    ]
