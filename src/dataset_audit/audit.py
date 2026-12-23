"""Run every check and collect the results."""

from __future__ import annotations

import pandas as pd

from .checks import balance, columns, drift, duplicates, leakage, missing
from .config import CHECKS, Config
from .load import prepare
from .model import AuditError, AuditReport, Context


def run_audit(
    df: pd.DataFrame,
    config: Config | None = None,
    test: pd.DataFrame | None = None,
    name: str = "dataset",
    test_name: str | None = None,
) -> AuditReport:
    config = config or Config()
    ctx = _context(df, config, test)
    skipped, notes = _skipped(ctx), []
    active = [c for c in CHECKS if c not in skipped]

    findings, scores, shifts = [], [], []
    if "missing" in active:
        findings += missing.check(ctx)
    if "duplicates" in active:
        findings += duplicates.check(ctx)
    if "balance" in active:
        findings += balance.check(ctx)
    if "columns" in active:
        findings += columns.check(ctx)
    if "leakage" in active:
        sample = leakage.take_sample(ctx)
        scores = leakage.target_scores(ctx, sample)
        findings += leakage.check(ctx, sample, scores)
        if sample.sampled:
            notes.append(f"Leakage was checked on a random sample of {len(sample.df):,} rows.")
        if not scores:
            notes.append("Leakage wasn't scored: it needs 50 rows with a target, and a feature.")
    if "drift" in active:
        shifts = drift.drift_scores(ctx)
        findings += drift.check(ctx, shifts)

    findings.sort(key=lambda f: -f.severity.rank)
    return AuditReport(
        name=name,
        rows=len(ctx.df),
        columns=len(ctx.df.columns),
        target=ctx.target,
        task=ctx.task,
        test_name=(test_name or "test") if ctx.test is not None else None,
        test_rows=len(ctx.test) if ctx.test is not None else None,
        findings=findings,
        profile=_profile(ctx),
        class_counts=balance.class_counts(ctx),
        target_scores=scores,
        score_name="AUC" if ctx.task == "classification" else "R²",
        drift_scores=shifts,
        skipped=skipped,
        notes=notes,
    )


def _context(df: pd.DataFrame, config: Config, test: pd.DataFrame | None) -> Context:
    prepared, kinds, infinite = prepare(df)
    if config.target and config.target not in prepared.columns:
        raise AuditError(
            f"there's no column called {config.target!r}. "
            f"The columns are: {', '.join(prepared.columns)}"
        )
    if config.target in config.ignore:
        raise AuditError("the target can't also be ignored")
    unknown = [c for c in config.ignore if c not in prepared.columns]
    if unknown:
        raise AuditError(f"can't ignore columns that don't exist: {', '.join(unknown)}")
    prepared = prepared.drop(columns=list(config.ignore))
    if prepared.empty:
        raise AuditError("the dataset has no rows or no columns")

    ctx = Context(prepared, kinds, config, target=config.target, infinite=infinite)
    ctx.infinite = {c: n for c, n in infinite.items() if c in prepared.columns}
    if ctx.target:
        if prepared[ctx.target].isna().all():
            raise AuditError(f"the target column {ctx.target!r} is empty")
        ctx.task = _task(prepared[ctx.target], kinds[ctx.target], config.task)
    if test is not None:
        test_frame, ctx.test_kinds, _ = prepare(test)
        ctx.test = test_frame.drop(columns=[c for c in config.ignore if c in test_frame.columns])
    ctx.id_columns = columns.find_id_columns(ctx)
    return ctx


def _task(target: pd.Series, kind: str, requested: str) -> str:
    if requested == "regression" and kind != "numeric":
        raise AuditError("regression needs a numeric target")
    if requested != "auto":
        return requested
    if kind == "datetime":
        raise AuditError("the target is a date. Convert it to a number or a category first")
    values = target.dropna()
    few_whole_numbers = values.nunique() <= 20 and kind == "numeric" and (values % 1 == 0).all()
    return "classification" if kind == "text" or few_whole_numbers else "regression"


def _skipped(ctx: Context) -> list[str]:
    skipped = set(ctx.config.disable)
    if not ctx.target:
        skipped |= {"balance", "leakage"}
    if ctx.task == "regression":
        skipped.add("balance")
    if ctx.test is None:
        skipped.add("drift")
    return [c for c in CHECKS if c in skipped]


def _profile(ctx: Context) -> list[dict]:
    rows = []
    for column in ctx.df.columns:
        role = "target" if column == ctx.target else "ID" if column in ctx.id_columns else ""
        rows.append(
            {
                "column": column,
                "kind": ctx.kinds[column],
                "role": role,
                "missing": float(ctx.df[column].isna().mean()),
                "distinct": int(ctx.df[column].nunique()),
            }
        )
    return rows
