"""Class imbalance."""

from __future__ import annotations

from ..model import Context, Finding, Severity
from .text import percent, plural


def class_counts(ctx: Context) -> list[dict]:
    if ctx.task != "classification":
        return []
    counts = ctx.df[ctx.target].value_counts()
    total = int(counts.sum())
    return [
        {"label": label_text(value), "rows": int(n), "share": n / total}
        for value, n in counts.items()
    ]


def label_text(value: object) -> str:
    return str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)


def check(ctx: Context) -> list[Finding]:
    classes = class_counts(ctx)
    if not classes:
        return []
    if len(classes) == 1:
        return [
            Finding(
                "balance",
                Severity.HIGH,
                "The target has only one class",
                f"Every row is {classes[0]['label']}, so there is nothing to learn.",
                "Check the filter or join that produced this file.",
                (ctx.target,),
            )
        ]
    limits = ctx.config.thresholds
    rarest, commonest = classes[-1], classes[0]
    if rarest["share"] >= limits.minority_medium:
        return []
    severity = Severity.HIGH if rarest["share"] < limits.minority_high else Severity.MEDIUM
    return [
        Finding(
            "balance",
            severity,
            f"Class {rarest['label']} is only {percent(rarest['share'])} of rows",
            f"{plural(rarest['rows'], 'row')}. Always predicting {commonest['label']} would score "
            f"{percent(commonest['share'])} accuracy.",
            "Don't judge the model on accuracy. Use precision and recall or PR-AUC, and stratify "
            "the split.",
            (ctx.target,),
        )
    ]
