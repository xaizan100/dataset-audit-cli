"""Repeated rows, and identical inputs with different answers."""

from __future__ import annotations

from ..model import Context, Finding, Severity
from .text import percent, plural


def check(ctx: Context) -> list[Finding]:
    findings = []
    rows = len(ctx.df)
    copies = int(ctx.df.duplicated().sum())
    if copies:
        share = copies / rows
        findings.append(
            Finding(
                "duplicates",
                Severity.MEDIUM if share >= 0.01 else Severity.LOW,
                f"{plural(copies, 'duplicate row')}",
                f"{percent(share)} of rows repeat an earlier row exactly.",
                "Check whether they are real repeats or a loading error. Deduplicate before "
                "splitting, or the same row can land in both train and test.",
            )
        )

    features = [c for c in ctx.features if c not in ctx.id_columns]
    if ctx.target and ctx.task == "classification" and features:
        labelled = ctx.df[ctx.df[ctx.target].notna()]
        distinct = labelled.drop_duplicates([*features, ctx.target])
        conflicting = distinct.duplicated(features, keep=False)
        if conflicting.any():
            keys = distinct.loc[conflicting, features].drop_duplicates()
            clash = len(labelled[features].merge(keys, how="inner", on=features))
            share = clash / len(labelled)
            findings.append(
                Finding(
                    "duplicates",
                    Severity.MEDIUM if share >= 0.01 else Severity.LOW,
                    "Identical rows have different targets",
                    f"{plural(clash, 'row')} ({percent(share)}) share every feature with a row "
                    f"that has a different {ctx.target}. No model can get all of these right.",
                    "Look for label errors or a missing feature that would separate them.",
                )
            )
    return findings
