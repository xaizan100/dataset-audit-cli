"""Turn a report into terminal output, HTML or JSON."""

from __future__ import annotations

import json
from dataclasses import asdict

from jinja2 import Environment, PackageLoader
from rich.console import Console
from rich.table import Table
from rich.text import Text

from .config import Thresholds
from .model import AuditReport, Severity

STYLES = {Severity.HIGH: "bold red", Severity.MEDIUM: "yellow", Severity.LOW: "cyan"}
CHECK_NAMES = {
    "missing": "missing values",
    "duplicates": "duplicate rows",
    "balance": "class balance",
    "columns": "column quality",
    "leakage": "target leakage",
    "drift": "train/test shift",
}


def summary(report: AuditReport) -> str:
    counts = [f"{report.count(s)} {s.value}" for s in Severity]
    return ", ".join(counts)


def print_report(report: AuditReport, console: Console) -> None:
    # Column names and values come from the file, so they go in Text objects, which rich never
    # parses as markup.
    console.print(Text(report.name, style="bold"), soft_wrap=True)
    facts = f"{report.rows:,} rows, {report.columns} columns"
    if report.target:
        facts += f", target {report.target} ({report.task})"
    if report.test_rows is not None:
        facts += f", {report.test_rows:,} test rows"
    console.print(Text(facts))
    console.print()
    if report.findings:
        table = Table(show_lines=True, expand=False)
        table.add_column("Severity")
        table.add_column("Finding", ratio=2)
        table.add_column("Detail", ratio=3)
        for finding in report.findings:
            table.add_row(
                Text(finding.severity.value.upper(), style=STYLES[finding.severity]),
                Text(finding.title),
                Text(f"{finding.detail}\n{finding.advice}".strip()),
            )
        console.print(table)
    else:
        console.print(Text("No problems found by the checks that ran.", style="green"))
    console.print(Text(f"Findings: {summary(report)}", style="bold"))
    if report.skipped:
        console.print(Text(skipped_text(report), style="dim"))
    for note in report.notes:
        console.print(Text(note, style="dim"))


def skipped_text(report: AuditReport) -> str:
    return "Not checked: " + ", ".join(CHECK_NAMES[c] for c in report.skipped) + "."


def to_json(report: AuditReport) -> str:
    return json.dumps(asdict(report), indent=2, ensure_ascii=False)


def to_html(report: AuditReport, thresholds: Thresholds | None = None, note: str = "") -> str:
    # Autoescape is on because column names and values are untrusted text.
    environment = Environment(
        loader=PackageLoader("dataset_audit"), autoescape=True, trim_blocks=True, lstrip_blocks=True
    )
    limits = thresholds or Thresholds()
    is_auc = report.score_name == "AUC"
    return environment.get_template("report.html.j2").render(
        report=report,
        note=note,
        severities=list(Severity),
        check_names=CHECK_NAMES,
        skipped=skipped_text(report) if report.skipped else "",
        score_floor=0.5 if is_auc else 0.0,
        score_limit=limits.leak_auc_medium if is_auc else limits.leak_r2_medium,
        psi_limit=limits.psi_medium,
        missing=sorted(
            (r for r in report.profile if r["missing"] > 0), key=lambda r: -r["missing"]
        )[:15],
    )
