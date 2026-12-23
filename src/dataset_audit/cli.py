"""The dataset-audit command."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.text import Text

from .audit import run_audit
from .config import Config, ConfigError, example_config, load_config
from .load import read_table
from .model import AuditError
from .report import print_report, to_html, to_json

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Audit a tabular dataset for leakage, drift and quality problems before modelling.",
)


def _stop(message: str) -> typer.Exit:
    Console(stderr=True).print(Text(f"Error: {message}", style="red"), soft_wrap=True)
    return typer.Exit(2)


@app.command()
def run(
    data: Annotated[Path, typer.Argument(help="Training data: .csv, .tsv or .parquet")],
    target: Annotated[str | None, typer.Option("--target", "-t", help="Column to predict")] = None,
    test: Annotated[Path | None, typer.Option(help="Test data, to check for shift")] = None,
    html: Annotated[Path | None, typer.Option(help="Write an HTML report here")] = None,
    json: Annotated[Path | None, typer.Option(help="Write the results as JSON here")] = None,
    config: Annotated[Path | None, typer.Option("--config", "-c", help="TOML settings")] = None,
    task: Annotated[str | None, typer.Option(help="auto, classification or regression")] = None,
    ignore: Annotated[
        list[str] | None, typer.Option(help="Column to leave out. Can be repeated")
    ] = None,
    fail_on: Annotated[
        str | None,
        typer.Option(help="Exit with code 1 at this severity: none, high, medium or low"),
    ] = None,
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="No terminal report")] = False,
) -> None:
    """Audit DATA. Exits with 0 when done, 1 if --fail-on was reached, 2 on an error."""
    try:
        settings = load_config(config) if config else Config()
        given = {"target": target, "task": task, "fail_on": fail_on}
        given["ignore"] = tuple(ignore) if ignore else None
        settings = replace(settings, **{k: v for k, v in given.items() if v is not None})
        report = run_audit(
            read_table(data),
            settings,
            read_table(test) if test else None,
            name=data.name,
            test_name=test.name if test else None,
        )
    except (AuditError, ConfigError) as error:
        raise _stop(str(error)) from error

    if not quiet:
        print_report(report, Console())
    try:
        if html:
            html.write_text(to_html(report, settings.thresholds), encoding="utf-8")
        if json:
            json.write_text(to_json(report), encoding="utf-8")
    except OSError as error:
        raise _stop(f"can't write the report: {error}") from error
    if report.fails(settings.fail_on):
        raise typer.Exit(1)


@app.command("init-config")
def init_config(
    path: Annotated[Path, typer.Argument(help="Where to write it")] = Path("dataset-audit.toml"),
) -> None:
    """Write a config file with every setting at its default."""
    if path.exists():
        raise _stop(f"{path} already exists")
    path.write_text(example_config(), encoding="utf-8")
    typer.echo(f"Wrote {path}")
