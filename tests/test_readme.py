"""The numbers in the README must match the committed results."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_open_dataset_table():
    for key, title in (("ai4i", "AI4I 2020"), ("bike", "Bike Sharing"), ("adult", "Adult")):
        report = json.loads((ROOT / "site" / f"{key}.json").read_text(encoding="utf-8"))
        line = next(row for row in README.splitlines() if row.startswith(f"| [{title}]"))
        levels = [f["severity"] for f in report["findings"]]
        counts = " | ".join(str(levels.count(s)) for s in ("high", "medium", "low"))
        assert f"| {counts} |" in line
        assert f"{report['rows']:,}" in line


def test_synthetic_tables():
    results = json.loads((ROOT / "docs" / "validation.json").read_text(encoding="utf-8"))
    plain = README.replace("**", "")
    assert results["planted_runs"] == 100  # so counts are percentages
    for row in results["leaks"]:
        assert f"| {row['leak']} | {row['found']}% | {row['correlation']}% |" in plain
    for row in results["shifts"]:
        assert f"| {row['shift_sd']:g} SD | {row['found']}% |" in plain
    assert results["clean_runs_with_an_alarm"] == 0
    assert f"none of {results['clean_runs']} clean datasets" in plain
