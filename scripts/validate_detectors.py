"""Measure false alarms and detection rates on synthetic data with known answers.

python scripts/validate_detectors.py    writes docs/validation.json and prints the tables
"""

from __future__ import annotations

import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from dataset_audit import Config, Severity, run_audit

OUT = Path(__file__).resolve().parents[1] / "docs" / "validation.json"
ROWS, TEST_ROWS = 2000, 1000
CLEAN_RUNS, PLANTED_RUNS = 200, 100


def clean(rng: np.random.Generator, rows: int) -> pd.DataFrame:
    """Eight ordinary features. Two really do help to predict y, which is about 20% positive."""
    df = pd.DataFrame(rng.normal(size=(rows, 5)), columns=[f"n{i}" for i in range(5)])
    df["c_small"] = rng.choice(list("abc"), rows, p=[0.6, 0.3, 0.1])
    df["c_medium"] = rng.choice([f"v{i}" for i in range(12)], rows)
    df["c_large"] = rng.choice([f"w{i}" for i in range(40)], rows)
    signal = -1.9 + df["n0"] + 0.8 * (df["c_small"] == "b")
    df["y"] = (rng.random(rows) < 1 / (1 + np.exp(-signal))).astype(int)
    return df


def flipped_copy(rate: float):
    def plant(df, rng):
        df["leak"] = np.where(rng.random(len(df)) < rate, 1 - df["y"], df["y"])

    return plant


def noisy_number(noise: float):
    def plant(df, rng):
        df["leak"] = df["y"] + rng.normal(scale=noise, size=len(df))

    return plant


def partial_flag(coverage: float):
    """A flag that is only ever set for positives, and only for some of them."""

    def plant(df, rng):
        df["leak"] = ((df["y"] == 1) & (rng.random(len(df)) < coverage)).astype(int)

    return plant


LEAKS = {
    "Exact copy of the target": flipped_copy(0),
    "Copy with 1% of rows wrong": flipped_copy(0.01),
    "Copy with 5% of rows wrong": flipped_copy(0.05),
    "Copy with 15% of rows wrong": flipped_copy(0.15),
    "Number, classes 5 SD apart": noisy_number(0.2),
    "Number, classes 2 SD apart": noisy_number(0.5),
    "Flag set for 30% of positives only": partial_flag(0.30),
    "Flag set for 10% of positives only": partial_flag(0.10),
    "Flag set for 3% of positives only": partial_flag(0.03),
}
SHIFTS = (0.1, 0.25, 0.5, 1.0)


def clean_run(seed: int) -> set[str]:
    """The checks that raised a medium or high finding on clean data."""
    rng = np.random.default_rng(seed)
    report = run_audit(clean(rng, ROWS), Config(target="y"), clean(rng, TEST_ROWS))
    return {f.check for f in report.findings if f.severity is not Severity.LOW}


def leak_run(name: str, seed: int) -> tuple[bool, bool]:
    """Was the leak found, and would a |correlation| >= 0.9 rule have found it?"""
    rng = np.random.default_rng(10_000 + seed)
    df = clean(rng, ROWS)
    LEAKS[name](df, rng)
    report = run_audit(df, Config(target="y", disable=("missing", "duplicates", "balance")))
    found = any(f.check == "leakage" and "leak" in f.columns for f in report.findings)
    return found, bool(abs(df["leak"].corr(df["y"])) >= 0.9)


def shift_run(size: float, seed: int) -> bool:
    rng = np.random.default_rng(20_000 + seed)
    train, test = clean(rng, ROWS), clean(rng, TEST_ROWS)
    test["n3"] += size
    report = run_audit(train, Config(target="y", disable=("leakage", "duplicates")), test)
    return any(f.check == "drift" and "n3" in f.columns for f in report.findings)


def main() -> None:
    seeds = range(PLANTED_RUNS)
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        alarms = list(pool.map(clean_run, range(CLEAN_RUNS), chunksize=10))
        leaks = []
        for name in LEAKS:
            runs = list(pool.map(leak_run, [name] * PLANTED_RUNS, seeds, chunksize=10))
            leaks.append(
                {
                    "leak": name,
                    "found": sum(found for found, _ in runs),
                    "correlation": sum(simple for _, simple in runs),
                }
            )
        shifts = [
            {
                "shift_sd": size,
                "found": sum(pool.map(shift_run, [size] * PLANTED_RUNS, seeds, chunksize=10)),
            }
            for size in SHIFTS
        ]

    results = {
        "rows": ROWS,
        "test_rows": TEST_ROWS,
        "clean_runs": CLEAN_RUNS,
        "clean_runs_with_an_alarm": sum(bool(a) for a in alarms),
        "alarms_by_check": dict(Counter(check for a in alarms for check in sorted(a))),
        "planted_runs": PLANTED_RUNS,
        "leaks": leaks,
        "shifts": shifts,
    }
    OUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
