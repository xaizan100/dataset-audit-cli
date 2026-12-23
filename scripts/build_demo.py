"""Download three open datasets, audit them, and write the demo reports to site/.

python scripts/build_demo.py            rebuild everything
python scripts/build_demo.py --check    fail if the committed results differ from a fresh run
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from dataset_audit import Config, run_audit
from dataset_audit.report import to_html, to_json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SITE = ROOT / "site"
BASE = "https://archive.ics.uci.edu/static/public/"
ZIPS = {
    "ai4i": (
        "601/ai4i+2020+predictive+maintenance+dataset.zip",
        "f601f14294bcf190f9d720676b7f0aea46a26cde9ab8ebc7b4f8174d9d26b252",
    ),
    "bike": (
        "275/bike+sharing+dataset.zip",
        "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401",
    ),
    "adult": (
        "2/adult.zip",
        "7537312dd56c2b98035880805ce99e68183a30ee468aa5329d6df0fbb3cc21bb",
    ),
}
ADULT_COLUMNS = (
    "age workclass fnlwgt education education-num marital-status occupation relationship race "
    "sex capital-gain capital-loss hours-per-week native-country income"
).split()


def fetch(key: str) -> zipfile.ZipFile:
    path, checksum = ZIPS[key]
    cached = DATA / f"{key}.zip"
    if not cached.exists():
        DATA.mkdir(exist_ok=True)
        with urllib.request.urlopen(BASE + path, timeout=60) as response:
            cached.write_bytes(response.read())
    content = cached.read_bytes()
    if hashlib.sha256(content).hexdigest() != checksum:
        raise SystemExit(f"{cached} doesn't match its checksum. Delete it and try again.")
    return zipfile.ZipFile(io.BytesIO(content))


def ai4i():
    return pd.read_csv(fetch("ai4i").open("ai4i2020.csv")), None, "Machine failure"


def bike():
    hours = pd.read_csv(fetch("bike").open("hour.csv"))
    return hours[hours["yr"] == 0], hours[hours["yr"] == 1], "cnt"


def adult():
    archive = fetch("adult")
    train, test = (
        pd.read_csv(archive.open(name), names=ADULT_COLUMNS, skipinitialspace=True, skiprows=skip)
        for name, skip in (("adult.data", 0), ("adult.test", 1))
    )
    return train, test, "income"


DATASETS = {
    "ai4i": (ai4i, "AI4I 2020 predictive maintenance", "10.24432/C5HS5C", None),
    "bike": (bike, "Bike sharing by hour, 2011", "10.24432/C5W894", "Bike sharing, 2012"),
    "adult": (adult, "Adult income, training file", "10.24432/C5XW20", "the official test file"),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    stale = []
    for key, (load, title, doi, test_name) in DATASETS.items():
        train, test, target = load()
        start = time.perf_counter()
        report = run_audit(train, Config(target=target), test, title, test_name)
        seconds = time.perf_counter() - start
        note = f"Data: UCI Machine Learning Repository, doi.org/{doi}, CC BY 4.0."
        outputs = {f"{key}.json": to_json(report) + "\n", f"{key}.html": to_html(report, note=note)}
        print(f"{key}: {len(report.findings)} findings in {seconds:.1f}s")
        for name, text in outputs.items():
            path = SITE / name
            if not check:
                path.write_text(text, encoding="utf-8", newline="\n")
            elif name.endswith(".json") and not same(
                json.loads(text), json.loads(path.read_text("utf-8"))
            ):
                stale.append(name)
    if stale:
        print("Out of date:", ", ".join(stale))
    return 1 if stale else 0


def same(a: object, b: object) -> bool:
    """Equal, allowing for tiny floating-point differences between machines."""
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) < 1e-6
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(same, a, b))
    return a == b


if __name__ == "__main__":
    sys.exit(main())
