# Spec: dataset-audit-cli

## Problem
A model can score brilliantly in a notebook and fail in use because of the data: a column that
gives away the answer, a test set from a different population, repeated rows. These are cheap to
check for before training and expensive to find afterwards.

## Users
Someone with a CSV and a target column who is about to train a model, or a CI job guarding a dataset.

## Features
**Must**
- Missing values, including disguised ones (`?`, `unknown`, `-999`)
- Duplicate rows, and identical rows with different targets
- Class imbalance
- Constant, high-cardinality, duplicate and ID-like columns
- Target leakage: columns that predict the target almost perfectly
- Train/test shift, unseen categories and rows shared between the two files
- Terminal, HTML (one self-contained file) and JSON output
- A TOML config file, and an exit code that can fail a CI job

**Should**
- Partial leaks: single values that give the target away, even if the column's overall score is low
- Joint leaks: a numeric target that is an exact linear combination of other columns
- A measured false-alarm and detection rate on synthetic data

**Won't**
- Fix the data, train models, or handle images, free text or data larger than memory

## Architecture
`load` -> `prepare` (work out column types) -> checks, each returning findings -> `report`.
Checks are plain functions from a context to a list of findings, so they can be tested alone.

## Test plan
Unit tests plant one problem per check and assert it is found, with a clean twin that must stay
quiet. CLI tests cover exit codes and errors. HTML tests cover escaping.

## Demo
A static page with the real HTML reports for three open datasets.
