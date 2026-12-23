# dataset-audit

![CI](../../actions/workflows/ci.yml/badge.svg)

A command-line tool that checks a tabular dataset for target leakage, train/test shift and quality
problems before you train a model on it.

```
$ dataset-audit run hour_2011.csv --target cnt --test hour_2012.csv
HIGH    cnt can be calculated from casual, registered
        cnt = 1 * casual + 1 * registered matches almost exactly.
HIGH    registered is distributed differently in the test file
        PSI 0.31. The mean goes from 115.2 to 192.
MEDIUM  instant looks like an ID
        8,645 different values in 8,645 rows.
...
Findings: 3 high, 4 medium, 1 low
```
<sub>Shortened. The real output is a table with advice for each finding.</sub>

**[Example reports →](https://xaizan100.github.io/dataset-audit-cli/)** ·
**[Design notes](docs/DESIGN.md)**

## Highlights
- **Finds leaks that a score per column misses.** In a machine-failure dataset, five columns record
  the failure type. The best of them scores only AUC 0.67, but whenever it's set, the machine failed
  (115 rows out of 115). The tool checks individual values as well as whole columns.
- **Finds joint leaks**, where a numeric target is the exact sum of other columns.
- **Doesn't mistake IDs for predictors.** Column scores are out-of-fold, so a unique ID scores 0.5.
- **Measured.** Detection and false-alarm rates on synthetic data are below, including what it misses.
- **Fits into CI.** Terminal, JSON or one self-contained HTML file, and `--fail-on high` sets the exit
  code.

## What it checks
| Check | Looks for |
|---|---|
| Missing values | Gaps, `?` or `unknown` as text, placeholder numbers such as -999, infinities |
| Duplicates | Repeated rows, and identical rows with different targets |
| Class balance | Rare classes, and the accuracy you'd get by always guessing the commonest |
| Columns | IDs, constants, too many categories, columns that repeat each other |
| Leakage | Near-perfect predictors, values that give the target away, targets that are a sum |
| Train/test shift | Different distributions, unseen categories or labels, shared rows, dates in the wrong order |

## Results
### On three open datasets
| Dataset | Rows | High | Medium | Low | The main find |
|---|---|---|---|---|---|
| [AI4I 2020](https://doi.org/10.24432/C5HS5C) | 10,000 | 3 | 4 | 2 | Four failure-type columns give the target away |
| [Bike Sharing](https://doi.org/10.24432/C5W894), 2011 against 2012 | 8,645 + 8,734 | 3 | 4 | 1 | The target is `casual + registered` |
| [Adult](https://doi.org/10.24432/C5XW20), official split | 32,561 + 16,281 | 1 | 6 | 4 | All 16,281 test labels are spelt differently from the training ones |

These quirks are already known. The point is that the tool finds them without being told.

### On synthetic data
2,000 rows with 8 ordinary features and a target that is roughly 20% positive, 100 datasets per row.
For comparison, the last column is a common quick check: is the column's correlation with the target
0.9 or more?

| Planted leak | Found | By correlation |
|---|---|---|
| Exact copy of the target | 100% | 100% |
| Copy with 1% of rows wrong | 100% | 100% |
| Copy with 5% of rows wrong | 100% | 1% |
| Copy with 15% of rows wrong | **0%** | 0% |
| Number, classes 5 SD apart | 100% | 11% |
| Number, classes 2 SD apart | 100% | 0% |
| Flag set for 30% of positives only | 100% | 0% |
| Flag set for 10% of positives only | 100% | 0% |
| Flag set for 3% of positives only | **4%** | 0% |

| Shift in one column's mean | Found (1,000 test rows) |
|---|---|
| 0.1 SD | 0% |
| 0.25 SD | 10% |
| 0.5 SD | 100% |
| 1 SD | 100% |

**False alarms:** none of 200 clean datasets, each with a test file, got a medium or high finding.
That's a friendly test: real data is messier, and strong but honest predictors do get flagged. In
Adult, `capital-gain` is flagged because some exact amounts always go with a high income.

## Install and run
Python 3.12 or newer.
```bash
git clone https://github.com/xaizan100/dataset-audit-cli && cd dataset-audit-cli
pip install .            # or ".[parquet]" to read Parquet files
dataset-audit run train.csv --target churned --test test.csv --html report.html
```

| Option | What it does |
|---|---|
| `--target`, `-t` | Column to predict. Without it, balance and leakage are skipped |
| `--test` | Test file to compare with |
| `--html`, `--json` | Write a report |
| `--ignore` | Leave a column out. Can be repeated |
| `--task` | `classification` or `regression`, if it guesses wrong |
| `--fail-on` | Exit with code 1 at `high`, `medium` or `low` |
| `--config`, `-c` | TOML settings. `dataset-audit init-config` writes one with every threshold |

Exit codes: 0 finished, 1 `--fail-on` was reached, 2 error.

From Python:
```python
from dataset_audit import Config, run_audit

report = run_audit(df, Config(target="churned"), test=test_df)
```

## Test it
```bash
pip install -r requirements-dev.txt -e .
pytest --cov=dataset_audit
python scripts/build_demo.py --check      # re-audit the open datasets, compare with site/
python scripts/validate_detectors.py      # the synthetic tables, about a minute on 4 cores
```

## Limitations
- **It can't prove a leak.** It finds columns that are suspiciously good. Whether a value is known at
  prediction time is a question for a person.
- **It misses weaker leaks**, as the tables show, and combinations of columns other than exact sums.
- **Easy problems look like leaks.** If one honest feature separates the classes, it will be flagged.
- **Shift is checked one column at a time**, so a change only in how columns relate is missed.
- **The thresholds are conventions**, not laws. PSI 0.1 and 0.25 are common rules of thumb. All of
  them can be changed in the config file.
- **Data must fit in memory.** Above 200,000 rows, leakage is checked on a random sample.
- Only ISO dates (`2024-05-01`) are recognised as dates.

## Data and licences
The example reports use datasets from the
[UCI Machine Learning Repository](https://archive.ics.uci.edu), all CC BY 4.0: AI4I 2020 Predictive
Maintenance (S. Matzka), Bike Sharing (H. Fanaee-T) and Adult (B. Becker and R. Kohavi). The data
isn't included here: `scripts/build_demo.py` downloads it and verifies checksums. Code: MIT.

Built by Faizan Ahmad.
