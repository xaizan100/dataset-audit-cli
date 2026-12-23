"""Plant one problem at a time and check that it's found, and that clean data stays quiet."""

import numpy as np
import pandas as pd
import pytest

from dataset_audit import AuditError, Config, Severity, run_audit
from dataset_audit.config import Thresholds


def audit(df, test=None, **settings):
    return run_audit(df, Config(**settings), test)


def find(report, check, text=""):
    return [f for f in report.findings if f.check == check and text in f.title + f.detail]


def test_clean_data_has_no_findings(clean):
    report = audit(clean, target="churned")
    assert report.findings == []
    assert report.task == "classification"


# Missing values


@pytest.mark.parametrize(("share", "severity"), [(0.01, "low"), (0.2, "medium"), (0.6, "high")])
def test_missing_severity_follows_share(clean, share, severity):
    clean.loc[: int(share * len(clean)) - 1, "age"] = np.nan
    (finding,) = find(audit(clean), "missing", "age")
    assert finding.severity == severity


def test_missing_target_is_always_high(clean):
    clean["churned"] = clean["churned"].astype(float)
    clean.loc[0, "churned"] = np.nan
    (finding,) = find(audit(clean, target="churned"), "missing")
    assert finding.severity is Severity.HIGH


def test_disguised_text_is_found(clean):
    clean.loc[:30, "plan"] = " Unknown "
    assert find(audit(clean), "missing", "Unknown")


def test_sentinel_number_is_found(clean):
    clean.loc[:30, "age"] = -999
    (finding,) = find(audit(clean), "missing", "-999")
    assert "31 rows" in finding.detail


def test_ordinary_999_is_not_a_sentinel():
    df = pd.DataFrame({"price": [*range(900, 1100), *[999] * 10]})
    assert not find(audit(df), "missing")


def test_infinity_is_reported_once(clean):
    clean.loc[:2, "income"] = np.inf
    (finding,) = find(audit(clean), "missing")
    assert "infinite" in finding.title


# Duplicates


def test_duplicate_rows(clean):
    df = pd.concat([clean, clean.head(50)])
    (finding,) = find(audit(df), "duplicates")
    assert finding.title == "50 duplicate rows"
    assert finding.severity is Severity.MEDIUM


def test_conflicting_labels(clean):
    twin = clean.head(3).copy()
    twin["churned"] = 1 - twin["churned"]
    df = pd.concat([clean, twin])
    (finding,) = find(audit(df, target="churned"), "duplicates", "different targets")
    assert finding.detail.startswith("6 rows")


# Balance


def test_rare_class(clean):
    clean["churned"] = 0
    clean.loc[:9, "churned"] = 1
    (finding,) = find(audit(clean, target="churned"), "balance")
    assert finding.severity is Severity.MEDIUM
    assert "98.0% accuracy" in finding.detail


def test_very_rare_class_is_high(clean):
    clean["churned"] = 0
    clean.loc[:1, "churned"] = 1
    assert find(audit(clean, target="churned"), "balance")[0].severity is Severity.HIGH


def test_single_class(clean):
    clean["churned"] = "no"
    assert find(audit(clean, target="churned"), "balance", "only one class")


# Columns


@pytest.mark.parametrize(
    ("name", "values"),
    [
        ("row", range(500)),
        ("ref", [f"A{i:05}" for i in range(500)]),
        ("customerId", [i * 7919 % 100_003 for i in range(500)]),
    ],
)
def test_id_columns(clean, name, values):
    clean[name] = list(values)
    assert audit(clean).findings[0].title == f"{name} looks like an ID"


def test_unique_measurements_and_text_are_not_ids(clean):
    clean["salary"] = [i * 7919 % 100_003 for i in range(500)]
    clean["comment"] = [f"I liked visit number {i}" for i in range(500)]
    clean["when"] = pd.date_range("2024-01-01", periods=500).astype(str)
    report = audit(clean)
    assert not find(report, "columns", "looks like an ID")
    assert find(report, "columns", "comment has 500")
    assert {r["column"]: r["kind"] for r in report.profile}["when"] == "datetime"


def test_constant_and_near_constant(clean):
    clean["country"] = "UK"
    clean["vip"] = 0
    clean.loc[0, "vip"] = 1
    report = audit(clean)
    assert find(report, "columns", "country never changes")
    assert find(report, "columns", "vip almost never changes")


def test_same_information(clean):
    clean["plan_code"] = clean["plan"].map({"basic": 3, "plus": 1, "pro": 2})
    clean["income_pence"] = clean["income"] * 100
    groups = {f.columns for f in find(audit(clean), "columns", "same information")}
    assert groups == {("plan", "plan_code"), ("income", "income_pence")}


# Leakage


def test_near_copy_of_target_is_high(clean):
    clean["cancel_code"] = clean["churned"].map({0: "none", 1: "C7"})
    (finding,) = find(audit(clean, target="churned"), "leakage")
    assert finding.columns == ("cancel_code",)
    assert finding.severity is Severity.HIGH


def test_leak_through_missingness(clean):
    clean["cancel_date"] = np.where(clean["churned"] == 1, "2024-05-01", None)
    assert find(audit(clean, target="churned"), "leakage", "almost perfectly")


def test_u_shaped_leak(clean):
    # The ordering alone scores about 0.5 here. The bins find it.
    sign = np.where(np.arange(500) % 2, 1, -1)
    clean["gap"] = np.where(clean["churned"] == 1, 5 * sign, 0) + clean["age"] / 1000
    assert find(audit(clean, target="churned"), "leakage", "gap")


def test_partial_leak_that_scores_low_overall(clean):
    clean["refund"] = 0
    clean.loc[clean.index[clean["churned"] == 1][:40], "refund"] = 1
    report = audit(clean, target="churned")
    (finding,) = find(report, "leakage", "refund")
    assert "1 in 40 of 40 rows" in finding.detail
    assert {r["column"]: r["score"] for r in report.target_scores}["refund"] < 0.7


def test_partial_leak_in_a_range_of_values(clean, rng):
    clean["delay"] = rng.uniform(0, 1, 500)
    late = clean.index[clean["churned"] == 1][:60]
    clean.loc[late, "delay"] = rng.uniform(5, 6, 60)
    (finding,) = find(audit(clean, target="churned"), "leakage", "delay")
    assert "between" in finding.detail


def test_high_cardinality_noise_is_not_a_leak(clean, rng):
    clean["shop"] = rng.choice([f"s{i}" for i in range(200)], 500)
    report = audit(clean, target="churned")
    assert not find(report, "leakage")
    assert {r["column"]: r["score"] for r in report.target_scores}["shop"] < 0.6


def test_multiclass_leak(clean):
    clean["tier"] = np.arange(500) % 3
    clean["tier_name"] = clean["tier"].map({0: "x", 1: "y", 2: "z"})
    assert find(audit(clean, target="tier"), "leakage", "tier_name")


def test_regression_single_and_joint_leaks(clean, rng):
    clean["online"] = rng.poisson(50, 500)
    clean["shop"] = rng.poisson(50, 500)
    clean["total"] = clean["online"] + 2 * clean["shop"] + 5
    report = audit(clean.drop(columns="churned"), target="total")
    (finding,) = find(report, "leakage", "calculated")
    assert set(finding.columns) == {"online", "shop"}
    assert "+ 5 matches" in finding.detail
    clean["total_with_vat"] = clean["total"] * 1.2
    assert find(audit(clean, target="total"), "leakage", "total_with_vat predicts")


def test_regression_noise_is_quiet(clean):
    report = audit(clean, target="income")
    assert report.task == "regression"
    assert not find(report, "leakage")
    assert "balance" in report.skipped


def test_leakage_sampling_is_noted(clean):
    limits = Thresholds(leakage_max_rows=200)
    report = audit(clean, target="churned", thresholds=limits)
    assert "sample of 200" in report.notes[0]


def test_too_few_rows_to_score_is_noted(clean):
    assert "wasn't scored" in audit(clean.head(20), target="churned").notes[0]


# Drift


@pytest.fixture
def split(rng, clean):
    shuffled = clean.sample(frac=1, random_state=3)
    return shuffled.head(300), shuffled.tail(200)


def test_random_split_is_quiet(split):
    train, test = split
    assert audit(train, test, target="churned").findings == []


def test_shifted_number_and_category(split):
    train, test = split
    test = test.assign(age=test["age"] + 15, plan="pro")
    report = audit(train, test)
    assert {f.columns[0] for f in find(report, "drift")} == {"age", "plan"}


def test_unseen_values(split):
    train, test = split
    test = test.copy()
    test.iloc[:10, test.columns.get_loc("plan")] = "team"
    assert find(audit(train, test), "drift", "team, in 10 test rows")


def test_mismatched_labels(split):
    train, test = split
    train = train.assign(churned=train["churned"].map({0: "no", 1: "yes"}))
    test = test.assign(churned=test["churned"].map({0: "no.", 1: "yes."}))
    (finding,) = find(audit(train, test, target="churned"), "drift")
    assert finding.severity is Severity.HIGH
    assert "100.0%" in finding.detail


def test_schema_differences(split):
    train, test = split
    test = test.drop(columns="plan").assign(extra=1, age="n/k")
    report = audit(train, test)
    assert find(report, "drift", "missing plan")
    assert find(report, "drift", "extra columns: extra")
    assert find(report, "drift", "age is numeric in one file and text")


def test_shared_rows(split):
    train, test = split
    test = pd.concat([test, train.head(50)])
    (finding,) = find(audit(train, test), "drift", "also in the training file")
    assert finding.severity is Severity.HIGH
    assert finding.title.startswith("50 test rows")


def test_split_by_date_in_each_direction(clean):
    clean["day"] = pd.date_range("2024-01-01", periods=500).astype(str)
    early, late = clean.head(300), clean.tail(200)
    assert find(audit(early, late), "drift", "comes after")[0].severity is Severity.LOW
    assert find(audit(late, early), "drift", "comes before")[0].severity is Severity.HIGH


def test_empty_test_file(clean):
    assert find(audit(clean, clean.head(0)), "drift", "no rows")


# Input problems


def test_input_errors(clean):
    with pytest.raises(AuditError, match="no column called"):
        audit(clean, target="nope")
    with pytest.raises(AuditError, match="don't exist"):
        audit(clean, ignore=("nope",))
    with pytest.raises(AuditError, match="also be ignored"):
        audit(clean, target="churned", ignore=("churned",))
    with pytest.raises(AuditError, match="no rows"):
        audit(clean.head(0))
    with pytest.raises(AuditError, match="numeric target"):
        audit(clean, target="plan", task="regression")
    with pytest.raises(AuditError, match="is empty"):
        audit(clean.assign(churned=np.nan), target="churned")
    with pytest.raises(AuditError, match="is a date"):
        audit(clean.assign(day="2024-01-01"), target="day")
    with pytest.raises(AuditError, match="unique"):
        audit(pd.concat([clean, clean], axis=1))


def test_ignore_and_disable(clean):
    clean["country"] = "UK"
    assert audit(clean, ignore=("country",)).findings == []
    assert audit(clean, disable=("columns",)).findings == []


def test_input_frame_is_not_modified(clean):
    before = clean.copy()
    audit(clean, target="churned")
    pd.testing.assert_frame_equal(clean, before)
