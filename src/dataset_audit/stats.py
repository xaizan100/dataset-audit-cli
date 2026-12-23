"""The statistics behind the checks, in plain NumPy so there is no scikit-learn dependency."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .load import as_numbers

BINS = 20
FOLDS = 5
SMOOTHING = 5.0


def auc(scores: np.ndarray, positive: np.ndarray) -> float:
    """Area under the ROC curve, counting ties as half (the Mann-Whitney U statistic)."""
    n_pos = int(positive.sum())
    n_neg = len(positive) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = pd.Series(scores).rank().to_numpy()
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def to_codes(series: pd.Series, kind: str, bins: int = BINS) -> np.ndarray:
    """Group a column into integer codes: quantile bins for busy numbers, else distinct values.

    Missing values get a code of their own, because being missing can itself give the target away.
    """
    values = series if kind == "text" else as_numbers(series, kind)
    if kind != "text" and values.nunique() > bins:
        codes = pd.qcut(values, bins, labels=False, duplicates="drop").to_numpy(dtype=float)
        codes = np.where(np.isnan(codes), -1, codes).astype(int)
    else:
        codes = pd.factorize(values)[0]
    return np.where(codes < 0, codes.max() + 1, codes)


def assign_folds(strata: np.ndarray, seed: int = 0) -> np.ndarray:
    """Random folds, balanced within each stratum."""
    order = np.random.default_rng(seed).permutation(len(strata))
    order = order[np.argsort(strata[order], kind="stable")]
    folds = np.empty(len(strata), dtype=int)
    folds[order] = np.arange(len(strata)) % FOLDS
    return folds


def out_of_fold_means(codes: np.ndarray, y: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Predict y for each row from the mean of its group, using only the other folds.

    Scoring in-sample would make every ID column look like a perfect predictor.
    """
    size = int(codes.max()) + 1
    cell = folds * size + codes
    counts = np.bincount(cell, minlength=FOLDS * size).reshape(FOLDS, size)
    sums = np.bincount(cell, weights=y, minlength=FOLDS * size).reshape(FOLDS, size)
    other_counts = counts.sum(axis=0) - counts
    other_sums = sums.sum(axis=0) - sums
    means = (other_sums + SMOOTHING * y.mean()) / (other_counts + SMOOTHING)
    return means[folds, codes]


def r_squared(predicted: np.ndarray, y: np.ndarray) -> float:
    total = float(((y - y.mean()) ** 2).sum())
    return 1 - float(((y - predicted) ** 2).sum()) / total if total > 0 else 0.0


def wilson_lower(successes: int, n: int, z: float = 1.96) -> float:
    """Lower end of the 95% Wilson interval: how low a rate could plausibly be."""
    if n == 0:
        return 0.0
    p = successes / n
    centre = p + z * z / (2 * n)
    margin = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float((centre - margin) / (1 + z * z / n))


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    """Population stability index between two arrays of counts over the same groups."""
    e = np.clip(expected / expected.sum(), 1e-4, None)
    a = np.clip(actual / actual.sum(), 1e-4, None)
    return float(((a - e) * np.log(a / e)).sum())


def psi_noise(groups: int, n_expected: int, n_actual: int) -> float:
    """The PSI that sampling alone could produce when nothing has shifted.

    With no shift, PSI is roughly (1/n + 1/m) times a chi-squared variable with groups - 1 degrees
    of freedom. This is its mean plus three standard deviations.
    """
    degrees = max(groups - 1, 1)
    return (1 / n_expected + 1 / n_actual) * (degrees + 3 * np.sqrt(2 * degrees))
