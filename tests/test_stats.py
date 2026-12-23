import numpy as np
import pandas as pd
import pytest

from dataset_audit.stats import (
    assign_folds,
    auc,
    out_of_fold_means,
    psi,
    psi_noise,
    r_squared,
    to_codes,
    wilson_lower,
)


def test_auc_by_hand():
    positive = np.array([False, False, True, True])
    assert auc(np.array([1, 2, 3, 4]), positive) == 1
    assert auc(np.array([4, 3, 2, 1]), positive) == 0
    assert auc(np.array([1, 1, 1, 1]), positive) == 0.5
    assert auc(np.array([1, 3, 2, 4]), positive) == 0.75
    assert auc(np.array([1, 2, 3, 4]), np.ones(4, dtype=bool)) == 0.5


def test_auc_matches_counting_pairs(rng):
    scores, positive = rng.integers(0, 10, 200), rng.random(200) < 0.3
    a, b = scores[positive][:, None], scores[~positive][None, :]
    assert auc(scores, positive) == pytest.approx(((a > b) + 0.5 * (a == b)).mean())


def test_unique_ids_score_like_guessing():
    y = np.array([0.0, 1.0] * 50)
    folds = assign_folds(y)
    predicted = out_of_fold_means(np.arange(100), y, folds)
    assert np.allclose(predicted, 0.5)


def test_folds_are_balanced_within_each_class():
    y = np.array([0] * 90 + [1] * 10)
    folds = assign_folds(y)
    assert np.bincount(folds[y == 1]).tolist() == [2] * 5


def test_codes_give_missing_its_own_group():
    codes = to_codes(pd.Series([1.0, np.nan, 2.0, np.nan]), "numeric")
    assert codes[1] == codes[3]
    assert len(set(codes)) == 3
    busy = to_codes(pd.Series([*np.arange(100.0), np.nan]), "numeric")
    assert len(set(busy)) == 21


def test_wilson_and_r_squared():
    assert wilson_lower(0, 0) == 0
    assert wilson_lower(20, 20) == pytest.approx(0.8389, abs=1e-4)
    assert r_squared(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == 1
    assert r_squared(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0


def test_psi_is_zero_without_a_shift_and_noise_rarely_exceeds_its_limit(rng):
    even = np.full(10, 100.0)
    assert psi(even, even) == 0
    limit = psi_noise(10, 1000, 200)
    draws = [
        psi(
            rng.multinomial(1000, np.full(10, 0.1)).astype(float),
            rng.multinomial(200, np.full(10, 0.1)).astype(float),
        )
        for _ in range(500)
    ]
    assert np.mean(np.array(draws) > limit) < 0.03
