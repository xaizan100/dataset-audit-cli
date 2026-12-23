import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def rng():
    return np.random.default_rng(7)


@pytest.fixture
def clean(rng):
    """500 ordinary rows that shouldn't trigger anything."""
    n = 500
    df = pd.DataFrame(
        {
            "age": rng.normal(40, 10, n).round(1),
            "income": rng.lognormal(10, 0.5, n),
            "plan": rng.choice(["basic", "plus", "pro"], n),
        }
    )
    df["churned"] = (rng.random(n) < 0.3).astype(int)
    return df
