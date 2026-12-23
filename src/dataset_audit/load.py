"""Read files and work out what each column holds."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api import types

from .model import AuditError


def read_table(path: Path) -> pd.DataFrame:
    name = path.name.lower()
    try:
        if name.endswith((".parquet", ".pq")):
            return pd.read_parquet(path)
        if name.endswith((".csv", ".csv.gz", ".tsv", ".tsv.gz")):
            sep = "\t" if ".tsv" in name else ","
            return pd.read_csv(path, sep=sep, skipinitialspace=True, low_memory=False)
    except ImportError as error:
        raise AuditError("reading Parquet needs pyarrow: pip install pyarrow") from error
    except (OSError, ValueError) as error:  # pandas' parser errors are ValueErrors
        raise AuditError(f"can't read {path}: {error}") from error
    raise AuditError(f"can't read {path}: expected .csv, .tsv (optionally .gz) or .parquet")


def prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str], dict[str, int]]:
    """Return a tidied copy, the kind of each column, and how many infinities were removed."""
    columns = [str(c) for c in df.columns]
    if len(set(columns)) != len(columns):
        raise AuditError("column names must be unique")
    out: dict[str, pd.Series] = {}
    kinds: dict[str, str] = {}
    infinite: dict[str, int] = {}
    for position, name in enumerate(columns):
        series = df.iloc[:, position].reset_index(drop=True)
        if types.is_numeric_dtype(series) and not types.is_complex_dtype(series):
            values = series.astype("float64")
            bad = np.isinf(values)
            if bad.any():
                infinite[name] = int(bad.sum())
                values = values.mask(bad)
            out[name], kinds[name] = values, "numeric"
        elif types.is_datetime64_any_dtype(series):
            out[name], kinds[name] = series, "datetime"
        else:
            text = series.astype("object").where(series.notna(), None)
            text = text.map(lambda v: v if v is None else str(v).strip()).astype("object")
            dates = _as_dates(text)
            if dates is None:
                out[name], kinds[name] = text, "text"
            else:
                out[name], kinds[name] = dates, "datetime"
    return pd.DataFrame(out), kinds, infinite


def _as_dates(text: pd.Series) -> pd.Series | None:
    """Parse ISO dates such as 2024-05-01 or 2024-05-01 09:30. Other formats are ambiguous."""
    present = text.dropna()
    if present.empty or not present.str.match(r"^\d{4}-\d{2}-\d{2}([T ]|$)").all():
        return None
    parsed = pd.to_datetime(text, format="ISO8601", errors="coerce", utc=True)
    return parsed if parsed.notna().sum() == len(present) else None


def as_numbers(series: pd.Series, kind: str) -> pd.Series:
    """Numeric and datetime columns as floats, with NaN where missing."""
    if kind == "datetime":
        naive = series.dt.tz_localize(None) if series.dt.tz is not None else series
        return (naive - pd.Timestamp(0)) / pd.Timedelta(seconds=1)
    return series
