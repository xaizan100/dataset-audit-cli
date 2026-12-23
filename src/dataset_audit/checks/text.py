"""Small helpers for writing findings in plain English."""

from __future__ import annotations

from collections.abc import Sequence


def percent(share: float) -> str:
    if 0 < share < 0.001:
        return "under 0.1%"
    if 0.999 < share < 1:
        return "over 99.9%"
    return f"{share:.1%}"


def names(columns: Sequence[str], limit: int = 5) -> str:
    shown = ", ".join(columns[:limit])
    extra = len(columns) - limit
    return f"{shown} and {extra} more" if extra > 0 else shown


def plural(count: int, one: str, many: str | None = None) -> str:
    return f"{count:,} {one if count == 1 else many or one + 's'}"


def number(value: float) -> str:
    return f"{value:,.0f}" if value == int(value) else f"{value:,.4g}"
