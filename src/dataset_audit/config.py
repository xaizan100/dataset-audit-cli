"""Settings, from defaults, a TOML file and command-line options."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

CHECKS = ("missing", "duplicates", "balance", "columns", "leakage", "drift")
TASKS = ("auto", "classification", "regression")
FAIL_LEVELS = ("none", "high", "medium", "low")


class ConfigError(ValueError):
    """The config file or an option is invalid."""


@dataclass(frozen=True)
class Thresholds:
    missing_medium: float = 0.05
    missing_high: float = 0.50
    minority_medium: float = 0.10
    minority_high: float = 0.01
    near_constant: float = 0.995
    max_categories: int = 50
    leak_auc_medium: float = 0.90
    leak_auc_high: float = 0.98
    leak_r2_medium: float = 0.85
    leak_r2_high: float = 0.98
    giveaway_purity: float = 0.98
    giveaway_min_rows: int = 20
    psi_medium: float = 0.10
    psi_high: float = 0.25
    leakage_max_rows: int = 200_000


@dataclass(frozen=True)
class Config:
    target: str | None = None
    task: str = "auto"
    ignore: tuple[str, ...] = ()
    disable: tuple[str, ...] = ()
    fail_on: str = "none"
    thresholds: Thresholds = field(default_factory=Thresholds)

    def __post_init__(self) -> None:
        _one_of("task", self.task, TASKS)
        _one_of("fail_on", self.fail_on, FAIL_LEVELS)
        for name in self.disable:
            _one_of("disable", name, CHECKS)


def _one_of(name: str, value: str, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        raise ConfigError(f"{name}: {value!r} isn't one of {', '.join(allowed)}")


def load_config(path: Path) -> Config:
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ConfigError(f"can't read {path}: {error.strerror}") from error
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise ConfigError(f"{path} isn't valid TOML: {error}") from error

    thresholds = raw.pop("thresholds", {})
    if not isinstance(thresholds, dict):
        raise ConfigError("thresholds must be a table")
    _known_keys(raw, Config, "setting")
    _known_keys(thresholds, Thresholds, "threshold")

    for key in ("target", "task", "fail_on"):
        if key in raw and not isinstance(raw[key], str):
            raise ConfigError(f"{key} must be text")
    for key in ("ignore", "disable"):
        value = raw.get(key, [])
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ConfigError(f"{key} must be a list of names")
        raw[key] = tuple(value)
    for key, value in thresholds.items():
        if isinstance(value, bool) or not isinstance(value, int | float) or value < 0:
            raise ConfigError(f"thresholds.{key} must be a number, zero or more")
    return Config(**raw, thresholds=replace(Thresholds(), **thresholds))


def _known_keys(raw: dict, cls: type, what: str) -> None:
    unknown = set(raw) - {f.name for f in fields(cls)}
    if unknown:
        raise ConfigError(f"unknown {what}: {', '.join(sorted(unknown))}")


def example_config() -> str:
    lines = [
        "# Settings for dataset-audit. Command-line options override this file.",
        '# target = "churned"',
        'task = "auto"        # auto, classification or regression',
        "ignore = []          # columns to leave out of every check",
        f"disable = []         # any of: {', '.join(CHECKS)}",
        'fail_on = "none"     # exit with code 1 at this severity: none, high, medium or low',
        "",
        "[thresholds]",
    ]
    lines += [f"{f.name} = {f.default}" for f in fields(Thresholds)]
    return "\n".join(lines) + "\n"
