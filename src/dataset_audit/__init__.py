"""Audit a tabular dataset before modelling."""

from .audit import run_audit
from .config import Config, ConfigError, load_config
from .model import AuditError, AuditReport, Finding, Severity

__all__ = [
    "AuditError",
    "AuditReport",
    "Config",
    "ConfigError",
    "Finding",
    "Severity",
    "load_config",
    "run_audit",
]
__version__ = "0.1.0"
