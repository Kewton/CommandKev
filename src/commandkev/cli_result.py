"""Shared CLI output / exit-code contract for handler results.

This module must not import :mod:`commandkev.cli`, so Wave 2 command modules
(``doctor``, ``daemon``, ``integrations``) can return ``CliResult`` without a
circular import.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CliResult:
    """A handler result with an explicit exit code and optional human-readable text.

    ``summary`` is the machine-readable payload written to ``--result-json`` and printed
    as JSON when ``--json`` is given or ``text`` is ``None``. ``text``, when present, is
    printed to stdout instead of JSON (unless ``--json`` overrides it).
    """

    summary: dict[str, Any]
    exit_code: int = 0
    text: str | None = None


__all__ = ["CliResult"]
