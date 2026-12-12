"""Structured test-log chunker with mandatory protection for Traceback/FAILED spans."""

from __future__ import annotations

import math
import re

from ..schemas import SpanItem

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

# Legacy Python / pytest patterns, matched against the original text unchanged.
_LEGACY_PROTECTED_RE = re.compile(
    r"(?:Traceback \(most recent call last\):|\bFAILED\b|\bERROR\b(?=[\s:])"
    r"|\bAssertionError\b|\bTypeError\b|\bValueError\b|\bKeyError\b|\bRuntimeError\b"
    r"|^\s*E\s{2,}\S)",
    re.MULTILINE,
)

_LEGACY_SECTION_BOUNDARY_RE = re.compile(
    r"^(?:={3,}\s*.*={3,}|_{3,}\s*.*_{3,}|Traceback \(most recent call last\):|"
    r"(?:FAILED|ERROR|PASSED|SKIPPED)\s+\S+|tests?/[^\s:]+\.py::)",
)

# TypeScript / Rust / jest patterns, matched after stripping ANSI color codes.
_FILE_TOKEN = r"(?=\S*(?:/|\.[A-Za-z0-9]{1,6}\b))"

_NEW_PROTECTED_RE = re.compile(
    r"(?:error[ \t]*TS\d+"
    r"|error\[E\d+\]"
    r"|^error:"
    r"|panicked at\b"
    # jest / vitest FAIL (including the indented colored badge form). Only
    # protect when a file-like token follows so prose starting with FAIL is ignored.
    rf"|^[ \t]*FAIL[ \t]+{_FILE_TOKEN}"
    # Colored cargo test lines have no word boundary before FAILED (the ANSI
    # reset code ends in "m"), so match these shapes explicitly.
    r"|^test[ \t]+.*\.\.\.[ \t]+FAILED[ \t]*$"
    r"|^test result:[ \t]*FAILED)",
    re.MULTILINE,
)

_NEW_SECTION_BOUNDARY_RE = re.compile(
    r"^(?:"
    r"\S+\(\d+,\d+\):\s*error[ \t]*TS\d+"  # tsc: path(line,col): error TS...
    r"|\S+:\d+:\d+\s+-\s+error[ \t]*TS\d+"  # tsc: path:line:col - error TS...
    # jest / vitest badge lines, including their leading space after ANSI stripping
    rf"|[ \t]*(?:PASS|FAIL)[ \t]+{_FILE_TOKEN}"
    r"|\s*Compiling\b"  # cargo progress lines are indented
    r"|warning(?::|\[)"  # cargo warning at column 0
    r"|error(?:\[E\d+\]|:)"  # cargo error at column 0
    r"|thread '[^']*' (?:\(\d+\) )?panicked at\b"  # Rust panic header
    r"|test[ \t]+.*\.\.\.[ \t]+(?:ok|FAILED|ignored)[ \t]*$"
    r"|----\s+.*\s+stdout\s+----$"
    r"|test result:)",
)


def estimate_tokens(text: str) -> int:
    """Fast deterministic token count approximation (always >= 1 for non-empty text)."""
    stripped = text.strip()
    if not stripped:
        return 0
    word_est = len(stripped.split())
    char_est = math.ceil(len(stripped) / 4)
    return max(1, int(round(0.5 * (word_est + char_est))))


def strip_ansi(text: str) -> str:
    """Remove ANSI SGR color codes so tool output can be matched as plain text."""
    return _ANSI_RE.sub("", text)


def contains_protected_marker(text: str) -> bool:
    """Return True if text contains a protected error line.

    Legacy Python / pytest markers are matched against the original text; the
    TypeScript / Rust / jest markers are matched after stripping ANSI colors.
    """
    if not text:
        return False
    if _LEGACY_PROTECTED_RE.search(text) is not None:
        return True
    return _NEW_PROTECTED_RE.search(strip_ansi(text)) is not None


def _is_section_boundary(line: str) -> bool:
    if _LEGACY_SECTION_BOUNDARY_RE.match(line) is not None:
        return True
    return _NEW_SECTION_BOUNDARY_RE.match(strip_ansi(line)) is not None


def _split_oversized_block(lines: list[str], max_lines: int) -> list[list[str]]:
    if len(lines) <= max_lines:
        return [lines]
    return [lines[i : i + max_lines] for i in range(0, len(lines), max_lines)]


def chunk_test_log(
    raw_text: str,
    *,
    max_chunk_lines: int = 40,
    id_prefix: str = "testlog",
) -> list[SpanItem]:
    """Split a test execution log into structural spans, force-protecting failure blocks."""
    if not raw_text or not raw_text.strip():
        return []

    lines = raw_text.splitlines()
    blocks: list[list[str]] = []
    current: list[str] = []

    for line in lines:
        is_boundary = _is_section_boundary(line)
        if is_boundary and current:
            blocks.append(current)
            current = [line]
        else:
            current.append(line)
            if len(current) >= max_chunk_lines:
                blocks.append(current)
                current = []
    if current:
        blocks.append(current)

    spans: list[SpanItem] = []
    idx = 0
    for block in blocks:
        for sub_block in _split_oversized_block(block, max_chunk_lines):
            chunk_text = "\n".join(sub_block).strip("\n")
            if not chunk_text.strip():
                continue
            is_protected = contains_protected_marker(chunk_text)
            spans.append(
                SpanItem(
                    span_id=f"{id_prefix}-{idx:04d}",
                    text=chunk_text,
                    source_type="test_log",
                    protected=is_protected,
                    token_count=estimate_tokens(chunk_text),
                    metadata={"line_count": len(sub_block)},
                )
            )
            idx += 1
    return spans
