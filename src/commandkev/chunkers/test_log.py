"""Structured test-log chunker with mandatory protection for Traceback/FAILED spans."""

from __future__ import annotations

import math
import re

from ..schemas import SpanItem

_PROTECTED_LINE_RE = re.compile(
    r"(?:Traceback \(most recent call last\):|\bFAILED\b|\bERROR\b(?=[\s:])"
    r"|\bAssertionError\b|\bTypeError\b|\bValueError\b|\bKeyError\b|\bRuntimeError\b"
    r"|^\s*E\s{2,}\S"
    # Clear TypeScript / Rust / JavaScript error shapes only (no bare "error" match).
    r"|error TS\d+"
    r"|error\[E\d+\]"
    r"|^error:"
    r"|panicked at\b"
    r"|^FAIL\s+\S)",
    re.MULTILINE,
)

_SECTION_BOUNDARY_RE = re.compile(
    r"^(?:={3,}\s*.*={3,}|_{3,}\s*.*_{3,}|Traceback \(most recent call last\):|"
    r"(?:FAILED|ERROR|PASSED|SKIPPED)\s+\S+|tests?/[^\s:]+\.py::"
    # tsc diagnostics and jest / vitest summaries
    r"|.*error TS\d+"
    r"|(?:PASS|FAIL)\s+\S+"
    # cargo build / test structure (cargo indents its progress lines)
    r"|\s*Compiling\b"
    r"|\s*warning(?::|\[|\s)"
    r"|\s*error(?:\[|:)"
    r"|test\s+.*\.\.\.\s+(?:ok|FAILED|ignored)$"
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


def contains_protected_marker(text: str) -> bool:
    """Return True if text contains Traceback, FAILED, pytest assertion, or fatal error lines."""
    if not text:
        return False
    return _PROTECTED_LINE_RE.search(text) is not None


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
        is_boundary = _SECTION_BOUNDARY_RE.match(line) is not None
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
