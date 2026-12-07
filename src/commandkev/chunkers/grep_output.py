"""Structured grep/ripgrep output chunker grouping hits by file and contiguous line hunks."""

from __future__ import annotations

import re

from ..schemas import SpanItem
from .test_log import contains_protected_marker, estimate_tokens

_GREP_LINE_RE = re.compile(r"^(?P<file>[^\s:][^:]*):(?P<line>\d+)(?::|-)(?P<content>.*)$")


def chunk_grep_output(
    raw_text: str,
    *,
    max_hunk_gap: int = 8,
    max_chunk_lines: int = 30,
    id_prefix: str = "grep",
) -> list[SpanItem]:
    """Split grep/rg output into file- and hunk-grouped `SpanItem` chunks."""
    if not raw_text or not raw_text.strip():
        return []

    lines = raw_text.splitlines()
    groups: list[tuple[str, int | None, int | None, list[str]]] = []

    cur_file = ""
    cur_start: int | None = None
    cur_last: int | None = None
    cur_lines: list[str] = []

    def _flush() -> None:
        nonlocal cur_file, cur_start, cur_last, cur_lines
        if cur_lines:
            groups.append((cur_file, cur_start, cur_last, cur_lines))
        cur_file = ""
        cur_start = None
        cur_last = None
        cur_lines = []

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped == "--":
            _flush()
            continue

        match = _GREP_LINE_RE.match(line)
        if match is None:
            if cur_file or len(cur_lines) >= max_chunk_lines:
                _flush()
            cur_lines.append(line)
            continue

        file_path = match.group("file")
        line_no = int(match.group("line"))
        same_file = cur_file == file_path
        close_hunk = cur_last is not None and (line_no - cur_last) <= max_hunk_gap
        within_size = len(cur_lines) < max_chunk_lines

        if cur_lines and not (same_file and close_hunk and within_size):
            _flush()

        if not cur_lines:
            cur_file = file_path
            cur_start = line_no
        cur_last = line_no
        cur_lines.append(line)

    _flush()

    spans: list[SpanItem] = []
    for idx, (file_path, start_line, end_line, block_lines) in enumerate(groups):
        chunk_text = "\n".join(block_lines).strip("\n")
        if not chunk_text.strip():
            continue
        meta: dict[str, str | int] = {"line_count": len(block_lines)}
        if file_path:
            meta["file"] = file_path
        if start_line is not None:
            meta["start_line"] = start_line
        if end_line is not None:
            meta["end_line"] = end_line
        spans.append(
            SpanItem(
                span_id=f"{id_prefix}-{idx:04d}",
                text=chunk_text,
                source_type="grep_output",
                protected=contains_protected_marker(chunk_text),
                token_count=estimate_tokens(chunk_text),
                metadata=meta,
            )
        )
    return spans
