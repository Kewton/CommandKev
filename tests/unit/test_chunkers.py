"""Unit tests for test_log and grep_output structural chunkers."""

from __future__ import annotations

from commandkev.chunkers import (
    chunk_grep_output,
    chunk_test_log,
    contains_protected_marker,
    estimate_tokens,
)


class TestTestLogChunker:
    def test_empty_and_whitespace_return_empty(self) -> None:
        assert chunk_test_log("") == []
        assert chunk_test_log("   \n\t\n") == []
        assert estimate_tokens("") == 0

    def test_protects_traceback_failed_and_pytest_assertion_lines(self) -> None:
        raw_log = "\n".join(
            [
                "tests/test_math.py::test_add PASSED",
                "tests/test_math.py::test_sub PASSED",
                "=== FAILURES ===",
                "___ test_divide_by_zero ___",
                "Traceback (most recent call last):",
                '  File "src/calc.py", line 42, in divide',
                "    return a / b",
                "ZeroDivisionError: division by zero",
                "FAILED tests/test_math.py::test_divide_by_zero - ZeroDivisionError",
                "=== 1 failed, 2 passed in 0.12s ===",
            ]
        )
        spans = chunk_test_log(raw_log)
        assert len(spans) >= 3

        protected_texts = [s.text for s in spans if s.protected]
        assert any("Traceback (most recent call last):" in t for t in protected_texts)
        assert any("FAILED tests/test_math.py::test_divide_by_zero" in t for t in protected_texts)

        non_protected = [s for s in spans if not s.protected]
        assert any("test_add PASSED" in s.text for s in non_protected)
        assert all((s.token_count or 0) >= 1 for s in spans)

    def test_splits_oversized_blocks_and_preserves_protection(self) -> None:
        lines = ["PASSED line " + str(i) for i in range(60)]
        lines.append("E       assert 1 == 2")
        spans = chunk_test_log("\n".join(lines), max_chunk_lines=20)
        assert len(spans) >= 4
        assert any(s.protected and "assert 1 == 2" in s.text for s in spans)

    def test_contains_protected_marker_variants(self) -> None:
        assert contains_protected_marker("Traceback (most recent call last):")
        assert contains_protected_marker("FAILED tests/test_a.py::test_x")
        assert contains_protected_marker("E   AssertionError: boom")
        assert contains_protected_marker("ERROR: setup failed")
        assert not contains_protected_marker("tests/test_a.py::test_ok PASSED")


class TestGrepOutputChunker:
    def test_groups_by_file_and_contiguous_hunks(self) -> None:
        raw = "\n".join(
            [
                "src/parser.py:10:def parse(text):",
                "src/parser.py:12:    return text.strip()",
                "src/parser.py:80:class TokenStream:",
                "src/parser.py:82:    pass",
                "--",
                "src/lexer.py:5:def lex(src):",
                "src/lexer.py:6:    return []",
            ]
        )
        spans = chunk_grep_output(raw, max_hunk_gap=8)
        assert len(spans) == 3

        assert spans[0].metadata["file"] == "src/parser.py"
        assert spans[0].metadata["start_line"] == 10
        assert spans[0].metadata["end_line"] == 12

        assert spans[1].metadata["file"] == "src/parser.py"
        assert spans[1].metadata["start_line"] == 80
        assert spans[1].metadata["end_line"] == 82

        assert spans[2].metadata["file"] == "src/lexer.py"
        assert spans[2].source_type == "grep_output"
        assert all((s.token_count or 0) >= 1 for s in spans)

    def test_empty_grep_returns_empty(self) -> None:
        assert chunk_grep_output("") == []
        assert chunk_grep_output("\n--\n") == []
