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

    def test_protects_typescript_and_rust_error_lines(self) -> None:
        assert contains_protected_marker(
            "src/app.ts(3,12): error TS2322: Type 'string' is not assignable to type 'number'."
        )
        assert contains_protected_marker("error[E0308]: mismatched types")
        assert contains_protected_marker('error: could not compile `demo` (bin "demo")')
        assert contains_protected_marker("thread 'tests::x' panicked at src/lib.rs:10:5:")
        assert contains_protected_marker("FAIL src/services/sum.test.ts")

    def test_does_not_protect_warnings_successes_or_bare_error(self) -> None:
        assert not contains_protected_marker("warning: unused variable: `retries`")
        assert not contains_protected_marker("PASS src/utils/format.test.ts")
        assert not contains_protected_marker("test tests::adds ... ok")
        assert not contains_protected_marker("test_error_handling PASSED")
        assert not contains_protected_marker("error code 2")

    def test_tsc_error_details_stay_with_the_error_line(self) -> None:
        raw = "\n".join(
            [
                "> demo@1.0.0 typecheck",
                "> tsc --noEmit",
                "",
                "src/models/user.ts(12,7): error TS2322: Type 'string' is not assignable.",
                "    12   const port: number = process.env.PORT;",
                "",
                "src/models/user.ts(18,3): error TS2345: Argument of type 'string' is invalid.",
                "    18   parseInt(process.env.RETRIES);",
                "",
                "Found 2 errors in 1 file.",
            ]
        )
        spans = chunk_test_log(raw)
        first = next(s for s in spans if "error TS2322" in s.text)
        assert first.protected
        assert "const port: number" in first.text
        second = next(s for s in spans if "error TS2345" in s.text)
        assert second.protected
        assert "error TS2322" not in second.text

    def test_cargo_build_error_details_stay_with_the_error_line(self) -> None:
        raw = "\n".join(
            [
                "   Compiling demo v0.1.0 (/repo)",
                "error[E0308]: mismatched types",
                " --> src/main.rs:5:18",
                "  |",
                '5 |     let count: u32 = "five";',
                "  |              ---   ^^^^^^ expected `u32`, found `&str`",
                "error: could not compile `demo` due to 1 previous error",
            ]
        )
        spans = chunk_test_log(raw)
        mismatch = next(s for s in spans if "error[E0308]" in s.text)
        assert mismatch.protected
        assert "--> src/main.rs" in mismatch.text
        compile_error = next(s for s in spans if s.text.startswith("error: could not compile"))
        assert compile_error.protected

    def test_jest_expected_and_received_stay_with_the_fail_line(self) -> None:
        raw = "\n".join(
            [
                "PASS src/utils/format.test.ts",
                "FAIL src/services/sum.test.ts",
                "  ● sum › adds two numbers",
                "",
                "    expect(received).toBe(expected) // Object.is equality",
                "",
                "    Expected: 5",
                "    Received: 4",
                "",
                "Test Suites: 1 failed, 1 passed, 2 total",
            ]
        )
        spans = chunk_test_log(raw)
        fail = next(s for s in spans if s.text.startswith("FAIL src/services/sum.test.ts"))
        assert fail.protected
        assert "Expected: 5" in fail.text and "Received: 4" in fail.text
        passed = next(s for s in spans if s.text.startswith("PASS "))
        assert not passed.protected

    def test_cargo_test_panic_details_stay_with_the_capture_header(self) -> None:
        raw = "\n".join(
            [
                "   Compiling demo v0.1.0 (/repo)",
                "running 2 tests",
                "test tests::adds ... ok",
                "test tests::handles_overflow ... FAILED",
                "",
                "failures:",
                "",
                "---- tests::handles_overflow stdout ----",
                "thread 'tests::handles_overflow' panicked at src/lib.rs:31:9:",
                "attempt to multiply with overflow",
                "",
                "test result: FAILED. 1 passed; 1 failed; 0 ignored",
            ]
        )
        spans = chunk_test_log(raw)
        panic = next(
            s for s in spans if s.text.startswith("---- tests::handles_overflow stdout ----")
        )
        assert panic.protected
        assert "panicked at" in panic.text and "overflow" in panic.text
        failed = next(s for s in spans if s.text.startswith("test tests::handles_overflow"))
        assert failed.protected
        passed = next(s for s in spans if s.text.startswith("test tests::adds"))
        assert not passed.protected

    def test_python_pytest_chunking_is_stable(self) -> None:
        raw = "\n".join(
            [
                "tests/test_math.py::test_add PASSED",
                "tests/test_math.py::test_sub PASSED",
                "=== FAILURES ===",
                "___ test_divide ___",
                "Traceback (most recent call last):",
                '  File "src/calc.py", line 3, in divide',
                "    return a / b",
                "ZeroDivisionError: division by zero",
                "FAILED tests/test_math.py::test_divide - ZeroDivisionError",
                "=== 1 failed, 2 passed in 0.1s ===",
            ]
        )
        spans = chunk_test_log(raw)
        assert [(s.text, s.protected) for s in spans] == [
            ("tests/test_math.py::test_add PASSED", False),
            ("tests/test_math.py::test_sub PASSED", False),
            ("=== FAILURES ===", False),
            ("___ test_divide ___", False),
            (
                "Traceback (most recent call last):\n"
                '  File "src/calc.py", line 3, in divide\n'
                "    return a / b\n"
                "ZeroDivisionError: division by zero",
                True,
            ),
            ("FAILED tests/test_math.py::test_divide - ZeroDivisionError", True),
            ("=== 1 failed, 2 passed in 0.1s ===", False),
        ]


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
