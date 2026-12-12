"""Unit tests for test_log and grep_output structural chunkers."""

from __future__ import annotations

from commandkev.chunkers import (
    chunk_grep_output,
    chunk_test_log,
    contains_protected_marker,
    estimate_tokens,
)
from commandkev.chunkers.test_log import strip_ansi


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
        assert not contains_protected_marker("    error: str = msg")
        assert not contains_protected_marker("    warning = validate(x)")
        assert not contains_protected_marker('    error[0] = "boom"')
        assert not contains_protected_marker("FAIL because the server is down")

    def test_vitest_indented_fail_is_protected(self) -> None:
        assert contains_protected_marker(" FAIL  src/sum.test.ts > adds numbers")
        assert contains_protected_marker("FAIL src/sum.test.ts")
        assert not contains_protected_marker("FAIL because the server is down")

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

    def test_cargo_test_panic_header_keeps_the_message(self) -> None:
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
        panic = next(s for s in spans if "panicked at" in s.text)
        assert panic.protected
        assert panic.text.splitlines()[0].startswith("thread 'tests::handles_overflow' panicked at")
        assert "attempt to multiply with overflow" in panic.text
        failed = next(s for s in spans if s.text.startswith("test tests::handles_overflow"))
        assert failed.protected
        passed = next(s for s in spans if s.text.startswith("test tests::adds"))
        assert not passed.protected

    def test_panic_header_after_long_output_keeps_the_message(self) -> None:
        lines = ["   Compiling demo v0.1.0 (/repo)"]
        lines += [f"   Compiling crate_{i} v0.1.0" for i in range(40)]
        lines += [
            "running 2 tests",
            "test tests::ok ... ok",
            "test tests::panic ... FAILED",
            "",
            "failures:",
            "",
            "---- tests::panic stdout ----",
            "thread 'tests::panic' (123) panicked at src/lib.rs:9:5:",
            "boom: assertion failed",
            "",
            "test result: FAILED. 1 passed; 1 failed; 0 ignored",
        ]
        spans = chunk_test_log("\n".join(lines))
        panic = next(s for s in spans if "panicked at" in s.text)
        assert panic.protected
        assert panic.text.splitlines()[0].startswith("thread 'tests::panic' (123) panicked at")
        assert "boom: assertion failed" in panic.text

    def test_colored_tool_error_lines_are_protected(self) -> None:
        tsc_paren = "\x1b[1msrc/app.ts(3,12):\x1b[0m \x1b[31merror TS2322\x1b[0m: bad"
        tsc_dash = "\x1b[1msrc/app.ts:3:12\x1b[0m - \x1b[31merror TS2322\x1b[0m: bad"
        jest = "\x1b[31mFAIL\x1b[0m \x1b[1msrc/sum.test.ts\x1b[0m"
        cargo = "\x1b[31merror[E0308]\x1b[0m: mismatched types"
        panic = "\x1b[1mthread 'tests::x' (123) panicked at src/lib.rs:1:1:\x1b[0m"
        for line in (tsc_paren, tsc_dash, jest, cargo, panic):
            assert contains_protected_marker(line), line
        assert not contains_protected_marker("\x1b[33mwarning\x1b[0m: unused variable")

        spans = chunk_test_log("\n".join([tsc_paren, "    3   const n = 1;", tsc_dash]))
        first = next(s for s in spans if "error TS2322" in s.text)
        assert first.protected
        assert "\x1b[31m" in first.text  # the returned text keeps the color codes
        assert "const n = 1" in first.text
        second = next(s for s in spans if s.text.startswith("\x1b[1msrc/app.ts:3:12"))
        assert second.protected

    def test_colored_jest_badge_after_many_passes_keeps_fail_details(self) -> None:
        pass_line = "\x1b[42m\x1b[30m PASS \x1b[49m\x1b[39m src/features/f.test.ts"
        fail_line = "\x1b[41m\x1b[30m FAIL \x1b[49m\x1b[39m src/services/sum.test.ts"
        raw = "\n".join(
            [pass_line] * 39
            + [
                fail_line,
                "  ● sum › adds two numbers",
                "",
                "    expect(received).toBe(expected) // Object.is equality",
                "",
                "    Expected: 5",
                "    Received: 4",
            ]
        )
        spans = chunk_test_log(raw)
        pass_spans = [s for s in spans if "\x1b[42m" in s.text]
        assert len(pass_spans) == 39
        assert all(not s.protected for s in pass_spans)
        fail = next(s for s in spans if "\x1b[41m" in s.text)
        assert fail.protected
        assert fail.text.splitlines()[0] == fail_line
        assert "PASS" not in fail.text
        assert "Expected: 5" in fail.text and "Received: 4" in fail.text

    def test_colored_vitest_badge_is_a_boundary_and_protected(self) -> None:
        pass_line = "\x1b[7m PASS \x1b[27m src/a.test.ts"
        fail_line = "\x1b[41m\x1b[30m FAIL \x1b[49m\x1b[39m src/sum.test.ts > adds numbers"
        raw = "\n".join([pass_line, fail_line, "\x1b[31mAssertionError\x1b[0m: expected 5 to be 4"])
        spans = chunk_test_log(raw)
        passed = next(s for s in spans if "src/a.test.ts" in s.text)
        assert not passed.protected
        failed = next(s for s in spans if "src/sum.test.ts" in s.text)
        assert failed.protected
        assert failed.text.splitlines()[0] == fail_line
        assert "AssertionError: expected 5 to be 4" in strip_ansi(failed.text)

    def test_colored_cargo_test_failed_is_protected_and_ok_is_not(self) -> None:
        ok_line = "\x1b[32mtest tests::adds ... ok\x1b[0m"
        failed_line = "\x1b[31mtest tests::handles ... FAILED\x1b[0m"
        result_line = "\x1b[31mtest result: FAILED. 1 passed; 1 failed\x1b[0m"
        raw = "\n".join(
            [
                "   Running unittests src/lib.rs",
                ok_line,
                failed_line,
                "",
                "failures:",
                "",
                "---- tests::handles stdout ----",
                "thread 'tests::handles' panicked at src/lib.rs:1:1:",
                "boom",
                "",
                result_line,
            ]
        )
        assert contains_protected_marker(failed_line)
        assert contains_protected_marker(result_line)
        assert not contains_protected_marker(ok_line)

        spans = chunk_test_log(raw)
        passed = next(s for s in spans if "test tests::adds ... ok" in s.text)
        assert not passed.protected
        failed = next(s for s in spans if "test tests::handles ... FAILED" in s.text)
        assert failed.protected
        result = next(s for s in spans if "test result: FAILED" in s.text)
        assert result.protected

    def test_colored_tsc_with_color_between_error_and_ts_code(self) -> None:
        line = "src/app.ts(3,12): \x1b[31merror\x1b[0m\x1b[31mTS2322\x1b[0m: bad"
        assert contains_protected_marker(line)
        spans = chunk_test_log("\n".join([line, "    3   const n = 1;"]))
        first = next(s for s in spans if "error" in s.text)
        assert first.protected
        assert "const n = 1" in first.text

    def test_panic_after_39_stdout_lines_keeps_the_message(self) -> None:
        lines = ["---- tests::x stdout ----"]
        lines += [f"stdout line {i}" for i in range(39)]
        lines += [
            "\x1b[31mthread 'tests::x' (42) panicked at src/lib.rs:5:5:\x1b[0m",
            "boom message",
        ]
        spans = chunk_test_log("\n".join(lines))
        panic = next(s for s in spans if "panicked at" in s.text)
        assert panic.protected
        assert panic.text.splitlines()[0].startswith("\x1b[31mthread 'tests::x' (42) panicked at")
        assert "boom message" in panic.text
        assert not any("stdout line" in s.text for s in spans if s.protected)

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

    def test_python_traceback_with_error_variables_matches_main(self) -> None:
        # Snapshot of main (2f05f59): indented `error:` / `warning =` / `error[0]`
        # lines must not split the Traceback, and custom exceptions stay protected.
        raw = "\n".join(
            [
                "tests/test_io.py::test_load PASSED",
                "=== FAILURES ===",
                "___ test_load ___",
                "Traceback (most recent call last):",
                '  File "src/io.py", line 12, in load',
                "    error: str = msg",
                "    warning = validate(x)",
                '    error[0] = "boom"',
                "ZeroDivisionError: division by zero",
                "FAILED tests/test_io.py::test_load - ZeroDivisionError",
                "=== 1 failed, 1 passed in 0.05s ===",
            ]
        )
        spans = chunk_test_log(raw)
        assert [(s.text, s.protected) for s in spans] == [
            ("tests/test_io.py::test_load PASSED", False),
            ("=== FAILURES ===", False),
            ("___ test_load ___", False),
            (
                "Traceback (most recent call last):\n"
                '  File "src/io.py", line 12, in load\n'
                "    error: str = msg\n"
                "    warning = validate(x)\n"
                '    error[0] = "boom"\n'
                "ZeroDivisionError: division by zero",
                True,
            ),
            ("FAILED tests/test_io.py::test_load - ZeroDivisionError", True),
            ("=== 1 failed, 1 passed in 0.05s ===", False),
        ]

        custom = "\n".join(
            [
                "Traceback (most recent call last):",
                '  File "src/job.py", line 7, in run',
                "    error: str = msg",
                "    warning = validate(x)",
                "    error[0] = 'x'",
                "BoomError: something went wrong",
                "FAILED tests/test_job.py::test_run - BoomError",
            ]
        )
        assert [(s.text, s.protected) for s in chunk_test_log(custom)] == [
            (
                "Traceback (most recent call last):\n"
                '  File "src/job.py", line 7, in run\n'
                "    error: str = msg\n"
                "    warning = validate(x)\n"
                "    error[0] = 'x'\n"
                "BoomError: something went wrong",
                True,
            ),
            ("FAILED tests/test_job.py::test_run - BoomError", True),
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
