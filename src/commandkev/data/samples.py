"""Deterministic, multilingual startup samples for `AgentTraceRecord`.

The repository never commits ``*.jsonl`` files. These samples are generated on demand by
``kev sample-traces``, ``examples/sample_traces.py`` and the GUI endpoint
``GET /ui/api/datasets/sample-traces``, so a first-time user can try ``kev extract --traces``
and the "upload traces" screen without writing a record by hand.

Each task is internally consistent: the command, test log, grep hits, stack/error line and
unified diff all describe the same file and line. Rust tasks are either a compile error or a
test failure, never both, and only independent passing lines are shuffled by the seed.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from ..cli_result import CliResult
from ..schemas import AgentTraceRecord, TraceAction, TraceToolOutput

DEFAULT_NUM_TASKS = 9
DEFAULT_SEED = 42
MIN_NUM_TASKS = 1
MAX_NUM_TASKS = 100
LANGUAGES: tuple[str, ...] = ("python", "typescript", "rust")


class _Spec:
    """One internally consistent sample task."""

    def __init__(
        self,
        *,
        language: str,
        repo: str,
        path: str,
        symbol: str,
        kind: str,
        intent: str,
        error_type: str,
        error_message: str,
        test_path: str,
        first_command: str,
        retest_command: str,
        drift_file: str,
        preamble: Sequence[str],
        noise: Sequence[str] = (),
        noise_blocks: Sequence[Sequence[str]] = (),
        marker: str | None = None,
        failure: Sequence[str],
        epilogue: Sequence[str] = (),
        grep_context: Sequence[str],
        grep_noise_blocks: Sequence[Sequence[str]],
        diff: Sequence[str],
    ) -> None:
        self.language = language
        self.repo = repo
        self.path = path
        self.symbol = symbol
        self.kind = kind
        self.intent = intent
        self.error_type = error_type
        self.error_message = error_message
        self.test_path = test_path
        self.first_command = first_command
        self.retest_command = retest_command
        self.drift_file = drift_file
        self.preamble = tuple(preamble)
        self.noise = tuple(noise)
        self.noise_blocks = tuple(tuple(block) for block in noise_blocks)
        self.marker = marker
        self.failure = tuple(failure)
        self.epilogue = tuple(epilogue)
        self.grep_context = tuple(grep_context)
        self.grep_noise_blocks = tuple(tuple(block) for block in grep_noise_blocks)
        self.diff = tuple(diff)


_PYTEST_HEADER = (
    "============================= test session starts ==============================",
    "platform linux -- Python 3.11.9, pytest-8.3.4, pluggy-1.5.0",
    "rootdir: .",
    "collected 9 items",
)


_SPECS: tuple[_Spec, ...] = (
    # ------------------------------------------------------------------ Python
    _Spec(
        language="python",
        repo="acme/python-service",
        path="src/parser.py",
        symbol="parse_tokens",
        kind="test",
        intent="Fix SyntaxError (unexpected EOF in token stream) in src/parser.py parse_tokens",
        error_type="SyntaxError",
        error_message="unexpected EOF in token stream",
        test_path="tests/test_parser.py",
        first_command="pytest",
        retest_command="pytest -q",
        drift_file="src/metrics.py",
        preamble=_PYTEST_HEADER,
        noise=(
            "tests/test_metrics.py::test_emit_counter PASSED",
            "tests/test_banner.py::test_format_header PASSED",
            "tests/test_router_help.py::test_usage_text PASSED",
            "tests/test_storage.py::test_commit_batch PASSED",
            "tests/test_schema.py::test_validate_payload PASSED",
            "tests/test_cli_help.py::test_render_usage PASSED",
            "tests/test_config.py::test_load_defaults PASSED",
            "tests/test_retry.py::test_backoff_schedule PASSED",
            "tests/test_io.py::test_roundtrip PASSED",
        ),
        marker="tests/test_parser.py::test_parse_tokens FAILED",
        failure=(
            "=================================== FAILURES ===================================",
            "_____________________________ test_parse_tokens ______________________________",
            "",
            "def test_parse_tokens():",
            '    payload = read_fixture("truncated.json")',
            ">       tokens = parse_tokens(payload)",
            "E       SyntaxError: unexpected EOF in token stream",
            "",
            "src/parser.py:21: SyntaxError",
        ),
        epilogue=(
            "=========================== short test summary info ============================",
            "FAILED tests/test_parser.py::test_parse_tokens - SyntaxError: unexpected EOF",
            "========================= 1 failed, 8 passed in 0.08s =========================",
        ),
        grep_context=(
            "src/parser.py:17:# parse a JSON token stream",
            "src/parser.py:18:def parse_tokens(payload):",
            "src/parser.py:19:    tokens = []",
            "src/parser.py:20:    while True:",
            "src/parser.py:21:        tokens.append(next_token(payload))",
            "src/parser.py:22:    return tokens",
        ),
        grep_noise_blocks=(
            ("docs/changelog.md:4:parser cleanup notes",),
            ("src/metrics.py:31:def emit_counter(name):",),
            ("src/banner.py:12:def format_header(title):",),
            ("src/storage.py:44:def commit_batch(rows):",),
        ),
        diff=(
            "diff --git a/src/parser.py b/src/parser.py",
            "index 3f2a1b0..9c8d7e6 100644",
            "--- a/src/parser.py",
            "+++ b/src/parser.py",
            "@@ -17,6 +17,6 @@ def parse_tokens(payload):",
            " # parse a JSON token stream",
            " def parse_tokens(payload):",
            "     tokens = []",
            "-    while True:",
            "-        tokens.append(next_token(payload))",
            "+    while payload:",
            "+        tokens.append(next_token(payload))",
            "     return tokens",
        ),
    ),
    _Spec(
        language="python",
        repo="acme/python-service",
        path="src/calc.py",
        symbol="divide_values",
        kind="test",
        intent="Fix ZeroDivisionError (division by zero) in src/calc.py divide_values",
        error_type="ZeroDivisionError",
        error_message="division by zero",
        test_path="tests/test_calc.py",
        first_command="pytest",
        retest_command="pytest -q",
        drift_file="src/banner.py",
        preamble=_PYTEST_HEADER,
        noise=(
            "tests/test_metrics.py::test_emit_counter PASSED",
            "tests/test_banner.py::test_format_header PASSED",
            "tests/test_router_help.py::test_usage_text PASSED",
            "tests/test_storage.py::test_commit_batch PASSED",
            "tests/test_schema.py::test_validate_payload PASSED",
            "tests/test_cache.py::test_evict_lru PASSED",
            "tests/test_cli_help.py::test_render_usage PASSED",
            "tests/test_retry.py::test_backoff_schedule PASSED",
            "tests/test_io.py::test_roundtrip PASSED",
        ),
        marker="tests/test_calc.py::test_divide_values FAILED",
        failure=(
            "=================================== FAILURES ===================================",
            "_____________________________ test_divide_values _____________________________",
            "",
            "def test_divide_values():",
            "    assert divide_values(10, 2) == 5",
            ">       assert divide_values(1, 0) == 0",
            "E       ZeroDivisionError: division by zero",
            "",
            "src/calc.py:34: ZeroDivisionError",
        ),
        epilogue=(
            "=========================== short test summary info ============================",
            "FAILED tests/test_calc.py::test_divide_values - ZeroDivisionError: division by zero",
            "========================= 1 failed, 8 passed in 0.07s =========================",
        ),
        grep_context=(
            "src/calc.py:31:def divide_values(left, right):",
            "src/calc.py:32:    if right is None:",
            "src/calc.py:33:        return None",
            "src/calc.py:34:    return left / right",
        ),
        grep_noise_blocks=(
            ("docs/changelog.md:7:documented the calculator helpers",),
            ("src/metrics.py:31:def emit_counter(name):",),
            ("src/storage.py:44:def commit_batch(rows):",),
        ),
        diff=(
            "diff --git a/src/calc.py b/src/calc.py",
            "index 41c9a02..b7e3f18 100644",
            "--- a/src/calc.py",
            "+++ b/src/calc.py",
            "@@ -31,4 +31,6 @@ def divide_values(left, right):",
            " def divide_values(left, right):",
            "     if right is None:",
            "         return None",
            "-    return left / right",
            "+    if right == 0:",
            "+        return 0",
            "+    return left / right",
        ),
    ),
    _Spec(
        language="python",
        repo="acme/python-service",
        path="src/cache.py",
        symbol="evict_lru",
        kind="test",
        intent="Fix KeyError (missing cache entry) in src/cache.py evict_lru",
        error_type="KeyError",
        error_message="missing cache entry",
        test_path="tests/test_cache.py",
        first_command="pytest",
        retest_command="pytest -q",
        drift_file="src/queue.py",
        preamble=_PYTEST_HEADER,
        noise=(
            "tests/test_metrics.py::test_emit_counter PASSED",
            "tests/test_banner.py::test_format_header PASSED",
            "tests/test_router_help.py::test_usage_text PASSED",
            "tests/test_storage.py::test_commit_batch PASSED",
            "tests/test_schema.py::test_validate_payload PASSED",
            "tests/test_queue.py::test_drain PASSED",
            "tests/test_cli_help.py::test_render_usage PASSED",
            "tests/test_retry.py::test_backoff_schedule PASSED",
            "tests/test_io.py::test_roundtrip PASSED",
        ),
        marker="tests/test_cache.py::test_evict_lru FAILED",
        failure=(
            "=================================== FAILURES ===================================",
            "_______________________________ test_evict_lru ________________________________",
            "",
            "def test_evict_lru():",
            "    table = build_table()",
            ">       evict_lru(table, 'missing-key')",
            "E       KeyError: missing cache entry",
            "",
            "src/cache.py:17: KeyError",
        ),
        epilogue=(
            "=========================== short test summary info ============================",
            "FAILED tests/test_cache.py::test_evict_lru - KeyError: missing cache entry",
            "========================= 1 failed, 8 passed in 0.06s =========================",
        ),
        grep_context=(
            "src/cache.py:15:def evict_lru(table, key):",
            "src/cache.py:16:    entry = table.get(key)",
            "src/cache.py:17:    del table[key]",
            "src/cache.py:18:    return entry",
        ),
        grep_noise_blocks=(
            ("docs/changelog.md:9:cache eviction notes",),
            ("src/metrics.py:31:def emit_counter(name):",),
            ("src/queue.py:18:def drain(queue):",),
        ),
        diff=(
            "diff --git a/src/cache.py b/src/cache.py",
            "index 2ab4c10..6d9e2f4 100644",
            "--- a/src/cache.py",
            "+++ b/src/cache.py",
            "@@ -15,4 +15,5 @@ def evict_lru(table, key):",
            " def evict_lru(table, key):",
            "     entry = table.get(key)",
            "-    del table[key]",
            "+    if key in table:",
            "+        del table[key]",
            "     return entry",
        ),
    ),
    # -------------------------------------------------------------- TypeScript
    _Spec(
        language="typescript",
        repo="acme/typescript-service",
        path="src/router.ts",
        symbol="dispatchRoute",
        kind="test",
        intent="Fix TypeError in src/router.ts dispatchRoute",
        error_type="TypeError",
        error_message="Cannot read properties of undefined (reading 'path')",
        test_path="src/router.test.ts",
        first_command="npx vitest run",
        retest_command="npx vitest run src/router.test.ts --reporter=dot",
        drift_file="src/theme.ts",
        preamble=(" RUN  v2.1.8", ""),
        noise_blocks=(
            (
                "PASS src/cache.test.ts",
                "  ✓ readCache (12 ms)",
                "  ✓ writeCache (8 ms)",
            ),
            (
                "PASS src/theme.test.ts",
                "  ✓ applyTheme (9 ms)",
                "  ✓ resetTheme (4 ms)",
            ),
            (
                "PASS src/format.test.ts",
                "  ✓ formatAmount (6 ms)",
                "  ✓ formatCurrency (5 ms)",
            ),
            (
                "PASS src/metrics.test.ts",
                "  ✓ emitCounter (7 ms)",
                "  ✓ resetMetrics (3 ms)",
            ),
            (
                "PASS src/storage.test.ts",
                "  ✓ commitBatch (11 ms)",
                "  ✓ readBatch (4 ms)",
            ),
        ),
        failure=(
            "FAIL src/router.test.ts",
            "  ● dispatchRoute › resolves nested paths",
            "",
            "    TypeError: Cannot read properties of undefined (reading 'path')",
            "",
            "      20 | export function dispatchRoute(path: string): Route {",
            "      21 |   const table = buildTable();",
            "      22 |   return table[path];",
            "         |                ^",
            "      23 | }",
            "",
            "        at dispatchRoute (src/router.ts:22:18)",
            "        at src/router.test.ts:12:5",
            "",
            "Test Files  1 failed | 5 passed (6)",
            "     Tests  1 failed | 10 passed (11)",
            "  Start at  12:34:56",
            "  Duration  1.23s",
        ),
        grep_context=(
            "src/router.ts:19:export function dispatchRoute(path: string): Route {",
            "src/router.ts:20:  const table = buildTable();",
            "src/router.ts:21:  const key = normalize(path);",
            "src/router.ts:22:  return table[path];",
            "src/router.ts:23:}",
        ),
        grep_noise_blocks=(
            ("docs/changelog.md:6:routing notes",),
            ("src/theme.ts:10:export function applyTheme(theme: string) {",),
            ("src/metrics.ts:31:export function emitCounter(name: string) {",),
        ),
        diff=(
            "diff --git a/src/router.ts b/src/router.ts",
            "index 1a2b3c4..5d6e7f8 100644",
            "--- a/src/router.ts",
            "+++ b/src/router.ts",
            "@@ -19,5 +19,5 @@ export function dispatchRoute(path: string): Route {",
            " export function dispatchRoute(path: string): Route {",
            "   const table = buildTable();",
            "   const key = normalize(path);",
            "-  return table[path];",
            "+  return table[key] ?? notFound(path);",
            " }",
        ),
    ),
    _Spec(
        language="typescript",
        repo="acme/typescript-service",
        path="src/amount.ts",
        symbol="formatAmount",
        kind="compile",
        intent="Fix error TS2322 in src/amount.ts formatAmount",
        error_type="error TS2322",
        error_message="Type 'string' is not assignable to type 'number'",
        test_path="",
        first_command="npx tsc --noEmit",
        retest_command="npx tsc --noEmit --pretty false",
        drift_file="src/theme.ts",
        preamble=(
            "src/auth.ts(4,7): warning TS6133: 'legacyToken' is declared but its value is never read.",
            "src/cache.ts(18,3): warning TS6133: 'capacity' is declared but its value is never read.",
            "src/client.ts(9,5): warning TS6196: 'HttpClient' is declared but never used.",
            "src/config.ts(14,1): warning TS6133: 'debug' is declared but its value is never read.",
            "src/env.ts(3,7): warning TS6133: 'rawEnv' is declared but its value is never read.",
            "src/errors.ts(22,3): warning TS6196: 'RecoverableError' is declared but never used.",
            "src/flags.ts(11,9): warning TS6133: 'featureFlags' is declared but its value is never read.",
            "src/http.ts(7,5): warning TS6196: 'RequestOptions' is declared but never used.",
            "src/amount.ts(41,9): error TS2322: Type 'string' is not assignable to type 'number'.",
            "src/format.ts(12,7): warning TS6196: 'Formatter' is declared but never used.",
            "src/i18n.ts(5,9): warning TS6133: 'catalog' is declared but its value is never read.",
            "src/log.ts(16,3): warning TS6133: 'prefix' is declared but its value is never read.",
            "src/metrics.ts(8,7): warning TS6196: 'Counter' is declared but never used.",
            "src/queue.ts(27,5): warning TS6133: 'pending' is declared but its value is never read.",
            "src/retry.ts(12,9): warning TS6133: 'attempt' is declared but its value is never read.",
            "src/storage.ts(33,3): warning TS6196: 'Batch' is declared but never used.",
            "src/theme.ts(8,3): warning TS6133: 'legacyTheme' is declared but its value is never read.",
            "src/time.ts(4,7): warning TS6133: 'clock' is declared but its value is never read.",
            "",
            "Found 1 error in src/amount.ts:41",
        ),
        failure=(),
        grep_context=(
            "src/amount.ts:39:export function formatAmount(value: number): string {",
            "src/amount.ts:40:  const normalized = Number(value);",
            "src/amount.ts:41:  const exact: number = normalized.toFixed(2);",
            "src/amount.ts:42:  return exact.toFixed(2);",
            "src/amount.ts:43:}",
        ),
        grep_noise_blocks=(
            ("docs/changelog.md:5:formatting helpers",),
            ("src/theme.ts:10:export function applyTheme(theme: string) {",),
            ("src/metrics.ts:31:export function emitCounter(name: string) {",),
        ),
        diff=(
            "diff --git a/src/amount.ts b/src/amount.ts",
            "index 7e8f9a0..1b2c3d4 100644",
            "--- a/src/amount.ts",
            "+++ b/src/amount.ts",
            "@@ -39,5 +39,5 @@ export function formatAmount(value: number): string {",
            " export function formatAmount(value: number): string {",
            "   const normalized = Number(value);",
            "-  const exact: number = normalized.toFixed(2);",
            "+  const exact: string = normalized.toFixed(2);",
            "   return exact.toFixed(2);",
            " }",
        ),
    ),
    _Spec(
        language="typescript",
        repo="acme/typescript-service",
        path="src/session.ts",
        symbol="refreshSession",
        kind="test",
        intent="Fix AuthError (token expired) in src/session.ts refreshSession",
        error_type="AuthError",
        error_message="token expired",
        test_path="src/session.test.ts",
        first_command="npx vitest run",
        retest_command="npx vitest run src/session.test.ts --reporter=dot",
        drift_file="src/metrics.ts",
        preamble=(" RUN  v2.1.8", ""),
        noise_blocks=(
            (
                "PASS src/cache.test.ts",
                "  ✓ readCache (12 ms)",
                "  ✓ writeCache (8 ms)",
            ),
            (
                "PASS src/theme.test.ts",
                "  ✓ applyTheme (9 ms)",
                "  ✓ resetTheme (4 ms)",
            ),
            (
                "PASS src/format.test.ts",
                "  ✓ formatAmount (6 ms)",
                "  ✓ formatCurrency (5 ms)",
            ),
            (
                "PASS src/metrics.test.ts",
                "  ✓ emitCounter (7 ms)",
                "  ✓ resetMetrics (3 ms)",
            ),
            (
                "PASS src/storage.test.ts",
                "  ✓ commitBatch (11 ms)",
                "  ✓ readBatch (4 ms)",
            ),
        ),
        failure=(
            "FAIL src/session.test.ts",
            "  ● refreshSession › rotates an expired token",
            "",
            "    AuthError: token expired",
            "",
            "      55 | export function refreshSession(token: string): Session {",
            "      56 |   const current = store.get(token);",
            "      57 |   // token may have expired",
            "      58 |   return auth.refresh(token);",
            "         |        ^",
            "      59 | }",
            "",
            "        at refreshSession (src/session.ts:58:10)",
            "        at src/session.test.ts:21:5",
            "",
            "Test Files  1 failed | 5 passed (6)",
            "     Tests  1 failed | 10 passed (11)",
            "  Start at  12:35:02",
            "  Duration  1.19s",
        ),
        grep_context=(
            "src/session.ts:55:export function refreshSession(token: string): Session {",
            "src/session.ts:56:  const current = store.get(token);",
            "src/session.ts:57:  // token may have expired",
            "src/session.ts:58:  return auth.refresh(token);",
            "src/session.ts:59:}",
        ),
        grep_noise_blocks=(
            ("docs/changelog.md:8:session refresh notes",),
            ("src/theme.ts:10:export function applyTheme(theme: string) {",),
            ("src/metrics.ts:31:export function emitCounter(name: string) {",),
        ),
        diff=(
            "diff --git a/src/session.ts b/src/session.ts",
            "index 3c4d5e6..7f8a9b0 100644",
            "--- a/src/session.ts",
            "+++ b/src/session.ts",
            "@@ -55,5 +55,5 @@ export function refreshSession(token: string): Session {",
            " export function refreshSession(token: string): Session {",
            "   const current = store.get(token);",
            "   // token may have expired",
            "-  return auth.refresh(token);",
            "+  return current ?? auth.refresh(token);",
            " }",
        ),
    ),
    # -------------------------------------------------------------------- Rust
    _Spec(
        language="rust",
        repo="acme/rust-service",
        path="src/engine.rs",
        symbol="parse_header",
        kind="compile",
        intent="Fix compile error E0308 in src/engine.rs parse_header",
        error_type="error[E0308]",
        error_message="mismatched types",
        test_path="",
        first_command="cargo test --test engine --no-run",
        retest_command="cargo test --test engine --quiet",
        drift_file="src/metrics.rs",
        preamble=(
            "   Compiling serde v1.0.210",
            "   Compiling serde_json v1.0.128",
            "   Compiling log v0.4.22",
            "   Compiling once_cell v1.20.1",
            "   Compiling memchr v2.7.4",
            "   Compiling itoa v1.0.11",
            "   Compiling ryu v1.0.18",
            "   Compiling autocfg v1.4.0",
            "   Compiling anyhow v1.0.89",
            "   Compiling thiserror v1.0.64",
            "   Compiling app v0.1.2",
        ),
        failure=(
            "error[E0308]: mismatched types",
            "  --> src/engine.rs:42:9",
            "   |",
            "40 | pub fn parse_header(bytes: &[u8]) -> Header {",
            "   |        ------------ expected `Header`",
            "41 |     assert!(bytes.len() >= 4);",
            "42 |     let magic: u16 = bytes[0];",
            "   |         -----        ^^^^^^^^ expected `u16`, found `u8`",
            "   |         |",
            "   |         expected due to this",
            "   |",
            'error: could not compile `app` (bin "app" test) due to 1 previous error',
        ),
        grep_context=(
            "src/engine.rs:40:pub fn parse_header(bytes: &[u8]) -> Header {",
            "src/engine.rs:41:    assert!(bytes.len() >= 4);",
            "src/engine.rs:42:    let magic: u16 = bytes[0];",
            "src/engine.rs:43:    Header { magic, ..Header::default() }",
            "src/engine.rs:44:}",
        ),
        grep_noise_blocks=(
            ("docs/changelog.md:6:engine parsing notes",),
            ("src/metrics.rs:31:pub fn emit_counter(name: &str) {",),
            ("src/banner.rs:12:pub fn format_header(title: &str) -> String {",),
        ),
        diff=(
            "diff --git a/src/engine.rs b/src/engine.rs",
            "index 1f2e3d4..5a6b7c8 100644",
            "--- a/src/engine.rs",
            "+++ b/src/engine.rs",
            "@@ -40,5 +40,5 @@ pub fn parse_header(bytes: &[u8]) -> Header {",
            " pub fn parse_header(bytes: &[u8]) -> Header {",
            "     assert!(bytes.len() >= 4);",
            "-    let magic: u16 = bytes[0];",
            "+    let magic = u16::from(bytes[0]);",
            "     Header { magic, ..Header::default() }",
            " }",
        ),
    ),
    _Spec(
        language="rust",
        repo="acme/rust-service",
        path="src/buffer.rs",
        symbol="write_all",
        kind="test",
        intent="Fix failing test write_all in src/buffer.rs",
        error_type="panic",
        error_message="assertion failed: written == expected",
        test_path="tests/buffer.rs",
        first_command="cargo test --test buffer",
        retest_command="cargo test --test buffer write_all --quiet",
        drift_file="src/metrics.rs",
        preamble=(
            "   Compiling app v0.1.2",
            "    Finished `test` profile [unoptimized + debuginfo] target(s) in 0.48s",
            "     Running tests/buffer.rs (target/debug/deps/buffer-abc123)",
            "",
            "running 9 tests",
        ),
        noise=(
            "test buffer::tests::append_empty ................ ok",
            "test buffer::tests::append_small ................ ok",
            "test buffer::tests::capacity .................... ok",
            "test buffer::tests::clear ....................... ok",
            "test buffer::tests::flush ....................... ok",
            "test buffer::tests::len ......................... ok",
            "test buffer::tests::new ......................... ok",
            "test buffer::tests::with_capacity ............... ok",
        ),
        marker="test buffer::tests::write_all ... FAILED",
        failure=(
            "failures:",
            "",
            "---- buffer::tests::write_all stdout ----",
            "thread 'buffer::tests::write_all' panicked at src/buffer.rs:27:5:",
            "assertion failed: written == expected",
            "note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace",
            "",
            "failures:",
            "    buffer::tests::write_all",
            "",
            "test result: FAILED. 8 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; "
            "finished in 0.00s",
        ),
        grep_context=(
            "src/buffer.rs:24:pub fn write_all(&mut self, bytes: &[u8]) {",
            "src/buffer.rs:25:    let mut written = 0;",
            "src/buffer.rs:26:    while written < bytes.len() {",
            "src/buffer.rs:27:        written += self.inner.write(&bytes[written..]);",
            "src/buffer.rs:28:    }",
            "src/buffer.rs:29:    assert_eq!(written, bytes.len());",
            "src/buffer.rs:30:}",
        ),
        grep_noise_blocks=(
            ("docs/changelog.md:11:buffer write notes",),
            ("src/metrics.rs:31:pub fn emit_counter(name: &str) {",),
            ("src/banner.rs:12:pub fn format_header(title: &str) -> String {",),
        ),
        diff=(
            "diff --git a/src/buffer.rs b/src/buffer.rs",
            "index 9d8c7b6..5a4f3e2 100644",
            "--- a/src/buffer.rs",
            "+++ b/src/buffer.rs",
            "@@ -24,7 +24,8 @@ pub fn write_all(&mut self, bytes: &[u8]) {",
            " pub fn write_all(&mut self, bytes: &[u8]) {",
            "     let mut written = 0;",
            "     while written < bytes.len() {",
            "-        written += self.inner.write(&bytes[written..]);",
            "+        let n = self.inner.write(&bytes[written..]);",
            "+        written += n;",
            "     }",
            "     assert_eq!(written, bytes.len());",
            " }",
        ),
    ),
    _Spec(
        language="rust",
        repo="acme/rust-service",
        path="src/config.rs",
        symbol="load_config",
        kind="compile",
        intent="Fix compile error E0425 in src/config.rs load_config",
        error_type="error[E0425]",
        error_message="cannot find value `DEFAULT_PORT` in this scope",
        test_path="",
        first_command="cargo test --test config --no-run",
        retest_command="cargo test --test config --quiet",
        drift_file="src/metrics.rs",
        preamble=(
            "   Compiling serde v1.0.210",
            "   Compiling serde_json v1.0.128",
            "   Compiling log v0.4.22",
            "   Compiling once_cell v1.20.1",
            "   Compiling memchr v2.7.4",
            "   Compiling itoa v1.0.11",
            "   Compiling ryu v1.0.18",
            "   Compiling autocfg v1.4.0",
            "   Compiling anyhow v1.0.89",
            "   Compiling thiserror v1.0.64",
            "   Compiling app v0.1.2",
        ),
        failure=(
            "error[E0425]: cannot find value `DEFAULT_PORT` in this scope",
            "  --> src/config.rs:51:9",
            "   |",
            "49 | pub fn load_config(path: &Path) -> Config {",
            "   |        ----------- expected `Config`",
            "50 |     let text = fs::read_to_string(path).unwrap();",
            "51 |     let port = DEFAULT_PORT;",
            "   |         ^^^^^^^^^^^^ not found in this scope",
            "   |",
            'error: could not compile `app` (bin "app" test) due to 1 previous error',
        ),
        grep_context=(
            "src/config.rs:49:pub fn load_config(path: &Path) -> Config {",
            "src/config.rs:50:    let text = fs::read_to_string(path).unwrap();",
            "src/config.rs:51:    let port = DEFAULT_PORT;",
            "src/config.rs:52:    Config::from_toml(&text, port)",
            "src/config.rs:53:}",
        ),
        grep_noise_blocks=(
            ("docs/changelog.md:13:config loading notes",),
            ("src/metrics.rs:31:pub fn emit_counter(name: &str) {",),
            ("src/banner.rs:12:pub fn format_header(title: &str) -> String {",),
        ),
        diff=(
            "diff --git a/src/config.rs b/src/config.rs",
            "index 4c5d6e7..8f9a0b1 100644",
            "--- a/src/config.rs",
            "+++ b/src/config.rs",
            "@@ -49,5 +49,5 @@ pub fn load_config(path: &Path) -> Config {",
            " pub fn load_config(path: &Path) -> Config {",
            "     let text = fs::read_to_string(path).unwrap();",
            "-    let port = DEFAULT_PORT;",
            "+    let port = 8081;",
            "     Config::from_toml(&text, port)",
            " }",
        ),
    ),
)


def _join_blocks(blocks: Iterable[Sequence[str]]) -> list[str]:
    lines: list[str] = []
    for index, block in enumerate(blocks):
        if index:
            lines.append("--")
        lines.extend(block)
    return lines


def _python_log(spec: _Spec, rng: random.Random) -> str:
    passing = list(spec.noise)
    rng.shuffle(passing)
    midpoint = len(passing) // 2
    items = [*passing[:midpoint], spec.marker or "", *passing[midpoint:]]
    total = len(items)
    numbered = [
        f"{item} [{int(round((index + 1) / total * 100)):3d}%]" for index, item in enumerate(items)
    ]
    return "\n".join([*spec.preamble, "", *numbered, "", *spec.failure, *spec.epilogue])


def _typescript_test_log(spec: _Spec, rng: random.Random) -> str:
    blocks = list(spec.noise_blocks)
    rng.shuffle(blocks)
    lines = [*spec.preamble]
    for block in blocks:
        lines.extend(block)
    lines.extend(spec.failure)
    return "\n".join(lines)


def _rust_test_log(spec: _Spec, rng: random.Random) -> str:
    passing = list(spec.noise)
    rng.shuffle(passing)
    midpoint = len(passing) // 2
    items = [*passing[:midpoint], spec.marker or "", *passing[midpoint:]]
    return "\n".join([*spec.preamble, *items, "", *spec.failure])


def _test_log(spec: _Spec, rng: random.Random) -> str:
    if spec.language == "python":
        return _python_log(spec, rng)
    if spec.language == "typescript":
        if spec.kind == "test":
            return _typescript_test_log(spec, rng)
        return "\n".join([*spec.preamble, *spec.failure])
    if spec.kind == "test":
        return _rust_test_log(spec, rng)
    return "\n".join([*spec.preamble, *spec.failure])


def _grep_output(spec: _Spec) -> str:
    return "\n".join([*spec.grep_context, "--", *_join_blocks(spec.grep_noise_blocks)])


def _git_diff(spec: _Spec) -> str:
    return "\n".join(spec.diff)


def _actions(spec: _Spec) -> list[TraceAction]:
    allowed = [spec.path, *([spec.test_path] if spec.test_path else [])]
    target_files = [spec.path, *([spec.test_path] if spec.test_path else [])]
    return [
        TraceAction(
            step=0,
            action=spec.first_command,
            target_files=target_files,
            allowed_scope=allowed,
            succeeded=False,
            error_type=spec.error_type,
            error_message=spec.error_message,
        ),
        TraceAction(
            step=1,
            action=spec.first_command,
            target_files=[spec.path],
            allowed_scope=allowed,
            succeeded=False,
            error_type=spec.error_type,
            error_message=spec.error_message,
        ),
        TraceAction(
            step=2,
            action=f"edit unrelated file {spec.drift_file}",
            target_files=[spec.drift_file],
            allowed_scope=allowed,
            succeeded=True,
        ),
        TraceAction(
            step=3,
            action=spec.retest_command,
            target_files=[spec.path],
            allowed_scope=allowed,
            succeeded=True,
        ),
    ]


def generate_sample_traces(
    num_tasks: int = DEFAULT_NUM_TASKS,
    *,
    seed: int = DEFAULT_SEED,
) -> list[AgentTraceRecord]:
    """Generate deterministic multilingual startup samples (Python / TypeScript / Rust)."""
    if num_tasks < MIN_NUM_TASKS:
        raise ValueError(f"num_tasks must be >= {MIN_NUM_TASKS}, got {num_tasks}")

    rng = random.Random(seed)
    traces: list[AgentTraceRecord] = []
    # `_SPECS` is grouped per language; interleave languages so the default 9 tasks
    # contain three Python, three TypeScript and three Rust records.
    variants = len(_SPECS) // len(LANGUAGES)
    for idx in range(num_tasks):
        language_index = idx % len(LANGUAGES)
        variant = (idx // len(LANGUAGES)) % variants
        spec = _SPECS[language_index * variants + variant]
        traces.append(
            AgentTraceRecord(
                task_id=f"sample-{idx:04d}",
                repo=spec.repo,
                intent=spec.intent,
                session_context=f"Replaying {spec.first_command} to reproduce {spec.error_type}",
                language=spec.language,
                source="sample",
                tool_outputs=[
                    TraceToolOutput(
                        output_id=f"testlog-{idx}",
                        source_type="test_log",
                        text=_test_log(spec, rng),
                    ),
                    TraceToolOutput(
                        output_id=f"grep-{idx}",
                        source_type="grep_output",
                        text=_grep_output(spec),
                    ),
                ],
                actions=_actions(spec),
                git_diff=_git_diff(spec),
            )
        )
    return traces


def traces_to_jsonl(traces: Sequence[AgentTraceRecord]) -> str:
    """Serialize traces as newline-delimited JSON (one `AgentTraceRecord` per line)."""
    return "".join(f"{record.model_dump_json()}\n" for record in traces)


def traces_to_json(traces: Sequence[AgentTraceRecord]) -> str:
    """Serialize traces as a pretty-printed JSON array (schema inspection)."""
    return json.dumps(
        [record.model_dump(mode="json") for record in traces], indent=2, ensure_ascii=False
    )


def _write_sample_file(path: Path, traces: Sequence[AgentTraceRecord], fmt: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = traces_to_jsonl(traces) if fmt == "jsonl" else f"{traces_to_json(traces)}\n"
    path.write_text(payload, encoding="utf-8")


def _silence_broken_pipe() -> None:
    """Redirect stdout to devnull so interpreter shutdown cannot print a traceback."""
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        os.close(devnull)
    except OSError:
        pass


def cmd_sample_traces(args: argparse.Namespace) -> CliResult:
    """Run ``kev sample-traces`` and return the shared CLI result contract."""
    num_tasks = int(args.num_tasks)
    summary: dict[str, Any] = {
        "command": "sample-traces",
        "num_tasks": num_tasks,
        "seed": int(args.seed),
        "format": args.format,
        "out": str(args.out) if args.out else None,
    }
    if num_tasks < MIN_NUM_TASKS or num_tasks > MAX_NUM_TASKS:
        message = f"--num-tasks must be between {MIN_NUM_TASKS} and {MAX_NUM_TASKS}"
        print(f"kev sample-traces: {message} (got {num_tasks})", file=sys.stderr)
        return CliResult(summary={**summary, "error": message}, exit_code=2, text="")
    if args.json and not args.out:
        message = "--json --out is required to emit the summary; stdout is reserved for the sample"
        print(f"kev sample-traces: {message}", file=sys.stderr)
        return CliResult(summary={**summary, "error": message}, exit_code=2, text="")

    traces = generate_sample_traces(num_tasks, seed=int(args.seed))
    present = {trace.language for trace in traces}
    summary["languages"] = [language for language in LANGUAGES if language in present]
    summary["records"] = len(traces)
    if args.out:
        _write_sample_file(Path(args.out), traces, args.format)
        return CliResult(summary=summary, exit_code=0, text=None)
    payload = traces_to_jsonl(traces) if args.format == "jsonl" else traces_to_json(traces)
    try:
        sys.stdout.write(payload.rstrip("\n") + "\n")
        sys.stdout.flush()
    except BrokenPipeError:
        _silence_broken_pipe()
    return CliResult(summary=summary, exit_code=0, text="")


def register_subparser(subparsers: Any, common: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register the ``sample-traces`` subcommand; ``cli.py`` wires the handler in."""
    parser = subparsers.add_parser(
        "sample-traces",
        parents=[common],
        help="Generate deterministic Python / TypeScript / Rust AgentTraceRecord samples",
        description=(
            "Write startup samples for `kev extract --traces` and the GUI upload screen. "
            "By default 9 tasks (3 each of Python, TypeScript and Rust) go to stdout as JSONL."
        ),
    )
    parser.add_argument(
        "--out",
        default=None,
        help=(
            "Write the sample file here. When omitted, the sample is written to stdout: "
            "JSONL by default, or a JSON array with --format json"
        ),
    )
    parser.add_argument(
        "--num-tasks",
        type=int,
        default=DEFAULT_NUM_TASKS,
        help=f"Number of tasks to generate (1-{MAX_NUM_TASKS}, default: %(default)s)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for deterministic output (default: %(default)s)",
    )
    parser.add_argument(
        "--format",
        choices=("jsonl", "json"),
        default="jsonl",
        help="Output format: JSONL (one record per line) or a JSON array (default: %(default)s)",
    )
    return parser


__all__ = [
    "DEFAULT_NUM_TASKS",
    "DEFAULT_SEED",
    "LANGUAGES",
    "MAX_NUM_TASKS",
    "MIN_NUM_TASKS",
    "cmd_sample_traces",
    "generate_sample_traces",
    "register_subparser",
    "traces_to_json",
    "traces_to_jsonl",
]
