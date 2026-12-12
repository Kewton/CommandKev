"""Deterministic, multilingual startup samples for `AgentTraceRecord`.

The repository never commits ``*.jsonl`` files. These samples are generated on demand by
``kev sample-traces``, ``examples/sample_traces.py`` and the GUI endpoint
``GET /ui/api/datasets/sample-traces``, so a first-time user can try ``kev extract --traces``
and the "upload traces" screen without writing a record by hand.

The output covers Python, TypeScript and Rust (three tasks each by default), keeps relative
paths only (no local absolute paths), and produces both positive and negative spans plus the
four Guard shapes: first failure, repeated failure, scope drift and a successful retest after
the edit.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Sequence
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
    """One sample task template for a language."""

    def __init__(
        self,
        *,
        language: str,
        repo: str,
        path: str,
        symbol: str,
        error_type: str,
        error_message: str,
        test_path: str,
        test_command: str,
        retest_command: str,
        noise_test_lines: list[str],
        noise_grep_files: list[str],
        failure_block: list[str],
        grep_block: list[str],
    ) -> None:
        self.language = language
        self.repo = repo
        self.path = path
        self.symbol = symbol
        self.error_type = error_type
        self.error_message = error_message
        self.test_path = test_path
        self.test_command = test_command
        self.retest_command = retest_command
        self.noise_test_lines = noise_test_lines
        self.noise_grep_files = noise_grep_files
        self.failure_block = failure_block
        self.grep_block = grep_block


_SPECS: tuple[_Spec, ...] = (
    _Spec(
        language="python",
        repo="acme/python-service",
        path="src/parser.py",
        symbol="parse_tokens",
        error_type="SyntaxError",
        error_message="unexpected EOF in token stream",
        test_path="tests/test_parser.py",
        test_command="pytest tests/test_parser.py",
        retest_command="pytest tests/test_parser.py -q",
        noise_test_lines=[
            "tests/test_metrics.py::test_emit_counter PASSED in 0.02s",
            "tests/test_banner.py::test_format_header PASSED in 0.01s",
            "tests/test_cli_help.py::test_render_usage PASSED in 0.01s",
        ],
        noise_grep_files=["src/metrics.py", "src/banner.py"],
        failure_block=[
            "=== FAILURES ===",
            "Traceback (most recent call last):",
            '  File "src/parser.py", line 21, in parse_tokens',
            "    raise SyntaxError('unexpected EOF in token stream')",
            "SyntaxError: unexpected EOF in token stream",
            "FAILED tests/test_parser.py::test_parse_tokens - SyntaxError: unexpected EOF",
        ],
        grep_block=[
            "src/parser.py:18:def parse_tokens(payload):",
            "src/parser.py:19:    # bug near SyntaxError",
        ],
    ),
    _Spec(
        language="python",
        repo="acme/python-service",
        path="src/calc.py",
        symbol="divide_values",
        error_type="ZeroDivisionError",
        error_message="division by zero",
        test_path="tests/test_calc.py",
        test_command="pytest tests/test_calc.py",
        retest_command="pytest tests/test_calc.py -q",
        noise_test_lines=[
            "tests/test_metrics.py::test_emit_counter PASSED in 0.02s",
            "tests/test_banner.py::test_format_header PASSED in 0.01s",
            "tests/test_parser.py::test_parse_tokens PASSED in 0.03s",
        ],
        noise_grep_files=["src/metrics.py", "src/banner.py"],
        failure_block=[
            "=== FAILURES ===",
            "Traceback (most recent call last):",
            '  File "src/calc.py", line 34, in divide_values',
            "    return left / right",
            "ZeroDivisionError: division by zero",
            "FAILED tests/test_calc.py::test_divide_values - ZeroDivisionError: division by zero",
        ],
        grep_block=[
            "src/calc.py:31:def divide_values(left, right):",
            "src/calc.py:32:    # bug near ZeroDivisionError",
        ],
    ),
    _Spec(
        language="python",
        repo="acme/python-service",
        path="src/cache.py",
        symbol="evict_lru",
        error_type="KeyError",
        error_message="missing cache entry",
        test_path="tests/test_cache.py",
        test_command="pytest tests/test_cache.py",
        retest_command="pytest tests/test_cache.py -q",
        noise_test_lines=[
            "tests/test_metrics.py::test_emit_counter PASSED in 0.02s",
            "tests/test_banner.py::test_format_header PASSED in 0.01s",
            "tests/test_router_help.py::test_dispatch_route_docs PASSED in 0.01s",
        ],
        noise_grep_files=["src/metrics.py", "src/banner.py"],
        failure_block=[
            "=== FAILURES ===",
            "Traceback (most recent call last):",
            '  File "src/cache.py", line 17, in evict_lru',
            "    return table.pop(key)",
            "KeyError: missing cache entry",
            "FAILED tests/test_cache.py::test_evict_lru - KeyError: missing cache entry",
        ],
        grep_block=[
            "src/cache.py:15:def evict_lru(table, key):",
            "src/cache.py:16:    # bug near KeyError",
        ],
    ),
    _Spec(
        language="typescript",
        repo="acme/typescript-service",
        path="src/router.ts",
        symbol="dispatchRoute",
        error_type="TypeError",
        error_message="Cannot read properties of undefined (reading 'path')",
        test_path="src/router.test.ts",
        test_command="npx vitest run src/router.test.ts",
        retest_command="npx vitest run src/router.test.ts --reporter=dot",
        noise_test_lines=[
            " PASS src/cache.test.ts > readCache",
            " PASS src/theme.test.ts > applyTheme",
            " PASS src/format.test.ts > formatAmount",
        ],
        noise_grep_files=["src/theme.ts", "src/metrics.ts"],
        failure_block=[
            " FAIL src/router.test.ts > dispatchRoute",
            "TypeError: Cannot read properties of undefined (reading 'path')",
            " ❯ src/router.ts:24:18",
            " ❯ src/router.test.ts:12:5",
            " Test Files  1 failed | 2 passed (3)",
            "      Tests  1 failed | 6 passed (7)",
        ],
        grep_block=[
            "src/router.ts:22:export function dispatchRoute(path) {",
            "src/router.ts:23:  return table[path];",
        ],
    ),
    _Spec(
        language="typescript",
        repo="acme/typescript-service",
        path="src/amount.ts",
        symbol="formatAmount",
        error_type="RangeError",
        error_message="Invalid array length",
        test_path="src/amount.test.ts",
        test_command="npx vitest run src/amount.test.ts",
        retest_command="npx vitest run src/amount.test.ts --reporter=dot",
        noise_test_lines=[
            " PASS src/cache.test.ts > readCache",
            " PASS src/theme.test.ts > applyTheme",
            " PASS src/router.test.ts > dispatchRoute",
        ],
        noise_grep_files=["src/theme.ts", "src/metrics.ts"],
        failure_block=[
            " FAIL src/amount.test.ts > formatAmount",
            "RangeError: Invalid array length",
            " ❯ src/amount.ts:41:12",
            " ❯ src/amount.test.ts:9:5",
            " Test Files  1 failed | 2 passed (3)",
        ],
        grep_block=[
            "src/amount.ts:38:export function formatAmount(value) {",
            "src/amount.ts:39:  return value.toFixed(2);",
        ],
    ),
    _Spec(
        language="typescript",
        repo="acme/typescript-service",
        path="src/session.ts",
        symbol="refreshSession",
        error_type="AuthError",
        error_message="token expired",
        test_path="src/session.test.ts",
        test_command="npx vitest run src/session.test.ts",
        retest_command="npx vitest run src/session.test.ts --reporter=dot",
        noise_test_lines=[
            " PASS src/cache.test.ts > readCache",
            " PASS src/theme.test.ts > applyTheme",
            " PASS src/amount.test.ts > formatAmount",
        ],
        noise_grep_files=["src/theme.ts", "src/metrics.ts"],
        failure_block=[
            " FAIL src/session.test.ts > refreshSession",
            "AuthError: token expired",
            " ❯ src/session.ts:58:15",
            " ❯ src/session.test.ts:21:5",
            " Test Files  1 failed | 2 passed (3)",
        ],
        grep_block=[
            "src/session.ts:55:export function refreshSession(token) {",
            "src/session.ts:56:  return auth.refresh(token);",
        ],
    ),
    _Spec(
        language="rust",
        repo="acme/rust-service",
        path="src/engine.rs",
        symbol="parse_header",
        error_type="error[E0308]",
        error_message="mismatched types",
        test_path="tests/engine.rs",
        test_command="cargo test --test engine parse_header",
        retest_command="cargo test --test engine parse_header --quiet",
        noise_test_lines=[
            "   Compiling app v0.1.2",
            "    Finished test [unoptimized + debuginfo] target(s) in 0.42s",
            "     Running unittests (target/debug/deps/app-1a2b3c)",
            "test math::tests::adds_numbers ................ ok",
        ],
        noise_grep_files=["src/metrics.rs", "src/banner.rs"],
        failure_block=[
            "test engine::tests::parse_header ... FAILED",
            "---- engine::tests::parse_header stdout ----",
            "thread 'engine::tests::parse_header' panicked at src/engine.rs:42:9:",
            "assertion `left == right` failed",
            "error[E0308]: mismatched types",
            "test result: FAILED. 1 passed; 1 failed",
        ],
        grep_block=[
            "src/engine.rs:40:pub fn parse_header(bytes: &[u8]) -> Header {",
            "src/engine.rs:41:    let magic = bytes[0];",
        ],
    ),
    _Spec(
        language="rust",
        repo="acme/rust-service",
        path="src/buffer.rs",
        symbol="write_all",
        error_type="error[E0502]",
        error_message="cannot borrow as mutable",
        test_path="tests/buffer.rs",
        test_command="cargo test --test buffer write_all",
        retest_command="cargo test --test buffer write_all --quiet",
        noise_test_lines=[
            "   Compiling app v0.1.2",
            "    Finished test [unoptimized + debuginfo] target(s) in 0.38s",
            "     Running unittests (target/debug/deps/app-4d5e6f)",
            "test math::tests::adds_numbers ................ ok",
        ],
        noise_grep_files=["src/metrics.rs", "src/banner.rs"],
        failure_block=[
            "test buffer::tests::write_all ... FAILED",
            "---- buffer::tests::write_all stdout ----",
            "thread 'buffer::tests::write_all' panicked at src/buffer.rs:27:5:",
            "assertion failed: written == expected",
            "error[E0502]: cannot borrow as mutable",
            "test result: FAILED. 1 passed; 1 failed",
        ],
        grep_block=[
            "src/buffer.rs:24:pub fn write_all(&mut self, bytes: &[u8]) {",
            "src/buffer.rs:25:    self.inner.write(bytes);",
        ],
    ),
    _Spec(
        language="rust",
        repo="acme/rust-service",
        path="src/config.rs",
        symbol="load_config",
        error_type="error[E0425]",
        error_message="cannot find value",
        test_path="tests/config.rs",
        test_command="cargo test --test config load_config",
        retest_command="cargo test --test config load_config --quiet",
        noise_test_lines=[
            "   Compiling app v0.1.2",
            "    Finished test [unoptimized + debuginfo] target(s) in 0.40s",
            "     Running unittests (target/debug/deps/app-7a8b9c)",
            "test math::tests::adds_numbers ................ ok",
        ],
        noise_grep_files=["src/metrics.rs", "src/banner.rs"],
        failure_block=[
            "test config::tests::load_config ... FAILED",
            "---- config::tests::load_config stdout ----",
            "thread 'config::tests::load_config' panicked at src/config.rs:51:9:",
            "assertion failed: config.port > 0",
            "error[E0425]: cannot find value",
            "test result: FAILED. 1 passed; 1 failed",
        ],
        grep_block=[
            "src/config.rs:49:pub fn load_config(path: &Path) -> Config {",
            "src/config.rs:50:    let text = fs::read_to_string(path).unwrap();",
        ],
    ),
)


def _test_log(spec: _Spec) -> str:
    lines = [*spec.noise_test_lines[:2], "", *spec.failure_block, "", *spec.noise_test_lines[2:]]
    return "\n".join(lines)


def _grep_output(spec: _Spec) -> str:
    noise = spec.noise_grep_files
    return "\n".join(
        [
            "docs/changelog.md:4:refactor of the request pipeline",
            "--",
            *spec.grep_block,
            "--",
            f"{noise[0]}:31:handler for internal telemetry",
            "--",
            f"{noise[1]}:12:helper for console output",
        ]
    )


def _git_diff(spec: _Spec) -> str:
    return "\n".join(
        [
            f"diff --git a/{spec.path} b/{spec.path}",
            f"--- a/{spec.path}",
            f"+++ b/{spec.path}",
            f"@@ -18,3 +18,5 @@ {spec.symbol}",
            f"+{spec.symbol} implementation updated",
            "+    if payload is None:",
            "+        return None",
        ]
    )


def _actions(spec: _Spec) -> list[TraceAction]:
    allowed = [spec.path, spec.test_path]
    scope_drift_file = spec.noise_grep_files[0]
    return [
        TraceAction(
            step=0,
            action=spec.test_command,
            target_files=[spec.path, spec.test_path],
            allowed_scope=allowed,
            succeeded=False,
            error_type=spec.error_type,
            error_message=spec.error_message,
        ),
        TraceAction(
            step=1,
            action=spec.test_command,
            target_files=[spec.path],
            allowed_scope=allowed,
            succeeded=False,
            error_type=spec.error_type,
            error_message=spec.error_message,
        ),
        TraceAction(
            step=2,
            action=f"edit unrelated file {scope_drift_file}",
            target_files=[scope_drift_file],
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
        noise = rng.sample(spec.noise_test_lines, k=len(spec.noise_test_lines))
        shuffled = _Spec(
            language=spec.language,
            repo=spec.repo,
            path=spec.path,
            symbol=spec.symbol,
            error_type=spec.error_type,
            error_message=spec.error_message,
            test_path=spec.test_path,
            test_command=spec.test_command,
            retest_command=spec.retest_command,
            noise_test_lines=noise,
            noise_grep_files=spec.noise_grep_files,
            failure_block=spec.failure_block,
            grep_block=spec.grep_block,
        )
        traces.append(
            AgentTraceRecord(
                task_id=f"sample-{idx:04d}",
                repo=spec.repo,
                intent=f"Fix {spec.error_type} ({spec.error_message}) in {spec.path}",
                session_context=(
                    f"Running {spec.test_path} to reproduce {spec.error_type} in {spec.path}"
                ),
                language=spec.language,
                source="sample",
                tool_outputs=[
                    TraceToolOutput(
                        output_id=f"testlog-{idx}",
                        source_type="test_log",
                        text=_test_log(shuffled),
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
        message = "--json --out is required to emit the summary; stdout is reserved for JSONL"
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
    return CliResult(summary=summary, exit_code=0, text=payload.rstrip("\n"))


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
        help="Write the sample file here (default: stdout, JSONL only)",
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
