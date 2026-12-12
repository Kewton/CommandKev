"""Deterministic, multilingual startup samples for `AgentTraceRecord`.

The repository never commits ``*.jsonl`` files. These samples are generated on demand by
``kev sample-traces``, ``examples/sample_traces.py`` and the GUI endpoint
``GET /ui/api/datasets/sample-traces``, so a first-time user can try ``kev extract --traces``
and the "upload traces" screen without writing a record by hand.

Every log, grep match and diff below was captured from a small real project and then
sanitized (local paths / user names / timings removed). The sample generator only shuffles
independent passing lines; ordered lines (build, run, failure, summary) stay in place.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..cli_result import CliResult
from ..schemas import AgentTraceRecord, TraceAction, TraceToolOutput

DEFAULT_NUM_TASKS = 9
DEFAULT_SEED = 42
MIN_NUM_TASKS = 1
MAX_NUM_TASKS = 100
LANGUAGES: tuple[str, ...] = ("python", "typescript", "rust")

_SPEC_DATA: tuple[dict[str, Any], ...] = (
    {
        "repo": "acme/python-service",
        "path": "src/parser.py",
        "symbol": "parse_tokens",
        "kind": "test",
        "intent": "Fix SyntaxError (unexpected EOF in token stream) in src/parser.py parse_tokens",
        "error_type": "SyntaxError",
        "error_message": "unexpected EOF in token stream",
        "test_path": "tests/test_parser.py",
        "first_command": "pytest -v",
        "retest_command": "pytest -v --tb=short",
        "drift_file": "src/metrics.py",
        "language": "python",
        "name": "py1_parser",
        "fail_log": """\
============================= test session starts ==============================
platform darwin -- Python 3.13.5, pytest-9.2.0, pluggy-1.7.0
cachedir: .pytest_cache
rootdir: .
collecting ... collected 10 items

tests/test_misc.py::test_int_add PASSED                                  [ 10%]
tests/test_misc.py::test_str_join PASSED                                 [ 20%]
tests/test_misc.py::test_list_len PASSED                                 [ 30%]
tests/test_misc.py::test_dict_get PASSED                                 [ 40%]
tests/test_misc.py::test_truth PASSED                                    [ 50%]
tests/test_parser.py::test_parse_tokens FAILED                           [ 60%]
tests/test_utils.py::test_none PASSED                                    [ 70%]
tests/test_utils.py::test_range PASSED                                   [ 80%]
tests/test_utils.py::test_roundtrip PASSED                               [ 90%]
tests/test_utils.py::test_banner PASSED                                  [100%]

=================================== FAILURES ===================================
______________________________ test_parse_tokens _______________________________

    def test_parse_tokens():
>       assert parse_tokens([]) == []
               ^^^^^^^^^^^^^^^^

tests/test_parser.py:5:
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

payload = []

    def parse_tokens(payload):
        tokens = []
        if not payload:
>           raise SyntaxError("unexpected EOF in token stream")
E           SyntaxError: unexpected EOF in token stream

src/parser.py:4: SyntaxError
=========================== short test summary info ============================
FAILED tests/test_parser.py::test_parse_tokens - SyntaxError: unexpected EOF in token stream
========================= 1 failed, 9 passed in 0.05s ==========================
""",
        "grep": """\
1:def parse_tokens(payload):
2:    tokens = []
3:    if not payload:
4:        raise SyntaxError("unexpected EOF in token stream")
5:    for item in payload:
6:        tokens.append(item)
7:    return tokens
""",
        "diff": """\
diff --git a/src/parser.py b/src/parser.py
index 54f485c..da357ec 100644
--- a/src/parser.py
+++ b/src/parser.py
@@ -1,7 +1,7 @@
 def parse_tokens(payload):
     tokens = []
     if not payload:
-        raise SyntaxError("unexpected EOF in token stream")
+        return tokens
     for item in payload:
         tokens.append(item)
     return tokens
""",
    },
    {
        "repo": "acme/python-service",
        "path": "src/calc.py",
        "symbol": "divide_values",
        "kind": "test",
        "intent": "Fix ZeroDivisionError (division by zero) in src/calc.py divide_values",
        "error_type": "ZeroDivisionError",
        "error_message": "division by zero",
        "test_path": "tests/test_calc.py",
        "first_command": "pytest -v",
        "retest_command": "pytest -v --tb=short",
        "drift_file": "src/banner.py",
        "language": "python",
        "name": "py2_calc",
        "fail_log": """\
============================= test session starts ==============================
platform darwin -- Python 3.13.5, pytest-9.2.0, pluggy-1.7.0
cachedir: .pytest_cache
rootdir: .
collecting ... collected 10 items

tests/test_calc.py::test_divide_values FAILED                            [ 10%]
tests/test_misc.py::test_int_add PASSED                                  [ 20%]
tests/test_misc.py::test_str_join PASSED                                 [ 30%]
tests/test_misc.py::test_list_len PASSED                                 [ 40%]
tests/test_misc.py::test_dict_get PASSED                                 [ 50%]
tests/test_misc.py::test_truth PASSED                                    [ 60%]
tests/test_utils.py::test_none PASSED                                    [ 70%]
tests/test_utils.py::test_range PASSED                                   [ 80%]
tests/test_utils.py::test_roundtrip PASSED                               [ 90%]
tests/test_utils.py::test_banner PASSED                                  [100%]

=================================== FAILURES ===================================
______________________________ test_divide_values ______________________________

    def test_divide_values():
>       assert divide_values(1, 0) == 0
               ^^^^^^^^^^^^^^^^^^^

tests/test_calc.py:5:
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

left = 1, right = 0

    def divide_values(left, right):
        if right is None:
            return None
>       return left / right
               ^^^^^^^^^^^^
E       ZeroDivisionError: division by zero

src/calc.py:4: ZeroDivisionError
=========================== short test summary info ============================
FAILED tests/test_calc.py::test_divide_values - ZeroDivisionError: division by zero
========================= 1 failed, 9 passed in 0.03s ==========================
""",
        "grep": """\
1:def divide_values(left, right):
2:    if right is None:
3:        return None
4:    return left / right
""",
        "diff": """\
diff --git a/src/calc.py b/src/calc.py
index 6975525..0c16d50 100644
--- a/src/calc.py
+++ b/src/calc.py
@@ -1,4 +1,4 @@
 def divide_values(left, right):
     if right is None:
         return None
-    return left / right
+    return left / right if right else 0
""",
    },
    {
        "repo": "acme/python-service",
        "path": "src/cache.py",
        "symbol": "evict_lru",
        "kind": "test",
        "intent": "Fix KeyError ('missing') in src/cache.py evict_lru",
        "error_type": "KeyError",
        "error_message": "'missing'",
        "test_path": "tests/test_cache.py",
        "first_command": "pytest -v",
        "retest_command": "pytest -v --tb=short",
        "drift_file": "src/metrics.py",
        "language": "python",
        "name": "py3_cache",
        "fail_log": """\
============================= test session starts ==============================
platform darwin -- Python 3.13.5, pytest-9.2.0, pluggy-1.7.0
cachedir: .pytest_cache
rootdir: .
collecting ... collected 10 items

tests/test_cache.py::test_evict_lru FAILED                               [ 10%]
tests/test_misc.py::test_int_add PASSED                                  [ 20%]
tests/test_misc.py::test_str_join PASSED                                 [ 30%]
tests/test_misc.py::test_list_len PASSED                                 [ 40%]
tests/test_misc.py::test_dict_get PASSED                                 [ 50%]
tests/test_misc.py::test_truth PASSED                                    [ 60%]
tests/test_utils.py::test_none PASSED                                    [ 70%]
tests/test_utils.py::test_range PASSED                                   [ 80%]
tests/test_utils.py::test_roundtrip PASSED                               [ 90%]
tests/test_utils.py::test_banner PASSED                                  [100%]

=================================== FAILURES ===================================
________________________________ test_evict_lru ________________________________

    def test_evict_lru():
>       assert evict_lru({}, 'missing') is None
               ^^^^^^^^^^^^^^^^^^^^^^^^

tests/test_cache.py:5:
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

table = {}, key = 'missing'

    def evict_lru(table, key):
        entry = table.get(key)
>       del table[key]
            ^^^^^^^^^^
E       KeyError: 'missing'

src/cache.py:3: KeyError
=========================== short test summary info ============================
FAILED tests/test_cache.py::test_evict_lru - KeyError: 'missing'
========================= 1 failed, 9 passed in 0.04s ==========================
""",
        "grep": """\
1:def evict_lru(table, key):
2:    entry = table.get(key)
3:    del table[key]
4:    return entry
""",
        "diff": """\
diff --git a/src/cache.py b/src/cache.py
index 5db038d..fa7fb7a 100644
--- a/src/cache.py
+++ b/src/cache.py
@@ -1,4 +1,4 @@
 def evict_lru(table, key):
     entry = table.get(key)
-    del table[key]
+    table.pop(key, None)
     return entry
""",
    },
    {
        "repo": "acme/typescript-service",
        "path": "src/router.ts",
        "symbol": "dispatchRoute",
        "kind": "test",
        "intent": "Fix TypeError (reading 'path') in src/router.ts dispatchRoute",
        "error_type": "TypeError",
        "error_message": "Cannot read properties of undefined (reading 'path')",
        "test_path": "src/router.test.ts",
        "first_command": "npx jest --runInBand --verbose",
        "retest_command": "npx jest --runInBand --silent",
        "drift_file": "src/theme.ts",
        "language": "typescript",
        "name": "ts1_router",
        "fail_log": """\
FAIL src/router.test.ts
  dispatchRoute
    ✕ resolves nested paths

  ● dispatchRoute › resolves nested paths

    TypeError: Cannot read properties of undefined (reading 'path')

      2 |
      3 | export function dispatchRoute(route: Route): string {
    > 4 |   return route.path.toLowerCase();
        |                ^
      5 | }
      6 |

      at dispatchRoute (src/router.ts:4:16)
      at Object.<anonymous> (src/router.test.ts:5:25)

PASS src/gamma.test.ts
  ✓ gamma range
  ✓ gamma string

PASS src/delta.test.ts
  ✓ delta object (1 ms)
  ✓ delta array

PASS src/beta.test.ts
  ✓ beta true (1 ms)
  ✓ beta none

PASS src/epsilon.test.ts
  ✓ epsilon number
  ✓ epsilon bool

PASS src/alpha.test.ts
  ✓ alpha adds
  ✓ alpha joins

Test Suites: 1 failed, 5 passed, 6 total
Tests:       1 failed, 10 passed, 11 total
Snapshots:   0 total
Time:        0.784 s, estimated 1 s
Ran all test suites.
""",
        "grep": """\
1:export interface Route { path: string }
3:export function dispatchRoute(route: Route): string {
4:  return route.path.toLowerCase();
""",
        "diff": """\
diff --git a/src/router.ts b/src/router.ts
index 263197b..284acb4 100644
--- a/src/router.ts
+++ b/src/router.ts
@@ -1,5 +1,5 @@
 export interface Route { path: string }

 export function dispatchRoute(route: Route): string {
-  return route.path.toLowerCase();
+  return route ? route.path.toLowerCase() : "/not-found";
 }
""",
    },
    {
        "repo": "acme/typescript-service",
        "path": "src/amount.ts",
        "symbol": "formatAmount",
        "kind": "compile",
        "intent": "Fix error TS2322 in src/amount.ts formatAmount",
        "error_type": "error TS2322",
        "error_message": "Type 'string' is not assignable to type 'number'",
        "test_path": "",
        "first_command": "npx tsc --showConfig && npx tsc --noEmit",
        "retest_command": "npx tsc --noEmit --pretty false",
        "drift_file": "src/metrics.ts",
        "language": "typescript",
        "name": "ts2_amount",
        "fail_log": """\
{
    "compilerOptions": {
        "target": "es2020",
        "module": "commonjs",
        "strict": true,
        "esModuleInterop": true,
        "skipLibCheck": true,
        "types": [
            "jest"
        ],
        "allowSyntheticDefaultImports": true,
        "noImplicitAny": true,
        "noImplicitThis": true,
        "strictNullChecks": true,
        "strictFunctionTypes": true,
        "strictBindCallApply": true,
        "strictPropertyInitialization": true,
        "strictBuiltinIteratorReturn": true,
        "alwaysStrict": true,
        "useUnknownInCatchVariables": true
    },
    "files": [
        "./src/amount.ts"
    ],
    "include": [
        "src"
    ]
}
src/amount.ts(3,9): error TS2322: Type 'string' is not assignable to type 'number'.
""",
        "grep": """\
1:export function formatAmount(value: number): string {
2:  const normalized = Number(value);
3:  const exact: number = normalized.toFixed(2);
4:  return exact.toFixed(2);
""",
        "diff": """\
diff --git a/src/amount.ts b/src/amount.ts
index e59fd53..d7db6b8 100644
--- a/src/amount.ts
+++ b/src/amount.ts
@@ -1,5 +1,5 @@
 export function formatAmount(value: number): string {
   const normalized = Number(value);
-  const exact: number = normalized.toFixed(2);
-  return exact.toFixed(2);
+  const exact: string = normalized.toFixed(2);
+  return exact;
 }
""",
    },
    {
        "repo": "acme/typescript-service",
        "path": "src/session.ts",
        "symbol": "refreshSession",
        "kind": "test",
        "intent": "Fix Error (token expired) in src/session.ts refreshSession",
        "error_type": "Error",
        "error_message": "token expired",
        "test_path": "src/session.test.ts",
        "first_command": "npx jest --runInBand --verbose",
        "retest_command": "npx jest --runInBand --silent",
        "drift_file": "src/metrics.ts",
        "language": "typescript",
        "name": "ts3_session",
        "fail_log": """\
FAIL src/session.test.ts
  refreshSession
    ✕ rotates an expired token (1 ms)

  ● refreshSession › rotates an expired token

    token expired

      3 | export function refreshSession(token?: string): Session {
      4 |   if (!token) {
    > 5 |     throw new Error("token expired");
        |           ^
      6 |   }
      7 |   return { token };
      8 | }

      at refreshSession (src/session.ts:5:11)
      at Object.<anonymous> (src/session.test.ts:5:26)

PASS src/gamma.test.ts
  ✓ gamma range (1 ms)
  ✓ gamma string

PASS src/beta.test.ts
  ✓ beta true
  ✓ beta none

PASS src/epsilon.test.ts
  ✓ epsilon number
  ✓ epsilon bool

PASS src/delta.test.ts
  ✓ delta object
  ✓ delta array

PASS src/alpha.test.ts
  ✓ alpha adds
  ✓ alpha joins

Test Suites: 1 failed, 5 passed, 6 total
Tests:       1 failed, 10 passed, 11 total
Snapshots:   0 total
Time:        0.668 s, estimated 1 s
Ran all test suites.
""",
        "grep": """\
1:export interface Session { token: string }
3:export function refreshSession(token?: string): Session {
4:  if (!token) {
5:    throw new Error("token expired");
7:  return { token };
""",
        "diff": """\
diff --git a/src/session.ts b/src/session.ts
index aaf94fe..f856bbf 100644
--- a/src/session.ts
+++ b/src/session.ts
@@ -2,7 +2,7 @@ export interface Session { token: string }

 export function refreshSession(token?: string): Session {
   if (!token) {
-    throw new Error("token expired");
+    return { token: "guest" };
   }
   return { token };
 }
""",
    },
    {
        "repo": "acme/rust-service",
        "path": "src/engine.rs",
        "symbol": "parse_header",
        "kind": "compile",
        "intent": "Fix compile error E0308 in src/engine.rs parse_header",
        "error_type": "error[E0308]",
        "error_message": "mismatched types",
        "test_path": "",
        "first_command": "cargo test --test engine --no-run",
        "retest_command": "cargo test --test engine --quiet",
        "drift_file": "src/metrics.rs",
        "language": "rust",
        "name": "rs1_engine",
        "fail_log": """\
   Compiling proc-macro2 v1.0.107
   Compiling quote v1.0.47
   Compiling unicode-ident v1.0.27
   Compiling serde_core v1.0.230
   Compiling zmij v1.0.23
   Compiling thiserror v1.0.69
   Compiling anyhow v1.0.105
   Compiling serde_json v1.0.157
   Compiling serde v1.0.230
   Compiling memchr v2.8.4
   Compiling itoa v1.0.19
   Compiling once_cell v1.21.4
   Compiling log v0.4.35
   Compiling syn v2.0.119
   Compiling thiserror-impl v1.0.69
   Compiling sample_app v0.1.0 (.)
error[E0308]: mismatched types
 --> src/engine.rs:8:22
  |
8 |     let magic: u16 = bytes[0];
  |                ---   ^^^^^^^^ expected `u16`, found `u8`
  |                |
  |                expected due to this
  |
help: you can convert a `u8` to a `u16`
  |
8 |     let magic: u16 = bytes[0].into();
  |                              +++++++

For more information about this error, try `rustc --explain E0308`.
error: could not compile `sample_app` (lib) due to 1 previous error
""",
        "grep": """\
3:    pub magic: u16,
6:pub fn parse_header(bytes: &[u8]) -> Header {
7:    assert!(bytes.len() >= 4);
8:    let magic: u16 = bytes[0];
9:    Header { magic, ..Header::default() }
""",
        "diff": """\
diff --git a/src/engine.rs b/src/engine.rs
index a9b895d..8dd2bed 100644
--- a/src/engine.rs
+++ b/src/engine.rs
@@ -5,6 +5,6 @@ pub struct Header {

 pub fn parse_header(bytes: &[u8]) -> Header {
     assert!(bytes.len() >= 4);
-    let magic: u16 = bytes[0];
+    let magic = u16::from(bytes[0]);
     Header { magic, ..Header::default() }
 }
""",
    },
    {
        "repo": "acme/rust-service",
        "path": "src/buffer.rs",
        "symbol": "write_all",
        "kind": "test",
        "intent": "Fix failing test writes_three_bytes in src/buffer.rs",
        "error_type": "panic",
        "error_message": "assertion `left == right` failed",
        "test_path": "tests/buffer.rs",
        "first_command": "cargo test --test buffer",
        "retest_command": "cargo test --test buffer --quiet",
        "drift_file": "src/metrics.rs",
        "language": "rust",
        "name": "rs2_buffer",
        "fail_log": """\
   Compiling proc-macro2 v1.0.107
   Compiling quote v1.0.47
   Compiling unicode-ident v1.0.27
   Compiling serde_core v1.0.230
   Compiling zmij v1.0.23
   Compiling serde_json v1.0.157
   Compiling thiserror v1.0.69
   Compiling anyhow v1.0.105
   Compiling serde v1.0.230
   Compiling memchr v2.8.4
   Compiling itoa v1.0.19
   Compiling once_cell v1.21.4
   Compiling log v0.4.35
   Compiling syn v2.0.119
   Compiling thiserror-impl v1.0.69
   Compiling sample_app v0.1.0 (.)
    Finished `test` profile [unoptimized + debuginfo] target(s) in 2.84s
     Running tests/buffer.rs (target/debug/deps/buffer-a8e556b41f1d36f9)

running 9 tests
test writes_seven_bytes ... ok
test writes_eight_bytes ... ok
test writes_six_bytes ... ok
test writes_four_bytes ... ok
test writes_five_bytes ... ok
test writes_one_byte ... ok
test writes_two_bytes ... ok
test writes_zero_bytes ... ok
test writes_three_bytes ... FAILED

failures:

---- writes_three_bytes stdout ----

thread 'writes_three_bytes' panicked at src/buffer.rs:21:9:
assertion `left == right` failed
  left: 4
 right: 3
note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace


failures:
    writes_three_bytes

test result: FAILED. 8 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

error: test failed, to rerun pass `--test buffer`
""",
        "grep": """\
15:    pub fn write_all(&mut self, bytes: &[u8]) {
16:        let mut written = 0;
17:        while written < bytes.len() {
18:            self.inner.push(bytes[written]);
19:            written += 1;
21:        assert_eq!(written + if bytes.len() == 3 { 1 } else { 0 }, bytes.len());
""",
        "diff": """\
diff --git a/src/buffer.rs b/src/buffer.rs
index b7dca63..1cf25df 100644
--- a/src/buffer.rs
+++ b/src/buffer.rs
@@ -18,6 +18,6 @@ impl Buffer {
             self.inner.push(bytes[written]);
             written += 1;
         }
-        assert_eq!(written + if bytes.len() == 3 { 1 } else { 0 }, bytes.len());
+        assert_eq!(written, bytes.len());
     }
 }
""",
    },
    {
        "repo": "acme/rust-service",
        "path": "src/config.rs",
        "symbol": "load_config",
        "kind": "compile",
        "intent": "Fix compile error E0425 in src/config.rs load_config",
        "error_type": "error[E0425]",
        "error_message": "cannot find value `DEFAULT_PORT` in this scope",
        "test_path": "",
        "first_command": "cargo test --test config --no-run",
        "retest_command": "cargo test --test config --quiet",
        "drift_file": "src/metrics.rs",
        "language": "rust",
        "name": "rs3_config",
        "fail_log": """\
   Compiling proc-macro2 v1.0.107
   Compiling unicode-ident v1.0.27
   Compiling quote v1.0.47
   Compiling serde_core v1.0.230
   Compiling zmij v1.0.23
   Compiling serde_json v1.0.157
   Compiling serde v1.0.230
   Compiling thiserror v1.0.69
   Compiling anyhow v1.0.105
   Compiling memchr v2.8.4
   Compiling itoa v1.0.19
   Compiling once_cell v1.21.4
   Compiling log v0.4.35
   Compiling syn v2.0.119
   Compiling thiserror-impl v1.0.69
   Compiling sample_app v0.1.0 (.)
error[E0425]: cannot find value `DEFAULT_PORT` in this scope
 --> src/config.rs:7:16
  |
7 |     let port = DEFAULT_PORT;
  |                ^^^^^^^^^^^^ not found in this scope

For more information about this error, try `rustc --explain E0425`.
error: could not compile `sample_app` (lib) due to 1 previous error
""",
        "grep": """\
3:    pub port: u16,
6:pub fn load_config(_path: &str) -> Config {
7:    let port = DEFAULT_PORT;
8:    Config { port }
""",
        "diff": """\
diff --git a/src/config.rs b/src/config.rs
index 765107d..635f728 100644
--- a/src/config.rs
+++ b/src/config.rs
@@ -4,6 +4,6 @@ pub struct Config {
 }

 pub fn load_config(_path: &str) -> Config {
-    let port = DEFAULT_PORT;
+    let port = 8081;
     Config { port }
 }
""",
    },
)


@dataclass(frozen=True)
class _Spec:
    """One sample task, split into the ordered and shuffleable parts of its log."""

    language: str
    repo: str
    path: str
    symbol: str
    kind: str
    intent: str
    error_type: str
    error_message: str
    test_path: str
    first_command: str
    retest_command: str
    drift_file: str
    preamble: tuple[str, ...]
    passing: tuple[str, ...]
    passing_blocks: tuple[tuple[str, ...], ...]
    marker: str | None
    failure: tuple[str, ...]
    epilogue: tuple[str, ...]
    static_log: tuple[str, ...]
    grep_context: tuple[str, ...]
    grep_noise_blocks: tuple[tuple[str, ...], ...]
    diff: tuple[str, ...]


_PY_ITEM_RE = re.compile(r"^(?P<node>\S+::\S+) (?P<status>PASSED|FAILED)\s+\[\s*\d+%\]$")
_RUST_ITEM_RE = re.compile(r"^test .+ \.\.\. (?:ok|FAILED)$")
_RUST_RUNNING_RE = re.compile(r"^running \d+ tests$")

_GREP_NOISE: dict[str, tuple[tuple[str, ...], ...]] = {
    "python": (
        ("src/metrics.py:1:def emit_counter(name):",),
        ("src/banner.py:1:def format_header(title):",),
    ),
    "typescript": (
        ("src/theme.ts:1:export function applyTheme(theme: string): string {",),
        ("src/metrics.ts:1:export function emitCounter(name: string): string {",),
    ),
    "rust": (
        ("src/metrics.rs:1:pub fn emit_counter(name: &str) -> &str {",),
        ("src/banner.rs:1:pub fn format_header(title: &str) -> String {",),
    ),
}


def _trim_trailing_blank(lines: Sequence[str]) -> list[str]:
    out = list(lines)
    while out and not out[-1].strip():
        out.pop()
    return out


def _split_python(log: str) -> dict[str, Any]:
    lines = log.rstrip("\n").splitlines()
    item_indexes = [index for index, line in enumerate(lines) if _PY_ITEM_RE.match(line)]
    first, last = item_indexes[0], item_indexes[-1]
    passing: list[str] = []
    marker: str | None = None
    for line in lines[first : last + 1]:
        match = _PY_ITEM_RE.match(line)
        assert match is not None
        prefix = line.split("[", 1)[0]
        if match.group("status") == "PASSED":
            passing.append(prefix)
        else:
            marker = prefix
    fail_start = next(
        index for index, line in enumerate(lines) if line.startswith("=") and "FAILURES" in line
    )
    summary_start = next(
        index
        for index, line in enumerate(lines)
        if line.startswith("=") and "short test summary info" in line
    )
    return {
        "preamble": tuple(lines[:first]),
        "passing": tuple(passing),
        "passing_blocks": (),
        "marker": marker,
        "failure": tuple(_trim_trailing_blank(lines[fail_start:summary_start])),
        "epilogue": tuple(_trim_trailing_blank(lines[summary_start:])),
        "static_log": (),
    }


def _split_jest(log: str) -> dict[str, Any]:
    lines = log.rstrip("\n").splitlines()
    summary_start = next(
        index for index, line in enumerate(lines) if line.startswith("Test Suites:")
    )
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in lines[:summary_start]:
        if line.startswith("PASS ") or line.startswith("FAIL "):
            if current:
                blocks.append(_trim_trailing_blank(current))
            current = [line]
        elif current:
            current.append(line)
    if current:
        blocks.append(_trim_trailing_blank(current))
    failure: list[str] = []
    passing_blocks: list[tuple[str, ...]] = []
    for block in blocks:
        if not block:
            continue
        if block[0].startswith("FAIL "):
            failure.extend(block)
        else:
            passing_blocks.append(tuple(block))
    return {
        "preamble": (),
        "passing": (),
        "passing_blocks": tuple(passing_blocks),
        "marker": None,
        "failure": tuple(failure),
        "epilogue": tuple(_trim_trailing_blank(lines[summary_start:])),
        "static_log": (),
    }


def _split_rust_test(log: str) -> dict[str, Any]:
    lines = log.rstrip("\n").splitlines()
    run_index = next(index for index, line in enumerate(lines) if _RUST_RUNNING_RE.match(line))
    item_indexes = [index for index, line in enumerate(lines) if _RUST_ITEM_RE.match(line)]
    passing: list[str] = []
    marker: str | None = None
    for line in lines[item_indexes[0] : item_indexes[-1] + 1]:
        if line.endswith(" ok"):
            passing.append(line)
        else:
            marker = line
    fail_start = next(index for index, line in enumerate(lines) if line == "failures:")
    return {
        "preamble": tuple(lines[: run_index + 1]),
        "passing": tuple(passing),
        "passing_blocks": (),
        "marker": marker,
        "failure": tuple(_trim_trailing_blank(lines[fail_start:])),
        "epilogue": (),
        "static_log": (),
    }


def _split_log(data: dict[str, Any]) -> dict[str, Any]:
    log = data["fail_log"].rstrip("\n")
    if data["language"] == "python":
        return _split_python(log)
    if data["language"] == "typescript" and data["kind"] == "test":
        return _split_jest(log)
    if data["language"] == "rust" and data["kind"] == "test":
        return _split_rust_test(log)
    return {
        "preamble": (),
        "passing": (),
        "passing_blocks": (),
        "marker": None,
        "failure": (),
        "epilogue": (),
        "static_log": tuple(log.splitlines()),
    }


def _diff_lines(text: str) -> tuple[str, ...]:
    """Split a captured diff, restoring the single space on blank context lines."""
    lines = text.rstrip("\n").splitlines()
    out: list[str] = []
    in_hunk = False
    for line in lines:
        if line.startswith("diff --git"):
            in_hunk = False
        elif line.startswith("@@"):
            in_hunk = True
        elif in_hunk and not line:
            line = " "
        out.append(line)
    return tuple(out)


def _build_spec(data: dict[str, Any]) -> _Spec:
    parts = _split_log(data)
    grep_context = tuple(
        f"{data['path']}:{line}" for line in data["grep"].rstrip("\n").splitlines()
    )
    return _Spec(
        language=data["language"],
        repo=data["repo"],
        path=data["path"],
        symbol=data["symbol"],
        kind=data["kind"],
        intent=data["intent"],
        error_type=data["error_type"],
        error_message=data["error_message"],
        test_path=data["test_path"],
        first_command=data["first_command"],
        retest_command=data["retest_command"],
        drift_file=data["drift_file"],
        preamble=parts["preamble"],
        passing=parts["passing"],
        passing_blocks=parts["passing_blocks"],
        marker=parts["marker"],
        failure=parts["failure"],
        epilogue=parts["epilogue"],
        static_log=parts["static_log"],
        grep_context=grep_context,
        grep_noise_blocks=_GREP_NOISE[data["language"]],
        diff=_diff_lines(data["diff"]),
    )


_SPECS = tuple(_build_spec(data) for data in _SPEC_DATA)


def _python_log(spec: _Spec, rng: random.Random) -> str:
    passing = list(spec.passing)
    rng.shuffle(passing)
    midpoint = len(passing) // 2
    items = [*passing[:midpoint], spec.marker or "", *passing[midpoint:]]
    total = len(items)
    numbered = [
        f"{item} [{int(round((index + 1) / total * 100)):3d}%]" for index, item in enumerate(items)
    ]
    return "\n".join([*spec.preamble, *numbered, "", *spec.failure, *spec.epilogue])


def _jest_log(spec: _Spec, rng: random.Random) -> str:
    blocks = list(spec.passing_blocks)
    rng.shuffle(blocks)
    lines = [*spec.failure]
    for block in blocks:
        lines.extend(["", *block])
    lines.extend(["", *spec.epilogue])
    return "\n".join(lines)


def _rust_test_log(spec: _Spec, rng: random.Random) -> str:
    passing = list(spec.passing)
    rng.shuffle(passing)
    midpoint = len(passing) // 2
    items = [*passing[:midpoint], spec.marker or "", *passing[midpoint:]]
    return "\n".join([*spec.preamble, *items, "", *spec.failure])


def _test_log(spec: _Spec, rng: random.Random) -> str:
    if spec.static_log:
        return "\n".join(spec.static_log)
    if spec.language == "python":
        return _python_log(spec, rng)
    if spec.language == "typescript":
        return _jest_log(spec, rng)
    return _rust_test_log(spec, rng)


def _grep_output(spec: _Spec) -> str:
    lines = [*spec.grep_context]
    for block in spec.grep_noise_blocks:
        lines.append("--")
        lines.extend(block)
    return "\n".join(lines)


def _git_diff(spec: _Spec) -> str:
    return "\n".join(spec.diff)


def _actions(spec: _Spec) -> list[TraceAction]:
    allowed = [spec.path, *([spec.test_path] if spec.test_path else [])]
    return [
        TraceAction(
            step=0,
            action=spec.first_command,
            target_files=allowed,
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
