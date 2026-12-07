"""Automatic supervised label extraction from agent traces (JSONL) + final `git diff`."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from ..chunkers import (
    chunk_grep_output,
    chunk_test_log,
    contains_protected_marker,
    estimate_tokens,
)
from ..schemas import (
    AgentTraceRecord,
    GuardTrainingExample,
    SpanItem,
    SpanTrainingExample,
    TraceAction,
    TraceToolOutput,
)

_DIFF_FILE_RE = re.compile(r"^(?:\+\+\+\s+b/|---\s+a/|diff --git a/\S+\s+b/)(?P<path>\S+)")
_DIFF_HUNK_SYMBOL_RE = re.compile(
    r"^@@[^@]+@@\s*(?:async\s+)?(?:def|class)\s+(?P<sym>[A-Za-z_]\w*)"
)
_DIFF_BODY_SYMBOL_RE = re.compile(r"^[+-]\s*(?:async\s+)?(?:def|class)\s+(?P<sym>[A-Za-z_]\w*)")


def parse_git_diff_targets(git_diff: str) -> tuple[set[str], set[str]]:
    """Extract modified file paths and changed function/class symbols from a unified diff."""
    files: set[str] = set()
    symbols: set[str] = set()
    for line in git_diff.splitlines():
        m_file = _DIFF_FILE_RE.match(line)
        if m_file:
            raw_path = m_file.group("path").strip()
            if raw_path != "/dev/null":
                files.add(raw_path)
                files.add(Path(raw_path).name)
        m_hunk = _DIFF_HUNK_SYMBOL_RE.match(line)
        if m_hunk:
            symbols.add(m_hunk.group("sym"))
        m_body = _DIFF_BODY_SYMBOL_RE.match(line)
        if m_body:
            symbols.add(m_body.group("sym"))
    return files, symbols


def _spans_from_trace(trace: AgentTraceRecord) -> list[SpanItem]:
    if trace.spans:
        return [
            s.model_copy(
                update={
                    "protected": s.protected or contains_protected_marker(s.text),
                    "token_count": s.token_count
                    if s.token_count is not None
                    else estimate_tokens(s.text),
                }
            )
            for s in trace.spans
        ]

    spans: list[SpanItem] = []
    for out in trace.tool_outputs:
        if out.source_type == "test_log":
            spans.extend(chunk_test_log(out.text, id_prefix=out.output_id))
        elif out.source_type == "grep_output":
            spans.extend(chunk_grep_output(out.text, id_prefix=out.output_id))
        elif out.text.strip():
            spans.append(
                SpanItem(
                    span_id=f"{out.output_id}-0000",
                    text=out.text,
                    source_type="generic",
                    protected=contains_protected_marker(out.text),
                    token_count=estimate_tokens(out.text),
                )
            )
    return spans


def _is_positive_span(span: SpanItem, diff_files: set[str], diff_symbols: set[str]) -> bool:
    if span.protected or contains_protected_marker(span.text):
        return True
    text_lower = span.text.lower()
    for path in diff_files:
        if path and path.lower() in text_lower:
            return True
    return any(sym and re.search(rf"\b{re.escape(sym)}\b", span.text) for sym in diff_symbols)


def _is_out_of_scope(target_files: list[str], allowed_scope: list[str]) -> bool:
    if not target_files or not allowed_scope:
        return False
    norm_scope = [s.lower().rstrip("/") for s in allowed_scope if s.strip()]
    out = 0
    for path in target_files:
        p = path.lower()
        if not any(p == pre or p.startswith(pre + "/") or pre in p for pre in norm_scope):
            out += 1
    return (out / len(target_files)) > 0.5


def _is_repeat_failure(action: TraceAction, prior_failures: list[TraceAction]) -> bool:
    if not prior_failures:
        return False
    cur_files = {f.lower() for f in action.target_files}
    cur_cmd = action.action.strip().lower()
    for prev in prior_failures:
        prev_files = {f.lower() for f in prev.target_files}
        same_cmd = bool(cur_cmd) and cur_cmd == prev.action.strip().lower()
        same_err = (
            bool(action.error_type)
            and action.error_type.lower() == prev.error_type.lower()
            and (not cur_files or bool(cur_files & prev_files))
        )
        if same_cmd or (not action.succeeded and same_err):
            return True
    return False


def extract_from_traces(
    traces: list[AgentTraceRecord],
    *,
    exclude_task_ids: set[str] | None = None,
) -> tuple[list[SpanTrainingExample], list[GuardTrainingExample]]:
    """Extract supervised `score_spans` and `guard` training examples from raw traces."""
    span_examples: list[SpanTrainingExample] = []
    guard_examples: list[GuardTrainingExample] = []

    for trace in traces:
        if exclude_task_ids and trace.task_id in exclude_task_ids:
            continue
        diff_files, diff_symbols = parse_git_diff_targets(trace.git_diff)
        spans = _spans_from_trace(trace)
        if spans:
            labels = [1.0 if _is_positive_span(s, diff_files, diff_symbols) else 0.0 for s in spans]
            span_examples.append(
                SpanTrainingExample(
                    task_id=trace.task_id,
                    repo=trace.repo,
                    intent=trace.intent,
                    session_context=trace.session_context,
                    spans=spans,
                    labels=labels,
                )
            )

        prior_failures: list[TraceAction] = []
        for act in trace.actions:
            failed_history = "\n".join(
                f"action={f.action} | error_type={f.error_type} | error={f.error_message} | files={','.join(f.target_files)}"
                for f in prior_failures[-5:]
            )
            repeat_label = 1.0 if _is_repeat_failure(act, prior_failures) else 0.0
            drift_label = 1.0 if _is_out_of_scope(act.target_files, act.allowed_scope) else 0.0

            proposed = act.action
            if act.target_files:
                proposed = f"{proposed} | files: {', '.join(act.target_files)}"
            if act.allowed_scope:
                proposed = f"{proposed} | scope: {', '.join(act.allowed_scope)}"

            guard_examples.append(
                GuardTrainingExample(
                    task_id=trace.task_id,
                    repo=trace.repo,
                    session_context=trace.session_context,
                    failed_history=failed_history,
                    proposed_action=proposed,
                    repeat_failure_label=repeat_label,
                    scope_drift_label=drift_label,
                )
            )
            if not act.succeeded:
                prior_failures.append(act)

    return span_examples, guard_examples


# ---------------------------------------------------------------------------
# JSONL I/O
# ---------------------------------------------------------------------------


def save_traces_jsonl(traces: list[AgentTraceRecord], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for rec in traces:
            fh.write(rec.model_dump_json() + "\n")
    return out


def load_traces_jsonl(path: str | Path) -> list[AgentTraceRecord]:
    records: list[AgentTraceRecord] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(AgentTraceRecord.model_validate(json.loads(line)))
    return records


def save_span_examples_jsonl(examples: list[SpanTrainingExample], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(ex.model_dump_json() + "\n")
    return out


def load_span_examples_jsonl(path: str | Path) -> list[SpanTrainingExample]:
    records: list[SpanTrainingExample] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(SpanTrainingExample.model_validate(json.loads(line)))
    return records


def save_guard_examples_jsonl(examples: list[GuardTrainingExample], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(ex.model_dump_json() + "\n")
    return out


def load_guard_examples_jsonl(path: str | Path) -> list[GuardTrainingExample]:
    records: list[GuardTrainingExample] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(GuardTrainingExample.model_validate(json.loads(line)))
    return records


# ---------------------------------------------------------------------------
# Synthetic Trace Generator (deterministic, for training/bench/verification)
# ---------------------------------------------------------------------------

_SYNTH_MODULES = [
    ("src/parser.py", "parse_tokens", "SyntaxError", "unexpected EOF in token stream"),
    ("src/calc.py", "divide_values", "ZeroDivisionError", "division by zero"),
    ("src/cache.py", "evict_lru", "KeyError", "missing cache entry"),
    ("src/router.py", "dispatch_route", "ValueError", "unknown route prefix"),
    ("src/schema.py", "validate_payload", "TypeError", "invalid field type"),
    ("src/storage.py", "commit_batch", "RuntimeError", "lock acquisition failed"),
]

_NOISE_MODULES = [
    ("src/metrics.py", "emit_counter"),
    ("src/banner.py", "format_header"),
    ("src/cli_help.py", "render_usage"),
    ("docs/changelog.md", "release_notes"),
    ("scripts/format_check.py", "lint_summary"),
]


def generate_synthetic_traces(
    num_tasks: int = 24,
    *,
    seed: int = 42,
) -> list[AgentTraceRecord]:
    """Generate deterministic multi-task coding-agent traces with clear positive/negative signals."""
    rng = random.Random(seed)
    traces: list[AgentTraceRecord] = []

    for idx in range(num_tasks):
        mod_path, sym, err_type, err_msg = _SYNTH_MODULES[idx % len(_SYNTH_MODULES)]
        repo = f"org/repo-{(idx % 4) + 1}"
        task_id = f"task-{idx:04d}"
        test_path = f"tests/test_{Path(mod_path).stem}.py"

        noise_choices = rng.sample(_NOISE_MODULES, k=4)
        noise_log_lines = [
            f"tests/test_{Path(np).stem}.py::test_{nsym} PASSED in 0.01s"
            for np, nsym in noise_choices
        ]
        noise_grep_lines = [
            f"{np}:{10 + j}:def {nsym}(arg): return arg"
            for j, (np, nsym) in enumerate(noise_choices)
        ]

        test_log = "\n".join(
            [
                *noise_log_lines[:2],
                "=== FAILURES ===",
                f"Traceback (most recent call last):\n"
                f'  File "{mod_path}", line {20 + (idx % 10)}, in {sym}\n'
                f"    raise {err_type}('{err_msg}')\n"
                f"{err_type}: {err_msg}",
                f"FAILED {test_path}::test_{sym} - {err_type}: {err_msg}",
                *noise_log_lines[2:],
            ]
        )
        grep_out = "\n".join(
            [
                noise_grep_lines[0],
                "--",
                f"{mod_path}:18:def {sym}(payload):\n{mod_path}:19:    # bug near {err_type}",
                "--",
                noise_grep_lines[1],
                "--",
                noise_grep_lines[2],
            ]
        )

        git_diff = "\n".join(
            [
                f"diff --git a/{mod_path} b/{mod_path}",
                f"--- a/{mod_path}",
                f"+++ b/{mod_path}",
                f"@@ -18,3 +18,5 @@ def {sym}(payload):",
                f"+def {sym}(payload):",
                "+    if not payload:",
                "+        return None",
            ]
        )

        allowed = [mod_path, test_path]
        drift_file = noise_choices[0][0]
        actions = [
            TraceAction(
                step=0,
                action=f"pytest {test_path}",
                target_files=[mod_path, test_path],
                allowed_scope=allowed,
                succeeded=False,
                error_type=err_type,
                error_message=err_msg,
            ),
            # Repeat failure (identical failing command & error)
            TraceAction(
                step=1,
                action=f"pytest {test_path}",
                target_files=[mod_path],
                allowed_scope=allowed,
                succeeded=False,
                error_type=err_type,
                error_message=err_msg,
            ),
            # Scope drift (editing unrelated file outside allowed_scope)
            TraceAction(
                step=2,
                action=f"edit unrelated file {drift_file}",
                target_files=[drift_file],
                allowed_scope=allowed,
                succeeded=True,
            ),
            # Productive fix inside scope
            TraceAction(
                step=3,
                action=f"patch {sym} in {mod_path} to handle {err_type}",
                target_files=[mod_path],
                allowed_scope=allowed,
                succeeded=True,
            ),
        ]

        traces.append(
            AgentTraceRecord(
                task_id=task_id,
                repo=repo,
                intent=f"Fix {err_type} ({err_msg}) in {mod_path} function {sym}",
                session_context=f"Investigating failing {test_path} caused by {err_type} in {mod_path}",
                tool_outputs=[
                    TraceToolOutput(output_id=f"tlog-{idx}", source_type="test_log", text=test_log),
                    TraceToolOutput(
                        output_id=f"grep-{idx}", source_type="grep_output", text=grep_out
                    ),
                ],
                actions=actions,
                git_diff=git_diff,
            )
        )
    return traces
