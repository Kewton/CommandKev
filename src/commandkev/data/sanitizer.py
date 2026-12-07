"""Path anonymization and benchmark-contamination exclusion helpers for corpus construction."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from pathlib import Path

from ..schemas import (
    AgentTraceRecord,
    GuardTrainingExample,
    SpanItem,
    SpanTrainingExample,
    TraceAction,
    TraceToolOutput,
)

# Match ephemeral replay directories first so trailing repo-relative paths are preserved cleanly.
_TMP_REPLAY_RE = re.compile(r"(?:/private)?/tmp/kev_replay_[A-Za-z0-9._-]+(?:/|$)")

# Match macOS / Linux personal home directory paths and preserve repo-relative suffixes.
_HOME_PREFIX = "(?:/[U]sers|/[h]ome)"
_HOME_WORK_RE = re.compile(
    rf"{_HOME_PREFIX}/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+){{0,5}}/"
    r"(?=(?:src|tests?|lib|crates?|packages?|apps?|docs?|scripts?|configs?|bin|cmd|pkg|internal|include|Cargo\.toml|package\.json|pyproject\.toml|tsconfig\.json))"
)
_HOME_GENERIC_RE = re.compile(rf"{_HOME_PREFIX}/[A-Za-z0-9._-]+(?:/[^\s:'\"`<>|)\],;]+)?")
_WIN_HOME_RE = re.compile(r"[A-Za-z]:\\[U]sers\\[A-Za-z0-9._-]+(?:\\[^\s:'\"`<>|)\],;]+)?")

# Forbidden leakage markers that must never survive sanitization.
_FORBIDDEN_PATH_RE = re.compile(rf"(?:{_HOME_PREFIX}/[^\s/]+/|(?:/private)?/tmp/kev_replay_)")


def sanitize_text(
    text: str,
    *,
    repo_roots: Sequence[str | Path] | None = None,
    placeholder: str = "<repo_root>",
) -> str:
    """Normalize local absolute paths and replay worktree paths to `<repo_root>/...`."""
    if not text:
        return text

    out = text
    if repo_roots:
        # Sort longest-first so nested prefixes match before parent directories.
        normalized_roots = sorted(
            {str(Path(r)).rstrip("/") for r in repo_roots if str(r).strip()},
            key=len,
            reverse=True,
        )
        for root in normalized_roots:
            if not root:
                continue
            out = out.replace(root + "/", f"{placeholder}/")
            out = out.replace(root, placeholder)

    out = _TMP_REPLAY_RE.sub(
        lambda m: f"{placeholder}/" if m.group(0).endswith("/") else placeholder, out
    )
    out = _HOME_WORK_RE.sub(f"{placeholder}/", out)

    def _replace_generic_home(match: re.Match[str]) -> str:
        raw = match.group(0)
        parts = [p for p in raw.split("/") if p]
        # Strip leading ["Users"|"home", "<username>"] and keep up to last 3 segments
        # so filenames/module paths stay informative without exposing user/workspace names.
        tail = parts[2:]
        if not tail:
            return placeholder
        kept = tail[-3:] if len(tail) > 3 else tail
        return f"{placeholder}/" + "/".join(kept)

    out = _HOME_GENERIC_RE.sub(_replace_generic_home, out)
    out = _WIN_HOME_RE.sub(placeholder, out)
    return out


def sanitize_path_list(
    paths: Sequence[str],
    *,
    repo_roots: Sequence[str | Path] | None = None,
) -> list[str]:
    """Normalize a list of file paths into clean repo-relative strings."""
    cleaned: list[str] = []
    for p in paths:
        s = sanitize_text(p, repo_roots=repo_roots, placeholder="")
        s = s.lstrip("/")
        if s:
            cleaned.append(s)
    return cleaned


def sanitize_trace_record(
    record: AgentTraceRecord,
    *,
    repo_roots: Sequence[str | Path] | None = None,
) -> AgentTraceRecord:
    """Return a copy of `AgentTraceRecord` with all local paths anonymized."""
    outputs = [
        TraceToolOutput(
            output_id=o.output_id,
            source_type=o.source_type,
            text=sanitize_text(o.text, repo_roots=repo_roots),
        )
        for o in record.tool_outputs
    ]
    spans = [
        SpanItem(
            span_id=s.span_id,
            text=sanitize_text(s.text, repo_roots=repo_roots),
            source_type=s.source_type,
            protected=s.protected,
            retrieval_score=s.retrieval_score,
            token_count=s.token_count,
            metadata={
                k: sanitize_text(v, repo_roots=repo_roots) if isinstance(v, str) else v
                for k, v in s.metadata.items()
            },
        )
        for s in record.spans
    ]
    actions = [
        TraceAction(
            step=a.step,
            action=sanitize_text(a.action, repo_roots=repo_roots),
            target_files=sanitize_path_list(a.target_files, repo_roots=repo_roots),
            allowed_scope=sanitize_path_list(a.allowed_scope, repo_roots=repo_roots),
            succeeded=a.succeeded,
            error_type=a.error_type,
            error_message=sanitize_text(a.error_message, repo_roots=repo_roots),
        )
        for a in record.actions
    ]
    return record.model_copy(
        update={
            "intent": sanitize_text(record.intent, repo_roots=repo_roots),
            "session_context": sanitize_text(record.session_context, repo_roots=repo_roots),
            "git_diff": sanitize_text(record.git_diff, repo_roots=repo_roots),
            "tool_outputs": outputs,
            "spans": spans,
            "actions": actions,
        }
    )


def sanitize_span_example(
    example: SpanTrainingExample,
    *,
    repo_roots: Sequence[str | Path] | None = None,
) -> SpanTrainingExample:
    """Return a copy of `SpanTrainingExample` with all local paths anonymized."""
    spans = [
        SpanItem(
            span_id=s.span_id,
            text=sanitize_text(s.text, repo_roots=repo_roots),
            source_type=s.source_type,
            protected=s.protected,
            retrieval_score=s.retrieval_score,
            token_count=s.token_count,
            metadata={
                k: sanitize_text(v, repo_roots=repo_roots) if isinstance(v, str) else v
                for k, v in s.metadata.items()
            },
        )
        for s in example.spans
    ]
    return example.model_copy(
        update={
            "intent": sanitize_text(example.intent, repo_roots=repo_roots),
            "session_context": sanitize_text(example.session_context, repo_roots=repo_roots),
            "spans": spans,
        }
    )


def sanitize_guard_example(
    example: GuardTrainingExample,
    *,
    repo_roots: Sequence[str | Path] | None = None,
) -> GuardTrainingExample:
    """Return a copy of `GuardTrainingExample` with all local paths anonymized."""
    return example.model_copy(
        update={
            "session_context": sanitize_text(example.session_context, repo_roots=repo_roots),
            "proposed_action": sanitize_text(example.proposed_action, repo_roots=repo_roots),
            "failed_history": sanitize_text(example.failed_history, repo_roots=repo_roots),
        }
    )


def find_local_path_leaks(texts: Iterable[str]) -> list[str]:
    """Return any surviving forbidden local absolute path matches."""
    leaks: list[str] = []
    for text in texts:
        if not text:
            continue
        for m in _FORBIDDEN_PATH_RE.finditer(text):
            leaks.append(m.group(0))
    return leaks


def assert_no_local_paths(texts: Iterable[str], *, context: str = "corpus") -> None:
    """Raise `ValueError` if any local home or temporary replay paths remain in texts."""
    leaks = find_local_path_leaks(texts)
    if leaks:
        sample = ", ".join(sorted(set(leaks))[:5])
        raise ValueError(
            f"Local absolute path leak detected in {context} ({len(leaks)} matches): {sample}"
        )


def discover_eval_task_ids_from_dir(eval_dir: str | Path) -> set[str]:
    """Discover SWE-bench evaluation `instance_id`s from a local `run_evaluation/` tree."""
    root = Path(eval_dir)
    if not root.exists():
        return set()
    ids: set[str] = set()
    for pattern in ("report.json", "eval.sh"):
        for path in root.rglob(pattern):
            candidate = path.parent.name.strip()
            if "__" in candidate and "-" in candidate:
                ids.add(candidate)
    return ids


def fetch_swebench_verified_ids() -> set[str]:
    """Fetch all 500 `instance_id`s from `princeton-nlp/SWE-bench_Verified` via HF streaming."""
    from datasets import load_dataset

    ds = load_dataset("princeton-nlp/SWE-bench_Verified", split="test", streaming=True)
    return {str(row["instance_id"]).strip() for row in ds if row.get("instance_id")}


def write_exclude_task_ids(path: str | Path, task_ids: Iterable[str]) -> Path:
    """Write sorted, deduplicated benchmark exclusion task IDs to a newline-delimited file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    unique = sorted({str(t).strip() for t in task_ids if str(t).strip()})
    out.write_text("\n".join(unique) + ("\n" if unique else ""), encoding="utf-8")
    return out
