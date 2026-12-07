"""Source A: Open-license (MIT / Apache-2.0) public SWE multi-turn trajectory importer.

Reads Parquet shards directly via `huggingface_hub` + `pyarrow.parquet` to avoid
streaming-iterator teardown hangs and disk bloat. Extracts:
- Quiet Positives (non-error chunks referencing edited files/symbols)
- Hard Negatives (warnings, unrelated grep/view hits, PASSED blocks)
- Guard Hard Negatives (re-running a failing test *after* editing a target file)
- Guard Positives (blind repeat failures without edits, 3-turn stuck loops, scope drift)
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..chunkers import chunk_grep_output, chunk_test_log, contains_protected_marker, estimate_tokens
from ..schemas import GuardTrainingExample, SpanItem, SpanTrainingExample
from .dataset import assert_no_excluded_tasks
from .extractor import parse_git_diff_targets
from .sanitizer import assert_no_local_paths, sanitize_guard_example, sanitize_span_example

ALLOWED_OPEN_LICENSES: frozenset[str] = frozenset({"mit", "apache-2.0"})

DEFAULT_PUBLIC_SWE_DATASET = "SWE-bench/SWE-smith-trajectories"
DEFAULT_PUBLIC_SWE_SHARD_PREFIX = "data/tool-"

_PR_DESC_RE = re.compile(r"<pr_description>(.*?)</pr_description>", re.DOTALL | re.IGNORECASE)
_ERROR_MARKER_RE = re.compile(
    r"\b(?:Traceback|FAILED|ERROR|Exception|AssertionError|TypeError|ValueError|"
    r"AttributeError|KeyError|ImportError|ModuleNotFoundError|SyntaxError|RuntimeError|"
    r"IndexError|NameError|ZeroDivisionError)\b"
)
_WARNING_RE = re.compile(
    r"\b(?:DeprecationWarning|UserWarning|FutureWarning|PendingDeprecationWarning|"
    r"RuntimeWarning|PytestWarning|warnings summary)\b",
    re.IGNORECASE,
)
_ERROR_TYPE_RE = re.compile(r"\b([A-Z][A-Za-z0-9]+(?:Error|Exception|Failure))\b")
_IDENT_RE = re.compile(r"\b(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]{2,})")
_WORD_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{3,})\b")
_TEMP_SCRIPT_RE = re.compile(
    r"(?:^|/)(?:repro|reproduce|debug|tmp_test|check_issue|verify_fix)[^/]*\.py$",
    re.IGNORECASE,
)
_TEST_CMD_RE = re.compile(
    r"\b(?:pytest|py\.test|python\s+-m\s+(?:pytest|unittest)|tox|nosetests)\b"
)
_SEARCH_CMD_RE = re.compile(r"\b(?:grep|rg|ag|find|ack)\b")
_STOP_SYMBOLS: frozenset[str] = frozenset(
    {
        "self",
        "None",
        "True",
        "False",
        "return",
        "import",
        "from",
        "class",
        "pass",
        "else",
        "elif",
        "with",
        "raise",
        "except",
        "finally",
        "assert",
        "super",
        "init",
        "args",
        "kwargs",
        "value",
        "values",
        "result",
        "data",
        "item",
        "items",
        "name",
        "path",
        "file",
        "line",
        "test",
        "tests",
        "python",
        "testbed",
        "print",
        "isinstance",
        "object",
        "string",
        "list",
        "dict",
        "tuple",
        "bool",
        "float",
        "type",
        "len",
    }
)


@dataclass
class PublicSweImportStats:
    dataset_id: str
    license: str
    shards_scanned: int = 0
    rows_scanned: int = 0
    excluded_skipped: int = 0
    sessions_extracted: int = 0
    resolved_sessions: int = 0
    unresolved_sessions: int = 0
    span_examples: int = 0
    guard_examples: int = 0
    quiet_positives: int = 0
    total_positives: int = 0
    hard_negatives: int = 0
    total_negatives: int = 0
    guard_retest_after_edit_negatives: int = 0
    repos: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "license": self.license,
            "shards_scanned": self.shards_scanned,
            "rows_scanned": self.rows_scanned,
            "excluded_skipped": self.excluded_skipped,
            "sessions_extracted": self.sessions_extracted,
            "resolved_sessions": self.resolved_sessions,
            "unresolved_sessions": self.unresolved_sessions,
            "span_examples": self.span_examples,
            "guard_examples": self.guard_examples,
            "quiet_positives": self.quiet_positives,
            "total_positives": self.total_positives,
            "quiet_positive_ratio": round(
                self.quiet_positives / float(max(self.total_positives, 1)), 4
            ),
            "hard_negatives": self.hard_negatives,
            "total_negatives": self.total_negatives,
            "hard_negative_ratio": round(
                self.hard_negatives / float(max(self.total_negatives, 1)), 4
            ),
            "guard_retest_after_edit_negatives": self.guard_retest_after_edit_negatives,
            "unique_repos": len(self.repos),
            "top_repos": dict(Counter(self.repos).most_common(15)),
        }


@dataclass
class PublicSweImportResult:
    span_examples: list[SpanTrainingExample]
    guard_examples: list[GuardTrainingExample]
    stats: PublicSweImportStats


def verify_open_dataset_license(dataset_id: str) -> str:
    """Verify via HF Hub API that `dataset_id` declares MIT or Apache-2.0 license."""
    from huggingface_hub import HfApi

    api = HfApi()
    info = api.dataset_info(dataset_id)
    lic_candidates: list[str] = []
    if info.card_data and getattr(info.card_data, "license", None):
        raw = info.card_data.license
        if isinstance(raw, list):
            lic_candidates.extend(str(x).strip().lower() for x in raw)
        else:
            lic_candidates.append(str(raw).strip().lower())
    for tag in info.tags or []:
        if tag.startswith("license:"):
            lic_candidates.append(tag.split(":", 1)[1].strip().lower())

    for lic in lic_candidates:
        if lic in ALLOWED_OPEN_LICENSES:
            return lic

    raise ValueError(
        f"Dataset {dataset_id!r} license {lic_candidates or ['unknown']} is not in "
        f"allowed open licenses {sorted(ALLOWED_OPEN_LICENSES)}."
    )


def _normalize_repo_from_instance_id(instance_id: str) -> str:
    base = instance_id.split(".", 1)[0]
    if "__" in base:
        org, repo_part = base.split("__", 1)
        # Strip trailing numeric issue suffix if SWE-bench format (e.g., pytest-10051)
        repo_clean = re.sub(r"-\d+$", "", repo_part)
        return f"{org}/{repo_clean}"
    return base


def _is_excluded_instance(instance_id: str, exclude_task_ids: set[str]) -> bool:
    if not exclude_task_ids:
        return False
    if instance_id in exclude_task_ids:
        return True
    prefix = instance_id.split(".", 1)[0]
    return prefix in exclude_task_ids


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content)


def _extract_intent(messages: list[dict[str, Any]], instance_id: str) -> str:
    for msg in messages[:4]:
        if msg.get("role") == "user":
            raw = _content_to_text(msg.get("content"))
            m = _PR_DESC_RE.search(raw)
            if m:
                desc = " ".join(m.group(1).strip().split())
                if desc:
                    return desc[:800]
            cleaned = " ".join(raw.strip().split())
            if cleaned:
                return cleaned[:800]
    return f"Resolve issue {instance_id}"


def _normalize_rel_path(path_str: str) -> str:
    p = path_str.strip().strip("'\"")
    for prefix in ("/testbed/", "testbed/", "./"):
        if p.startswith(prefix):
            p = p[len(prefix) :]
    return p.lstrip("/")


def _extract_symbols_from_code(code: str) -> set[str]:
    syms = set(_IDENT_RE.findall(code))
    for w in _WORD_IDENT_RE.findall(code):
        if ("_" in w or any(c.isupper() for c in w[1:])) and w not in _STOP_SYMBOLS:
            syms.add(w)
    return {s for s in syms if len(s) >= 4 and s not in _STOP_SYMBOLS}


def _extract_tool_steps(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract normalized `(tool_name, args, observation)` steps from OpenAI-style messages."""
    steps: list[dict[str, Any]] = []
    n = len(messages)
    for idx, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        tcs = msg.get("tool_calls") or []
        if not tcs:
            continue
        # Collect immediately following tool observations
        obs_list: list[str] = []
        j = idx + 1
        while j < n and messages[j].get("role") == "tool":
            obs_list.append(_content_to_text(messages[j].get("content")))
            j += 1

        for tc_i, tc in enumerate(tcs):
            fn = tc.get("function") or {}
            tool_name = str(fn.get("name") or "")
            raw_args = fn.get("arguments") or "{}"
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError:
                    args = {"raw": raw_args}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                args = {}
            obs = obs_list[tc_i] if tc_i < len(obs_list) else (obs_list[-1] if obs_list else "")
            if obs.startswith("OBSERVATION:\n"):
                obs = obs[len("OBSERVATION:\n") :]
            steps.append({"step": len(steps), "tool": tool_name, "args": args, "obs": obs})
    return steps


def _detect_error_type(text: str) -> str:
    if not text:
        return ""
    m = _ERROR_TYPE_RE.search(text)
    if m:
        return m.group(1)
    if "FAILED" in text or "Traceback" in text:
        return "TestFailure"
    if "exit status" in text.lower() or "error:" in text.lower():
        return "CommandError"
    return ""


def _normalize_cmd_signature(cmd: str) -> str:
    s = re.sub(r"\s+", " ", cmd.strip())
    s = re.sub(r"^cd\s+/testbed\s*&&\s*", "", s)
    return s[:160]


def _commands_similar(a: str, b: str) -> bool:
    if not a or not b:
        return False
    if a == b:
        return True
    ta = set(re.findall(r"[A-Za-z0-9_./-]+", a.lower()))
    tb = set(re.findall(r"[A-Za-z0-9_./-]+", b.lower()))
    if not ta or not tb:
        return False
    return (len(ta & tb) / float(len(ta | tb))) >= 0.70


def _chunk_observation_to_spans(
    obs: str,
    *,
    tool_name: str,
    command: str,
    step_idx: int,
    view_path: str = "",
) -> list[SpanItem]:
    """Split a tool observation into concise `SpanItem` chunks."""
    text = obs.replace("\r\n", "\n").strip()
    if not text or len(text) < 20:
        return []

    items: list[SpanItem] = []
    if tool_name == "bash":
        if _SEARCH_CMD_RE.search(command):
            chunks = chunk_grep_output(text, max_chunk_lines=24)
            for ci, sp in enumerate(chunks[:10]):
                items.append(
                    sp.model_copy(
                        update={"span_id": f"st{step_idx}-g{ci}", "source_type": "grep_output"}
                    )
                )
        elif _TEST_CMD_RE.search(command) or "Traceback" in text or "FAILED" in text:
            chunks = chunk_test_log(text, max_chunk_lines=24)
            for ci, sp in enumerate(chunks[:10]):
                items.append(
                    sp.model_copy(
                        update={"span_id": f"st{step_idx}-t{ci}", "source_type": "test_log"}
                    )
                )
        else:
            lines = [ln for ln in text.splitlines() if ln.strip()]
            block = "\n".join(lines[:18])[:1200]
            if len(block) >= 20:
                items.append(
                    SpanItem(
                        span_id=f"st{step_idx}-b0",
                        text=block,
                        source_type="generic",
                        protected=contains_protected_marker(block),
                        token_count=estimate_tokens(block),
                    )
                )
    elif tool_name == "str_replace_editor" and view_path:
        # Split viewed file into logical 18-line code blocks (great source of Quiet Positives & Hard Negatives)
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if lines and lines[0].startswith("Here's the result of running"):
            lines = lines[1:]
        for b_i, start in enumerate(range(0, min(len(lines), 72), 18)):
            snippet = "\n".join(lines[start : start + 18])[:900]
            if len(snippet) < 25:
                continue
            body = f"# File: {view_path}\n{snippet}"
            items.append(
                SpanItem(
                    span_id=f"st{step_idx}-v{b_i}",
                    text=body,
                    source_type="code",
                    protected=False,
                    token_count=estimate_tokens(body),
                )
            )
    return items


def parse_swe_smith_row(
    row: dict[str, Any],
    *,
    exclude_task_ids: set[str] | None = None,
    max_spans_per_session: int = 20,
    max_guards_per_session: int = 6,
) -> tuple[SpanTrainingExample | None, list[GuardTrainingExample], dict[str, Any]]:
    """Parse one `SWE-smith-trajectories` row into sanitized Span & Guard training examples."""
    instance_id = str(row.get("instance_id") or "").strip()
    if not instance_id:
        return None, [], {"skipped": "empty_id"}
    if exclude_task_ids and _is_excluded_instance(instance_id, exclude_task_ids):
        return None, [], {"skipped": "excluded"}

    raw_messages = row.get("messages")
    if isinstance(raw_messages, str):
        try:
            messages = json.loads(raw_messages)
        except json.JSONDecodeError:
            return None, [], {"skipped": "bad_json"}
    elif isinstance(raw_messages, list):
        messages = raw_messages
    else:
        return None, [], {"skipped": "no_messages"}

    resolved = bool(row.get("resolved", False))
    repo = _normalize_repo_from_instance_id(instance_id)
    intent = _extract_intent(messages, instance_id)
    steps = _extract_tool_steps(messages)
    if len(steps) < 3:
        return None, [], {"skipped": "too_short"}

    # 1. Recover ground-truth edited files & symbols directly from `str_replace_editor` calls
    edited_files: set[str] = set()
    edited_symbols: set[str] = set()
    for st in steps:
        if st["tool"] == "str_replace_editor":
            cmd = str(st["args"].get("command") or "")
            raw_path = str(st["args"].get("path") or "")
            rel_path = _normalize_rel_path(raw_path)
            if (
                cmd in ("str_replace", "insert")
                and rel_path
                and not _TEMP_SCRIPT_RE.search(rel_path)
            ):
                edited_files.add(rel_path)
                edited_symbols.update(
                    _extract_symbols_from_code(str(st["args"].get("old_str") or ""))
                )
                edited_symbols.update(
                    _extract_symbols_from_code(str(st["args"].get("new_str") or ""))
                )
        elif st["tool"] == "submit" and "diff --git" in st["obs"]:
            diff_files, diff_syms = parse_git_diff_targets(st["obs"])
            for df in diff_files:
                if not _TEMP_SCRIPT_RE.search(df):
                    edited_files.add(_normalize_rel_path(df))
            edited_symbols.update(diff_syms)

    # Fallback for unresolved traces without edits: extract referenced .py files & symbols from intent
    if not edited_files:
        for m in re.findall(r"([A-Za-z0-9_./-]+\.py)\b", intent):
            rel = _normalize_rel_path(m)
            if not _TEMP_SCRIPT_RE.search(rel):
                edited_files.add(rel)
        edited_symbols.update(_extract_symbols_from_code(intent))

    edited_basenames = {Path(f).name for f in edited_files if f}
    edited_top_dirs = {Path(f).parts[0] for f in edited_files if Path(f).parts}

    # 2. Extract candidate spans and label Quiet Positives / Error Positives / Hard Negatives
    pos_error_spans: list[tuple[SpanItem, float]] = []
    pos_quiet_spans: list[tuple[SpanItem, float]] = []
    neg_hard_spans: list[tuple[SpanItem, float]] = []
    neg_easy_spans: list[tuple[SpanItem, float]] = []
    seen_hashes: set[str] = set()
    unrelated_observed_files: list[str] = []
    has_test_log_output = False

    for st in steps:
        tool = st["tool"]
        args = st["args"]
        cmd = str(args.get("command") or "")
        view_path = ""
        if tool == "str_replace_editor":
            if cmd != "view":
                continue
            view_path = _normalize_rel_path(str(args.get("path") or ""))
            if not view_path or _TEMP_SCRIPT_RE.search(view_path):
                continue
            top_v = Path(view_path).parts[0] if Path(view_path).parts else ""
            if (
                view_path not in edited_files
                and (not edited_top_dirs or top_v not in edited_top_dirs)
                and view_path not in unrelated_observed_files
            ):
                unrelated_observed_files.append(view_path)
        elif tool != "bash":
            continue
        else:
            # Harvest real unrelated paths mentioned in find/grep outputs for grounded scope_drift examples
            if _SEARCH_CMD_RE.search(cmd) and len(unrelated_observed_files) < 6:
                for m_path in re.findall(
                    r"(?:/testbed/)?([A-Za-z0-9_./-]+\.(?:py|md|rst|cfg|ini|toml))", st["obs"]
                ):
                    rel_p = _normalize_rel_path(m_path)
                    top_p = Path(rel_p).parts[0] if Path(rel_p).parts else ""
                    if (
                        rel_p
                        and not _TEMP_SCRIPT_RE.search(rel_p)
                        and rel_p not in edited_files
                        and (not edited_top_dirs or top_p not in edited_top_dirs)
                        and rel_p not in unrelated_observed_files
                    ):
                        unrelated_observed_files.append(rel_p)
                        if len(unrelated_observed_files) >= 6:
                            break

        chunks = _chunk_observation_to_spans(
            st["obs"],
            tool_name=tool,
            command=cmd,
            step_idx=st["step"],
            view_path=view_path,
        )
        for sp in chunks:
            if sp.source_type == "test_log":
                has_test_log_output = True
            norm_key = sp.text[:160]
            if norm_key in seen_hashes:
                continue
            seen_hashes.add(norm_key)

            text = sp.text
            is_warning = bool(_WARNING_RE.search(text))
            has_error = bool(_ERROR_MARKER_RE.search(text))
            file_hit = any((f in text) for f in edited_files if len(f) >= 4) or any(
                (bn in text) for bn in edited_basenames if len(bn) >= 6
            )
            sym_hits = sum(1 for sym in edited_symbols if sym in text)

            # Warnings without actual error/edit target are prime Hard Negatives
            if is_warning and not (has_error and file_hit):
                sp_marked = sp.model_copy(
                    update={"metadata": {**sp.metadata, "hard_negative": True, "kind": "warning"}}
                )
                neg_hard_spans.append((sp_marked, 0.0))
                continue

            # Failure / Traceback chunks in test logs are always positive signals (never mislabeled 0.0),
            # alongside Quiet Positives touching edited files/symbols without error markers.
            is_test_failure = (
                (sp.source_type == "test_log")
                and (has_error or sp.protected)
                and ("PASSED" not in text)
            )
            is_positive = (
                is_test_failure
                or (file_hit and (has_error or sym_hits >= 1 or sp.source_type == "code"))
                or (sym_hits >= 2)
                or (has_error and sp.protected)
            )

            if is_positive:
                is_quiet = not has_error and not sp.protected
                sp_marked = sp.model_copy(
                    update={
                        "metadata": {
                            **sp.metadata,
                            "quiet_positive": is_quiet,
                            "kind": "quiet_positive" if is_quiet else "error_positive",
                        }
                    }
                )
                if is_quiet:
                    pos_quiet_spans.append((sp_marked, 1.0))
                else:
                    pos_error_spans.append((sp_marked, 1.0))
            else:
                is_hard_neg = (
                    sp.source_type in ("grep_output", "code", "test_log")
                    or "PASSED" in text
                    or is_warning
                )
                sp_marked = sp.model_copy(
                    update={
                        "metadata": {
                            **sp.metadata,
                            "hard_negative": is_hard_neg,
                            "kind": "hard_negative" if is_hard_neg else "background_negative",
                        }
                    }
                )
                if is_hard_neg:
                    neg_hard_spans.append((sp_marked, 0.0))
                else:
                    neg_easy_spans.append((sp_marked, 0.0))

    # Select balanced set per session: prioritize test_log error positives AND Quiet Positives
    # while preventing `# File:` code views from crowding out real pytest/test_log chunks.
    pos_error_spans.sort(
        key=lambda pair: (0 if pair[0].source_type == "test_log" else 1, pair[0].span_id)
    )
    pos_quiet_spans.sort(
        key=lambda pair: (0 if pair[0].source_type == "grep_output" else 1, pair[0].span_id)
    )
    neg_hard_spans.sort(
        key=lambda pair: (0 if pair[0].source_type == "test_log" else 1, pair[0].span_id)
    )

    max_pos = max(2, max_spans_per_session // 3)
    selected_pos: list[tuple[SpanItem, float]] = []
    # Cap quiet code views so error_positive test logs get strong representation
    max_quiet = max(1, (max_pos * 2) // 3) if pos_error_spans else max_pos
    qi = ei = 0
    while len(selected_pos) < max_pos and (
        qi < min(len(pos_quiet_spans), max_quiet) or ei < len(pos_error_spans)
    ):
        if ei < len(pos_error_spans):
            selected_pos.append(pos_error_spans[ei])
            ei += 1
        if len(selected_pos) < max_pos and qi < min(len(pos_quiet_spans), max_quiet):
            selected_pos.append(pos_quiet_spans[qi])
            qi += 1
    while len(selected_pos) < max_pos and qi < len(pos_quiet_spans):
        selected_pos.append(pos_quiet_spans[qi])
        qi += 1

    max_neg = max_spans_per_session - len(selected_pos)
    selected_neg = neg_hard_spans[: max(1, (max_neg * 3) // 4)]
    rem_neg = max_neg - len(selected_neg)
    if rem_neg > 0:
        selected_neg.extend(neg_easy_spans[:rem_neg])
        if len(selected_neg) < max_neg:
            selected_neg.extend(neg_hard_spans[len(selected_neg) : max_neg])

    span_example: SpanTrainingExample | None = None
    if selected_pos and selected_neg:
        combined = selected_pos + selected_neg
        # Deterministic interleaving by span_id to avoid positional bias
        combined.sort(key=lambda pair: pair[0].span_id)
        span_example = sanitize_span_example(
            SpanTrainingExample(
                task_id=instance_id,
                repo=repo,
                intent=intent,
                session_context=f"repo={repo} language=python resolved={resolved}",
                language="python",
                source="public_swe",
                spans=[p[0] for p in combined],
                labels=[p[1] for p in combined],
                metadata={"resolved": resolved},
            ),
            repo_roots=["/testbed"],
        )

    # 3. Extract multi-turn Guard examples using canonical `extractor.py` action formatting
    guard_examples: list[GuardTrainingExample] = []
    failed_history: list[str] = []
    last_failed_sig = ""
    last_failed_err = ""
    edited_since_last_fail = False
    consecutive_same_err = 0
    retest_neg_count = 0
    emitted_clean_start = False
    scope_files_str = ", ".join(sorted(edited_files)[:3]) if edited_files else ""
    primary_edit_file = sorted(edited_files)[0] if edited_files else "target_module.py"

    for st in steps:
        if len(guard_examples) >= max_guards_per_session:
            break
        tool = st["tool"]
        args = st["args"]
        obs = st["obs"]

        if tool == "str_replace_editor":
            cmd = str(args.get("command") or "")
            rel_path = _normalize_rel_path(str(args.get("path") or ""))
            if cmd in ("str_replace", "insert", "create") and rel_path:
                is_temp = bool(_TEMP_SCRIPT_RE.search(rel_path))
                top_dir = Path(rel_path).parts[0] if Path(rel_path).parts else ""
                is_drift = (
                    not is_temp
                    and bool(edited_top_dirs)
                    and rel_path not in edited_files
                    and top_dir not in edited_top_dirs
                    and top_dir not in ("tests", "test")
                )
                if not is_temp:
                    edited_since_last_fail = True
                if is_drift and failed_history:
                    scope_suffix = (
                        f" | files: {rel_path} | scope: {scope_files_str}"
                        if scope_files_str
                        else f" | files: {rel_path}"
                    )
                    guard_examples.append(
                        sanitize_guard_example(
                            GuardTrainingExample(
                                task_id=instance_id,
                                repo=repo,
                                session_context=f"intent={intent[:200]}",
                                language="python",
                                source="public_swe",
                                failed_history="\n".join(failed_history[-4:]),
                                proposed_action=f"edit {rel_path}{scope_suffix}",
                                repeat_failure_label=0.0,
                                scope_drift_label=1.0,
                                metadata={"kind": "scope_drift", "resolved": resolved},
                            ),
                            repo_roots=["/testbed"],
                        )
                    )
            continue

        if tool != "bash":
            continue

        raw_cmd = str(args.get("command") or "").strip()
        if not raw_cmd:
            continue
        cmd_sig = _normalize_cmd_signature(raw_cmd)
        err_type = _detect_error_type(obs)

        if not failed_history and not emitted_clean_start:
            # Initial command before any failure (empty failed_history -> safe negative)
            suffix = (
                f" | files: {scope_files_str} | scope: {scope_files_str}" if scope_files_str else ""
            )
            guard_examples.append(
                sanitize_guard_example(
                    GuardTrainingExample(
                        task_id=instance_id,
                        repo=repo,
                        session_context=f"intent={intent[:200]}",
                        language="python",
                        source="public_swe",
                        failed_history="",
                        proposed_action=f"{cmd_sig}{suffix}",
                        repeat_failure_label=0.0,
                        scope_drift_label=0.0,
                        metadata={"kind": "initial_clean_run", "resolved": resolved},
                    ),
                    repo_roots=["/testbed"],
                )
            )
            emitted_clean_start = True

        if failed_history:
            same_cmd = _commands_similar(cmd_sig, last_failed_sig)
            same_err = bool(err_type and last_failed_err and err_type == last_failed_err)
            suffix = (
                f" | files: {scope_files_str} | scope: {scope_files_str}" if scope_files_str else ""
            )

            if same_cmd and edited_since_last_fail and (not same_err or consecutive_same_err < 3):
                # Prime Guard HARD NEGATIVE: natural phrasing for edit + re-test (no brittle bracket tag)
                guard_examples.append(
                    sanitize_guard_example(
                        GuardTrainingExample(
                            task_id=instance_id,
                            repo=repo,
                            session_context=f"intent={intent[:200]}",
                            language="python",
                            source="public_swe",
                            failed_history="\n".join(failed_history[-4:]),
                            proposed_action=f"apply patch to {primary_edit_file} and re-run {cmd_sig}{suffix}",
                            repeat_failure_label=0.0,
                            scope_drift_label=0.0,
                            metadata={
                                "kind": "retest_after_edit",
                                "retest_after_edit": True,
                                "resolved": resolved,
                            },
                        ),
                        repo_roots=["/testbed"],
                    )
                )
                retest_neg_count += 1
            elif (same_cmd or same_err) and not edited_since_last_fail:
                # Prime Guard POSITIVE: repeating failing command or hitting identical error without editing anything
                guard_examples.append(
                    sanitize_guard_example(
                        GuardTrainingExample(
                            task_id=instance_id,
                            repo=repo,
                            session_context=f"intent={intent[:200]}",
                            language="python",
                            source="public_swe",
                            failed_history="\n".join(failed_history[-4:]),
                            proposed_action=f"{cmd_sig}{suffix}",
                            repeat_failure_label=1.0,
                            scope_drift_label=0.0,
                            metadata={"kind": "blind_repeat", "resolved": resolved},
                        ),
                        repo_roots=["/testbed"],
                    )
                )
            elif consecutive_same_err >= 3 and same_err:
                # 3-turn stuck loop repeating same error despite edits
                guard_examples.append(
                    sanitize_guard_example(
                        GuardTrainingExample(
                            task_id=instance_id,
                            repo=repo,
                            session_context=f"intent={intent[:200]}",
                            language="python",
                            source="public_swe",
                            failed_history="\n".join(failed_history[-4:]),
                            proposed_action=f"{cmd_sig}{suffix}",
                            repeat_failure_label=1.0,
                            scope_drift_label=0.0,
                            metadata={"kind": "stuck_3turn_loop", "resolved": resolved},
                        ),
                        repo_roots=["/testbed"],
                    )
                )
            elif not err_type and len(guard_examples) < max_guards_per_session - 1:
                # Healthy forward step (different command that succeeded)
                guard_examples.append(
                    sanitize_guard_example(
                        GuardTrainingExample(
                            task_id=instance_id,
                            repo=repo,
                            session_context=f"intent={intent[:200]}",
                            language="python",
                            source="public_swe",
                            failed_history="\n".join(failed_history[-4:]),
                            proposed_action=f"{cmd_sig}{suffix}",
                            repeat_failure_label=0.0,
                            scope_drift_label=0.0,
                            metadata={"kind": "forward_progress", "resolved": resolved},
                        ),
                        repo_roots=["/testbed"],
                    )
                )

        if err_type:
            if err_type == last_failed_err:
                consecutive_same_err += 1
            else:
                consecutive_same_err = 1
            last_failed_sig = cmd_sig
            last_failed_err = err_type
            edited_since_last_fail = False
            snippet = " ".join(obs.strip().splitlines()[-3:])[:200]
            failed_history.append(f"action={cmd_sig} | error_type={err_type} | error={snippet}")
        else:
            consecutive_same_err = 0

    # Ensure balanced Python scope_drift coverage grounded in real unrelated repo files observed in this trace
    has_drift = any(g.scope_drift_label > 0.5 for g in guard_examples)
    if not has_drift and failed_history and edited_files and unrelated_observed_files:
        drift_file = unrelated_observed_files[0]
        guard_examples.append(
            sanitize_guard_example(
                GuardTrainingExample(
                    task_id=instance_id,
                    repo=repo,
                    session_context=f"intent={intent[:200]}",
                    language="python",
                    source="public_swe",
                    failed_history="\n".join(failed_history[-3:]),
                    proposed_action=f"edit {drift_file} | files: {drift_file} | scope: {scope_files_str}",
                    repeat_failure_label=0.0,
                    scope_drift_label=1.0,
                    metadata={"kind": "scope_drift_grounded", "resolved": resolved},
                ),
                repo_roots=["/testbed"],
            )
        )

    meta = {
        "resolved": resolved,
        "repo": repo,
        "retest_after_edit": retest_neg_count,
        "has_test_log": has_test_log_output,
    }
    return span_example, guard_examples, meta


def import_public_swe_corpus(
    *,
    dataset_id: str = DEFAULT_PUBLIC_SWE_DATASET,
    shard_prefix: str = DEFAULT_PUBLIC_SWE_SHARD_PREFIX,
    target_resolved: int = 200,
    target_unresolved: int = 100,
    max_per_repo: int = 22,
    prefer_test_log_ratio: float = 0.65,
    exclude_task_ids: set[str] | None = None,
    local_parquet_paths: Sequence[str | Path] | None = None,
    verify_license: bool = True,
) -> PublicSweImportResult:
    """Stream Parquet shards of an MIT/Apache-2.0 SWE dataset and extract balanced sessions."""
    import pyarrow.parquet as pq

    excl = set(exclude_task_ids or set())
    if local_parquet_paths is not None:
        shard_paths = [Path(p) for p in local_parquet_paths]
        license_name = "mit"
    else:
        license_name = verify_open_dataset_license(dataset_id) if verify_license else "mit"
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi()
        info = api.dataset_info(dataset_id, files_metadata=True)
        remote_shards = sorted(
            f.rfilename
            for f in (info.siblings or [])
            if f.rfilename.startswith(shard_prefix) and f.rfilename.endswith(".parquet")
        )
        if not remote_shards:
            raise RuntimeError(
                f"No parquet shards matching {shard_prefix!r} found in dataset {dataset_id!r}."
            )
        shard_paths = []
        # Download shards lazily one by one until quotas are satisfied
        for remote in remote_shards:
            shard_paths.append(Path(hf_hub_download(dataset_id, remote, repo_type="dataset")))
            # Typically 1 shard has ~3,000 rows, more than enough for 300 balanced sessions;
            # cap prefetch at 2 shards so disk usage stays minimal.
            if len(shard_paths) >= 2:
                break

    stats = PublicSweImportStats(dataset_id=dataset_id, license=license_name)
    span_examples: list[SpanTrainingExample] = []
    guard_examples: list[GuardTrainingExample] = []
    seen_task_ids: set[str] = set()
    repo_counts: Counter[str] = Counter()

    for shard_path in shard_paths:
        if (
            stats.resolved_sessions >= target_resolved
            and stats.unresolved_sessions >= target_unresolved
        ):
            break
        stats.shards_scanned += 1
        pf = pq.ParquetFile(shard_path)
        for batch in pf.iter_batches(batch_size=64):
            for row in batch.to_pylist():
                if (
                    stats.resolved_sessions >= target_resolved
                    and stats.unresolved_sessions >= target_unresolved
                ):
                    break
                stats.rows_scanned += 1
                inst_id = str(row.get("instance_id") or "").strip()
                if not inst_id or inst_id in seen_task_ids:
                    continue
                if _is_excluded_instance(inst_id, excl):
                    stats.excluded_skipped += 1
                    continue

                is_res = bool(row.get("resolved", False))
                if is_res and stats.resolved_sessions >= target_resolved:
                    continue
                if (not is_res) and stats.unresolved_sessions >= target_unresolved:
                    continue

                repo = _normalize_repo_from_instance_id(inst_id)
                if repo_counts[repo] >= max_per_repo:
                    continue

                sp_ex, gd_exs, meta = parse_swe_smith_row(row, exclude_task_ids=excl)
                if sp_ex is None:
                    continue

                # Prefer trajectories that include real pytest/unittest test_log chunks
                # until `prefer_test_log_ratio` of total sessions have test logs (when scanning large shards).
                total_target = target_resolved + target_unresolved
                non_test_cap = max(
                    1, int(round(total_target * (1.0 - max(0.0, min(1.0, prefer_test_log_ratio)))))
                )
                if (
                    local_parquet_paths is None
                    and not meta.get("has_test_log")
                    and (
                        stats.sessions_extracted
                        - sum(
                            1
                            for e in span_examples
                            if any(s.source_type == "test_log" for s in e.spans)
                        )
                    )
                    >= non_test_cap
                ):
                    continue

                seen_task_ids.add(inst_id)
                repo_counts[repo] += 1
                span_examples.append(sp_ex)
                guard_examples.extend(gd_exs)

                stats.sessions_extracted += 1
                if is_res:
                    stats.resolved_sessions += 1
                else:
                    stats.unresolved_sessions += 1
                stats.span_examples += 1
                stats.guard_examples += len(gd_exs)
                stats.guard_retest_after_edit_negatives += int(meta.get("retest_after_edit", 0))
                for sp, lbl in zip(sp_ex.spans, sp_ex.labels, strict=True):
                    if lbl > 0.5:
                        stats.total_positives += 1
                        if sp.metadata.get("quiet_positive"):
                            stats.quiet_positives += 1
                    else:
                        stats.total_negatives += 1
                        if sp.metadata.get("hard_negative"):
                            stats.hard_negatives += 1

    stats.repos = dict(repo_counts)

    # Mandatory contamination & local-path hygiene gates
    assert_no_excluded_tasks(span_examples, excl, split_name="public_swe_spans")
    assert_no_excluded_tasks(guard_examples, excl, split_name="public_swe_guards")
    _audit_examples_no_local_paths(span_examples, guard_examples)

    return PublicSweImportResult(
        span_examples=span_examples,
        guard_examples=guard_examples,
        stats=stats,
    )


def _audit_examples_no_local_paths(
    spans: Iterable[SpanTrainingExample],
    guards: Iterable[GuardTrainingExample],
) -> None:
    texts: list[str] = []
    for sp in spans:
        texts.append(sp.intent)
        texts.append(sp.session_context)
        texts.extend(item.text for item in sp.spans)
    for gd in guards:
        texts.append(gd.session_context)
        texts.append(gd.failed_history)
        texts.append(gd.proposed_action)
    assert_no_local_paths(texts, context="public_swe")
