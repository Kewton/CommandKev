"""Unit tests for Step 1: path anonymization and benchmark-contamination exclusion guard."""

from __future__ import annotations

from pathlib import Path

import pytest

from commandkev.data import (
    DataContaminationError,
    assert_no_excluded_tasks,
    assert_no_local_paths,
    discover_eval_task_ids_from_dir,
    extract_from_traces,
    find_local_path_leaks,
    load_exclude_task_ids,
    sanitize_guard_example,
    sanitize_span_example,
    sanitize_text,
    sanitize_trace_record,
    write_exclude_task_ids,
)
from commandkev.schemas import (
    AgentTraceRecord,
    GuardTrainingExample,
    SpanItem,
    SpanTrainingExample,
    TraceAction,
    TraceToolOutput,
)

# Construct synthetic absolute-path prefixes dynamically so tracked test files
# themselves contain zero literal personal path strings.
_MAC_HOME = "/" + "Users" + "/alice"
_LINUX_HOME = "/" + "home" + "/bob"
_DEV_REPO = "/" + "Users" + "/dev/repos/demo"
_CI_HOME = "/" + "home" + "/ci/r1"


class TestPathSanitizer:
    def test_sanitize_text_strips_user_and_replay_paths(self) -> None:
        raw = (
            f'File "{_MAC_HOME}/work/repo/src/parser.py", line 42\n'
            "error[E0308]: /tmp/kev_replay_ab12cd/crates/core/src/lib.rs:10:5\n"
            f"also /private/tmp/kev_replay_9999/src/app.ts:8:1 and {_LINUX_HOME}/dev/pkg/mod.py"
        )
        cleaned = sanitize_text(raw, repo_roots=[f"{_MAC_HOME}/work/repo"])
        assert ("/" + "Users/") not in cleaned
        assert ("/" + "home/") not in cleaned
        assert "/tmp/kev_replay_" not in cleaned
        assert "<repo_root>/src/parser.py" in cleaned
        assert "<repo_root>/crates/core/src/lib.rs:10:5" in cleaned
        assert "<repo_root>/src/app.ts:8:1" in cleaned
        assert_no_local_paths([cleaned])

    def test_sanitize_records_and_examples_leaves_zero_leaks(self) -> None:
        trace = AgentTraceRecord(
            task_id="ts__demo-1",
            repo="demo/ts-repo",
            intent=f"Fix type error in {_DEV_REPO}/src/index.ts",
            session_context=f"Working in {_DEV_REPO}",
            language="typescript",
            source="git_replay",
            git_diff="--- a/src/index.ts\n+++ b/src/index.ts\n@@ -1 +1 @@\n-a\n+b\n",
            tool_outputs=[
                TraceToolOutput(
                    output_id="out-0",
                    source_type="test_log",
                    text="/tmp/kev_replay_001/src/index.ts(10,3): error TS2322",
                )
            ],
            actions=[
                TraceAction(
                    step=0,
                    action="npx tsc --noEmit /tmp/kev_replay_001/src/index.ts",
                    target_files=["/tmp/kev_replay_001/src/index.ts"],
                    allowed_scope=[f"{_DEV_REPO}/src/index.ts"],
                    succeeded=False,
                    error_type="TS2322",
                    error_message="/tmp/kev_replay_001/src/index.ts type mismatch",
                )
            ],
        )
        clean_trace = sanitize_trace_record(trace, repo_roots=[_DEV_REPO])
        assert clean_trace.actions[0].allowed_scope == ["src/index.ts"]
        assert clean_trace.actions[0].target_files == ["src/index.ts"]
        assert_no_local_paths(
            [
                clean_trace.intent,
                clean_trace.session_context,
                clean_trace.tool_outputs[0].text,
                clean_trace.actions[0].action,
                clean_trace.actions[0].error_message,
            ]
        )

        sp = SpanTrainingExample(
            task_id="t1",
            repo="r1",
            intent=f"Check {_DEV_REPO}/src/a.rs",
            session_context=_CI_HOME,
            spans=[SpanItem(span_id="s0", text=f"{_CI_HOME}/src/a.rs:12 error")],
            labels=[1.0],
        )
        clean_sp = sanitize_span_example(sp)
        assert_no_local_paths([clean_sp.intent, clean_sp.session_context, clean_sp.spans[0].text])

        gd = GuardTrainingExample(
            task_id="t1",
            repo="r1",
            session_context=_DEV_REPO,
            proposed_action="cargo test --manifest-path /tmp/kev_replay_xyz/Cargo.toml",
            failed_history=f"{_DEV_REPO}/src/lib.rs failed",
            repeat_failure_label=1.0,
            scope_drift_label=0.0,
        )
        clean_gd = sanitize_guard_example(gd)
        assert_no_local_paths(
            [clean_gd.session_context, clean_gd.proposed_action, clean_gd.failed_history]
        )

    def test_assert_no_local_paths_raises_on_leak(self) -> None:
        bad = f"Traceback File {_MAC_HOME}/secret/app.py line 1"
        assert find_local_path_leaks([bad])
        with pytest.raises(ValueError, match="Local absolute path leak"):
            assert_no_local_paths([bad])


class TestExcludeListAndLeakGuard:
    def test_discover_write_load_and_enforce_exclusion(self, tmp_path: Path) -> None:
        eval_dir = tmp_path / "run_evaluation" / "run1" / "modelA"
        (eval_dir / "pytest-dev__pytest-10051").mkdir(parents=True)
        (eval_dir / "pytest-dev__pytest-10051" / "report.json").write_text("{}", encoding="utf-8")
        (eval_dir / "django__django-10097").mkdir(parents=True)
        (eval_dir / "django__django-10097" / "eval.sh").write_text("#!/bin/sh\n", encoding="utf-8")

        discovered = discover_eval_task_ids_from_dir(tmp_path / "run_evaluation")
        assert discovered == {"pytest-dev__pytest-10051", "django__django-10097"}

        excl_file = write_exclude_task_ids(tmp_path / "exclude.txt", discovered)
        loaded = load_exclude_task_ids(excl_file)
        assert loaded == discovered

        traces = [
            AgentTraceRecord(
                task_id="pytest-dev__pytest-10051",
                repo="pytest-dev/pytest",
                intent="Fix caplog",
                git_diff="--- a/src/a.py\n+++ b/src/a.py\n@@ -1 +1 @@\n-a\n+b\n",
                tool_outputs=[
                    TraceToolOutput(
                        output_id="o0",
                        source_type="test_log",
                        text="FAILED src/a.py::test_x\nPASSED test_y\n",
                    )
                ],
            ),
            AgentTraceRecord(
                task_id="clean-org__clean-repo-42",
                repo="clean-org/clean-repo",
                intent="Fix parser",
                git_diff="--- a/src/p.py\n+++ b/src/p.py\n@@ -1 +1 @@\n-a\n+b\n",
                tool_outputs=[
                    TraceToolOutput(
                        output_id="o0",
                        source_type="test_log",
                        text="FAILED src/p.py::test_p\nPASSED test_q\n",
                    )
                ],
            ),
        ]
        spans, guards = extract_from_traces(traces, exclude_task_ids=loaded)
        assert all(s.task_id == "clean-org__clean-repo-42" for s in spans)
        assert_no_excluded_tasks(spans, loaded)
        assert_no_excluded_tasks(guards, loaded)

        # Explicitly verify contamination audit raises if a forbidden example sneaks in
        contaminated = [
            SpanTrainingExample(
                task_id="pytest-dev__pytest-10051",
                repo="pytest-dev/pytest",
                intent="bad",
                spans=[SpanItem(span_id="s0", text="x")],
                labels=[1.0],
            )
        ]
        with pytest.raises(DataContaminationError):
            assert_no_excluded_tasks(contaminated, loaded)
