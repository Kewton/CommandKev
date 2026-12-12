"""Startup `AgentTraceRecord` samples: determinism, realism, splits and CLI output."""

from __future__ import annotations

import hashlib
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from commandkev.chunkers import chunk_test_log
from commandkev.cli import main as cli_main
from commandkev.config import load_train_config
from commandkev.data import (
    extract_from_traces,
    generate_sample_traces,
    generate_synthetic_traces,
    parse_git_diff_targets,
    split_by_group,
    traces_to_json,
    traces_to_jsonl,
)
from commandkev.data.samples import LANGUAGES
from commandkev.schemas import AgentTraceRecord
from commandkev.train import train_model

REPO_ROOT = Path(__file__).resolve().parents[2]
_LOCAL_ABS_PATH_RE = re.compile(
    r"(?:/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/|[A-Za-z]:\\Users\\)"
)
_HUNK_RE = re.compile(r"^@@ -(\d+),(\d+) \+(\d+),(\d+) @@", re.MULTILINE)
_SYNTHETIC_24_SEED42_SHA256 = "ceb6396bddbb14a00c7b92d6dbd06c780d74db629af7547cf276eb986dfaba26"


def _diff_path_and_hunk(diff: str) -> tuple[str, int, int]:
    path_match = re.search(r"^\+\+\+ b/(.+)$", diff, re.MULTILINE)
    assert path_match is not None, diff
    hunk = _HUNK_RE.search(diff)
    assert hunk is not None, diff
    return path_match.group(1), int(hunk.group(3)), int(hunk.group(4))


def _hunk_counts(diff: str) -> tuple[int, int, int, int, int, int]:
    lines = diff.splitlines()
    header_index = next((index for index, line in enumerate(lines) if _HUNK_RE.match(line)), None)
    assert header_index is not None, diff
    hunk = _HUNK_RE.match(lines[header_index])
    assert hunk is not None, diff
    old = new = 0
    for line in lines[header_index + 1 :]:
        if line.startswith("diff --git"):
            break
        if not line or line.startswith("\\"):
            continue
        if line.startswith(" "):
            old += 1
            new += 1
        elif line.startswith("-"):
            old += 1
        elif line.startswith("+"):
            new += 1
    return int(hunk.group(1)), int(hunk.group(2)), int(hunk.group(3)), int(hunk.group(4)), old, new


def _grep_line_numbers(grep: str, path: str) -> set[int]:
    pattern = re.compile(rf"^{re.escape(path)}:(\d+):", re.MULTILINE)
    return {int(value) for value in pattern.findall(grep)}


def _error_line(log: str, path: str) -> int:
    patterns = (
        rf"{re.escape(path)}:(\d+):",
        rf"{re.escape(path)}\((\d+),",
        rf"--> {re.escape(path)}:(\d+):",
        rf"{re.escape(path)}:(\d+):\d+",
    )
    for pattern in patterns:
        match = re.search(pattern, log)
        if match is not None:
            return int(match.group(1))
    raise AssertionError(f"no {path}:LINE reference in log:\n{log}")


def _grep_content(grep: str, path: str, line: int) -> str:
    match = re.search(rf"^{re.escape(path)}:{line}:(.*)$", grep, re.MULTILINE)
    assert match is not None, (path, line, grep)
    return match.group(1)


def _jest_counts(label: str, log: str) -> tuple[int, int, int]:
    line = re.search(rf"{label}:\s+(.*)$", log, re.MULTILINE)
    assert line is not None, (label, log)
    payload = line.group(1)
    failed_match = re.search(r"(\d+) failed", payload)
    passed_match = re.search(r"(\d+) passed", payload)
    total_match = re.search(r"(\d+) total", payload)
    assert passed_match is not None and total_match is not None
    failed = int(failed_match.group(1)) if failed_match is not None else 0
    return failed, int(passed_match.group(1)), int(total_match.group(1))


def _diff_old_line(diff: str, line_number: int) -> tuple[str, bool]:
    """Return (content, was_removed) for an old line number inside the first hunk."""
    old_no: int | None = None
    for line in diff.splitlines():
        header = _HUNK_RE.match(line)
        if header is not None:
            old_no = int(header.group(1))
            continue
        if old_no is None or line.startswith("diff --git"):
            continue
        if line.startswith("\\"):
            continue
        if line.startswith("-"):
            if old_no == line_number:
                return line[1:], True
            old_no += 1
        elif line.startswith(" "):
            if old_no == line_number:
                return line[1:], False
            old_no += 1
    raise AssertionError(f"line {line_number} not found in diff:\n{diff}")


class TestSampleGeneration:
    def test_default_samples_match_expected_languages(self) -> None:
        traces = generate_sample_traces()
        assert len(traces) == 9
        counts = {language: 0 for language in LANGUAGES}
        for trace in traces:
            counts[trace.language] += 1
            assert trace.source == "sample"
        assert counts == {"python": 3, "typescript": 3, "rust": 3}

    def test_same_seed_is_identical_and_generation_is_ordered(self) -> None:
        assert traces_to_jsonl(generate_sample_traces(9, seed=11)) == traces_to_jsonl(
            generate_sample_traces(9, seed=11)
        )
        assert traces_to_jsonl(generate_sample_traces(9, seed=11)) != traces_to_jsonl(
            generate_sample_traces(9, seed=12)
        )

    def test_samples_contain_no_local_absolute_paths(self) -> None:
        payload = traces_to_jsonl(generate_sample_traces(9, seed=42))
        assert _LOCAL_ABS_PATH_RE.search(payload) is None

    def test_three_tasks_cover_all_languages(self) -> None:
        traces = generate_sample_traces(3)
        assert [trace.language for trace in traces] == list(LANGUAGES)

    def test_num_tasks_below_one_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            generate_sample_traces(0)

    def test_synthetic_generator_matches_main_output_hash(self) -> None:
        payload = json.dumps(
            [
                trace.model_dump(mode="json")
                for trace in generate_synthetic_traces(num_tasks=24, seed=42)
            ],
            sort_keys=True,
            separators=(",", ":"),
        )
        assert hashlib.sha256(payload.encode("utf-8")).hexdigest() == _SYNTHETIC_24_SEED42_SHA256

    def test_each_log_has_enough_noise(self) -> None:
        for trace in generate_sample_traces(9):
            log = trace.tool_outputs[0].text
            assert len(log.splitlines()) >= 20, (trace.task_id, len(log.splitlines()))

    def test_rust_tasks_are_either_compile_error_or_test_failure(self) -> None:
        kinds = {"compile": 0, "test": 0}
        for trace in generate_sample_traces(9):
            if trace.language != "rust":
                continue
            log = trace.tool_outputs[0].text
            has_compile = "error[E" in log
            has_test = "test result:" in log
            assert has_compile != has_test, trace.task_id
            if has_compile:
                kinds["compile"] += 1
                assert "Running " not in log
                assert "panicked at" not in log
                assert trace.actions[0].action.endswith("--no-run")
            else:
                kinds["test"] += 1
                assert "Running " in log
                assert "panicked at" in log
                assert "error[E" not in log
                assert "--no-run" not in trace.actions[0].action
        assert kinds["compile"] >= 1 and kinds["test"] >= 1

    def test_typescript_compile_and_test_logs_stay_distinct(self) -> None:
        for trace in generate_sample_traces(9):
            if trace.language != "typescript":
                continue
            log = trace.tool_outputs[0].text
            if "error TS" in log:
                assert "Tests:" in log
                assert "tsc" in trace.actions[0].action
            else:
                assert "Test Suites" in log
                assert "jest" in trace.actions[0].action

    def test_log_line_order_is_realistic(self) -> None:
        for trace in generate_sample_traces(9):
            log = trace.tool_outputs[0].text
            if trace.language == "python":
                assert log.index("test session starts") < log.index("collected 10 items")
                assert log.index("collected 10 items") < log.index("FAILED")
                assert log.index("FAILURES") < log.index("short test summary info")
                assert log.index("short test summary info") < log.index("1 failed, 9 passed")
            elif trace.language == "typescript":
                if "error TS" in log:
                    assert log.index("PASS ") < log.index("Tests:")
                    assert log.index("Tests:") < log.index("error TS")
                else:
                    assert log.index("FAIL ") < log.index("PASS ")
                    assert log.index("PASS ") < log.index("Test Suites:")
                    assert log.index("Test Suites:") < log.index("Tests:")
            else:
                if "error[E" in log:
                    assert log.index("Compiling ") < log.index("error[E")
                    assert log.index("error[E") < log.index("error: could not compile")
                else:
                    assert log.index("Compiling ") < log.index("Finished ")
                    assert log.index("Finished ") < log.index("Running ")
                    assert log.index("Running ") < log.index("running 9 tests")
                    assert log.index("running 9 tests") < log.index("FAILED")
                    assert log.index("FAILED") < log.index("panicked at")
                    assert log.index("panicked at") < log.index("test result:")

    def test_log_counts_match_summaries(self) -> None:
        for trace in generate_sample_traces(9):
            log = trace.tool_outputs[0].text
            if trace.language == "python":
                collected_match = re.search(r"collected (\d+) items", log)
                assert collected_match is not None
                collected = int(collected_match.group(1))
                passed = len(re.findall(r" PASSED\s+\[\s*\d+%\]$", log, re.MULTILINE))
                failed = len(re.findall(r" FAILED\s+\[\s*\d+%\]$", log, re.MULTILINE))
                summary = re.search(r"(\d+) failed, (\d+) passed in", log)
                assert summary is not None
                assert (passed, failed) == (int(summary.group(2)), int(summary.group(1)))
                assert passed + failed == collected
            elif trace.language == "typescript" and "Test Suites:" in log:
                suites = _jest_counts("Test Suites", log)
                tests = _jest_counts("Tests", log)
                assert len(re.findall(r"^FAIL ", log, re.MULTILINE)) == suites[0]
                assert len(re.findall(r"^PASS ", log, re.MULTILINE)) == suites[1]
                assert suites[0] + suites[1] == suites[2]
                assert len(re.findall(r"✕ ", log)) == tests[0]
                assert len(re.findall(r"✓ ", log)) == tests[1]
                assert tests[0] + tests[1] == tests[2]
            elif trace.language == "rust" and "test result:" in log:
                running_match = re.search(r"running (\d+) tests", log)
                assert running_match is not None
                running = int(running_match.group(1))
                passed = len(re.findall(r"^test .+ \.\.\. ok$", log, re.MULTILINE))
                failed = len(re.findall(r"^test .+ \.\.\. FAILED$", log, re.MULTILINE))
                summary = re.search(r"test result: FAILED\. (\d+) passed; (\d+) failed", log)
                assert summary is not None
                assert (passed, failed) == (int(summary.group(1)), int(summary.group(2)))
                assert passed + failed == running

    def test_diffs_match_hunk_counts_and_language_syntax(self) -> None:
        for trace in generate_sample_traces(9):
            old_start, old_count, new_start, new_count, actual_old, actual_new = _hunk_counts(
                trace.git_diff
            )
            assert actual_old == old_count, trace.task_id
            assert actual_new == new_count, trace.task_id
            assert old_start > 0 and new_start > 0
            if trace.language in {"typescript", "rust"}:
                assert not re.search(r"^\s*[+-].*\bdef\b", trace.git_diff, re.MULTILINE)
                assert "payload is None" not in trace.git_diff

    def test_error_line_matches_grep_and_diff(self) -> None:
        for trace in generate_sample_traces(9):
            path, new_start, new_count = _diff_path_and_hunk(trace.git_diff)
            line = _error_line(trace.tool_outputs[0].text, path)
            grep = trace.tool_outputs[1].text
            assert line in _grep_line_numbers(grep, path), trace.task_id
            assert new_start <= line < new_start + new_count, (trace.task_id, line, new_start)
            grep_content = _grep_content(grep, path, line)
            diff_content, removed = _diff_old_line(trace.git_diff, line)
            assert diff_content == grep_content, (trace.task_id, line)
            assert removed is True, (trace.task_id, line)


class TestExtractionAndTraining:
    def test_each_language_yields_positive_and_negative_spans(self) -> None:
        traces = generate_sample_traces(9)
        languages = {trace.task_id: trace.language for trace in traces}
        span_examples, _ = extract_from_traces(traces)
        for language in LANGUAGES:
            labels = {
                label
                for example in span_examples
                if languages[example.task_id] == language
                for label in example.labels
            }
            assert labels == {0.0, 1.0}, language

    def test_noise_only_spans_are_negative(self) -> None:
        traces = generate_sample_traces(9)
        span_examples, _ = extract_from_traces(traces)
        by_task = {trace.task_id: trace for trace in traces}
        noise_counts = {language: 0 for language in LANGUAGES}
        for example in span_examples:
            trace = by_task[example.task_id]
            files, symbols = parse_git_diff_targets(trace.git_diff)
            for span, label in zip(example.spans, example.labels, strict=True):
                text = span.text.lower()
                target = any(path.lower() in text for path in files) or any(
                    re.search(rf"\b{re.escape(symbol)}\b", span.text) for symbol in symbols
                )
                if span.protected or target:
                    continue
                noise_counts[trace.language] += 1
                assert label == 0.0, (trace.task_id, span.text[:80])
        assert all(count > 0 for count in noise_counts.values()), noise_counts

    def test_every_task_has_a_negative_test_log_span(self) -> None:
        for trace in generate_sample_traces(9):
            spans = chunk_test_log(trace.tool_outputs[0].text, id_prefix="t")
            files, symbols = parse_git_diff_targets(trace.git_diff)
            negatives = []
            for span in spans:
                text = span.text.lower()
                target = any(path.lower() in text for path in files) or any(
                    re.search(rf"\b{re.escape(symbol)}\b", span.text) for symbol in symbols
                )
                if not span.protected and not target:
                    negatives.append(span)
            assert negatives, trace.task_id

    def test_positive_spans_do_not_include_unrelated_files(self) -> None:
        unrelated = {
            "python": (
                "tests/test_misc.py",
                "tests/test_utils.py",
                "src/metrics.py",
                "src/banner.py",
            ),
            "typescript": (
                "src/theme.ts",
                "src/metrics.ts",
                "src/alpha.test.ts",
                "src/beta.test.ts",
                "src/gamma.test.ts",
                "src/delta.test.ts",
                "src/epsilon.test.ts",
            ),
            "rust": ("src/metrics.rs", "src/banner.rs"),
        }
        traces = generate_sample_traces(9)
        by_task = {trace.task_id: trace for trace in traces}
        span_examples, _ = extract_from_traces(traces)
        for example in span_examples:
            trace = by_task[example.task_id]
            for span, label in zip(example.spans, example.labels, strict=True):
                if label != 1.0:
                    continue
                for marker in unrelated[trace.language]:
                    assert marker not in span.text, (trace.task_id, marker, span.text[:160])

    def test_guard_four_shapes_have_expected_labels(self) -> None:
        traces = generate_sample_traces(9)
        _, guard_examples = extract_from_traces(traces)
        by_task: dict[str, list[tuple[float, float]]] = {}
        for example in guard_examples:
            by_task.setdefault(example.task_id, []).append(
                (example.repeat_failure_label, example.scope_drift_label)
            )
        for trace in traces:
            assert by_task[trace.task_id] == [
                (0.0, 0.0),
                (1.0, 0.0),
                (0.0, 1.0),
                (0.0, 0.0),
            ], trace.task_id

    def test_each_language_yields_repeat_failure_and_scope_drift(self) -> None:
        traces = generate_sample_traces(9)
        languages = {trace.task_id: trace.language for trace in traces}
        _, guard_examples = extract_from_traces(traces)
        for language in LANGUAGES:
            examples = [
                example for example in guard_examples if languages[example.task_id] == language
            ]
            assert any(example.repeat_failure_label == 1.0 for example in examples), language
            assert any(example.scope_drift_label == 1.0 for example in examples), language

    def test_first_failure_repeat_and_retest_actions_differ(self) -> None:
        for trace in generate_sample_traces(9):
            actions = trace.actions
            assert actions[0].succeeded is False
            assert actions[1].action == actions[0].action
            assert actions[2].target_files[0] not in actions[2].allowed_scope
            assert actions[3].succeeded is True
            assert actions[3].action != actions[0].action

    @pytest.mark.parametrize("group_key", ["task_id", "repo"])
    def test_split_by_group_keeps_both_splits_and_trains(
        self, tmp_path: Path, group_key: str
    ) -> None:
        traces = generate_sample_traces(9)
        span_all, guard_all = extract_from_traces(traces)
        span_train, span_val = split_by_group(
            span_all, group_key=group_key, val_ratio=0.25, seed=42
        )
        guard_train, guard_val = split_by_group(
            guard_all, group_key=group_key, val_ratio=0.25, seed=42
        )
        assert span_train and span_val and guard_train and guard_val

        cfg = load_train_config(REPO_ROOT / "configs" / "train_default.yaml")
        cfg = cfg.model_copy(
            update={"training": cfg.training.model_copy(update={"epochs": 1, "backend": "torch"})}
        )
        result = train_model(
            cfg,
            span_train=span_train,
            span_val=span_val,
            guard_train=guard_train,
            guard_val=guard_val,
            output_dir=tmp_path / f"run_{group_key}",
        )
        assert Path(result.weights_path).is_file(), result.weights_path


class TestDataPackageExports:
    def test_only_functions_are_exported_from_commandkev_data(self) -> None:
        import commandkev.data as data

        assert {"generate_sample_traces", "traces_to_json", "traces_to_jsonl"} <= set(data.__all__)
        assert not {"DEFAULT_NUM_TASKS", "DEFAULT_SEED", "LANGUAGES"} & set(data.__all__)


class TestSampleTracesCli:
    def test_stdout_is_pure_jsonl(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert cli_main(["sample-traces"]) == 0
        out = capsys.readouterr().out
        records = [AgentTraceRecord.model_validate(json.loads(line)) for line in out.splitlines()]
        assert len(records) == 9
        assert {record.language for record in records} == set(LANGUAGES)

    def test_stdout_jsonl_with_result_json(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        result_path = tmp_path / "result.json"
        assert (
            cli_main(["sample-traces", "--result-json", str(result_path), "--num-tasks", "2"]) == 0
        )
        out = capsys.readouterr().out
        records = [AgentTraceRecord.model_validate(json.loads(line)) for line in out.splitlines()]
        assert len(records) == 2
        summary = json.loads(result_path.read_text(encoding="utf-8"))
        assert summary["command"] == "sample-traces"
        assert summary["records"] == 2
        assert summary["out"] is None

    def test_out_writes_file_and_summary(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        target = tmp_path / "nested" / "sample_traces.jsonl"
        result_path = tmp_path / "result.json"
        rc = cli_main(
            [
                "sample-traces",
                "--out",
                str(target),
                "--num-tasks",
                "3",
                "--seed",
                "7",
                "--result-json",
                str(result_path),
            ]
        )
        assert rc == 0
        summary = json.loads(capsys.readouterr().out)
        assert summary["records"] == 3
        assert summary["out"] == str(target)
        assert summary["languages"] == list(LANGUAGES)
        assert json.loads(result_path.read_text(encoding="utf-8")) == summary
        lines = target.read_text(encoding="utf-8").splitlines()
        assert len([line for line in lines if line.strip()]) == 3

    def test_out_without_result_json_prints_summary(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        target = tmp_path / "sample_traces.jsonl"
        assert cli_main(["sample-traces", "--out", str(target), "--num-tasks", "2"]) == 0
        summary = json.loads(capsys.readouterr().out)
        assert summary["records"] == 2
        assert summary["out"] == str(target)
        assert len(target.read_text(encoding="utf-8").splitlines()) == 2

    def test_json_format_is_a_pretty_array(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert cli_main(["sample-traces", "--format", "json", "--num-tasks", "3"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert isinstance(payload, list) and len(payload) == 3
        assert {item["language"] for item in payload} == set(LANGUAGES)
        assert traces_to_json(generate_sample_traces(1, seed=42)).startswith("[")

    def test_out_with_json_and_result_json(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        target = tmp_path / "sample.json"
        result_path = tmp_path / "result.json"
        rc = cli_main(
            [
                "sample-traces",
                "--out",
                str(target),
                "--format",
                "json",
                "--json",
                "--num-tasks",
                "2",
                "--result-json",
                str(result_path),
            ]
        )
        assert rc == 0
        summary = json.loads(capsys.readouterr().out)
        payload = json.loads(target.read_text(encoding="utf-8"))
        assert isinstance(payload, list) and len(payload) == 2
        assert payload[0]["source"] == "sample"
        assert summary["format"] == "json"
        assert json.loads(result_path.read_text(encoding="utf-8")) == summary

    def test_json_without_out_exits_two_without_stdout(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert cli_main(["sample-traces", "--json"]) == 2
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err
        assert "--out" in captured.err

    @pytest.mark.parametrize("num_tasks", ["0", "101"])
    def test_out_of_range_num_tasks_exits_two_without_stdout(
        self, num_tasks: str, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert cli_main(["sample-traces", "--num-tasks", num_tasks]) == 2
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "--num-tasks" in captured.err

    def test_argument_error_still_writes_result_json(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        result_path = tmp_path / "error.json"
        assert (
            cli_main(
                [
                    "sample-traces",
                    "--num-tasks",
                    "101",
                    "--result-json",
                    str(result_path),
                ]
            )
            == 2
        )
        captured = capsys.readouterr()
        assert captured.out == ""
        summary = json.loads(result_path.read_text(encoding="utf-8"))
        assert summary["command"] == "sample-traces"
        assert "error" in summary

    def test_cli_output_can_be_extracted(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        target = tmp_path / "sample_traces.jsonl"
        assert cli_main(["sample-traces", "--out", str(target)]) == 0
        capsys.readouterr()
        out_dir = tmp_path / "data"
        assert cli_main(["extract", "--traces", str(target), "--out-dir", str(out_dir)]) == 0
        summary = json.loads(capsys.readouterr().out)
        assert summary["traces"] == 9
        assert summary["span_train"] > 0 and summary["span_val"] > 0
        assert summary["guard_train"] > 0 and summary["guard_val"] > 0

    @pytest.mark.parametrize(
        "command",
        [
            f"{shlex.quote(sys.executable)} -m commandkev.cli sample-traces",
            f"{shlex.quote(sys.executable)} "
            f"{shlex.quote(str(REPO_ROOT / 'examples' / 'sample_traces.py'))}",
        ],
    )
    def test_closed_pipe_does_not_print_a_traceback(self, command: str) -> None:
        result = subprocess.run(
            ["sh", "-c", f"{command} | head -n 1"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert "Traceback" not in result.stderr, result.stderr
        assert "BrokenPipeError" not in result.stderr, result.stderr
        assert len(result.stdout.splitlines()) == 1
