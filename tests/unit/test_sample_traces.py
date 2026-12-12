"""Startup `AgentTraceRecord` samples: determinism, multilingual coverage and training."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from commandkev.cli import main as cli_main
from commandkev.config import load_train_config
from commandkev.data import (
    LANGUAGES,
    extract_from_traces,
    generate_sample_traces,
    generate_synthetic_traces,
    split_by_group,
    traces_to_json,
    traces_to_jsonl,
)
from commandkev.schemas import AgentTraceRecord
from commandkev.train import train_model

REPO_ROOT = Path(__file__).resolve().parents[2]
_LOCAL_ABS_PATH_RE = re.compile(
    r"(?:/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/|[A-Za-z]:\\Users\\)"
)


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

    def test_existing_synthetic_generator_is_unchanged(self) -> None:
        traces = generate_synthetic_traces(num_tasks=4, seed=42)
        assert [trace.task_id for trace in traces] == [
            "task-0000",
            "task-0001",
            "task-0002",
            "task-0003",
        ]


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


class TestSampleTracesCli:
    def test_stdout_is_pure_jsonl(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert cli_main(["sample-traces"]) == 0
        out = capsys.readouterr().out
        records = [AgentTraceRecord.model_validate(json.loads(line)) for line in out.splitlines()]
        assert len(records) == 9
        assert {record.language for record in records} == set(LANGUAGES)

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

    def test_json_format_is_a_pretty_array(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert cli_main(["sample-traces", "--format", "json", "--num-tasks", "3"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert isinstance(payload, list) and len(payload) == 3
        assert {item["language"] for item in payload} == set(LANGUAGES)
        assert traces_to_json(generate_sample_traces(1, seed=42)).startswith("[")

    def test_json_without_out_exits_two(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert cli_main(["sample-traces", "--json"]) == 2
        captured = capsys.readouterr()
        assert captured.err
        assert "--out" in captured.err

    def test_num_tasks_zero_exits_two(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert cli_main(["sample-traces", "--num-tasks", "0"]) == 2
        assert "--num-tasks" in capsys.readouterr().err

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
