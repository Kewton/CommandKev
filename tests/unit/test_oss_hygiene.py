"""Unit tests for benchmark contamination guards and OSS public-release hygiene."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from commandkev.cli import main as cli_main
from commandkev.data import (
    DataContaminationError,
    assert_no_excluded_tasks,
    extract_from_traces,
    generate_synthetic_traces,
    load_exclude_task_ids,
    split_by_group,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
_LOCAL_ABS_PATH_RE = re.compile(r"(?:/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/)")


class TestBenchmarkContaminationGuard:
    def test_load_exclude_task_ids_supports_text_and_json(self, tmp_path: Path) -> None:
        txt_file = tmp_path / "exclude.txt"
        txt_file.write_text("# benchmark tasks\ntask-0001\n\ntask-0002\n", encoding="utf-8")
        assert load_exclude_task_ids(txt_file) == {"task-0001", "task-0002"}

        json_list = tmp_path / "exclude.json"
        json_list.write_text(json.dumps(["task-0003", "task-0004"]), encoding="utf-8")
        assert load_exclude_task_ids(json_list) == {"task-0003", "task-0004"}

        json_obj = tmp_path / "exclude_obj.json"
        json_obj.write_text(json.dumps({"task_ids": ["task-0005"]}), encoding="utf-8")
        assert load_exclude_task_ids(json_obj) == {"task-0005"}

    def test_extract_and_split_exclude_benchmark_tasks_and_audit_catches_leak(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        traces = generate_synthetic_traces(num_tasks=10, seed=42)
        excluded = {"task-0000", "task-0001"}

        sp_all, g_all = extract_from_traces(traces, exclude_task_ids=excluded)
        assert all(ex.task_id not in excluded for ex in sp_all)
        assert all(ex.task_id not in excluded for ex in g_all)
        assert len(sp_all) == 8

        # Audit raises explicitly if contaminated examples are passed directly
        sp_raw, _ = extract_from_traces(traces)
        with pytest.raises(DataContaminationError, match="Benchmark contamination detected"):
            assert_no_excluded_tasks(sp_raw, excluded, split_name="train")

        # split_by_group also enforces exclusion
        tr, val = split_by_group(sp_raw, exclude_task_ids=excluded, val_ratio=0.25)
        assert all(ex.task_id not in excluded for ex in tr + val)

        # CLI --exclude-tasks-file integration
        ex_file = tmp_path / "swebench_holdout.txt"
        ex_file.write_text("task-0000\ntask-0001\n", encoding="utf-8")
        out_dir = tmp_path / "out"
        rc = cli_main(
            [
                "extract",
                "--synthetic",
                "10",
                "--out-dir",
                str(out_dir),
                "--exclude-tasks-file",
                str(ex_file),
            ]
        )
        assert rc == 0
        summary = json.loads(capsys.readouterr().out)
        assert summary["excluded_traces"] == 2
        assert summary["span_train"] + summary["span_val"] == 8


class TestOssReleaseHygiene:
    def test_license_notice_and_gitignore_present(self) -> None:
        assert "Apache License" in (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
        assert "Apache License, Version 2.0" in (REPO_ROOT / "NOTICE").read_text(encoding="utf-8")
        gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
        for pattern in ("*.npz", "*.safetensors", "*.jsonl", "logs/", ".cache/"):
            assert pattern in gitignore

        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        assert "Independent Clean-Room Implementation Disclaimer" in readme

    def test_no_local_absolute_paths_in_tracked_source_and_docs(self) -> None:
        scan_dirs = [
            REPO_ROOT / "src",
            REPO_ROOT / "tests",
            REPO_ROOT / "configs",
            REPO_ROOT / "docs",
            REPO_ROOT / "examples",
        ]
        scan_files = [
            REPO_ROOT / "README.md",
            REPO_ROOT / "NOTICE",
            REPO_ROOT / "pyproject.toml",
        ]
        for directory in scan_dirs:
            if directory.is_dir():
                for path in directory.rglob("*"):
                    if path.is_file() and path.suffix in {
                        ".py",
                        ".js",
                        ".yaml",
                        ".yml",
                        ".md",
                        ".toml",
                        ".json",
                    }:
                        scan_files.append(path)

        offenders: list[str] = []
        for path in scan_files:
            if path.name == "test_oss_hygiene.py":
                continue
            content = path.read_text(encoding="utf-8", errors="ignore")
            if _LOCAL_ABS_PATH_RE.search(content):
                offenders.append(str(path.relative_to(REPO_ROOT)))
        assert offenders == [], f"Local absolute paths found in tracked files: {offenders}"
