"""Unit tests for Step 3: non-destructive ephemeral git replay & cleanup guarantee."""

from __future__ import annotations

import subprocess
from pathlib import Path

from commandkev.data.git_replay import RepoReplaySpec, replay_repository
from commandkev.data.sanitizer import assert_no_local_paths


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True,
    )
    return proc.stdout


def _init_sample_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    _git(repo_dir, "init")
    _git(repo_dir, "config", "user.email", "test@example.com")
    _git(repo_dir, "config", "user.name", "Test User")

    (repo_dir / "src").mkdir()
    (repo_dir / "src" / "utils").mkdir()
    (repo_dir / "tests").mkdir()

    (repo_dir / "src" / "utils" / "noise.ts").write_text(
        "export function helperNoise(x: number): number {\n  return x + 1;\n}\n",
        encoding="utf-8",
    )
    (repo_dir / "src" / "calc.ts").write_text(
        "export function divideSafe(a: number, b: number): number {\n  return a / b;\n}\n",
        encoding="utf-8",
    )
    (repo_dir / "tests" / "calc.test.ts").write_text(
        "import { divideSafe } from '../src/calc';\n"
        "test('divideSafe', () => { expect(divideSafe(4, 2)).toBe(2); });\n",
        encoding="utf-8",
    )
    _git(repo_dir, "add", ".")
    _git(repo_dir, "commit", "-m", "initial commit")

    # Bugfix commit touching prod + test
    (repo_dir / "src" / "calc.ts").write_text(
        "export function divideSafe(a: number, b: number): number {\n"
        "  if (b === 0) {\n"
        "    return 0;\n"
        "  }\n"
        "  return a / b;\n"
        "}\n",
        encoding="utf-8",
    )
    (repo_dir / "tests" / "calc.test.ts").write_text(
        "import { divideSafe } from '../src/calc';\n"
        "test('divideSafe zero', () => {\n"
        "  expect(divideSafe(4, 0)).toBe(0);\n"
        "  expect(divideSafe(4, 2)).toBe(2);\n"
        "});\n",
        encoding="utf-8",
    )
    _git(repo_dir, "add", ".")
    _git(repo_dir, "commit", "-m", "fix: guard division by zero in divideSafe")

    # Add an uncommitted local dirty file in the source repo to verify non-destruction!
    (repo_dir / "UNTRACKED_SENTINEL.txt").write_text("do not touch\n", encoding="utf-8")


class TestGitReplayNonDestructive:
    def test_ephemeral_replay_preserves_source_repo_and_cleans_tmp(self, tmp_path: Path) -> None:
        src_repo = tmp_path / "demo_ts_repo"
        tmp_sandbox = tmp_path / "replay_tmp"
        tmp_sandbox.mkdir()
        _init_sample_repo(src_repo)

        status_before = _git(src_repo, "status", "--porcelain")
        head_before = _git(src_repo, "rev-parse", "HEAD")

        res = replay_repository(
            RepoReplaySpec(
                repo_path=src_repo,
                repo_name="demo/ts-repo",
                language="typescript",
                target_sessions=2,
                enable_real_exec=False,
            ),
            tmp_base=tmp_sandbox,
        )

        # 1. Source repo MUST be 100% untouched byte-for-byte
        assert _git(src_repo, "status", "--porcelain") == status_before
        assert _git(src_repo, "rev-parse", "HEAD") == head_before
        assert (src_repo / "UNTRACKED_SENTINEL.txt").read_text(encoding="utf-8") == "do not touch\n"

        # 2. Ephemeral `/tmp/kev_replay_*` directory MUST be completely removed
        leftovers = list(tmp_sandbox.glob("kev_replay_*"))
        assert leftovers == []

        # 3. Extracted multi-turn examples have Quiet Positives, Hard Negatives, Guard retest-after-edit, zero path leaks
        assert res.stats.sessions_extracted >= 1
        assert res.stats.quiet_positives >= 1
        assert res.stats.hard_negatives >= 1
        assert res.stats.guard_retest_after_edit_negatives >= 1
        assert any(g.repeat_failure_label == 1.0 for g in res.guard_examples)
        assert any(g.scope_drift_label == 1.0 for g in res.guard_examples)
        assert any(
            g.repeat_failure_label == 0.0 and g.metadata.get("retest_after_edit")
            for g in res.guard_examples
        )

        all_texts = [
            *(s.intent for s in res.span_examples),
            *(item.text for s in res.span_examples for item in s.spans),
            *(g.proposed_action for g in res.guard_examples),
            *(g.failed_history for g in res.guard_examples),
        ]
        assert_no_local_paths(all_texts)
