"""Unit tests for the GUI subprocess JobManager using a fake `kev` CLI module."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

from commandkev.gui.jobs import JobManager, JobStep

FAKE_CLI = """
import json, os, sys, time
args = sys.argv[1:]
result = None
if "--result-json" in args:
    i = args.index("--result-json")
    result = args[i + 1]
    args = args[:i] + args[i + 2:]
cmd = args[0]
print("fake-stdout", cmd, flush=True)
print("fake-stderr", cmd, file=sys.stderr, flush=True)
if cmd == "ok":
    if result:
        with open(result, "w") as fh:
            json.dump({"command": cmd, "args": args[1:]}, fh)
    sys.exit(0)
if cmd == "fail":
    sys.exit(3)
if cmd == "sleep":
    with open(args[1], "w") as fh:
        fh.write(str(os.getpid()))
    time.sleep(60)
sys.exit(0)
"""


@pytest.fixture
def manager(tmp_path: Path):
    mod_dir = tmp_path / "mods"
    mod_dir.mkdir()
    (mod_dir / "fake_kev.py").write_text(FAKE_CLI, encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(mod_dir)
    mgr = JobManager(
        tmp_path / "jobs",
        python_executable=sys.executable,
        env=env,
        cli_module="fake_kev",
        cancel_grace_seconds=1.0,
    )
    yield mgr
    mgr.shutdown()


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def test_chain_success_collects_results_and_logs(manager: JobManager) -> None:
    seen: list[dict] = []
    finished: list[str] = []
    job = manager.submit(
        kind="test",
        title="chain",
        steps=[
            JobStep("a", ["ok", "x"], on_success=seen.append),
            JobStep("b", ["ok", "y"], on_success=seen.append),
        ],
        on_finish=lambda j: finished.append(j.state),
    )
    info = manager.wait(job.id, timeout=30)
    assert info["state"] == "succeeded"
    assert [s["state"] for s in info["steps"]] == ["succeeded", "succeeded"]
    assert seen == [{"command": "ok", "args": ["x"]}, {"command": "ok", "args": ["y"]}]
    assert finished == ["succeeded"]
    assert manager.read_step_result(job.id, 1) == {"command": "ok", "args": ["y"]}
    stdout = manager.read_log(job.id, "stdout")
    stderr = manager.read_log(job.id, "stderr")
    assert "fake-stdout ok" in stdout and "fake-stderr" not in stdout
    assert "fake-stderr ok" in stderr
    status = json.loads((manager.job_dir(job.id) / "status.json").read_text())
    assert status["state"] == "succeeded"


def test_failure_stops_chain(manager: JobManager) -> None:
    job = manager.submit(
        kind="test",
        title="fail",
        steps=[JobStep("a", ["fail"]), JobStep("b", ["ok"])],
    )
    info = manager.wait(job.id, timeout=30)
    assert info["state"] == "failed"
    assert info["exit_code"] == 3
    assert [s["state"] for s in info["steps"]] == ["failed", "skipped"]


def test_hook_error_fails_job(manager: JobManager) -> None:
    def _boom(_result: dict) -> None:
        raise RuntimeError("boom")

    job = manager.submit(kind="test", title="hook", steps=[JobStep("a", ["ok"], on_success=_boom)])
    info = manager.wait(job.id, timeout=30)
    assert info["state"] == "failed" and "boom" in info["error"]


def test_cancel_running_kills_process_group(manager: JobManager, tmp_path: Path) -> None:
    pid_file = tmp_path / "pid.txt"
    job = manager.submit(kind="test", title="sleep", steps=[JobStep("s", ["sleep", str(pid_file)])])
    deadline = time.monotonic() + 20
    while not pid_file.exists() or not pid_file.read_text():
        assert time.monotonic() < deadline, "fake process did not start"
        time.sleep(0.05)
    pid = int(pid_file.read_text())
    assert manager.cancel(job.id) is True
    info = manager.wait(job.id, timeout=15)
    assert info["state"] == "cancelled"
    deadline = time.monotonic() + 5
    while _pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _pid_alive(pid)
    assert manager.cancel(job.id) is False


def test_exclusive_jobs_are_serialized_and_queued_cancel(
    manager: JobManager, tmp_path: Path
) -> None:
    pid_file = tmp_path / "pid1.txt"
    first = manager.submit(kind="t", title="1", steps=[JobStep("s", ["sleep", str(pid_file)])])
    second = manager.submit(kind="t", title="2", steps=[JobStep("a", ["ok"])])
    deadline = time.monotonic() + 20
    while not pid_file.exists():
        assert time.monotonic() < deadline
        time.sleep(0.05)
    assert manager.get_job(second.id)["state"] == "queued"
    assert manager.has_active_exclusive()
    assert manager.cancel(second.id) is True
    assert manager.get_job(second.id)["state"] == "cancelled"
    manager.cancel(first.id)
    assert manager.wait(first.id, timeout=15)["state"] == "cancelled"


def test_non_exclusive_runs_concurrently(manager: JobManager, tmp_path: Path) -> None:
    pid_file = tmp_path / "pid2.txt"
    blocker = manager.submit(kind="t", title="b", steps=[JobStep("s", ["sleep", str(pid_file)])])
    quick = manager.submit(kind="t", title="q", steps=[JobStep("a", ["ok"])], exclusive=False)
    assert manager.wait(quick.id, timeout=30)["state"] == "succeeded"
    manager.cancel(blocker.id)
    manager.wait(blocker.id, timeout=15)


def test_restart_marks_active_jobs_interrupted(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    (jobs_dir / "old").mkdir(parents=True)
    (jobs_dir / "old" / "status.json").write_text(
        json.dumps({"id": "old", "state": "running", "created_at": "2026-01-01T00:00:00"}),
        encoding="utf-8",
    )
    mgr = JobManager(jobs_dir)
    try:
        info = mgr.get_job("old")
        assert info is not None
        assert info["state"] == "failed" and "interrupted" in info["error"]
        assert json.loads((jobs_dir / "old" / "status.json").read_text())["state"] == "failed"
    finally:
        mgr.shutdown()


def test_shutdown_cancels_running_jobs(tmp_path: Path) -> None:
    mod_dir = tmp_path / "mods"
    mod_dir.mkdir()
    (mod_dir / "fake_kev.py").write_text(FAKE_CLI, encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(mod_dir))
    mgr = JobManager(tmp_path / "jobs", env=env, cli_module="fake_kev", cancel_grace_seconds=1.0)
    pid_file = tmp_path / "pid.txt"
    job = mgr.submit(kind="t", title="s", steps=[JobStep("s", ["sleep", str(pid_file)])])
    deadline = time.monotonic() + 20
    while not pid_file.exists() or not pid_file.read_text():
        assert time.monotonic() < deadline
        time.sleep(0.05)
    pid = int(pid_file.read_text())
    mgr.shutdown()
    assert mgr.get_job(job.id)["state"] == "cancelled"
    deadline = time.monotonic() + 5
    while _pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _pid_alive(pid)
    with pytest.raises(RuntimeError):
        mgr.submit(kind="t", title="x", steps=[JobStep("a", ["ok"])])
