"""Subprocess job runner for long-running `kev` CLI commands launched from the GUI.

Each job is a chain of one or more `kev <subcommand>` invocations executed sequentially in
a dedicated process group (so cancel / shutdown can terminate the whole tree). Results are
collected through `--result-json` files, never by parsing stdout.

GPU-heavy jobs (`exclusive=True`) are serialized through a single worker so that at most one
training / calibration / evaluation runs at a time.
"""

from __future__ import annotations

import contextlib
import logging
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .registry import atomic_write_json, read_json, utc_now_iso

_logger = logging.getLogger(__name__)

TERMINAL_STATES = frozenset({"succeeded", "failed", "cancelled"})
ACTIVE_STATES = frozenset({"queued", "running"})

StepCallback = Callable[[dict[str, Any]], None]
JobCallback = Callable[["Job"], None]


@dataclass
class JobStep:
    """One `kev` invocation inside a job chain."""

    name: str
    argv: list[str]
    on_success: StepCallback | None = None


@dataclass
class Job:
    id: str
    kind: str
    title: str
    steps: list[JobStep]
    exclusive: bool = True
    target: dict[str, Any] = field(default_factory=dict)
    on_finish: JobCallback | None = None
    state: str = "queued"
    created_at: str = field(default_factory=utc_now_iso)
    started_at: str | None = None
    finished_at: str | None = None
    current_step: int | None = None
    exit_code: int | None = None
    error: str | None = None
    step_states: list[dict[str, Any]] = field(default_factory=list)
    cancel_requested: bool = False
    process: subprocess.Popen[bytes] | None = field(default=None, repr=False)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "exclusive": self.exclusive,
            "target": self.target,
            "state": self.state,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "current_step": self.current_step,
            "exit_code": self.exit_code,
            "error": self.error,
            "steps": [
                {"name": s.name, "argv": list(s.argv), **st}
                for s, st in zip(self.steps, self.step_states, strict=False)
            ],
        }


class JobManager:
    """Thread-safe manager that runs `kev` CLI chains as subprocess jobs."""

    def __init__(
        self,
        jobs_dir: str | Path,
        *,
        python_executable: str | None = None,
        cwd: str | Path | None = None,
        env: dict[str, str] | None = None,
        cancel_grace_seconds: float = 5.0,
        cli_module: str = "commandkev.cli",
    ) -> None:
        self.jobs_dir = Path(jobs_dir)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.python = python_executable or sys.executable
        self.cwd = str(cwd) if cwd is not None else None
        self.env = env
        self.cancel_grace_seconds = cancel_grace_seconds
        self.cli_module = cli_module

        self._lock = threading.RLock()
        self._jobs: dict[str, Job] = {}
        self._historic: dict[str, dict[str, Any]] = {}
        self._exclusive_queue: queue.Queue[str | None] = queue.Queue()
        self._closed = False
        self._recover_interrupted()
        self._worker = threading.Thread(
            target=self._exclusive_loop, name="commandkev-gui-jobs", daemon=True
        )
        self._worker.start()

    # ------------------------------------------------------------------ persistence

    def job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def _persist(self, job: Job) -> None:
        atomic_write_json(self.job_dir(job.id) / "status.json", job.as_dict())

    def _recover_interrupted(self) -> None:
        """Mark jobs left `queued`/`running` by a previous server process as interrupted."""
        for status_path in sorted(self.jobs_dir.glob("*/status.json")):
            data = read_json(status_path)
            if not isinstance(data, dict) or "id" not in data:
                continue
            if data.get("state") in ACTIVE_STATES:
                data["state"] = "failed"
                data["error"] = "interrupted (server restarted)"
                data["finished_at"] = data.get("finished_at") or utc_now_iso()
                atomic_write_json(status_path, data)
            self._historic[str(data["id"])] = data

    # ------------------------------------------------------------------ public API

    def submit(
        self,
        *,
        kind: str,
        title: str,
        steps: Sequence[JobStep],
        exclusive: bool = True,
        target: dict[str, Any] | None = None,
        on_finish: JobCallback | None = None,
    ) -> Job:
        if not steps:
            raise ValueError("A job needs at least one step")
        with self._lock:
            if self._closed:
                raise RuntimeError("JobManager is shut down")
            job_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
            job = Job(
                id=job_id,
                kind=kind,
                title=title,
                steps=list(steps),
                exclusive=exclusive,
                target=dict(target or {}),
                on_finish=on_finish,
                step_states=[{"state": "pending", "exit_code": None} for _ in steps],
            )
            self.job_dir(job_id).mkdir(parents=True, exist_ok=False)
            self._jobs[job_id] = job
            self._persist(job)
        if exclusive:
            self._exclusive_queue.put(job_id)
        else:
            threading.Thread(
                target=self._run_job, args=(job_id,), name=f"job-{job_id}", daemon=True
            ).start()
        return job

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            live = {jid: j.as_dict() for jid, j in self._jobs.items()}
        merged = {**self._historic, **live}
        return sorted(merged.values(), key=lambda d: d.get("created_at") or "", reverse=True)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                return job.as_dict()
        return self._historic.get(job_id)

    def has_active_exclusive(self) -> bool:
        with self._lock:
            return any(j.exclusive and j.state in ACTIVE_STATES for j in self._jobs.values())

    def read_log(self, job_id: str, stream: str = "stdout", tail_bytes: int = 65536) -> str:
        if stream not in ("stdout", "stderr"):
            raise ValueError("stream must be 'stdout' or 'stderr'")
        if self.get_job(job_id) is None:
            raise KeyError(job_id)
        path = self.job_dir(job_id) / f"{stream}.log"
        if not path.is_file():
            return ""
        size = path.stat().st_size
        with path.open("rb") as fh:
            if size > tail_bytes:
                fh.seek(size - tail_bytes)
            return fh.read().decode("utf-8", errors="replace")

    def read_step_result(self, job_id: str, step_index: int) -> Any:
        return read_json(self.job_dir(job_id) / f"result_{step_index}.json")

    def cancel(self, job_id: str) -> bool:
        """Request cancellation; returns False if the job is unknown or already finished."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.state in TERMINAL_STATES:
                return False
            job.cancel_requested = True
            if job.state == "queued":
                self._finish(job, "cancelled", error="cancelled before start")
                return True
            proc = job.process
        if proc is not None:
            self._terminate_process(proc)
        return True

    def wait(self, job_id: str, timeout: float = 60.0) -> dict[str, Any]:
        """Block until the job reaches a terminal state (test / CLI helper)."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            info = self.get_job(job_id)
            if info is not None and info["state"] in TERMINAL_STATES:
                return info
            time.sleep(0.05)
        raise TimeoutError(f"Job {job_id} did not finish within {timeout}s")

    def shutdown(self) -> None:
        """Cancel queued/running jobs and terminate their process groups."""
        with self._lock:
            self._closed = True
            active = [j.id for j in self._jobs.values() if j.state in ACTIVE_STATES]
        for job_id in active:
            self.cancel(job_id)
        self._exclusive_queue.put(None)
        self._worker.join(timeout=self.cancel_grace_seconds + 2.0)

    # ------------------------------------------------------------------ execution

    def _exclusive_loop(self) -> None:
        while True:
            job_id = self._exclusive_queue.get()
            if job_id is None:
                return
            self._run_job(job_id)

    def _run_job(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.state != "queued":
                return
            job.state = "running"
            job.started_at = utc_now_iso()
            self._persist(job)

        job_dir = self.job_dir(job_id)
        for idx, step in enumerate(job.steps):
            with self._lock:
                if job.cancel_requested:
                    self._finish(job, "cancelled", error="cancelled")
                    return
                job.current_step = idx
                job.step_states[idx]["state"] = "running"
                self._persist(job)

            result_path = job_dir / f"result_{idx}.json"
            argv = [
                self.python,
                "-m",
                self.cli_module,
                *step.argv,
                "--result-json",
                str(result_path),
            ]
            exit_code = self._run_process(job, argv, job_dir)

            with self._lock:
                job.step_states[idx]["exit_code"] = exit_code
                if job.cancel_requested:
                    job.step_states[idx]["state"] = "cancelled"
                    self._finish(job, "cancelled", error="cancelled", exit_code=exit_code)
                    return
                if exit_code != 0:
                    job.step_states[idx]["state"] = "failed"
                    self._finish(
                        job,
                        "failed",
                        error=f"step '{step.name}' exited with code {exit_code}",
                        exit_code=exit_code,
                    )
                    return
                job.step_states[idx]["state"] = "succeeded"
                self._persist(job)

            if step.on_success is not None:
                try:
                    step.on_success(read_json(result_path, default={}) or {})
                except Exception as exc:  # noqa: BLE001 - surface hook errors as job failure
                    _logger.exception("Job %s step %s hook failed", job_id, step.name)
                    with self._lock:
                        self._finish(job, "failed", error=f"post-step hook failed: {exc}")
                    return

        with self._lock:
            self._finish(job, "succeeded", exit_code=0)

    def _run_process(self, job: Job, argv: list[str], job_dir: Path) -> int:
        env = dict(os.environ if self.env is None else self.env)
        env.setdefault("PYTHONUNBUFFERED", "1")
        with (
            (job_dir / "stdout.log").open("ab") as out,
            (job_dir / "stderr.log").open("ab") as err,
        ):
            out.write(f"$ {' '.join(argv)}\n".encode())
            out.flush()
            try:
                proc = subprocess.Popen(  # noqa: S603 - argv is built internally, never via shell
                    argv,
                    stdout=out,
                    stderr=err,
                    stdin=subprocess.DEVNULL,
                    cwd=self.cwd,
                    env=env,
                    start_new_session=True,
                )
            except OSError as exc:
                err.write(f"failed to start process: {exc}\n".encode())
                return 127
            with self._lock:
                job.process = proc
                cancel_now = job.cancel_requested
            if cancel_now:
                self._terminate_process(proc)
            code = proc.wait()
            with self._lock:
                job.process = None
            return code

    def _terminate_process(self, proc: subprocess.Popen[bytes]) -> None:
        """SIGTERM the process group, escalating to SIGKILL after the grace period."""
        if proc.poll() is not None:
            return

        def _signal(sig: int) -> None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                if hasattr(os, "killpg"):
                    os.killpg(os.getpgid(proc.pid), sig)
                elif sig == getattr(signal, "SIGKILL", None):
                    proc.kill()
                else:
                    proc.terminate()

        _signal(signal.SIGTERM)
        try:
            proc.wait(timeout=self.cancel_grace_seconds)
        except subprocess.TimeoutExpired:
            _signal(getattr(signal, "SIGKILL", signal.SIGTERM))

    def _finish(
        self, job: Job, state: str, *, error: str | None = None, exit_code: int | None = None
    ) -> None:
        job.state = state
        job.error = error
        job.exit_code = exit_code
        job.finished_at = utc_now_iso()
        for st in job.step_states:
            if st["state"] in ("pending", "running"):
                st["state"] = "cancelled" if state == "cancelled" else "skipped"
        self._persist(job)
        if job.on_finish is not None:
            try:
                job.on_finish(job)
            except Exception:  # noqa: BLE001
                _logger.exception("Job %s on_finish hook failed", job.id)
