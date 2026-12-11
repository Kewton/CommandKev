"""Daemon lifecycle management for the CommandKev server.

Provides the ``kev up`` / ``kev down`` / ``kev status`` / ``kev logs`` handlers and the
argparse registration used by issue #41. Runtimes are tracked with a per-port state
file and log under :func:`commandkev.paths.default_state_dir`, so every operation is
isolated by ``COMMANDKEV_STATE_DIR``.

Every handler returns a :class:`~commandkev.cli_result.CliResult`; the human-readable
``text`` and the machine-readable ``summary`` carry the same information.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .cli_result import CliResult
from .deps import MissingDependencyError, require_dependency
from .integrations.hook_status import read_hook_status, summarize_hook_status
from .paths import default_state_dir, ensure_state_dir, normalize_probe_host

STATE_TEMPLATE = "server-{port}.json"
LOG_TEMPLATE = "server-{port}.log"
MAX_LOG_BYTES = 10 * 1024 * 1024
PROBE_TIMEOUT = 2.0
NO_SAVINGS_MESSAGE = "n/a (no score_spans calls yet)"

_LAUNCHED: dict[int, subprocess.Popen] = {}


# ---------------------------------------------------------------------------
# State files
# ---------------------------------------------------------------------------


def state_path(port: int) -> Path:
    """Return the per-port state file path (not created here)."""
    return default_state_dir() / STATE_TEMPLATE.format(port=port)


def log_path(port: int) -> Path:
    """Return the per-port log file path (not created here)."""
    return default_state_dir() / LOG_TEMPLATE.format(port=port)


def read_server_state(port: int) -> dict[str, Any] | None:
    """Read ``server-<port>.json``, returning ``None`` when missing or malformed."""
    try:
        raw = json.loads(state_path(port).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    pid = raw.get("pid")
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return None
    return raw


def _write_state(port: int, payload: dict[str, Any]) -> Path:
    directory = ensure_state_dir()
    path = directory / STATE_TEMPLATE.format(port=port)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with contextlib.suppress(OSError):
        os.chmod(tmp, 0o600)
    os.replace(tmp, path)
    return path


def _remove_state(port: int) -> None:
    with contextlib.suppress(OSError):
        state_path(port).unlink()


# ---------------------------------------------------------------------------
# HTTP probes
# ---------------------------------------------------------------------------


def _base_url(host: str, port: int) -> str:
    probe = normalize_probe_host(host)
    if ":" in probe:
        probe = f"[{probe}]"
    return f"http://{probe}:{port}"


def _http_get_json(url: str) -> dict[str, Any] | None:
    try:
        with urllib.request.urlopen(url, timeout=PROBE_TIMEOUT) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, TimeoutError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def probe_health(host: str, port: int) -> dict[str, Any] | None:
    """Return a plausible ``/v1/kev/health`` payload, or ``None`` when unreachable."""
    payload = _http_get_json(f"{_base_url(host, port)}/v1/kev/health")
    if payload is None:
        return None
    if payload.get("status") not in {"ok", "degraded"}:
        return None
    if not isinstance(payload.get("backend"), str):
        return None
    return payload


def probe_metrics(host: str, port: int) -> dict[str, Any] | None:
    """Return the ``/v1/kev/metrics`` payload, or ``None`` when unreachable."""
    return _http_get_json(f"{_base_url(host, port)}/v1/kev/metrics")


def _port_in_use(host: str, port: int) -> bool:
    try:
        with socket.create_connection((normalize_probe_host(host), port), timeout=1.0):
            return True
    except OSError:
        return False


# ---------------------------------------------------------------------------
# Process inspection
# ---------------------------------------------------------------------------


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        return _pid_alive_windows(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _pid_alive_windows(pid: int) -> bool:
    import ctypes

    process_query_limited_information = 0x1000
    still_active = 259
    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    handle = kernel32.OpenProcess(process_query_limited_information, False, pid)
    if not handle:
        return False
    try:
        exit_code = ctypes.c_ulong()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
            return False
        return exit_code.value == still_active
    finally:
        kernel32.CloseHandle(handle)


def _process_cmdline(pid: int) -> str | None:
    if os.name == "nt":
        return None
    result: subprocess.CompletedProcess[str] | None = None
    try:
        result = subprocess.run(
            ["ps", "-p", str(pid), "-o", "command="],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        result = None
    if result is not None and result.returncode == 0 and result.stdout.strip():
        return result.stdout.strip()
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return None
    return raw.replace(b"\x00", b" ").decode("utf-8", "replace").strip()


def _is_commandkev_process(pid: int) -> bool:
    """Return whether ``pid`` looks like a CommandKev process (guards against PID reuse)."""
    if os.name == "nt":
        return _pid_alive(pid)
    cmdline = _process_cmdline(pid)
    if not cmdline:
        return False
    try:
        tokens = shlex.split(cmdline)
    except ValueError:
        tokens = cmdline.split()
    for token in tokens:
        if "commandkev" in token or Path(token).name in {"kev", "kev_hook.py"}:
            return True
    return False


def _state_is_managed(state: dict[str, Any] | None) -> bool:
    if state is None:
        return False
    pid = state.get("pid")
    return isinstance(pid, int) and _pid_alive(pid) and _is_commandkev_process(pid)


def _terminate(pid: int, *, force: bool) -> None:
    name = "SIGKILL" if force else "SIGTERM"
    sig = getattr(signal, name, signal.SIGTERM)
    try:
        os.kill(pid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        return


def _reap(pid: int, proc: subprocess.Popen | None, timeout: float) -> None:
    if proc is not None:
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return
        return
    deadline = time.monotonic() + timeout
    while _pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.05)


def _stop_process(pid: int, timeout: float, *, force: bool) -> str:
    """Send SIGTERM (or SIGKILL with ``force``), escalating on timeout; return outcome."""
    proc = _LAUNCHED.get(pid)
    _terminate(pid, force=force)
    if force:
        _reap(pid, proc, 5.0)
        _LAUNCHED.pop(pid, None)
        return "killed"

    deadline = time.monotonic() + max(timeout, 0.0)
    while time.monotonic() < deadline:
        if proc is not None:
            if proc.poll() is not None:
                _LAUNCHED.pop(pid, None)
                return "terminated"
        elif not _pid_alive(pid):
            _LAUNCHED.pop(pid, None)
            return "terminated"
        time.sleep(0.05)

    _terminate(pid, force=True)
    _reap(pid, proc, 5.0)
    _LAUNCHED.pop(pid, None)
    return "killed"


# ---------------------------------------------------------------------------
# Child process
# ---------------------------------------------------------------------------


def _build_child_command(args: argparse.Namespace) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "commandkev.cli",
        "serve",
        "--host",
        str(args.host),
        "--port",
        str(int(args.port)),
    ]
    if getattr(args, "preset", None):
        command += ["--preset", str(args.preset)]
    elif getattr(args, "weights", None):
        command += ["--weights", str(args.weights)]
    if getattr(args, "config", None):
        command += ["--config", str(args.config)]
    if getattr(args, "cache_dir", None):
        command += ["--cache-dir", str(args.cache_dir)]
    if getattr(args, "backend", None):
        command += ["--backend", str(args.backend)]
    if getattr(args, "mode", None):
        command += ["--mode", str(args.mode)]
    return command


def _prepare_log(port: int) -> tuple[Path, int]:
    ensure_state_dir()
    path = log_path(port)
    with contextlib.suppress(OSError):
        if path.is_file() and path.stat().st_size >= MAX_LOG_BYTES:
            os.replace(path, path.with_name(f"{path.name}.1"))
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    return path, fd


def _spawn_server(args: argparse.Namespace) -> tuple[subprocess.Popen, Path]:
    path, fd = _prepare_log(int(args.port))
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["COMMANDKEV_STATE_DIR"] = str(default_state_dir())
    source_root = str(Path(__file__).resolve().parents[1])
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = source_root if not existing else os.pathsep.join([source_root, existing])
    options: dict[str, Any] = {}
    if os.name != "nt":
        options["start_new_session"] = True
    try:
        proc = subprocess.Popen(
            _build_child_command(args),
            stdin=subprocess.DEVNULL,
            stdout=fd,
            stderr=subprocess.STDOUT,
            env=env,
            close_fds=True,
            **options,
        )
    finally:
        os.close(fd)
    _LAUNCHED[proc.pid] = proc
    return proc, path


def _check_server_extra() -> str | None:
    """Return an install hint when fastapi/uvicorn are missing, else ``None``."""
    for module in ("fastapi", "uvicorn"):
        try:
            require_dependency(module, purpose="'kev up'", extra="server")
        except MissingDependencyError as exc:
            return str(exc)
    return None


def _wait_until_healthy(
    host: str,
    port: int,
    timeout: float,
    *,
    proc: subprocess.Popen | None,
    interval: float = 0.2,
    progress_every: float = 5.0,
) -> tuple[dict[str, Any] | None, bool]:
    """Poll health until timeout; return ``(payload, crashed)``.

    ``crashed`` is true when the child process exited before becoming healthy.
    The child is never terminated here.
    """
    deadline = time.monotonic() + max(timeout, 0.0)
    last_progress = time.monotonic()
    while True:
        if proc is not None and proc.poll() is not None:
            return None, True
        payload = probe_health(host, port)
        if payload is not None:
            return payload, False
        now = time.monotonic()
        if now >= deadline:
            return None, False
        if now - last_progress >= progress_every:
            print(
                f"CommandKev is loading on port {port}... (see `kev logs -f`)",
                flush=True,
            )
            last_progress = now
        time.sleep(min(interval, max(deadline - now, 0.01)))


def _tail(path: Path, lines: int) -> str:
    if lines <= 0:
        return ""
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        return "".join(deque(handle, maxlen=lines))


def _log_tail_lines(path: Path, lines: int) -> list[str]:
    text = _tail(path, lines)
    if not text:
        return []
    return text.splitlines()


# ---------------------------------------------------------------------------
# Result helpers
# ---------------------------------------------------------------------------


def _error(command: str, message: str, *, port: int) -> CliResult:
    return CliResult(
        summary={"command": command, "status": "error", "port": port, "error": message},
        exit_code=1,
        text=f"Error: {message}",
    )


def _as_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return int(value)


def _uptime_seconds(started_at: Any) -> float | None:
    if not isinstance(started_at, str) or not started_at:
        return None
    try:
        started = datetime.fromisoformat(started_at)
    except ValueError:
        return None
    if started.tzinfo is None:
        started = started.replace(tzinfo=UTC)
    return max(0.0, (datetime.now(UTC) - started).total_seconds())


def _mismatch_warnings(
    args: argparse.Namespace, state: dict[str, Any] | None, health: dict[str, Any] | None
) -> list[str]:
    warnings: list[str] = []
    current_preset = (state or {}).get("preset")
    current_mode = (state or {}).get("mode") or (health or {}).get("mode")
    requested_preset = getattr(args, "preset", None)
    requested_mode = getattr(args, "mode", None)
    if requested_preset and current_preset and requested_preset != current_preset:
        warnings.append(
            f"Running server uses preset {current_preset!r}, not {requested_preset!r}. "
            f"Run `kev down` then `kev up --preset {requested_preset}` to switch."
        )
    if requested_mode and current_mode and requested_mode != current_mode:
        warnings.append(
            f"Running server uses mode {current_mode!r}, not {requested_mode!r}. "
            f"Run `kev down` then `kev up --mode {requested_mode}` to switch."
        )
    return warnings


def _running_summary(
    args: argparse.Namespace,
    *,
    status: str,
    pid: int | None,
    state: dict[str, Any] | None,
    health: dict[str, Any] | None,
    log: Path | None,
    warnings: list[str],
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "command": "up",
        "status": status,
        "port": int(args.port),
        "host": args.host,
        "url": _base_url(args.host, int(args.port)),
        "pid": pid,
        "preset": (state or {}).get("preset") or getattr(args, "preset", None),
        "weights": getattr(args, "weights", None),
        "mode": (health or {}).get("mode") or (state or {}).get("mode"),
        "backend": (health or {}).get("backend") or (state or {}).get("backend"),
        "log_path": str(log) if log is not None else None,
        "warnings": warnings,
    }
    return summary


def _running_text(summary: dict[str, Any]) -> str:
    lines = [f"CommandKev: {summary['status']}"]
    lines.append(f"URL:     {summary['url']}")
    if summary.get("pid") is not None:
        lines.append(f"PID:     {summary['pid']}")
    if summary.get("backend"):
        lines.append(f"Backend: {summary['backend']} (mode={summary.get('mode')})")
    if summary.get("log_path"):
        lines.append(f"Log:     {summary['log_path']}")
    for warning in summary.get("warnings", []):
        lines.append(f"WARNING: {warning}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# `kev up`
# ---------------------------------------------------------------------------


def cmd_up(args: argparse.Namespace) -> CliResult:
    """Start the server in the background, idempotently, or report what is running."""
    port = int(args.port)
    host = str(args.host)
    if getattr(args, "preset", None) and getattr(args, "weights", None):
        return _error("up", "Pass either --preset or --weights, not both", port=port)

    state = read_server_state(port)
    health = probe_health(host, port)
    no_wait = bool(getattr(args, "no_wait", False))

    if _state_is_managed(state):
        assert state is not None
        pid = int(state["pid"])
        warnings = _mismatch_warnings(args, state, health)
        if health is not None:
            summary = _running_summary(
                args,
                status="running",
                pid=pid,
                state=state,
                health=health,
                log=Path(state["log_path"]) if state.get("log_path") else log_path(port),
                warnings=warnings,
            )
            return CliResult(summary=summary, exit_code=0, text=_running_text(summary))

        proc = _LAUNCHED.get(pid)
        if not no_wait:
            health, crashed = _wait_until_healthy(host, port, float(args.wait_timeout), proc=proc)
            if health is not None:
                summary = _running_summary(
                    args,
                    status="running",
                    pid=pid,
                    state=state,
                    health=health,
                    log=Path(state["log_path"]) if state.get("log_path") else log_path(port),
                    warnings=warnings,
                )
                return CliResult(summary=summary, exit_code=0, text=_running_text(summary))
            if crashed:
                _remove_state(port)
                _LAUNCHED.pop(pid, None)
                log = Path(state["log_path"]) if state.get("log_path") else log_path(port)
                tail = _log_tail_lines(log, 30)
                message = (
                    "The managed CommandKev process exited while starting. "
                    f"Last {len(tail)} log lines:\n" + "\n".join(tail)
                )
                return CliResult(
                    summary={
                        "command": "up",
                        "status": "error",
                        "port": port,
                        "error": "process exited while starting",
                        "log_path": str(log),
                        "log_tail": tail,
                    },
                    exit_code=1,
                    text=message,
                )

        summary = _running_summary(
            args,
            status="starting",
            pid=pid,
            state=state,
            health=None,
            log=Path(state["log_path"]) if state.get("log_path") else log_path(port),
            warnings=warnings,
        )
        text = (
            f"CommandKev is still starting on port {port}.\n"
            "Check with `kev logs -f` or `kev status`; stop it with `kev down`."
        )
        return CliResult(summary=summary, exit_code=0, text=text)

    if health is not None:
        summary = _running_summary(
            args,
            status="running (unmanaged)",
            pid=None,
            state=None,
            health=health,
            log=None,
            warnings=[],
        )
        text = (
            "CommandKev: running (unmanaged)\n"
            f"URL:     {summary['url']}\n"
            "This server was not started by `kev up`; existing process left untouched."
        )
        return CliResult(summary=summary, exit_code=0, text=text)

    if _port_in_use(host, port):
        return _error(
            "up",
            f"Port {port} is already in use by another process",
            port=port,
        )

    if state is not None:
        _remove_state(port)

    missing = _check_server_extra()
    if missing is not None:
        return CliResult(
            summary={
                "command": "up",
                "status": "error",
                "port": port,
                "error": "missing server dependencies",
                "detail": missing,
            },
            exit_code=1,
            text=missing,
        )

    proc, log = _spawn_server(args)
    _write_state(
        port,
        {
            "pid": proc.pid,
            "port": port,
            "host": host,
            "preset": getattr(args, "preset", None),
            "mode": getattr(args, "mode", None),
            "backend": getattr(args, "backend", None),
            "started_at": datetime.now(UTC).isoformat(),
            "log_path": str(log),
            "cmdline": _build_child_command(args),
        },
    )

    if no_wait:
        summary = _running_summary(
            args,
            status="starting",
            pid=proc.pid,
            state=None,
            health=None,
            log=log,
            warnings=[],
        )
        return CliResult(
            summary=summary,
            exit_code=0,
            text=(
                f"CommandKev started in the background (PID {proc.pid}).\n"
                f"URL: {summary['url']}\nLog: {log}\n"
                "Check with `kev status`; follow logs with `kev logs -f`."
            ),
        )

    health, crashed = _wait_until_healthy(host, port, float(args.wait_timeout), proc=proc)
    if health is not None:
        summary = _running_summary(
            args,
            status="running",
            pid=proc.pid,
            state=read_server_state(port),
            health=health,
            log=log,
            warnings=[],
        )
        return CliResult(summary=summary, exit_code=0, text=_running_text(summary))

    if crashed:
        _remove_state(port)
        _LAUNCHED.pop(proc.pid, None)
        tail = _log_tail_lines(log, 30)
        return CliResult(
            summary={
                "command": "up",
                "status": "error",
                "port": port,
                "error": "process exited while starting",
                "exit_code": proc.returncode,
                "log_path": str(log),
                "log_tail": tail,
            },
            exit_code=1,
            text=(
                f"CommandKev failed to start (exit code {proc.returncode}). "
                f"Last {len(tail)} log lines:\n" + "\n".join(tail)
            ),
        )

    summary = _running_summary(
        args,
        status="starting",
        pid=proc.pid,
        state=read_server_state(port),
        health=None,
        log=log,
        warnings=[],
    )
    return CliResult(
        summary=summary,
        exit_code=1,
        text=(
            f"CommandKev is still starting after {float(args.wait_timeout):.0f}s. "
            "It was left running in the background.\n"
            "Check with `kev logs -f` or `kev status`; stop it with `kev down`."
        ),
    )


# ---------------------------------------------------------------------------
# `kev down`
# ---------------------------------------------------------------------------


def cmd_down(args: argparse.Namespace) -> CliResult:
    """Stop the managed server; never kill unmanaged servers."""
    port = int(args.port)
    state = read_server_state(port)

    if state is None:
        if probe_health("127.0.0.1", port) is not None:
            return CliResult(
                summary={
                    "command": "down",
                    "status": "unmanaged",
                    "port": port,
                    "pid": None,
                },
                exit_code=1,
                text=(
                    "A CommandKev server is running on port "
                    f"{port} without a PID state file (unmanaged). Not stopping it."
                ),
            )
        return CliResult(
            summary={"command": "down", "status": "stopped", "port": port, "pid": None},
            exit_code=0,
            text="CommandKev server is already stopped.",
        )

    pid = int(state["pid"])
    if not _pid_alive(pid):
        _remove_state(port)
        return CliResult(
            summary={
                "command": "down",
                "status": "stopped",
                "port": port,
                "pid": pid,
            },
            exit_code=0,
            text=f"Removed stale state file for port {port} (PID {pid} is not running).",
        )

    if not _is_commandkev_process(pid):
        _remove_state(port)
        return CliResult(
            summary={
                "command": "down",
                "status": "stopped",
                "port": port,
                "pid": pid,
            },
            exit_code=0,
            text=(
                f"Refusing to stop PID {pid}: it is not a CommandKev process. "
                "Removed the stale state file."
            ),
        )

    outcome = _stop_process(pid, float(args.timeout), force=bool(args.force))
    _remove_state(port)
    return CliResult(
        summary={
            "command": "down",
            "status": "stopped",
            "port": port,
            "pid": pid,
            "outcome": outcome,
        },
        exit_code=0,
        text=f"CommandKev stopped on port {port} (PID {pid}, {outcome}).",
    )


# ---------------------------------------------------------------------------
# `kev status`
# ---------------------------------------------------------------------------


def _status_summary(
    args: argparse.Namespace,
    *,
    status: str,
    state: dict[str, Any] | None,
    health: dict[str, Any] | None,
    metrics: dict[str, Any] | None,
    hook: dict[str, str | None],
) -> dict[str, Any]:
    port = int(args.port)
    data = metrics or {}
    total = _as_int(data.get("kev_requests"))
    score_spans = _as_int(data.get("kev_score_spans_requests"))
    events = _as_int(data.get("kev_event_requests"))
    guard = _as_int(data.get("kev_guard_requests"))
    fallbacks = _as_int(data.get("kev_fallbacks"))
    tokens_in = _as_int(data.get("tokens_in"))
    tokens_out = _as_int(data.get("tokens_out"))
    saved = tokens_in - tokens_out
    if tokens_in > 0:
        savings_percent: str | float = round(100.0 * saved / tokens_in, 1)
        savings_ratio: str | float = round(saved / tokens_in, 4)
    else:
        savings_percent = NO_SAVINGS_MESSAGE
        savings_ratio = NO_SAVINGS_MESSAGE
    fallback_rate = round(fallbacks / total, 4) if total > 0 else 0.0
    pid = state.get("pid") if state is not None else None
    log = Path(state["log_path"]) if state and state.get("log_path") else log_path(port)
    return {
        "command": "status",
        "status": status,
        "port": port,
        "host": args.host,
        "url": _base_url(args.host, port),
        "pid": pid,
        "uptime_seconds": _uptime_seconds((state or {}).get("started_at")),
        "managed": _state_is_managed(state),
        "backend": (health or {}).get("backend") or (state or {}).get("backend"),
        "mode": (health or {}).get("mode") or (state or {}).get("mode"),
        "preset": (state or {}).get("preset"),
        "backbone_id": (health or {}).get("backbone_id"),
        "loaded_heads": list((health or {}).get("loaded_heads") or []),
        "active_sessions": _as_int((health or {}).get("active_sessions")),
        "requests": {
            "total": total,
            "score_spans": score_spans,
            "events": events,
            "guard": guard,
        },
        "fallbacks": {"count": fallbacks, "rate": fallback_rate},
        "tokens": {
            "in": tokens_in,
            "out": tokens_out,
            "saved": saved,
            "savings_percent": savings_percent,
            "savings_ratio": savings_ratio,
        },
        "guard_triggers": _as_int(data.get("guard_triggers")),
        "advisory_semantic_repeat": _as_int(data.get("advisory_semantic_repeat")),
        "advisory_stagnation": _as_int(data.get("advisory_stagnation")),
        "latency_ms": {
            "p50": float(data.get("kev_latency_p50_ms") or 0.0),
            "p95": float(data.get("kev_latency_p95_ms") or 0.0),
        },
        "hook": hook,
        "started_at": (state or {}).get("started_at"),
        "log_path": str(log),
    }


def _status_text(summary: dict[str, Any]) -> str:
    status = summary["status"]
    lines = [f"CommandKev: {status}"]
    if status in {"stopped", "stale"}:
        lines.append("Start it with: kev up --preset qwen3-0.6b")
        if summary.get("started_at"):
            lines.append(f"Last started: {summary['started_at']}")
        hook = summary.get("hook") or {}
        if hook.get("message"):
            lines.append(f"Hook:   {hook['message']}")
        return "\n".join(lines)

    uptime = summary.get("uptime_seconds")
    uptime_text = f" (uptime {uptime:.0f}s)" if isinstance(uptime, (int, float)) else ""
    lines.append(f"URL:     {summary['url']}")
    if summary.get("pid") is not None:
        lines.append(f"PID:     {summary['pid']}{uptime_text}")
    lines.append(
        f"Backend: {summary.get('backend')} (mode={summary.get('mode')}, "
        f"backbone={summary.get('backbone_id')})"
    )
    heads = ", ".join(summary.get("loaded_heads") or []) or "none"
    lines.append(f"Sessions: {summary.get('active_sessions')} active, heads: {heads}")

    req = summary["requests"]
    fallback = summary["fallbacks"]
    lines.append(
        f"Requests: {req['total']} total (events={req['events']}, "
        f"score_spans={req['score_spans']}, guard={req['guard']}), "
        f"fallbacks={fallback['count']} ({fallback['rate'] * 100:.1f}%)"
    )
    tokens = summary["tokens"]
    if tokens["in"] > 0:
        compression = (
            f"{tokens['in']} -> {tokens['out']} tokens "
            f"(saved {tokens['saved']}, {tokens['savings_percent']}%)"
        )
    else:
        compression = f"{tokens['in']} -> {tokens['out']} tokens ({NO_SAVINGS_MESSAGE})"
    lines.append(f"Compression: {compression}")
    lines.append(
        f"Guard:   {summary['guard_triggers']} triggers, nudge "
        f"semantic_repeat={summary['advisory_semantic_repeat']} "
        f"stagnation={summary['advisory_stagnation']}"
    )
    latency = summary["latency_ms"]
    lines.append(f"Latency: p50={latency['p50']}ms p95={latency['p95']}ms")
    hook = summary.get("hook") or {}
    if hook.get("message"):
        lines.append(f"Hook:    {hook['message']}")
        if hook.get("hint"):
            lines.append(f"         hint: {hook['hint']}")
    return "\n".join(lines)


def cmd_status(args: argparse.Namespace) -> CliResult:
    """Show server state plus request breakdown, savings, nudges and latency."""
    port = int(args.port)
    state = read_server_state(port)
    health = probe_health(str(args.host), port)
    metrics = probe_metrics(str(args.host), port) if health is not None else None
    hook = summarize_hook_status(read_hook_status())
    managed = _state_is_managed(state)

    if health is not None:
        status = "running" if managed else "running (unmanaged)"
        exit_code = 0
    elif state is not None and managed:
        status = "starting"
        exit_code = 1
    elif state is not None:
        status = "stale"
        exit_code = 1
    else:
        status = "stopped"
        exit_code = 1

    summary = _status_summary(
        args,
        status=status,
        state=state,
        health=health,
        metrics=metrics,
        hook=hook,
    )
    return CliResult(summary=summary, exit_code=exit_code, text=_status_text(summary))


# ---------------------------------------------------------------------------
# `kev logs`
# ---------------------------------------------------------------------------


def _follow_file(path: Path, lines: int) -> None:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in deque(handle, maxlen=max(lines, 0)):
            print(line, end="")
        handle.seek(0, os.SEEK_END)
        while True:
            line = handle.readline()
            if line:
                print(line, end="", flush=True)
            else:
                time.sleep(0.2)


def cmd_logs(args: argparse.Namespace) -> CliResult:
    """Print (or follow) the log file for the given port."""
    port = int(args.port)
    path = log_path(port)
    summary: dict[str, Any] = {
        "command": "logs",
        "port": port,
        "log_path": str(path),
        "lines": int(args.lines),
        "follow": bool(args.follow),
    }
    if not path.is_file():
        summary["status"] = "missing"
        return CliResult(
            summary=summary,
            exit_code=1,
            text=f"No log file for port {port} at {path}",
        )

    if args.follow:
        with contextlib.suppress(KeyboardInterrupt):
            _follow_file(path, int(args.lines))
        summary["status"] = "followed"
        return CliResult(summary=summary, exit_code=0, text="")

    summary["status"] = "ok"
    return CliResult(summary=summary, exit_code=0, text=_tail(path, int(args.lines)))


# ---------------------------------------------------------------------------
# argparse registration (wired into the CLI by issue #41)
# ---------------------------------------------------------------------------


def register_subparsers(
    subparsers: argparse._SubParsersAction, common: argparse.ArgumentParser
) -> dict[str, Any]:
    """Register ``up`` / ``down`` / ``status`` / ``logs`` and return their handlers."""
    p_up = subparsers.add_parser(
        "up", parents=[common], help="Start the CommandKev server in the background"
    )
    p_up.add_argument("--preset", default=None, help="Official preset name")
    p_up.add_argument("--weights", default=None, help="Optional model.safetensors path")
    p_up.add_argument("--config", default=None, help="YAML ServeConfig path")
    p_up.add_argument("--cache-dir", default=None, help="Override preset cache directory")
    p_up.add_argument("--backend", choices=["auto", "mlx", "torch", "heuristic"], default=None)
    p_up.add_argument("--mode", choices=["active", "shadow"], default=None)
    p_up.add_argument("--host", default="127.0.0.1")
    p_up.add_argument("--port", type=int, default=8081)
    p_up.add_argument("--wait-timeout", type=float, default=180.0)
    p_up.add_argument("--no-wait", action="store_true", help="Return without waiting for health")
    p_up.set_defaults(daemon_handler=cmd_up)

    p_down = subparsers.add_parser(
        "down", parents=[common], help="Stop a server started with `kev up`"
    )
    p_down.add_argument("--port", type=int, default=8081)
    p_down.add_argument("--timeout", type=float, default=10.0)
    p_down.add_argument("--force", action="store_true", help="Use SIGKILL immediately")
    p_down.set_defaults(daemon_handler=cmd_down)

    p_status = subparsers.add_parser(
        "status", parents=[common], help="Show server status and serving telemetry"
    )
    p_status.add_argument("--host", default="127.0.0.1")
    p_status.add_argument("--port", type=int, default=8081)
    p_status.set_defaults(daemon_handler=cmd_status)

    p_logs = subparsers.add_parser("logs", parents=[common], help="Show the server log file")
    p_logs.add_argument("--port", type=int, default=8081)
    p_logs.add_argument("--lines", type=int, default=50)
    p_logs.add_argument("-f", "--follow", action="store_true", help="Follow the log in real time")
    p_logs.set_defaults(daemon_handler=cmd_logs)

    return {"up": cmd_up, "down": cmd_down, "status": cmd_status, "logs": cmd_logs}
