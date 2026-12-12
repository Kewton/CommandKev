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
import http.client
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
from contextvars import ContextVar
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

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_SERVER_KINDS = frozenset({"serve", "gui"})
# (argparse dest, flag) pairs that only make sense for `kev up --gui`.
_GUI_OPTIONS: tuple[tuple[str, str], ...] = (
    ("workspace", "--workspace"),
    ("model", "--model"),
    ("presets_dir", "--presets-dir"),
    ("configs_dir", "--configs-dir"),
    ("allow_host", "--allow-host"),
    ("max_upload_mb", "--max-upload-mb"),
)

_LAUNCHED: dict[int, subprocess.Popen] = {}
# Kind declared by the state file currently being checked. `_state_is_managed`
# sets it so `_is_commandkev_process` can reject a PID reused across serve/gui
# without probing the process twice.
_EXPECTED_PROCESS_KIND: ContextVar[str | None] = ContextVar(
    "commandkev_expected_process_kind", default=None
)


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
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, indent=2))
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    return path


def _remove_state(port: int) -> None:
    with contextlib.suppress(OSError):
        state_path(port).unlink()


def _remove_state_if_pid(port: int, pid: int) -> None:
    state = read_server_state(port)
    if state is not None and state.get("pid") == pid:
        _remove_state(port)


def _update_state_from_health(port: int, health: dict[str, Any] | None) -> dict[str, Any] | None:
    """Persist the backend/mode actually reported by a healthy server."""
    state = read_server_state(port)
    if state is None or health is None:
        return state
    changed = False
    mode = health.get("mode")
    backend = health.get("backend")
    if isinstance(mode, str) and state.get("mode") != mode:
        state["mode"] = mode
        changed = True
    if isinstance(backend, str) and state.get("backend") != backend:
        state["backend"] = backend
        changed = True
    if changed:
        _write_state(port, state)
    return state


# ---------------------------------------------------------------------------
# HTTP probes
# ---------------------------------------------------------------------------


def _base_url(host: str, port: int) -> str:
    probe = normalize_probe_host(host)
    if ":" in probe:
        probe = f"[{probe}]"
    return f"http://{probe}:{port}"


def _http_get_json(url: str) -> dict[str, Any] | None:
    # Loopback probes must not be routed through HTTP(S)_PROXY, matching `kev doctor`.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=PROBE_TIMEOUT) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (
        http.client.HTTPException,
        urllib.error.URLError,
        OSError,
        TimeoutError,
        ValueError,
    ):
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


def probe_gui_info(host: str, port: int) -> dict[str, Any] | None:
    """Return the ``/ui/api/info`` payload of a GUI server, or ``None``.

    A ``kev serve`` process answers 404 here, so this distinguishes a GUI from a
    standalone serve whose ``/v1/kev/health`` also responds.
    """
    return _http_get_json(f"{_base_url(host, port)}/ui/api/info")


def _detect_unmanaged_kind(
    host: str, port: int, health: dict[str, Any] | None
) -> tuple[str, dict[str, Any] | None]:
    """Return ``(kind, gui_info)`` for a server without a managed state file."""
    if health is None:
        return "serve", None
    info = probe_gui_info(host, port)
    if isinstance(info, dict) and isinstance(info.get("workspace"), str):
        return "gui", info
    return "serve", None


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
    from ctypes import wintypes

    process_query_limited_information = 0x1000
    still_active = 259
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    handle = kernel32.OpenProcess(process_query_limited_information, False, pid)
    if not handle:
        return False
    try:
        exit_code = wintypes.DWORD()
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


def _commandkev_subcommand(tokens: list[str]) -> str | None:
    """Return the subcommand at the launcher position, or ``None``.

    The subcommand is the token right after ``-m commandkev.cli`` or right after
    a ``kev`` executable. Only the launcher position is inspected, so
    ``kev up --gui`` and ``--gui`` values of other commands are not mistaken for
    the ``gui`` subcommand.
    """
    for index, token in enumerate(tokens):
        if token == "-m" and index + 1 < len(tokens) and tokens[index + 1] == "commandkev.cli":
            return tokens[index + 2] if index + 2 < len(tokens) else None
    for index, token in enumerate(tokens):
        if Path(token).name == "kev":
            return tokens[index + 1] if index + 1 < len(tokens) else None
    return None


def _commandkev_process_kind(pid: int) -> str | None:
    """Return ``"serve"`` / ``"gui"`` for a live CommandKev process, else ``None``."""
    if os.name == "nt":
        return None
    cmdline = _process_cmdline(pid)
    if not cmdline:
        return None
    try:
        tokens = shlex.split(cmdline)
    except ValueError:
        tokens = cmdline.split()
    subcommand = _commandkev_subcommand(tokens)
    return subcommand if subcommand in _SERVER_KINDS else None


def _is_commandkev_process(pid: int) -> bool:
    """Return whether ``pid`` runs ``kev serve`` or ``kev gui`` (guards against PID reuse).

    The subcommand must sit at the launcher position and be ``serve`` or ``gui``,
    with either ``-m commandkev.cli`` (exact module, not a substring) or a ``kev``
    executable (exact basename). Hook processes and unrelated servers such as an
    interpreter living under a ``commandkev/`` directory do not match.

    When :func:`_state_is_managed` knows the kind the state file declares, it sets
    ``_EXPECTED_PROCESS_KIND`` so a PID reused across ``serve`` and ``gui`` does
    not match.
    """
    if os.name == "nt":
        return _pid_alive(pid)
    kind = _commandkev_process_kind(pid)
    if kind not in _SERVER_KINDS:
        return False
    expected = _EXPECTED_PROCESS_KIND.get()
    return expected is None or kind == expected


def _state_kind(state: dict[str, Any] | None) -> str:
    """Return the state's server kind; old state files without ``kind`` are ``serve``."""
    kind = (state or {}).get("kind")
    return kind if kind in _SERVER_KINDS else "serve"


def _state_is_managed(state: dict[str, Any] | None, port: int) -> bool:
    if state is None:
        return False
    if state.get("port") != port:
        return False
    pid = state.get("pid")
    if isinstance(pid, bool) or not isinstance(pid, int) or not _pid_alive(pid):
        return False
    token = _EXPECTED_PROCESS_KIND.set(_state_kind(state))
    try:
        return _is_commandkev_process(pid)
    finally:
        _EXPECTED_PROCESS_KIND.reset(token)


def _terminate(pid: int, *, force: bool) -> bool:
    """Send SIGTERM/SIGKILL; return ``False`` when the signal could not be delivered."""
    name = "SIGKILL" if force else "SIGTERM"
    sig = getattr(signal, name, signal.SIGTERM)
    try:
        os.kill(pid, sig)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    except OSError:
        return False
    return True


def _process_running(pid: int, proc: subprocess.Popen | None) -> bool:
    if proc is not None:
        return proc.poll() is None
    return _pid_alive(pid)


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


def _stop_process(pid: int, timeout: float, *, force: bool) -> tuple[str, bool]:
    """Send SIGTERM (SIGKILL with ``force``), escalating on timeout.

    Returns ``(outcome, still_running)``. ``still_running`` is true when the
    process survived SIGKILL, so the caller must keep the state file. When the
    signal cannot be delivered (``PermissionError``) the wait and escalation are
    skipped and ``signal_failed`` is returned.
    """
    proc = _LAUNCHED.get(pid)
    if not _terminate(pid, force=force):
        return "signal_failed", _process_running(pid, proc)
    if force:
        _reap(pid, proc, 5.0)
        still_running = _process_running(pid, proc)
        if not still_running:
            _LAUNCHED.pop(pid, None)
        return "killed", still_running

    deadline = time.monotonic() + max(timeout, 0.0)
    while time.monotonic() < deadline:
        if not _process_running(pid, proc):
            _LAUNCHED.pop(pid, None)
            return "terminated", False
        time.sleep(0.05)

    if not _terminate(pid, force=True):
        return "signal_failed", _process_running(pid, proc)
    _reap(pid, proc, 5.0)
    still_running = _process_running(pid, proc)
    if not still_running:
        _LAUNCHED.pop(pid, None)
    return "killed", still_running


# ---------------------------------------------------------------------------
# Child process
# ---------------------------------------------------------------------------


def _requested_kind(args: argparse.Namespace) -> str:
    return "gui" if bool(getattr(args, "gui", False)) else "serve"


def _gui_workspace(args: argparse.Namespace) -> str:
    """Absolute GUI workspace root the child will use (GUI default is ``workspace``)."""
    explicit = getattr(args, "workspace", None)
    return str(Path(str(explicit or "workspace")).resolve())


def _gui_url(args: argparse.Namespace) -> str:
    return f"{_base_url(str(args.host), int(args.port))}/ui/"


def _validate_up_options(args: argparse.Namespace) -> str | None:
    """Return a user-facing error for an invalid option combination, else ``None``."""
    if _requested_kind(args) != "gui":
        given = [flag for dest, flag in _GUI_OPTIONS if getattr(args, dest, None) not in (None, [])]
        if given:
            return (
                f"{', '.join(given)} require(s) --gui. "
                "Add --gui to start the management GUI instead of `kev serve`."
            )
        return None
    preset = getattr(args, "preset", None)
    if preset:
        return (
            f"--gui cannot be combined with --preset {preset!r}. "
            f"Use `kev up --gui --model preset:{preset}` instead."
        )
    conflicts = [
        flag
        for dest, flag in (("weights", "--weights"), ("cache_dir", "--cache-dir"))
        if getattr(args, dest, None)
    ]
    if conflicts:
        return (
            f"--gui cannot be combined with {', '.join(conflicts)}. "
            "Use `kev up --gui --model preset:<name>` (or a workspace model) instead."
        )
    if getattr(args, "backend", None) == "heuristic":
        return (
            "--gui cannot be combined with --backend heuristic. "
            "Omit --model for a heuristic GUI, or use `kev up --gui --model preset:<name>`."
        )
    return None


def _build_child_command(args: argparse.Namespace) -> list[str]:
    if _requested_kind(args) == "gui":
        command = [
            sys.executable,
            "-m",
            "commandkev.cli",
            "gui",
            "--host",
            str(args.host),
            "--port",
            str(int(args.port)),
        ]
        if getattr(args, "workspace", None):
            command += ["--workspace", str(args.workspace)]
        if getattr(args, "config", None):
            command += ["--config", str(args.config)]
        if getattr(args, "configs_dir", None):
            command += ["--configs-dir", str(args.configs_dir)]
        if getattr(args, "presets_dir", None):
            command += ["--presets-dir", str(args.presets_dir)]
        if getattr(args, "model", None):
            command += ["--model", str(args.model)]
        if getattr(args, "backend", None):
            command += ["--backend", str(args.backend)]
        if getattr(args, "mode", None):
            command += ["--mode", str(args.mode)]
        for allowed in getattr(args, "allow_host", None) or []:
            command += ["--allow-host", str(allowed)]
        if getattr(args, "max_upload_mb", None) is not None:
            command += ["--max-upload-mb", str(float(args.max_upload_mb))]
        return command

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
    if os.name == "nt":
        options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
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
    pid: int | None = None,
    quiet: bool = False,
    interval: float = 0.2,
    progress_every: float = 5.0,
) -> tuple[dict[str, Any] | None, bool]:
    """Poll health until timeout; return ``(payload, crashed)``.

    ``crashed`` is true when the child process exited before becoming healthy. A
    server started by another process (``proc is None``) is checked with ``pid``.
    Progress goes to stderr so ``--json`` output on stdout stays machine-readable.
    The child is never terminated here.
    """
    deadline = time.monotonic() + max(timeout, 0.0)
    last_progress = time.monotonic()
    while True:
        if proc is not None:
            if proc.poll() is not None:
                return None, True
        elif pid is not None and not _pid_alive(pid):
            return None, True
        payload = probe_health(host, port)
        if payload is not None:
            return payload, False
        now = time.monotonic()
        if now >= deadline:
            return None, False
        if not quiet and now - last_progress >= progress_every:
            print(
                f"CommandKev is loading on port {port}... (see `kev logs -f`)",
                file=sys.stderr,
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
    try:
        text = _tail(path, lines)
    except OSError:
        return []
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


def _kind_mismatch_error(port: int, running_kind: str, requested_kind: str) -> CliResult:
    return _error(
        "up",
        f"A {running_kind} server is already running on port {port}, but `kev up` "
        f"was asked to start {requested_kind}. Run `kev down --port {port}` first, "
        "or choose a different `--port`.",
        port=port,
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


def _gui_host_warnings(args: argparse.Namespace) -> list[str]:
    """Mirror the `kev gui` non-loopback bind warning in `kev up` warnings."""
    if _requested_kind(args) != "gui":
        return []
    host = str(getattr(args, "host", "127.0.0.1"))
    if host in _LOOPBACK_HOSTS:
        return []
    allowed = set(_LOOPBACK_HOSTS) | set(getattr(args, "allow_host", None) or [])
    if host not in ("0.0.0.0", "::"):
        allowed.add(host)
    return [
        f"binding the unauthenticated GUI to {host!r}. Anyone who can reach this port "
        "can start jobs and manage models. Mutating /ui/api requests are only accepted "
        f"for Host headers in {sorted(allowed)} (extend with --allow-host)."
    ]


def _mismatch_warnings(
    args: argparse.Namespace, state: dict[str, Any] | None, health: dict[str, Any] | None
) -> list[str]:
    warnings: list[str] = _gui_host_warnings(args)
    current_preset = (state or {}).get("preset")
    current_mode = (state or {}).get("mode") or (health or {}).get("mode")
    requested_preset = getattr(args, "preset", None)
    requested_mode = getattr(args, "mode", None)
    if requested_preset and requested_preset != current_preset:
        running_preset = repr(current_preset) if current_preset else "no preset"
        warnings.append(
            f"Running server uses {running_preset}, not preset {requested_preset!r}. "
            f"Run `kev down` then `kev up --preset {requested_preset}` to switch."
        )
    if requested_mode and current_mode and requested_mode != current_mode:
        up_command = "kev up --gui" if _requested_kind(args) == "gui" else "kev up"
        warnings.append(
            f"Running server uses mode {current_mode!r}, not {requested_mode!r}. "
            f"Run `kev down` then `{up_command} --mode {requested_mode}` to switch."
        )
    return warnings


def _running_summary(
    args: argparse.Namespace,
    *,
    kind: str,
    status: str,
    pid: int | None,
    state: dict[str, Any] | None,
    health: dict[str, Any] | None,
    log: Path | None,
    warnings: list[str],
    workspace: str | None = None,
    gui_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if kind == "gui":
        gui_url: str | None = (state or {}).get(
            "gui_url"
        ) or f"{_base_url(str(args.host), int(args.port))}/ui/"
        workspace = (
            workspace
            if workspace is not None
            else (state or {}).get("workspace") or (gui_info or {}).get("workspace")
        )
        model: str | None = (state or {}).get("model")
    else:
        gui_url = None
        workspace = None
        model = None
    summary: dict[str, Any] = {
        "command": "up",
        "status": status,
        "port": int(args.port),
        "host": args.host,
        "url": _base_url(args.host, int(args.port)),
        "pid": pid,
        "kind": kind,
        "preset": (state or {}).get("preset"),
        "weights": getattr(args, "weights", None),
        "mode": (health or {}).get("mode") or (state or {}).get("mode"),
        "backend": (health or {}).get("backend") or (state or {}).get("backend"),
        "workspace": workspace,
        "gui_url": gui_url,
        "model": model,
        "log_path": str(log) if log is not None else None,
        "warnings": warnings,
    }
    return summary


def _running_text(summary: dict[str, Any]) -> str:
    lines = [f"CommandKev: {summary['status']}"]
    lines.append(f"URL:     {summary['url']}")
    if summary.get("gui_url"):
        lines.append(f"GUI:     {summary['gui_url']}")
    if summary.get("pid") is not None:
        lines.append(f"PID:     {summary['pid']}")
    if summary.get("workspace"):
        lines.append(f"Workspace: {summary['workspace']}")
    if summary.get("backend"):
        lines.append(f"Backend: {summary['backend']} (mode={summary.get('mode')})")
    if summary.get("log_path"):
        lines.append(f"Log:     {summary['log_path']}")
    for warning in summary.get("warnings", []):
        lines.append(f"WARNING: {warning}")
    return "\n".join(lines)


def _append_warnings(text: str, warnings: list[str]) -> str:
    if not warnings:
        return text
    return text + "\n" + "\n".join(f"WARNING: {warning}" for warning in warnings)


# ---------------------------------------------------------------------------
# `kev up`
# ---------------------------------------------------------------------------


def cmd_up(args: argparse.Namespace) -> CliResult:
    """Start the server in the background, idempotently, or report what is running."""
    port = int(args.port)
    host = str(args.host)
    kind = _requested_kind(args)
    option_error = _validate_up_options(args)
    if option_error is not None:
        return _error("up", option_error, port=port)
    if getattr(args, "preset", None) and getattr(args, "weights", None):
        return _error("up", "Pass either --preset or --weights, not both", port=port)

    no_wait = bool(getattr(args, "no_wait", False))
    quiet = bool(getattr(args, "json", False))
    state = read_server_state(port)
    health = probe_health(host, port)

    if _state_is_managed(state, port) and state is not None:
        pid = int(state["pid"])
        log = Path(state["log_path"]) if state.get("log_path") else log_path(port)
        running_kind = _state_kind(state)
        if running_kind != kind:
            return _kind_mismatch_error(port, running_kind, kind)
        if health is not None:
            state = _update_state_from_health(port, health)
            warnings = _mismatch_warnings(args, state, health)
            summary = _running_summary(
                args,
                kind=running_kind,
                status="running",
                pid=pid,
                state=state,
                health=health,
                log=log,
                warnings=warnings,
            )
            return CliResult(summary=summary, exit_code=0, text=_running_text(summary))

        if not no_wait:
            health, crashed = _wait_until_healthy(
                host,
                port,
                float(args.wait_timeout),
                proc=_LAUNCHED.get(pid),
                pid=pid,
                quiet=quiet,
            )
            if health is not None:
                state = _update_state_from_health(port, health)
                warnings = _mismatch_warnings(args, state, health)
                summary = _running_summary(
                    args,
                    kind=running_kind,
                    status="running",
                    pid=pid,
                    state=state,
                    health=health,
                    log=log,
                    warnings=warnings,
                )
                return CliResult(summary=summary, exit_code=0, text=_running_text(summary))
            if crashed:
                _remove_state_if_pid(port, pid)
                _LAUNCHED.pop(pid, None)
                tail = _log_tail_lines(log, 30)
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
                    text=(
                        "The managed CommandKev process exited while starting. "
                        f"Last {len(tail)} log lines:\n" + "\n".join(tail)
                    ),
                )

        warnings = _mismatch_warnings(args, state, None)
        summary = _running_summary(
            args,
            kind=running_kind,
            status="starting",
            pid=pid,
            state=state,
            health=None,
            log=log,
            warnings=warnings,
        )
        return CliResult(
            summary=summary,
            exit_code=1,
            text=_append_warnings(
                f"CommandKev is still starting on port {port}.\n"
                "Check with `kev logs -f` or `kev status`; stop it with `kev down`.",
                warnings,
            ),
        )

    if health is not None:
        running_kind, gui_info = _detect_unmanaged_kind(host, port, health)
        if running_kind != kind:
            return _kind_mismatch_error(port, running_kind, kind)
        warnings = _mismatch_warnings(args, None, health)
        summary = _running_summary(
            args,
            kind=running_kind,
            status="running (unmanaged)",
            pid=None,
            state=None,
            health=health,
            log=None,
            warnings=warnings,
            workspace=(gui_info or {}).get("workspace"),
            gui_info=gui_info,
        )
        text_lines = [
            "CommandKev: running (unmanaged)",
            f"URL:     {summary['url']}",
        ]
        if summary.get("gui_url"):
            text_lines.append(f"GUI:     {summary['gui_url']}")
        if summary.get("workspace"):
            text_lines.append(f"Workspace: {summary['workspace']}")
        text_lines.append(
            "This server was not started by `kev up`; existing process left untouched."
        )
        text = _append_warnings("\n".join(text_lines), warnings)
        return CliResult(summary=summary, exit_code=0, text=text)

    if _port_in_use(host, port):
        return _error(
            "up",
            f"Port {port} is already in use by another process",
            port=port,
        )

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

    if state is not None:
        _remove_state(port)

    proc, log = _spawn_server(args)
    payload: dict[str, Any] = {
        "pid": proc.pid,
        "port": port,
        "host": host,
        "kind": kind,
        "preset": getattr(args, "preset", None),
        "mode": getattr(args, "mode", None),
        "backend": getattr(args, "backend", None),
        "started_at": datetime.now(UTC).isoformat(),
        "log_path": str(log),
        "cmdline": _build_child_command(args),
    }
    if kind == "gui":
        payload["workspace"] = _gui_workspace(args)
        payload["gui_url"] = _gui_url(args)
        payload["model"] = getattr(args, "model", None)
    _write_state(port, payload)

    if no_wait:
        state = read_server_state(port)
        warnings = _mismatch_warnings(args, state, None)
        summary = _running_summary(
            args,
            kind=kind,
            status="starting",
            pid=proc.pid,
            state=state,
            health=None,
            log=log,
            warnings=warnings,
        )
        return CliResult(
            summary=summary,
            exit_code=0,
            text=_append_warnings(
                f"CommandKev started in the background (PID {proc.pid}).\n"
                f"URL: {summary['url']}\nLog: {log}\n"
                "Check with `kev status`; follow logs with `kev logs -f`.",
                warnings,
            ),
        )

    health, crashed = _wait_until_healthy(
        host,
        port,
        float(args.wait_timeout),
        proc=proc,
        pid=proc.pid,
        quiet=quiet,
    )
    if health is not None:
        state = _update_state_from_health(port, health)
        summary = _running_summary(
            args,
            kind=kind,
            status="running",
            pid=proc.pid,
            state=state,
            health=health,
            log=log,
            warnings=_mismatch_warnings(args, state, health),
        )
        return CliResult(summary=summary, exit_code=0, text=_running_text(summary))

    if crashed:
        _remove_state_if_pid(port, proc.pid)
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

    state = read_server_state(port)
    warnings = _mismatch_warnings(args, state, None)
    summary = _running_summary(
        args,
        kind=kind,
        status="starting",
        pid=proc.pid,
        state=state,
        health=None,
        log=log,
        warnings=warnings,
    )
    return CliResult(
        summary=summary,
        exit_code=1,
        text=_append_warnings(
            f"CommandKev is still starting after {float(args.wait_timeout):.0f}s. "
            "It was left running in the background.\n"
            "Check with `kev logs -f` or `kev status`; stop it with `kev down`.",
            warnings,
        ),
    )


# ---------------------------------------------------------------------------
# `kev down`
# ---------------------------------------------------------------------------


def _down_unmanaged_or_stopped(port: int, *, note: str | None = None) -> CliResult:
    prefix = f"{note}\n" if note else ""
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
                prefix + "A CommandKev server is running on port "
                f"{port} without a PID state file (unmanaged). Not stopping it."
            ),
        )
    return CliResult(
        summary={"command": "down", "status": "stopped", "port": port, "pid": None},
        exit_code=0,
        text=prefix + "CommandKev server is already stopped.",
    )


def cmd_down(args: argparse.Namespace) -> CliResult:
    """Stop the managed server; never kill unmanaged servers."""
    port = int(args.port)
    state = read_server_state(port)

    if state is None:
        return _down_unmanaged_or_stopped(port)

    pid = int(state["pid"])
    kind = _state_kind(state)
    if not _state_is_managed(state, port):
        _remove_state(port)
        return _down_unmanaged_or_stopped(
            port,
            note=(
                f"Removed stale state file for port {port}: PID {pid} is not a live "
                "CommandKev process for this port."
            ),
        )

    outcome, still_running = _stop_process(pid, float(args.timeout), force=bool(args.force))
    if still_running:
        return CliResult(
            summary={
                "command": "down",
                "status": "error",
                "port": port,
                "pid": pid,
                "kind": kind,
                "outcome": outcome,
                "error": "process still running after SIGKILL",
                "log_path": str(log_path(port)),
            },
            exit_code=1,
            text=(
                f"Failed to stop CommandKev on port {port} (PID {pid}, {outcome}). "
                "The state file was kept; inspect `kev logs -f` or retry with "
                "`kev down --force`."
            ),
        )

    _remove_state(port)
    return CliResult(
        summary={
            "command": "down",
            "status": "stopped",
            "port": port,
            "pid": pid,
            "kind": kind,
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
    managed: bool,
    kind: str | None = None,
    gui_info: dict[str, Any] | None = None,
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
    show_state = managed and state is not None
    pid = state.get("pid") if show_state else None
    started_at = (state or {}).get("started_at") if show_state else None
    preset = (state or {}).get("preset") if show_state else None
    log = Path(state["log_path"]) if show_state and state.get("log_path") else log_path(port)
    running_kind = kind if kind in _SERVER_KINDS else _state_kind(state)
    workspace = ((state or {}).get("workspace") if show_state else None) or (gui_info or {}).get(
        "workspace"
    )
    gui_url = None
    model = (state or {}).get("model") if show_state else None
    if running_kind == "gui":
        gui_url = ((state or {}).get("gui_url") if show_state else None) or (
            f"{_base_url(args.host, port)}/ui/"
        )
    return {
        "command": "status",
        "status": status,
        "port": port,
        "host": args.host,
        "url": _base_url(args.host, port),
        "kind": running_kind,
        "pid": pid,
        "uptime_seconds": _uptime_seconds(started_at),
        "managed": managed,
        "backend": (health or {}).get("backend")
        or ((state or {}).get("backend") if show_state else None),
        "mode": (health or {}).get("mode") or ((state or {}).get("mode") if show_state else None),
        "preset": preset,
        "workspace": workspace,
        "gui_url": gui_url,
        "model": model,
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
        "started_at": started_at,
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
    if summary.get("gui_url"):
        lines.append(f"GUI:     {summary['gui_url']}")
    if summary.get("workspace"):
        lines.append(f"Workspace: {summary['workspace']}")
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
    managed = _state_is_managed(state, port)
    gui_info = None
    if managed:
        kind = _state_kind(state)
    elif health is not None:
        kind, gui_info = _detect_unmanaged_kind(str(args.host), port, health)
    else:
        kind = "serve"
    metrics = probe_metrics(str(args.host), port) if health is not None else None
    hook = summarize_hook_status(read_hook_status())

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
        managed=managed,
        kind=kind,
        gui_info=gui_info,
    )
    return CliResult(summary=summary, exit_code=exit_code, text=_status_text(summary))


# ---------------------------------------------------------------------------
# `kev logs`
# ---------------------------------------------------------------------------


def _follow_file(path: Path, lines: int) -> None:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in deque(handle, maxlen=max(lines, 0)):
            print(line, end="")
        sys.stdout.flush()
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
    follow = bool(args.follow)
    summary: dict[str, Any] = {
        "command": "logs",
        "port": port,
        "log_path": str(path),
        "lines": int(args.lines),
        "follow": follow,
    }
    if follow and getattr(args, "json", False):
        summary["status"] = "error"
        summary["error"] = "--follow cannot be combined with --json"
        return CliResult(
            summary=summary,
            exit_code=1,
            text="Error: --follow cannot be combined with --json",
        )
    if not path.is_file():
        summary["status"] = "missing"
        return CliResult(
            summary=summary,
            exit_code=1,
            text=f"No log file for port {port} at {path}",
        )

    if follow:
        with contextlib.suppress(KeyboardInterrupt):
            _follow_file(path, int(args.lines))
        summary["status"] = "followed"
        return CliResult(summary=summary, exit_code=0, text="")

    text = _tail(path, int(args.lines))
    summary["status"] = "ok"
    summary["log"] = text
    return CliResult(summary=summary, exit_code=0, text=text)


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
    p_up.add_argument(
        "--gui",
        action="store_true",
        help="Start the management GUI and API (`kev gui`) in the background instead of `kev serve`",
    )
    p_up.add_argument("--preset", default=None, help="Official preset name (serve only)")
    p_up.add_argument(
        "--weights", default=None, help="Optional model.safetensors path (serve only)"
    )
    p_up.add_argument("--config", default=None, help="YAML ServeConfig path")
    p_up.add_argument(
        "--cache-dir", default=None, help="Override preset cache directory (serve only)"
    )
    p_up.add_argument(
        "--backend",
        choices=["auto", "mlx", "torch", "heuristic"],
        default=None,
        help=(
            "Inference backend; 'heuristic' cannot be combined with --gui "
            "(default: auto with --preset/--weights/--model, else from --config or heuristic)"
        ),
    )
    p_up.add_argument(
        "--mode",
        choices=["active", "shadow"],
        default=None,
        help=(
            "active: apply span selection, guard, and soft nudges; shadow: log only "
            "without intervening (default: active, or from --config without --preset)"
        ),
    )
    p_up.add_argument(
        "--workspace",
        default=None,
        help="GUI workspace root for datasets/models/jobs (requires --gui)",
    )
    p_up.add_argument(
        "--model",
        default=None,
        help="GUI startup model id, e.g. 'preset:qwen3-0.6b' (requires --gui)",
    )
    p_up.add_argument(
        "--presets-dir", default=None, help="GUI read-only pretrained presets dir (requires --gui)"
    )
    p_up.add_argument(
        "--configs-dir", default=None, help="GUI training config presets dir (requires --gui)"
    )
    p_up.add_argument(
        "--allow-host",
        action="append",
        default=None,
        help="Extra Host header accepted for GUI mutating requests (repeatable, requires --gui)",
    )
    p_up.add_argument(
        "--max-upload-mb",
        type=float,
        default=None,
        help="GUI upload limit in MiB (default 64, requires --gui)",
    )
    p_up.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host address for the background server (default: %(default)s)",
    )
    p_up.add_argument(
        "--port",
        type=int,
        default=8081,
        help="TCP port for the background server and state/log files (default: %(default)s)",
    )
    p_up.add_argument(
        "--wait-timeout",
        type=float,
        default=180.0,
        help=(
            "Seconds to wait for /v1/kev/health before timing out; ignored with "
            "--no-wait (default: %(default)g)"
        ),
    )
    p_up.add_argument("--no-wait", action="store_true", help="Return without waiting for health")
    p_up.set_defaults(daemon_handler=cmd_up)

    p_down = subparsers.add_parser(
        "down", parents=[common], help="Stop a server started with `kev up`"
    )
    p_down.add_argument(
        "--port",
        type=int,
        default=8081,
        help="TCP port of the managed server to stop (default: %(default)s)",
    )
    p_down.add_argument(
        "--timeout",
        type=float,
        default=10.0,
        help=(
            "Seconds to wait after SIGTERM before escalating to SIGKILL; ignored "
            "with --force (default: %(default)g)"
        ),
    )
    p_down.add_argument("--force", action="store_true", help="Use SIGKILL immediately")
    p_down.set_defaults(daemon_handler=cmd_down)

    p_status = subparsers.add_parser(
        "status", parents=[common], help="Show server status and serving telemetry"
    )
    p_status.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host to probe for /v1/kev/health and /v1/kev/metrics (default: %(default)s)",
    )
    p_status.add_argument(
        "--port",
        type=int,
        default=8081,
        help="TCP port of the server to inspect (default: %(default)s)",
    )
    p_status.set_defaults(daemon_handler=cmd_status)

    p_logs = subparsers.add_parser("logs", parents=[common], help="Show the server log file")
    p_logs.add_argument(
        "--port",
        type=int,
        default=8081,
        help="TCP port identifying the server log file (default: %(default)s)",
    )
    p_logs.add_argument(
        "--lines",
        type=int,
        default=50,
        help="Number of trailing log lines to display (default: %(default)s)",
    )
    p_logs.add_argument("-f", "--follow", action="store_true", help="Follow the log in real time")
    p_logs.set_defaults(daemon_handler=cmd_logs)

    return {"up": cmd_up, "down": cmd_down, "status": cmd_status, "logs": cmd_logs}
