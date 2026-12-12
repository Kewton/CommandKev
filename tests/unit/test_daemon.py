"""Unit tests for the server daemon lifecycle handlers (`daemon.py`)."""

from __future__ import annotations

import argparse
import contextlib
import http.client
import json
import os
import stat
import subprocess
import threading
import urllib.request
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from commandkev import daemon
from commandkev.cli_result import CliResult
from commandkev.deps import MissingDependencyError


@pytest.fixture(autouse=True)
def _isolated_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COMMANDKEV_STATE_DIR", str(tmp_path))
    daemon._LAUNCHED.clear()
    yield
    daemon._LAUNCHED.clear()


@pytest.fixture(autouse=True)
def _forbid_real_processes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail loudly if a unit test tries to spawn a real server."""

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("unit tests must not launch real processes")

    monkeypatch.setattr(daemon.subprocess, "Popen", fail)


class FakeProc:
    def __init__(self, pid: int = 4242, returncode: int | None = None) -> None:
        self.pid = pid
        self.returncode = returncode

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        return 0 if self.returncode is None else self.returncode


def _up_args(**overrides: Any) -> argparse.Namespace:
    values: dict[str, Any] = {
        "preset": None,
        "weights": None,
        "config": None,
        "cache_dir": None,
        "backend": None,
        "mode": None,
        "host": "127.0.0.1",
        "port": 8081,
        "wait_timeout": 5.0,
        "no_wait": False,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def _down_args(**overrides: Any) -> argparse.Namespace:
    values = {"port": 8081, "timeout": 1.0, "force": False}
    values.update(overrides)
    return argparse.Namespace(**values)


def _status_args(**overrides: Any) -> argparse.Namespace:
    values = {"host": "127.0.0.1", "port": 8081}
    values.update(overrides)
    return argparse.Namespace(**values)


def _logs_args(**overrides: Any) -> argparse.Namespace:
    values = {"port": 8081, "lines": 10, "follow": False}
    values.update(overrides)
    return argparse.Namespace(**values)


def _health(**overrides: Any) -> dict[str, Any]:
    data = {
        "status": "ok",
        "version": "0.2.0",
        "backend": "heuristic",
        "mode": "active",
        "loaded_heads": [],
        "active_sessions": 0,
        "backbone_id": "dummy-hash-64",
    }
    data.update(overrides)
    return data


def _write_state(port: int = 8081, **overrides: Any) -> dict[str, Any]:
    payload = {
        "pid": 4242,
        "port": port,
        "host": "127.0.0.1",
        "preset": None,
        "mode": "active",
        "backend": "heuristic",
        "started_at": "2026-12-11T00:00:00+00:00",
        "log_path": str(daemon.log_path(port)),
        "cmdline": ["python", "-m", "commandkev.cli", "serve"],
    }
    payload.update(overrides)
    daemon._write_state(port, payload)
    return payload


def _mark_managed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(daemon, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(daemon, "_is_commandkev_process", lambda pid: True)


def _write_hook(state_dir: Path, status: str, failures: int) -> None:
    payload = {
        "schema_version": 1,
        "status": status,
        "base_url": "http://127.0.0.1:8081",
        "consecutive_failures": failures,
        "last_ok_at": None,
        "last_error_at": None,
        "last_error": None,
        "updated_at": "2026-12-11T00:00:00Z",
    }
    (state_dir / "hook_last_status.json").write_text(json.dumps(payload), encoding="utf-8")


@contextlib.contextmanager
def _json_server(payload: dict[str, Any]) -> Iterator[SimpleNamespace]:
    paths: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - http.server naming
            paths.append(self.path)
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - base signature
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield SimpleNamespace(port=int(server.server_address[1]), paths=paths)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@contextlib.contextmanager
def _recording_proxy() -> Iterator[SimpleNamespace]:
    hits: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - http.server naming
            hits.append(self.path)
            self.send_error(502)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - base signature
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield SimpleNamespace(port=int(server.server_address[1]), hits=hits)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _point_proxies_at(monkeypatch: pytest.MonkeyPatch, proxy_url: str) -> None:
    for variable in (
        "HTTP_PROXY",
        "http_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
    ):
        monkeypatch.setenv(variable, proxy_url)
    for variable in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(variable, raising=False)


# ---------------------------------------------------------------------------
# Paths, probes, state files
# ---------------------------------------------------------------------------


def test_base_url_normalizes_wildcard_hosts() -> None:
    assert daemon._base_url("0.0.0.0", 8081) == "http://127.0.0.1:8081"
    assert daemon._base_url("::", 8081) == "http://127.0.0.1:8081"
    assert daemon._base_url("::1", 8081) == "http://[::1]:8081"


def test_probe_health_uses_normalized_host(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def fake_get(url: str) -> dict[str, Any]:
        seen.append(url)
        return _health()

    monkeypatch.setattr(daemon, "_http_get_json", fake_get)
    assert daemon.probe_health("0.0.0.0", 8081) is not None
    assert seen == ["http://127.0.0.1:8081/v1/kev/health"]


def test_probe_health_rejects_non_commandkev_payloads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(daemon, "_http_get_json", lambda url: {"hello": "world"})
    assert daemon.probe_health("127.0.0.1", 8081) is None


def test_http_get_json_builds_a_proxy_bypassing_opener(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class FakeOpener:
        def open(self, url: str, timeout: float | None = None) -> Any:
            captured["url"] = url
            captured["timeout"] = timeout
            raise OSError("stop")

    def fake_build_opener(*handlers: Any) -> FakeOpener:
        captured["handlers"] = handlers
        return FakeOpener()

    monkeypatch.setattr(daemon.urllib.request, "build_opener", fake_build_opener)

    assert daemon._http_get_json("http://127.0.0.1:8081/v1/kev/health") is None
    assert captured["url"] == "http://127.0.0.1:8081/v1/kev/health"
    assert captured["timeout"] == daemon.PROBE_TIMEOUT
    handlers = captured["handlers"]
    assert len(handlers) == 1
    assert isinstance(handlers[0], urllib.request.ProxyHandler)
    assert handlers[0].proxies == {}


def test_http_get_json_returns_none_on_http_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeOpener:
        def open(self, url: str, timeout: float | None = None) -> Any:
            raise http.client.HTTPException("bad status line")

    monkeypatch.setattr(daemon.urllib.request, "build_opener", lambda *handlers: FakeOpener())

    assert daemon._http_get_json("http://127.0.0.1:8081/v1/kev/health") is None


def test_probes_ignore_http_proxy_for_loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _health()
    with _json_server(payload) as target, _recording_proxy() as proxy:
        _point_proxies_at(monkeypatch, f"http://127.0.0.1:{proxy.port}")

        assert daemon.probe_health("127.0.0.1", target.port) == payload
        assert daemon.probe_metrics("127.0.0.1", target.port) == payload

    assert target.paths == ["/v1/kev/health", "/v1/kev/metrics"]
    assert proxy.hits == []


@pytest.mark.parametrize(("command", "expected_exit"), [("up", 0), ("status", 0), ("down", 1)])
def test_json_and_result_json_match_with_http_proxy(
    command: str,
    expected_exit: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from commandkev import cli

    with _json_server(_health()) as target, _recording_proxy() as proxy:
        _point_proxies_at(monkeypatch, f"http://127.0.0.1:{proxy.port}")
        result_path = tmp_path / f"{command}.json"

        exit_code = cli.main(
            [command, "--port", str(target.port), "--json", "--result-json", str(result_path)]
        )
        printed = json.loads(capsys.readouterr().out)

    assert exit_code == expected_exit
    assert printed == json.loads(result_path.read_text(encoding="utf-8"))
    assert proxy.hits == []


def test_write_state_is_owner_only_and_round_trips() -> None:
    _write_state(port=9099)
    path = daemon.state_path(9099)
    assert path.is_file()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    loaded = daemon.read_server_state(9099)
    assert loaded is not None
    assert loaded["pid"] == 4242


def test_read_server_state_rejects_malformed_files() -> None:
    path = daemon.state_path(8081)
    path.write_text("{not json", encoding="utf-8")
    assert daemon.read_server_state(8081) is None

    path.write_text(json.dumps({"pid": "abc"}), encoding="utf-8")
    assert daemon.read_server_state(8081) is None


def test_remove_state_if_pid_only_removes_matching_pid() -> None:
    _write_state(port=8081, pid=1111)

    daemon._remove_state_if_pid(8081, 2222)
    assert daemon.read_server_state(8081) is not None

    daemon._remove_state_if_pid(8081, 1111)
    assert daemon.read_server_state(8081) is None


def test_update_state_from_health_persists_actual_mode_and_backend() -> None:
    _write_state(port=8081, mode="shadow", backend="auto")
    state = daemon._update_state_from_health(8081, _health(mode="active", backend="heuristic"))
    assert state is not None
    assert state["mode"] == "active"
    assert state["backend"] == "heuristic"
    assert daemon.read_server_state(8081) == state


# ---------------------------------------------------------------------------
# Process inspection
# ---------------------------------------------------------------------------


def test_process_cmdline_reads_ps_output(monkeypatch: pytest.MonkeyPatch) -> None:
    completed = subprocess.CompletedProcess(
        ["ps"], 0, "python -m commandkev.cli serve --port 8081\n", ""
    )
    monkeypatch.setattr(daemon.subprocess, "run", lambda *a, **k: completed)
    assert daemon._process_cmdline(123) == "python -m commandkev.cli serve --port 8081"


def test_process_cmdline_falls_back_to_proc(monkeypatch: pytest.MonkeyPatch) -> None:
    failed = subprocess.CompletedProcess(["ps"], 1, "", "no such process")
    monkeypatch.setattr(daemon.subprocess, "run", lambda *a, **k: failed)

    class FakePath:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def read_bytes(self) -> bytes:
            return b"python\x00-m\x00commandkev.cli\x00serve\x00"

    monkeypatch.setattr(daemon, "Path", FakePath)
    assert daemon._process_cmdline(123) == "python -m commandkev.cli serve"


def test_process_cmdline_returns_none_when_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: Any, **kwargs: Any) -> Any:
        raise OSError("ps unavailable")

    monkeypatch.setattr(daemon.subprocess, "run", boom)

    class FakePath:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def read_bytes(self) -> bytes:
            raise OSError("no proc")

    monkeypatch.setattr(daemon, "Path", FakePath)
    assert daemon._process_cmdline(123) is None


@pytest.mark.parametrize(
    ("cmdline", "expected"),
    [
        ("python -m commandkev.cli serve --port 8081", True),
        ("/opt/venv/bin/kev serve --port 8081", True),
        ("/repo/commandkev/.venv/bin/kev serve --port 8081", True),
        ("/repo/commandkev/.venv/bin/mkdocs serve --port 8081", False),
        ("python -m commandkev.cli_extra serve", False),
        ("python -m commandkev serve", False),
        ("/usr/bin/kevx serve", False),
        ("python .claude/hooks/kev_hook.py post", False),
        ("python -m commandkev.cli status", False),
        ("python -m someother serve", False),
        ("kev up", False),
        ("", False),
        (None, False),
    ],
)
def test_is_commandkev_process_requires_serve(
    cmdline: str | None, expected: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(daemon, "_process_cmdline", lambda pid: cmdline)
    assert daemon._is_commandkev_process(1234) is expected


def test_state_is_managed_requires_matching_port(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(daemon, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(daemon, "_is_commandkev_process", lambda pid: True)

    assert daemon._state_is_managed({"pid": 4242, "port": 9999}, 8081) is False
    assert daemon._state_is_managed({"pid": 4242, "port": 8081}, 8081) is True


def test_terminate_reports_permission_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def deny(pid: int, sig: int) -> None:
        raise PermissionError("denied")

    monkeypatch.setattr(daemon.os, "kill", deny)
    assert daemon._terminate(4242, force=True) is False


def test_stop_process_escalates_term_then_kill(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[bool] = []
    alive = {"value": True}

    def fake_terminate(pid: int, *, force: bool) -> bool:
        calls.append(force)
        if force:
            alive["value"] = False
        return True

    monkeypatch.setattr(daemon, "_terminate", fake_terminate)
    monkeypatch.setattr(daemon, "_pid_alive", lambda pid: alive["value"])

    outcome, still_running = daemon._stop_process(4242, 0.0, force=False)

    assert calls == [False, True]
    assert outcome == "killed"
    assert still_running is False


def test_stop_process_force_skips_term(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[bool] = []
    monkeypatch.setattr(daemon, "_terminate", lambda pid, *, force: calls.append(force) or True)
    monkeypatch.setattr(daemon, "_pid_alive", lambda pid: False)
    monkeypatch.setattr(daemon, "_reap", lambda *a, **k: None)

    outcome, still_running = daemon._stop_process(4242, 10.0, force=True)

    assert calls == [True]
    assert outcome == "killed"
    assert still_running is False


def test_stop_process_reports_survivor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(daemon, "_terminate", lambda pid, *, force: True)
    monkeypatch.setattr(daemon, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(daemon, "_reap", lambda *a, **k: None)

    outcome, still_running = daemon._stop_process(4242, 0.0, force=True)

    assert outcome == "killed"
    assert still_running is True


def test_stop_process_stops_when_initial_signal_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[bool] = []
    monkeypatch.setattr(daemon, "_terminate", lambda pid, *, force: calls.append(force) or False)
    monkeypatch.setattr(daemon, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(daemon, "_reap", lambda *a, **k: None)

    outcome, still_running = daemon._stop_process(4242, 10.0, force=False)

    assert calls == [False]
    assert outcome == "signal_failed"
    assert still_running is True


def test_stop_process_stops_when_escalation_signal_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[bool] = []
    monkeypatch.setattr(
        daemon, "_terminate", lambda pid, *, force: calls.append(force) or not force
    )
    monkeypatch.setattr(daemon, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(daemon, "_reap", lambda *a, **k: None)

    outcome, still_running = daemon._stop_process(4242, 0.0, force=False)

    assert calls == [False, True]
    assert outcome == "signal_failed"
    assert still_running is True


# ---------------------------------------------------------------------------
# `kev up`
# ---------------------------------------------------------------------------


def test_up_is_idempotent_when_server_is_running(monkeypatch: pytest.MonkeyPatch) -> None:
    _write_state(port=8081, pid=4242, preset="qwen3-0.6b")
    _mark_managed(monkeypatch)
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: _health())

    result = daemon.cmd_up(_up_args(preset="qwen3-0.6b"))

    assert result.exit_code == 0
    assert result.summary["status"] == "running"
    assert result.summary["pid"] == 4242
    assert result.summary["warnings"] == []


def test_up_warns_when_running_preset_differs(monkeypatch: pytest.MonkeyPatch) -> None:
    _write_state(port=8081, pid=4242, preset="qwen3-0.6b")
    _mark_managed(monkeypatch)
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: _health())

    result = daemon.cmd_up(_up_args(preset="qwen3.5-4b"))

    assert result.exit_code == 0
    assert result.summary["warnings"]
    assert "kev down" in result.summary["warnings"][0]


def test_up_warns_when_running_server_has_no_preset(monkeypatch: pytest.MonkeyPatch) -> None:
    _write_state(port=8081, pid=4242, preset=None)
    _mark_managed(monkeypatch)
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: _health())

    result = daemon.cmd_up(_up_args(preset="qwen3-0.6b"))

    assert result.exit_code == 0
    assert result.summary["preset"] is None
    assert any("no preset" in warning for warning in result.summary["warnings"])


def test_up_unmanaged_warns_on_mode_and_keeps_preset_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: _health(mode="shadow"))
    monkeypatch.setattr(daemon, "probe_gui_info", lambda host, port: None)

    result = daemon.cmd_up(_up_args(preset="qwen3-0.6b", mode="active"))

    assert result.exit_code == 0
    assert result.summary["status"] == "running (unmanaged)"
    assert result.summary["preset"] is None
    assert any("mode 'shadow'" in warning for warning in result.summary["warnings"])
    assert "WARNING:" in (result.text or "")


def test_up_starting_timeout_includes_warnings_in_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_state(port=8081, pid=4242, mode="shadow")
    _mark_managed(monkeypatch)
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: None)
    monkeypatch.setattr(daemon, "_wait_until_healthy", lambda *a, **k: (None, False))

    result = daemon.cmd_up(_up_args(mode="active", wait_timeout=0.0))

    assert result.exit_code == 1
    assert result.summary["status"] == "starting"
    assert result.summary["warnings"]
    assert "WARNING:" in (result.text or "")
    assert "mode 'shadow'" in (result.text or "")


def test_up_recomputes_warnings_after_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    _write_state(port=8081, pid=4242, mode="shadow")
    _mark_managed(monkeypatch)
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: None)
    monkeypatch.setattr(
        daemon, "_wait_until_healthy", lambda *a, **k: (_health(mode="active"), False)
    )

    result = daemon.cmd_up(_up_args(mode="shadow"))

    assert result.exit_code == 0
    assert any("mode 'active'" in warning for warning in result.summary["warnings"])
    state = daemon.read_server_state(8081)
    assert state is not None
    assert state["mode"] == "active"


def test_up_fails_without_overwriting_state_when_port_is_busy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_state(port=8081, pid=999999)
    before = daemon.state_path(8081).read_text(encoding="utf-8")
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: None)
    monkeypatch.setattr(daemon, "_pid_alive", lambda pid: False)
    monkeypatch.setattr(daemon, "_is_commandkev_process", lambda pid: False)
    monkeypatch.setattr(daemon, "_port_in_use", lambda host, port: True)

    result = daemon.cmd_up(_up_args())

    assert result.exit_code == 1
    assert "already in use by another process" in (result.text or "")
    assert daemon.state_path(8081).read_text(encoding="utf-8") == before


def test_up_rejects_preset_and_weights_together(monkeypatch: pytest.MonkeyPatch) -> None:
    result = daemon.cmd_up(_up_args(preset="qwen3-0.6b", weights="model.safetensors"))
    assert result.exit_code == 1
    assert "either --preset or --weights" in (result.text or "")


def test_up_returns_install_hint_without_spawning_when_server_extra_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: None)
    monkeypatch.setattr(daemon, "_port_in_use", lambda host, port: False)

    def fake_require(module: str, *, purpose: str, extra: str | None = None) -> Any:
        raise MissingDependencyError(module, purpose=purpose, extra=extra)

    monkeypatch.setattr(daemon, "require_dependency", fake_require)

    def fail_spawn(args: argparse.Namespace) -> Any:
        raise AssertionError("spawn must not be called when server extras are missing")

    monkeypatch.setattr(daemon, "_spawn_server", fail_spawn)

    result = daemon.cmd_up(_up_args())

    assert result.exit_code == 1
    assert "Missing optional dependency" in (result.text or "")
    assert daemon.read_server_state(8081) is None


def test_up_keeps_stale_state_when_server_extra_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_state(port=8081, pid=999999)
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: None)
    monkeypatch.setattr(daemon, "_pid_alive", lambda pid: False)
    monkeypatch.setattr(daemon, "_is_commandkev_process", lambda pid: False)
    monkeypatch.setattr(daemon, "_port_in_use", lambda host, port: False)

    def fake_require(module: str, *, purpose: str, extra: str | None = None) -> Any:
        raise MissingDependencyError(module, purpose=purpose, extra=extra)

    monkeypatch.setattr(daemon, "require_dependency", fake_require)

    def fail_spawn(args: argparse.Namespace) -> Any:
        raise AssertionError("spawn must not be called")

    monkeypatch.setattr(daemon, "_spawn_server", fail_spawn)

    result = daemon.cmd_up(_up_args())

    assert result.exit_code == 1
    assert daemon.read_server_state(8081) is not None


def test_up_reports_early_crash_with_log_tail(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: None)
    monkeypatch.setattr(daemon, "_port_in_use", lambda host, port: False)
    monkeypatch.setattr(daemon, "_check_server_extra", lambda: None)
    log = daemon.log_path(8081)
    log.write_text("line1\nline2\nline3\n", encoding="utf-8")
    proc = FakeProc(pid=5151, returncode=2)
    monkeypatch.setattr(daemon, "_spawn_server", lambda args: (proc, log))

    result = daemon.cmd_up(_up_args())

    assert result.exit_code == 1
    assert result.summary["status"] == "error"
    assert result.summary["log_tail"] == ["line1", "line2", "line3"]
    assert "line3" in (result.text or "")
    assert daemon.read_server_state(8081) is None


def test_up_timeout_does_not_kill_and_shows_next_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: None)
    monkeypatch.setattr(daemon, "_port_in_use", lambda host, port: False)
    monkeypatch.setattr(daemon, "_check_server_extra", lambda: None)
    log = daemon.log_path(8081)
    log.write_text("loading\n", encoding="utf-8")
    proc = FakeProc(pid=6161, returncode=None)
    monkeypatch.setattr(daemon, "_spawn_server", lambda args: (proc, log))
    monkeypatch.setattr(daemon, "_wait_until_healthy", lambda *a, **k: (None, False))

    def fail_terminate(pid: int, *, force: bool) -> bool:
        raise AssertionError("timeout must not kill the child")

    monkeypatch.setattr(daemon, "_terminate", fail_terminate)

    result = daemon.cmd_up(_up_args(wait_timeout=0.0))

    assert result.exit_code == 1
    text = result.text or ""
    assert "kev logs -f" in text
    assert "kev status" in text
    assert "kev down" in text
    assert daemon.read_server_state(8081) is not None


def test_up_waiting_for_external_start_fails_when_pid_dies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_state(port=8081, pid=4242)
    _mark_managed(monkeypatch)
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: None)
    monkeypatch.setattr(daemon, "_LAUNCHED", {})
    alive = {"value": True}
    original_wait = daemon._wait_until_healthy

    def fake_wait(host: str, port: int, timeout: float, *, proc: Any, pid: int, **kwargs: Any):
        alive["value"] = False
        return original_wait(host, port, timeout, proc=proc, pid=pid, quiet=True, interval=0.01)

    monkeypatch.setattr(daemon, "_wait_until_healthy", fake_wait)
    monkeypatch.setattr(daemon, "_pid_alive", lambda pid: alive["value"])

    result = daemon.cmd_up(_up_args(wait_timeout=1.0))

    assert result.exit_code == 1
    assert result.summary["status"] == "error"


def test_up_recovers_stale_state_and_spawns(monkeypatch: pytest.MonkeyPatch) -> None:
    _write_state(port=8081, pid=999999)
    monkeypatch.setattr(daemon, "_pid_alive", lambda pid: False)
    monkeypatch.setattr(daemon, "_is_commandkev_process", lambda pid: False)
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: None)
    monkeypatch.setattr(daemon, "_port_in_use", lambda host, port: False)
    monkeypatch.setattr(daemon, "_check_server_extra", lambda: None)
    log = daemon.log_path(8081)
    proc = FakeProc(pid=7171, returncode=None)
    monkeypatch.setattr(daemon, "_spawn_server", lambda args: (proc, log))
    monkeypatch.setattr(
        daemon, "_wait_until_healthy", lambda *a, **k: (_health(backend="heuristic"), False)
    )

    result = daemon.cmd_up(_up_args(backend="heuristic"))

    assert result.exit_code == 0
    state = daemon.read_server_state(8081)
    assert state is not None
    assert state["pid"] == 7171


# ---------------------------------------------------------------------------
# `kev down`
# ---------------------------------------------------------------------------


def test_down_is_idempotent_when_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: None)
    result = daemon.cmd_down(_down_args())
    assert result.exit_code == 0
    assert result.summary["status"] == "stopped"


def test_down_does_not_kill_unmanaged_server(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: _health())

    def fail_terminate(pid: int, *, force: bool) -> bool:
        raise AssertionError("unmanaged server must not be killed")

    monkeypatch.setattr(daemon, "_terminate", fail_terminate)

    result = daemon.cmd_down(_down_args())
    assert result.exit_code == 1
    assert result.summary["status"] == "unmanaged"


def test_down_recovers_stale_state_without_killing(monkeypatch: pytest.MonkeyPatch) -> None:
    _write_state(port=8081, pid=999999)
    monkeypatch.setattr(daemon, "_pid_alive", lambda pid: False)
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: None)

    def fail_terminate(pid: int, *, force: bool) -> bool:
        raise AssertionError("dead pid must not be signalled")

    monkeypatch.setattr(daemon, "_terminate", fail_terminate)

    result = daemon.cmd_down(_down_args())
    assert result.exit_code == 0
    assert daemon.read_server_state(8081) is None


def test_down_reports_unmanaged_after_cleaning_stale_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_state(port=8081, pid=999999)
    monkeypatch.setattr(daemon, "_pid_alive", lambda pid: False)
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: _health())

    result = daemon.cmd_down(_down_args())

    assert result.exit_code == 1
    assert result.summary["status"] == "unmanaged"
    assert daemon.read_server_state(8081) is None


def test_down_refuses_pid_reused_by_another_process(monkeypatch: pytest.MonkeyPatch) -> None:
    _write_state(port=8081, pid=4242)
    monkeypatch.setattr(daemon, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(daemon, "_is_commandkev_process", lambda pid: False)
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: None)

    def fail_terminate(pid: int, *, force: bool) -> bool:
        raise AssertionError("non-CommandKev pid must not be signalled")

    monkeypatch.setattr(daemon, "_terminate", fail_terminate)

    result = daemon.cmd_down(_down_args())
    assert result.exit_code == 0
    assert daemon.read_server_state(8081) is None


def test_down_does_not_signal_when_state_port_mismatches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    daemon._write_state(
        8081,
        {
            "pid": 4242,
            "port": 9999,
            "host": "127.0.0.1",
            "preset": None,
            "mode": "active",
            "backend": "heuristic",
            "started_at": "2026-12-11T00:00:00+00:00",
            "log_path": str(daemon.log_path(8081)),
            "cmdline": ["python", "-m", "commandkev.cli", "serve"],
        },
    )
    monkeypatch.setattr(daemon, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(daemon, "_is_commandkev_process", lambda pid: True)
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: None)

    def fail_terminate(pid: int, *, force: bool) -> bool:
        raise AssertionError("state port mismatch must not be signalled")

    monkeypatch.setattr(daemon, "_terminate", fail_terminate)

    result = daemon.cmd_down(_down_args(port=8081))

    assert result.exit_code == 0
    assert result.summary["status"] == "stopped"
    assert daemon.read_server_state(8081) is None


def test_down_keeps_state_when_process_survives(monkeypatch: pytest.MonkeyPatch) -> None:
    _write_state(port=8081, pid=4242)
    _mark_managed(monkeypatch)
    monkeypatch.setattr(daemon, "_stop_process", lambda *a, **k: ("killed", True))

    result = daemon.cmd_down(_down_args())

    assert result.exit_code == 1
    assert result.summary["status"] == "error"
    assert "still running" in (result.summary.get("error") or "")
    assert daemon.read_server_state(8081) is not None


# ---------------------------------------------------------------------------
# `kev status`
# ---------------------------------------------------------------------------


def test_status_running_unmanaged(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: _health())
    monkeypatch.setattr(daemon, "probe_metrics", lambda host, port: None)
    monkeypatch.setattr(daemon, "probe_gui_info", lambda host, port: None)
    monkeypatch.setattr(daemon, "_pid_alive", lambda pid: False)
    monkeypatch.setattr(daemon, "_is_commandkev_process", lambda pid: False)

    result = daemon.cmd_status(_status_args())

    assert result.exit_code == 0
    assert result.summary["status"] == "running (unmanaged)"
    assert result.summary["managed"] is False
    assert result.summary["preset"] is None
    assert result.summary["pid"] is None


def test_status_stale_is_read_only_and_hides_stale_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_state(port=8081, pid=999999, preset="qwen3-0.6b")
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: None)
    monkeypatch.setattr(daemon, "_pid_alive", lambda pid: False)
    monkeypatch.setattr(daemon, "_is_commandkev_process", lambda pid: False)

    result = daemon.cmd_status(_status_args())

    assert result.exit_code == 1
    assert result.summary["status"] == "stale"
    assert result.summary["pid"] is None
    assert result.summary["uptime_seconds"] is None
    assert result.summary["preset"] is None
    assert daemon.read_server_state(8081) is not None


def test_status_starting(monkeypatch: pytest.MonkeyPatch) -> None:
    _write_state(port=8081, pid=4242)
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: None)
    _mark_managed(monkeypatch)

    result = daemon.cmd_status(_status_args())

    assert result.exit_code == 1
    assert result.summary["status"] == "starting"


def test_status_events_only_does_not_divide_by_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    _write_state(port=8081, pid=4242)
    _mark_managed(monkeypatch)
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: _health(active_sessions=1))
    metrics = {
        "kev_requests": 3,
        "kev_score_spans_requests": 0,
        "kev_event_requests": 3,
        "kev_guard_requests": 0,
        "kev_fallbacks": 0,
        "tokens_in": 0,
        "tokens_out": 0,
        "guard_triggers": 0,
        "advisory_semantic_repeat": 0,
        "advisory_stagnation": 0,
        "kev_latency_p50_ms": 0.0,
        "kev_latency_p95_ms": 0.0,
    }
    monkeypatch.setattr(daemon, "probe_metrics", lambda host, port: metrics)

    result = daemon.cmd_status(_status_args())

    assert result.exit_code == 0
    summary = result.summary
    assert summary["requests"]["events"] == 3
    assert summary["active_sessions"] == 1
    assert summary["tokens"]["savings_ratio"] == daemon.NO_SAVINGS_MESSAGE
    assert summary["tokens"]["savings_percent"] == daemon.NO_SAVINGS_MESSAGE
    assert "events=3" in (result.text or "")
    assert daemon.NO_SAVINGS_MESSAGE in (result.text or "")


def test_status_running_with_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    _write_state(port=8081, pid=4242, preset="qwen3-0.6b")
    _mark_managed(monkeypatch)
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: _health())
    monkeypatch.setattr(
        daemon,
        "probe_metrics",
        lambda host, port: {
            "kev_requests": 4,
            "kev_score_spans_requests": 2,
            "kev_event_requests": 1,
            "kev_guard_requests": 1,
            "kev_fallbacks": 1,
            "tokens_in": 1000,
            "tokens_out": 400,
            "guard_triggers": 2,
            "advisory_semantic_repeat": 1,
            "advisory_stagnation": 2,
            "kev_latency_p50_ms": 1.5,
            "kev_latency_p95_ms": 2.5,
        },
    )

    result = daemon.cmd_status(_status_args())

    assert result.exit_code == 0
    summary = result.summary
    assert summary["tokens"]["saved"] == 600
    assert summary["tokens"]["savings_percent"] == 60.0
    assert summary["fallbacks"]["rate"] == 0.25
    assert summary["advisory_stagnation"] == 2
    text = result.text or ""
    assert "1000 -> 400 tokens" in text
    assert "p50=1.5ms" in text


def test_status_uses_normalized_probe_host(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def fake_get(url: str) -> dict[str, Any] | None:
        seen.append(url)
        return None

    monkeypatch.setattr(daemon, "_http_get_json", fake_get)
    daemon.cmd_status(_status_args(host="0.0.0.0"))
    assert seen == ["http://127.0.0.1:8081/v1/kev/health"]


def test_status_stopped_returns_one_with_start_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: None)

    result = daemon.cmd_status(_status_args())

    assert result.exit_code == 1
    assert result.summary["status"] == "stopped"
    assert "kev up --preset qwen3-0.6b" in (result.text or "")


def test_status_shows_hook_ok(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_hook(tmp_path, "ok", 0)
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: None)

    result = daemon.cmd_status(_status_args())

    assert "CommandKev hook is reachable." in (result.text or "")


def test_status_shows_hook_unreachable_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_hook(tmp_path, "unreachable", 3)
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: None)

    result = daemon.cmd_status(_status_args())

    assert "could not reach the server" in (result.text or "")
    assert result.summary["hook"]["level"] == "warn"


# ---------------------------------------------------------------------------
# `kev logs`
# ---------------------------------------------------------------------------


def test_logs_missing_file_returns_error() -> None:
    result = daemon.cmd_logs(_logs_args(lines=5))
    assert result.exit_code == 1
    assert result.summary["status"] == "missing"


def test_logs_tail_limits_lines_and_includes_body_in_summary() -> None:
    log = daemon.log_path(8081)
    log.write_text("\n".join(f"line{i}" for i in range(20)) + "\n", encoding="utf-8")

    result = daemon.cmd_logs(_logs_args(lines=3))

    assert result.exit_code == 0
    assert result.text == "line17\nline18\nline19\n"
    assert result.summary["log"] == result.text


def test_logs_follow_stops_on_keyboard_interrupt(monkeypatch: pytest.MonkeyPatch) -> None:
    log = daemon.log_path(8081)
    log.write_text("x\n", encoding="utf-8")

    def interrupt(path: Path, lines: int) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(daemon, "_follow_file", interrupt)

    result = daemon.cmd_logs(_logs_args(follow=True))

    assert result.exit_code == 0
    assert result.summary["status"] == "followed"


def test_logs_follow_with_json_is_explicit_error() -> None:
    log = daemon.log_path(8081)
    log.write_text("x\n", encoding="utf-8")

    result = daemon.cmd_logs(_logs_args(follow=True, json=True))

    assert result.exit_code == 1
    assert result.summary["status"] == "error"
    assert "cannot be combined" in (result.text or "")


def test_prepare_log_rotates_oversized_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(daemon, "MAX_LOG_BYTES", 4)
    log = daemon.log_path(8081)
    log.write_text("older-content", encoding="utf-8")

    path, fd = daemon._prepare_log(8081)
    os.close(fd)

    assert path == log
    assert log.is_file()
    assert log.with_name(f"{log.name}.1").read_text(encoding="utf-8") == "older-content"


# ---------------------------------------------------------------------------
# Output discipline and JSON output contract
# ---------------------------------------------------------------------------


def _configured_handler(
    handler_name: str, monkeypatch: pytest.MonkeyPatch
) -> tuple[CliResult, argparse.Namespace]:
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: None)
    monkeypatch.setattr(daemon, "probe_metrics", lambda host, port: None)
    monkeypatch.setattr(daemon, "_pid_alive", lambda pid: False)
    monkeypatch.setattr(daemon, "_is_commandkev_process", lambda pid: False)
    monkeypatch.setattr(daemon, "_port_in_use", lambda host, port: False)
    monkeypatch.setattr(daemon, "_check_server_extra", lambda: None)
    log = daemon.log_path(8081)
    log.write_text("server log\n", encoding="utf-8")
    proc = FakeProc(pid=8800, returncode=None)
    monkeypatch.setattr(daemon, "_spawn_server", lambda args: (proc, log))
    monkeypatch.setattr(daemon, "_wait_until_healthy", lambda *a, **k: (None, False))
    args = {
        "cmd_up": _up_args(no_wait=True),
        "cmd_down": _down_args(),
        "cmd_status": _status_args(),
        "cmd_logs": _logs_args(),
    }[handler_name]
    return getattr(daemon, handler_name)(args), args


@pytest.mark.parametrize("handler_name", ["cmd_up", "cmd_down", "cmd_status", "cmd_logs"])
def test_handler_summaries_are_json_serializable(
    handler_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _ = _configured_handler(handler_name, monkeypatch)

    assert isinstance(result, CliResult)
    assert json.loads(json.dumps(result.summary)) == result.summary


@pytest.mark.parametrize("handler_name", ["cmd_up", "cmd_down", "cmd_status", "cmd_logs"])
def test_handlers_do_not_write_stdout(
    handler_name: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _configured_handler(handler_name, monkeypatch)

    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("handler_name", ["cmd_up", "cmd_down", "cmd_status", "cmd_logs"])
def test_json_and_result_json_contents_match(
    handler_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from commandkev import cli

    result, _ = _configured_handler(handler_name, monkeypatch)

    target = tmp_path / "result.json"
    cli._write_result_json(target, result.summary)
    printed = json.dumps(result.summary, indent=2, ensure_ascii=False)
    assert target.read_text(encoding="utf-8") == printed


def test_wait_progress_goes_to_stderr(monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: None)

    payload, crashed = daemon._wait_until_healthy(
        "127.0.0.1", 8081, 0.05, proc=None, interval=0.01, progress_every=0.0
    )

    captured = capsys.readouterr()
    assert payload is None
    assert crashed is False
    assert captured.out == ""
    assert "CommandKev is loading" in captured.err


def test_wait_progress_is_suppressed_when_quiet(
    monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: None)

    daemon._wait_until_healthy(
        "127.0.0.1", 8081, 0.05, proc=None, quiet=True, interval=0.01, progress_every=0.0
    )

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_register_subparsers_wires_handlers() -> None:
    parser = argparse.ArgumentParser(prog="kev")
    subparsers = parser.add_subparsers(dest="subcommand", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--result-json", default=None)
    common.add_argument("--json", action="store_true")

    handlers = daemon.register_subparsers(subparsers, common)

    assert handlers == {
        "up": daemon.cmd_up,
        "down": daemon.cmd_down,
        "status": daemon.cmd_status,
        "logs": daemon.cmd_logs,
    }
    up = parser.parse_args(["up", "--port", "1234", "--json"])
    assert up.daemon_handler is daemon.cmd_up
    assert up.port == 1234
    assert up.json is True
    logs = parser.parse_args(["logs", "--port", "1234", "-f", "--lines", "7"])
    assert logs.daemon_handler is daemon.cmd_logs
    assert logs.follow is True
    assert logs.lines == 7
