"""Integration tests for the real daemon lifecycle (spawn, probe, stop)."""

from __future__ import annotations

import argparse
import socket
import urllib.request
from typing import Any

import pytest
from kev_live_server import free_port, live_server

from commandkev import daemon

pytestmark = pytest.mark.integration


def _up_args(port: int, **overrides: Any) -> argparse.Namespace:
    values: dict[str, Any] = {
        "gui": False,
        "preset": None,
        "weights": None,
        "config": None,
        "cache_dir": None,
        "backend": "heuristic",
        "mode": None,
        "workspace": None,
        "model": None,
        "presets_dir": None,
        "configs_dir": None,
        "allow_host": None,
        "max_upload_mb": None,
        "host": "127.0.0.1",
        "port": port,
        "wait_timeout": 60.0,
        "no_wait": False,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def _down_args(port: int, **overrides: Any) -> argparse.Namespace:
    values = {"port": port, "timeout": 10.0, "force": False}
    values.update(overrides)
    return argparse.Namespace(**values)


def _status_args(port: int, **overrides: Any) -> argparse.Namespace:
    values = {"host": "127.0.0.1", "port": port}
    values.update(overrides)
    return argparse.Namespace(**values)


def _logs_args(port: int, **overrides: Any) -> argparse.Namespace:
    values = {"port": port, "lines": 20, "follow": False}
    values.update(overrides)
    return argparse.Namespace(**values)


@pytest.fixture(autouse=True)
def _isolated_state(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COMMANDKEV_STATE_DIR", str(tmp_path))
    daemon._LAUNCHED.clear()
    yield
    daemon._LAUNCHED.clear()


def test_up_status_logs_down_round_trip() -> None:
    port = free_port()

    up = daemon.cmd_up(_up_args(port))
    try:
        assert up.exit_code == 0, up.text
        assert up.summary["status"] == "running"
        pid = up.summary["pid"]
        state = daemon.read_server_state(port)
        assert state is not None
        assert state["pid"] == pid

        status = daemon.cmd_status(_status_args(port))
        assert status.exit_code == 0
        assert status.summary["status"] == "running"
        assert status.summary["requests"]["total"] == 0
        assert status.summary["requests"]["events"] == 0
        assert status.summary["tokens"]["savings_ratio"] == daemon.NO_SAVINGS_MESSAGE

        again = daemon.cmd_up(_up_args(port))
        assert again.exit_code == 0, again.text
        assert again.summary["pid"] == pid
        assert len(daemon._LAUNCHED) == 1

        logs = daemon.cmd_logs(_logs_args(port))
        assert logs.exit_code == 0
        assert logs.summary["status"] == "ok"
        assert logs.text

        down = daemon.cmd_down(_down_args(port))
        assert down.exit_code == 0, down.text
        assert daemon.read_server_state(port) is None

        after = daemon.cmd_status(_status_args(port))
        assert after.exit_code == 1
        assert after.summary["status"] == "stopped"
    finally:
        if daemon.read_server_state(port) is not None:
            daemon.cmd_down(_down_args(port, force=True))
        daemon._LAUNCHED.clear()


def test_status_and_down_leave_unmanaged_server_untouched() -> None:
    with live_server() as url:
        port = int(url.rsplit(":", 1)[1])

        status = daemon.cmd_status(_status_args(port))
        assert status.exit_code == 0
        assert status.summary["status"] == "running (unmanaged)"
        assert status.summary["managed"] is False

        down = daemon.cmd_down(_down_args(port))
        assert down.exit_code == 1
        assert down.summary["status"] == "unmanaged"
        assert daemon.probe_health("127.0.0.1", port) is not None


def test_up_fails_when_port_is_owned_by_another_process() -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        port = int(sock.getsockname()[1])

        result = daemon.cmd_up(_up_args(port, wait_timeout=1.0))

    assert result.exit_code == 1
    assert "already in use by another process" in (result.text or "")
    assert daemon.read_server_state(port) is None


def _http_status(url: str) -> int:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=5) as response:
        return int(response.status)


def _stop_if_managed(port: int) -> None:
    if daemon.read_server_state(port) is not None:
        daemon.cmd_down(_down_args(port, force=True))


def _stop_tracked_processes() -> None:
    """Terminate children that never reached their state file (failed startup)."""
    for pid in list(daemon._LAUNCHED):
        daemon._stop_process(pid, 5.0, force=True)
    daemon._LAUNCHED.clear()


def test_up_gui_status_logs_down_round_trip(tmp_path: Any) -> None:
    port = free_port()
    workspace = tmp_path / "workspace"

    try:
        up = daemon.cmd_up(
            _up_args(
                port,
                gui=True,
                backend=None,
                workspace=str(workspace),
                wait_timeout=60.0,
            )
        )
        assert up.exit_code == 0, up.text
        assert up.summary["kind"] == "gui"
        assert up.summary["gui_url"] == f"http://127.0.0.1:{port}/ui/"
        assert up.summary["workspace"] == str(workspace)
        pid = up.summary["pid"]

        state = daemon.read_server_state(port)
        assert state is not None
        assert state["kind"] == "gui"
        assert state["workspace"] == str(workspace)
        assert state["gui_url"] == f"http://127.0.0.1:{port}/ui/"

        assert _http_status(f"http://127.0.0.1:{port}/ui/") == 200

        status = daemon.cmd_status(_status_args(port))
        assert status.exit_code == 0
        assert status.summary["status"] == "running"
        assert status.summary["kind"] == "gui"
        assert status.summary["gui_url"] == f"http://127.0.0.1:{port}/ui/"
        assert status.summary["workspace"] == str(workspace)

        again = daemon.cmd_up(_up_args(port, gui=True, backend=None, workspace=str(workspace)))
        assert again.exit_code == 0, again.text
        assert again.summary["pid"] == pid
        assert again.summary["kind"] == "gui"

        logs = daemon.cmd_logs(_logs_args(port))
        assert logs.exit_code == 0
        assert logs.summary["status"] == "ok"

        down = daemon.cmd_down(_down_args(port))
        assert down.exit_code == 0, down.text
        assert down.summary["kind"] == "gui"
        assert daemon.read_server_state(port) is None

        after = daemon.cmd_status(_status_args(port))
        assert after.exit_code == 1
        assert after.summary["status"] == "stopped"
    finally:
        _stop_if_managed(port)
        _stop_tracked_processes()


def test_serve_and_gui_on_different_ports_do_not_interfere(tmp_path: Any) -> None:
    serve_port = free_port()
    gui_port = free_port()

    try:
        serve = daemon.cmd_up(_up_args(serve_port))
        gui = daemon.cmd_up(
            _up_args(gui_port, gui=True, backend=None, workspace=str(tmp_path / "workspace"))
        )
        assert serve.exit_code == 0, serve.text
        assert gui.exit_code == 0, gui.text
        assert serve.summary["kind"] == "serve"
        assert gui.summary["kind"] == "gui"

        serve_state = daemon.read_server_state(serve_port)
        gui_state = daemon.read_server_state(gui_port)
        assert serve_state is not None and serve_state["kind"] == "serve"
        assert gui_state is not None and gui_state["kind"] == "gui"

        down = daemon.cmd_down(_down_args(serve_port))
        assert down.exit_code == 0
        assert daemon.probe_health("127.0.0.1", gui_port) is not None
        assert daemon.read_server_state(gui_port) is not None
    finally:
        _stop_if_managed(gui_port)
        _stop_if_managed(serve_port)
        _stop_tracked_processes()


def test_serve_and_gui_refuse_the_same_port(tmp_path: Any) -> None:
    serve_port = free_port()
    try:
        serve = daemon.cmd_up(_up_args(serve_port))
        assert serve.exit_code == 0, serve.text
        conflict = daemon.cmd_up(
            _up_args(
                serve_port,
                gui=True,
                backend=None,
                workspace=str(tmp_path / "workspace"),
            )
        )
        assert conflict.exit_code == 1
        assert "A serve server is already running" in (conflict.text or "")
        assert daemon.probe_health("127.0.0.1", serve_port) is not None
    finally:
        _stop_if_managed(serve_port)
        _stop_tracked_processes()

    gui_port = free_port()
    try:
        gui = daemon.cmd_up(
            _up_args(gui_port, gui=True, backend=None, workspace=str(tmp_path / "workspace"))
        )
        assert gui.exit_code == 0, gui.text
        conflict = daemon.cmd_up(_up_args(gui_port))
        assert conflict.exit_code == 1
        assert "A gui server is already running" in (conflict.text or "")
        assert daemon.read_server_state(gui_port) is not None
    finally:
        _stop_if_managed(gui_port)
        _stop_tracked_processes()


def test_down_leaves_unmanaged_gui_untouched(tmp_path: Any) -> None:
    port = free_port()
    pid: int | None = None
    try:
        up = daemon.cmd_up(
            _up_args(port, gui=True, backend=None, workspace=str(tmp_path / "workspace"))
        )
        assert up.exit_code == 0, up.text
        pid = up.summary["pid"]

        daemon._remove_state(port)

        status = daemon.cmd_status(_status_args(port))
        assert status.exit_code == 0
        assert status.summary["status"] == "running (unmanaged)"
        assert status.summary["kind"] == "gui"
        assert status.summary["workspace"] == str(tmp_path / "workspace")

        down = daemon.cmd_down(_down_args(port))
        assert down.exit_code == 1
        assert down.summary["status"] == "unmanaged"
        assert daemon.probe_health("127.0.0.1", port) is not None
    finally:
        if pid is not None:
            daemon._stop_process(pid, 10.0, force=True)
        daemon._remove_state(port)
        _stop_tracked_processes()
