"""Integration tests for the real daemon lifecycle (spawn, probe, stop)."""

from __future__ import annotations

import argparse
import socket
from typing import Any

import pytest
from kev_live_server import free_port, live_server

from commandkev import daemon

pytestmark = pytest.mark.integration


def _up_args(port: int, **overrides: Any) -> argparse.Namespace:
    values: dict[str, Any] = {
        "preset": None,
        "weights": None,
        "config": None,
        "cache_dir": None,
        "backend": "heuristic",
        "mode": None,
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
