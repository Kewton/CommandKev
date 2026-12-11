"""Unit tests for the server daemon lifecycle handlers (`daemon.py`)."""

from __future__ import annotations

import argparse
import json
import os
import stat
from pathlib import Path
from typing import Any

import pytest

from commandkev import daemon
from commandkev.cli_result import CliResult


@pytest.fixture(autouse=True)
def _isolated_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COMMANDKEV_STATE_DIR", str(tmp_path))
    daemon._LAUNCHED.clear()
    yield
    daemon._LAUNCHED.clear()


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
        "cmdline": ["kev", "serve"],
    }
    payload.update(overrides)
    daemon._write_state(port, payload)
    return payload


def _mark_managed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(daemon, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(daemon, "_is_commandkev_process", lambda pid: True)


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


def test_write_state_is_owner_only_and_round_trips() -> None:
    _write_state(port=9099)
    path = daemon.state_path(9099)
    assert path.is_file()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    loaded = daemon.read_server_state(9099)
    assert loaded is not None
    assert loaded["pid"] == 4242


def test_read_server_state_rejects_malformed_files(tmp_path: Path) -> None:
    path = daemon.state_path(8081)
    path.write_text("{not json", encoding="utf-8")
    assert daemon.read_server_state(8081) is None

    path.write_text(json.dumps({"pid": "abc"}), encoding="utf-8")
    assert daemon.read_server_state(8081) is None


def test_up_is_idempotent_when_server_is_running(monkeypatch: pytest.MonkeyPatch) -> None:
    _write_state(port=8081, pid=4242, preset="qwen3-0.6b")
    _mark_managed(monkeypatch)
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: _health())

    def fail_spawn(args: argparse.Namespace) -> Any:
        raise AssertionError("spawn must not be called for a running server")

    monkeypatch.setattr(daemon, "_spawn_server", fail_spawn)

    result = daemon.cmd_up(_up_args(preset="qwen3-0.6b"))
    assert isinstance(result, CliResult)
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


def test_up_fails_without_overwriting_state_when_port_is_busy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_state(port=8081, pid=999999)
    before = daemon.state_path(8081).read_text(encoding="utf-8")
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: None)
    monkeypatch.setattr(daemon, "_pid_alive", lambda pid: False)
    monkeypatch.setattr(daemon, "_is_commandkev_process", lambda pid: False)
    monkeypatch.setattr(daemon, "_port_in_use", lambda host, port: True)

    def fail_spawn(args: argparse.Namespace) -> Any:
        raise AssertionError("spawn must not be called on a busy port")

    monkeypatch.setattr(daemon, "_spawn_server", fail_spawn)

    result = daemon.cmd_up(_up_args())
    assert result.exit_code == 1
    assert "already in use by another process" in (result.text or "")
    assert daemon.state_path(8081).read_text(encoding="utf-8") == before


def test_up_rejects_preset_and_weights_together(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_spawn(args: argparse.Namespace) -> Any:
        raise AssertionError("spawn must not be called")

    monkeypatch.setattr(daemon, "_spawn_server", fail_spawn)
    result = daemon.cmd_up(_up_args(preset="qwen3-0.6b", weights="model.safetensors"))
    assert result.exit_code == 1
    assert "either --preset or --weights" in (result.text or "")


def test_up_returns_install_hint_without_spawning_when_server_extra_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: None)
    monkeypatch.setattr(daemon, "_port_in_use", lambda host, port: False)
    monkeypatch.setattr(
        daemon,
        "_check_server_extra",
        lambda: "Missing optional dependency 'fastapi' required for 'kev up'. Install with: pip",
    )

    def fail_spawn(args: argparse.Namespace) -> Any:
        raise AssertionError("spawn must not be called when server extras are missing")

    monkeypatch.setattr(daemon, "_spawn_server", fail_spawn)

    result = daemon.cmd_up(_up_args())
    assert result.exit_code == 1
    assert "Missing optional dependency" in (result.text or "")
    assert daemon.read_server_state(8081) is None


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

    def fail_terminate(pid: int, *, force: bool) -> None:
        raise AssertionError("timeout must not kill the child")

    monkeypatch.setattr(daemon, "_terminate", fail_terminate)

    result = daemon.cmd_up(_up_args(wait_timeout=0.0))

    assert result.exit_code == 1
    text = result.text or ""
    assert "kev logs -f" in text
    assert "kev status" in text
    assert "kev down" in text
    assert daemon.read_server_state(8081) is not None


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


def test_down_is_idempotent_when_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: None)
    result = daemon.cmd_down(_down_args())
    assert result.exit_code == 0
    assert result.summary["status"] == "stopped"


def test_down_does_not_kill_unmanaged_server(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: _health())

    def fail_terminate(pid: int, *, force: bool) -> None:
        raise AssertionError("unmanaged server must not be killed")

    monkeypatch.setattr(daemon, "_terminate", fail_terminate)

    result = daemon.cmd_down(_down_args())
    assert result.exit_code == 1
    assert result.summary["status"] == "unmanaged"


def test_down_recovers_stale_state_without_killing(monkeypatch: pytest.MonkeyPatch) -> None:
    _write_state(port=8081, pid=999999)
    monkeypatch.setattr(daemon, "_pid_alive", lambda pid: False)

    def fail_terminate(pid: int, *, force: bool) -> None:
        raise AssertionError("dead pid must not be signalled")

    monkeypatch.setattr(daemon, "_terminate", fail_terminate)

    result = daemon.cmd_down(_down_args())
    assert result.exit_code == 0
    assert daemon.read_server_state(8081) is None


def test_down_refuses_pid_reused_by_another_process(monkeypatch: pytest.MonkeyPatch) -> None:
    _write_state(port=8081, pid=4242)
    monkeypatch.setattr(daemon, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(daemon, "_is_commandkev_process", lambda pid: False)

    def fail_terminate(pid: int, *, force: bool) -> None:
        raise AssertionError("non-CommandKev pid must not be signalled")

    monkeypatch.setattr(daemon, "_terminate", fail_terminate)

    result = daemon.cmd_down(_down_args())
    assert result.exit_code == 0
    assert daemon.read_server_state(8081) is None


def test_status_running_unmanaged(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: _health())
    monkeypatch.setattr(daemon, "_pid_alive", lambda pid: False)
    monkeypatch.setattr(daemon, "_is_commandkev_process", lambda pid: False)

    result = daemon.cmd_status(_status_args())

    assert result.exit_code == 0
    assert result.summary["status"] == "running (unmanaged)"
    assert result.summary["managed"] is False


def test_status_stale_is_read_only(monkeypatch: pytest.MonkeyPatch) -> None:
    _write_state(port=8081, pid=999999)
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: None)
    monkeypatch.setattr(daemon, "_pid_alive", lambda pid: False)
    monkeypatch.setattr(daemon, "_is_commandkev_process", lambda pid: False)

    result = daemon.cmd_status(_status_args())

    assert result.exit_code == 1
    assert result.summary["status"] == "stale"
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


def test_logs_missing_file_returns_error() -> None:
    result = daemon.cmd_logs(_logs_args(lines=5))
    assert result.exit_code == 1
    assert result.summary["status"] == "missing"


def test_logs_tail_limits_lines() -> None:
    log = daemon.log_path(8081)
    log.write_text("\n".join(f"line{i}" for i in range(20)) + "\n", encoding="utf-8")

    result = daemon.cmd_logs(_logs_args(lines=3))

    assert result.exit_code == 0
    assert result.text == "line17\nline18\nline19\n"


def test_prepare_log_rotates_oversized_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(daemon, "MAX_LOG_BYTES", 4)
    log = daemon.log_path(8081)
    log.write_text("older-content", encoding="utf-8")

    path, fd = daemon._prepare_log(8081)
    os.close(fd)

    assert path == log
    assert log.is_file()
    assert log.with_name(f"{log.name}.1").read_text(encoding="utf-8") == "older-content"


@pytest.mark.parametrize("handler_name", ["cmd_up", "cmd_down", "cmd_status", "cmd_logs"])
def test_handler_summaries_are_json_serializable(
    handler_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: None)
    monkeypatch.setattr(daemon, "probe_metrics", lambda host, port: None)
    monkeypatch.setattr(daemon, "_pid_alive", lambda pid: False)
    monkeypatch.setattr(daemon, "_is_commandkev_process", lambda pid: False)
    args = {
        "cmd_up": _up_args(no_wait=True),
        "cmd_down": _down_args(),
        "cmd_status": _status_args(),
        "cmd_logs": _logs_args(),
    }[handler_name]

    result = getattr(daemon, handler_name)(args)

    assert isinstance(result, CliResult)
    assert json.loads(json.dumps(result.summary)) == result.summary


@pytest.mark.parametrize("handler_name", ["cmd_up", "cmd_down", "cmd_status", "cmd_logs"])
def test_json_and_result_json_contents_match(
    handler_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from commandkev import cli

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

    result = getattr(daemon, handler_name)(args)

    target = tmp_path / "result.json"
    cli._write_result_json(target, result.summary)
    printed = json.dumps(result.summary, indent=2, ensure_ascii=False)
    assert target.read_text(encoding="utf-8") == printed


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
