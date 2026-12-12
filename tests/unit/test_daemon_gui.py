"""Unit tests for `kev up --gui` and serve/gui discrimination in `daemon.py`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pytest

from commandkev import daemon

_GUI_FLAGS = (
    "--gui",
    "--workspace",
    "--model",
    "--presets-dir",
    "--configs-dir",
    "--allow-host",
    "--max-upload-mb",
)


@pytest.fixture(autouse=True)
def _isolated_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COMMANDKEV_STATE_DIR", str(tmp_path))
    daemon._LAUNCHED.clear()
    yield
    daemon._LAUNCHED.clear()


@pytest.fixture(autouse=True)
def _forbid_real_processes(monkeypatch: pytest.MonkeyPatch) -> None:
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
        "gui": False,
        "preset": None,
        "weights": None,
        "config": None,
        "cache_dir": None,
        "backend": None,
        "mode": None,
        "workspace": None,
        "model": None,
        "presets_dir": None,
        "configs_dir": None,
        "allow_host": None,
        "max_upload_mb": None,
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


def _health(**overrides: Any) -> dict[str, Any]:
    data = {
        "status": "ok",
        "version": "0.3.0",
        "backend": "heuristic",
        "mode": "active",
        "loaded_heads": [],
        "active_sessions": 0,
        "backbone_id": "dummy-hash-64",
    }
    data.update(overrides)
    return data


def _gui_info(workspace: str = "/abs/workspace") -> dict[str, Any]:
    return {
        "version": "0.3.0",
        "workspace": workspace,
        "configs_dir": "/abs/configs",
        "presets_dir": "/abs/presets",
        "max_upload_bytes": 64 * 1024 * 1024,
    }


def _write_state(port: int = 8081, **overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "pid": 4242,
        "port": port,
        "host": "127.0.0.1",
        "kind": "serve",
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


def _write_gui_state(port: int = 8081, **overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "kind": "gui",
        "workspace": "/abs/workspace",
        "gui_url": f"http://127.0.0.1:{port}/ui/",
        "model": "preset:qwen3-0.6b",
        "cmdline": ["python", "-m", "commandkev.cli", "gui"],
    }
    payload.update(overrides)
    return _write_state(port, **payload)


def _mark_managed(monkeypatch: pytest.MonkeyPatch, kind: str | None = None) -> None:
    monkeypatch.setattr(daemon, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(daemon, "_is_commandkev_process", lambda pid: True)
    if kind is not None:
        monkeypatch.setattr(daemon, "_commandkev_process_kind", lambda pid: kind)


def _no_network(monkeypatch: pytest.MonkeyPatch, health: dict[str, Any] | None = None) -> None:
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: health)
    monkeypatch.setattr(daemon, "probe_metrics", lambda host, port: None)
    monkeypatch.setattr(daemon, "probe_gui_info", lambda host, port: None)


# ---------------------------------------------------------------------------
# Child command construction and option validation
# ---------------------------------------------------------------------------


def test_gui_child_command_uses_gui_subcommand_and_options() -> None:
    args = _up_args(
        gui=True,
        workspace="ws",
        model="preset:qwen3-0.6b",
        presets_dir="/abs/presets",
        configs_dir="/abs/configs",
        allow_host=["example.com", "kev.local"],
        max_upload_mb=8.0,
        config="serve.yaml",
        mode="shadow",
        backend="mlx",
    )

    command = daemon._build_child_command(args)

    assert command[:5] == [sys.executable, "-m", "commandkev.cli", "gui", "--host"]
    assert command[command.index("--port") + 1] == "8081"
    assert command[command.index("--workspace") + 1] == "ws"
    assert command[command.index("--model") + 1] == "preset:qwen3-0.6b"
    assert command[command.index("--presets-dir") + 1] == "/abs/presets"
    assert command[command.index("--configs-dir") + 1] == "/abs/configs"
    assert command[command.index("--config") + 1] == "serve.yaml"
    assert command[command.index("--mode") + 1] == "shadow"
    assert command[command.index("--backend") + 1] == "mlx"
    assert command[command.index("--max-upload-mb") + 1] == "8.0"
    assert [command[i + 1] for i, token in enumerate(command) if token == "--allow-host"] == [
        "example.com",
        "kev.local",
    ]
    assert "--preset" not in command
    assert "--weights" not in command


def test_serve_child_command_is_unchanged_without_gui() -> None:
    args = _up_args(preset="qwen3-0.6b", mode="shadow")

    command = daemon._build_child_command(args)

    assert command[:4] == [sys.executable, "-m", "commandkev.cli", "serve"]
    assert command[command.index("--preset") + 1] == "qwen3-0.6b"
    assert command[command.index("--mode") + 1] == "shadow"
    assert "--gui" not in command


def test_gui_child_command_omits_unset_optional_flags() -> None:
    command = daemon._build_child_command(_up_args(gui=True))

    assert command[3] == "gui"
    for flag in (
        "--workspace",
        "--model",
        "--presets-dir",
        "--configs-dir",
        "--allow-host",
        "--max-upload-mb",
        "--config",
        "--mode",
        "--backend",
        "--preset",
        "--weights",
    ):
        assert flag not in command


@pytest.mark.parametrize("flag", ["workspace", "model", "presets_dir", "configs_dir", "allow_host"])
def test_gui_only_options_require_gui(flag: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _no_network(monkeypatch)
    value: Any = ["example.com"] if flag == "allow_host" else "value"

    result = daemon.cmd_up(_up_args(**{flag: value}))

    assert result.exit_code == 1
    assert "--gui" in (result.text or "")


def test_max_upload_without_gui_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_network(monkeypatch)

    result = daemon.cmd_up(_up_args(max_upload_mb=8.0))

    assert result.exit_code == 1
    assert "--max-upload-mb" in (result.text or "")


def test_gui_suggests_model_flag_instead_of_preset(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_network(monkeypatch)

    result = daemon.cmd_up(_up_args(gui=True, preset="qwen3-0.6b"))

    assert result.exit_code == 1
    assert "kev up --gui --model preset:qwen3-0.6b" in (result.text or "")


@pytest.mark.parametrize("overrides", [{"weights": "model.safetensors"}, {"cache_dir": "/tmp/c"}])
def test_gui_rejects_serve_only_model_flags(
    overrides: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_network(monkeypatch)

    result = daemon.cmd_up(_up_args(gui=True, **overrides))

    assert result.exit_code == 1
    assert "--gui cannot be combined" in (result.text or "")


def test_gui_rejects_heuristic_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_network(monkeypatch)

    result = daemon.cmd_up(_up_args(gui=True, backend="heuristic"))

    assert result.exit_code == 1
    assert "--backend heuristic" in (result.text or "")


def test_gui_preset_and_weights_reports_gui_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _no_network(monkeypatch)

    result = daemon.cmd_up(_up_args(gui=True, preset="qwen3-0.6b", weights="model.safetensors"))

    assert result.exit_code == 1
    assert "kev up --gui --model preset:qwen3-0.6b" in (result.text or "")
    assert "Pass either --preset or --weights" not in (result.text or "")


def test_empty_workspace_without_gui_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_network(monkeypatch)

    result = daemon.cmd_up(_up_args(workspace=""))

    assert result.exit_code == 1
    assert "--workspace" in (result.text or "")


def test_invalid_gui_options_do_not_spawn(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_network(monkeypatch)

    def fail_spawn(args: argparse.Namespace) -> Any:
        raise AssertionError("invalid option combinations must not spawn")

    monkeypatch.setattr(daemon, "_spawn_server", fail_spawn)

    result = daemon.cmd_up(_up_args(gui=True, preset="qwen3-0.6b"))

    assert result.exit_code == 1


def test_gui_parser_options_all_have_help() -> None:
    parser = argparse.ArgumentParser(prog="kev")
    subparsers = parser.add_subparsers(dest="subcommand", required=True)
    common = argparse.ArgumentParser(add_help=False)
    daemon.register_subparsers(subparsers, common)
    up_parser = subparsers.choices["up"]
    actions = {option: action for action in up_parser._actions for option in action.option_strings}

    for flag in _GUI_FLAGS:
        assert flag in actions
        assert actions[flag].help


# ---------------------------------------------------------------------------
# Process inspection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cmdline", "expected"),
    [
        ("python -m commandkev.cli gui --port 8081", "gui"),
        ("/opt/venv/bin/kev gui --workspace ws", "gui"),
        ("python -m commandkev.cli serve --port 8081", "serve"),
        ("/opt/venv/bin/kev serve", "serve"),
        ("python -m commandkev.cli up --gui", None),
        ("kev up --gui", None),
        ("python -m commandkev.cli gui-less", None),
        ("python -m commandkev.cli_extra gui", None),
        ("python .claude/hooks/kev_hook.py gui", None),
        ("", None),
        (None, None),
    ],
)
def test_commandkev_process_kind_uses_launcher_position(
    cmdline: str | None, expected: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(daemon, "_process_cmdline", lambda pid: cmdline)

    assert daemon._commandkev_process_kind(1234) == expected


@pytest.mark.parametrize(
    ("cmdline", "expected"),
    [
        ("python -m commandkev.cli gui --port 8081", True),
        ("/opt/venv/bin/kev gui --workspace ws", True),
        ("python -m commandkev.cli serve --port 8081", True),
        ("python -m commandkev.cli up --gui", False),
        ("kev up --gui", False),
        ("python -m commandkev.cli gui-less", False),
        ("python -m commandkev.cli_extra gui", False),
    ],
)
def test_is_commandkev_process_accepts_gui_and_serve_only(
    cmdline: str, expected: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(daemon, "_process_cmdline", lambda pid: cmdline)

    assert daemon._is_commandkev_process(1234) is expected


def test_state_is_managed_rejects_kind_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(daemon, "_pid_alive", lambda pid: True)
    cmdlines = {
        4242: "python -m commandkev.cli serve --port 8081",
        5353: "python -m commandkev.cli gui --port 8081",
    }
    monkeypatch.setattr(daemon, "_process_cmdline", lambda pid: cmdlines[pid])

    assert daemon._state_is_managed({"pid": 4242, "port": 8081, "kind": "gui"}, 8081) is False
    assert daemon._state_is_managed({"pid": 4242, "port": 8081, "kind": "serve"}, 8081) is True
    # Old state files have no `kind` and are treated as serve.
    assert daemon._state_is_managed({"pid": 4242, "port": 8081}, 8081) is True

    # A legacy serve state must not be treated as managing a reused GUI PID.
    assert daemon._state_is_managed({"pid": 5353, "port": 8081}, 8081) is False
    assert daemon._state_is_managed({"pid": 5353, "port": 8081, "kind": "gui"}, 8081) is True


# ---------------------------------------------------------------------------
# `kev up --gui`
# ---------------------------------------------------------------------------


def test_up_gui_spawns_gui_and_records_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = daemon.log_path(8081)
    log.write_text("starting gui\n", encoding="utf-8")
    proc = FakeProc(pid=9001)
    _no_network(monkeypatch)
    monkeypatch.setattr(daemon, "_port_in_use", lambda host, port: False)
    monkeypatch.setattr(daemon, "_check_server_extra", lambda: None)
    monkeypatch.setattr(daemon, "_spawn_server", lambda args: (proc, log))
    monkeypatch.setattr(daemon, "_wait_until_healthy", lambda *a, **k: (_health(), False))
    workspace = tmp_path / "workspace"

    result = daemon.cmd_up(_up_args(gui=True, workspace=str(workspace), model="preset:qwen3-0.6b"))

    assert result.exit_code == 0, result.text
    assert result.summary["kind"] == "gui"
    assert result.summary["pid"] == 9001
    assert result.summary["gui_url"] == "http://127.0.0.1:8081/ui/"
    assert result.summary["workspace"] == str(workspace)
    assert "GUI:" in (result.text or "")
    state = daemon.read_server_state(8081)
    assert state is not None
    assert state["kind"] == "gui"
    assert state["workspace"] == str(workspace)
    assert state["gui_url"] == "http://127.0.0.1:8081/ui/"
    assert state["model"] == "preset:qwen3-0.6b"
    assert state["cmdline"][3] == "gui"


def test_up_serve_records_kind_serve(monkeypatch: pytest.MonkeyPatch) -> None:
    log = daemon.log_path(8081)
    proc = FakeProc(pid=9100)
    _no_network(monkeypatch)
    monkeypatch.setattr(daemon, "_port_in_use", lambda host, port: False)
    monkeypatch.setattr(daemon, "_check_server_extra", lambda: None)
    monkeypatch.setattr(daemon, "_spawn_server", lambda args: (proc, log))
    monkeypatch.setattr(daemon, "_wait_until_healthy", lambda *a, **k: (_health(), False))

    result = daemon.cmd_up(_up_args(backend="heuristic"))

    assert result.exit_code == 0
    assert result.summary["kind"] == "serve"
    state = daemon.read_server_state(8081)
    assert state is not None
    assert state["kind"] == "serve"
    assert "gui_url" not in state
    assert "workspace" not in state


def test_up_gui_is_idempotent_when_gui_is_running(monkeypatch: pytest.MonkeyPatch) -> None:
    _write_gui_state(port=8081, pid=4242)
    _mark_managed(monkeypatch, kind="gui")
    _no_network(monkeypatch, _health())

    result = daemon.cmd_up(_up_args(gui=True))

    assert result.exit_code == 0
    assert result.summary["status"] == "running"
    assert result.summary["pid"] == 4242
    assert result.summary["kind"] == "gui"
    assert result.summary["workspace"] == "/abs/workspace"


def test_up_gui_mode_warning_keeps_the_gui_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    _write_gui_state(port=8081, pid=4242, mode="shadow")
    _mark_managed(monkeypatch, kind="gui")
    _no_network(monkeypatch, _health(mode="shadow"))

    result = daemon.cmd_up(_up_args(gui=True, mode="active"))

    text = result.text or ""
    assert result.exit_code == 0
    assert "kev up --gui --mode active" in text
    assert "kev up --mode active" not in text


def test_up_serve_errors_when_gui_is_running(monkeypatch: pytest.MonkeyPatch) -> None:
    _write_gui_state(port=8081, pid=4242)
    _mark_managed(monkeypatch, kind="gui")
    _no_network(monkeypatch, _health())

    result = daemon.cmd_up(_up_args())

    assert result.exit_code == 1
    assert "A gui server is already running" in (result.text or "")
    assert "kev down" in (result.text or "")


def test_up_gui_errors_when_serve_is_running(monkeypatch: pytest.MonkeyPatch) -> None:
    _write_state(port=8081, pid=4242)
    _mark_managed(monkeypatch, kind="serve")
    _no_network(monkeypatch, _health())

    result = daemon.cmd_up(_up_args(gui=True))

    assert result.exit_code == 1
    assert "A serve server is already running" in (result.text or "")
    assert "kev down" in (result.text or "")


def test_up_gui_errors_when_unmanaged_serve_is_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _no_network(monkeypatch, _health())

    result = daemon.cmd_up(_up_args(gui=True))

    assert result.exit_code == 1
    assert "A serve server is already running" in (result.text or "")


def test_up_serve_errors_when_unmanaged_gui_is_running(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_network(monkeypatch, _health())
    monkeypatch.setattr(daemon, "probe_gui_info", lambda host, port: _gui_info("/abs/ws"))

    result = daemon.cmd_up(_up_args())

    assert result.exit_code == 1
    assert "A gui server is already running" in (result.text or "")


def test_up_gui_accepts_unmanaged_gui_and_shows_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _no_network(monkeypatch, _health())
    monkeypatch.setattr(daemon, "probe_gui_info", lambda host, port: _gui_info("/abs/ws"))

    result = daemon.cmd_up(_up_args(gui=True))

    assert result.exit_code == 0
    assert result.summary["status"] == "running (unmanaged)"
    assert result.summary["kind"] == "gui"
    assert result.summary["workspace"] == "/abs/ws"
    assert "GUI:" in (result.text or "")
    assert "Workspace: /abs/ws" in (result.text or "")


def test_legacy_state_without_kind_is_treated_as_serve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    daemon._write_state(
        8081,
        {
            "pid": 4242,
            "port": 8081,
            "host": "127.0.0.1",
            "preset": None,
            "mode": "active",
            "backend": "heuristic",
            "started_at": "2026-12-11T00:00:00+00:00",
            "log_path": str(daemon.log_path(8081)),
        },
    )
    _mark_managed(monkeypatch, kind="serve")
    _no_network(monkeypatch, _health())

    assert daemon._state_kind(daemon.read_server_state(8081)) == "serve"
    running = daemon.cmd_up(_up_args())
    assert running.exit_code == 0
    mismatch = daemon.cmd_up(_up_args(gui=True))
    assert mismatch.exit_code == 1


def test_up_gui_warns_on_non_loopback_bind(monkeypatch: pytest.MonkeyPatch) -> None:
    log = daemon.log_path(8081)
    proc = FakeProc(pid=9200)
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: None)
    monkeypatch.setattr(daemon, "_port_in_use", lambda host, port: False)
    monkeypatch.setattr(daemon, "_check_server_extra", lambda: None)
    monkeypatch.setattr(daemon, "_spawn_server", lambda args: (proc, log))
    monkeypatch.setattr(daemon, "_wait_until_healthy", lambda *a, **k: (_health(), False))

    result = daemon.cmd_up(_up_args(gui=True, host="0.0.0.0"))

    assert result.exit_code == 0
    assert any("unauthenticated GUI" in warning for warning in result.summary["warnings"])


# ---------------------------------------------------------------------------
# `kev status`
# ---------------------------------------------------------------------------


def test_status_managed_gui_shows_url_and_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    _write_gui_state(port=8081, pid=4242)
    _mark_managed(monkeypatch, kind="gui")
    _no_network(monkeypatch, _health())

    result = daemon.cmd_status(_status_args())

    assert result.exit_code == 0
    assert result.summary["kind"] == "gui"
    assert result.summary["gui_url"] == "http://127.0.0.1:8081/ui/"
    assert result.summary["workspace"] == "/abs/workspace"
    assert result.summary["model"] == "preset:qwen3-0.6b"
    assert "GUI:" in (result.text or "")
    assert "Workspace: /abs/workspace" in (result.text or "")


def test_status_unmanaged_gui_is_detected_via_info(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_network(monkeypatch, _health())
    monkeypatch.setattr(daemon, "probe_gui_info", lambda host, port: _gui_info("/abs/ws"))
    monkeypatch.setattr(daemon, "_pid_alive", lambda pid: False)
    monkeypatch.setattr(daemon, "_is_commandkev_process", lambda pid: False)

    result = daemon.cmd_status(_status_args())

    assert result.exit_code == 0
    assert result.summary["status"] == "running (unmanaged)"
    assert result.summary["kind"] == "gui"
    assert result.summary["workspace"] == "/abs/ws"
    assert result.summary["gui_url"] == "http://127.0.0.1:8081/ui/"


def test_status_unmanaged_serve_stays_serve(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_network(monkeypatch, _health())
    monkeypatch.setattr(daemon, "_pid_alive", lambda pid: False)
    monkeypatch.setattr(daemon, "_is_commandkev_process", lambda pid: False)

    result = daemon.cmd_status(_status_args())

    assert result.summary["kind"] == "serve"
    assert result.summary["gui_url"] is None
    assert result.summary["workspace"] is None


# ---------------------------------------------------------------------------
# `kev down`
# ---------------------------------------------------------------------------


def test_down_stops_managed_gui_and_reports_kind(monkeypatch: pytest.MonkeyPatch) -> None:
    _write_gui_state(port=8081, pid=4242)
    _mark_managed(monkeypatch, kind="gui")
    _no_network(monkeypatch)
    monkeypatch.setattr(daemon, "_stop_process", lambda *a, **k: ("terminated", False))

    result = daemon.cmd_down(_down_args())

    assert result.exit_code == 0
    assert result.summary["status"] == "stopped"
    assert result.summary["kind"] == "gui"
    assert daemon.read_server_state(8081) is None


def test_down_does_not_signal_a_process_of_the_wrong_kind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_gui_state(port=8081, pid=4242)
    monkeypatch.setattr(daemon, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(
        daemon, "_process_cmdline", lambda pid: "python -m commandkev.cli serve --port 8081"
    )
    _no_network(monkeypatch)

    def fail_terminate(pid: int, *, force: bool) -> bool:
        raise AssertionError("a serve process must not be stopped as the managed gui")

    monkeypatch.setattr(daemon, "_terminate", fail_terminate)

    result = daemon.cmd_down(_down_args())

    assert result.exit_code == 0
    assert daemon.read_server_state(8081) is None
    assert "not a live CommandKev process" in (result.text or "")


def test_down_leaves_unmanaged_gui_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(daemon, "probe_health", lambda host, port: _health())

    def fail_terminate(pid: int, *, force: bool) -> bool:
        raise AssertionError("unmanaged GUI must not be stopped")

    monkeypatch.setattr(daemon, "_terminate", fail_terminate)

    result = daemon.cmd_down(_down_args())

    assert result.exit_code == 1
    assert result.summary["status"] == "unmanaged"
