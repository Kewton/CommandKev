"""CLI wiring for the Wave 2 subcommands and GUI preset discovery (Issue #41)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kev_live_server import free_port

from commandkev import daemon
from commandkev.cli import _build_gui_app, _default_configs_dir, build_parser
from commandkev.cli import main as cli_main

pytestmark = pytest.mark.integration


def _isolate_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Point every state/cache path at ``tmp_path`` and stay offline."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("COMMANDKEV_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("COMMANDKEV_CACHE_DIR", str(tmp_path / "kev-cache"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf-home"))
    for variable in ("HF_HUB_CACHE", "XDG_CACHE_HOME", "XDG_STATE_HOME"):
        monkeypatch.delenv(variable, raising=False)


def test_help_lists_new_subcommands_and_keeps_existing_ones() -> None:
    help_text = build_parser().format_help()
    for name in ("doctor", "up", "down", "status", "logs", "init"):
        assert name in help_text
    for name in (
        "extract",
        "train",
        "calibrate",
        "eval",
        "serve",
        "pull",
        "gui",
        "bench",
        "corpus",
    ):
        assert name in help_text


def test_existing_subcommand_flags_are_unchanged() -> None:
    parser = build_parser()
    serve = parser.parse_args(["serve"])
    assert (serve.host, serve.port, serve.preset, serve.mode, serve.backend) == (
        "127.0.0.1",
        8081,
        None,
        None,
        None,
    )
    gui = parser.parse_args(["gui"])
    assert (gui.host, gui.port, gui.workspace) == ("127.0.0.1", 8081, "workspace")
    doctor = parser.parse_args(["doctor"])
    assert (doctor.host, doctor.port, doctor.online) == ("127.0.0.1", 8081, False)
    init = parser.parse_args(["init", "claude-code"])
    assert init.scope == "project"
    assert init.init_handler is not None


def test_cli_up_status_logs_down_round_trip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("COMMANDKEV_STATE_DIR", str(tmp_path / "state"))
    daemon._LAUNCHED.clear()
    port = free_port()
    try:
        assert (
            cli_main(["up", "--port", str(port), "--backend", "heuristic", "--wait-timeout", "60"])
            == 0
        )
        capsys.readouterr()

        assert cli_main(["status", "--port", str(port), "--json"]) == 0
        status = json.loads(capsys.readouterr().out)
        assert status["status"] == "running"
        assert status["managed"] is True
        assert status["port"] == port

        assert cli_main(["logs", "--port", str(port), "--lines", "5", "--json"]) == 0
        logs = json.loads(capsys.readouterr().out)
        assert logs["status"] == "ok"

        assert cli_main(["down", "--port", str(port)]) == 0
        capsys.readouterr()

        assert cli_main(["status", "--port", str(port), "--json"]) == 1
        stopped = json.loads(capsys.readouterr().out)
        assert stopped["status"] == "stopped"
    finally:
        cli_main(["down", "--port", str(port), "--force"])
        capsys.readouterr()
        daemon._LAUNCHED.clear()


def test_doctor_json_matches_result_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _isolate_environment(monkeypatch, tmp_path)
    result_path = tmp_path / "doctor.json"
    rc = cli_main(
        [
            "doctor",
            "--host",
            "127.0.0.1",
            "--port",
            str(free_port()),
            "--json",
            "--result-json",
            str(result_path),
        ]
    )
    assert rc in (0, 1)
    printed = json.loads(capsys.readouterr().out)
    persisted = json.loads(result_path.read_text(encoding="utf-8"))
    assert printed == persisted
    assert printed["command"] == "doctor"


def test_init_claude_code_dry_run_and_round_trip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from commandkev.integrations import claude_code

    home = tmp_path / "home"
    home.mkdir()
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("COMMANDKEV_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(
        claude_code,
        "_check_health",
        lambda base_url: {"reachable": False, "status": "degraded", "hint": None},
    )

    settings = project / ".claude" / "settings.local.json"
    hook = project / ".claude" / "hooks" / "kev_hook.py"

    assert (
        cli_main(["init", "claude-code", "--project-dir", str(project), "--dry-run", "--json"]) == 0
    )
    dry_run = json.loads(capsys.readouterr().out)
    assert dry_run["command"] == "init claude-code"
    assert dry_run["dry_run"] is True
    assert not settings.exists()
    assert not hook.exists()

    assert cli_main(["init", "claude-code", "--project-dir", str(project), "--json"]) == 0
    capsys.readouterr()
    assert hook.is_file()
    assert "hooks" in json.loads(settings.read_text(encoding="utf-8"))

    assert (
        cli_main(["init", "claude-code", "--project-dir", str(project), "--uninstall", "--json"])
        == 0
    )
    uninstall = json.loads(capsys.readouterr().out)
    assert uninstall["command"] == "init claude-code"
    assert uninstall["uninstall"] is True
    assert not hook.exists()
    if settings.exists():
        assert "hooks" not in json.loads(settings.read_text(encoding="utf-8"))


def test_gui_passes_cached_preset_dir_even_before_it_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from commandkev.gui import registry

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COMMANDKEV_CACHE_DIR", str(tmp_path / "cache"))
    cache_dir = (tmp_path / "cache" / "presets").resolve()
    assert not cache_dir.exists()

    captured: dict[str, object] = {}
    original_create = registry.Workspace.create.__func__

    def _capture(cls, root, **kwargs):
        captured.update(kwargs)
        return original_create(cls, root, **kwargs)

    monkeypatch.setattr(registry.Workspace, "create", classmethod(_capture))

    # No `--configs-dir` and no ./configs below: the bundled package configs are used.
    args = build_parser().parse_args(["gui", "--workspace", str(tmp_path / "ws")])
    _app, info = _build_gui_app(args)

    expected_configs = _default_configs_dir(None)
    assert expected_configs is not None
    assert info["configs_dir"] == str(Path(str(expected_configs)).resolve())
    assert info["presets_dir"] is None
    assert captured["presets_dirs"] == (Path("artifacts/presets"), cache_dir)
    assert captured["presets_cache_dir"] == cache_dir

    explicit = tmp_path / "explicit"
    explicit.mkdir()
    args = build_parser().parse_args(
        ["gui", "--workspace", str(tmp_path / "ws2"), "--presets-dir", str(explicit)]
    )
    _build_gui_app(args)
    assert captured["presets_dirs"] == (Path(explicit), cache_dir)
