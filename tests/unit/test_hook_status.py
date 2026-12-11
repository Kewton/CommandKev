"""Unit tests for the ``hook_last_status.json`` contract."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from commandkev.integrations import hook_status
from commandkev.integrations.hook_status import (
    HOOK_STATUS_SCHEMA_VERSION,
    HookStatus,
    find_claude_code_hook_settings,
    hook_last_status_path,
    is_commandkev_hook_command,
    read_hook_status,
    summarize_hook_status,
)


def _payload(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "schema_version": HOOK_STATUS_SCHEMA_VERSION,
        "status": "ok",
        "base_url": "http://127.0.0.1:8081",
        "consecutive_failures": 0,
        "last_ok_at": "2026-12-11T12:00:00Z",
        "last_error_at": None,
        "last_error": None,
        "updated_at": "2026-12-11T12:00:00Z",
    }
    data.update(overrides)
    return data


def _write(tmp_path: Path, payload: Any) -> Path:
    path = tmp_path / "hook_last_status.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_hook_last_status_path_uses_state_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("COMMANDKEV_STATE_DIR", str(tmp_path))
    assert hook_last_status_path() == tmp_path / "hook_last_status.json"


def test_read_hook_status_decodes_full_payload(tmp_path: Path) -> None:
    status = read_hook_status(_write(tmp_path, _payload()))

    assert status == HookStatus(
        schema_version=HOOK_STATUS_SCHEMA_VERSION,
        status="ok",
        base_url="http://127.0.0.1:8081",
        consecutive_failures=0,
        last_ok_at="2026-12-11T12:00:00Z",
        last_error_at=None,
        last_error=None,
        updated_at="2026-12-11T12:00:00Z",
    )


def test_read_hook_status_returns_none_for_missing_file(tmp_path: Path) -> None:
    assert read_hook_status(tmp_path / "missing.json") is None


def test_read_hook_status_returns_none_for_broken_json(tmp_path: Path) -> None:
    path = tmp_path / "hook_last_status.json"
    path.write_text("{not json", encoding="utf-8")
    assert read_hook_status(path) is None


def test_read_hook_status_returns_none_for_unknown_schema_version(tmp_path: Path) -> None:
    assert read_hook_status(_write(tmp_path, _payload(schema_version=2))) is None


def test_read_hook_status_without_argument_reads_state_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("COMMANDKEV_STATE_DIR", str(tmp_path))
    _write(tmp_path, _payload())

    status = read_hook_status()

    assert status is not None
    assert status.status == "ok"


@pytest.mark.parametrize(
    "payload",
    [
        [],
        _payload(status="weird"),
        _payload(status=[]),
        _payload(status={}),
        _payload(schema_version=1.0),
        _payload(consecutive_failures=-1),
        _payload(consecutive_failures="3"),
        _payload(base_url=None),
        _payload(updated_at=None),
        _payload(last_error=7),
    ],
)
def test_read_hook_status_returns_none_for_malformed_payloads(tmp_path: Path, payload: Any) -> None:
    assert read_hook_status(_write(tmp_path, payload)) is None


def _hook_status(status: str, failures: int) -> HookStatus:
    return HookStatus(
        schema_version=HOOK_STATUS_SCHEMA_VERSION,
        status=status,
        base_url="http://127.0.0.1:8081",
        consecutive_failures=failures,
        last_ok_at=None,
        last_error_at=None,
        last_error=None,
        updated_at="2026-12-11T12:00:00Z",
    )


def test_summarize_hook_status_without_status_is_unknown() -> None:
    summary = summarize_hook_status(None)
    assert summary["level"] == "unknown"
    assert summary["hint"] is None


def test_summarize_hook_status_ok_level() -> None:
    summary = summarize_hook_status(_hook_status("ok", 0))
    assert summary["level"] == "ok"
    assert summary["hint"] is None


def test_summarize_hook_status_warns_at_threshold() -> None:
    summary = summarize_hook_status(_hook_status("unreachable", 3))
    assert summary["level"] == "warn"
    assert summary["hint"] == "kev up --preset qwen3-0.6b"


def test_summarize_hook_status_below_threshold_is_unknown() -> None:
    summary = summarize_hook_status(_hook_status("unreachable", 2))
    assert summary["level"] == "unknown"
    assert summary["hint"] is None


def test_summarize_hook_status_accepts_custom_warn_after() -> None:
    assert summarize_hook_status(_hook_status("unreachable", 3), warn_after=5)["level"] == (
        "unknown"
    )
    assert summarize_hook_status(_hook_status("unreachable", 5), warn_after=5)["level"] == "warn"


@pytest.mark.parametrize(
    "command",
    [
        'python3 "${CLAUDE_PROJECT_DIR}/.claude/hooks/kev_hook.py" post',
        'python3 "/abs/path/.claude/hooks/kev_hook.py" pre --base-url http://127.0.0.1:8081',
        "uv run python .claude/hooks/kev_hook.py post",
        'python3 "./.claude/hooks/kev_hook.py post',
    ],
)
def test_is_commandkev_hook_command_true_for_hook_invocations(command: str) -> None:
    assert is_commandkev_hook_command(command) is True


@pytest.mark.parametrize(
    "command",
    [
        "",
        "   ",
        "python3 .claude/hooks/other_hook.py post",
        "python3 .claude/hooks/my_kev_hook.py post",
        "python3 .claude/hooks/kev_hook.py.bak post",
        "uv run kev status",
        "echo hello",
    ],
)
def test_is_commandkev_hook_command_false_for_other_commands(command: str) -> None:
    assert is_commandkev_hook_command(command) is False


def _write_settings(path: Path, command: str | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if command is None:
        path.write_text(json.dumps({"permissions": {"allow": []}}), encoding="utf-8")
        return
    data = {
        "hooks": {
            "PostToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": command}]}]
        }
    }
    path.write_text(json.dumps(data), encoding="utf-8")


def test_find_claude_code_hook_settings_orders_project_before_global(tmp_path: Path) -> None:
    project = tmp_path / "project"
    home = tmp_path / "home"
    command = 'python3 "${CLAUDE_PROJECT_DIR}/.claude/hooks/kev_hook.py" post'

    _write_settings(project / ".claude" / "settings.local.json", command)
    _write_settings(project / ".claude" / "settings.json", None)
    _write_settings(home / ".claude" / "settings.json", command)

    expected = [
        project / ".claude" / "settings.local.json",
        home / ".claude" / "settings.json",
    ]
    assert find_claude_code_hook_settings(project, home=home) == [
        path.resolve() for path in expected
    ]


def test_find_claude_code_hook_settings_deduplicates_same_resolved_path(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    command = 'python3 "${CLAUDE_PROJECT_DIR}/.claude/hooks/kev_hook.py" post'
    _write_settings(project / ".claude" / "settings.json", command)

    found = find_claude_code_hook_settings(project / ".", home=project)

    assert found == [(project / ".claude" / "settings.json").resolve()]
    assert len(found) == 1


def test_find_claude_code_hook_settings_ignores_commands_outside_top_level_hooks(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    path = project / ".claude" / "settings.local.json"
    path.parent.mkdir(parents=True)
    command = 'python3 "${CLAUDE_PROJECT_DIR}/.claude/hooks/kev_hook.py" post'
    path.write_text(
        json.dumps({"statusLine": {"type": "command", "command": command}}),
        encoding="utf-8",
    )

    assert find_claude_code_hook_settings(project, home=tmp_path / "home") == []


def test_find_claude_code_hook_settings_ignores_broken_json_and_missing_files(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    broken = project / ".claude" / "settings.local.json"
    broken.parent.mkdir(parents=True)
    broken.write_text("{", encoding="utf-8")

    assert find_claude_code_hook_settings(project, home=tmp_path / "home") == []


def test_find_claude_code_hook_settings_skips_non_hook_settings(tmp_path: Path) -> None:
    project = tmp_path / "project"
    _write_settings(project / ".claude" / "settings.local.json", None)
    assert find_claude_code_hook_settings(project, home=tmp_path / "home") == []


def test_hook_status_module_exposes_schema_version() -> None:
    assert hook_status.HOOK_STATUS_SCHEMA_VERSION == 1
