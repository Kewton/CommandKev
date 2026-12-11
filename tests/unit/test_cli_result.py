"""Unit tests for the shared ``CliResult`` output / exit-code contract (#30)."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest

import commandkev.cli as cli_mod
from commandkev.cli import main as cli_main
from commandkev.cli_result import CliResult


def _install_handler(monkeypatch: pytest.MonkeyPatch, result: Any) -> None:
    monkeypatch.setattr(cli_mod, "_cmd_pull", lambda args: result)


def test_text_is_printed_by_default(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install_handler(monkeypatch, CliResult(summary={"command": "fake"}, text="human text"))
    assert cli_main(["pull"]) == 0
    assert capsys.readouterr().out.strip() == "human text"


def test_json_flag_prints_summary(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install_handler(monkeypatch, CliResult(summary={"command": "fake"}, text="human text"))
    assert cli_main(["pull", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"command": "fake"}


def test_missing_text_prints_summary_as_json(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install_handler(monkeypatch, CliResult(summary={"command": "fake"}))
    assert cli_main(["pull"]) == 0
    assert json.loads(capsys.readouterr().out) == {"command": "fake"}


def test_result_json_writes_summary_when_text_is_printed(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    result_path = tmp_path / "result.json"
    _install_handler(monkeypatch, CliResult(summary={"command": "fake"}, text="human text"))
    assert cli_main(["pull", "--result-json", str(result_path)]) == 0
    assert capsys.readouterr().out.strip() == "human text"
    assert json.loads(result_path.read_text(encoding="utf-8")) == {"command": "fake"}


def test_non_zero_exit_code_is_returned(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install_handler(monkeypatch, CliResult(summary={"command": "fake"}, exit_code=4))
    assert cli_main(["pull"]) == 4
    assert json.loads(capsys.readouterr().out) == {"command": "fake"}


def test_dict_handler_keeps_legacy_json_output(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install_handler(monkeypatch, {"command": "legacy", "count": 2})
    assert cli_main(["pull"]) == 0
    assert json.loads(capsys.readouterr().out) == {"command": "legacy", "count": 2}


def test_cliresult_is_frozen() -> None:
    result = CliResult(summary={})
    with pytest.raises(FrozenInstanceError):
        result.exit_code = 1  # type: ignore[misc]
