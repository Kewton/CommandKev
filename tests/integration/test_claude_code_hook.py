"""End-to-end tests for the Claude Code hook script and its status recording."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from kev_live_server import free_port, live_server

from commandkev.config import ServeConfig
from commandkev.integrations import claude_code
from commandkev.integrations.hook_status import read_hook_status

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_HOOK = REPO_ROOT / "examples" / "claude_code_hooks" / "kev_hook.py"
BUNDLED_HOOK = REPO_ROOT / "src" / "commandkev" / "resources" / "hooks" / "kev_hook.py"
STATUS_FILE = "hook_last_status.json"


def _read_event() -> dict[str, Any]:
    return {
        "session_id": "cc-integration",
        "hook_event_name": "PostToolUse",
        "tool_name": "Read",
        "tool_input": {"file_path": "src/example.py"},
    }


def _env(dead_url: str, state: Path, home: Path, **extra: str) -> dict[str, str]:
    return {
        "PATH": "",
        "COMMANDKEV_BASE_URL": dead_url,
        "COMMANDKEV_HOOK_TIMEOUT": "2",
        "COMMANDKEV_STATE_DIR": str(state),
        "HOME": str(home),
        **extra,
    }


def _run_hook(
    script: Path,
    mode: str,
    payload: dict[str, Any],
    env: dict[str, str],
    *extra_args: str,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), mode, *extra_args],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
        check=False,
    )


def _fixture_paths(tmp_path: Path) -> tuple[Path, Path]:
    home = tmp_path / "home"
    home.mkdir()
    return home, tmp_path / "state"


def test_hook_records_reachable_status(tmp_path: Path) -> None:
    home, state = _fixture_paths(tmp_path)
    with live_server(ServeConfig(backend="heuristic", mode="active")) as url:
        proc = _run_hook(EXAMPLE_HOOK, "post", _read_event(), _env(url, state, home))

    assert proc.returncode == 0
    assert proc.stdout == ""
    status = read_hook_status(state / STATUS_FILE)
    assert status is not None
    assert status.status == "ok"
    assert status.consecutive_failures == 0
    assert status.base_url == url
    assert status.last_ok_at is not None


def test_hook_records_unreachable_and_increments(tmp_path: Path) -> None:
    home, state = _fixture_paths(tmp_path)
    dead = f"http://127.0.0.1:{free_port()}"

    first = _run_hook(EXAMPLE_HOOK, "post", _read_event(), _env(dead, state, home))
    second = _run_hook(EXAMPLE_HOOK, "post", _read_event(), _env(dead, state, home))

    assert (first.returncode, first.stdout) == (0, "")
    assert (second.returncode, second.stdout) == (0, "")
    status = read_hook_status(state / STATUS_FILE)
    assert status is not None
    assert status.status == "unreachable"
    assert status.consecutive_failures == 2
    assert status.last_error


def test_hook_recovers_to_ok_after_failure(tmp_path: Path) -> None:
    home, state = _fixture_paths(tmp_path)
    dead = f"http://127.0.0.1:{free_port()}"
    assert _run_hook(EXAMPLE_HOOK, "post", _read_event(), _env(dead, state, home)).returncode == 0

    with live_server(ServeConfig(backend="heuristic", mode="active")) as url:
        proc = _run_hook(EXAMPLE_HOOK, "post", _read_event(), _env(url, state, home))

    assert proc.returncode == 0
    status = read_hook_status(state / STATUS_FILE)
    assert status is not None
    assert status.status == "ok"
    assert status.consecutive_failures == 0


def test_base_url_argument_overrides_environment(tmp_path: Path) -> None:
    home, state = _fixture_paths(tmp_path)
    dead = f"http://127.0.0.1:{free_port()}"
    with live_server(ServeConfig(backend="heuristic", mode="active")) as url:
        proc = _run_hook(
            EXAMPLE_HOOK, "post", _read_event(), _env(dead, state, home), "--base-url", url
        )

    assert proc.returncode == 0
    status = read_hook_status(state / STATUS_FILE)
    assert status is not None
    assert status.status == "ok"
    assert status.base_url == url


def test_hook_writes_nothing_without_state_or_home(tmp_path: Path) -> None:
    dead = f"http://127.0.0.1:{free_port()}"
    env = {"PATH": "", "COMMANDKEV_BASE_URL": dead, "COMMANDKEV_HOOK_TIMEOUT": "1"}

    proc = subprocess.run(
        [sys.executable, str(EXAMPLE_HOOK), "post"],
        input=json.dumps(_read_event()),
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
        cwd=tmp_path,
        check=False,
    )

    assert proc.returncode == 0
    assert proc.stdout == ""
    assert list(tmp_path.rglob(STATUS_FILE)) == []


def test_parallel_failures_leave_a_readable_status(tmp_path: Path) -> None:
    home, state = _fixture_paths(tmp_path)
    dead = f"http://127.0.0.1:{free_port()}"
    env = _env(dead, state, home)

    def _call(_: int) -> int:
        return _run_hook(EXAMPLE_HOOK, "post", _read_event(), env).returncode

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(_call, range(8))) == [0] * 8

    status = read_hook_status(state / STATUS_FILE)
    assert status is not None
    assert status.status == "unreachable"
    assert 1 <= status.consecutive_failures <= 8
    assert list(state.glob(".hook_last_status.*.tmp")) == []


def test_installed_hook_matches_bundled_copy(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    args = argparse.Namespace(
        scope="project",
        project_dir=str(project),
        shared=False,
        pre_guard=False,
        base_url=f"http://127.0.0.1:{free_port()}",
        dry_run=False,
        backup=False,
        uninstall=False,
        json=False,
        result_json=None,
    )

    result = claude_code.cmd_init_claude_code(args)

    assert result.exit_code == 0
    installed = project / ".claude" / "hooks" / "kev_hook.py"
    assert installed.read_bytes() == EXAMPLE_HOOK.read_bytes()
    assert BUNDLED_HOOK.read_bytes() == EXAMPLE_HOOK.read_bytes()


def test_installed_command_runs_end_to_end(tmp_path: Path) -> None:
    home, state = _fixture_paths(tmp_path)
    project = tmp_path / "project"
    project.mkdir()
    dead = f"http://127.0.0.1:{free_port()}"

    with live_server(ServeConfig(backend="heuristic", mode="active")) as url:
        args = argparse.Namespace(
            scope="project",
            project_dir=str(project),
            shared=False,
            pre_guard=False,
            base_url=url,
            dry_run=False,
            backup=False,
            uninstall=False,
            json=False,
            result_json=None,
        )
        result = claude_code.cmd_init_claude_code(args)
        assert result.exit_code == 0
        assert result.summary["health"]["reachable"] is True

        settings = json.loads(
            (project / ".claude" / "settings.local.json").read_text(encoding="utf-8")
        )
        command = settings["hooks"]["PostToolUse"][0]["hooks"][0]["command"]

        env = {
            "PATH": str(Path(sys.executable).parent),
            "HOME": str(home),
            "CLAUDE_PROJECT_DIR": str(project),
            "COMMANDKEV_STATE_DIR": str(state),
            "COMMANDKEV_BASE_URL": dead,
            "COMMANDKEV_HOOK_TIMEOUT": "2",
        }
        proc = subprocess.run(
            command,
            shell=True,
            input=json.dumps(_read_event()),
            capture_output=True,
            text=True,
            timeout=30,
            env=env,
            check=False,
        )

    assert proc.returncode == 0
    assert proc.stdout == ""
    status = read_hook_status(state / STATUS_FILE)
    assert status is not None
    assert status.status == "ok"
    assert status.base_url == url
