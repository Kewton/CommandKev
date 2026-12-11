"""Unit tests for ``kev init claude-code`` and the bundled hook script."""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from commandkev.integrations import claude_code
from commandkev.integrations.hook_status import is_commandkev_hook_command, read_hook_status

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_HOOK = REPO_ROOT / "examples" / "claude_code_hooks" / "kev_hook.py"
BUNDLED_HOOK = REPO_ROOT / "src" / "commandkev" / "resources" / "hooks" / "kev_hook.py"


# --------------------------------------------------------------------- helpers


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="subcommand", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true")
    common.add_argument("--result-json", default=None)
    init = sub.add_parser("init")
    init_sub = init.add_subparsers(dest="init_command", required=True)
    claude_code.register_subparser(init_sub, common)
    return parser


def _run(*argv: str):
    args = _parser().parse_args(["init", "claude-code", *argv])
    return claude_code.cmd_init_claude_code(args)


def _load_hook() -> ModuleType:
    spec = importlib.util.spec_from_file_location("kev_hook_under_test", EXAMPLE_HOOK)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _settings_json(project: Path, shared: bool = False) -> dict:
    name = "settings.json" if shared else "settings.local.json"
    return json.loads((project / ".claude" / name).read_text(encoding="utf-8"))


def _commands(settings: dict) -> list[str]:
    commands: list[str] = []
    for groups in settings.get("hooks", {}).values():
        for group in groups:
            for hook in group.get("hooks", []):
                if isinstance(hook, dict) and isinstance(hook.get("command"), str):
                    commands.append(hook["command"])
    return commands


def _kev_commands(settings: dict) -> list[str]:
    return [command for command in _commands(settings) if is_commandkev_hook_command(command)]


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    home = tmp_path / "home"
    home.mkdir()
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("COMMANDKEV_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    return SimpleNamespace(home=home, project=project, state=tmp_path / "state")


@pytest.fixture(autouse=True)
def _offline_health(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Client:
        def __init__(self, base_url: str | None = None, timeout: float | None = None) -> None:
            self.base_url = base_url
            self.timeout = timeout

        def health(self) -> SimpleNamespace:
            return SimpleNamespace(status="degraded", backend="unreachable")

    monkeypatch.setattr(claude_code, "KevClient", _Client)


# ---------------------------------------------------------------- registration


def test_register_subparser_defaults() -> None:
    args = _parser().parse_args(["init", "claude-code"])

    assert args.scope == "project"
    assert args.shared is False
    assert args.pre_guard is False
    assert args.dry_run is False
    assert args.uninstall is False
    assert args.base_url is None
    assert args.init_handler is claude_code.cmd_init_claude_code


# -------------------------------------------------------------------- install


def test_install_project_writes_hook_and_settings(_isolated_env: SimpleNamespace) -> None:
    project = _isolated_env.project

    result = _run("--project-dir", str(project))

    assert result.exit_code == 0
    hook = project / ".claude" / "hooks" / "kev_hook.py"
    assert hook.read_bytes() == EXAMPLE_HOOK.read_bytes()
    settings = _settings_json(project)
    assert set(settings["hooks"]) == {"PostToolUse", "PostToolUseFailure"}
    assert _kev_commands(settings) == [
        'python3 "${CLAUDE_PROJECT_DIR}/.claude/hooks/kev_hook.py" post',
        'python3 "${CLAUDE_PROJECT_DIR}/.claude/hooks/kev_hook.py" post',
    ]
    assert result.summary["settings_file"].endswith("settings.local.json")


def test_shared_writes_settings_json(_isolated_env: SimpleNamespace) -> None:
    project = _isolated_env.project

    result = _run("--project-dir", str(project), "--shared")

    assert result.exit_code == 0
    assert (project / ".claude" / "settings.json").is_file()
    assert not (project / ".claude" / "settings.local.json").exists()


def test_user_scope_uses_home(_isolated_env: SimpleNamespace) -> None:
    home = _isolated_env.home

    result = _run("--scope", "user")

    assert result.exit_code == 0
    assert (home / ".claude" / "hooks" / "kev_hook.py").is_file()
    settings = _settings_json(home, shared=True)
    command = _kev_commands(settings)[0]
    assert command == 'python3 "$HOME/.claude/hooks/kev_hook.py" post'
    assert "CLAUDE_PROJECT_DIR" not in command


def test_base_url_is_baked_into_command(_isolated_env: SimpleNamespace) -> None:
    result = _run(
        "--project-dir", str(_isolated_env.project), "--base-url", "http://127.0.0.1:8090"
    )

    assert result.exit_code == 0
    settings = _settings_json(_isolated_env.project)
    assert all(
        command.endswith("--base-url http://127.0.0.1:8090") for command in _kev_commands(settings)
    )
    assert result.summary["base_url"] == "http://127.0.0.1:8090"


def test_explicit_default_base_url_is_not_added_to_command(
    _isolated_env: SimpleNamespace,
) -> None:
    result = _run(
        "--project-dir", str(_isolated_env.project), "--base-url", "http://127.0.0.1:8081"
    )

    assert result.exit_code == 0
    commands = _kev_commands(_settings_json(_isolated_env.project))
    assert all("--base-url" not in command for command in commands)
    assert result.summary["base_url"] == "http://127.0.0.1:8081"


def test_install_preserves_unrelated_keys_and_hooks(_isolated_env: SimpleNamespace) -> None:
    project = _isolated_env.project
    settings_path = project / ".claude" / "settings.local.json"
    settings_path.parent.mkdir(parents=True)
    settings_path.write_text(
        json.dumps(
            {
                "permissions": {"allow": ["Bash(ls)"]},
                "env": {"FOO": "bar"},
                "hooks": {
                    "PostToolUse": [
                        {
                            "matcher": "Bash|Edit|Write|NotebookEdit|Read|Grep|Glob",
                            "hooks": [
                                {"type": "command", "command": "python3 other_hook.py"},
                                {"type": "command", "command": "python3 kev_hook.py post"},
                            ],
                        }
                    ],
                    "Stop": [
                        {"matcher": "*", "hooks": [{"type": "command", "command": "echo stop"}]}
                    ],
                },
            }
        ),
        encoding="utf-8",
    )

    result = _run("--project-dir", str(project))

    assert result.exit_code == 0
    merged = _settings_json(project)
    assert merged["permissions"] == {"allow": ["Bash(ls)"]}
    assert merged["env"] == {"FOO": "bar"}
    assert merged["hooks"]["Stop"] == [
        {"matcher": "*", "hooks": [{"type": "command", "command": "echo stop"}]}
    ]
    post_hooks = merged["hooks"]["PostToolUse"][0]["hooks"]
    assert post_hooks[0] == {"type": "command", "command": "python3 other_hook.py"}
    assert len(_kev_commands(merged)) == 2


def test_rerun_is_idempotent_and_updates_in_place(_isolated_env: SimpleNamespace) -> None:
    project = _isolated_env.project
    assert _run("--project-dir", str(project), "--base-url", "http://127.0.0.1:8090").exit_code == 0

    result = _run("--project-dir", str(project), "--base-url", "http://127.0.0.1:8091")

    assert result.exit_code == 0
    settings = _settings_json(project)
    commands = _kev_commands(settings)
    assert len(commands) == 2
    assert all(":8091" in command for command in commands)
    assert not any(":8090" in command for command in commands)


def test_pre_guard_rerun_reports_no_removal(_isolated_env: SimpleNamespace) -> None:
    project = _isolated_env.project
    assert _run("--project-dir", str(project), "--pre-guard").exit_code == 0

    result = _run("--project-dir", str(project), "--pre-guard")

    assert result.exit_code == 0
    assert result.summary["removed_pre_guard"] is False
    assert result.summary["removed_entries"] == 0
    assert "Removed the existing PreToolUse CommandKev hook" not in result.text
    settings = _settings_json(project)
    assert "PreToolUse" in settings["hooks"]
    assert len(_kev_commands(settings)) == 3


@pytest.mark.parametrize("extra", [[], ["--pre-guard"]])
def test_repeated_install_with_same_options_is_a_noop(
    _isolated_env: SimpleNamespace, extra: list[str]
) -> None:
    project = _isolated_env.project
    assert _run("--project-dir", str(project), *extra).exit_code == 0

    result = _run("--project-dir", str(project), *extra)

    assert result.exit_code == 0
    assert result.summary["settings_changed"] is False
    assert result.summary["hook_changed"] is False


def test_dry_run_writes_nothing(_isolated_env: SimpleNamespace) -> None:
    project = _isolated_env.project

    result = _run("--project-dir", str(project), "--dry-run")

    assert result.exit_code == 0
    assert result.summary["dry_run"] is True
    assert result.summary["settings_changed"] is True
    assert "Dry run" in result.text
    assert not (project / ".claude").exists()


def test_dry_run_leaves_existing_settings_untouched(_isolated_env: SimpleNamespace) -> None:
    project = _isolated_env.project
    settings_path = project / ".claude" / "settings.local.json"
    settings_path.parent.mkdir(parents=True)
    original = '{"permissions": {"allow": []}}\n'
    settings_path.write_text(original, encoding="utf-8")

    result = _run("--project-dir", str(project), "--dry-run")

    assert result.exit_code == 0
    assert settings_path.read_text(encoding="utf-8") == original
    assert not (project / ".claude" / "hooks").exists()


def test_broken_json_exits_one_and_is_not_overwritten(_isolated_env: SimpleNamespace) -> None:
    project = _isolated_env.project
    settings_path = project / ".claude" / "settings.local.json"
    settings_path.parent.mkdir(parents=True)
    settings_path.write_text("{not json", encoding="utf-8")

    result = _run("--project-dir", str(project))

    assert result.exit_code == 1
    assert result.text is not None and result.text.startswith("error:")
    assert settings_path.read_text(encoding="utf-8") == "{not json"
    assert not (project / ".claude" / "hooks").exists()


@pytest.mark.parametrize(
    "settings",
    [
        {"hooks": []},
        {"hooks": {"PostToolUse": {"matcher": "*"}}},
        {"hooks": {"PostToolUse": [{"matcher": "*"}]}},
    ],
)
def test_malformed_hooks_structure_exits_one(
    _isolated_env: SimpleNamespace, settings: dict
) -> None:
    project = _isolated_env.project
    settings_path = project / ".claude" / "settings.local.json"
    settings_path.parent.mkdir(parents=True)
    settings_path.write_text(json.dumps(settings), encoding="utf-8")

    result = _run("--project-dir", str(project))

    assert result.exit_code == 1
    assert json.loads(settings_path.read_text(encoding="utf-8")) == settings


def test_backup_is_written_under_state_dir(_isolated_env: SimpleNamespace) -> None:
    project = _isolated_env.project
    settings_path = project / ".claude" / "settings.local.json"
    settings_path.parent.mkdir(parents=True)
    original = '{"permissions": {}}\n'
    settings_path.write_text(original, encoding="utf-8")

    result = _run("--project-dir", str(project), "--backup")

    assert result.exit_code == 0
    backup_path = Path(result.summary["backup_path"])
    assert backup_path.is_file()
    assert backup_path.parent == _isolated_env.state / "backups" / "claude_code"
    assert backup_path.name.endswith("_settings.local.json.bak")
    assert backup_path.read_text(encoding="utf-8") == original


def test_pre_guard_install_and_removal_notice(_isolated_env: SimpleNamespace) -> None:
    project = _isolated_env.project
    assert _run("--project-dir", str(project), "--pre-guard").exit_code == 0
    assert "PreToolUse" in _settings_json(project)["hooks"]

    result = _run("--project-dir", str(project))

    assert result.exit_code == 0
    assert "PreToolUse" not in _settings_json(project)["hooks"]
    assert result.summary["removed_pre_guard"] is True
    assert "Removed the existing PreToolUse CommandKev hook" in result.text


# ------------------------------------------------------------------ uninstall


def test_uninstall_removes_only_kev_entries(_isolated_env: SimpleNamespace) -> None:
    project = _isolated_env.project
    settings_path = project / ".claude" / "settings.local.json"
    settings_path.parent.mkdir(parents=True)
    settings_path.write_text(
        json.dumps(
            {
                "permissions": {"allow": ["Bash(ls)"]},
                "hooks": {
                    "PostToolUse": [
                        {
                            "matcher": "Bash",
                            "hooks": [{"type": "command", "command": "python3 other_hook.py"}],
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    assert _run("--project-dir", str(project)).exit_code == 0

    result = _run("--project-dir", str(project), "--uninstall")

    assert result.exit_code == 0
    settings = _settings_json(project)
    assert _kev_commands(settings) == []
    assert settings["permissions"] == {"allow": ["Bash(ls)"]}
    assert settings["hooks"]["PostToolUse"][0]["hooks"] == [
        {"type": "command", "command": "python3 other_hook.py"}
    ]
    assert not (project / ".claude" / "hooks" / "kev_hook.py").exists()
    assert result.summary["removed_entries"] == 2


def test_uninstall_keeps_other_hook_in_same_matcher(_isolated_env: SimpleNamespace) -> None:
    project = _isolated_env.project
    matcher = "Bash|Edit|Write|NotebookEdit|Read|Grep|Glob"
    settings_path = project / ".claude" / "settings.local.json"
    settings_path.parent.mkdir(parents=True)
    settings_path.write_text(
        json.dumps(
            {
                "env": {"FOO": "bar"},
                "hooks": {
                    "PostToolUse": [
                        {
                            "matcher": matcher,
                            "hooks": [{"type": "command", "command": "python3 other_hook.py"}],
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    assert _run("--project-dir", str(project)).exit_code == 0
    assert len(_settings_json(project)["hooks"]["PostToolUse"][0]["hooks"]) == 2

    result = _run("--project-dir", str(project), "--uninstall")

    assert result.exit_code == 0
    settings = _settings_json(project)
    assert settings["env"] == {"FOO": "bar"}
    assert _kev_commands(settings) == []
    assert settings["hooks"] == {
        "PostToolUse": [
            {
                "matcher": matcher,
                "hooks": [{"type": "command", "command": "python3 other_hook.py"}],
            }
        ]
    }
    assert result.summary["removed_entries"] == 2


def test_uninstall_when_nothing_installed_is_clean(_isolated_env: SimpleNamespace) -> None:
    result = _run("--project-dir", str(_isolated_env.project), "--uninstall")

    assert result.exit_code == 0
    assert result.summary["removed_entries"] == 0
    assert result.summary["settings_changed"] is False


def test_uninstall_dry_run_removes_nothing(_isolated_env: SimpleNamespace) -> None:
    project = _isolated_env.project
    assert _run("--project-dir", str(project)).exit_code == 0

    result = _run("--project-dir", str(project), "--uninstall", "--dry-run")

    assert result.exit_code == 0
    assert (project / ".claude" / "hooks" / "kev_hook.py").exists()
    assert len(_kev_commands(_settings_json(project))) == 2


def test_uninstall_dry_run_shows_diff_preview(_isolated_env: SimpleNamespace) -> None:
    project = _isolated_env.project
    assert _run("--project-dir", str(project)).exit_code == 0

    result = _run("--project-dir", str(project), "--uninstall", "--dry-run")

    assert result.exit_code == 0
    assert "Dry run: no files were changed." in result.text
    assert "--- " in result.text and "+++ " in result.text
    assert "kev_hook.py" in result.text


def test_uninstall_dry_run_without_settings_shows_no_changes(
    _isolated_env: SimpleNamespace,
) -> None:
    result = _run("--project-dir", str(_isolated_env.project), "--uninstall", "--dry-run")

    assert result.exit_code == 0
    assert result.summary["settings_changed"] is False
    assert "(no settings changes)" in result.text
    assert "--- " not in result.text
    assert "+{}" not in result.text
    assert not (_isolated_env.project / ".claude").exists()


def test_uninstall_dry_run_with_untouched_settings_shows_no_changes(
    _isolated_env: SimpleNamespace,
) -> None:
    project = _isolated_env.project
    settings_path = project / ".claude" / "settings.local.json"
    settings_path.parent.mkdir(parents=True)
    original = '{"permissions": {"allow": []}}'
    settings_path.write_text(original, encoding="utf-8")

    result = _run("--project-dir", str(project), "--uninstall", "--dry-run")

    assert result.exit_code == 0
    assert result.summary["settings_changed"] is False
    assert "(no settings changes)" in result.text
    assert "--- " not in result.text
    assert settings_path.read_text(encoding="utf-8") == original


# ----------------------------------------------------------------- validation


def test_user_scope_with_shared_is_rejected(_isolated_env: SimpleNamespace) -> None:
    result = _run("--scope", "user", "--shared")

    assert result.exit_code == 1
    assert "--scope user cannot be combined" in result.text


def test_user_scope_with_project_dir_is_rejected(_isolated_env: SimpleNamespace) -> None:
    result = _run("--scope", "user", "--project-dir", str(_isolated_env.project))

    assert result.exit_code == 1
    assert "--scope user cannot be combined" in result.text


def test_windows_is_rejected(
    _isolated_env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(claude_code, "os", SimpleNamespace(name="nt"))

    result = _run("--project-dir", str(_isolated_env.project))

    assert result.exit_code == 1
    assert "POSIX only" in result.text


@pytest.mark.parametrize(
    "base_url",
    [
        "ftp://example.com",
        "http://",
        "http://exa mple.com",
        "",
        "\nhttp://127.0.0.1:8090",
        "\thttp://127.0.0.1:8090",
        "http://127.0.0.1:8090\n",
    ],
)
def test_invalid_base_url_is_rejected(_isolated_env: SimpleNamespace, base_url: str) -> None:
    result = _run("--project-dir", str(_isolated_env.project), "--base-url", base_url)

    assert result.exit_code == 1
    assert "--base-url" in result.text


# --------------------------------------------------------------- atomic write


def test_atomic_write_preserves_existing_mode(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text("old", encoding="utf-8")
    os.chmod(path, 0o600)

    claude_code._atomic_write_text(path, "new")

    assert path.read_text(encoding="utf-8") == "new"
    assert (path.stat().st_mode & 0o777) == 0o600


def test_atomic_write_uses_default_mode_for_new_file(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"

    claude_code._atomic_write_text(path, "new")

    assert (path.stat().st_mode & 0o777) == 0o644


def test_atomic_write_removes_tmp_file_on_failure(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.mkdir()

    with pytest.raises(OSError):
        claude_code._atomic_write_text(target, "x")

    assert list(tmp_path.glob(".target.*.tmp")) == []


# ------------------------------------------------------------------- health


def test_health_warning_when_unreachable(_isolated_env: SimpleNamespace) -> None:
    result = _run("--project-dir", str(_isolated_env.project))

    assert result.exit_code == 0
    assert result.summary["health"]["reachable"] is False
    assert "kev up --preset qwen3-0.6b" in result.text


def test_health_success_when_reachable(
    _isolated_env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _ReachableClient:
        def __init__(self, base_url: str | None = None, timeout: float | None = None) -> None:
            self.base_url = base_url

        def health(self) -> SimpleNamespace:
            return SimpleNamespace(status="ok", backend="heuristic")

    monkeypatch.setattr(claude_code, "KevClient", _ReachableClient)

    result = _run("--project-dir", str(_isolated_env.project))

    assert result.exit_code == 0
    assert result.summary["health"]["reachable"] is True
    assert "Server check: reachable." in result.text


def test_health_uses_environment_base_url(
    _isolated_env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("COMMANDKEV_BASE_URL", "http://127.0.0.1:8099/v1/kev")
    seen: list[str | None] = []

    class _Client:
        def __init__(self, base_url: str | None = None, timeout: float | None = None) -> None:
            seen.append(base_url)

        def health(self) -> SimpleNamespace:
            return SimpleNamespace(status="ok", backend="heuristic")

    monkeypatch.setattr(claude_code, "KevClient", _Client)

    result = _run("--project-dir", str(_isolated_env.project))

    assert result.exit_code == 0
    assert seen == ["http://127.0.0.1:8099"]
    assert result.summary["base_url"] == "http://127.0.0.1:8099"
    assert result.summary["health"]["reachable"] is True


def test_health_check_survives_invalid_environment_url(
    _isolated_env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("COMMANDKEV_BASE_URL", "http://[::1")

    class _Client:
        def __init__(self, base_url: str | None = None, timeout: float | None = None) -> None:
            self.base_url = base_url
            self.timeout = timeout

        def health(self) -> SimpleNamespace:
            raise ValueError("invalid URL")

    monkeypatch.setattr(claude_code, "KevClient", _Client)

    result = _run("--project-dir", str(_isolated_env.project))

    assert result.exit_code == 0
    assert result.summary["health"]["reachable"] is False
    assert result.summary["health"]["hint"] == "kev up --preset qwen3-0.6b"


# ----------------------------------------------------------- bundled hook file


def test_bundled_hook_is_byte_identical_to_example() -> None:
    assert BUNDLED_HOOK.read_bytes() == EXAMPLE_HOOK.read_bytes()


def _hook_imported_module_names() -> set[str]:
    tree = ast.parse(EXAMPLE_HOOK.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules.add(node.module.split(".")[0])
    return modules


def test_hook_is_standard_library_only() -> None:
    modules = _hook_imported_module_names()

    assert modules
    assert modules <= sys.stdlib_module_names


def test_hook_parses_as_python_39_and_has_no_utc_alias() -> None:
    source = EXAMPLE_HOOK.read_text(encoding="utf-8")

    tree = ast.parse(source, feature_version=(3, 9))

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "datetime":
            assert "UTC" not in {alias.name for alias in node.names}
        if isinstance(node, ast.Attribute):
            assert node.attr != "UTC"


# --------------------------------------------------------- hook script behavior


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["kev_hook.py", "post", "--base-url", "http://a:1"], "http://a:1"),
        (["kev_hook.py", "--base-url", "http://b:2", "post"], "http://b:2"),
        (["kev_hook.py", "post", "--base-url=http://c:3"], "http://c:3"),
        (["kev_hook.py", "post", "--base-url"], None),
        (["kev_hook.py", "post", "--base-url", "--other"], None),
        (["kev_hook.py", "post", "--unknown", "value"], None),
    ],
)
def test_hook_parse_base_url(argv: list[str], expected: str | None) -> None:
    hook = _load_hook()

    assert hook.parse_base_url(argv) == expected


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["kev_hook.py"], "post"),
        (["kev_hook.py", "pre"], "pre"),
        (["kev_hook.py", "post"], "post"),
        (["kev_hook.py", "--base-url", "http://a", "pre"], "pre"),
    ],
)
def test_hook_parse_mode(argv: list[str], expected: str) -> None:
    hook = _load_hook()

    assert hook.parse_mode(argv) == expected


def test_hook_base_url_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COMMANDKEV_BASE_URL", "http://env:1/v1/kev")
    hook = _load_hook()
    assert hook.base_url() == "http://env:1"

    monkeypatch.setattr(hook, "_cli_base_url", "http://cli:2")
    assert hook.base_url() == "http://cli:2"


def test_hook_state_dir_prefers_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COMMANDKEV_STATE_DIR", str(tmp_path / "override"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))

    assert _load_hook().state_dir_path() == tmp_path / "override"


def test_hook_state_dir_prefers_xdg_over_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("COMMANDKEV_STATE_DIR", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))

    assert _load_hook().state_dir_path() == tmp_path / "xdg" / "commandkev"


def test_hook_state_dir_falls_back_to_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("COMMANDKEV_STATE_DIR", raising=False)
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))

    assert _load_hook().state_dir_path() == (tmp_path / "home" / ".local" / "state" / "commandkev")


def test_hook_records_status_under_xdg_state_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("COMMANDKEV_STATE_DIR", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("COMMANDKEV_BASE_URL", "http://127.0.0.1:8081")
    hook = _load_hook()

    hook.record_status(False, "x")

    assert (tmp_path / "xdg" / "commandkev" / "hook_last_status.json").is_file()
    assert not (tmp_path / "home" / ".local").exists()


def test_hook_records_status_per_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state = tmp_path / "state"
    monkeypatch.setenv("COMMANDKEV_STATE_DIR", str(state))
    monkeypatch.setenv("COMMANDKEV_BASE_URL", "http://127.0.0.1:8081")
    hook = _load_hook()

    hook.record_status(False, "URLError: refused")
    status = read_hook_status(state / "hook_last_status.json")
    assert status is not None
    assert status.status == "unreachable"
    assert status.consecutive_failures == 1
    assert status.last_error == "URLError: refused"
    assert status.base_url == "http://127.0.0.1:8081"

    hook.record_status(False, "again")
    status = read_hook_status(state / "hook_last_status.json")
    assert status is not None and status.consecutive_failures == 2

    hook.record_status(True)
    status = read_hook_status(state / "hook_last_status.json")
    assert status is not None
    assert status.status == "ok"
    assert status.consecutive_failures == 0
    assert status.last_ok_at is not None
    assert status.last_error == "again"


def test_hook_writes_nothing_when_state_and_home_are_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("COMMANDKEV_STATE_DIR", "XDG_STATE_HOME", "HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    hook = _load_hook()

    assert hook.state_dir_path() is None
    hook.record_status(False, "x")

    assert list(tmp_path.rglob("hook_last_status.json")) == []


def test_hook_swallows_status_write_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    blocker = tmp_path / "state"
    blocker.write_text("not a directory", encoding="utf-8")
    monkeypatch.setenv("COMMANDKEV_STATE_DIR", str(blocker))
    hook = _load_hook()

    hook.record_status(False, "x")  # must not raise
