"""``kev init claude-code``: install / update / uninstall the Claude Code hook.

The module owns both the parser registration and the handler so that, once #41 wires
``register_subparser`` into the CLI, ``kev init claude-code`` works end to end. The hook
script itself is bundled at :mod:`commandkev.resources.hooks` and stays standard-library
only; this module runs inside the normal CLI process and may use the client.

Safety rules implemented here:

* Existing ``settings*.json`` files are merged without dropping unrelated keys or hooks.
* CommandKev entries are recognised with
  :func:`commandkev.integrations.hook_status.is_commandkev_hook_command`, so re-runs
  update in place instead of duplicating, and uninstall removes only our entries.
* A file that is not valid JSON is never overwritten; the command exits 1.
* ``--dry-run`` writes nothing (settings, hook script or backup).
* The hook is POSIX only; Windows fails with an explicit error.
"""

from __future__ import annotations

import argparse
import contextlib
import difflib
import json
import os
import shlex
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ..cli_result import CliResult
from ..client import KevClient, normalize_base_url
from ..paths import ensure_state_dir
from .hook_status import is_commandkev_hook_command

HOOK_RESOURCE_PACKAGE = "commandkev.resources.hooks"
HOOK_RESOURCE_NAME = "kev_hook.py"
HOOK_TIMEOUT_SECONDS = 5
DEFAULT_BASE_URL = "http://127.0.0.1:8081"
BACKUP_SUBDIR = ("backups", "claude_code")

POST_EVENTS = (
    ("PostToolUse", "Bash|Edit|Write|NotebookEdit|Read|Grep|Glob", "post"),
    ("PostToolUseFailure", "Bash|Edit|Write|NotebookEdit", "post"),
)
PRE_EVENT = ("PreToolUse", "Bash|Edit|Write", "pre")


class InitError(Exception):
    """A user-facing ``kev init claude-code`` failure (reported with exit code 1)."""


def register_subparser(subparsers: Any, common: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register the ``claude-code`` subcommand under the caller's ``init`` subparsers."""
    parser = subparsers.add_parser(
        "claude-code",
        parents=[common],
        help="Install or remove the Claude Code hook integration",
        description=(
            "Install the CommandKev Claude Code hook into .claude/settings*.json, or remove "
            "it with --uninstall. Existing settings and hooks are preserved."
        ),
    )
    parser.add_argument(
        "--scope",
        choices=["project", "user"],
        default="project",
        help="project (default): this repository; user: all projects (~/.claude)",
    )
    parser.add_argument(
        "--project-dir",
        default=None,
        help="Project root for --scope project (default: current directory)",
    )
    parser.add_argument(
        "--shared",
        action="store_true",
        help="Write .claude/settings.json instead of the personal settings.local.json",
    )
    parser.add_argument(
        "--pre-guard",
        action="store_true",
        help="Also add the Experimental PreToolUse guard (default: post-tool hooks only)",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Server URL baked into the hook command (default: environment or 127.0.0.1:8081)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Show the changes without writing anything"
    )
    parser.add_argument(
        "--backup",
        action="store_true",
        help="Back up the settings file under the CommandKev state directory before writing",
    )
    parser.add_argument(
        "--uninstall",
        action="store_true",
        help="Remove the CommandKev hook entries and the installed hook script",
    )
    parser.set_defaults(init_handler=cmd_init_claude_code)
    return parser


def cmd_init_claude_code(args: argparse.Namespace) -> CliResult:
    """Install, update or uninstall the Claude Code hook and return a CLI result."""
    try:
        return _run(args)
    except (InitError, OSError) as exc:
        return CliResult(
            summary={"command": "init claude-code", "error": str(exc)},
            exit_code=1,
            text=f"error: {exc}",
        )


# ------------------------------------------------------------------ handler internals


def _run(args: argparse.Namespace) -> CliResult:
    scope = getattr(args, "scope", "project")
    shared = bool(getattr(args, "shared", False))
    pre_guard = bool(getattr(args, "pre_guard", False))
    dry_run = bool(getattr(args, "dry_run", False))
    backup = bool(getattr(args, "backup", False))
    uninstall = bool(getattr(args, "uninstall", False))
    project_dir_arg = getattr(args, "project_dir", None)
    raw_base_url = getattr(args, "base_url", None)

    if os.name == "nt":
        raise InitError(
            "The Claude Code hook integration supports POSIX only; Windows is not supported."
        )
    if scope == "user" and (shared or project_dir_arg is not None):
        raise InitError("--scope user cannot be combined with --shared or --project-dir.")

    if scope == "user":
        project_dir = None
        hook_root = _home_dir()
    else:
        project_dir = Path(project_dir_arg or ".").expanduser()
        hook_root = project_dir

    settings_path = _settings_path(scope, project_dir, shared)
    hook_path = hook_root / ".claude" / "hooks" / HOOK_RESOURCE_NAME
    requested_base_url = _validate_base_url(raw_base_url)
    health_base_url = requested_base_url or normalize_base_url(None)
    command_base_url = requested_base_url
    if command_base_url == DEFAULT_BASE_URL:
        command_base_url = None

    settings, existed, original_text = _load_settings(settings_path)

    if uninstall:
        removals = _remove_kev_entries(settings)
        new_text = _dump(settings)
        settings_changed = bool(removals)
        preview = (
            _preview(original_text, new_text, settings_path) if dry_run and settings_changed else ""
        )
        backup_path = _maybe_backup(settings_path, backup and settings_changed and existed, dry_run)
        hook_existed = hook_path.exists()
        if not dry_run:
            if settings_changed:
                _atomic_write_text(settings_path, new_text)
            _remove_hook(hook_path)
        return _uninstall_result(
            scope=scope,
            settings_path=settings_path,
            hook_path=hook_path,
            removals=removals,
            settings_changed=settings_changed,
            hook_removed=hook_existed,
            backup_path=backup_path,
            dry_run=dry_run,
            preview=preview,
        )

    removals = _install(settings, scope, command_base_url, pre_guard)
    new_text = _dump(settings)
    settings_changed = new_text != original_text
    hook_source = _hook_source()
    hook_changed = _read_text(hook_path) != hook_source
    preview = _preview(original_text, new_text, settings_path) if dry_run else ""

    backup_path = _maybe_backup(settings_path, backup and settings_changed and existed, dry_run)
    health: dict[str, Any] = {"reachable": None, "status": None, "hint": None}
    if not dry_run:
        if hook_changed:
            _atomic_write_text(hook_path, hook_source, mode=0o755)
        if settings_changed:
            _atomic_write_text(settings_path, new_text)
        health = _check_health(health_base_url)

    return _install_result(
        scope=scope,
        settings_path=settings_path,
        hook_path=hook_path,
        base_url=health_base_url,
        pre_guard=pre_guard,
        removals=removals,
        settings_changed=settings_changed,
        hook_changed=hook_changed,
        backup_path=backup_path,
        health=health,
        dry_run=dry_run,
        preview=preview,
    )


def _home_dir() -> Path:
    home = os.environ.get("HOME", "").strip()
    if not home:
        raise InitError("HOME is not set; --scope user needs a home directory.")
    return Path(home).expanduser()


def _settings_path(scope: str, project_dir: Path | None, shared: bool) -> Path:
    if scope == "user":
        return _home_dir() / ".claude" / "settings.json"
    assert project_dir is not None
    name = "settings.json" if shared else "settings.local.json"
    return project_dir / ".claude" / name


def _validate_base_url(raw: str | None) -> str | None:
    if raw is None:
        return None
    if not raw.strip():
        raise InitError("--base-url must not be empty.")
    if any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in raw):
        raise InitError("--base-url must not contain whitespace or control characters.")
    cleaned = raw.strip()
    normalized = normalize_base_url(cleaned)
    parsed = urlsplit(normalized)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise InitError("--base-url must be an http(s) URL with a host.")
    return normalized


def _hook_command(scope: str, mode: str, base_url: str | None) -> str:
    if scope == "user":
        script = '"$HOME/.claude/hooks/kev_hook.py"'
    else:
        script = '"${CLAUDE_PROJECT_DIR}/.claude/hooks/kev_hook.py"'
    suffix = f" --base-url {shlex.quote(base_url)}" if base_url else ""
    return f"python3 {script} {mode}{suffix}"


def _command_entry(command: str) -> dict[str, Any]:
    return {"type": "command", "command": command, "timeout": HOOK_TIMEOUT_SECONDS}


def _hook_source() -> str:
    try:
        return (files(HOOK_RESOURCE_PACKAGE) / HOOK_RESOURCE_NAME).read_text(encoding="utf-8")
    except (ImportError, OSError) as exc:  # pragma: no cover - packaging failure
        raise InitError(f"Cannot read the bundled hook script: {exc}") from exc


def _load_settings(path: Path) -> tuple[dict[str, Any], bool, str]:
    if not path.exists():
        return {}, False, ""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise InitError(f"Cannot read {path}: {exc}") from exc
    if not raw.strip():
        return {}, True, raw
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise InitError(
            f"{path} is not valid JSON; refusing to overwrite it. Fix or remove it first."
        ) from exc
    if not isinstance(data, dict):
        raise InitError(f"{path} must contain a JSON object; refusing to overwrite it.")
    return data, True, raw


def _dump(settings: dict[str, Any]) -> str:
    return json.dumps(settings, indent=2, ensure_ascii=False) + "\n"


def _remove_kev_entries(settings: dict[str, Any]) -> dict[str, int]:
    if "hooks" not in settings:
        return {}
    hooks = settings["hooks"]
    if not isinstance(hooks, dict):
        raise InitError("The existing 'hooks' setting must be a JSON object.")

    removed: dict[str, int] = {}
    for event in list(hooks):
        groups = hooks[event]
        if not isinstance(groups, list):
            raise InitError(f"The existing 'hooks.{event}' setting must be a JSON array.")
        kept_groups: list[Any] = []
        event_removed = 0
        for group in groups:
            if not isinstance(group, dict):
                raise InitError(f"The existing 'hooks.{event}' entries must be JSON objects.")
            inner = group.get("hooks")
            if not isinstance(inner, list):
                raise InitError(
                    f"The existing 'hooks.{event}[].hooks' setting must be a JSON array."
                )
            kept_hooks: list[Any] = []
            group_removed = 0
            for hook in inner:
                command = hook.get("command") if isinstance(hook, dict) else None
                if isinstance(command, str) and is_commandkev_hook_command(command):
                    group_removed += 1
                    continue
                kept_hooks.append(hook)
            event_removed += group_removed
            if not kept_hooks and group_removed:
                continue
            if group_removed:
                updated = dict(group)
                updated["hooks"] = kept_hooks
                kept_groups.append(updated)
            else:
                kept_groups.append(group)
        if event_removed:
            removed[event] = event_removed
            if kept_groups:
                hooks[event] = kept_groups
            else:
                del hooks[event]

    if removed and not hooks:
        settings.pop("hooks", None)
    return removed


def _add_kev_entry(settings: dict[str, Any], event: str, matcher: str, command: str) -> None:
    hooks = settings.get("hooks")
    if hooks is None:
        hooks = {}
        settings["hooks"] = hooks
    if not isinstance(hooks, dict):
        raise InitError("The existing 'hooks' setting must be a JSON object.")

    groups = hooks.get(event)
    if groups is None:
        groups = []
        hooks[event] = groups
    if not isinstance(groups, list):
        raise InitError(f"The existing 'hooks.{event}' setting must be a JSON array.")

    entry = _command_entry(command)
    for group in groups:
        if not isinstance(group, dict):
            raise InitError(f"The existing 'hooks.{event}' entries must be JSON objects.")
        if group.get("matcher") == matcher and isinstance(group.get("hooks"), list):
            group["hooks"].append(entry)
            return
    groups.append({"matcher": matcher, "hooks": [entry]})


def _install(
    settings: dict[str, Any], scope: str, base_url: str | None, pre_guard: bool
) -> dict[str, int]:
    removals = _remove_kev_entries(settings)
    for event, matcher, mode in POST_EVENTS:
        _add_kev_entry(settings, event, matcher, _hook_command(scope, mode, base_url))
    if pre_guard:
        event, matcher, mode = PRE_EVENT
        _add_kev_entry(settings, event, matcher, _hook_command(scope, mode, base_url))
    return removals


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


def _atomic_write_text(path: Path, text: str, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        if path.exists():
            os.chmod(tmp, path.stat().st_mode & 0o777)
        else:
            os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def _remove_hook(path: Path) -> None:
    with contextlib.suppress(FileNotFoundError):
        path.unlink()


def _maybe_backup(path: Path, enabled: bool, dry_run: bool) -> Path | None:
    if not enabled or dry_run or not path.exists():
        return None
    try:
        target_dir = ensure_state_dir().joinpath(*BACKUP_SUBDIR)
        target_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        target = target_dir / f"{stamp}_{path.name}.bak"
        counter = 0
        while target.exists():
            counter += 1
            target = target_dir / f"{stamp}_{path.name}.{counter}.bak"
        target.write_bytes(path.read_bytes())
    except OSError as exc:
        raise InitError(f"Cannot write the settings backup: {exc}") from exc
    return target


def _check_health(base_url: str) -> dict[str, Any]:
    try:
        health = KevClient(base_url, timeout=1.0).health()
        reachable = health.backend != "unreachable"
        return {
            "reachable": reachable,
            "status": health.status,
            "backend": health.backend,
            "hint": None if reachable else "kev up --preset qwen3-0.6b",
        }
    except Exception:
        return {
            "reachable": False,
            "status": "degraded",
            "backend": "unreachable",
            "hint": "kev up --preset qwen3-0.6b",
        }


def _preview(old: str, new: str, path: Path) -> str:
    diff = difflib.unified_diff(
        old.splitlines(keepends=True),
        new.splitlines(keepends=True),
        fromfile=f"{path} (before)",
        tofile=f"{path} (after)",
    )
    return "".join(diff)


# ------------------------------------------------------------------- CLI results


def _count_actual_removals(removals: dict[str, int], pre_guard: bool) -> int:
    """Count entries removed for good, excluding the slot replaced by a re-added hook."""
    replaced = {event for event, _, _ in POST_EVENTS}
    if pre_guard:
        replaced.add(PRE_EVENT[0])
    return sum(
        max(0, count - 1) if event in replaced else count for event, count in removals.items()
    )


def _install_result(
    *,
    scope: str,
    settings_path: Path,
    hook_path: Path,
    base_url: str,
    pre_guard: bool,
    removals: dict[str, int],
    settings_changed: bool,
    hook_changed: bool,
    backup_path: Path | None,
    health: dict[str, Any],
    dry_run: bool,
    preview: str,
) -> CliResult:
    removed_total = _count_actual_removals(removals, pre_guard)
    removed_pre = (not pre_guard) and removals.get(PRE_EVENT[0], 0) > 0
    summary = {
        "command": "init claude-code",
        "scope": scope,
        "settings_file": str(settings_path),
        "hook_file": str(hook_path),
        "base_url": base_url,
        "pre_guard": pre_guard,
        "dry_run": dry_run,
        "uninstall": False,
        "settings_changed": settings_changed,
        "hook_changed": hook_changed,
        "removed_entries": removed_total,
        "removed_pre_guard": removed_pre,
        "backup_path": str(backup_path) if backup_path else None,
        "health": health,
    }
    lines = [
        f"Claude Code integration {'would be ' if dry_run else ''}installed ({scope} scope).",
        f"  Hook script: {hook_path}",
        f"  Settings:    {settings_path}",
        f"  Server:      {base_url}",
    ]
    if dry_run:
        lines.append("")
        lines.append("Dry run: no files were changed.")
        lines.append(preview.rstrip() or "(no settings changes)")
    else:
        lines.append("")
        if health.get("reachable"):
            lines.append("Server check: reachable.")
        else:
            lines.append("Server check: not reachable.")
            lines.append("Start the server with: kev up --preset qwen3-0.6b")
        lines.append(
            "Enabled: Post-Tool Guard v2 (Soft Nudge) on PostToolUse / PostToolUseFailure."
        )
        if pre_guard:
            lines.append("Also enabled: Experimental PreToolUse guard.")
        lines.append("Note: this hook does not compress tool output (/score_spans).")
        if removed_pre:
            lines.append(
                "Removed the existing PreToolUse CommandKev hook (Experimental). "
                "Re-run with --pre-guard to keep it."
            )
        if backup_path:
            lines.append(f"Backup written: {backup_path}")
        lines.append("Verify with `kev status` or `kev doctor`; set COMMANDKEV_HOOK_LOG for a log.")
    return CliResult(summary=summary, exit_code=0, text="\n".join(lines))


def _uninstall_result(
    *,
    scope: str,
    settings_path: Path,
    hook_path: Path,
    removals: dict[str, int],
    settings_changed: bool,
    hook_removed: bool,
    backup_path: Path | None,
    dry_run: bool,
    preview: str,
) -> CliResult:
    removed_total = sum(removals.values())
    summary = {
        "command": "init claude-code",
        "scope": scope,
        "settings_file": str(settings_path),
        "hook_file": str(hook_path),
        "uninstall": True,
        "dry_run": dry_run,
        "settings_changed": settings_changed,
        "hook_removed": hook_removed,
        "removed_entries": removed_total,
        "removed_pre_guard": removals.get("PreToolUse", 0) > 0,
        "backup_path": str(backup_path) if backup_path else None,
        "health": {"reachable": None, "status": None, "hint": None},
    }
    lines = [
        f"Claude Code integration {'would be ' if dry_run else ''}uninstalled ({scope} scope).",
        f"  Removed CommandKev hook entries: {removed_total}",
        f"  Hook script: {hook_path}"
        + ("" if dry_run else (" (deleted)" if hook_removed else " (not present)")),
        f"  Settings:    {settings_path}"
        + ("" if dry_run or not settings_changed else " (updated)"),
    ]
    if backup_path:
        lines.append(f"  Backup written: {backup_path}")
    if dry_run:
        lines.append("Dry run: no files were changed.")
        if settings_changed:
            lines.append(preview.rstrip() or "(no settings changes)")
        else:
            lines.append("(no settings changes)")
    return CliResult(summary=summary, exit_code=0, text="\n".join(lines))


__all__ = ["cmd_init_claude_code", "register_subparser"]
