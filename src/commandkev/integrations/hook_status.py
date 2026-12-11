"""Contract for ``hook_last_status.json`` shared by the hook, doctor and status commands.

The writer (``kev_hook.py`` shipped with the Claude Code hook) stays standard-library
only and writes this shape itself; the readers in CommandKev use this module. Both
sides must keep :data:`HOOK_STATUS_SCHEMA_VERSION` and the field names in sync.
"""

from __future__ import annotations

import json
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..paths import default_state_dir

HOOK_STATUS_SCHEMA_VERSION = 1
HOOK_STATUS_FILENAME = "hook_last_status.json"
VALID_STATUSES = frozenset({"ok", "unreachable"})
_HOOK_COMMAND_BASENAME = "kev_hook.py"


@dataclass(frozen=True)
class HookStatus:
    """Decoded ``hook_last_status.json`` payload."""

    schema_version: int
    status: str
    base_url: str
    consecutive_failures: int
    last_ok_at: str | None
    last_error_at: str | None
    last_error: str | None
    updated_at: str


def hook_last_status_path() -> Path:
    """Return the default path of the hook status file (not created here)."""
    return default_state_dir() / HOOK_STATUS_FILENAME


def read_hook_status(path: Path | None = None) -> HookStatus | None:
    """Read the hook status file, returning ``None`` when it is absent or unusable."""
    target = path if path is not None else hook_last_status_path()
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return _decode_hook_status(raw)


def summarize_hook_status(
    status: HookStatus | None, *, warn_after: int = 3
) -> dict[str, str | None]:
    """Turn a hook status into a display level, message and optional hint."""
    if status is None:
        return {
            "level": "unknown",
            "message": "No CommandKev hook status recorded yet.",
            "hint": None,
        }
    if status.status == "ok":
        message = "CommandKev hook is reachable."
        if status.last_ok_at is not None:
            message = f"CommandKev hook last succeeded at {status.last_ok_at}."
        return {"level": "ok", "message": message, "hint": None}
    if status.status == "unreachable":
        if status.consecutive_failures >= warn_after:
            return {
                "level": "warn",
                "message": (
                    "CommandKev hook could not reach the server "
                    f"({status.consecutive_failures} consecutive failures)."
                ),
                "hint": "kev up --preset qwen3-0.6b",
            }
        return {
            "level": "unknown",
            "message": (
                "CommandKev hook is currently unreachable "
                f"({status.consecutive_failures} consecutive failures)."
            ),
            "hint": None,
        }
    return {
        "level": "unknown",
        "message": f"CommandKev hook reported an unknown status {status.status!r}.",
        "hint": None,
    }


def is_commandkev_hook_command(command: str) -> bool:
    """Return whether a shell command line invokes the CommandKev hook script."""
    if not command or not command.strip():
        return False
    try:
        tokens = shlex.split(command)
    except ValueError:
        return _HOOK_COMMAND_BASENAME in command
    return any(Path(token).name == _HOOK_COMMAND_BASENAME for token in tokens)


def find_claude_code_hook_settings(project_dir: Path, home: Path | None = None) -> list[Path]:
    """Return existing Claude Code settings files that register a CommandKev hook.

    Only files that exist and parse as JSON and contain a CommandKev hook command are
    returned, in project-local-before-global order. Nothing is written.
    """
    home_dir = home if home is not None else Path.home()
    candidates = [
        project_dir / ".claude" / "settings.local.json",
        project_dir / ".claude" / "settings.json",
        home_dir / ".claude" / "settings.json",
    ]
    found: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if _settings_contains_commandkev_hook(resolved):
            found.append(resolved)
    return found


def _decode_hook_status(raw: Any) -> HookStatus | None:
    if not isinstance(raw, dict):
        return None
    schema_version = raw.get("schema_version")
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != HOOK_STATUS_SCHEMA_VERSION
    ):
        return None
    status = raw.get("status")
    if not isinstance(status, str) or status not in VALID_STATUSES:
        return None
    base_url = raw.get("base_url")
    updated_at = raw.get("updated_at")
    failures = raw.get("consecutive_failures")
    if not isinstance(base_url, str) or not isinstance(updated_at, str):
        return None
    if isinstance(failures, bool) or not isinstance(failures, int) or failures < 0:
        return None
    optional_fields = {}
    for field in ("last_ok_at", "last_error_at", "last_error"):
        value = raw.get(field)
        if value is not None and not isinstance(value, str):
            return None
        optional_fields[field] = value
    return HookStatus(
        schema_version=schema_version,
        status=status,
        base_url=base_url,
        consecutive_failures=failures,
        updated_at=updated_at,
        **optional_fields,
    )


def _settings_contains_commandkev_hook(path: Path) -> bool:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict):
        return False
    return _contains_commandkev_hook_command(data.get("hooks"))


def _contains_commandkev_hook_command(node: Any) -> bool:
    if isinstance(node, dict):
        command = node.get("command")
        if isinstance(command, str) and is_commandkev_hook_command(command):
            return True
        return any(_contains_commandkev_hook_command(value) for value in node.values())
    if isinstance(node, list):
        return any(_contains_commandkev_hook_command(item) for item in node)
    return False
