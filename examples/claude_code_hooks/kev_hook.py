#!/usr/bin/env python3
"""Claude Code hook bridging tool calls to CommandKev (standard library only, Fail-Open).

Configure in `.claude/settings.json` (see settings.example.json):

    python3 kev_hook.py post   # PostToolUse + PostToolUseFailure  (recommended)
    python3 kev_hook.py pre    # PreToolUse -> /v1/kev/guard       (optional, Experimental)

post
    Records each tool call into the CommandKev session (keyed by Claude Code's session_id):
        Edit / Write / NotebookEdit   -> event "edit"   (target_files from tool_input.file_path)
        Read / Grep / Glob            -> event "read_only"
        Bash (read-only command)      -> event "read_only"   e.g. ls, cat, grep, git status
        Bash (other, succeeded)       -> event "bash_ok"
        any tool, failed              -> event "failure" (error_type parsed from the error text)
    When Post-Tool Guard v2 returns `advisory.recommended_nudge` (server in `active` mode), the
    nudge is returned to Claude as one line of `additionalContext` (non-destructive, APC-safe).

pre
    Calls `/guard` for Bash / Edit / Write. If the server answers `blocked=true` the tool call
    is denied with the reasons; otherwise the hook stays silent. A server in `shadow` mode never
    blocks. The Pre-Tool GuardHead is Experimental: start with shadow mode.

Fail-Open guarantee: any problem (server down, timeout, bad JSON, unexpected payload) exits 0
with no output, so Claude Code is never blocked by this hook.

Environment:
    COMMANDKEV_BASE_URL       server URL (default http://127.0.0.1:8081; `/v1/kev` suffix ok)
    COMMANDKEV_HOOK_TIMEOUT   seconds per request (default 1.5)
    COMMANDKEV_ALLOWED_SCOPE  comma-separated allowed paths for `pre` (optional)
    COMMANDKEV_HOOK_LOG       append a JSON line per call to this file (optional, debugging)
    COMMANDKEV_STATE_DIR      state dir for `hook_last_status.json` (XDG / HOME fallbacks)

Arguments:
    --base-url <URL>          overrides COMMANDKEV_BASE_URL (unknown/missing args are ignored)

Connection results are recorded best-effort to `hook_last_status.json` in the CommandKev
state directory (schema shared with `commandkev.integrations.hook_status`), so `kev doctor`
and `kev status` can point out a server that was never started. Writing never affects the
Fail-Open behavior.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

API_PREFIX = "/v1/kev"
BASE_URL_ENV = "COMMANDKEV_BASE_URL"
DEFAULT_BASE_URL = "http://127.0.0.1:8081"
STATE_DIR_ENV = "COMMANDKEV_STATE_DIR"
XDG_STATE_HOME_ENV = "XDG_STATE_HOME"
HOOK_STATUS_FILENAME = "hook_last_status.json"
HOOK_STATUS_SCHEMA_VERSION = 1
EDIT_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}
READ_TOOLS = {"Read", "Grep", "Glob", "LS"}
READ_ONLY_COMMANDS = {
    "ls", "cat", "head", "tail", "less", "more", "grep", "rg", "ag", "find", "fd", "tree",
    "wc", "pwd", "which", "file", "stat", "du", "echo",
}  # fmt: skip
READ_ONLY_GIT = {"status", "log", "diff", "show", "blame", "grep", "branch", "ls-files"}
ERROR_TYPE_RE = re.compile(r"\b([A-Z][A-Za-z0-9_]*(?:Error|Exception|Failure|Fault))\b")


_cli_base_url: str | None = None


def base_url() -> str:
    raw = (_cli_base_url or os.environ.get(BASE_URL_ENV, "")).strip() or DEFAULT_BASE_URL
    if "://" not in raw:
        raw = f"http://{raw}"
    raw = raw.rstrip("/")
    return raw[: -len(API_PREFIX)].rstrip("/") if raw.endswith(API_PREFIX) else raw


def parse_mode(argv: list[str]) -> str:
    """Return the first ``pre``/``post`` token; ignore unknown arguments (Fail-Open)."""
    for token in argv[1:]:
        if token in ("pre", "post"):
            return token
    return "post"


def parse_base_url(argv: list[str]) -> str | None:
    """Return ``--base-url <URL>`` / ``--base-url=<URL>``; ignore missing or unknown values."""
    for index, token in enumerate(argv[1:], start=1):
        if token == "--base-url":
            if index + 1 < len(argv):
                value = argv[index + 1].strip()
                if value and not value.startswith("-"):
                    return value
        elif token.startswith("--base-url="):
            value = token.partition("=")[2].strip()
            if value:
                return value
    return None


def state_dir_path() -> Path | None:
    """Return the status directory, or ``None`` when state dir, XDG dir and HOME are all empty."""
    override = os.environ.get(STATE_DIR_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    xdg_state = os.environ.get(XDG_STATE_HOME_ENV, "").strip()
    if xdg_state:
        return Path(xdg_state).expanduser() / "commandkev"
    home = os.environ.get("HOME", "").strip()
    if home:
        return Path(home).expanduser() / ".local" / "state" / "commandkev"
    return None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")  # noqa: UP017


def _previous_status(directory: Path) -> dict[str, Any]:
    try:
        data = json.loads((directory / HOOK_STATUS_FILENAME).read_text(encoding="utf-8"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _optional_str(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def record_status(ok: bool, error: str | None = None) -> None:
    """Best-effort write of ``hook_last_status.json`` (schema v1); never raises."""
    try:
        directory = state_dir_path()
        if directory is None:
            return
        previous = _previous_status(directory)
        try:
            failures = max(0, int(previous.get("consecutive_failures", 0)))
        except (TypeError, ValueError):
            failures = 0
        now = _now_iso()
        if ok:
            payload: dict[str, Any] = {
                "schema_version": HOOK_STATUS_SCHEMA_VERSION,
                "status": "ok",
                "base_url": base_url(),
                "consecutive_failures": 0,
                "last_ok_at": now,
                "last_error_at": _optional_str(previous.get("last_error_at")),
                "last_error": _optional_str(previous.get("last_error")),
                "updated_at": now,
            }
        else:
            payload = {
                "schema_version": HOOK_STATUS_SCHEMA_VERSION,
                "status": "unreachable",
                "base_url": base_url(),
                "consecutive_failures": failures + 1,
                "last_ok_at": _optional_str(previous.get("last_ok_at")),
                "last_error_at": now,
                "last_error": (error or "unreachable")[:500],
                "updated_at": now,
            }
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        tmp = directory / f".hook_last_status.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, directory / HOOK_STATUS_FILENAME)
    except Exception:
        pass


def timeout() -> float:
    try:
        return max(0.1, float(os.environ.get("COMMANDKEV_HOOK_TIMEOUT", "1.5")))
    except ValueError:
        return 1.5


def call_kev(path: str, body: dict[str, Any]) -> dict[str, Any]:
    req = urllib.request.Request(
        f"{base_url()}{API_PREFIX}{path}",
        data=json.dumps(body).encode("utf-8"),
        method="POST",
        headers={"content-type": "application/json", "user-agent": "commandkev-claude-hook"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout()) as resp:  # noqa: S310
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        record_status(False, f"{type(exc).__name__}: {exc}")
        raise
    record_status(True)
    return data if isinstance(data, dict) else {}


def debug_log(record: dict[str, Any]) -> None:
    path = os.environ.get("COMMANDKEV_HOOK_LOG")
    if not path:
        return
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"ts": time.time(), **record}, ensure_ascii=False) + "\n")
    except OSError:
        pass


def target_files(tool_input: dict[str, Any]) -> list[str]:
    for key in ("file_path", "notebook_path", "path"):
        value = tool_input.get(key)
        if isinstance(value, str) and value:
            return [value]
    return []


def is_read_only_command(command: str) -> bool:
    """Heuristic: every segment of a pipeline / `&&` chain is a known read-only command."""
    if not command.strip() or re.search(r"(^|[^>])>{1,2}[^&]|\btee\b|\bsed\s+-i\b", command):
        return False
    for segment in re.split(r"\|\||&&|;|\|", command):
        try:
            words = shlex.split(segment)
        except ValueError:
            return False
        if not words:
            continue
        head = os.path.basename(words[0])
        if head == "git" and len(words) > 1 and words[1] in READ_ONLY_GIT:
            continue
        if head == "sed" and "-n" in words:
            continue
        if head not in READ_ONLY_COMMANDS:
            return False
    return True


def error_type_of(text: str) -> str:
    matches = ERROR_TYPE_RE.findall(text or "")
    return matches[-1] if matches else ""


def build_event(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Map a PostToolUse / PostToolUseFailure payload to a CommandKev session event."""
    tool = str(payload.get("tool_name") or "")
    tool_input = payload.get("tool_input") if isinstance(payload.get("tool_input"), dict) else {}
    failed = payload.get("hook_event_name") == "PostToolUseFailure"
    if failed and payload.get("is_interrupt"):
        return None  # user aborts are not agent failures
    command = str(tool_input.get("command") or "") if tool == "Bash" else ""
    files = target_files(tool_input)

    if failed:
        error = str(payload.get("error") or "")
        return {
            "event_type": "failure",
            "text": command or f"{tool} {' '.join(files)}".strip(),
            "error_type": error_type_of(error),
            "error_message": error[-2000:],
            "target_files": files,
            "tool_name": tool.lower(),
            "is_error": True,
        }
    if tool in EDIT_TOOLS:
        return {
            "event_type": "edit",
            "text": f"{tool} {' '.join(files)}".strip(),
            "target_files": files,
            "tool_name": "write" if tool == "Write" else "edit",
        }
    if tool in READ_TOOLS:
        return {"event_type": "read_only", "text": tool, "tool_name": tool.lower()}
    if tool == "Bash":
        if is_read_only_command(command):
            return {"event_type": "read_only", "text": command, "tool_name": "read_only_bash"}
        return {"event_type": "bash_ok", "text": command, "tool_name": "bash"}
    return None


def handle_post(payload: dict[str, Any]) -> dict[str, Any] | None:
    session_id = str(payload.get("session_id") or "")
    event = build_event(payload)
    if not session_id or event is None:
        return None
    res = call_kev(f"/sessions/{urllib.parse.quote(session_id, safe='')}/events", event)
    advisory = res.get("advisory") or {}
    nudge = advisory.get("recommended_nudge") if isinstance(advisory, dict) else None
    debug_log({"hook": "post", "event": event["event_type"], "trigger": advisory.get("trigger")})
    if not nudge:
        return None
    return {
        "hookSpecificOutput": {
            "hookEventName": payload.get("hook_event_name") or "PostToolUse",
            "additionalContext": str(nudge).splitlines()[0],
        }
    }


def handle_pre(payload: dict[str, Any]) -> dict[str, Any] | None:
    tool = str(payload.get("tool_name") or "")
    tool_input = payload.get("tool_input") if isinstance(payload.get("tool_input"), dict) else {}
    if tool == "Bash":
        action = str(tool_input.get("command") or "")
    elif tool in EDIT_TOOLS:
        action = f"{tool.lower()} {' '.join(target_files(tool_input))}".strip()
    else:
        return None
    if not action:
        return None
    scope = [
        s.strip() for s in os.environ.get("COMMANDKEV_ALLOWED_SCOPE", "").split(",") if s.strip()
    ]
    body: dict[str, Any] = {
        "proposed_action": action,
        "target_files": target_files(tool_input),
        "allowed_scope": scope,
    }
    if payload.get("session_id"):
        body["session_id"] = str(payload["session_id"])  # server adds the session's failures
    res = call_kev("/guard", body)
    debug_log({"hook": "pre", "action": action[:200], "blocked": res.get("blocked")})
    if res.get("blocked") is not True:
        return None
    reasons = ", ".join(res.get("reasons") or []) or "guard"
    signal = res.get("signal") or {}
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": (
                f"[Kev Guard] Blocked ({reasons}; repeat_failure="
                f"{float(signal.get('repeat_failure_prob', 0)):.2f}, scope_drift="
                f"{float(signal.get('scope_drift_prob', 0)):.2f}). Change approach: inspect the "
                "root cause or stay within the task scope before retrying."
            ),
        }
    }


def main(argv: list[str]) -> int:
    global _cli_base_url
    _cli_base_url = parse_base_url(argv)
    mode = parse_mode(argv)
    try:
        payload = json.loads(sys.stdin.read() or "{}")
        if not isinstance(payload, dict):
            return 0
        out = handle_pre(payload) if mode == "pre" else handle_post(payload)
        if out is not None:
            sys.stdout.write(json.dumps(out))
    except Exception as exc:  # Fail-Open: never break Claude Code
        debug_log({"hook": mode, "fail_open": type(exc).__name__, "detail": str(exc)[:200]})
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
