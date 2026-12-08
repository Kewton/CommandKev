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
from typing import Any

API_PREFIX = "/v1/kev"
EDIT_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}
READ_TOOLS = {"Read", "Grep", "Glob", "LS"}
READ_ONLY_COMMANDS = {
    "ls", "cat", "head", "tail", "less", "more", "grep", "rg", "ag", "find", "fd", "tree",
    "wc", "pwd", "which", "file", "stat", "du", "echo",
}  # fmt: skip
READ_ONLY_GIT = {"status", "log", "diff", "show", "blame", "grep", "branch", "ls-files"}
ERROR_TYPE_RE = re.compile(r"\b([A-Z][A-Za-z0-9_]*(?:Error|Exception|Failure|Fault))\b")


def base_url() -> str:
    raw = os.environ.get("COMMANDKEV_BASE_URL", "").strip() or "http://127.0.0.1:8081"
    if "://" not in raw:
        raw = f"http://{raw}"
    raw = raw.rstrip("/")
    return raw[: -len(API_PREFIX)].rstrip("/") if raw.endswith(API_PREFIX) else raw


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
    with urllib.request.urlopen(req, timeout=timeout()) as resp:  # noqa: S310
        data = json.loads(resp.read().decode("utf-8"))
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
    mode = argv[1] if len(argv) > 1 else "post"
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
