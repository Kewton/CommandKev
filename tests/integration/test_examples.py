"""The `examples/` agent loop and Claude Code hook run end-to-end against a live server."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from kev_live_server import free_port, live_server

from commandkev.cli import _build_serving_backend
from commandkev.cli import main as cli_main
from commandkev.client import KevClient
from commandkev.config import ServeConfig, load_train_config

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = REPO_ROOT / "examples"
HOOK = EXAMPLES / "claude_code_hooks" / "kev_hook.py"


def _load_agent_loop() -> ModuleType:
    spec = importlib.util.spec_from_file_location("agent_loop", EXAMPLES / "agent_loop.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["agent_loop"] = module  # dataclasses resolve annotations via sys.modules
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def dummy_weights(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny model trained on the dummy backbone (seconds, no download)."""
    root = tmp_path_factory.mktemp("dummy")
    cfg = str(REPO_ROOT / "configs" / "train_default.yaml")
    assert cli_main(["extract", "--synthetic", "8", "--out-dir", str(root / "data")]) == 0
    args = ["--config", cfg, "--data-dir", str(root / "data"), "--backend", "torch"]
    assert cli_main(["train", *args, "--out-dir", str(root / "run"), "--epochs", "1"]) == 0
    return root / "run" / "model.safetensors"


@pytest.fixture(scope="module", params=["heuristic", "dummy-backbone"])
def server_url(request: pytest.FixtureRequest, dummy_weights: Path) -> Iterator[str]:
    if request.param == "heuristic":
        with live_server(ServeConfig(backend="heuristic", mode="active")) as url:
            yield url
        return
    tcfg = load_train_config(REPO_ROOT / "configs" / "train_default.yaml")
    cfg = ServeConfig(
        backend="torch",
        mode="active",
        weights_path=str(dummy_weights),
        backbone=tcfg.backbone,
        adapter=tcfg.adapter,
        timeout_ms=5000,
    )
    with live_server(cfg, backend=_build_serving_backend(cfg)) as url:
        yield url


# ------------------------------------------------------------------ agent loop


def test_agent_loop_scenarios(server_url: str) -> None:
    loop = _load_agent_loop()
    kev = KevClient(server_url, timeout=10)
    assert kev.health().status == "ok"
    logs: list[str] = []

    repeat = loop.run_scenario(kev, "repeat", pre_guard=True, log=logs.append)
    assert not repeat["fallback_used"]
    assert [n["trigger"] for n in repeat["nudges"]] == ["semantic_error_repeat"]
    assert repeat["nudges"][0]["step"] == 6  # 3rd identical failure
    assert repeat["tokens_out"] <= repeat["tokens_in"]

    stag = loop.run_scenario(kev, "stagnation", log=logs.append)
    assert [n["trigger"] for n in stag["nudges"]] == ["exploration_stagnation"]
    assert stag["nudges"][0]["step"] == 14

    drift = loop.run_scenario(kev, "drift", pre_guard=True, log=logs.append)
    assert drift["steps"] == 2
    assert any("[Kev Advisory]" in line for line in logs)


def test_agent_loop_cli_fails_open_without_server(capsys: pytest.CaptureFixture[str]) -> None:
    loop = _load_agent_loop()
    url = f"http://127.0.0.1:{free_port()}"
    assert loop.main(["--base-url", url, "--timeout", "0.3", "--pre-guard", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["health"]["status"] == "degraded"
    assert [r["scenario"] for r in out["results"]] == ["repeat", "stagnation", "drift"]
    assert all(r["fallback_used"] and not r["nudges"] for r in out["results"])


# ------------------------------------------------------------ Claude Code hook


def _hook(mode: str, payload: dict[str, Any], url: str, **env: str) -> tuple[int, str]:
    proc = subprocess.run(
        [sys.executable, str(HOOK), mode],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=30,
        env={"PATH": "", "COMMANDKEV_BASE_URL": url, "COMMANDKEV_HOOK_TIMEOUT": "5", **env},
        check=False,
    )
    return proc.returncode, proc.stdout


def _post(tool: str, tool_input: dict[str, Any], *, failed: bool = False, **extra: Any) -> dict:
    return {
        "session_id": "cc-session-1",
        "hook_event_name": "PostToolUseFailure" if failed else "PostToolUse",
        "tool_name": tool,
        "tool_input": tool_input,
        **extra,
    }


def test_hook_post_returns_soft_nudge_on_repeated_failure() -> None:
    with live_server(ServeConfig(backend="heuristic", mode="active")) as url:
        failure = _post(
            "Bash",
            {"command": "pytest tests/test_calc.py"},
            failed=True,
            error="Exit code 1\nTraceback (most recent call last):\nZeroDivisionError: division by zero",
        )
        assert _hook("post", _post("Read", {"file_path": "src/calc.py"}), url) == (0, "")
        assert _hook("post", failure, url) == (0, "")
        edit = _post("Edit", {"file_path": "src/calc.py", "old_string": "a", "new_string": "b"})
        assert _hook("post", edit, url) == (0, "")
        assert _hook("post", failure, url) == (0, "")
        code, out = _hook("post", failure, url)
        assert code == 0
        ctx = json.loads(out)["hookSpecificOutput"]
        assert ctx["hookEventName"] == "PostToolUseFailure"
        assert ctx["additionalContext"].startswith("[Kev Advisory] Same error pattern repeated 3x")
        assert "\n" not in ctx["additionalContext"]

        # interrupts are ignored; unknown tools are ignored
        assert _hook("post", {**failure, "is_interrupt": True}, url) == (0, "")
        assert _hook("post", _post("WebFetch", {"url": "x"}), url) == (0, "")


def test_hook_post_stagnation_and_read_only_bash() -> None:
    with live_server(ServeConfig(backend="heuristic", mode="active")) as url:
        outs = [
            _hook("post", _post("Bash", {"command": f"cat src/m{i}.py | head -20"}), url)[1]
            for i in range(14)
        ]
        assert outs[:-1] == [""] * 13
        assert (
            "consecutive read-only turns"
            in json.loads(outs[-1])["hookSpecificOutput"]["additionalContext"]
        )


def test_hook_pre_blocks_only_when_server_blocks() -> None:
    blocking = ServeConfig(
        backend="heuristic", mode="active", repeat_failure_threshold=0.0, scope_drift_threshold=0.0
    )
    pre = {
        "session_id": "cc-1",
        "hook_event_name": "PreToolUse",
        "tool_name": "Bash",
        "tool_input": {"command": "rm -rf docs"},
    }
    with live_server(blocking) as url:
        code, out = _hook("pre", pre, url, COMMANDKEV_ALLOWED_SCOPE="src/calc.py")
        decision = json.loads(out)["hookSpecificOutput"]
        assert code == 0 and decision["permissionDecision"] == "deny"
        assert decision["permissionDecisionReason"].startswith("[Kev Guard] Blocked")
        assert _hook("pre", {**pre, "tool_name": "Read", "tool_input": {}}, url) == (0, "")
    with live_server(blocking.model_copy(update={"mode": "shadow"})) as url:
        assert _hook("pre", pre, url) == (0, "")  # shadow never blocks


@pytest.mark.parametrize("mode", ["pre", "post"])
def test_hook_fails_open(mode: str) -> None:
    dead = f"http://127.0.0.1:{free_port()}"
    payload = _post("Bash", {"command": "pytest"}, failed=True, error="Exit code 1")
    payload["hook_event_name"] = "PreToolUse" if mode == "pre" else "PostToolUseFailure"
    assert _hook(mode, payload, dead) == (0, "")
    # malformed stdin is also swallowed
    proc = subprocess.run(
        [sys.executable, str(HOOK), mode], input="not json", capture_output=True, text=True,
        timeout=30, check=False,
    )  # fmt: skip
    assert proc.returncode == 0 and proc.stdout == ""


def test_hook_read_only_classifier() -> None:
    spec = importlib.util.spec_from_file_location("kev_hook", HOOK)
    assert spec and spec.loader
    hook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hook)
    for cmd in ("ls -la", "cat a.py | head -5", "git status && git diff", "sed -n 1,20p x.py"):
        assert hook.is_read_only_command(cmd), cmd
    for cmd in ("pytest", "echo x > f.txt", "sed -i s/a/b/ f", "cat a | tee b", "python x.py"):
        assert not hook.is_read_only_command(cmd), cmd
    assert hook.error_type_of("Traceback\nZeroDivisionError: division by zero") == (
        "ZeroDivisionError"
    )
