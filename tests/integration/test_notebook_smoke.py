"""Execute the Colab quickstart notebook's cells offline on CPU (#69, #78).

The notebook is split into tagged cells. These tests run the real ``params``,
``helpers``, ``setup``, ``part1_server``, ``part1``, ``part1_custom``,
``part2_data``, ``part2``, ``part3_server``, ``part3`` and ``part4`` cells,
replacing only the settings that need a GPU, a network, OAuth or a real server
process. Every filesystem path is redirected under ``tmp_path``.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import sys
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from kev_live_server import live_server

import commandkev.chunkers as kev_chunkers
import commandkev.client as kev_client
from commandkev.backends.heuristic import HeuristicBackend
from commandkev.cli import _build_serving_backend
from commandkev.client import KevClient
from commandkev.config import ServeConfig, load_serve_config, load_train_config
from commandkev.presets import (
    ResolvedPreset,
    build_serve_config_for_preset,
    lookup_preset,
)
from commandkev.schemas import SpanItem

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "colab_quickstart.ipynb"
SAMPLE_MARKERS = {
    "pytest": "ZeroDivisionError",
    "ts_tsc": "error TS2322",
    "rust_build": "error[E0308]",
    "grep": "timeout_ms",
}


def _notebook() -> dict[str, Any]:
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def _source(cell: dict[str, Any]) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else source


def _cell_by_tag(notebook: dict[str, Any], tag: str) -> dict[str, Any]:
    for cell in notebook["cells"]:
        if cell.get("cell_type") == "code" and tag in cell.get("metadata", {}).get("tags", []):
            return cell
    raise AssertionError(f"notebook has no code cell tagged {tag!r}")


def _exec_cell(namespace: dict[str, Any], notebook: dict[str, Any], tag: str) -> None:
    source = _source(_cell_by_tag(notebook, tag))
    code = compile(source, f"<notebook:{tag}>", "exec", dont_inherit=True)
    exec(code, namespace)


def _exec_source(namespace: dict[str, Any], source: str, tag: str) -> None:
    code = compile(source, f"<notebook:{tag}>", "exec", dont_inherit=True)
    exec(code, namespace)


def _prepare(
    notebook: dict[str, Any], namespace: dict[str, Any], *, use_google_drive: bool = False
) -> dict[str, Any]:
    """Run the real params, helpers and setup cells with the install skipped."""
    _exec_cell(namespace, notebook, "params")
    namespace["USE_GOOGLE_DRIVE"] = False
    namespace["HF_TOKEN_SECRET"] = ""
    _exec_cell(namespace, notebook, "helpers")
    _exec_cell(namespace, notebook, "setup")
    namespace["USE_GOOGLE_DRIVE"] = use_google_drive
    return namespace


def _use_gpu(namespace: dict[str, Any]) -> None:
    """Make the real-model paths see a GPU without changing what they do."""
    namespace["gpu_available"] = lambda: True


def _no_gpu(namespace: dict[str, Any]) -> None:
    """Assert the CPU-only paths explicitly, independent of the test machine."""
    namespace["gpu_available"] = lambda: False


def test_notebook_timeout_constants_are_the_reviewed_values(
    notebook: dict[str, Any], notebook_ns: dict[str, Any]
) -> None:
    _prepare(notebook, notebook_ns)
    assert notebook_ns["CPU_WAIT_TIMEOUT"] == "600"
    assert notebook_ns["SERVER_TIMEOUT_MS"] == 120000
    assert notebook_ns["CLIENT_TIMEOUT_S"] == 150
    assert notebook_ns["PREPARE_ATTEMPTS"] == 3


class _SlowBackend:
    """A `torch` backend that takes longer than the default Fail-Open timeout."""

    backend_name = "torch"

    def __init__(self, inner: HeuristicBackend, delay: float) -> None:
        self.inner = inner
        self.delay = delay
        self.backbone_id = inner.backbone_id
        self.hidden_size = inner.hidden_size

    @property
    def loaded_heads(self) -> list[str]:
        return self.inner.loaded_heads

    def encode_texts(self, texts: list[str]) -> Any:
        return self.inner.encode_texts(texts)

    def score_spans(self, **kwargs: Any) -> Any:
        time.sleep(self.delay)
        return self.inner.score_spans(**kwargs)

    def score_guard(self, **kwargs: Any) -> Any:
        time.sleep(self.delay)
        return self.inner.score_guard(**kwargs)


def _fake_run_kev(namespace: dict[str, Any], calls: list[tuple[str, ...]]) -> Any:
    """Record commands and report a successful up / stopped down without a real server."""

    def fake_run_kev(*args: Any, check: bool = True) -> Any:
        calls.append(tuple(str(arg) for arg in args))
        if args[0] == "down":
            return namespace["CommandResult"](returncode=0, stdout='{"status": "stopped"}')
        return namespace["CommandResult"](returncode=0, stdout="")

    return fake_run_kev


def _fake_result(
    request: dict[str, Any],
    *,
    backend: str = "heuristic",
    fallback: bool = False,
    tokens_in: int = 10,
    tokens_out: int = 5,
) -> dict[str, Any]:
    return {
        "intent": request["intent"],
        "source_type": request["source_type"],
        "tool_name": request["tool_name"],
        "token_budget": request["token_budget"],
        "raw_text": request["raw_text"],
        "selected_text": "selected",
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "reduction": 1.0 - tokens_out / tokens_in,
        "backend_used": backend,
        "fallback_used": fallback,
        "fallback_reason": "timeout" if fallback else None,
        "server_latency_ms": 1.0,
        "client_wall_ms": 1.0,
        "kept_lines": ["selected"],
        "dropped_lines": [],
    }


def _patch_fast_scoring(namespace: dict[str, Any], calls: list[dict[str, Any]]) -> None:
    def fake_prepare(base_url: str, request: dict[str, Any], **kwargs: Any) -> None:
        calls.append(dict(request))

    def fake_score(base_url: str, request: dict[str, Any]) -> dict[str, Any]:
        return _fake_result(request)

    def fake_nudge(base_url: str) -> dict[str, Any]:
        return {"nudges": [], "backend_used": "heuristic", "fallback_used": False}

    namespace["prepare_with_log"] = fake_prepare
    namespace["score_request"] = fake_score
    namespace["nudge_demo"] = fake_nudge


@pytest.fixture()
def notebook() -> dict[str, Any]:
    return _notebook()


@pytest.fixture()
def notebook_ns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setenv("KEV_NOTEBOOK_SKIP_INSTALL", "1")
    monkeypatch.setenv("KEV_WORK_ROOT", str(tmp_path / "workspace"))
    monkeypatch.setenv("KEV_DRIVE_ROOT", str(tmp_path / "workspace"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_home"))
    monkeypatch.setenv("COMMANDKEV_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("COMMANDKEV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("KEV_PART1_BASE_URL", raising=False)
    monkeypatch.delenv("KEV_PART3_BASE_URL", raising=False)
    return {"__name__": "colab_quickstart_smoke"}


def test_notebook_extracts_bundled_configs_into_an_empty_directory(
    notebook: dict[str, Any], notebook_ns: dict[str, Any], tmp_path: Path
) -> None:
    _prepare(notebook, notebook_ns)
    hf_home = Path(notebook_ns["os"].environ["HF_HOME"])
    assert hf_home.is_dir()
    assert tmp_path in hf_home.parents

    destination = tmp_path / "empty" / "configs"
    paths = notebook_ns["extract_bundled_configs"](destination)
    assert {"train_default.yaml", "preset_qwen3_0.6b.yaml"} <= set(paths)
    for name, path in paths.items():
        assert path == destination / name
        assert path.is_file()
    expected = (
        REPO_ROOT / "src" / "commandkev" / "resources" / "configs" / "train_default.yaml"
    ).read_text(encoding="utf-8")
    assert (destination / "train_default.yaml").read_text(encoding="utf-8") == expected


def test_samples_match_between_bundled_scenarios_and_inline_fallback(
    notebook: dict[str, Any], notebook_ns: dict[str, Any]
) -> None:
    _prepare(notebook, notebook_ns)
    bundled_text = notebook_ns["_bundled_scenarios_text"]()
    assert bundled_text is not None
    assert "/*SCENARIOS_JSON_START*/" in bundled_text
    bundled = notebook_ns["load_sample_scenarios"]()
    for key in notebook_ns["SAMPLE_KEYS"]:
        assert key in bundled, key

    notebook_ns["_bundled_scenarios_text"] = lambda: None
    inline = notebook_ns["load_sample_scenarios"]()
    assert set(inline) == {"pytest", "ts_tsc", "rust_build", "grep"}
    for key in notebook_ns["SAMPLE_KEYS"]:
        assert inline[key] == bundled[key], key
        assert notebook_ns["get_sample"](key) == inline[key]


def test_missing_bundled_samples_are_filled_from_the_embedded_copy(
    notebook: dict[str, Any], notebook_ns: dict[str, Any]
) -> None:
    _prepare(notebook, notebook_ns)
    inline = notebook_ns["_INLINE_SCENARIOS"]
    inline_map = {entry["key"]: entry for entry in inline}
    only_pytest = [inline_map["pytest"]]
    payload = "/*SCENARIOS_JSON_START*/" + json.dumps(only_pytest) + "/*SCENARIOS_JSON_END*/"
    notebook_ns["_bundled_scenarios_text"] = lambda: payload

    scenarios = notebook_ns["load_sample_scenarios"]()
    assert set(scenarios) == {"pytest", "ts_tsc", "rust_build", "grep"}
    assert scenarios["pytest"] == inline_map["pytest"]
    for key in ("ts_tsc", "rust_build", "grep"):
        assert scenarios[key] == inline_map[key]


def test_part1_runs_every_sample_without_restarting_the_server(
    notebook: dict[str, Any],
    notebook_ns: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare(notebook, notebook_ns)
    _no_gpu(notebook_ns)
    calls: list[tuple[str, ...]] = []

    def forbidden_run_kev(*args: Any, check: bool = True) -> Any:
        calls.append(tuple(str(arg) for arg in args))
        raise AssertionError("Part 1 must not start a server when KEV_PART1_BASE_URL is set")

    notebook_ns["run_kev"] = forbidden_run_kev
    with live_server(ServeConfig(backend="heuristic", mode="active")) as url:
        monkeypatch.setenv("KEV_PART1_BASE_URL", url)
        for key in ("pytest", "ts_tsc", "rust_build", "grep"):
            notebook_ns["PART1_SAMPLE"] = key
            _exec_cell(notebook_ns, notebook, "part1")

    assert calls == []
    results = notebook_ns["PART1_RESULTS"]
    assert set(results) == set(SAMPLE_MARKERS)
    for key, marker in SAMPLE_MARKERS.items():
        result = results[key]
        assert result["backend_used"] == "heuristic"
        assert result["fallback_used"] is False
        assert result["tokens_out"] < result["tokens_in"]
        assert 0.0 < result["reduction"] <= 1.0
        assert result["kept_lines"]
        assert marker in result["selected_text"]

    nudge_result = notebook_ns["PART1_NUDGE_RESULT"]
    assert nudge_result["backend_used"] == "heuristic"
    assert nudge_result["fallback_used"] is False
    nudges = notebook_ns["PART1_NUDGES"]
    assert [nudge["trigger"] for nudge in nudges] == ["semantic_error_repeat"]
    assert nudges[0]["step"] == 6
    assert nudges[0]["nudge"].startswith("[Kev Advisory] Same error pattern repeated 3x")
    output = capsys.readouterr().out
    assert "The server stays running" in output
    assert "fallback_used=False" in output


def test_part1_custom_scores_a_pasted_log(
    notebook: dict[str, Any],
    notebook_ns: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare(notebook, notebook_ns)
    pasted = (
        "Traceback (most recent call last):\n"
        '  File "src/app.py", line 4, in handler\n'
        "ValueError: unexpected value\n" + "noise line\n" * 200
    )
    source = _source(_cell_by_tag(notebook, "part1_custom")).replace(
        notebook_ns["CUSTOM_LOG_PLACEHOLDER"], pasted
    )
    assert source != _source(_cell_by_tag(notebook, "part1_custom"))
    assert 'CUSTOM_LOG = r"""' in source
    with live_server(ServeConfig(backend="heuristic", mode="active")) as url:
        monkeypatch.setenv("KEV_PART1_BASE_URL", url)
        _exec_source(notebook_ns, source, "part1_custom")

    result = notebook_ns["PART1_RESULTS"]["custom"]
    assert result["backend_used"] == "heuristic"
    assert result["fallback_used"] is False
    assert "ValueError" in result["selected_text"]
    assert result["tokens_out"] < result["tokens_in"]
    raw_lines = [line for line in pasted.splitlines() if line.strip()]
    assert len(result["kept_lines"]) + len(result["dropped_lines"]) == len(raw_lines)
    assert result["dropped_lines"]
    assert "=== Part 1 — your own tool output ===" in capsys.readouterr().out


def test_line_status_matches_duplicate_lines_one_for_one(
    notebook: dict[str, Any], notebook_ns: dict[str, Any]
) -> None:
    _prepare(notebook, notebook_ns)
    kept, dropped = notebook_ns["_line_status"]("noise\nnoise\nnoise\nkept\n", "kept\nnoise\n")
    assert kept == ["noise", "kept"]
    assert dropped == ["noise", "noise"]


def test_part1_custom_shows_usage_while_the_placeholder_remains(
    notebook: dict[str, Any], notebook_ns: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare(notebook, notebook_ns)
    _exec_cell(notebook_ns, notebook, "part1_custom")
    output = capsys.readouterr().out
    assert "still the placeholder" in output
    assert "custom" not in notebook_ns["PART1_RESULTS"]


def test_part1_up_failure_stops_the_server_and_keeps_the_error(
    notebook: dict[str, Any],
    notebook_ns: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare(notebook, notebook_ns)
    _use_gpu(notebook_ns)
    monkeypatch.delenv("KEV_PART1_BASE_URL", raising=False)
    calls: list[tuple[str, ...]] = []
    down_calls = 0

    def fake_run_kev(*args: Any, check: bool = True) -> Any:
        nonlocal down_calls
        calls.append(tuple(str(arg) for arg in args))
        if args[0] == "up":
            raise RuntimeError("simulated up failure")
        if args[0] == "down":
            down_calls += 1
            if down_calls == 1:
                return notebook_ns["CommandResult"](returncode=0, stdout='{"status": "stopped"}')
            return notebook_ns["CommandResult"](returncode=1, stdout='{"status": "error"}')
        return notebook_ns["CommandResult"](returncode=0, stdout="")

    notebook_ns["run_kev"] = fake_run_kev
    notebook_ns["_server_is_alive"] = lambda url: False
    notebook_ns["PART1_BACKEND"] = "preset"
    with pytest.raises(RuntimeError, match="simulated up failure"):
        _exec_cell(notebook_ns, notebook, "part1_server")

    names = [call[0] for call in calls]
    assert names[0] == "down"
    assert "pull" in names
    assert names.count("up") == 1
    assert names[-1] == "down"
    assert down_calls == 2
    assert notebook_ns["SERVER_STATE"].get("kind") is None
    output = capsys.readouterr().out
    assert "did not confirm a stop" in output
    assert "GPU memory is free" not in output.split("did not confirm a stop", 1)[1]
    assert "may still be running" in output
    assert "kev logs" in output
    assert "port 8081" in output


def test_part1_heuristic_starts_its_own_server_and_ignores_stale_url(
    notebook: dict[str, Any],
    notebook_ns: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _prepare(notebook, notebook_ns)
    _no_gpu(notebook_ns)
    monkeypatch.delenv("KEV_PART1_BASE_URL", raising=False)
    calls: list[tuple[str, ...]] = []
    prepared: list[dict[str, Any]] = []
    notebook_ns["run_kev"] = _fake_run_kev(notebook_ns, calls)
    notebook_ns["_server_is_alive"] = lambda url: bool(notebook_ns["SERVER_STATE"].get("kind"))
    _patch_fast_scoring(notebook_ns, prepared)
    notebook_ns["PART1_BASE_URL"] = "http://127.0.0.1:9"  # stale value from an earlier run
    notebook_ns["PART1_BACKEND"] = "heuristic"
    _exec_cell(notebook_ns, notebook, "part1")

    assert calls[0] == ("down", "--json")
    assert calls[1] == (
        "up",
        "--backend",
        "heuristic",
        "--mode",
        "active",
        "--wait-timeout",
        "60",
    )
    assert len(prepared) == 1
    assert prepared[0]["raw_text"] == notebook_ns["get_sample"]("pytest")["raw_text"]
    assert notebook_ns["PART1_BASE_URL"] == "http://127.0.0.1:8081"
    assert notebook_ns["SERVER_STATE"]["kind"] == "heuristic"


def test_part1_reuses_the_server_when_the_sample_changes(
    notebook: dict[str, Any], notebook_ns: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare(notebook, notebook_ns)
    _use_gpu(notebook_ns)
    calls: list[tuple[str, ...]] = []
    prepared: list[dict[str, Any]] = []
    notebook_ns["run_kev"] = _fake_run_kev(notebook_ns, calls)
    notebook_ns["_server_is_alive"] = lambda url: bool(notebook_ns["SERVER_STATE"].get("kind"))
    _patch_fast_scoring(notebook_ns, prepared)

    _exec_cell(notebook_ns, notebook, "part1_server")
    notebook_ns["PART1_SAMPLE"] = "pytest"
    _exec_cell(notebook_ns, notebook, "part1")
    notebook_ns["PART1_SAMPLE"] = "ts_tsc"
    _exec_cell(notebook_ns, notebook, "part1")

    names = [call[0] for call in calls]
    assert names.count("up") == 1
    assert names.count("down") == 1
    assert [item["raw_text"] for item in prepared] == [
        notebook_ns["get_sample"]("pytest")["raw_text"],
        notebook_ns["get_sample"]("ts_tsc")["raw_text"],
    ]
    assert "Reusing the running server" in capsys.readouterr().out


def test_part1_restarts_a_server_that_is_not_reachable(
    notebook: dict[str, Any], notebook_ns: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare(notebook, notebook_ns)
    _use_gpu(notebook_ns)
    calls: list[tuple[str, ...]] = []
    notebook_ns["run_kev"] = _fake_run_kev(notebook_ns, calls)
    notebook_ns["_server_is_alive"] = lambda url: False
    notebook_ns["PART1_BACKEND"] = "preset"
    notebook_ns["PART1_PRESET"] = "qwen3-0.6b"
    notebook_ns["SERVER_STATE"].update(
        kind="preset", target="preset:qwen3-0.6b", url="http://127.0.0.1:8081"
    )
    _exec_cell(notebook_ns, notebook, "part1_server")

    names = [call[0] for call in calls]
    assert names[0] == "down"
    assert "pull" in names and "up" in names
    assert names.index("down") < names.index("up")
    assert notebook_ns["SERVER_STATE"]["kind"] == "preset"
    assert "not reachable" in capsys.readouterr().out


def test_part1_switches_backend_and_preset_with_down_then_up(
    notebook: dict[str, Any], notebook_ns: dict[str, Any]
) -> None:
    _prepare(notebook, notebook_ns)
    _use_gpu(notebook_ns)
    calls: list[tuple[str, ...]] = []
    notebook_ns["run_kev"] = _fake_run_kev(notebook_ns, calls)
    notebook_ns["_server_is_alive"] = lambda url: bool(notebook_ns["SERVER_STATE"].get("kind"))

    notebook_ns["PART1_BACKEND"] = "preset"
    notebook_ns["PART1_PRESET"] = "qwen3-0.6b"
    _exec_cell(notebook_ns, notebook, "part1_server")
    notebook_ns["PART1_BACKEND"] = "heuristic"
    _exec_cell(notebook_ns, notebook, "part1_server")
    notebook_ns["PART1_BACKEND"] = "preset"
    notebook_ns["PART1_PRESET"] = "qwen3.5-4b"
    _exec_cell(notebook_ns, notebook, "part1_server")

    names = [call[0] for call in calls]
    assert names == ["down", "pull", "up", "down", "up", "down", "pull", "up"]
    assert calls[4][:3] == ("up", "--backend", "heuristic")
    assert calls[-1][1:3] == ("--preset", "qwen3.5-4b")
    assert notebook_ns["SERVER_STATE"]["target"] == "preset:qwen3.5-4b"


def test_part1_refuses_to_start_when_down_is_not_stopped(
    notebook: dict[str, Any], notebook_ns: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare(notebook, notebook_ns)
    _use_gpu(notebook_ns)
    calls: list[tuple[str, ...]] = []

    def fake_run_kev(*args: Any, check: bool = True) -> Any:
        calls.append(tuple(str(arg) for arg in args))
        if args[0] == "down":
            return notebook_ns["CommandResult"](returncode=1, stdout='{"status": "unmanaged"}')
        return notebook_ns["CommandResult"](returncode=0, stdout="")

    notebook_ns["run_kev"] = fake_run_kev
    notebook_ns["PART1_BACKEND"] = "preset"
    notebook_ns["PART1_PRESET"] = "qwen3-0.6b"
    with pytest.raises(RuntimeError, match="Could not stop the server") as excinfo:
        _exec_cell(notebook_ns, notebook, "part1_server")

    assert [call[0] for call in calls] == ["down"]
    output = capsys.readouterr().out
    assert "did not confirm a stop" in output
    message = str(excinfo.value)
    assert "Another server may be using port 8081" in message
    assert "restart the runtime" in message
    assert "--force" not in message


def test_without_a_gpu_part1_preset_stops_before_any_command(
    notebook: dict[str, Any],
    notebook_ns: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare(notebook, notebook_ns)
    monkeypatch.delenv("KEV_PART1_BASE_URL", raising=False)
    calls: list[tuple[str, ...]] = []
    notebook_ns["run_kev"] = _fake_run_kev(notebook_ns, calls)
    notebook_ns["gpu_available"] = lambda: False
    notebook_ns["CONTINUE_ON_CPU"] = False
    notebook_ns["PART1_BACKEND"] = "preset"
    with pytest.raises(RuntimeError, match="No GPU detected") as excinfo:
        _exec_cell(notebook_ns, notebook, "part1_server")

    assert calls == []
    message = str(excinfo.value)
    assert "Runtime > Change runtime type" in message
    assert "T4 GPU" in message
    assert "run the notebook from the first cell again" in message
    assert "CONTINUE_ON_CPU=True and run the Settings cell" in message
    assert "PART1_BACKEND='heuristic'" in message
    assert "CONFIG_PRESET" not in message
    assert "request" in message
    assert notebook_ns["SERVER_STATE"]["kind"] is None


def test_continue_on_cpu_runs_part1_to_the_end_with_a_longer_timeout(
    notebook: dict[str, Any],
    notebook_ns: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare(notebook, notebook_ns)
    monkeypatch.delenv("KEV_PART1_BASE_URL", raising=False)
    calls: list[tuple[str, ...]] = []
    prepared: list[dict[str, Any]] = []
    notebook_ns["run_kev"] = _fake_run_kev(notebook_ns, calls)
    notebook_ns["_server_is_alive"] = lambda url: bool(notebook_ns["SERVER_STATE"].get("kind"))
    _patch_fast_scoring(notebook_ns, prepared)
    notebook_ns["gpu_available"] = lambda: False
    notebook_ns["CONTINUE_ON_CPU"] = True
    notebook_ns["PART1_BACKEND"] = "preset"
    notebook_ns["PART1_SAMPLE"] = "pytest"

    _exec_cell(notebook_ns, notebook, "part1_server")
    _exec_cell(notebook_ns, notebook, "part1")

    up_calls = [call for call in calls if call[0] == "up"]
    assert len(up_calls) == 1
    up = up_calls[0]
    assert up[up.index("--wait-timeout") + 1] == notebook_ns["CPU_WAIT_TIMEOUT"]
    timeout_config = Path(up[up.index("--config") + 1])
    assert yaml.safe_load(timeout_config.read_text(encoding="utf-8")) == {
        "timeout_ms": notebook_ns["SERVER_TIMEOUT_MS"]
    }
    assert notebook_ns["PART1_RESULTS"]["pytest"]["fallback_used"] is False
    output = capsys.readouterr().out
    assert "CONTINUE_ON_CPU=True" in output
    assert "WARNING: no GPU detected" in output


def test_without_a_gpu_part2_stops_before_creating_data(
    notebook: dict[str, Any], notebook_ns: dict[str, Any]
) -> None:
    _prepare(notebook, notebook_ns)
    calls: list[tuple[str, ...]] = []
    notebook_ns["run_kev"] = _fake_run_kev(notebook_ns, calls)
    notebook_ns["gpu_available"] = lambda: False
    notebook_ns["CONTINUE_ON_CPU"] = False
    notebook_ns.update(
        {
            "DATA_MODE": "synthetic",
            "CONFIG_PRESET": "preset_qwen3_0.6b.yaml",
            "EPOCHS": 1,
            "NUM_TASKS": 2,
            "BACKEND": "torch",
            "DOWNLOAD_WEIGHTS": False,
        }
    )
    with pytest.raises(RuntimeError, match="Part 2 training") as excinfo:
        _exec_cell(notebook_ns, notebook, "part2")

    message = str(excinfo.value)
    assert "train on the CPU" in message
    assert "CONFIG_PRESET='train_default.yaml'" in message
    assert "PART1_BACKEND" not in message
    assert "timeout_ms" not in message
    assert "request" not in message
    assert calls == []
    assert "DATA_DIR" not in notebook_ns


def test_without_a_gpu_part3_stops_before_starting_the_weights(
    notebook: dict[str, Any],
    notebook_ns: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _prepare(notebook, notebook_ns)
    monkeypatch.delenv("KEV_PART3_BASE_URL", raising=False)
    calls: list[tuple[str, ...]] = []
    notebook_ns["run_kev"] = _fake_run_kev(notebook_ns, calls)
    notebook_ns["gpu_available"] = lambda: False
    notebook_ns["CONTINUE_ON_CPU"] = False
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"weights")
    config = tmp_path / "serve_config.yaml"
    config.write_text(
        "backend: auto\n"
        "mode: active\n"
        "backbone:\n"
        "  kind: auto\n"
        "  backbone_id: Qwen/Qwen3-0.6B-Base\n",
        encoding="utf-8",
    )
    notebook_ns["WEIGHTS"] = weights
    notebook_ns["PART2_SERVE_CONFIG"] = config
    with pytest.raises(RuntimeError, match="Part 3 with the trained weights") as excinfo:
        _exec_cell(notebook_ns, notebook, "part3_server")

    message = str(excinfo.value)
    assert "inference on the CPU" in message
    assert "CONFIG_PRESET='train_default.yaml' and rerun Part 2" in message
    assert "PART1_BACKEND" not in message
    assert "timeout_ms" not in message
    assert calls == []
    assert notebook_ns["SERVER_STATE"]["kind"] is None


def test_slow_real_model_needs_the_notebook_timeout_to_avoid_fallback(
    notebook: dict[str, Any], notebook_ns: dict[str, Any], tmp_path: Path
) -> None:
    _prepare(notebook, notebook_ns)
    request = notebook_ns["sample_request"]("pytest")
    base = tmp_path / "serve_base.yaml"
    base.write_text("backend: torch\nmode: active\n", encoding="utf-8")

    def score(timeout_ms: int) -> Any:
        path = notebook_ns["write_timeout_config"](
            base, tmp_path / f"serve_{timeout_ms}.yaml", timeout_ms
        )
        config = load_serve_config(path)
        assert config.timeout_ms == timeout_ms
        backend = _SlowBackend(HeuristicBackend(), delay=0.8)
        with live_server(config, backend=backend) as url:
            return KevClient(url, timeout=notebook_ns["CLIENT_TIMEOUT_S"]).score_spans(**request)

    default = score(notebook_ns["DEFAULT_SERVER_TIMEOUT_MS"])
    assert default.fallback_used is True
    assert default.fallback_reason in {"timeout", "semaphore_timeout"}

    extended = score(notebook_ns["SERVER_TIMEOUT_MS"])
    assert extended.fallback_used is False
    assert extended.backend_used == "torch"


def test_timeout_only_config_keeps_the_preset_model(
    notebook: dict[str, Any], notebook_ns: dict[str, Any], tmp_path: Path
) -> None:
    _prepare(notebook, notebook_ns)
    path = notebook_ns["write_timeout_config"](None, tmp_path / "part1_timeout.yaml")
    base_cfg = load_serve_config(path)
    assert base_cfg.timeout_ms == notebook_ns["SERVER_TIMEOUT_MS"]

    meta = tmp_path / "meta.json"
    meta.write_text(
        json.dumps(
            {
                "backbone_id": "Qwen/Qwen3-0.6B-Base",
                "backbone_hidden_size": 1024,
                "adapter_config": {},
            }
        ),
        encoding="utf-8",
    )
    weights = tmp_path / "weights.safetensors"
    weights.write_bytes(b"weights")
    resolved = ResolvedPreset(
        spec=lookup_preset("qwen3-0.6b"),
        preset_root=tmp_path,
        preset_dir=tmp_path,
        weights_path=weights,
        meta_path=meta,
        downloaded=True,
    )
    built = build_serve_config_for_preset(
        resolved, base_cfg=base_cfg, backend="auto", mode="active"
    )
    assert built.timeout_ms == notebook_ns["SERVER_TIMEOUT_MS"]
    assert built.backend == "auto"
    assert built.mode == "active"
    assert built.backbone.backbone_id == "Qwen/Qwen3-0.6B-Base"
    assert built.weights_path == str(weights)


def test_timeout_config_copies_the_serve_config(
    notebook: dict[str, Any], notebook_ns: dict[str, Any], tmp_path: Path
) -> None:
    _prepare(notebook, notebook_ns)
    train = load_train_config(REPO_ROOT / "configs" / "preset_qwen3_0.6b.yaml")
    source = tmp_path / "serve_config.yaml"
    source.write_text(
        yaml.safe_dump(
            {
                "backend": "auto",
                "mode": "active",
                "backbone": train.backbone.model_dump(mode="json"),
                "adapter": train.adapter.model_dump(mode="json"),
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    derived = notebook_ns["write_timeout_config"](
        source, tmp_path / "notebook" / "part3_serve_config.yaml"
    )
    loaded = load_serve_config(derived)
    assert loaded.timeout_ms == notebook_ns["SERVER_TIMEOUT_MS"]
    assert loaded.backbone == train.backbone
    assert loaded.adapter == train.adapter


def test_part3_stops_the_part1_server_before_switching_models(
    notebook: dict[str, Any],
    notebook_ns: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _prepare(notebook, notebook_ns)
    _use_gpu(notebook_ns)
    monkeypatch.delenv("KEV_PART3_BASE_URL", raising=False)
    calls: list[tuple[str, ...]] = []
    notebook_ns["run_kev"] = _fake_run_kev(notebook_ns, calls)

    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"weights")
    config = tmp_path / "serve_config.yaml"
    config.write_text("backend: auto\nmode: active\n", encoding="utf-8")
    notebook_ns["WEIGHTS"] = weights
    notebook_ns["PART2_SERVE_CONFIG"] = config
    notebook_ns["SERVER_STATE"].update(
        kind="preset", target="preset:qwen3-0.6b", url="http://127.0.0.1:8081"
    )
    _exec_cell(notebook_ns, notebook, "part3_server")

    derived = (
        Path(notebook_ns["os"].environ["KEV_WORK_ROOT"])
        / "notebook_configs"
        / "part3_serve_config.yaml"
    )
    assert derived.is_file()
    derived_payload = yaml.safe_load(derived.read_text(encoding="utf-8"))
    assert derived_payload["timeout_ms"] == notebook_ns["SERVER_TIMEOUT_MS"]
    assert derived_payload["backend"] == "auto"
    assert derived_payload["mode"] == "active"
    assert "timeout_ms" not in config.read_text(encoding="utf-8")
    assert calls[0] == ("down", "--json")
    assert calls[1] == (
        "up",
        "--config",
        str(derived),
        "--weights",
        str(weights),
        "--mode",
        "active",
        "--wait-timeout",
        "300",
    )
    assert notebook_ns["SERVER_STATE"]["kind"] == "weights"
    assert notebook_ns["SERVER_STATE"]["target"] == f"weights:{weights}|{config}"


def test_part3_continues_on_cpu_and_uses_a_longer_wait_timeout(
    notebook: dict[str, Any],
    notebook_ns: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare(notebook, notebook_ns)
    _no_gpu(notebook_ns)
    monkeypatch.delenv("KEV_PART3_BASE_URL", raising=False)
    calls: list[tuple[str, ...]] = []
    notebook_ns["run_kev"] = _fake_run_kev(notebook_ns, calls)
    notebook_ns["CONTINUE_ON_CPU"] = True

    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"weights")
    config = tmp_path / "serve_config.yaml"
    config.write_text(
        "backend: auto\n"
        "mode: active\n"
        "backbone:\n"
        "  kind: auto\n"
        "  backbone_id: Qwen/Qwen3-0.6B-Base\n",
        encoding="utf-8",
    )
    notebook_ns["WEIGHTS"] = weights
    notebook_ns["PART2_SERVE_CONFIG"] = config
    _exec_cell(notebook_ns, notebook, "part3_server")

    up = next(call for call in calls if call[0] == "up")
    assert up[up.index("--wait-timeout") + 1] == notebook_ns["CPU_WAIT_TIMEOUT"]
    derived = Path(up[up.index("--config") + 1])
    assert load_serve_config(derived).timeout_ms == notebook_ns["SERVER_TIMEOUT_MS"]
    assert "CONTINUE_ON_CPU=True" in capsys.readouterr().out


def test_part3_restarts_when_only_the_serve_config_changes(
    notebook: dict[str, Any],
    notebook_ns: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare(notebook, notebook_ns)
    _use_gpu(notebook_ns)
    monkeypatch.delenv("KEV_PART3_BASE_URL", raising=False)
    calls: list[tuple[str, ...]] = []
    notebook_ns["run_kev"] = _fake_run_kev(notebook_ns, calls)
    notebook_ns["_server_is_alive"] = lambda url: bool(notebook_ns["SERVER_STATE"].get("kind"))

    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"weights")
    first = tmp_path / "serve_config.yaml"
    first.write_text("backend: auto\nmode: active\n", encoding="utf-8")
    second = tmp_path / "serve_config_2.yaml"
    second.write_text("backend: auto\nmode: active\n", encoding="utf-8")
    notebook_ns["WEIGHTS"] = weights
    notebook_ns["PART2_SERVE_CONFIG"] = first
    derived = (
        Path(notebook_ns["os"].environ["KEV_WORK_ROOT"])
        / "notebook_configs"
        / "part3_serve_config.yaml"
    )

    _exec_cell(notebook_ns, notebook, "part3_server")
    assert notebook_ns["SERVER_STATE"]["target"] == f"weights:{weights}|{first}"
    assert derived.is_file()

    derived.write_text("SENTINEL\n", encoding="utf-8")
    _exec_cell(notebook_ns, notebook, "part3_server")
    assert [call[0] for call in calls] == ["down", "up"]
    assert derived.read_text(encoding="utf-8") == "SENTINEL\n", "reuse must not rewrite"
    assert "Reusing the running server" in capsys.readouterr().out

    notebook_ns["PART2_SERVE_CONFIG"] = second
    _exec_cell(notebook_ns, notebook, "part3_server")
    assert [call[0] for call in calls] == ["down", "up", "down", "up"]
    assert notebook_ns["SERVER_STATE"]["target"] == f"weights:{weights}|{second}"
    assert load_serve_config(derived).timeout_ms == notebook_ns["SERVER_TIMEOUT_MS"]


def test_part3_reuses_the_trained_server_when_run_twice(
    notebook: dict[str, Any],
    notebook_ns: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare(notebook, notebook_ns)
    _no_gpu(notebook_ns)
    monkeypatch.delenv("KEV_PART3_BASE_URL", raising=False)
    calls: list[tuple[str, ...]] = []
    prepared: list[dict[str, Any]] = []
    notebook_ns["run_kev"] = _fake_run_kev(notebook_ns, calls)
    notebook_ns["_server_is_alive"] = lambda url: bool(notebook_ns["SERVER_STATE"].get("kind"))
    _patch_fast_scoring(notebook_ns, prepared)

    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"weights")
    config = tmp_path / "serve_config.yaml"
    config.write_text("backend: auto\nmode: active\n", encoding="utf-8")
    notebook_ns["WEIGHTS"] = weights
    notebook_ns["PART2_SERVE_CONFIG"] = config

    _exec_cell(notebook_ns, notebook, "part3_server")
    _exec_cell(notebook_ns, notebook, "part3")
    _exec_cell(notebook_ns, notebook, "part3")

    names = [call[0] for call in calls]
    assert names.count("up") == 1
    assert names.count("down") == 1
    assert notebook_ns["SERVER_STATE"]["kind"] == "weights"
    assert len(prepared) == 2
    output = capsys.readouterr().out
    assert "Reusing the running server" in output
    assert "The server stays running" in output
    assert "Part 1 has no result for 'pytest'" in output


def test_part2_then_part3_and_part4_run_end_to_end(
    notebook: dict[str, Any],
    notebook_ns: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare(notebook, notebook_ns)
    _no_gpu(notebook_ns)
    notebook_ns.update(
        {
            "DATA_MODE": "synthetic",
            "CONFIG_PRESET": "train_default.yaml",
            "EPOCHS": 1,
            "NUM_TASKS": 4,
            "BACKEND": "torch",
            "DOWNLOAD_WEIGHTS": False,
        }
    )
    _exec_cell(notebook_ns, notebook, "part2_data")
    assert Path(notebook_ns["DATA_DIR"]).name == "synthetic"
    _exec_cell(notebook_ns, notebook, "part2")

    run_dir = Path(notebook_ns["PART2_RUN_DIR"])
    for name in (
        "model.safetensors",
        "model.head_meta.json",
        "serve_config.yaml",
        "train_log.jsonl",
        "train.json",
        "calibration.json",
        "eval.json",
        "bench.json",
    ):
        assert (run_dir / name).is_file(), name

    serve_cfg = load_serve_config(run_dir / "serve_config.yaml")
    train_cfg = load_train_config(notebook_ns["CONFIG_PATH"])
    assert serve_cfg.backend == "auto"
    assert serve_cfg.mode == "active"
    assert serve_cfg.timeout_ms == notebook_ns["DEFAULT_SERVER_TIMEOUT_MS"]
    assert "timeout_ms" not in (run_dir / "serve_config.yaml").read_text(encoding="utf-8")
    assert serve_cfg.backbone == train_cfg.backbone
    assert serve_cfg.adapter == train_cfg.adapter
    serving_cfg = serve_cfg.model_copy(update={"weights_path": str(run_dir / "model.safetensors")})
    serving_backend = _build_serving_backend(serving_cfg)
    scored = serving_backend.score_spans(
        intent="Fix ZeroDivisionError in src/calc.py",
        spans=[
            SpanItem(
                span_id="s1",
                text="Traceback\nZeroDivisionError: division by zero",
                protected=True,
            )
        ],
    )
    assert len(scored.calibrated_probs) == 1

    weights_sha256 = hashlib.sha256((run_dir / "model.safetensors").read_bytes()).hexdigest()
    head_meta = json.loads((run_dir / "model.head_meta.json").read_text(encoding="utf-8"))
    assert head_meta["weights_sha256"] == weights_sha256

    # Part 1 runs first so Part 3 has a result to compare with; Part 3 then uses the
    # trained weights served from serving_cfg (a real server built from the weights).
    with live_server(ServeConfig(backend="heuristic", mode="active")) as part1_url:
        monkeypatch.setenv("KEV_PART1_BASE_URL", part1_url)
        _exec_cell(notebook_ns, notebook, "part1")
    assert notebook_ns["PART1_RESULTS"]["pytest"]["backend_used"] == "heuristic"

    with live_server(serving_cfg, backend=serving_backend) as part3_url:
        monkeypatch.setenv("KEV_PART3_BASE_URL", part3_url)
        _exec_cell(notebook_ns, notebook, "part3_server")
        _exec_cell(notebook_ns, notebook, "part3")
        _exec_cell(notebook_ns, notebook, "part3")  # running the same cell twice is safe

    result = notebook_ns["PART3_RESULTS"]["pytest"]
    assert result["backend_used"] == "torch"
    assert result["fallback_used"] is False
    assert result["token_budget"] == notebook_ns["get_sample"]("pytest")["token_budget"]
    assert SAMPLE_MARKERS["pytest"] in result["selected_text"]
    output = capsys.readouterr().out
    assert "Comparison for 'pytest'" in output
    assert "token_budget" in output
    assert "reduction" in output
    assert "fallback_used" in output
    assert "not a quality comparison" in output
    assert "The server stays running" in output
    assert 'stop_server(reason="finishing", force=True)' in output
    assert "Stopping the server" not in output

    _exec_cell(notebook_ns, notebook, "part4")
    assert notebook_ns["PART4_DRIVE_COPY_SKIPPED"] is False
    zip_path = Path(notebook_ns["PART4_ZIP_PATH"])
    assert zip_path.is_file()
    assert "DOWNLOAD_WEIGHTS is False" in capsys.readouterr().out

    with zipfile.ZipFile(zip_path) as archive:
        names = set(archive.namelist())
        assert {
            "model.safetensors",
            "model.head_meta.json",
            "serve_config.yaml",
            "SHA256SUMS.txt",
        } <= names
        manifest = archive.read("SHA256SUMS.txt").decode("utf-8")
        entries = {}
        for line in manifest.splitlines():
            digest, name = line.split("  ", 1)
            entries[name] = digest
        assert set(entries) == names - {"SHA256SUMS.txt"}
        for name, digest in entries.items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == digest
        assert "part3_serve_config.yaml" not in names
        assert "timeout_ms" not in archive.read("serve_config.yaml").decode("utf-8")


def test_part4_skips_the_drive_copy_when_paths_are_identical(
    notebook: dict[str, Any], notebook_ns: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare(notebook, notebook_ns, use_google_drive=True)
    notebook_ns.update(
        {
            "DATA_MODE": "synthetic",
            "CONFIG_PRESET": "train_default.yaml",
            "EPOCHS": 1,
            "NUM_TASKS": 4,
            "BACKEND": "torch",
            "DOWNLOAD_WEIGHTS": True,
        }
    )
    _exec_cell(notebook_ns, notebook, "part2_data")
    _exec_cell(notebook_ns, notebook, "part2")
    _exec_cell(notebook_ns, notebook, "part4")

    assert notebook_ns["PART4_DRIVE_COPY_SKIPPED"] is True
    zip_path = Path(notebook_ns["PART4_ZIP_PATH"])
    assert zip_path.is_file()
    assert zip_path.parent == Path(notebook_ns["os"].environ["KEV_WORK_ROOT"]) / "exports"
    assert "already in the Google Drive export directory" in capsys.readouterr().out


def test_part2_stops_the_server_before_training(
    notebook: dict[str, Any], notebook_ns: dict[str, Any]
) -> None:
    _prepare(notebook, notebook_ns)
    calls: list[tuple[str, ...]] = []

    def fake_run_kev(*args: Any, check: bool = True) -> Any:
        calls.append(tuple(str(arg) for arg in args))
        if args[0] == "train":
            raise RuntimeError("stop before the real training")
        if args[0] == "down":
            return notebook_ns["CommandResult"](returncode=0, stdout='{"status": "stopped"}')
        return notebook_ns["CommandResult"](returncode=0, stdout="")

    notebook_ns["run_kev"] = fake_run_kev
    notebook_ns.update(
        {
            "DATA_MODE": "synthetic",
            "CONFIG_PRESET": "train_default.yaml",
            "EPOCHS": 1,
            "NUM_TASKS": 2,
            "BACKEND": "torch",
            "DOWNLOAD_WEIGHTS": False,
        }
    )
    notebook_ns["SERVER_STATE"].update(
        kind="preset", target="preset:qwen3-0.6b", url="http://127.0.0.1:8081"
    )
    with pytest.raises(RuntimeError, match="stop before the real training"):
        _exec_cell(notebook_ns, notebook, "part2")

    names = [call[0] for call in calls]
    assert "down" in names and "train" in names
    assert names.index("down") < names.index("train")
    assert notebook_ns["SERVER_STATE"].get("kind") is None


def test_part2_warns_when_stop_server_reports_no_status(
    notebook: dict[str, Any], notebook_ns: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare(notebook, notebook_ns)
    notebook_ns.update(
        {
            "DATA_MODE": "synthetic",
            "CONFIG_PRESET": "train_default.yaml",
            "EPOCHS": 1,
            "NUM_TASKS": 2,
            "BACKEND": "torch",
            "DOWNLOAD_WEIGHTS": False,
        }
    )
    _exec_cell(notebook_ns, notebook, "part2_data")

    def fake_run_kev(*args: Any, check: bool = True) -> Any:
        if args[0] == "train":
            raise RuntimeError("stop before training")
        return notebook_ns["CommandResult"](returncode=0, stdout="")

    notebook_ns["run_kev"] = fake_run_kev
    notebook_ns["stop_server"] = lambda *args, **kwargs: None
    with pytest.raises(RuntimeError, match="stop before training"):
        _exec_cell(notebook_ns, notebook, "part2")

    output = capsys.readouterr().out
    assert "may still be holding GPU memory" in output


def test_part2_creates_a_new_run_and_reuses_unchanged_data(
    notebook: dict[str, Any], notebook_ns: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare(notebook, notebook_ns)
    _use_gpu(notebook_ns)
    calls: list[tuple[str, ...]] = []
    notebook_ns.update(
        {
            "DATA_MODE": "synthetic",
            "CONFIG_PRESET": "train_default.yaml",
            "EPOCHS": 1,
            "NUM_TASKS": 2,
            "BACKEND": "torch",
            "DOWNLOAD_WEIGHTS": False,
        }
    )
    _exec_cell(notebook_ns, notebook, "part2_data")
    notebook_ns["run_kev"] = _fake_run_kev(notebook_ns, calls)
    first_data = Path(notebook_ns["DATA_DIR"])
    _exec_cell(notebook_ns, notebook, "part2")
    first_run = Path(notebook_ns["PART2_RUN_DIR"])
    assert notebook_ns["CONFIG_PATH"].name == "train_default.yaml"
    assert "base backbone" not in capsys.readouterr().out

    notebook_ns["CONFIG_PRESET"] = "preset_qwen3_0.6b.yaml"
    _exec_cell(notebook_ns, notebook, "part2")
    second_run = Path(notebook_ns["PART2_RUN_DIR"])
    output = capsys.readouterr().out

    assert second_run != first_run
    assert notebook_ns["CONFIG_PATH"].name == "preset_qwen3_0.6b.yaml"
    assert Path(notebook_ns["DATA_DIR"]) == first_data
    assert "Reusing the dataset from the same settings" in output
    assert "base backbone" in output
    assert output.count("Dataset:") == 0  # this part2 reused the data, so no second preview


def test_part2_recreates_data_when_the_settings_change(
    notebook: dict[str, Any], notebook_ns: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare(notebook, notebook_ns)
    calls: list[tuple[str, ...]] = []
    notebook_ns.update(
        {
            "DATA_MODE": "synthetic",
            "CONFIG_PRESET": "train_default.yaml",
            "EPOCHS": 1,
            "NUM_TASKS": 2,
            "BACKEND": "torch",
            "DOWNLOAD_WEIGHTS": False,
        }
    )
    _exec_cell(notebook_ns, notebook, "part2_data")
    notebook_ns["run_kev"] = _fake_run_kev(notebook_ns, calls)
    assert capsys.readouterr().out.count("Dataset:") == 1

    _exec_cell(notebook_ns, notebook, "part2")
    assert capsys.readouterr().out.count("Dataset:") == 0
    assert notebook_ns["DATA_INFO"]["recreated"] is False

    notebook_ns["NUM_TASKS"] = 4
    _exec_cell(notebook_ns, notebook, "part2")
    assert notebook_ns["DATA_INFO"]["recreated"] is True
    assert notebook_ns["DATASET_STATE"]["signature"]["num_tasks"] == 4
    assert capsys.readouterr().out.count("Dataset:") == 1


def test_part3_uses_the_previous_run_after_a_failed_new_run(
    notebook: dict[str, Any],
    notebook_ns: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare(notebook, notebook_ns)
    _use_gpu(notebook_ns)
    notebook_ns.update(
        {
            "DATA_MODE": "synthetic",
            "CONFIG_PRESET": "train_default.yaml",
            "EPOCHS": 1,
            "NUM_TASKS": 2,
            "BACKEND": "torch",
            "DOWNLOAD_WEIGHTS": False,
        }
    )
    _exec_cell(notebook_ns, notebook, "part2_data")
    _exec_cell(notebook_ns, notebook, "part2")
    old_run = Path(notebook_ns["PART2_RUN_DIR"])
    old_weights = Path(notebook_ns["WEIGHTS"])
    old_config = Path(notebook_ns["PART2_SERVE_CONFIG"])

    calls: list[tuple[str, ...]] = []

    def failing_run_kev(*args: Any, check: bool = True) -> Any:
        calls.append(tuple(str(arg) for arg in args))
        if args[0] == "calibrate":
            raise RuntimeError("calibrate failed")
        if args[0] == "down":
            return notebook_ns["CommandResult"](returncode=0, stdout='{"status": "stopped"}')
        return notebook_ns["CommandResult"](returncode=0, stdout="")

    notebook_ns["run_kev"] = failing_run_kev
    notebook_ns["CONFIG_PRESET"] = "preset_qwen3_0.6b.yaml"
    with pytest.raises(RuntimeError, match="calibrate failed"):
        _exec_cell(notebook_ns, notebook, "part2")

    assert Path(notebook_ns["PART2_RUN_DIR"]) == old_run
    assert Path(notebook_ns["WEIGHTS"]) == old_weights
    assert Path(notebook_ns["PART2_SERVE_CONFIG"]) == old_config
    assert notebook_ns["PART2_LAST_RUN_FAILED"] is True
    assert Path(notebook_ns["RUN_DIR"]) != old_run

    ensured: list[dict[str, Any]] = []

    def fake_ensure_server(kind: str, **kwargs: Any) -> str:
        ensured.append({"kind": kind, **kwargs})
        return "http://127.0.0.1:8081"

    prepared: list[dict[str, Any]] = []
    _patch_fast_scoring(notebook_ns, prepared)
    notebook_ns["ensure_server"] = fake_ensure_server
    notebook_ns["PART1_SAMPLE"] = "pytest"
    _exec_cell(notebook_ns, notebook, "part3")

    assert ensured[0]["target"] == f"weights:{old_weights}|{old_config}"
    assert "previous successful run" in capsys.readouterr().out

    _exec_cell(notebook_ns, notebook, "part4")
    assert Path(notebook_ns["PART4_ZIP_PATH"]).name == f"{old_run.name}.zip"


def test_part3_does_not_report_a_published_run_as_previous_after_eval_failure(
    notebook: dict[str, Any], notebook_ns: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare(notebook, notebook_ns)
    _use_gpu(notebook_ns)
    notebook_ns.update(
        {
            "DATA_MODE": "synthetic",
            "CONFIG_PRESET": "train_default.yaml",
            "EPOCHS": 1,
            "NUM_TASKS": 2,
            "BACKEND": "torch",
            "DOWNLOAD_WEIGHTS": False,
        }
    )
    _exec_cell(notebook_ns, notebook, "part2_data")
    _exec_cell(notebook_ns, notebook, "part2")
    old_run = Path(notebook_ns["PART2_RUN_DIR"])

    def failing_run_kev(*args: Any, check: bool = True) -> Any:
        if args[0] == "eval":
            raise RuntimeError("eval failed")
        if args[0] == "down":
            return notebook_ns["CommandResult"](returncode=0, stdout='{"status": "stopped"}')
        return notebook_ns["CommandResult"](returncode=0, stdout="")

    notebook_ns["run_kev"] = failing_run_kev
    notebook_ns["CONFIG_PRESET"] = "preset_qwen3_0.6b.yaml"
    with pytest.raises(RuntimeError, match="eval failed"):
        _exec_cell(notebook_ns, notebook, "part2")

    new_run = Path(notebook_ns["PART2_RUN_DIR"])
    assert new_run != old_run
    assert notebook_ns["PART2_LAST_RUN_FAILED"] is False
    assert notebook_ns["CONFIG_PATH"].name == "preset_qwen3_0.6b.yaml"

    prepared: list[dict[str, Any]] = []
    _patch_fast_scoring(notebook_ns, prepared)
    notebook_ns["ensure_part3_server"] = lambda: "http://127.0.0.1:8081"
    _exec_cell(notebook_ns, notebook, "part3")
    output = capsys.readouterr().out
    assert "previous successful run" not in output


def test_prepare_with_log_retries_until_the_model_answers(
    notebook: dict[str, Any], notebook_ns: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    _prepare(notebook, notebook_ns)
    fake_responses = [
        SimpleNamespace(backend_used="heuristic", fallback_used=True, fallback_reason="timeout"),
        SimpleNamespace(backend_used="heuristic", fallback_used=True, fallback_reason="timeout"),
        SimpleNamespace(backend_used="torch", fallback_used=False, fallback_reason=None),
    ]

    class FakeClient:
        instances: list[FakeClient] = []
        responses = fake_responses

        def __init__(self, base_url: str | None = None, **kwargs: Any) -> None:
            self.session_id = kwargs.get("session_id")
            self.calls = 0
            FakeClient.instances.append(self)

        def score_spans(self, **request: Any) -> Any:
            index = min(self.calls, len(FakeClient.responses) - 1)
            self.calls += 1
            return FakeClient.responses[index]

    monkeypatch.setattr(kev_client, "KevClient", FakeClient)
    request = notebook_ns["sample_request"]("pytest")
    response = notebook_ns["prepare_with_log"]("http://127.0.0.1:8081", request)

    assert response.backend_used == "torch"
    assert FakeClient.instances[0].calls == 3
    assert FakeClient.instances[0].session_id.startswith("prepare-")


def test_prepare_with_log_stops_after_the_attempt_cap(
    notebook: dict[str, Any], notebook_ns: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    _prepare(notebook, notebook_ns)

    class FakeClient:
        instances: list[FakeClient] = []

        def __init__(self, base_url: str | None = None, **kwargs: Any) -> None:
            self.calls = 0
            FakeClient.instances.append(self)

        def score_spans(self, **request: Any) -> Any:
            self.calls += 1
            return SimpleNamespace(
                backend_used="heuristic", fallback_used=True, fallback_reason="timeout"
            )

    monkeypatch.setattr(kev_client, "KevClient", FakeClient)
    request = notebook_ns["sample_request"]("pytest")
    notebook_ns["prepare_with_log"]("http://127.0.0.1:8081", request, attempts=2)
    assert FakeClient.instances[0].calls == 2


def test_prepare_with_log_accepts_a_heuristic_server_after_one_call(
    notebook: dict[str, Any], notebook_ns: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    _prepare(notebook, notebook_ns)

    class FakeClient:
        instances: list[FakeClient] = []

        def __init__(self, base_url: str | None = None, **kwargs: Any) -> None:
            self.calls = 0
            FakeClient.instances.append(self)

        def score_spans(self, **request: Any) -> Any:
            self.calls += 1
            return SimpleNamespace(
                backend_used="heuristic", fallback_used=True, fallback_reason="timeout"
            )

    monkeypatch.setattr(kev_client, "KevClient", FakeClient)
    request = notebook_ns["sample_request"]("pytest")
    notebook_ns["prepare_with_log"]("http://127.0.0.1:8081", request, allow_heuristic=True)
    assert FakeClient.instances[0].calls == 1


def test_sample_request_uses_the_default_budget_for_zero_or_negative_values(
    notebook: dict[str, Any], notebook_ns: dict[str, Any]
) -> None:
    _prepare(notebook, notebook_ns)
    default = notebook_ns["get_sample"]("pytest")["token_budget"]
    assert notebook_ns["sample_request"]("pytest", -5)["token_budget"] == default
    assert notebook_ns["sample_request"]("pytest", 0)["token_budget"] == default
    assert notebook_ns["sample_request"]("pytest", 42)["token_budget"] == 42


def test_nudge_fallback_guidance_points_to_logs_and_the_runtime(
    notebook: dict[str, Any], notebook_ns: dict[str, Any], monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    _prepare(notebook, notebook_ns)

    class FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def score_spans(self, **request: Any) -> Any:
            return SimpleNamespace(advisory=None, backend_used="heuristic", fallback_used=True)

        def record_event(self, *args: Any, **kwargs: Any) -> Any:
            return SimpleNamespace(advisory=None, backend_used="heuristic", fallback_used=True)

    monkeypatch.setattr(kev_client, "KevClient", FakeClient)
    result = notebook_ns["nudge_demo"]("http://127.0.0.1:8081")
    assert result["fallback_used"] is True
    output = capsys.readouterr().out
    assert "WARNING: fallback_used=True" in output
    assert "Next: check `kev logs`" in output
    assert "GPU runtime" in output


@pytest.mark.parametrize("gpu", [True, False])
@pytest.mark.parametrize("reason", ["timeout", "semaphore_timeout", "backend_error"])
def test_fallback_guidance_matches_the_reason_and_gpu(
    notebook: dict[str, Any],
    notebook_ns: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    gpu: bool,
    reason: str,
) -> None:
    _prepare(notebook, notebook_ns)
    notebook_ns["gpu_available"] = lambda: gpu
    notebook_ns["_fallback_guidance"](reason)
    output = capsys.readouterr().out

    assert "WARNING: fallback_used=True" in output
    assert "Next: check `kev logs`" in output
    if reason == "timeout":
        assert "server timeout_ms" in output
    elif reason == "semaphore_timeout":
        assert "previous request" in output
    else:
        assert "did not finish" in output
    if gpu:
        assert "GPU memory" in output
        assert "Switch to a GPU runtime" not in output
    else:
        assert "Switch to a GPU runtime" in output
        assert "CONTINUE_ON_CPU" not in output
        assert "GPU memory" not in output


def test_render_result_and_comparison_show_latency_and_default_fit(
    notebook: dict[str, Any], notebook_ns: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare(notebook, notebook_ns)
    request = notebook_ns["sample_request"]("pytest")
    slow = _fake_result(request)
    slow["server_latency_ms"] = 4500.0
    slow["client_wall_ms"] = 4600.0
    notebook_ns["render_result"](slow, title="Part 1")

    output = capsys.readouterr().out
    assert "server latency: 4500.0 ms" in output
    assert "client wall 4600.0 ms" in output
    assert "within the default 300 ms: False" in output

    part1 = _fake_result(request)
    part1["server_latency_ms"] = 100.0
    part3 = _fake_result(request, backend="torch")
    part3["server_latency_ms"] = 5000.0
    notebook_ns["render_comparison"](part1, part3, "pytest")

    output = capsys.readouterr().out
    assert "server_latency_ms" in output
    assert "fits_default_300ms" in output
    fits_line = next(line for line in output.splitlines() if "fits_default_300ms" in line)
    assert "True" in fits_line
    assert "False" in fits_line


def test_render_comparison_shows_budget_reduction_and_fallback(
    notebook: dict[str, Any], notebook_ns: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare(notebook, notebook_ns)
    part1 = _fake_result(
        notebook_ns["sample_request"]("pytest"),
        fallback=True,
        tokens_in=100,
        tokens_out=40,
    )
    part3 = _fake_result(
        notebook_ns["sample_request"]("pytest"),
        backend="torch",
        fallback=False,
        tokens_in=100,
        tokens_out=30,
    )
    part3["token_budget"] = 99
    notebook_ns["render_comparison"](part1, part3, "pytest")
    output = capsys.readouterr().out
    assert "token_budget" in output
    assert "reduction" in output
    assert "fallback_used" in output
    assert "token budgets differ" in output
    fallback_line = next(line for line in output.splitlines() if "fallback_used" in line)
    assert "True" in fallback_line
    assert "False" in fallback_line
    assert " 0" not in fallback_line
    assert " 1" not in fallback_line


def test_side_by_side_html_escapes_script_tags(
    notebook: dict[str, Any], notebook_ns: dict[str, Any]
) -> None:
    _prepare(notebook, notebook_ns)
    result = _fake_result(notebook_ns["sample_request"]("pytest"))
    result["raw_text"] = "<script>alert('x')</script>"
    result["selected_text"] = "<script>alert('x')</script>"
    rendered = notebook_ns["_side_by_side_html"](result)
    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered


def test_error_line_protection_report_names_missing_languages(
    notebook: dict[str, Any],
    notebook_ns: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare(notebook, notebook_ns)
    monkeypatch.setattr(kev_chunkers, "contains_protected_marker", lambda text: False)
    missing = notebook_ns["error_line_protection_report"]()
    assert missing == ["TypeScript", "Rust"]
    assert "does not protect TypeScript and Rust error lines" in capsys.readouterr().out


def test_command_label_names_kev_subcommands(
    notebook: dict[str, Any], notebook_ns: dict[str, Any]
) -> None:
    _prepare(notebook, notebook_ns)
    label = notebook_ns["_command_label"]
    assert label([sys.executable, "-m", "commandkev.cli", "train", "--config", "x"]) == "kev train"
    assert (
        label([sys.executable, "-m", "commandkev.cli", "up", "--preset", "qwen3-0.6b"]) == "kev up"
    )
    assert label(["pip", "install", "x"]) == "pip install"


def test_notebook_part2_rejects_an_unknown_data_mode(
    notebook: dict[str, Any], notebook_ns: dict[str, Any]
) -> None:
    _prepare(notebook, notebook_ns)
    notebook_ns.update(
        {
            "DATA_MODE": "bogus",
            "CONFIG_PRESET": "train_default.yaml",
            "EPOCHS": 1,
            "NUM_TASKS": 4,
            "BACKEND": "torch",
            "DOWNLOAD_WEIGHTS": False,
        }
    )
    with pytest.raises(ValueError, match="Unknown DATA_MODE"):
        _exec_cell(notebook_ns, notebook, "part2_data")


def test_notebook_sample_traces_falls_back_without_overwriting_the_form(
    notebook: dict[str, Any], notebook_ns: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare(notebook, notebook_ns)

    def older_cli_help() -> str:
        return "usage: kev [-h] ..."

    notebook_ns["kev_help_text"] = older_cli_help
    notebook_ns.update(
        {
            "DATA_MODE": "sample_traces",
            "CONFIG_PRESET": "train_default.yaml",
            "EPOCHS": 1,
            "NUM_TASKS": 4,
            "BACKEND": "torch",
            "DOWNLOAD_WEIGHTS": False,
        }
    )
    _exec_cell(notebook_ns, notebook, "part2_data")

    assert notebook_ns["DATA_MODE"] == "sample_traces"
    assert notebook_ns["data_mode"] == "synthetic"
    data_dir = Path(notebook_ns["DATA_DIR"])
    assert data_dir.name == "synthetic"
    assert data_dir.parent.is_dir()
    output = capsys.readouterr().out
    assert "switching to synthetic data" in output
    assert "`kev sample-traces` is not in this CommandKev" in output


def test_notebook_sample_traces_trains_on_generated_data(
    notebook: dict[str, Any], notebook_ns: dict[str, Any]
) -> None:
    _prepare(notebook, notebook_ns)
    notebook_ns.update(
        {
            "DATA_MODE": "sample_traces",
            "CONFIG_PRESET": "train_default.yaml",
            "EPOCHS": 1,
            "NUM_TASKS": 4,
            "BACKEND": "torch",
            "DOWNLOAD_WEIGHTS": False,
        }
    )
    assert "sample-traces" in notebook_ns["kev_help_text"]()
    _exec_cell(notebook_ns, notebook, "part2_data")
    _exec_cell(notebook_ns, notebook, "part2")

    assert notebook_ns["data_mode"] == "sample_traces"
    data_dir = Path(notebook_ns["DATA_DIR"])
    assert data_dir.name == "sample_traces"
    traces_path = Path(notebook_ns["WORK_ROOT"]) / "data" / "sample_traces.jsonl"
    assert traces_path.is_file()
    lines = [line for line in traces_path.read_text(encoding="utf-8").splitlines() if line]
    assert len(lines) == 4
    assert all(json.loads(line)["source"] == "sample" for line in lines)
    for name in ("span_train.jsonl", "span_val.jsonl", "guard_train.jsonl", "guard_val.jsonl"):
        assert (data_dir / name).is_file(), name

    run_dir = Path(notebook_ns["PART2_RUN_DIR"])
    for name in (
        "model.safetensors",
        "train.json",
        "calibration.json",
        "eval.json",
        "bench.json",
    ):
        assert (run_dir / name).is_file(), name
    assert json.loads((run_dir / "train.json").read_text(encoding="utf-8"))["command"] == "train"
    assert json.loads((run_dir / "eval.json").read_text(encoding="utf-8"))["command"] == "eval"


def test_run_command_terminates_the_child_on_interrupt(
    notebook: dict[str, Any], notebook_ns: dict[str, Any], tmp_path: Path
) -> None:
    _prepare(notebook, notebook_ns)
    pid_file = tmp_path / "child.pid"
    child_code = (
        "import os, sys, time\n"
        "open(sys.argv[1], 'w').write(str(os.getpid()))\n"
        "print('ready', flush=True)\n"
        "time.sleep(30)\n"
    )
    command = [sys.executable, "-u", "-c", child_code, str(pid_file)]

    def interrupt_when_ready() -> None:
        deadline = time.time() + 10
        while time.time() < deadline:
            if pid_file.exists():
                break
            time.sleep(0.02)
        os.kill(os.getpid(), signal.SIGINT)

    thread = threading.Thread(target=interrupt_when_ready, daemon=True)
    thread.start()
    with pytest.raises(KeyboardInterrupt):
        notebook_ns["run_command"](command, echo=False)
    thread.join(timeout=5)
    assert not thread.is_alive()

    child_pid = int(pid_file.read_text(encoding="utf-8"))
    deadline = time.time() + 10
    while time.time() < deadline:
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    pytest.fail(f"child process {child_pid} survived the interrupt")


def test_run_command_reports_elapsed_time_while_output_is_silent(
    notebook: dict[str, Any],
    notebook_ns: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare(notebook, notebook_ns)
    command = [
        sys.executable,
        "-u",
        "-c",
        "import time; time.sleep(0.6); print('done')",
    ]
    notebook_ns["run_command"](command, heartbeat_seconds=0.15)
    output = capsys.readouterr().out
    assert "is still running" in output
    assert "finished in" in output


def test_work_root_drive_branch_stays_under_tmp_path(
    notebook: dict[str, Any],
    notebook_ns: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _prepare(notebook, notebook_ns)
    monkeypatch.delenv("KEV_WORK_ROOT", raising=False)
    drive_dir = tmp_path / "drive_root"
    monkeypatch.setenv("KEV_DRIVE_ROOT", str(drive_dir))
    root = notebook_ns["work_root"](True)
    assert root == drive_dir
    assert root.is_dir()
    assert tmp_path in root.parents
