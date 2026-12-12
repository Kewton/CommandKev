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
from typing import Any

import pytest
from kev_live_server import live_server

from commandkev.cli import _build_serving_backend
from commandkev.config import ServeConfig, load_serve_config, load_train_config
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


def _fake_run_kev(namespace: dict[str, Any], calls: list[tuple[str, ...]]) -> Any:
    """Record commands and report a successful up / stopped down without a real server."""

    def fake_run_kev(*args: Any, check: bool = True) -> Any:
        calls.append(tuple(str(arg) for arg in args))
        if args[0] == "down":
            return namespace["CommandResult"](returncode=0, stdout='{"status": "stopped"}')
        return namespace["CommandResult"](returncode=0, stdout="")

    return fake_run_kev


@pytest.fixture()
def notebook() -> dict[str, Any]:
    return _notebook()


@pytest.fixture()
def notebook_ns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setenv("KEV_NOTEBOOK_SKIP_INSTALL", "1")
    monkeypatch.setenv("KEV_WORK_ROOT", str(tmp_path / "workspace"))
    monkeypatch.setenv("KEV_DRIVE_ROOT", str(tmp_path / "workspace"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_home"))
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


def test_part1_runs_every_sample_without_restarting_the_server(
    notebook: dict[str, Any],
    notebook_ns: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare(notebook, notebook_ns)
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
        assert 0.0 < result["reduction"] <= 1.0
        assert result["kept_lines"]
        assert marker in result["selected_text"]

    nudges = notebook_ns["PART1_NUDGES"]
    assert [nudge["trigger"] for nudge in nudges] == ["semantic_error_repeat"]
    assert nudges[0]["step"] == 6
    output = capsys.readouterr().out
    assert "The server stays running" in output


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
    monkeypatch.delenv("KEV_PART1_BASE_URL", raising=False)
    calls: list[tuple[str, ...]] = []

    def fake_run_kev(*args: Any, check: bool = True) -> Any:
        calls.append(tuple(str(arg) for arg in args))
        if args[0] == "up":
            raise RuntimeError("simulated up failure")
        if args[0] == "down":
            return notebook_ns["CommandResult"](returncode=0, stdout='{"status": "stopped"}')
        return notebook_ns["CommandResult"](returncode=0, stdout="")

    notebook_ns["run_kev"] = fake_run_kev
    notebook_ns["PART1_BACKEND"] = "preset"
    with pytest.raises(RuntimeError, match="simulated up failure"):
        _exec_cell(notebook_ns, notebook, "part1_server")

    names = [call[0] for call in calls]
    assert names[0] == "down"
    assert "pull" in names
    assert names.count("up") == 1
    assert names[-1] == "down"
    assert notebook_ns["SERVER_STATE"]["kind"] is None
    output = capsys.readouterr().out
    assert "kev logs" in output
    assert "port 8081" in output


def test_part1_heuristic_starts_its_own_server_and_ignores_stale_url(
    notebook: dict[str, Any],
    notebook_ns: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _prepare(notebook, notebook_ns)
    monkeypatch.delenv("KEV_PART1_BASE_URL", raising=False)
    calls: list[tuple[str, ...]] = []
    seen_urls: list[str] = []
    notebook_ns["run_kev"] = _fake_run_kev(notebook_ns, calls)

    def fake_prepare(url: str) -> None:
        seen_urls.append(url)

    def fake_score(url: str, key: str, token_budget: int | None = None) -> dict[str, Any]:
        seen_urls.append(url)
        return {
            "intent": "i",
            "source_type": "generic",
            "tool_name": "bash",
            "token_budget": 60,
            "raw_text": "raw",
            "selected_text": "selected",
            "tokens_in": 10,
            "tokens_out": 5,
            "reduction": 0.5,
            "backend_used": "heuristic",
            "fallback_used": False,
            "fallback_reason": None,
            "server_latency_ms": 1.0,
            "client_wall_ms": 1.0,
            "kept_lines": ["selected"],
            "dropped_lines": [],
        }

    def fake_nudge(url: str) -> dict[str, Any]:
        seen_urls.append(url)
        return {"nudges": [], "backend_used": "heuristic", "fallback_used": False}

    notebook_ns["prepare_server_for_scoring"] = fake_prepare
    notebook_ns["score_sample"] = fake_score
    notebook_ns["nudge_demo"] = fake_nudge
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
    assert seen_urls == ["http://127.0.0.1:8081"] * 3
    assert notebook_ns["SERVER_STATE"]["kind"] == "heuristic"


def test_part2_then_part3_and_part4_run_end_to_end(
    notebook: dict[str, Any],
    notebook_ns: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare(notebook, notebook_ns)
    notebook_ns.update(
        {
            "DATA_MODE": "synthetic",
            "CONFIG_PRESET": "train_default.yaml",
            "EPOCHS": 1,
            "NUM_TASKS": 8,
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

    # Part 1 was skipped on purpose: Part 3 must still run and say there is no Part 1 result.
    with live_server(ServeConfig(backend="heuristic", mode="active")) as url:
        monkeypatch.setenv("KEV_PART3_BASE_URL", url)
        _exec_cell(notebook_ns, notebook, "part3_server")
        _exec_cell(notebook_ns, notebook, "part3")
        _exec_cell(notebook_ns, notebook, "part3")  # running the same cell twice is safe

    result = notebook_ns["PART3_RESULTS"]["pytest"]
    assert result["backend_used"] == "heuristic"
    assert result["fallback_used"] is False
    assert SAMPLE_MARKERS["pytest"] in result["selected_text"]
    output = capsys.readouterr().out
    assert "Part 1 has no result for 'pytest'" in output
    assert "not a quality comparison" in output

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


def test_part3_stops_the_part1_server_before_switching_models(
    notebook: dict[str, Any],
    notebook_ns: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _prepare(notebook, notebook_ns)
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

    assert calls[0] == ("down", "--json")
    assert calls[1] == (
        "up",
        "--config",
        str(config),
        "--weights",
        str(weights),
        "--mode",
        "active",
        "--wait-timeout",
        "300",
    )
    assert notebook_ns["SERVER_STATE"]["kind"] == "weights"
    assert notebook_ns["SERVER_STATE"]["target"] == str(weights)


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
    assert notebook_ns["SERVER_STATE"]["kind"] is None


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
    assert "still running" in output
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
