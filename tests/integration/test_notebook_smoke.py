"""Execute the Colab quickstart notebook's cells offline on CPU (#69).

The notebook is split into tagged cells. These tests run the real ``params``,
``helpers``, ``setup``, ``part1``, ``part2`` and ``part3`` cells in one
namespace, replacing only the settings that need a GPU, a network, OAuth or a
real server process. Every filesystem path is redirected under ``tmp_path``.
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


def test_notebook_part1_emits_a_nudge_on_the_third_failure(
    notebook: dict[str, Any],
    notebook_ns: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare(notebook, notebook_ns)
    with live_server(ServeConfig(backend="heuristic", mode="active")) as url:
        monkeypatch.setenv("KEV_PART1_BASE_URL", url)
        notebook_ns["PART1_BACKEND"] = "heuristic"
        _exec_cell(notebook_ns, notebook, "part1")

    compression = notebook_ns["PART1_COMPRESSION"]
    assert compression["backend_used"] == "heuristic"
    assert compression["fallback_used"] is False
    assert compression["tokens_out"] < compression["tokens_in"]
    assert "ZeroDivisionError" in compression["selected_text"]
    assert 0.0 < compression["reduction"] <= 1.0

    nudge_result = notebook_ns["PART1_NUDGE_RESULT"]
    assert nudge_result["backend_used"] == "heuristic"
    assert nudge_result["fallback_used"] is False
    nudges = notebook_ns["PART1_NUDGES"]
    assert [nudge["trigger"] for nudge in nudges] == ["semantic_error_repeat"]
    assert nudges[0]["step"] == 6
    assert nudges[0]["nudge"].startswith("[Kev Advisory] Same error pattern repeated 3x")

    output = capsys.readouterr().out
    assert "fallback_used = False" in output
    assert "Nudge fallback_used = False" in output


def test_notebook_part2_and_part3_produce_a_verified_zip(
    notebook: dict[str, Any], notebook_ns: dict[str, Any]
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

    _exec_cell(notebook_ns, notebook, "part3")
    assert notebook_ns["PART3_DRIVE_COPY_SKIPPED"] is False
    zip_path = Path(notebook_ns["PART3_ZIP_PATH"])
    assert zip_path.is_file()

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


def test_notebook_part3_skips_the_drive_copy_when_paths_are_identical(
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
    _exec_cell(notebook_ns, notebook, "part2")
    _exec_cell(notebook_ns, notebook, "part3")

    assert notebook_ns["PART3_DRIVE_COPY_SKIPPED"] is True
    zip_path = Path(notebook_ns["PART3_ZIP_PATH"])
    assert zip_path.is_file()
    assert zip_path.parent == Path(notebook_ns["os"].environ["KEV_WORK_ROOT"]) / "exports"
    assert "already in the Google Drive export directory" in capsys.readouterr().out


def test_notebook_part1_calls_down_and_keeps_the_up_error(
    notebook: dict[str, Any],
    notebook_ns: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare(notebook, notebook_ns)
    monkeypatch.delenv("KEV_PART1_BASE_URL", raising=False)
    calls: list[tuple[tuple[str, ...], bool]] = []

    def fake_run_kev(*args: Any, check: bool = True) -> Any:
        calls.append((tuple(str(arg) for arg in args), check))
        if args[0] == "up":
            raise RuntimeError("simulated up failure")
        if args[0] == "down":
            return notebook_ns["CommandResult"](
                returncode=1, stdout='WARNING: a noisy line\n{"status": "error"}\n'
            )
        return notebook_ns["CommandResult"](returncode=0, stdout="")

    notebook_ns["run_kev"] = fake_run_kev
    notebook_ns["PART1_BACKEND"] = "preset"
    with pytest.raises(RuntimeError, match="simulated up failure"):
        _exec_cell(notebook_ns, notebook, "part1")

    assert [call[0][0] for call in calls] == ["pull", "up", "down"]
    assert calls[-1][0][:2] == ("down", "--json")
    assert calls[-1][1] is False
    output = capsys.readouterr().out
    assert "GPU memory released" not in output
    assert "did not confirm a stop" in output


def test_notebook_part1_heuristic_starts_its_own_server_and_ignores_stale_url(
    notebook: dict[str, Any], notebook_ns: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    _prepare(notebook, notebook_ns)
    monkeypatch.delenv("KEV_PART1_BASE_URL", raising=False)
    calls: list[tuple[tuple[str, ...], bool]] = []
    seen_urls: list[str] = []

    def fake_run_kev(*args: Any, check: bool = True) -> Any:
        calls.append((tuple(str(arg) for arg in args), check))
        if args[0] == "down":
            return notebook_ns["CommandResult"](returncode=0, stdout='{"status": "stopped"}')
        return notebook_ns["CommandResult"](returncode=0, stdout="")

    def fake_compression(url: str, token_budget: int = 60) -> dict[str, Any]:
        seen_urls.append(url)
        return {
            "backend_used": "heuristic",
            "fallback_used": False,
            "tokens_in": 10,
            "tokens_out": 5,
            "reduction": 0.5,
            "server_latency_ms": 1.0,
        }

    def fake_nudge(url: str) -> dict[str, Any]:
        seen_urls.append(url)
        return {"nudges": [], "backend_used": "heuristic", "fallback_used": False}

    notebook_ns["run_kev"] = fake_run_kev
    notebook_ns["compression_demo"] = fake_compression
    notebook_ns["nudge_demo"] = fake_nudge
    notebook_ns["PART1_BASE_URL"] = "http://127.0.0.1:9"  # stale value from an earlier run
    notebook_ns["PART1_BACKEND"] = "heuristic"
    _exec_cell(notebook_ns, notebook, "part1")

    assert calls[0][0] == (
        "up",
        "--backend",
        "heuristic",
        "--mode",
        "active",
        "--wait-timeout",
        "60",
    )
    assert calls[-1][0][:2] == ("down", "--json")
    assert seen_urls == ["http://127.0.0.1:8081", "http://127.0.0.1:8081"]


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
        _exec_cell(notebook_ns, notebook, "part2")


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
    _exec_cell(notebook_ns, notebook, "part2")

    assert notebook_ns["DATA_MODE"] == "sample_traces"
    assert notebook_ns["data_mode"] == "synthetic"
    data_dir = Path(notebook_ns["DATA_DIR"])
    assert data_dir.name == "synthetic"
    assert data_dir.parent.is_dir()
    assert "switching to synthetic data" in capsys.readouterr().out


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
    _exec_cell(notebook_ns, notebook, "part2")

    assert notebook_ns["data_mode"] == "sample_traces"
    data_dir = Path(notebook_ns["DATA_DIR"])
    assert data_dir.name == "sample_traces"
    traces_path = Path(notebook_ns["WORK_ROOT"]) / "data" / "sample_traces.jsonl"
    assert traces_path.is_file()
    lines = [line for line in traces_path.read_text(encoding="utf-8").splitlines() if line]
    assert len(lines) == 9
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
