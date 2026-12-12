"""Execute the Colab quickstart notebook's cells offline on CPU (#69).

The notebook is split into tagged cells. This test runs the real ``helpers``,
``part1``, ``part2`` and ``part3`` cells in one namespace, replacing only the
settings that need a GPU, a network or OAuth.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest
from kev_live_server import live_server

from commandkev.config import ServeConfig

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
    exec(compile(source, f"<notebook:{tag}>", "exec"), namespace)


@pytest.fixture()
def notebook() -> dict[str, Any]:
    return _notebook()


@pytest.fixture()
def notebook_ns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setenv("KEV_NOTEBOOK_SKIP_INSTALL", "1")
    monkeypatch.setenv("KEV_WORK_ROOT", str(tmp_path / "workspace"))
    return {"__name__": "colab_quickstart_smoke"}


def test_notebook_extracts_bundled_configs_into_an_empty_directory(
    notebook: dict[str, Any], notebook_ns: dict[str, Any], tmp_path: Path
) -> None:
    _exec_cell(notebook_ns, notebook, "helpers")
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
    notebook: dict[str, Any], notebook_ns: dict[str, Any]
) -> None:
    _exec_cell(notebook_ns, notebook, "helpers")
    with live_server(ServeConfig(backend="heuristic", mode="active")) as url:
        notebook_ns["PART1_BACKEND"] = "heuristic"
        notebook_ns["PART1_BASE_URL"] = url
        _exec_cell(notebook_ns, notebook, "part1")

    compression = notebook_ns["PART1_COMPRESSION"]
    assert compression["backend_used"] == "heuristic"
    assert compression["fallback_used"] is False
    assert compression["tokens_in"] >= compression["tokens_out"] >= 1
    assert 0.0 <= compression["reduction"] <= 1.0
    assert compression["selected_text"]

    nudges = notebook_ns["PART1_NUDGES"]
    assert [nudge["trigger"] for nudge in nudges] == ["semantic_error_repeat"]
    assert nudges[0]["step"] == 6
    assert nudges[0]["nudge"].startswith("[Kev Advisory] Same error pattern repeated 3x")


def test_notebook_part2_and_part3_produce_a_verified_zip(
    notebook: dict[str, Any], notebook_ns: dict[str, Any]
) -> None:
    _exec_cell(notebook_ns, notebook, "helpers")
    notebook_ns.update(
        {
            "USE_GOOGLE_DRIVE": False,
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
        "train_log.jsonl",
        "train.json",
        "calibration.json",
        "eval.json",
        "bench.json",
    ):
        assert (run_dir / name).is_file(), name

    weights_sha256 = hashlib.sha256((run_dir / "model.safetensors").read_bytes()).hexdigest()
    head_meta = json.loads((run_dir / "model.head_meta.json").read_text(encoding="utf-8"))
    assert head_meta["weights_sha256"] == weights_sha256

    _exec_cell(notebook_ns, notebook, "part3")
    zip_path = Path(notebook_ns["PART3_ZIP_PATH"])
    assert zip_path.is_file()

    with zipfile.ZipFile(zip_path) as archive:
        names = set(archive.namelist())
        assert {"model.safetensors", "model.head_meta.json", "SHA256SUMS.txt"} <= names
        manifest = archive.read("SHA256SUMS.txt").decode("utf-8")
        entries = {}
        for line in manifest.splitlines():
            digest, name = line.split("  ", 1)
            entries[name] = digest
        assert set(entries) == names - {"SHA256SUMS.txt"}
        for name, digest in entries.items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == digest
