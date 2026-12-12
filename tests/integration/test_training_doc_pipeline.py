"""Run the code documented in ``docs/training.{ja,en}.md`` (Issue #62).

The docs are executable: the bundled-config extraction and the
``serve_config.yaml`` generation are Python snippets, and the minimal procedure
is a shell block. This test takes those exact blocks out of the marked code
fences and runs them in a temporary directory with the CPU / dummy backbone, so
the documented path cannot drift from the CLI.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import pytest

from commandkev.cli import main as cli_main
from commandkev.config import load_serve_config, load_train_config

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS = {lang: REPO_ROOT / "docs" / f"training.{lang}.md" for lang in ("ja", "en")}
FENCE_RE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)

EXTRACT_MARKER = "<!-- training-extract-configs -->"
SERVE_CONFIG_MARKER = "<!-- training-serve-config -->"
PIPELINE_MARKER = "<!-- training-minimal-pipeline -->"
LOAD_WEIGHTS_MARKER = "<!-- training-load-weights -->"


def _snippet(path: Path, marker: str) -> str:
    text = path.read_text(encoding="utf-8")
    start = text.index(marker)
    match = FENCE_RE.search(text, start)
    assert match is not None, f"{path.name}: no code block after {marker}"
    return match.group(1)


def _run_snippet(path: Path, marker: str, namespace: dict[str, object]) -> None:
    source = _snippet(path, marker)
    exec(compile(source, f"<{path.name}:{marker}>", "exec"), namespace)


@pytest.mark.parametrize("path", list(DOCS.values()), ids=lambda item: item.name)
def test_documented_python_snippets_run(
    path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    namespace: dict[str, object] = {"__name__": "training_docs"}

    _run_snippet(path, EXTRACT_MARKER, namespace)
    assert (tmp_path / "configs" / "train_default.yaml").is_file()
    assert (tmp_path / "configs" / "preset_qwen3_0.6b.yaml").is_file()

    _run_snippet(path, SERVE_CONFIG_MARKER, namespace)
    train_cfg = load_train_config(tmp_path / "configs" / "train_default.yaml")
    serve_cfg = load_serve_config(tmp_path / "run" / "serve_config.yaml")
    assert serve_cfg.backend == "auto"
    assert serve_cfg.mode == "active"
    assert serve_cfg.backbone == train_cfg.backbone
    assert serve_cfg.adapter == train_cfg.adapter


@pytest.mark.parametrize("path", list(DOCS.values()), ids=lambda item: item.name)
def test_documented_cli_pipeline_runs(
    path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    namespace: dict[str, object] = {"__name__": "training_docs"}
    _run_snippet(path, EXTRACT_MARKER, namespace)

    commands = [
        line.strip()
        for line in _snippet(path, PIPELINE_MARKER).splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert [shlex.split(command)[0] for command in commands] == [
        "kev",
        "kev",
        "kev",
        "kev",
        "kev",
    ]
    for command in commands:
        argv = shlex.split(command)
        assert cli_main(argv[1:]) == 0, command
    capsys.readouterr()

    _run_snippet(path, LOAD_WEIGHTS_MARKER, namespace)
    tensors = namespace["tensors"]
    meta = namespace["meta"]
    assert tensors
    assert meta.backbone_id == "dummy-hash-64"
    assert {"guard", "span_scorer"} <= set(meta.heads)
