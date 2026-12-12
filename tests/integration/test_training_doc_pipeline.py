"""Run the code documented in the training and Colab guides (Issue #62).

The docs are executable: the bundled-config extraction, the
``serve_config.yaml`` generation, the Colab settings/zip blocks and the
official-preset evaluation YAML are Python snippets, and the minimal procedure
is a shell block. This test takes those exact blocks out of the marked fences
and runs them in a temporary directory on CPU, with no network and no Google
Drive. It also loads the generated ``serve_config.yaml`` with the trained
weights and runs ``score_spans``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shlex
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from commandkev.cli import _build_serving_backend
from commandkev.cli import main as cli_main
from commandkev.config import load_serve_config, load_train_config
from commandkev.presets import PRESET_CATALOG
from commandkev.schemas import SpanItem
from commandkev.weights import load_weights

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINING = {lang: REPO_ROOT / "docs" / f"training.{lang}.md" for lang in ("ja", "en")}
COLAB = {lang: REPO_ROOT / "docs" / f"colab_training.{lang}.md" for lang in ("ja", "en")}
FENCE_RE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)

EXTRACT_MARKER = "<!-- training-extract-configs -->"
SERVE_CONFIG_MARKER = "<!-- training-serve-config -->"
PIPELINE_MARKER = "<!-- training-minimal-pipeline -->"
LOAD_WEIGHTS_MARKER = "<!-- training-load-weights -->"
EVAL_PRESET_MARKER = "<!-- training-eval-preset -->"
COLAB_SETTINGS_MARKER = "<!-- colab-settings -->"
COLAB_CONFIGS_MARKER = "<!-- colab-extract-configs -->"
COLAB_SERVE_CONFIG_MARKER = "<!-- colab-serve-config -->"
COLAB_PACKAGE_MARKER = "<!-- colab-package-weights -->"

ENV_KEYS = (
    "KEV_DRIVE_ROOT",
    "HF_HOME",
    "KEV_CONFIGS_DIR",
    "RUN_DIR",
    "CACHE_FILE",
    "KEV_TRAIN_CONFIG",
    "KEV_PRESET",
    "KEV_PRESET_DIR",
    "KEV_PRESET_CACHE",
)


@pytest.fixture()
def restore_env() -> Iterator[None]:
    saved = {key: os.environ.get(key) for key in ENV_KEYS}
    yield
    for key, value in saved.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def _snippet(path: Path, marker: str) -> str:
    text = path.read_text(encoding="utf-8")
    start = text.index(marker)
    match = FENCE_RE.search(text, start)
    assert match is not None, f"{path.name}: no code block after {marker}"
    return match.group(1)


def _run_snippet(path: Path, marker: str, namespace: dict[str, object]) -> None:
    source = _snippet(path, marker)
    exec(compile(source, f"<{path.name}:{marker}>", "exec"), namespace)


def _run_cli(argv: list[str], capsys: pytest.CaptureFixture[str]) -> dict[str, object]:
    code = cli_main(argv)
    captured = capsys.readouterr()
    assert code == 0, (argv, captured.err)
    payload = json.loads(captured.out)
    assert isinstance(payload, dict)
    return payload


def _commands(path: Path, marker: str) -> list[list[str]]:
    lines = [
        line.strip()
        for line in _snippet(path, marker).splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    commands = [shlex.split(line) for line in lines]
    for argv in commands:
        assert argv[0] == "kev"
    return commands


def _score_with_serve_config(serve_config_path: Path, weights_path: Path) -> None:
    serve_cfg = load_serve_config(serve_config_path)
    serving_cfg = serve_cfg.model_copy(update={"weights_path": str(weights_path)})
    backend = _build_serving_backend(serving_cfg)
    scored = backend.score_spans(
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
    assert math.isfinite(float(scored.calibrated_probs[0]))


@pytest.mark.parametrize("path", list(TRAINING.values()), ids=lambda item: item.name)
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


@pytest.mark.parametrize("path", list(TRAINING.values()), ids=lambda item: item.name)
def test_documented_cli_pipeline_runs(
    path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    namespace: dict[str, object] = {"__name__": "training_docs"}
    _run_snippet(path, EXTRACT_MARKER, namespace)

    commands = _commands(path, PIPELINE_MARKER)
    assert [argv[1] for argv in commands] == ["extract", "train", "calibrate", "eval", "bench"]

    extracted = _run_cli(commands[0][1:], capsys)
    assert extracted["span_train"] > 0
    assert extracted["span_val"] > 0
    assert extracted["guard_train"] > 0

    trained = _run_cli(commands[1][1:], capsys)
    assert trained["steps_run"] > 0
    assert trained["epochs_run"] >= 1
    assert Path(str(trained["weights_path"])).is_file()

    calibrated = _run_cli(commands[2][1:], capsys)
    heads = calibrated["heads"]
    assert {"span_scorer", "guard"} <= set(heads)
    for name in ("span_scorer", "guard"):
        head = heads[name]
        assert head["temperature"] is not None
        assert head["nll_before"] is not None and head["nll_after"] is not None
        assert head["ece_before"] is not None and head["ece_after"] is not None

    evaluated = _run_cli(commands[3][1:], capsys)
    for metric in ("recall_at_budget", "span_ece", "guard_f1", "guard_fpr"):
        assert evaluated[metric] is not None, metric

    benched = _run_cli(commands[4][1:], capsys)
    assert benched["score_spans_p50_ms"] > 0
    assert benched["score_spans_p95_ms"] > 0

    _run_snippet(path, SERVE_CONFIG_MARKER, namespace)
    _run_snippet(path, LOAD_WEIGHTS_MARKER, namespace)
    assert namespace["tensors"]
    assert namespace["meta"].backbone_id == "dummy-hash-64"

    _score_with_serve_config(
        tmp_path / "run" / "serve_config.yaml", tmp_path / "run" / "model.safetensors"
    )


@pytest.mark.parametrize("path", list(TRAINING.values()), ids=lambda item: item.name)
def test_documented_preset_comparison_yaml_runs(
    path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    restore_env: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    namespace: dict[str, object] = {"__name__": "training_docs"}
    _run_snippet(path, EXTRACT_MARKER, namespace)

    config = tmp_path / "configs" / "train_default.yaml"
    data = tmp_path / "data"
    run_dir = tmp_path / "run_meta"
    _run_cli(["extract", "--synthetic", "8", "--out-dir", str(data)], capsys)
    _run_cli(
        [
            "train",
            "--config",
            str(config),
            "--data-dir",
            str(data),
            "--out-dir",
            str(run_dir),
            "--backend",
            "auto",
            "--epochs",
            "1",
        ],
        capsys,
    )

    os.environ["KEV_PRESET"] = "qwen3-0.6b"
    os.environ["KEV_PRESET_DIR"] = str(run_dir)
    _run_snippet(path, EVAL_PRESET_MARKER, namespace)

    cfg = load_train_config(tmp_path / "eval_preset.yaml")
    spec = PRESET_CATALOG["qwen3-0.6b"]
    assert cfg.backbone.max_tokens == spec.max_tokens
    assert cfg.backbone.truncation_strategy == spec.truncation_strategy
    assert cfg.backbone.micro_batch_size == spec.micro_batch_size

    _, meta = load_weights(run_dir / "model.safetensors")
    assert cfg.adapter == meta.adapter_config
    assert set(cfg.heads) == set(meta.heads)


@pytest.mark.parametrize("path", list(COLAB.values()), ids=lambda item: item.name)
def test_colab_python_snippets_run_offline(
    path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    restore_env: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    drive_root = tmp_path / "drive"
    os.environ["KEV_DRIVE_ROOT"] = str(drive_root)
    os.environ["HF_HOME"] = str(tmp_path / "hf")
    os.environ["KEV_CONFIGS_DIR"] = str(tmp_path / "configs")
    os.environ["KEV_TRAIN_CONFIG"] = "train_default.yaml"
    os.environ.pop("RUN_DIR", None)
    os.environ.pop("CACHE_FILE", None)

    namespace: dict[str, object] = {"__name__": "colab_docs"}
    _run_snippet(path, COLAB_SETTINGS_MARKER, namespace)
    assert Path(str(namespace["drive_root"])) == drive_root
    assert os.environ["RUN_DIR"].startswith(str(drive_root))
    assert (drive_root / "data").is_dir()

    _run_snippet(path, COLAB_CONFIGS_MARKER, namespace)
    config = tmp_path / "configs" / "train_default.yaml"
    assert config.is_file()

    data = drive_root / "data" / "smoke"
    run_dir = Path(os.environ["RUN_DIR"])
    _run_cli(["extract", "--synthetic", "8", "--out-dir", str(data)], capsys)
    _run_cli(
        [
            "train",
            "--config",
            str(config),
            "--data-dir",
            str(data),
            "--out-dir",
            str(run_dir),
            "--backend",
            "auto",
            "--epochs",
            "1",
        ],
        capsys,
    )
    _run_cli(
        [
            "calibrate",
            "--weights",
            str(run_dir / "model.safetensors"),
            "--config",
            str(config),
            "--data-dir",
            str(data),
            "--backend",
            "auto",
        ],
        capsys,
    )

    _run_snippet(path, COLAB_SERVE_CONFIG_MARKER, namespace)
    train_cfg = load_train_config(config)
    serve_cfg = load_serve_config(run_dir / "serve_config.yaml")
    assert serve_cfg.backbone == train_cfg.backbone
    assert serve_cfg.adapter == train_cfg.adapter

    _run_snippet(path, COLAB_PACKAGE_MARKER, namespace)
    zip_path = Path(str(namespace["zip_path"]))
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path) as archive:
        names = set(archive.namelist())
        assert {"model.safetensors", "model.head_meta.json", "serve_config.yaml"} <= names
        assert "SHA256SUMS.txt" in names
        manifest = archive.read("SHA256SUMS.txt").decode("utf-8")
        for line in manifest.splitlines():
            digest, name = line.split("  ", 1)
            assert hashlib.sha256(archive.read(name)).hexdigest() == digest

    _score_with_serve_config(run_dir / "serve_config.yaml", run_dir / "model.safetensors")
