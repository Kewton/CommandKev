"""End-to-end CLI tests (`kev extract -> train -> calibrate -> eval -> bench`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from commandkev.cli import main as cli_main

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_cli_extract_train_calibrate_eval_bench_pipeline(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "artifacts"
    cfg_path = str(REPO_ROOT / "configs" / "train_default.yaml")

    assert (
        cli_main(
            [
                "extract",
                "--synthetic",
                "16",
                "--out-dir",
                str(data_dir),
                "--val-ratio",
                "0.25",
                "--group-key",
                "task_id",
            ]
        )
        == 0
    )
    ext_out = json.loads(capsys.readouterr().out)
    assert ext_out["command"] == "extract"
    assert ext_out["span_train"] > 0 and ext_out["span_val"] > 0

    assert (
        cli_main(
            [
                "train",
                "--config",
                cfg_path,
                "--data-dir",
                str(data_dir),
                "--out-dir",
                str(out_dir),
                "--backend",
                "torch",
                "--epochs",
                "4",
            ]
        )
        == 0
    )
    tr_out = json.loads(capsys.readouterr().out)
    assert tr_out["command"] == "train"
    weights_path = tr_out["weights_path"]
    assert Path(weights_path).is_file()

    assert (
        cli_main(
            [
                "calibrate",
                "--weights",
                weights_path,
                "--config",
                cfg_path,
                "--data-dir",
                str(data_dir),
                "--backend",
                "torch",
            ]
        )
        == 0
    )
    cal_out = json.loads(capsys.readouterr().out)
    assert cal_out["command"] == "calibrate"
    assert "span_scorer" in cal_out["heads"]

    assert (
        cli_main(
            [
                "eval",
                "--weights",
                weights_path,
                "--config",
                cfg_path,
                "--data-dir",
                str(data_dir),
                "--budget",
                "500",
                "--backend",
                "torch",
            ]
        )
        == 0
    )
    ev_out = json.loads(capsys.readouterr().out)
    assert ev_out["command"] == "eval"
    assert ev_out["recall_at_budget"] >= 0.8

    assert (
        cli_main(
            [
                "bench",
                "--weights",
                weights_path,
                "--config",
                cfg_path,
                "--backend",
                "torch",
                "--num-runs",
                "5",
                "--num-spans",
                "8",
            ]
        )
        == 0
    )
    bn_out = json.loads(capsys.readouterr().out)
    assert bn_out["command"] == "bench"
    assert bn_out["score_spans_p50_ms"] > 0.0
    assert bn_out["guard_p50_ms"] > 0.0
