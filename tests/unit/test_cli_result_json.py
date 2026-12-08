"""Tests for the backward-compatible `--result-json` and `--eval-split` CLI options."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from commandkev.cli import _load_eval_split, build_parser
from commandkev.cli import main as cli_main


def test_result_json_matches_stdout(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    result_path = tmp_path / "out" / "result.json"
    rc = cli_main(
        [
            "extract",
            "--synthetic",
            "6",
            "--out-dir",
            str(tmp_path / "data"),
            "--result-json",
            str(result_path),
        ]
    )
    assert rc == 0
    stdout_summary = json.loads(capsys.readouterr().out)
    assert json.loads(result_path.read_text(encoding="utf-8")) == stdout_summary
    assert not list(result_path.parent.glob(".*.tmp"))


@pytest.mark.parametrize(
    "argv",
    [
        ["train", "--data-dir", "d", "--out-dir", "o"],
        ["calibrate", "--weights", "w", "--data-dir", "d"],
        ["eval", "--weights", "w", "--data-dir", "d"],
        ["bench"],
        ["serve"],
        ["corpus", "build", "--out-dir", "o"],
        ["corpus", "stats", "--corpus-dir", "c"],
    ],
)
def test_every_subcommand_accepts_result_json(argv: list[str]) -> None:
    args = build_parser().parse_args([*argv, "--result-json", "r.json"])
    assert args.result_json == "r.json"


def test_eval_split_option_defaults_and_choices() -> None:
    parser = build_parser()
    assert parser.parse_args(["eval", "--weights", "w", "--data-dir", "d"]).eval_split == "val"
    args = parser.parse_args(
        ["calibrate", "--weights", "w", "--data-dir", "d", "--eval-split", "test"]
    )
    assert args.eval_split == "test"
    with pytest.raises(SystemExit):
        parser.parse_args(["eval", "--weights", "w", "--data-dir", "d", "--eval-split", "train"])


def test_load_eval_split_reads_requested_split(tmp_path: Path) -> None:
    cli_main(["extract", "--synthetic", "8", "--out-dir", str(tmp_path)])
    for kind in ("span", "guard"):
        (tmp_path / f"{kind}_test.jsonl").write_text(
            (tmp_path / f"{kind}_val.jsonl").read_text(encoding="utf-8").splitlines()[0] + "\n",
            encoding="utf-8",
        )
    span_val, guard_val = _load_eval_split(tmp_path, "val")
    span_test, guard_test = _load_eval_split(tmp_path, "test")
    assert len(span_test) == 1 and len(guard_test) == 1
    assert len(span_val) >= 1 and len(guard_val) >= 1
    assert _load_eval_split(tmp_path / "missing", "test") == ([], [])
