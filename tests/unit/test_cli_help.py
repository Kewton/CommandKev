"""Every `kev` option and subcommand explains itself in `--help` (Issue #56).

The parser is walked recursively, so subcommands and options added later are
covered without editing this module.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator

import pytest

from commandkev.cli import build_parser
from commandkev.cli import main as cli_main

ParserPath = tuple[str, ...]

# Contract that must stay backward compatible while help text is added: the
# dest, default, choices and required-ness of every option touched by #56.
TOUCHED_OPTIONS = {
    ("extract", "--val-ratio"): ("val_ratio", 0.25, None, False),
    ("extract", "--group-key"): ("group_key", "task_id", ["task_id", "repo"], False),
    ("extract", "--seed"): ("seed", 42, None, False),
    ("extract", "--synthetic"): ("synthetic", 24, None, False),
    ("train", "--backend"): ("backend", None, ["auto", "mlx", "torch"], False),
    ("train", "--epochs"): ("epochs", None, None, False),
    ("calibrate", "--eval-split"): ("eval_split", "val", ["val", "test"], False),
    ("calibrate", "--backend"): ("backend", "auto", ["auto", "mlx", "torch"], False),
    ("calibrate", "--scalar-guard"): ("scalar_guard", False, None, False),
    ("eval", "--eval-split"): ("eval_split", "val", ["val", "test"], False),
    ("eval", "--budget"): ("budget", 500, None, False),
    ("eval", "--backend"): ("backend", "auto", ["auto", "mlx", "torch"], False),
    ("serve", "--backend"): ("backend", None, ["heuristic", "mlx", "torch", "auto"], False),
    ("serve", "--mode"): ("mode", None, ["active", "shadow"], False),
    ("serve", "--host"): ("host", "127.0.0.1", None, False),
    ("serve", "--port"): ("port", 8081, None, False),
    ("pull", "--cache-dir"): ("cache_dir", None, None, False),
    ("gui", "--host"): ("host", "127.0.0.1", None, False),
    ("gui", "--port"): ("port", 8081, None, False),
    ("gui", "--workspace"): ("workspace", "workspace", None, False),
    ("gui", "--backend"): ("backend", "auto", ["auto", "mlx", "torch"], False),
    ("gui", "--mode"): ("mode", None, ["active", "shadow"], False),
    ("gui", "--max-upload-mb"): ("max_upload_mb", 64.0, None, False),
    ("bench", "--backend"): ("backend", "auto", ["auto", "mlx", "torch", "heuristic"], False),
    ("bench", "--num-runs"): ("num_runs", 20, None, False),
    ("bench", "--num-spans"): ("num_spans", 16, None, False),
    ("corpus", "build", "--public-swe-dataset"): (
        "public_swe_dataset",
        "SWE-bench/SWE-smith-trajectories",
        None,
        False,
    ),
    ("corpus", "build", "--public-swe-resolved"): ("public_swe_resolved", 0, None, False),
    ("corpus", "build", "--public-swe-unresolved"): ("public_swe_unresolved", 0, None, False),
    ("corpus", "build", "--no-real-exec"): ("no_real_exec", False, None, False),
    ("corpus", "build", "--exclude-tasks-file"): ("exclude_tasks_file", None, None, False),
    ("corpus", "build", "--holdout-repo"): ("holdout_repo", None, None, False),
    ("corpus", "build", "--seed"): ("seed", 42, None, False),
    ("corpus", "stats", "--exclude-tasks-file"): ("exclude_tasks_file", None, None, False),
    ("up", "--backend"): ("backend", None, ["auto", "mlx", "torch", "heuristic"], False),
    ("up", "--mode"): ("mode", None, ["active", "shadow"], False),
    ("up", "--host"): ("host", "127.0.0.1", None, False),
    ("up", "--port"): ("port", 8081, None, False),
    ("up", "--wait-timeout"): ("wait_timeout", 180.0, None, False),
    ("down", "--port"): ("port", 8081, None, False),
    ("down", "--timeout"): ("timeout", 10.0, None, False),
    ("status", "--host"): ("host", "127.0.0.1", None, False),
    ("status", "--port"): ("port", 8081, None, False),
    ("logs", "--port"): ("port", 8081, None, False),
    ("logs", "--lines"): ("lines", 50, None, False),
    ("doctor", "--host"): ("host", "127.0.0.1", None, False),
    ("doctor", "--port"): ("port", 8081, None, False),
}


def _iter_parsers(
    parser: argparse.ArgumentParser, path: ParserPath = ()
) -> Iterator[tuple[ParserPath, argparse.ArgumentParser]]:
    yield path, parser
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, subparser in action.choices.items():
                yield from _iter_parsers(subparser, path + (name,))


def _iter_actions(
    parser: argparse.ArgumentParser, path: ParserPath = ()
) -> Iterator[tuple[ParserPath, argparse.Action]]:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, subparser in action.choices.items():
                yield from _iter_actions(subparser, path + (name,))
        else:
            yield path, action


def _iter_subcommands(
    parser: argparse.ArgumentParser, path: ParserPath = ()
) -> Iterator[tuple[ParserPath, str, str | None]]:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            declared = {choice.dest: choice.help for choice in action._choices_actions}
            for name in action.choices:
                yield path, name, declared.get(name)
            for name, subparser in action.choices.items():
                yield from _iter_subcommands(subparser, path + (name,))


def _has_help(text: object) -> bool:
    return text is not None and text is not argparse.SUPPRESS and bool(str(text).strip())


def _argument_help_offenders(
    parser: argparse.ArgumentParser,
) -> list[tuple[ParserPath, tuple[str, ...]]]:
    offenders = []
    for path, action in _iter_actions(parser):
        if not _has_help(action.help):
            label = tuple(action.option_strings) or (action.dest,)
            offenders.append((path, label))
    return offenders


def _subcommand_help_offenders(parser: argparse.ArgumentParser) -> list[tuple[ParserPath, str]]:
    offenders = []
    for path, name, help_text in _iter_subcommands(parser):
        if not _has_help(help_text):
            offenders.append((path, name))
    return offenders


def _option_action(
    parser: argparse.ArgumentParser, path: ParserPath, option: str
) -> argparse.Action:
    current = parser
    for name in path:
        subparsers = next(
            action for action in current._actions if isinstance(action, argparse._SubParsersAction)
        )
        current = subparsers.choices[name]
    for action in current._actions:
        if option in action.option_strings:
            return action
    raise AssertionError(f"kev {' '.join(path)} has no {option} option")


def test_every_argument_has_help() -> None:
    offenders = _argument_help_offenders(build_parser())
    assert offenders == [], f"arguments without help text: {offenders}"


def test_every_subcommand_has_help() -> None:
    offenders = _subcommand_help_offenders(build_parser())
    assert offenders == [], f"subcommands without help text: {offenders}"


def _synthetic_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="synthetic")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("no-help")
    subparsers.add_parser("hidden", help=argparse.SUPPRESS)
    documented = subparsers.add_parser("documented", help="documented subcommand")
    documented.add_argument("positional")
    documented.add_argument("--no-help")
    documented.add_argument("--hidden", help=argparse.SUPPRESS)
    documented.add_argument("--documented", help="documented option")
    return parser


def test_detects_subcommands_without_help() -> None:
    assert _subcommand_help_offenders(_synthetic_parser()) == [
        ((), "no-help"),
        ((), "hidden"),
    ]


def test_detects_arguments_without_help() -> None:
    assert _argument_help_offenders(_synthetic_parser()) == [
        (("documented",), ("positional",)),
        (("documented",), ("--no-help",)),
        (("documented",), ("--hidden",)),
    ]


def test_format_help_never_raises() -> None:
    for path, parser in _iter_parsers(build_parser()):
        text = parser.format_help()
        assert text.startswith("usage:"), f"kev {' '.join(path)}"


TOUCHED_OPTION_CASES = [(path[:-1], path[-1]) for path in TOUCHED_OPTIONS]


@pytest.mark.parametrize(("path", "option"), TOUCHED_OPTION_CASES)
def test_touched_options_keep_their_contract(path: ParserPath, option: str) -> None:
    dest, default, choices, required = TOUCHED_OPTIONS[(*path, option)]
    action = _option_action(build_parser(), path, option)
    assert action.dest == dest
    assert action.default == default
    assert action.choices == choices
    assert action.required is required


@pytest.mark.parametrize(
    "argv",
    [
        ["--help"],
        ["up", "--help"],
        ["corpus", "build", "--help"],
        ["gui", "--help"],
    ],
)
def test_representative_help_exits_zero(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli_main(argv)
    assert excinfo.value.code == 0
    assert "usage:" in capsys.readouterr().out
