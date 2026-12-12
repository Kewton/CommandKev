"""Static quality checks for ``notebooks/colab_quickstart.ipynb`` (#69)."""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path
from typing import Any

from commandkev import __version__
from commandkev.cli import build_parser

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "colab_quickstart.ipynb"
COLAB_URL = (
    "https://colab.research.google.com/github/Kewton/CommandKev/blob/main/"
    "notebooks/colab_quickstart.ipynb"
)
LOCAL_PATH_RE = re.compile(r"/(?:Users|home|private)/[A-Za-z0-9._-]+/")
SECRET_PATTERNS = (
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"),
)


def _notebook() -> dict[str, Any]:
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def _cell_source(cell: dict[str, Any]) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else source


def _code_cells() -> list[dict[str, Any]]:
    return [cell for cell in _notebook()["cells"] if cell["cell_type"] == "code"]


def _cell_tags() -> set[str]:
    tags: set[str] = set()
    for cell in _notebook()["cells"]:
        tags.update(cell.get("metadata", {}).get("tags", []))
    return tags


def test_notebook_is_valid_nbformat_v4() -> None:
    notebook = _notebook()
    assert notebook["nbformat"] == 4
    assert isinstance(notebook["nbformat_minor"], int)
    assert notebook["metadata"]["kernelspec"]["language"] == "python"
    assert notebook["cells"], "notebook has no cells"
    for cell in notebook["cells"]:
        assert cell["cell_type"] in {"markdown", "code"}
        assert isinstance(cell["metadata"], dict)
        assert isinstance(cell["source"], (str, list))


def test_code_cells_have_no_saved_outputs_or_execution_counts() -> None:
    for index, cell in enumerate(_code_cells()):
        assert cell["outputs"] == [], f"code cell {index} stores outputs"
        assert cell["execution_count"] is None, f"code cell {index} stores execution_count"


def test_code_cells_compile_as_python() -> None:
    for index, cell in enumerate(_code_cells()):
        source = _cell_source(cell)
        cleaned = "\n".join(
            line for line in source.splitlines() if not line.lstrip().startswith(("!", "%"))
        )
        compile(cleaned, f"<notebook-cell-{index}>", "exec")


def test_notebook_has_no_local_paths_secrets_or_version_pins() -> None:
    text = NOTEBOOK_PATH.read_text(encoding="utf-8")
    assert LOCAL_PATH_RE.search(text) is None, "notebook contains a local absolute path"
    for pattern in SECRET_PATTERNS:
        assert pattern.search(text) is None, f"notebook contains a secret-like value: {pattern}"
    assert re.search(r"\bcommandkev\b[^\n]*==\s*\d", text) is None, "package version is pinned"
    assert __version__ not in text, "current package version appears in the notebook"
    assert "--upgrade" not in text
    assert "commandkev[torch" not in text


def test_parts_and_cells_are_ordered() -> None:
    notebook = _notebook()
    markdown = "\n".join(
        _cell_source(cell) for cell in notebook["cells"] if cell["cell_type"] == "markdown"
    )
    positions = [markdown.find(f"Part {number}") for number in (1, 2, 3)]
    assert all(position >= 0 for position in positions), positions
    assert positions == sorted(positions), positions
    assert {"params", "setup", "helpers", "part1", "part2", "part3"} <= _cell_tags()


def test_colab_links_point_to_the_existing_notebook() -> None:
    assert NOTEBOOK_PATH.is_file()
    for document in (REPO_ROOT / "README.md", REPO_ROOT / "docs" / "colab_training.md"):
        text = document.read_text(encoding="utf-8")
        assert COLAB_URL in text, f"{document} has no Open in Colab link"
        for url in re.findall(r"https://colab\.research\.google\.com/github/[^\s)]+", text):
            assert url == COLAB_URL, f"{document} links to an unexpected notebook: {url}"


def _subparsers(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return action.choices
    return {}


def _option_actions(parser: argparse.ArgumentParser) -> dict[str, argparse.Action]:
    return {option: action for action in parser._actions for option in action.option_strings}


def _dummy_value(action: argparse.Action) -> str | None:
    if action.nargs == 0:
        return None
    if action.choices:
        return str(next(iter(action.choices)))
    if action.type is int:
        return "1"
    if action.type is float:
        return "1.0"
    return "x"


def _run_kev_calls() -> list[ast.Call]:
    calls: list[ast.Call] = []
    for cell in _code_cells():
        for node in ast.walk(ast.parse(_cell_source(cell))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "run_kev"
            ):
                calls.append(node)
    return calls


def _argv_for_call(node: ast.Call) -> list[str]:
    args = node.args
    assert args, "run_kev() needs at least a subcommand"
    first = args[0]
    assert isinstance(first, ast.Constant) and isinstance(first.value, str), (
        "run_kev() first argument must be a literal subcommand"
    )

    parser = build_parser()
    current = _subparsers(parser).get(first.value)
    assert current is not None, f"unknown kev subcommand {first.value!r}"
    argv = [first.value]
    index = 1
    while index < len(args):
        child = args[index]
        children = _subparsers(current)
        if (
            isinstance(child, ast.Constant)
            and isinstance(child.value, str)
            and child.value in children
        ):
            argv.append(child.value)
            current = children[child.value]
            index += 1
            continue
        break

    options = _option_actions(current)
    flags: list[str] = []
    for arg in args[index:]:
        if not isinstance(arg, ast.Constant) or not isinstance(arg.value, str):
            continue
        if not arg.value.startswith("--"):
            continue
        flag = arg.value.split("=", 1)[0]
        assert flag in options, f"`kev {first.value}` does not accept {flag}"
        flags.append(flag)

    for flag in flags:
        value = _dummy_value(options[flag])
        argv.extend([flag] if value is None else [flag, value])
    for option, action in options.items():
        if action.required and option not in flags:
            value = _dummy_value(action)
            argv.extend([option] if value is None else [option, value])
    return argv


def test_notebook_kev_commands_parse_with_build_parser() -> None:
    calls = _run_kev_calls()
    assert len(calls) >= 8, f"found only {len(calls)} run_kev() calls"
    parser = build_parser()
    argvs = [_argv_for_call(node) for node in calls]
    for argv in argvs:
        try:
            parser.parse_args(argv)
        except SystemExit as exc:  # pragma: no cover - only reached on a CLI mismatch
            raise AssertionError(f"build_parser() rejected notebook command {argv}") from exc
    subcommands = {argv[0] for argv in argvs}
    assert {"pull", "up", "down", "extract", "train", "calibrate", "eval", "bench"} <= subcommands
