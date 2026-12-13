"""Static quality checks for ``notebooks/*.ipynb`` (#69)."""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

from commandkev import __version__
from commandkev.cli import build_parser
from commandkev.config import load_serve_config, load_train_config

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
NOTEBOOK_PATHS = sorted(NOTEBOOKS_DIR.glob("*.ipynb"))
NOTEBOOK_PATH = NOTEBOOKS_DIR / "colab_quickstart.ipynb"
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
_MISSING = object()


def _notebook(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _cell_source(cell: dict[str, Any]) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else source


def _code_cells(path: Path) -> list[dict[str, Any]]:
    return [cell for cell in _notebook(path)["cells"] if cell["cell_type"] == "code"]


def _cell_by_tag(path: Path, tag: str) -> dict[str, Any]:
    for cell in _code_cells(path):
        if tag in cell.get("metadata", {}).get("tags", []):
            return cell
    raise AssertionError(f"{path.name} has no code cell tagged {tag!r}")


def _cell_tags(path: Path) -> set[str]:
    tags: set[str] = set()
    for cell in _notebook(path)["cells"]:
        tags.update(cell.get("metadata", {}).get("tags", []))
    return tags


def test_quickstart_notebook_exists() -> None:
    assert NOTEBOOK_PATH in NOTEBOOK_PATHS
    assert NOTEBOOKS_DIR.is_dir()


@pytest.mark.parametrize("path", NOTEBOOK_PATHS, ids=lambda item: item.name)
def test_notebook_asks_colab_for_a_t4_gpu(path: Path) -> None:
    metadata = _notebook(path)["metadata"]
    assert metadata.get("accelerator") == "GPU"
    assert metadata.get("colab", {}).get("gpuType") == "T4"
    assert "gpuClass" not in metadata.get("colab", {}), "use gpuType, not the old gpuClass"


def test_settings_form_has_a_continue_on_cpu_switch() -> None:
    params = _cell_source(_cell_by_tag(NOTEBOOK_PATH, "params"))
    assert 'CONTINUE_ON_CPU = False  #@param {type:"boolean"}' in params


@pytest.mark.parametrize("path", NOTEBOOK_PATHS, ids=lambda item: item.name)
def test_notebook_is_valid_nbformat_v4(path: Path) -> None:
    notebook = _notebook(path)
    assert notebook["nbformat"] == 4
    assert isinstance(notebook["nbformat_minor"], int)
    assert notebook["metadata"]["kernelspec"]["language"] == "python"
    assert notebook["cells"], "notebook has no cells"
    for cell in notebook["cells"]:
        assert cell["cell_type"] in {"markdown", "code"}
        assert isinstance(cell["metadata"], dict)
        assert isinstance(cell["source"], (str, list))


@pytest.mark.parametrize("path", NOTEBOOK_PATHS, ids=lambda item: item.name)
def test_code_cells_have_no_saved_outputs_or_execution_counts(path: Path) -> None:
    for index, cell in enumerate(_code_cells(path)):
        assert cell["outputs"] == [], f"{path.name} code cell {index} stores outputs"
        assert cell["execution_count"] is None, (
            f"{path.name} code cell {index} stores execution_count"
        )


@pytest.mark.parametrize("path", NOTEBOOK_PATHS, ids=lambda item: item.name)
def test_code_cells_are_pure_python(path: Path) -> None:
    for index, cell in enumerate(_code_cells(path)):
        source = _cell_source(cell)
        for line in source.splitlines():
            assert not line.lstrip().startswith(("!", "%")), (
                f"{path.name} code cell {index} contains a magic line: {line!r}"
            )
        compile(source, f"<{path.name}-cell-{index}>", "exec")


@pytest.mark.parametrize("path", NOTEBOOK_PATHS, ids=lambda item: item.name)
def test_notebooks_have_no_local_paths_secrets_or_version_pins(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert LOCAL_PATH_RE.search(text) is None, f"{path.name} contains a local absolute path"
    for pattern in SECRET_PATTERNS:
        assert pattern.search(text) is None, f"{path.name} contains a secret-like value: {pattern}"
    assert re.search(r"\bcommandkev\b[^\n]*==\s*\d", text) is None, "package version is pinned"
    assert __version__ not in text, f"current package version appears in {path.name}"
    code_text = "\n".join(_cell_source(cell) for cell in _code_cells(path))
    assert "--upgrade" not in code_text
    assert "commandkev[torch" not in code_text


PART_TAGS = {
    "params",
    "helpers",
    "setup",
    "part1_server",
    "part1",
    "part1_custom",
    "part2_data",
    "part2",
    "part3_server",
    "part3",
    "part4",
}


def test_parts_and_cells_are_ordered() -> None:
    notebook = _notebook(NOTEBOOK_PATH)
    markdown = "\n".join(
        _cell_source(cell) for cell in notebook["cells"] if cell["cell_type"] == "markdown"
    )
    positions = [markdown.find(f"Part {number}") for number in (1, 2, 3, 4)]
    assert all(position >= 0 for position in positions), positions
    assert positions == sorted(positions), positions
    assert _cell_tags(NOTEBOOK_PATH) >= PART_TAGS
    assert "The next cells" not in markdown
    assert "→ Models" not in markdown
    assert "cannot run Part 1" not in markdown


def test_each_part_has_a_setup_and_a_run_cell() -> None:
    tags = _cell_tags(NOTEBOOK_PATH)
    for pair in (
        ("part1_server", "part1"),
        ("part2_data", "part2"),
        ("part3_server", "part3"),
    ):
        assert set(pair) <= tags, pair


def test_code_cells_do_not_import_extra_ui_libraries() -> None:
    disallowed = {
        "matplotlib",
        "plotly",
        "pandas",
        "seaborn",
        "ipywidgets",
        "bokeh",
        "altair",
    }
    for cell in _code_cells(NOTEBOOK_PATH):
        tree = ast.parse(_cell_source(cell))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules = [node.module]
            else:
                continue
            for module in modules:
                assert module.split(".")[0] not in disallowed, f"unexpected import {module!r}"


def test_rendered_logs_are_html_escaped_before_display() -> None:
    helpers = _cell_source(_cell_by_tag(NOTEBOOK_PATH, "helpers"))
    assert "from IPython.display import HTML, display" in helpers
    assert 'html.escape(result["raw_text"])' in helpers
    assert 'html.escape(result["selected_text"])' in helpers


def test_part1_custom_uses_a_raw_pasted_variable_and_a_placeholder() -> None:
    source = _cell_source(_cell_by_tag(NOTEBOOK_PATH, "part1_custom"))
    assert "CUSTOM_LOG" in source
    assert "<<<PASTE YOUR TOOL OUTPUT HERE>>>" in source
    assert "CUSTOM_LOG_PLACEHOLDER" in source
    assert 'CUSTOM_LOG = r"""' in source
    assert "paste it in two parts" in source


def test_colab_links_point_to_the_existing_notebook() -> None:
    assert NOTEBOOK_PATH.is_file()
    for document in (REPO_ROOT / "README.md", REPO_ROOT / "docs" / "colab_training.md"):
        text = document.read_text(encoding="utf-8")
        assert COLAB_URL in text, f"{document} has no Open in Colab link"
        for url in re.findall(r"https://colab\.research\.google\.com/github/[^\s)]+", text):
            assert url == COLAB_URL, f"{document} links to an unexpected notebook: {url}"


@pytest.mark.parametrize("name", ["train_default.yaml", "preset_qwen3_0.6b.yaml"])
def test_generated_serve_config_matches_the_training_yaml(name: str, tmp_path: Path) -> None:
    train = load_train_config(REPO_ROOT / "configs" / name)
    payload = {
        "backend": "auto",
        "mode": "active",
        "backbone": train.backbone.model_dump(mode="json"),
        "adapter": train.adapter.model_dump(mode="json"),
    }
    path = tmp_path / "serve_config.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    serve = load_serve_config(path)
    assert serve.backend == "auto"
    assert serve.mode == "active"
    assert serve.backbone == train.backbone
    assert serve.adapter == train.adapter
    build_parser().parse_args(["serve", "--config", str(path), "--weights", "model.safetensors"])


def _notebook_text_without_sample_data() -> str:
    """Notebook text with the embedded scenarios.js copy removed.

    The bundled grep sample legitimately names ``serve_qwen3_0.6b.yaml``; the
    assertion below is about the notebook's own instructions.
    """
    lines: list[str] = []
    for cell in _notebook(NOTEBOOK_PATH)["cells"]:
        for line in _cell_source(cell).splitlines():
            if line.startswith("_INLINE_SCENARIOS = "):
                continue
            lines.append(line)
    return "\n".join(lines)


def test_part3_documents_the_generated_serve_config_and_extras() -> None:
    text = _notebook_text_without_sample_data()
    assert "serve_config.yaml" in text
    assert "kev serve --config serve_config.yaml --weights model.safetensors" in text
    assert "serve_qwen3_0.6b.yaml" not in text
    assert "commandkev[mlx,server]" in text
    assert "commandkev[torch,server]" in text

    extras = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "optional-dependencies"
    ]
    assert {"mlx", "torch", "server", "train"} <= set(extras)
    assert any(dependency.startswith("transformers") for dependency in extras["torch"])
    assert any(dependency.startswith("fastapi") for dependency in extras["server"])

    # Importing the CLI (and therefore `kev serve`) does not require the train extra's datasets.
    result = subprocess.run(
        [sys.executable, "-c", "import sys; sys.modules['datasets'] = None; import commandkev.cli"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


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


def _literal(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
    ):
        return -node.operand.value
    return _MISSING


def _param_constants(path: Path) -> dict[str, Any]:
    constants: dict[str, Any] = {}
    tree = ast.parse(_cell_source(_cell_by_tag(path, "params")))
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            value = _literal(node.value)
            if value is not _MISSING:
                constants[node.targets[0].id] = value
    return constants


def _render_value(node: ast.AST, action: argparse.Action | None, constants: dict[str, Any]) -> str:
    literal = _literal(node)
    if literal is not _MISSING:
        return str(literal)
    if isinstance(node, ast.Name) and node.id in constants:
        return str(constants[node.id])
    if action is not None:
        dummy = _dummy_value(action)
        assert dummy is not None
        return dummy
    return "__dynamic__"


def _command_calls(path: Path) -> list[tuple[ast.Call, str, dict[ast.AST, ast.AST]]]:
    calls: list[tuple[ast.Call, str, dict[ast.AST, ast.AST]]] = []
    for cell in _code_cells(path):
        source = _cell_source(cell)
        tree = ast.parse(source)
        parents = {
            child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)
        }
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in {"run_kev", "kev_command"}
            ):
                calls.append((node, source, parents))
    return calls


def _guarded_by_help(call: ast.Call, source: str, parents: dict[ast.AST, ast.AST]) -> bool:
    node: ast.AST = call
    while node in parents:
        parent = parents[node]
        if isinstance(parent, ast.If):
            test_source = ast.get_source_segment(source, parent.test) or ""
            if "sample-traces" in test_source and "kev_help_text" in test_source:
                return True
        node = parent
    return False


def _argv_for_command(
    call: ast.Call, constants: dict[str, Any], parser: argparse.ArgumentParser
) -> list[str]:
    first = _literal(call.args[0])
    assert isinstance(first, str), "command subcommand must be a literal string"
    current = _subparsers(parser).get(first)
    assert current is not None, f"unknown kev subcommand {first!r}"
    argv = [first]
    index = 1
    while index < len(call.args):
        child = _literal(call.args[index])
        children = _subparsers(current)
        if isinstance(child, str) and child in children:
            argv.append(child)
            current = children[child]
            index += 1
            continue
        break

    options = _option_actions(current)
    while index < len(call.args):
        node = call.args[index]
        literal = _literal(node)
        if isinstance(literal, str) and literal.startswith("--"):
            flag = literal.split("=", 1)[0]
            assert flag in options, f"`kev {first}` does not accept {flag}"
            argv.append(flag)
            action = options[flag]
            if action.nargs != 0:
                index += 1
                assert index < len(call.args), f"{flag} has no value in the notebook call"
                argv.append(_render_value(call.args[index], action, constants))
        else:
            argv.append(_render_value(node, None, constants))
        index += 1
    return argv


def test_notebook_kev_commands_parse_with_build_parser() -> None:
    constants = _param_constants(NOTEBOOK_PATH)
    parser = build_parser()
    subcommands = _subparsers(parser)
    checked: list[list[str]] = []
    sample_traces = 0
    for call, source, parents in _command_calls(NOTEBOOK_PATH):
        assert call.args, f"a {call.func.id}() call has no arguments"  # type: ignore[attr-defined]
        first = _literal(call.args[0])
        if first == "--help":
            continue
        if first is _MISSING:
            assert isinstance(call.func, ast.Name) and call.func.id == "kev_command"
            continue
        assert isinstance(first, str)
        if first == "sample-traces":
            sample_traces += 1
            assert _guarded_by_help(call, source, parents), (
                "sample-traces must stay inside a kev_help_text() check"
            )
            if "sample-traces" in subcommands:
                argv = _argv_for_command(call, constants, parser)
                parser.parse_args(argv)
                checked.append(argv)
            continue
        argv = _argv_for_command(call, constants, parser)
        try:
            parser.parse_args(argv)
        except SystemExit as exc:
            raise AssertionError(f"build_parser() rejected notebook command {argv}") from exc
        checked.append(argv)

    assert len(checked) >= 8, f"found only {len(checked)} executable commands"
    assert sample_traces == 1, "expected one guarded sample-traces call"
    names = [argv[0] for argv in checked]
    assert "logs" in names, "the `kev logs` fallback must be checked too"
    assert {"pull", "up", "down", "extract", "train", "calibrate", "eval", "bench"} <= set(names)
