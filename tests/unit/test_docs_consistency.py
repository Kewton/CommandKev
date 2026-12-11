"""Keep the first-run documentation consistent with the implementation.

Covers ``README.md``, ``SECURITY.md``, ``CONTRIBUTING.md`` and ``docs/**/*.md``
(except ``docs/dev/``). The sources of truth are ``commandkev.__version__``,
``pyproject.toml``, ``commandkev.cli.build_parser()`` and ``ScoreSpansRequest``.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import tomllib
from pathlib import Path

import pytest

from commandkev import __version__
from commandkev.cli import build_parser
from commandkev.schemas import ScoreSpansRequest

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = REPO_ROOT / "docs"
EXCLUDED_DIR = DOCS_DIR / "dev"

DOC_FILES = [
    REPO_ROOT / "README.md",
    REPO_ROOT / "SECURITY.md",
    REPO_ROOT / "CONTRIBUTING.md",
]
DOC_FILES += sorted(path for path in DOCS_DIR.rglob("*.md") if EXCLUDED_DIR not in path.parents)

CODE_BLOCK_RE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
KEV_INVOCATION_RE = re.compile(r"(?<![\w/.-])kev\s+([A-Za-z][\w-]*)(.*)")
LINK_TARGET_RE = re.compile(r"\]\(\s*<?([^)\s>]+)>?\s*\)")
CURL_BODY_RE = re.compile(r"-d\s+'([^']*)'", re.DOTALL)
COMMAND_SEPARATOR_RE = re.compile(r"&&|\|\||;|\|")
TRAILING_COMMENT_RE = re.compile(r"\s+#.*$")
HELP_FLAGS = frozenset({"--help", "-h"})


def _code_blocks(text: str) -> list[str]:
    return CODE_BLOCK_RE.findall(text)


def _logical_lines(block: str) -> list[str]:
    """Join shell backslash continuations so flags on later lines are checked."""
    return re.sub(r"\\\n\s*", " ", block).splitlines()


def _command_tree() -> tuple[dict[tuple[str, ...], set[str]], dict[tuple[str, ...], set[str]]]:
    """Return per-command option strings and child subcommands for the CLI parser tree.

    ``options[path]`` holds the option strings accepted by exactly that command path,
    and ``children[path]`` holds its nested subcommands. Flat unions would let a flag
    from one subcommand (e.g. ``--preset``) pass for another (e.g. ``kev status``).
    """
    options: dict[tuple[str, ...], set[str]] = {}
    children: dict[tuple[str, ...], set[str]] = {}

    def walk(parser: argparse.ArgumentParser, path: tuple[str, ...]) -> None:
        options[path] = set()
        children[path] = set()
        subparser_actions = []
        for action in parser._actions:
            options[path].update(action.option_strings)
            if isinstance(action, argparse._SubParsersAction):
                subparser_actions.append(action)
        for action in subparser_actions:
            for name, subparser in action.choices.items():
                children[path].add(name)
                walk(subparser, path + (name,))

    walk(build_parser(), ())
    return options, children


def _validate_kev_line(
    line: str,
    options: dict[tuple[str, ...], set[str]],
    children: dict[tuple[str, ...], set[str]],
) -> tuple[list[str], int]:
    """Return ``(offenders, checked)`` for every ``kev`` invocation on one line."""
    offenders: list[str] = []
    checked = 0
    for segment in COMMAND_SEPARATOR_RE.split(line):
        statement = segment.strip()
        if not statement or statement.startswith("#"):
            continue
        statement = TRAILING_COMMENT_RE.sub("", statement).strip()
        match = KEV_INVOCATION_RE.search(statement)
        if match is None:
            continue
        try:
            tokens = [match.group(1), *shlex.split(match.group(2))]
        except ValueError:
            tokens = [match.group(1), *match.group(2).split()]
        if not tokens:
            continue
        checked += 1

        path: tuple[str, ...] = ()
        index = 0
        while index < len(tokens) and tokens[index] in children.get(path, set()):
            path = path + (tokens[index],)
            index += 1

        if path == ():
            if tokens[0] not in HELP_FLAGS:
                offenders.append(f"unknown kev subcommand {tokens[0]!r}")
            continue

        if children.get(path):
            if index >= len(tokens) or tokens[index] in HELP_FLAGS:
                if index < len(tokens):
                    continue
                offenders.append(
                    f"kev {' '.join(path)} requires a subcommand "
                    f"({', '.join(sorted(children[path]))})"
                )
            elif tokens[index].startswith("-"):
                offenders.append(
                    f"kev {' '.join(path)} requires a subcommand "
                    f"({', '.join(sorted(children[path]))})"
                )
            else:
                offenders.append(
                    f"kev {' '.join(path)} has no subcommand {tokens[index]!r} "
                    f"({', '.join(sorted(children[path]))})"
                )
            continue

        for token in tokens[index:]:
            if token.startswith("--"):
                flag = token.split("=", 1)[0]
                if flag not in options[path]:
                    offenders.append(f"kev {' '.join(path)}: unknown flag {flag}")
    return offenders, checked


def _project_extras() -> set[str]:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return set(data["project"]["optional-dependencies"])


@pytest.mark.parametrize("path", DOC_FILES, ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_no_current_version_pinned(path: Path) -> None:
    """The current version lives in pyproject.toml / __version__, not in the docs.

    The only allowance is the README's ``## Verified E2E Benchmark (...)`` heading,
    which records the version a measurement was taken at. Preset release tags
    (``v0.1.2``) are a different version string and are not matched at all.
    """
    pattern = re.compile(rf"(?<![\d.])v?{re.escape(__version__)}(?![\d.])")
    offenders = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not pattern.search(line):
            continue
        measurement_heading = path == REPO_ROOT / "README.md" and line.lstrip().startswith(
            "## Verified E2E Benchmark"
        )
        if not measurement_heading:
            offenders.append((line_number, line))
    assert offenders == [], f"{path} pins the current version: {offenders}"


@pytest.mark.parametrize("path", DOC_FILES, ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_no_legacy_port_18081(path: Path) -> None:
    assert "18081" not in path.read_text(encoding="utf-8"), f"{path} still uses port 18081"


@pytest.mark.parametrize("path", DOC_FILES, ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_relative_links_resolve(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    broken = []
    for target in LINK_TARGET_RE.findall(text):
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        relative = target.split("#", 1)[0]
        if not relative:
            continue
        if not (path.parent / relative).resolve().exists():
            broken.append(target)
    assert broken == [], f"{path} has broken relative links: {broken}"


def test_documented_extras_exist() -> None:
    extras = _project_extras()
    offenders = []
    checked = 0
    for path in DOC_FILES:
        text = path.read_text(encoding="utf-8")
        for group in re.findall(r"commandkev\[([^\]]+)\]", text):
            for name in (part.strip() for part in group.split(",")):
                if not name:
                    continue
                checked += 1
                if name not in extras:
                    offenders.append(f"{path.name}: commandkev[{name}]")
        for name in re.findall(r"--extra\s+([A-Za-z0-9_-]+)", text):
            checked += 1
            if name not in extras:
                offenders.append(f"{path.name}: --extra {name}")
    assert checked > 0, "No extras found to validate"
    assert offenders == [], f"Unknown extras in docs: {offenders}"


def test_documented_commands_and_flags_exist() -> None:
    options, children = _command_tree()
    offenders = []
    checked = 0
    for path in DOC_FILES:
        for block in _code_blocks(path.read_text(encoding="utf-8")):
            for line in _logical_lines(block):
                line_offenders, line_checked = _validate_kev_line(line, options, children)
                checked += line_checked
                offenders.extend(f"{path.name}: {message}" for message in line_offenders)
    assert checked > 0, "No kev commands found to validate"
    assert offenders == [], f"Documented CLI surface is stale: {offenders}"


def test_cli_validator_rejects_flag_from_another_subcommand() -> None:
    options, children = _command_tree()
    offenders, checked = _validate_kev_line("kev status --preset qwen3-0.6b", options, children)
    assert checked == 1
    assert any("--preset" in message for message in offenders), offenders


def test_cli_validator_rejects_wrong_command_hierarchy() -> None:
    options, children = _command_tree()
    offenders, checked = _validate_kev_line("kev claude-code --scope user", options, children)
    assert checked == 1
    assert any("unknown kev subcommand" in message for message in offenders), offenders

    offenders, _ = _validate_kev_line("kev init corpus", options, children)
    assert any("no subcommand" in message for message in offenders), offenders


def test_score_spans_curl_examples_validate() -> None:
    validated = 0
    for path in DOC_FILES:
        for block in _code_blocks(path.read_text(encoding="utf-8")):
            if "/v1/kev/score_spans" not in block:
                continue
            for body in CURL_BODY_RE.findall(block):
                payload = json.loads(body)
                ScoreSpansRequest.model_validate(payload)
                validated += 1
    assert validated > 0, "No score_spans curl example found to validate"
