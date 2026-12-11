"""Keep the first-run documentation consistent with the implementation.

Covers ``README.md``, ``SECURITY.md``, ``CONTRIBUTING.md`` and ``docs/**/*.md``
(except ``docs/dev/``). The sources of truth are ``commandkev.__version__``,
``pyproject.toml``, ``commandkev.cli.build_parser()`` and ``ScoreSpansRequest``.
"""

from __future__ import annotations

import argparse
import json
import re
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
KEV_COMMAND_RE = re.compile(r"(?<![\w-])kev\s+([A-Za-z][\w-]*)")
FLAG_RE = re.compile(r"(?<![\w-])(--[A-Za-z][\w-]*)")
LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)")
CURL_BODY_RE = re.compile(r"-d\s+'([^']*)'", re.DOTALL)


def _code_blocks(text: str) -> list[str]:
    return CODE_BLOCK_RE.findall(text)


def _logical_lines(block: str) -> list[str]:
    """Join shell backslash continuations so flags on later lines are checked."""
    return re.sub(r"\\\n\s*", " ", block).splitlines()


def _parser_vocabulary() -> tuple[set[str], set[str]]:
    """Return every subcommand name and every option string in the CLI parser tree."""
    names: set[str] = set()
    options: set[str] = set()

    def walk(parser: argparse.ArgumentParser) -> None:
        for action in parser._actions:
            options.update(action.option_strings)
            if isinstance(action, argparse._SubParsersAction):
                for name, subparser in action.choices.items():
                    names.add(name)
                    walk(subparser)

    walk(build_parser())
    return names, options


def _project_extras() -> set[str]:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return set(data["project"]["optional-dependencies"])


@pytest.mark.parametrize("path", DOC_FILES, ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_no_current_version_pinned(path: Path) -> None:
    """The current version lives in pyproject.toml / __version__, not in the docs.

    ``Verified E2E Benchmark`` headings are measurement records and may name the
    version they were measured at. Preset release tags (``v0.1.2``) are a different
    version string and are not matched at all.
    """
    pattern = re.compile(rf"(?<![\d.])v?{re.escape(__version__)}(?![\d.])")
    offenders = [
        (line_number, line)
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if pattern.search(line) and "Verified E2E Benchmark" not in line
    ]
    assert offenders == [], f"{path} pins the current version: {offenders}"


@pytest.mark.parametrize("path", DOC_FILES, ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_no_legacy_port_18081(path: Path) -> None:
    assert "18081" not in path.read_text(encoding="utf-8"), f"{path} still uses port 18081"


@pytest.mark.parametrize("path", DOC_FILES, ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_relative_links_resolve(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    broken = []
    for target in LINK_RE.findall(text):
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
    for path in DOC_FILES:
        text = path.read_text(encoding="utf-8")
        for group in re.findall(r"commandkev\[([^\]]+)\]", text):
            for name in (part.strip() for part in group.split(",")):
                if name and name not in extras:
                    offenders.append(f"{path.name}: commandkev[{name}]")
        for name in re.findall(r"--extra\s+([A-Za-z0-9_-]+)", text):
            if name not in extras:
                offenders.append(f"{path.name}: --extra {name}")
    assert offenders == [], f"Unknown extras in docs: {offenders}"


def test_documented_commands_and_flags_exist() -> None:
    names, options = _parser_vocabulary()
    offenders = []
    for path in DOC_FILES:
        for block in _code_blocks(path.read_text(encoding="utf-8")):
            for line in _logical_lines(block):
                match = KEV_COMMAND_RE.search(line)
                if match is None:
                    continue
                subcommand = match.group(1)
                if subcommand not in names:
                    offenders.append(f"{path.name}: kev {subcommand}")
                    continue
                if subcommand in {"init", "corpus"}:
                    nested = re.search(rf"kev\s+{subcommand}\s+([A-Za-z][\w-]*)", line)
                    if nested is not None and nested.group(1) not in names:
                        offenders.append(f"{path.name}: kev {subcommand} {nested.group(1)}")
                for flag in FLAG_RE.findall(line):
                    if flag not in options:
                        offenders.append(f"{path.name}: {flag} (kev {subcommand})")
    assert offenders == [], f"Documented CLI surface is stale: {offenders}"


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
