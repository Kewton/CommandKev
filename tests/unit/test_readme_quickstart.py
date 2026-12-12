"""Guard the README quickstart and the paired GUI tutorial.

The README must read as one ordered path (install -> default model -> GUI ->
agent integration), every in-page link must resolve, every ``kev`` command in a
code block must exist in ``build_parser()``, and the Japanese / English GUI
tutorials must stay in step through chapter 2.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path

from commandkev.cli import build_parser

REPO_ROOT = Path(__file__).resolve().parents[2]
README = REPO_ROOT / "README.md"
GUI_EN = REPO_ROOT / "docs" / "tutorial" / "gui.en.md"
GUI_JA = REPO_ROOT / "docs" / "tutorial" / "gui.ja.md"

QUICKSTART_STEPS = (
    "1. Install",
    "2. Download the default model",
    "3. Try it in the local GUI",
    "4. Integrate it into your agent",
)

FENCE_RE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
INLINE_LINK_RE = re.compile(r"\]\(\s*<?([^)\s>]+)>?")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
KEV_INVOCATION_RE = re.compile(r"(?<![\w/.-])kev\s+([A-Za-z][\w-]*)(.*)")
COMMAND_SEPARATOR_RE = re.compile(r"&&|\|\||;|\|")
TRAILING_COMMENT_RE = re.compile(r"\s+#.*$")
PLACEHOLDER_RE = re.compile(r"<[^>\s]+>|\.\.\.")


def _code_blocks(text: str) -> list[str]:
    return FENCE_RE.findall(text)


def _headings(text: str) -> list[tuple[int, str]]:
    """Return ``(level, title)`` for headings outside fenced code blocks."""
    headings: list[tuple[int, str]] = []
    in_fence = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        match = HEADING_RE.match(line)
        if match is not None:
            headings.append((len(match.group(1)), match.group(2).strip()))
    return headings


def _github_slug(title: str) -> str:
    """Approximate GitHub's heading anchor: lowercase, drop punctuation, spaces -> '-'."""
    text = title.strip().lower()
    text = re.sub(r"[^\w\s-]", "", text)
    return text.replace(" ", "-")


def _section(text: str, prefix: str) -> str:
    """Return a level-2 section (heading line included) starting with ``prefix``."""
    lines = text.splitlines()
    start: int | None = None
    in_fence = False
    for index, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        match = HEADING_RE.match(line)
        if match is None:
            continue
        level = len(match.group(1))
        title = match.group(2).strip()
        if start is None:
            if level == 2 and title.startswith(prefix):
                start = index
            continue
        if level <= 2:
            return "\n".join(lines[start:index])
    assert start is not None, f"missing level-2 section starting with {prefix!r}"
    return "\n".join(lines[start:])


def _section_commands(text: str, prefix: str) -> list[str]:
    commands: list[str] = []
    for block in _code_blocks(_section(text, prefix)):
        joined = re.sub(r"\\\n\s*", " ", block)
        for line in joined.splitlines():
            statement = line.strip()
            if not statement or statement.startswith("#"):
                continue
            statement = TRAILING_COMMENT_RE.sub("", statement).strip()
            statement = re.sub(r"\s+", " ", statement)
            if statement:
                commands.append(statement)
    return commands


def test_readme_in_page_links_resolve() -> None:
    text = README.read_text(encoding="utf-8")
    anchors = {_github_slug(title) for _, title in _headings(text)}
    targets = [target for target in INLINE_LINK_RE.findall(text) if target.startswith("#")]
    assert targets, "README.md has no in-page links to inspect"

    missing = sorted({target[1:] for target in targets if target[1:] not in anchors})
    assert missing == [], f"README.md in-page links point to missing headings: {missing}"


def test_readme_quickstart_has_four_ordered_steps() -> None:
    text = README.read_text(encoding="utf-8")
    headings = _headings(text)

    quickstart = next(
        (
            index
            for index, (level, title) in enumerate(headings)
            if level == 2 and title == "Quickstart"
        ),
        None,
    )
    assert quickstart is not None, "README.md has no '## Quickstart' heading"

    step_indexes: list[int] = []
    for step in QUICKSTART_STEPS:
        index = next(
            (
                position
                for position, (level, title) in enumerate(headings)
                if level == 3 and title == step
            ),
            None,
        )
        assert index is not None, f"README.md is missing the quickstart step '### {step}'"
        step_indexes.append(index)

    assert step_indexes == sorted(step_indexes), "README.md quickstart steps are out of order"
    assert all(index > quickstart for index in step_indexes), "a step sits above '## Quickstart'"

    next_section = next(
        (
            position
            for position, (level, _) in enumerate(headings)
            if level == 2 and position > quickstart
        ),
        len(headings),
    )
    assert max(step_indexes) < next_section, "a quickstart step falls outside '## Quickstart'"


def test_readme_quickstart_keeps_local_certificate_and_port_notes() -> None:
    section = _section(README.read_text(encoding="utf-8"), "Quickstart").lower()
    assert "no authentication" in section
    assert "127.0.0.1" in section
    assert "certificate" in section
    assert "8081" in section


def test_readme_has_no_legacy_routes() -> None:
    text = README.read_text(encoding="utf-8")
    for legacy in ("Pick your route", "Route A", "Route B", "Route C"):
        assert legacy not in text, f"README.md still contains the legacy route {legacy!r}"


def test_readme_kev_commands_exist_in_the_cli() -> None:
    parser = build_parser()
    checked = 0
    for block in _code_blocks(README.read_text(encoding="utf-8")):
        joined = re.sub(r"\\\n\s*", " ", block)
        for line in joined.splitlines():
            statement = line.strip()
            if not statement or statement.startswith("#"):
                continue
            for segment in COMMAND_SEPARATOR_RE.split(statement):
                segment = TRAILING_COMMENT_RE.sub("", segment).strip()
                match = KEV_INVOCATION_RE.search(segment)
                if match is None:
                    continue
                try:
                    tokens = [match.group(1), *shlex.split(match.group(2))]
                except ValueError:
                    tokens = [match.group(1), *match.group(2).split()]
                if any(PLACEHOLDER_RE.search(token) for token in tokens):
                    continue
                checked += 1
                try:
                    parser.parse_args(tokens)
                except SystemExit as exc:  # argparse reports an unknown command / flag
                    raise AssertionError(
                        f"README.md documents an invalid kev command: {' '.join(tokens)}"
                    ) from exc
    assert checked > 0, "README.md has no kev commands in code blocks to check"


def test_readme_import_weights_button_matches_the_gui() -> None:
    text = README.read_text(encoding="utf-8")
    assert "**+ Import weights (Colab etc.)**" in text
    assert "**+ Import weights**" not in text


def test_gui_tutorial_uses_the_installed_cli_after_chapter_two() -> None:
    for path in (GUI_EN, GUI_JA):
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        start = next(index for index, line in enumerate(lines) if line.startswith("## 3."))
        later = "\n".join(lines[start:])
        assert "uv run kev" not in later, f"{path.name} still prefixes a later command with uv run"
        assert "uv run kev" in _section(text, "2."), f"{path.name} lost the checkout note"


def test_gui_tutorial_headings_match() -> None:
    en = _headings(GUI_EN.read_text(encoding="utf-8"))
    ja = _headings(GUI_JA.read_text(encoding="utf-8"))
    assert len(en) == len(ja), (
        f"docs/tutorial/gui.{{en,ja}}.md heading counts differ: en={len(en)} ja={len(ja)}"
    )
    assert [level for level, _ in en] == [level for level, _ in ja]


def test_gui_tutorial_chapter_two_commands_match() -> None:
    en = _section_commands(GUI_EN.read_text(encoding="utf-8"), "2.")
    ja = _section_commands(GUI_JA.read_text(encoding="utf-8"), "2.")
    assert en, "docs/tutorial/gui.en.md chapter 2 has no commands"
    assert en == ja, f"docs/tutorial/gui.{{en,ja}}.md chapter 2 commands differ:\nen={en}\nja={ja}"
