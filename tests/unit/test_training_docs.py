"""Keep the training docs and their JA/EN pairs consistent (Issue #62).

The sources of truth are the files themselves: the pair must exist, link each
other, and share a heading skeleton; the README must point 3 environments x
GUI / CLI at absolute URLs that resolve in this checkout; and the "use trained
weights" commands must not point at the official-preset / heuristic serve YAMLs.
The commands themselves are validated by ``test_docs_consistency.py``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = REPO_ROOT / "docs"
README = REPO_ROOT / "README.md"
COLAB_INDEX = DOCS_DIR / "colab_training.md"
COLAB_URL = (
    "https://colab.research.google.com/github/Kewton/CommandKev/blob/main/"
    "notebooks/colab_quickstart.ipynb"
)
BLOB_BASE = "https://github.com/Kewton/CommandKev/blob/main/"

TRAINING = {lang: DOCS_DIR / f"training.{lang}.md" for lang in ("ja", "en")}
COLAB = {lang: DOCS_DIR / f"colab_training.{lang}.md" for lang in ("ja", "en")}

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
FENCE_RE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
LINK_RE = re.compile(r"\]\(\s*<?([^)\s>]+)>?")
WEIGHT_COMMAND_RE = re.compile(r"^\s*kev\s+(?:serve|up)\b.*$")

PROHIBITED_SERVE_CONFIGS = ("serve_default.yaml", "serve_qwen3_0.6b.yaml")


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


def _code_blocks(text: str) -> list[str]:
    return FENCE_RE.findall(text)


def _section(text: str, prefix: str) -> str:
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


def _repository_targets(text: str) -> list[str]:
    return [target for target in LINK_RE.findall(text) if target.startswith(BLOB_BASE)]


@pytest.mark.parametrize("lang", ["ja", "en"])
def test_training_doc_pair_exists(lang: str) -> None:
    assert TRAINING[lang].is_file(), TRAINING[lang]


@pytest.mark.parametrize("lang", ["ja", "en"])
def test_colab_doc_pair_exists(lang: str) -> None:
    assert COLAB[lang].is_file(), COLAB[lang]


def test_training_pair_links_each_other() -> None:
    ja = TRAINING["ja"].read_text(encoding="utf-8")
    en = TRAINING["en"].read_text(encoding="utf-8")
    assert "training.en.md" in ja
    assert "training.ja.md" in en


def test_colab_pair_links_each_other() -> None:
    ja = COLAB["ja"].read_text(encoding="utf-8")
    en = COLAB["en"].read_text(encoding="utf-8")
    assert "colab_training.en.md" in ja
    assert "colab_training.ja.md" in en


def test_colab_index_links_both_languages() -> None:
    text = COLAB_INDEX.read_text(encoding="utf-8")
    assert "colab_training.ja.md" in text
    assert "colab_training.en.md" in text
    assert COLAB_URL in text


@pytest.mark.parametrize("pair", [TRAINING, COLAB], ids=["training", "colab"])
def test_pair_heading_skeletons_match(pair: dict[str, Path]) -> None:
    ja = _headings(pair["ja"].read_text(encoding="utf-8"))
    en = _headings(pair["en"].read_text(encoding="utf-8"))
    assert len(ja) == len(en), f"{pair['ja'].name} / {pair['en'].name} heading counts differ"
    assert [level for level, _ in ja] == [level for level, _ in en]


def test_readme_training_section_covers_three_environments_and_both_operations() -> None:
    section = _section(README.read_text(encoding="utf-8"), "Training & Advanced CLI")

    assert "| Environment | GUI | CLI |" in section
    for environment in ("Mac (Apple Silicon, MLX)", "NVIDIA GPU", "Google Colab"):
        assert environment in section, environment
    assert "--synthetic" in section
    assert "commandkev[train]" in section
    assert "<version>" in section
    assert "Google Drive" in section
    assert "Import weights" in section

    expected = {
        BLOB_BASE + "docs/training.ja.md",
        BLOB_BASE + "docs/training.en.md",
        BLOB_BASE + "docs/colab_training.md",
        BLOB_BASE + "docs/colab_training.ja.md",
        BLOB_BASE + "docs/colab_training.en.md",
    }
    targets = set(_repository_targets(section))
    assert expected <= targets
    for target in expected:
        relative = target[len(BLOB_BASE) :]
        assert (REPO_ROOT / relative).is_file(), target


def test_training_docs_use_a_generated_serve_config_for_trained_weights() -> None:
    for path in TRAINING.values():
        text = path.read_text(encoding="utf-8")
        assert "serve_config.yaml" in text
        commands = [
            line.strip()
            for block in _code_blocks(text)
            for line in block.splitlines()
            if WEIGHT_COMMAND_RE.match(line)
        ]
        assert commands, f"{path.name} documents no kev serve / kev up command"
        for line in commands:
            for prohibited in PROHIBITED_SERVE_CONFIGS:
                assert prohibited not in line, f"{path.name}: {line}"
            assert "serve_config.yaml" in line, f"{path.name}: {line}"


@pytest.mark.parametrize("pair", [TRAINING, COLAB], ids=["training", "colab"])
def test_every_scenario_documents_synthetic_data(pair: dict[str, Path]) -> None:
    for path in pair.values():
        text = path.read_text(encoding="utf-8")
        assert "kev extract --synthetic" in text, path.name
