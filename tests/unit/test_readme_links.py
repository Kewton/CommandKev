"""Keep README links usable on the PyPI project page (#55).

``pyproject.toml`` publishes ``README.md`` verbatim as ``long_description``
(``readme = "README.md"``), so PyPI resolves every link relative to the project
page. Repository-relative links (``docs/...``, ``examples/...``) and images
there break; they must be absolute GitHub URLs instead.

Extraction and judgement are separate so each rule can be tested on its own.
``extract_targets`` scans every destination after ``](`` and, independently,
every markdown image, so a badge such as ``[![icon](img)](url)`` yields both
``img`` and ``url``. It also reads reference-style definitions/usages and
``href`` / ``src`` attributes inside HTML tags. The ``find_*`` helpers decide
whether a target is repository-relative, an image that uses a GitHub blob-view
URL, or a repository URL whose path does not exist.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import NamedTuple
from urllib.parse import unquote

REPO_ROOT = Path(__file__).resolve().parents[2]
README = REPO_ROOT / "README.md"

BLOB_BASE = "https://github.com/Kewton/CommandKev/blob/main/"
TREE_BASE = "https://github.com/Kewton/CommandKev/tree/main/"
RAW_BASE = "https://raw.githubusercontent.com/Kewton/CommandKev/main/"
ABSOLUTE_PREFIXES = ("http://", "https://", "#", "mailto:")

# Any github.com/<owner>/<repo>/blob/ URL is a viewer page, not an image file.
GITHUB_BLOB_URL_RE = re.compile(
    r"^(?:https?://)?(?:www\.)?github\.com/[^/\s]+/[^/\s]+/blob/", re.IGNORECASE
)

# ``](target)`` scans (every inline link and image destination) and
# ``![alt](target)`` scans (markdown images) are independent, so nesting in a
# badge exposes both the inner image and the outer link.
INLINE_LINK_RE = re.compile(
    r"\]\(\s*<?(?P<target>[^)\s>]+)>?"
    r"(?:\s+(?:\"[^\"]*\"|'[^']*'|\([^)]*\)))?\s*\)"
)
INLINE_IMAGE_RE = re.compile(
    r"!\[[^\]\n]*\]\(\s*<?(?P<target>[^)\s>]+)>?"
    r"(?:\s+(?:\"[^\"]*\"|'[^']*'|\([^)]*\)))?\s*\)"
)

# Reference-style definitions and image usages (``![alt][id]``).
REFERENCE_DEF_RE = re.compile(
    r"^[ \t]{0,3}\[(?P<label>[^\]\n]+)\]:[ \t]*<?(?P<target>[^>\s]+)>?"
    r"(?:[ \t]+(?:\"[^\"]*\"|'[^']*'|\([^)]*\)))?[ \t]*$",
    re.MULTILINE,
)
REFERENCE_IMAGE_USE_RE = re.compile(r"!\[(?P<alt>[^\]\n]*)\]\[(?P<label>[^\]\n]*)\]")

HTML_TAG_RE = re.compile(r"<(?P<name>[a-zA-Z][a-zA-Z0-9:-]*)\b[^>]*>", re.DOTALL)
HTML_ATTR_RE = re.compile(
    r"(?<![\w-])(?P<name>href|src)\s*=\s*"
    r"(?:\"(?P<dquoted>[^\"]*)\"|'(?P<squoted>[^']*)'|(?P<unquoted>[^\s>]+))",
    re.IGNORECASE,
)


class Target(NamedTuple):
    target: str
    is_image: bool


def _attribute_value(match: re.Match[str]) -> str:
    for group in ("dquoted", "squoted", "unquoted"):
        value = match.group(group)
        if value is not None:
            return value
    return ""


def _normalize_label(label: str) -> str:
    return " ".join(label.split()).casefold()


def extract_targets(text: str) -> list[Target]:
    targets: list[Target] = []

    targets.extend(Target(match.group("target"), False) for match in INLINE_LINK_RE.finditer(text))
    targets.extend(Target(match.group("target"), True) for match in INLINE_IMAGE_RE.finditer(text))

    image_labels = {
        _normalize_label(match.group("label") or match.group("alt"))
        for match in REFERENCE_IMAGE_USE_RE.finditer(text)
    }
    for match in REFERENCE_DEF_RE.finditer(text):
        label = _normalize_label(match.group("label"))
        targets.append(Target(match.group("target"), label in image_labels))

    # href / src count only when they appear inside an HTML tag.
    for tag in HTML_TAG_RE.finditer(text):
        is_image = tag.group("name").lower() == "img"
        for attr in HTML_ATTR_RE.finditer(tag.group(0)):
            value = _attribute_value(attr)
            if value:
                targets.append(Target(value, is_image))

    return targets


def find_relative_targets(targets: list[Target]) -> list[str]:
    return [
        target.target
        for target in targets
        if target.target and not target.target.startswith(ABSOLUTE_PREFIXES)
    ]


def find_blob_images(targets: list[Target]) -> list[str]:
    return [
        target.target
        for target in targets
        if target.is_image and GITHUB_BLOB_URL_RE.match(target.target)
    ]


def find_repository_targets(targets: list[Target]) -> list[str]:
    bases = (BLOB_BASE, TREE_BASE, RAW_BASE)
    return [target.target for target in targets if target.target.startswith(bases)]


def _repository_path(target: str, base: str, root: Path) -> Path | None:
    relative = target[len(base) :].split("#", 1)[0].split("?", 1)[0]
    if not relative:
        return None
    candidate = (root / unquote(relative)).resolve()
    if not candidate.is_relative_to(root.resolve()):
        return None
    return candidate


def find_invalid_repository_targets(targets: list[Target], root: Path = REPO_ROOT) -> list[str]:
    invalid = []
    for target in targets:
        if target.target.startswith(RAW_BASE):
            path = _repository_path(target.target, RAW_BASE, root)
            if path is None or not path.is_file():
                invalid.append(target.target)
        elif target.target.startswith((BLOB_BASE, TREE_BASE)):
            base = BLOB_BASE if target.target.startswith(BLOB_BASE) else TREE_BASE
            path = _repository_path(target.target, base, root)
            if path is None or not path.exists():
                invalid.append(target.target)
    return invalid


def _readme_targets() -> list[Target]:
    return extract_targets(README.read_text(encoding="utf-8"))


def test_readme_has_no_repository_relative_links() -> None:
    targets = _readme_targets()
    assert targets, "README.md has no links to inspect"

    relative = find_relative_targets(targets)
    assert relative == [], (
        "README.md must not contain repository-relative links or images; "
        f"PyPI serves them as 404: {relative}"
    )


def test_readme_images_do_not_use_github_blob_urls() -> None:
    blob_images = find_blob_images(_readme_targets())
    assert blob_images == [], (
        "README.md images must use raw.githubusercontent.com, not a github.com blob URL; "
        f"PyPI does not render blob URLs: {blob_images}"
    )


def test_readme_repository_urls_point_to_existing_paths() -> None:
    targets = _readme_targets()
    checked = find_repository_targets(targets)
    assert checked, "README.md has no Kewton/CommandKev blob/main, tree/main or raw URLs"

    invalid = find_invalid_repository_targets(targets)
    assert invalid == [], f"README.md links to missing or escaping paths: {invalid}"


def test_readme_badges_are_inspected() -> None:
    values = [target.target for target in _readme_targets()]
    assert "https://img.shields.io/badge/License-Apache_2.0-blue.svg" in values
    assert "https://github.com/Kewton/CommandKev/blob/main/LICENSE" in values


def _mixed_markdown() -> str:
    return (
        '[titled](docs/one.md "A title")\n'
        "[paren title](docs/one-paren.md (paren))\n"
        "[definition]: docs/two.md\n"
        '<a href="docs/three.md">html link</a>\n'
        '<img src="docs/html-image.gif" alt="html image">\n'
        "![markdown image](docs/markdown-image.gif)\n"
        "![blob image](https://github.com/Kewton/CommandKev/blob/main/docs/blob.gif)\n"
        "[![relative badge](docs/badge-relative.png)](https://example.com/page)\n"
        "[![blob badge](https://github.com/Kewton/CommandKev/blob/main/docs/badge-blob.png)]"
        "(https://example.com/other)\n"
        "![ref image][ref-pic]\n"
        "[ref-pic]: https://github.com/other/repo/blob/main/docs/ref.png\n"
        'href="docs/outside.md" and src="docs/outside.gif"\n'
    )


def test_extract_targets_handles_every_link_style() -> None:
    values = [target.target for target in extract_targets(_mixed_markdown())]
    assert "docs/one.md" in values  # inline link with a quoted title
    assert "docs/one-paren.md" in values  # inline link with a parenthesised title
    assert "docs/two.md" in values  # reference-style definition
    assert "docs/three.md" in values  # HTML href
    assert "docs/html-image.gif" in values  # HTML img src
    assert "docs/markdown-image.gif" in values  # markdown image
    assert "docs/badge-relative.png" in values  # image nested in a badge
    assert "https://example.com/page" in values  # link wrapping that badge
    # href / src outside an HTML tag are not link targets.
    assert "docs/outside.md" not in values
    assert "docs/outside.gif" not in values


def test_extract_targets_marks_nested_and_reference_images() -> None:
    targets = extract_targets(_mixed_markdown())
    assert Target("docs/badge-relative.png", True) in targets
    assert (
        Target("https://github.com/Kewton/CommandKev/blob/main/docs/badge-blob.png", True)
        in targets
    )
    assert Target("https://github.com/other/repo/blob/main/docs/ref.png", True) in targets


def test_judgement_flags_relative_links_and_blob_images() -> None:
    targets = extract_targets(_mixed_markdown())

    assert set(find_relative_targets(targets)) == {
        "docs/one.md",
        "docs/one-paren.md",
        "docs/two.md",
        "docs/three.md",
        "docs/html-image.gif",
        "docs/markdown-image.gif",
        "docs/badge-relative.png",
    }
    assert set(find_blob_images(targets)) == {
        "https://github.com/Kewton/CommandKev/blob/main/docs/blob.gif",
        "https://github.com/Kewton/CommandKev/blob/main/docs/badge-blob.png",
        "https://github.com/other/repo/blob/main/docs/ref.png",
    }


def test_path_judgement_requires_files_for_raw_and_paths_for_blob(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "guide.md").write_text("ok", encoding="utf-8")
    (tmp_path / "docs" / "pic.gif").write_bytes(b"gif")

    targets = [
        Target(RAW_BASE + "docs/pic.gif", True),
        Target(RAW_BASE + "docs/missing.gif", True),
        Target(RAW_BASE + "docs", True),
        Target(BLOB_BASE + "docs/guide.md", False),
        Target(BLOB_BASE + "docs/guide.md#section", False),
        Target(BLOB_BASE + "docs/guide.md?raw=1", False),
        Target(TREE_BASE + "docs", False),
        Target(BLOB_BASE + "docs/missing.md", False),
        Target(BLOB_BASE + "../../outside.md", False),
    ]

    assert find_invalid_repository_targets(targets, root=tmp_path) == [
        RAW_BASE + "docs/missing.gif",
        RAW_BASE + "docs",
        BLOB_BASE + "docs/missing.md",
        BLOB_BASE + "../../outside.md",
    ]
