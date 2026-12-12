"""Keep README links usable on the PyPI project page (#55).

``pyproject.toml`` publishes ``README.md`` verbatim as ``long_description``
(``readme = "README.md"``), so PyPI resolves every link relative to the project
page. Repository-relative links (``docs/...``, ``examples/...``) and images
there break; they must be absolute GitHub URLs instead, and those URLs must
point at a path that actually exists in the repository.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
README = REPO_ROOT / "README.md"

BLOB_BASE = "https://github.com/Kewton/CommandKev/blob/main/"
RAW_BASE = "https://raw.githubusercontent.com/Kewton/CommandKev/main/"
ABSOLUTE_PREFIXES = ("http://", "https://", "#", "mailto:")

# Match every markdown link/image target, including links nested in badges.
LINK_TARGET_RE = re.compile(r"\]\(\s*<?([^)\s>]+)>?\s*\)")


def _readme_targets() -> list[str]:
    return LINK_TARGET_RE.findall(README.read_text(encoding="utf-8"))


def test_readme_has_no_repository_relative_links() -> None:
    targets = _readme_targets()
    assert targets, "README.md has no links to inspect"

    relative = [target for target in targets if not target.startswith(ABSOLUTE_PREFIXES)]
    assert relative == [], (
        "README.md must not contain repository-relative links or images; "
        f"PyPI serves them as 404: {relative}"
    )


def test_readme_repository_urls_point_to_existing_paths() -> None:
    checked = 0
    missing = []
    for target in _readme_targets():
        for base in (BLOB_BASE, RAW_BASE):
            if not target.startswith(base):
                continue
            path = target[len(base) :].split("#", 1)[0]
            checked += 1
            if not path or not (REPO_ROOT / path).exists():
                missing.append(target)
            break

    assert checked > 0, "README.md has no Kewton/CommandKev blob/main or raw URLs"
    assert missing == [], f"README.md links to paths that do not exist: {missing}"
