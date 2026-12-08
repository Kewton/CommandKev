"""The GUI tutorial (docs/tutorial/gui.{ja,en}.md) references existing, small assets only."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TUTORIAL = REPO_ROOT / "docs" / "tutorial"
IMAGE_RE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)\)")
LINK_RE = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s#]+)(?:#[^)]*)?\)")


@pytest.mark.parametrize("lang", ["ja", "en"])
def test_tutorial_images_and_links_resolve(lang: str) -> None:
    doc = TUTORIAL / f"gui.{lang}.md"
    text = doc.read_text(encoding="utf-8")
    images = IMAGE_RE.findall(text)
    assert len(images) >= 15
    for rel in images:
        path = (doc.parent / rel).resolve()
        assert path.is_file(), rel
        if path.suffix == ".png":
            # Screenshots are captured per UI language and kept small.
            assert f"/assets/{lang}/" in path.as_posix(), rel
            assert path.stat().st_size <= 200_000, rel
    for rel in LINK_RE.findall(text):
        if rel.startswith(("http://", "https://")):
            continue
        assert (doc.parent / rel).resolve().exists(), rel


def test_both_languages_have_the_same_screenshots() -> None:
    ja = sorted(p.name for p in (TUTORIAL / "assets" / "ja").glob("*.png"))
    en = sorted(p.name for p in (TUTORIAL / "assets" / "en").glob("*.png"))
    assert ja == en and len(ja) >= 15
    total = sum(p.stat().st_size for p in TUTORIAL.rglob("*") if p.is_file())
    assert total < 3_000_000
