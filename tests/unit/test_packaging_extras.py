"""The optional extras declare every package their code paths need (#30)."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"
_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(.*)$")


def _extra(name: str) -> dict[str, str]:
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for req in data["project"]["optional-dependencies"][name]:
        match = _NAME.match(req)
        assert match, req
        out[match.group(1).lower()] = match.group(2).strip()
    return out


def test_torch_extra_includes_transformers() -> None:
    # HuggingFaceBackbone needs both torch and transformers, so the torch extra
    # alone (without train) must be enough to run it.
    torch = _extra("torch")
    assert "torch" in torch
    assert torch.get("transformers") == ">=4.44"


def test_train_extra_keeps_transformers() -> None:
    # docs/colab_training.md installs only the train extra on top of Colab's
    # own PyTorch, so train must keep transformers.
    train = _extra("train")
    assert "transformers" in train
    assert "datasets" in train
