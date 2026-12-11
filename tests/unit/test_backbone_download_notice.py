"""First-run base model download notice (#31)."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

import commandkev.backends.backbone as backbone_mod
from commandkev.backends.backbone import (
    HuggingFaceBackbone,
    MlxNativeBackbone,
    _announce_download,
)

NOTICE = "初回のみベースモデル"


def test_announce_download_skips_cached_repo(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(backbone_mod, "is_hf_repo_cached", lambda repo: True)

    _announce_download("Qwen/Qwen3-0.6B-Base", None)

    assert capsys.readouterr().err == ""


def test_announce_download_skips_model_path(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(repo: str) -> bool:
        raise AssertionError("cache must not be inspected when model_path is given")

    monkeypatch.setattr(backbone_mod, "is_hf_repo_cached", fail)

    _announce_download("Qwen/Qwen3-0.6B-Base", "/tmp/local-model")

    assert capsys.readouterr().err == ""


def test_announce_download_prints_once_for_uncached_repo(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(backbone_mod, "is_hf_repo_cached", lambda repo: False)

    _announce_download("Qwen/Qwen3-0.6B-Base", None)

    err = capsys.readouterr().err
    assert err.count(NOTICE) == 1
    assert "Qwen/Qwen3-0.6B-Base" in err
    assert "数分かかる場合があります" in err


def _install_fake_transformers(monkeypatch: pytest.MonkeyPatch, events: list[str]) -> None:
    import transformers

    class FakeTokenizer:
        pad_token = "<pad>"
        eos_token = "</s>"
        pad_token_id = 0
        eos_token_id = 1

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            events.append("load")
            return cls()

    class FakeModel:
        def __init__(self) -> None:
            self.config = SimpleNamespace(hidden_size=1024)

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

        def eval(self):
            return self

        def parameters(self):
            return []

        def to(self, device):
            return self

    monkeypatch.setattr(transformers, "AutoTokenizer", FakeTokenizer)
    monkeypatch.setattr(transformers, "AutoModel", FakeModel)


def _install_fake_mlx(monkeypatch: pytest.MonkeyPatch, events: list[str]) -> None:
    mlx_mod = types.ModuleType("mlx")
    core = types.ModuleType("mlx.core")
    core.eval = lambda *args, **kwargs: None
    core.array = lambda *args, **kwargs: None
    mlx_mod.core = core
    mlx_lm = types.ModuleType("mlx_lm")

    class FakeTokenizer:
        pad_token_id = 0
        eos_token_id = 1

    class FakeModel:
        def __init__(self) -> None:
            self.args = SimpleNamespace(hidden_size=64)

        def eval(self):
            return self

        def parameters(self):
            return []

    def load(source: str):
        events.append("load")
        return FakeModel(), FakeTokenizer()

    mlx_lm.load = load

    monkeypatch.setitem(sys.modules, "mlx", mlx_mod)
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    monkeypatch.setitem(sys.modules, "mlx_lm", mlx_lm)


@pytest.mark.parametrize("cached", [False, True])
def test_huggingface_backbone_notice_depends_on_cache(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    cached: bool,
) -> None:
    events: list[str] = []
    _install_fake_transformers(monkeypatch, events)
    monkeypatch.setattr(backbone_mod, "is_hf_repo_cached", lambda repo: cached)

    HuggingFaceBackbone("Qwen/Qwen3-0.6B-Base")

    err = capsys.readouterr().err
    if cached:
        assert NOTICE not in err
    else:
        assert err.count(NOTICE) == 1


@pytest.mark.parametrize("cached", [False, True])
def test_mlx_native_backbone_notice_depends_on_cache(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    cached: bool,
) -> None:
    events: list[str] = []
    _install_fake_mlx(monkeypatch, events)
    monkeypatch.setattr(backbone_mod, "is_hf_repo_cached", lambda repo: cached)

    MlxNativeBackbone("Qwen/Qwen3-0.6B-Base")

    err = capsys.readouterr().err
    if cached:
        assert NOTICE not in err
    else:
        assert err.count(NOTICE) == 1


@pytest.mark.parametrize(
    ("backbone_cls", "installer"),
    [
        (HuggingFaceBackbone, _install_fake_transformers),
        (MlxNativeBackbone, _install_fake_mlx),
    ],
)
def test_backbone_with_model_path_never_announces(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    backbone_cls,
    installer,
) -> None:
    events: list[str] = []
    installer(monkeypatch, events)

    def fail(repo: str) -> bool:
        raise AssertionError("cache must not be inspected when model_path is given")

    monkeypatch.setattr(backbone_mod, "is_hf_repo_cached", fail)

    backbone_cls("Qwen/Qwen3-0.6B-Base", model_path="/tmp/local-model")

    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    ("backbone_cls", "installer"),
    [
        (HuggingFaceBackbone, _install_fake_transformers),
        (MlxNativeBackbone, _install_fake_mlx),
    ],
)
def test_download_notice_is_printed_before_the_model_load(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    backbone_cls,
    installer,
) -> None:
    events: list[str] = []
    installer(monkeypatch, events)
    monkeypatch.setattr(backbone_mod, "is_hf_repo_cached", lambda repo: False)
    original_announce = backbone_mod._announce_download

    def recording_announce(backbone_id: str, model_path: str | None) -> None:
        events.append("notice")
        original_announce(backbone_id, model_path)

    monkeypatch.setattr(backbone_mod, "_announce_download", recording_announce)

    backbone_cls("Qwen/Qwen3-0.6B-Base")

    assert events == ["notice", "load"]
    assert capsys.readouterr().err.count(NOTICE) == 1
