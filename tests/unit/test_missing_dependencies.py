"""Guided errors for missing optional dependencies (#30)."""

from __future__ import annotations

import builtins
import importlib
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

import commandkev.backends.backbone as backbone_mod
import commandkev.cli as cli_mod
import commandkev.presets as presets_mod
from commandkev.backends.backbone import HuggingFaceBackbone, build_backbone
from commandkev.cli import _build_serving_backend
from commandkev.config import BackboneConfig, ServeConfig, TrainConfig
from commandkev.deps import (
    MissingDependencyError,
    convert_import_error,
    require_dependency,
)
from commandkev.train.trainer import build_trainable_backend


@contextmanager
def _block_import(monkeypatch: pytest.MonkeyPatch, *names: str) -> Iterator[None]:
    """Make ``import <name>`` raise ``ModuleNotFoundError`` for the given packages."""

    real_import = builtins.__import__

    def guarded(name, globals=None, locals=None, fromlist=(), level=0):
        if name in names or any(name.startswith(f"{blocked}.") for blocked in names):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded)
    yield


def _install_fake_transformers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fake only the HuggingFace loaders so the real backbone class is exercised."""
    import transformers

    class FakeTokenizer:
        pad_token = "<pad>"
        eos_token = "</s>"
        pad_token_id = 0
        eos_token_id = 1

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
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


def test_missing_dependency_is_runtime_error_with_install_hint() -> None:
    exc = MissingDependencyError("uvicorn", purpose="'kev serve'", extra="server")
    assert isinstance(exc, RuntimeError)
    message = str(exc)
    assert "uvicorn" in message
    assert "'kev serve'" in message
    assert 'pip install "commandkev[' in message


def test_convert_import_error_ignores_unrelated_modules() -> None:
    exc = ModuleNotFoundError("No module named 'sklearn'", name="sklearn")
    assert convert_import_error(exc, purpose="an unrelated backend") is None


def test_convert_import_error_ignores_plain_import_error() -> None:
    # A version mismatch raises ImportError (not ModuleNotFoundError) even though it
    # carries the optional package name; it must not be reported as a missing extra.
    exc = ImportError("cannot import name 'AutoModel' from 'transformers'", name="transformers")
    assert not isinstance(exc, ModuleNotFoundError)
    assert convert_import_error(exc, purpose="the HuggingFace backbone") is None


def test_convert_import_error_ignores_nameless_error() -> None:
    exc = ModuleNotFoundError("No module named something")
    assert exc.name is None
    assert convert_import_error(exc, purpose="an unknown backend") is None


def test_require_dependency_reraises_unrelated_module(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import_module = importlib.import_module

    def guarded(name: str, package: str | None = None):
        if name == "sklearn":
            raise ModuleNotFoundError("No module named 'sklearn'", name="sklearn")
        return real_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", guarded)
    with pytest.raises(ModuleNotFoundError) as info:
        require_dependency("sklearn", purpose="an unrelated backend")
    assert info.value.name == "sklearn"


def test_huggingface_backbone_reports_missing_transformers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _block_import(monkeypatch, "transformers"), pytest.raises(MissingDependencyError) as info:
        HuggingFaceBackbone("Qwen/Qwen3-0.6B-Base")
    message = str(info.value)
    assert "transformers" in message
    assert "commandkev[torch,server]" in message


def test_huggingface_backbone_reports_missing_torch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _block_import(monkeypatch, "torch"), pytest.raises(MissingDependencyError) as info:
        HuggingFaceBackbone("Qwen/Qwen3-0.6B-Base")
    assert "torch" in str(info.value)
    assert "commandkev[torch,server]" in str(info.value)


def test_explicit_mlx_backbone_does_not_fall_back_to_torch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _block_import(monkeypatch, "mlx_lm"), pytest.raises(MissingDependencyError) as info:
        build_backbone(
            BackboneConfig(kind="auto", backbone_id="Qwen/Qwen3-0.6B-Base"),
            preferred_backend="mlx",
        )
    message = str(info.value)
    assert "mlx" in message.lower()
    assert "torch" not in message
    assert "commandkev[mlx,server]" in message


def test_auto_backend_falls_back_to_huggingface(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_transformers(monkeypatch)
    monkeypatch.setattr(backbone_mod, "_mlx_lm_available", lambda: False)
    with _block_import(monkeypatch, "datasets"):
        backbone = build_backbone(BackboneConfig(kind="auto"), preferred_backend="auto")
    assert isinstance(backbone, HuggingFaceBackbone)


def test_auto_backend_with_torch_preference_returns_real_huggingface(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_transformers(monkeypatch)
    with _block_import(monkeypatch, "datasets"):
        backbone = build_backbone(
            BackboneConfig(kind="auto", backbone_id="Qwen/Qwen3-0.6B-Base"),
            preferred_backend="torch",
        )
    assert isinstance(backbone, HuggingFaceBackbone)
    assert backbone.hidden_size == 1024


def test_require_dependency_reports_missing_module(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "uvicorn", None)
    with pytest.raises(MissingDependencyError) as info:
        require_dependency("uvicorn", purpose="'kev serve'", extra="server")
    assert "uvicorn" in str(info.value)


def test_cli_main_reports_missing_dependency_without_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def boom(args) -> None:
        raise MissingDependencyError("uvicorn", purpose="'kev serve'", extra="server")

    monkeypatch.setattr(cli_mod, "_cmd_serve", boom)
    assert cli_mod.main(["serve"]) == 1
    captured = capsys.readouterr()
    assert "uvicorn" in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""


def test_serve_checks_server_extras_before_preset_download(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail_ensure_preset(*args, **kwargs):
        raise AssertionError("ensure_preset must not run before dependency checks")

    monkeypatch.setattr(presets_mod, "ensure_preset", fail_ensure_preset)
    monkeypatch.setitem(sys.modules, "uvicorn", None)
    assert cli_mod.main(["serve", "--preset", "qwen3-0.6b"]) == 1
    message = capsys.readouterr().err
    assert "uvicorn" in message
    assert "commandkev[" in message


def test_gui_reports_missing_uvicorn(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path
) -> None:
    monkeypatch.setitem(sys.modules, "uvicorn", None)
    assert cli_mod.main(["gui", "--workspace", str(tmp_path / "ws")]) == 1
    message = capsys.readouterr().err
    assert "uvicorn" in message
    assert "'kev gui'" in message


def test_gui_reports_missing_fastapi(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path
) -> None:
    monkeypatch.setitem(sys.modules, "fastapi", None)
    assert cli_mod.main(["gui", "--workspace", str(tmp_path / "ws")]) == 1
    message = capsys.readouterr().err
    assert "fastapi" in message
    assert "'kev gui'" in message


def test_trainable_backend_reports_missing_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "commandkev.backends.torch_backend", raising=False)
    with _block_import(monkeypatch, "torch"), pytest.raises(MissingDependencyError) as info:
        build_trainable_backend(TrainConfig(), backend_name="torch")
    assert "torch" in str(info.value)
    assert "commandkev[torch,server]" in str(info.value)


def test_serve_backend_reports_missing_mlx_not_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "commandkev.backends.mlx_backend", raising=False)
    with _block_import(monkeypatch, "mlx"), pytest.raises(MissingDependencyError) as info:
        _build_serving_backend(ServeConfig(backend="mlx"))
    message = str(info.value)
    assert "mlx" in message.lower()
    assert "torch" not in message


def test_other_errors_still_propagate(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(args) -> None:
        raise ValueError("bad input")

    monkeypatch.setattr(cli_mod, "_cmd_pull", boom)
    with pytest.raises(ValueError):
        cli_mod.main(["pull"])


def test_argparse_errors_keep_exit_code_two() -> None:
    with pytest.raises(SystemExit) as info:
        cli_mod.main(["pull", "--does-not-exist"])
    assert info.value.code == 2
