"""Unit tests for the two-stage `kev serve` startup banner (Issue #41)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import commandkev.cli as cli_mod
import commandkev.presets as presets_mod
from commandkev.cli import build_parser
from commandkev.config import BackboneConfig, ServeConfig


def _serve_args(*extra: str):
    return build_parser().parse_args(["serve", *extra])


def _fake_backend(name: str) -> SimpleNamespace:
    return SimpleNamespace(backend_name=name)


def _patch_uvicorn(monkeypatch: pytest.MonkeyPatch, calls: list[tuple[str, int]]) -> None:
    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda app, host, port: calls.append((host, int(port))))


def test_heuristic_banner_reports_state_and_preset_hint(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[tuple[str, int]] = []
    _patch_uvicorn(monkeypatch, calls)
    monkeypatch.setattr(cli_mod, "_build_serving_backend", lambda cfg: _fake_backend("heuristic"))

    summary = cli_mod._cmd_serve(_serve_args())

    captured = capsys.readouterr()
    assert summary == {"command": "serve", "host": "127.0.0.1", "port": 8081, "preset": None}
    assert captured.out == ""
    err = captured.err
    assert "Backend:  heuristic" in err
    assert "Mode:     active" in err
    assert "Preset:   none" in err
    assert "Backbone: none" in err
    assert "API:      http://127.0.0.1:8081/v1/kev" in err
    assert "Docs:     http://127.0.0.1:8081/docs" in err
    assert "モデル未ロードのヒューリスティックモードです" in err
    assert "kev serve --preset qwen3-0.6b" in err
    assert calls == [("127.0.0.1", 8081)]


def test_weights_banner_is_two_stage_and_reports_shadow_mode(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[tuple[str, int]] = []
    _patch_uvicorn(monkeypatch, calls)
    monkeypatch.setattr(cli_mod, "_build_serving_backend", lambda cfg: _fake_backend("torch"))

    cli_mod._cmd_serve(
        _serve_args("--weights", "/tmp/model.safetensors", "--mode", "shadow", "--port", "9099")
    )

    captured = capsys.readouterr()
    assert captured.out == ""
    err = captured.err
    loading = "Loading backend / backbone (`dummy-hash-64`) ..."
    assert loading in err
    assert err.index(loading) < err.index("Backend:  torch")
    assert "Backend:  torch" in err
    assert "Mode:     shadow" in err
    assert "Backbone: dummy-hash-64" in err
    assert "http://127.0.0.1:9099/v1/kev" in err
    assert "モデル未ロード" not in err
    assert calls == [("127.0.0.1", 9099)]


def test_preset_banner_reports_preset_and_backbone(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[tuple[str, int]] = []
    _patch_uvicorn(monkeypatch, calls)
    resolved = SimpleNamespace(
        spec=SimpleNamespace(name="qwen3-0.6b", backbone_id="Qwen/Qwen3-0.6B-Base")
    )
    monkeypatch.setattr(presets_mod, "ensure_preset", lambda *args, **kwargs: resolved)

    def _build(resolved, base_cfg=None, **kwargs):
        return ServeConfig(
            backend="auto",
            mode="active",
            weights_path="/tmp/model.safetensors",
            backbone=BackboneConfig(backbone_id="Qwen/Qwen3-0.6B-Base"),
        )

    monkeypatch.setattr(presets_mod, "build_serve_config_for_preset", _build)
    monkeypatch.setattr(cli_mod, "_build_serving_backend", lambda cfg: _fake_backend("mlx"))

    cli_mod._cmd_serve(_serve_args("--preset", "qwen3-0.6b"))

    captured = capsys.readouterr()
    assert captured.out == ""
    err = captured.err
    assert "Loading backend / backbone (`Qwen/Qwen3-0.6B-Base`) ..." in err
    assert "Backend:  mlx" in err
    assert "Preset:   qwen3-0.6b" in err
    assert "Backbone: Qwen/Qwen3-0.6B-Base" in err
    assert calls == [("127.0.0.1", 8081)]
