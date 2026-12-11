"""Unit tests for the two-stage `kev serve` startup banner (Issue #41)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import commandkev.cli as cli_mod
import commandkev.presets as presets_mod
from commandkev.cli import build_parser
from commandkev.cli import main as cli_main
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
    assert "Loading backend" not in err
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
    import uvicorn

    seen: dict[str, str] = {}

    def _fake_build(cfg):
        seen["at_build"] = capsys.readouterr().err
        return _fake_backend("torch")

    def _fake_run(app, host, port):
        seen["at_run"] = capsys.readouterr().err
        seen["bind"] = f"{host}:{port}"

    monkeypatch.setattr(cli_mod, "_build_serving_backend", _fake_build)
    monkeypatch.setattr(uvicorn, "run", _fake_run)

    cli_mod._cmd_serve(
        _serve_args("--weights", "/tmp/model.safetensors", "--mode", "shadow", "--port", "9099")
    )

    # Stage 1 is already on stderr when the backend starts loading, stage 2 is not.
    loading = "Loading backend / backbone (`dummy-hash-64`) ..."
    assert loading in seen["at_build"]
    assert "Backend:" not in seen["at_build"]
    # Stage 2 is already on stderr by the time uvicorn binds the port.
    assert "Backend:  torch" in seen["at_run"]
    assert "Mode:     shadow" in seen["at_run"]
    assert "Backbone: dummy-hash-64" in seen["at_run"]
    assert "http://127.0.0.1:9099/v1/kev" in seen["at_run"]
    assert "モデル未ロード" not in seen["at_run"]
    assert seen["bind"] == "127.0.0.1:9099"

    remaining = capsys.readouterr()
    assert remaining.out == ""
    assert remaining.err == ""


def test_backend_without_weights_prints_loading_banner(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import uvicorn

    seen: dict[str, str] = {}

    def _fake_build(cfg):
        seen["at_build"] = capsys.readouterr().err
        return _fake_backend("torch")

    monkeypatch.setattr(cli_mod, "_build_serving_backend", _fake_build)
    monkeypatch.setattr(uvicorn, "run", lambda app, host, port: None)

    cli_mod._cmd_serve(_serve_args("--backend", "torch"))

    assert "Loading backend / backbone (`dummy-hash-64`) ..." in seen["at_build"]
    assert "Backend:" not in seen["at_build"]
    remaining = capsys.readouterr()
    assert "Backend:  torch" in remaining.err


def test_preset_banner_precedes_backend_build_and_bind(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import uvicorn

    seen: dict[str, str] = {}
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

    def _fake_build_backend(cfg):
        seen["at_build"] = capsys.readouterr().err
        return _fake_backend("mlx")

    def _fake_run(app, host, port):
        seen["at_run"] = capsys.readouterr().err
        seen["bind"] = f"{host}:{port}"

    monkeypatch.setattr(presets_mod, "build_serve_config_for_preset", _build)
    monkeypatch.setattr(cli_mod, "_build_serving_backend", _fake_build_backend)
    monkeypatch.setattr(uvicorn, "run", _fake_run)

    cli_mod._cmd_serve(_serve_args("--preset", "qwen3-0.6b"))

    loading = "Loading backend / backbone (`Qwen/Qwen3-0.6B-Base`) ..."
    assert loading in seen["at_build"]
    assert "Backend:" not in seen["at_build"]
    assert "Backend:  mlx" in seen["at_run"]
    assert "Preset:   qwen3-0.6b" in seen["at_run"]
    assert "Backbone: Qwen/Qwen3-0.6B-Base" in seen["at_run"]
    assert seen["bind"] == "127.0.0.1:8081"

    remaining = capsys.readouterr()
    assert remaining.out == ""
    assert remaining.err == ""


def test_cli_main_serve_json_and_result_json_are_intact(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda app, host, port: None)
    monkeypatch.setattr(cli_mod, "_build_serving_backend", lambda cfg: _fake_backend("heuristic"))
    result_path = tmp_path / "serve.json"

    rc = cli_main(["serve", "--json", "--result-json", str(result_path), "--port", "9123"])

    expected = {"command": "serve", "host": "127.0.0.1", "port": 9123, "preset": None}
    captured = capsys.readouterr()
    assert rc == 0
    assert json.loads(captured.out) == expected
    assert json.loads(result_path.read_text(encoding="utf-8")) == expected
    assert "Backend:  heuristic" in captured.err
