"""Tests for the `kev gui` subcommand (app construction, defaults, and safety warnings)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from commandkev.cli import _build_gui_app, build_parser
from commandkev.cli import main as cli_main
from commandkev.gui.registry import NotFoundError

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]


def _args(tmp_path: Path, *extra: str):
    return build_parser().parse_args(
        [
            "gui",
            "--workspace",
            str(tmp_path / "ws"),
            "--configs-dir",
            str(REPO_ROOT / "configs"),
            "--presets-dir",
            str(tmp_path / "presets"),
            *extra,
        ]
    )


def test_build_gui_app_defaults_and_urls(tmp_path: Path) -> None:
    app, info = _build_gui_app(_args(tmp_path, "--port", "9001", "--mode", "shadow"))
    assert info["gui_url"] == "http://127.0.0.1:9001/ui/"
    assert info["api_base_url"] == "http://127.0.0.1:9001/v1/kev"
    assert (tmp_path / "ws" / "datasets").is_dir() and (tmp_path / "ws" / "jobs").is_dir()
    assert set(info["allowed_hosts"]) == {"127.0.0.1", "localhost", "::1"}
    with TestClient(app, base_url="http://127.0.0.1:9001") as c:
        assert c.get("/ui/").status_code == 200
        serving = c.get("/ui/api/serving").json()
        assert serving["backend"] == "heuristic" and serving["mode"] == "shadow"
        assert {p["name"] for p in c.get("/ui/api/presets").json()} >= {"train_default.yaml"}
        # Loopback Host is accepted for mutations
        r = c.post("/ui/api/datasets/synthetic", json={"name": "bad name"})
        assert r.status_code == 400


def test_gui_discovers_pulled_presets_in_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without --presets-dir and ./artifacts/presets, `kev pull`'s cache dir is used."""
    monkeypatch.chdir(tmp_path)  # no ./artifacts/presets here
    monkeypatch.setenv("COMMANDKEV_CACHE_DIR", str(tmp_path / "cache"))
    args = build_parser().parse_args(["gui", "--workspace", str(tmp_path / "ws")])
    _app, info = _build_gui_app(args)
    assert info["presets_dir"] is None  # cache absent -> nothing to show

    (tmp_path / "cache" / "presets").mkdir(parents=True)
    _app, info = _build_gui_app(args)
    assert info["presets_dir"] == str((tmp_path / "cache" / "presets").resolve())

    explicit = tmp_path / "explicit"
    explicit.mkdir()
    args = build_parser().parse_args(
        ["gui", "--workspace", str(tmp_path / "ws"), "--presets-dir", str(explicit)]
    )
    _app, info = _build_gui_app(args)
    assert info["presets_dir"] == str(explicit.resolve())


def test_build_gui_app_rejects_unknown_model_before_binding(tmp_path: Path) -> None:
    with pytest.raises(NotFoundError):
        _build_gui_app(_args(tmp_path, "--model", "missing"))


def test_non_loopback_host_extends_allowed_hosts(tmp_path: Path) -> None:
    _app, info = _build_gui_app(_args(tmp_path, "--host", "0.0.0.0", "--allow-host", "kev.local"))
    assert "kev.local" in info["allowed_hosts"] and "0.0.0.0" not in info["allowed_hosts"]
    assert info["gui_url"] == "http://127.0.0.1:8081/ui/"
    _app, info = _build_gui_app(_args(tmp_path, "--host", "192.168.1.20"))
    assert "192.168.1.20" in info["allowed_hosts"]


def test_cmd_gui_runs_uvicorn_and_warns_on_public_bind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import uvicorn

    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        uvicorn, "run", lambda app, host, port: calls.append({"host": host, "port": port})
    )
    result = tmp_path / "result.json"
    rc = cli_main(
        [
            "gui",
            "--workspace",
            str(tmp_path / "ws"),
            "--host",
            "0.0.0.0",
            "--port",
            "9100",
            "--result-json",
            str(result),
        ]
    )
    assert rc == 0
    assert calls == [{"host": "0.0.0.0", "port": 9100}]
    err = capsys.readouterr().err
    assert "WARNING" in err and "CommandKev GUI: http://127.0.0.1:9100/ui/" in err
    assert result.is_file()
