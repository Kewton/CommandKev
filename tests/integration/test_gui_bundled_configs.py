"""`kev gui` resolves bundled config presets outside the repository (#30)."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from commandkev.cli import _build_gui_app, build_parser
from commandkev.gui import registry as reg

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]


def _args(tmp_path: Path, *extra: str):
    return build_parser().parse_args(
        [
            "gui",
            "--workspace",
            str(tmp_path / "ws"),
            "--presets-dir",
            str(tmp_path / "presets"),
            *extra,
        ]
    )


def _preset_names(app) -> set[str]:
    with TestClient(app, base_url="http://127.0.0.1:8081") as client:
        return {preset["name"] for preset in client.get("/ui/api/presets").json()}


def test_outside_repo_uses_bundled_configs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # no ./configs here
    app, info = _build_gui_app(_args(tmp_path))
    assert info["configs_dir"] is not None
    names = _preset_names(app)
    assert {"serve_default.yaml", "serve_qwen3_0.6b.yaml", "train_default.yaml"} <= names
    with TestClient(app, base_url="http://127.0.0.1:8081") as client:
        detail = client.get("/ui/api/presets/train_default.yaml").json()
    assert "training" in detail["yaml"]


def test_cwd_configs_take_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    local = tmp_path / "configs"
    local.mkdir()
    (local / "custom_train.yaml").write_text("training:\n  epochs: 1\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    app, _info = _build_gui_app(_args(tmp_path))
    assert _preset_names(app) == {"custom_train.yaml"}


def test_explicit_configs_dir_wins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "cwd.yaml").write_text("training: {}\n", encoding="utf-8")
    explicit = tmp_path / "explicit"
    explicit.mkdir()
    (explicit / "explicit.yaml").write_text("training: {}\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    app, _info = _build_gui_app(_args(tmp_path, "--configs-dir", str(explicit)))
    assert _preset_names(app) == {"explicit.yaml"}


def test_serve_preset_remains_cross_platform() -> None:
    from commandkev.config import load_serve_config

    cfg = load_serve_config(REPO_ROOT / "configs" / "serve_qwen3_0.6b.yaml")
    assert cfg.backend == "auto"


def test_empty_configs_dir_is_treated_as_none(tmp_path: Path) -> None:
    workspace = reg.Workspace.create(tmp_path / "ws", configs_dir="")
    assert workspace.configs_dir is None


def test_workspace_accepts_non_path_traversable(tmp_path: Path) -> None:
    archive = tmp_path / "presets.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("configs/train_custom.yaml", "training:\n  epochs: 2\n")
        zf.writestr("configs/serve_custom.yaml", "mode: active\n")

    workspace = reg.Workspace.create(tmp_path / "ws", configs_dir=zipfile.Path(archive, "configs/"))
    assert {preset["name"] for preset in reg.list_config_presets(workspace)} == {
        "train_custom.yaml",
        "serve_custom.yaml",
    }
    path = reg.resolve_config_preset(workspace, "train_custom.yaml")
    assert "epochs: 2" in path.read_text(encoding="utf-8")
    with pytest.raises(reg.NotFoundError):
        reg.resolve_config_preset(workspace, "missing.yaml")
