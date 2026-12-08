"""Integration tests for GUI serving-model switching (`POST /ui/api/serving`)."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from commandkev.cli import main as cli_main
from commandkev.config import ServeConfig
from commandkev.gui.app import create_gui_app
from commandkev.gui.registry import Workspace
from commandkev.gui.serving import serve_config_for_model

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Train one tiny dummy-backbone model once for the whole module."""
    root = tmp_path_factory.mktemp("trained")
    data = root / "data"
    out = root / "model"
    cfg = str(REPO_ROOT / "configs" / "train_default.yaml")
    assert cli_main(["extract", "--synthetic", "12", "--out-dir", str(data)]) == 0
    assert (
        cli_main(
            [
                "train",
                "--config",
                cfg,
                "--data-dir",
                str(data),
                "--out-dir",
                str(out),
                "--backend",
                "torch",
                "--epochs",
                "2",
            ]
        )
        == 0
    )
    shutil.copy(cfg, out / "config.yaml")
    shutil.copytree(data, root / "dataset")
    return root


@pytest.fixture
def workspace(tmp_path: Path, trained: Path) -> Workspace:
    ws = Workspace.create(
        tmp_path / "ws", configs_dir=REPO_ROOT / "configs", presets_dir=tmp_path / "presets"
    )
    model_dir = ws.models_dir / "m1"
    shutil.copytree(trained / "model", model_dir)
    (model_dir / "manifest.json").write_text('{"status": "ready"}', encoding="utf-8")
    shutil.copytree(trained / "dataset", ws.datasets_dir / "syn")
    # A read-only preset that ships weights + head_meta only (no config.yaml)
    preset = tmp_path / "presets" / "pack" / "tiny"
    preset.mkdir(parents=True)
    for name in ("model.safetensors", "model.head_meta.json"):
        shutil.copy(model_dir / name, preset / name)
    return ws


@pytest.fixture
def client(workspace: Workspace):
    with TestClient(create_gui_app(workspace, allowed_hosts={"testserver"})) as c:
        yield c


def _wait_switch(client: TestClient, timeout: float = 120.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        s = client.get("/ui/api/serving").json()
        if not s["switching"]:
            return s
        time.sleep(0.1)
    raise TimeoutError("switch did not finish")


def _wait_job(client: TestClient, job_id: str, timeout: float = 240.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        info = client.get(f"/ui/api/jobs/{job_id}").json()
        if info["state"] in ("succeeded", "failed", "cancelled"):
            return info
        time.sleep(0.2)
    raise TimeoutError(job_id)


def test_serve_config_from_preset_head_meta(workspace: Workspace) -> None:
    cfg = serve_config_for_model(workspace, "preset:pack/tiny", ServeConfig(), backend="torch")
    assert cfg.backbone.kind == "dummy" and cfg.backbone.backbone_id == "dummy-hash-64"
    assert cfg.weights_path and cfg.weights_path.endswith("model.safetensors")
    assert cfg.adapter.hidden_size == 64


def test_switch_to_model_serves_and_resets_sessions(client: TestClient) -> None:
    sess = client.post("/v1/kev/sessions/s1/events", json={"event_type": "intent", "text": "fix"})
    assert sess.status_code == 200
    assert client.get("/v1/kev/health").json()["active_sessions"] == 1

    r = client.post("/ui/api/serving", json={"model_id": "m1", "backend": "torch"})
    assert r.status_code == 202, r.text
    s = _wait_switch(client)
    assert s["switch"]["status"] == "idle", s["switch"]
    assert s["model_id"] == "m1" and s["backend"] == "torch"
    health = client.get("/v1/kev/health").json()
    assert health["backbone_id"] == "dummy-hash-64" and health["active_sessions"] == 0
    assert health["switching"] is False

    res = client.post(
        "/v1/kev/score_spans",
        json={
            "intent": "Fix ZeroDivisionError",
            "raw_text": "tests/test_a.py::test_ok PASSED\nTraceback (most recent call last):\n"
            '  File "src/calc.py", line 3\nZeroDivisionError: division by zero\nFAILED x',
            "source_type": "test_log",
            "token_budget": 200,
        },
    ).json()
    assert res["backend_used"] == "torch" and res["fallback_used"] is False
    assert any(sp["protected"] for sp in res["spans"])

    guard = client.post(
        "/v1/kev/guard",
        json={"proposed_action": "edit README.md", "allowed_scope": ["src/calc.py"]},
    ).json()
    assert guard["backend_used"] == "torch"

    models = {m["id"]: m for m in client.get("/ui/api/models").json()}
    assert models["m1"]["serving"] is True
    assert client.delete("/ui/api/models/m1").status_code == 409

    # Back to heuristic
    assert client.post("/ui/api/serving", json={"model_id": None}).status_code == 202
    s = _wait_switch(client)
    assert s["model_id"] is None and s["backend"] == "heuristic"


def test_switch_to_preset_and_validation_errors(client: TestClient) -> None:
    assert client.post("/ui/api/serving", json={"model_id": "nope"}).status_code == 404
    assert client.post("/ui/api/serving", json={"model_id": "../x"}).status_code == 400
    r = client.post("/ui/api/serving", json={"model_id": "preset:pack/tiny", "backend": "torch"})
    assert r.status_code == 202
    s = _wait_switch(client)
    assert s["model_id"] == "preset:pack/tiny" and s["switch"]["status"] == "idle"


def test_failed_switch_reports_error_and_falls_back(
    client: TestClient, workspace: Workspace
) -> None:
    broken = workspace.models_dir / "broken"
    shutil.copytree(workspace.models_dir / "m1", broken)
    (broken / "model.safetensors").write_bytes(b"corrupted")
    r = client.post("/ui/api/serving", json={"model_id": "broken", "backend": "torch"})
    assert r.status_code == 202
    s = _wait_switch(client)
    assert s["switch"]["status"] == "error" and s["switch"]["error"]
    assert s["model_id"] is None and s["backend"] == "heuristic"
    assert client.post("/v1/kev/guard", json={"proposed_action": "x"}).status_code == 200


def test_recalibrating_serving_model_triggers_reload(client: TestClient) -> None:
    client.post("/ui/api/serving", json={"model_id": "m1", "backend": "torch"})
    first = _wait_switch(client)["switch"]["started_at"]

    r = client.post("/ui/api/models/m1/calibrate", json={"dataset": "syn"})
    assert r.status_code == 202, r.text
    assert _wait_job(client, r.json()["id"])["state"] == "succeeded"

    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        s = client.get("/ui/api/serving").json()
        if s["switch"]["started_at"] != first and not s["switching"]:
            break
        time.sleep(0.1)
    else:
        pytest.fail("serving model was not reloaded after re-calibration")
    assert s["model_id"] == "m1" and s["switch"]["status"] == "idle"


def test_startup_model_is_loaded_in_background(workspace: Workspace) -> None:
    app = create_gui_app(
        workspace, allowed_hosts={"testserver"}, serving_model_id="m1", serving_backend="torch"
    )
    with TestClient(app) as c:
        s = _wait_switch(c)
        assert s["model_id"] == "m1" and s["backend"] == "torch"
        assert s["switch"]["status"] == "idle"
