"""Integration tests for importing externally trained weights (e.g. Colab) into the GUI."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from commandkev.cli import main as cli_main
from commandkev.gui.app import create_gui_app
from commandkev.gui.registry import Workspace

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]
OCTET = {"content-type": "application/octet-stream"}


@pytest.fixture(scope="module")
def colab_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Simulate a Colab run: extract -> train -> calibrate -> eval (with --result-json)."""
    root = tmp_path_factory.mktemp("colab")
    data, run = root / "data", root / "run"
    cfg = str(REPO_ROOT / "configs" / "train_default.yaml")
    common = ["--config", cfg, "--data-dir", str(data), "--backend", "torch"]
    assert cli_main(["extract", "--synthetic", "12", "--out-dir", str(data)]) == 0
    assert cli_main(["train", *common, "--out-dir", str(run), "--epochs", "2"]) == 0
    weights = ["--weights", str(run / "model.safetensors")]
    assert cli_main(["calibrate", *common, *weights]) == 0
    assert cli_main(["eval", *common, *weights, "--result-json", str(run / "eval.json")]) == 0
    return root


@pytest.fixture
def workspace(tmp_path: Path, colab_run: Path) -> Workspace:
    ws = Workspace.create(tmp_path / "ws", configs_dir=REPO_ROOT / "configs")
    shutil.copytree(colab_run / "data", ws.datasets_dir / "syn")
    return ws


@pytest.fixture
def client(workspace: Workspace):
    with TestClient(create_gui_app(workspace, allowed_hosts={"testserver"})) as c:
        yield c


def _put(client: TestClient, name: str, fname: str, data: bytes):
    return client.put(f"/ui/api/model-imports/{name}/files/{fname}", content=data, headers=OCTET)


def _stage_pair(client: TestClient, name: str, run: Path, *, meta: bytes | None = None) -> None:
    assert _put(
        client, name, "model.safetensors", (run / "model.safetensors").read_bytes()
    ).is_success
    meta_bytes = meta if meta is not None else (run / "model.head_meta.json").read_bytes()
    r = _put(client, name, "model.head_meta.json", meta_bytes)
    assert r.status_code == 200, r.text


def _wait_job(client: TestClient, job_id: str, timeout: float = 240.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        info = client.get(f"/ui/api/jobs/{job_id}").json()
        if info["state"] in ("succeeded", "failed", "cancelled"):
            return info
        time.sleep(0.2)
    raise TimeoutError(job_id)


def test_import_with_preset_then_serve_and_eval(client: TestClient, colab_run: Path) -> None:
    run = colab_run / "run"
    _stage_pair(client, "colab-m1", run)
    assert _put(
        client, "colab-m1", "train_log.jsonl", (run / "train_log.jsonl").read_bytes()
    ).is_success
    r = _put(client, "colab-m1", "eval.json", (run / "eval.json").read_bytes())
    status = r.json()
    assert status["ready"] and set(status["files"]) >= {"model.safetensors", "eval.json"}
    assert client.get("/ui/api/model-imports").json()[0]["name"] == "colab-m1"

    r = client.post(
        "/ui/api/model-imports/colab-m1/commit",
        json={"preset": "train_default.yaml", "source": "colab", "note": "T4 run"},
    )
    assert r.status_code == 200, r.text
    info = r.json()
    assert info["origin"] == "colab" and info["has_config"] and info["calibrated"]
    assert info["manifest"]["weights_sha256"] == info["head_meta"]["weights_sha256"]
    assert info["train_log"] and info["eval"]["command"] == "eval"
    assert client.get("/ui/api/model-imports").json() == []
    ids = [m["id"] for m in client.get("/ui/api/models").json()]
    assert ids == ["colab-m1"], "staging directory must not be listed as a model"

    # Serve the imported weights
    assert client.post(
        "/ui/api/serving", json={"model_id": "colab-m1", "backend": "torch"}
    ).is_success
    for _ in range(600):
        s = client.get("/ui/api/serving").json()
        if not s["switching"]:
            break
        time.sleep(0.1)
    assert s["model_id"] == "colab-m1" and s["switch"]["status"] == "idle"
    res = client.post("/v1/kev/guard", json={"proposed_action": "pytest"}).json()
    assert res["backend_used"] == "torch" and not res["fallback_used"]

    # Local evaluation works because a preset was assigned
    r = client.post("/ui/api/models/colab-m1/eval", json={"dataset": "syn"})
    assert r.status_code == 202, r.text
    assert _wait_job(client, r.json()["id"])["state"] == "succeeded"


def test_import_without_preset_then_assign_config(client: TestClient, colab_run: Path) -> None:
    _stage_pair(client, "bare", colab_run / "run")
    info = client.post("/ui/api/model-imports/bare/commit", json={"source": "colab"}).json()
    assert info["has_config"] is False and info["has_weights"]

    r = client.post("/ui/api/models/bare/calibrate", json={"dataset": "syn"})
    assert r.status_code == 409 and "assign a matching preset" in r.json()["detail"]

    r = client.post("/ui/api/models/bare/config", json={"preset": "preset_qwen3_0.6b.yaml"})
    assert r.status_code == 400 and "backbone_id" in r.json()["detail"]

    r = client.post("/ui/api/models/bare/config", json={"preset": "train_default.yaml"})
    assert r.status_code == 200, r.text
    assert r.json()["has_config"] is True
    assert (
        client.post("/ui/api/models/bare/config", json={"preset": "train_default.yaml"}).status_code
        == 409
    )


def test_sha_mismatch_and_missing_sha_are_rejected(client: TestClient, colab_run: Path) -> None:
    run = colab_run / "run"
    meta = json.loads((run / "model.head_meta.json").read_text())

    wrong = dict(meta, weights_sha256="0" * 64)
    _stage_pair(client, "mixed", run, meta=json.dumps(wrong).encode())
    r = client.post("/ui/api/model-imports/mixed/commit", json={})
    assert r.status_code == 400
    assert "SHA-256" in r.json()["detail"] and "best.safetensors" in r.json()["detail"]
    assert client.get("/ui/api/models/mixed").status_code == 404

    no_sha = {k: v for k, v in meta.items() if k != "weights_sha256"}
    _stage_pair(client, "nosha", run, meta=json.dumps(no_sha).encode())
    r = client.post("/ui/api/model-imports/nosha/commit", json={})
    assert r.status_code == 400 and "weights_sha256" in r.json()["detail"]

    _stage_pair(client, "badmeta", run, meta=b"{not json")
    assert client.post("/ui/api/model-imports/badmeta/commit", json={}).status_code == 400


def test_preset_mismatch_and_invalid_optional_files(client: TestClient, colab_run: Path) -> None:
    run = colab_run / "run"
    _stage_pair(client, "m2", run)
    r = client.post("/ui/api/model-imports/m2/commit", json={"preset": "preset_qwen3_0.6b.yaml"})
    assert r.status_code == 400 and "backbone_id" in r.json()["detail"]

    assert _put(client, "m2", "eval.json", b"[1, 2]").is_success
    r = client.post("/ui/api/model-imports/m2/commit", json={})
    assert r.status_code == 400 and "eval.json" in r.json()["detail"]

    assert client.delete("/ui/api/model-imports/m2").json() == {"discarded": True}
    assert client.get("/ui/api/model-imports/m2").json()["files"] == {}


def test_import_input_validation(client: TestClient, colab_run: Path, workspace: Workspace) -> None:
    data = (colab_run / "run" / "model.safetensors").read_bytes()
    assert _put(client, "x", "best.safetensors", data).status_code == 400
    assert _put(client, "x", "config.yaml", b"a: 1").status_code == 400
    assert _put(client, "..", "model.safetensors", data).status_code in (
        400,
        404,
        405,
    )  # ".." is normalized away by the client
    assert _put(client, "bad name", "model.safetensors", data).status_code == 400
    assert _put(client, "x", "model.safetensors", b"").status_code == 400

    r = client.post("/ui/api/model-imports/x/commit", json={})
    assert r.status_code == 400 and "model.head_meta.json" in r.json()["detail"]
    r = client.post("/ui/api/model-imports/x/commit", json={"source": "../evil"})
    assert r.status_code == 400

    (workspace.models_dir / "taken").mkdir()
    assert _put(client, "taken", "model.safetensors", data).status_code == 409

    r = client.put(
        "/ui/api/model-imports/y/files/model.safetensors",
        content=data,
        headers={**OCTET, "host": "evil.example"},
    )
    assert r.status_code == 403


def test_import_upload_size_limit(workspace: Workspace) -> None:
    app = create_gui_app(workspace, allowed_hosts={"testserver"}, max_upload_bytes=16)
    with TestClient(app) as c:
        r = _put(c, "big", "model.safetensors", b"x" * 64)
        assert r.status_code == 413
