"""Integration tests for the GUI management API (`/ui/api/*`) and the local-only guard."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from commandkev.gui.app import create_gui_app, is_local_request_allowed
from commandkev.gui.registry import Workspace

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    return Workspace.create(
        tmp_path / "workspace",
        configs_dir=REPO_ROOT / "configs",
        presets_dir=tmp_path / "presets",
    )


@pytest.fixture
def client(workspace: Workspace):
    app = create_gui_app(workspace, allowed_hosts={"testserver"})
    with TestClient(app) as c:
        yield c


def _wait_job(client: TestClient, job_id: str, timeout: float = 240.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        info = client.get(f"/ui/api/jobs/{job_id}").json()
        if info["state"] in ("succeeded", "failed", "cancelled"):
            return info
        time.sleep(0.2)
    raise TimeoutError(job_id)


class TestLocalGuard:
    @pytest.mark.parametrize(
        ("method", "path", "headers", "ok"),
        [
            ("GET", "/ui/api/models", {"host": "evil.example"}, True),
            ("POST", "/v1/kev/guard", {"host": "evil.example"}, True),
            ("POST", "/ui/api/train", {"host": "127.0.0.1:8081"}, True),
            ("POST", "/ui/api/train", {"host": "localhost:8081"}, True),
            ("POST", "/ui/api/train", {"host": "[::1]:8081"}, True),
            ("POST", "/ui/api/train", {"host": "evil.example:8081"}, False),
            (
                "POST",
                "/ui/api/train",
                {"host": "127.0.0.1:8081", "origin": "http://127.0.0.1:8081"},
                True,
            ),
            (
                "DELETE",
                "/ui/api/models/x",
                {"host": "127.0.0.1:8081", "origin": "http://evil.example"},
                False,
            ),
            ("POST", "/ui/api/train", {"host": "127.0.0.1:8081", "origin": "null"}, False),
        ],
    )
    def test_guard_rules(self, method: str, path: str, headers: dict, ok: bool) -> None:
        allowed, _ = is_local_request_allowed(
            method, path, headers, {"127.0.0.1", "localhost", "::1"}
        )
        assert allowed is ok

    def test_default_hosts_reject_testserver_mutations(self, workspace: Workspace) -> None:
        app = create_gui_app(workspace)  # default: loopback only
        with TestClient(app) as c:
            assert c.get("/ui/api/datasets").status_code == 200
            r = c.post("/ui/api/datasets/synthetic", json={"name": "x"})
            assert r.status_code == 403
            r = c.post(
                "/ui/api/datasets/synthetic",
                json={"name": "x", "num_tasks": 4},
                headers={"host": "127.0.0.1:8081", "origin": "http://attacker.test"},
            )
            assert r.status_code == 403


class TestApiBasics:
    def test_info_presets_serving(self, client: TestClient) -> None:
        info = client.get("/ui/api/info").json()
        assert info["workspace"].endswith("workspace")
        presets = {p["name"]: p["kind"] for p in client.get("/ui/api/presets").json()}
        assert presets["train_default.yaml"] == "train"
        assert "epochs" in client.get("/ui/api/presets/train_default.yaml").json()["yaml"]
        assert client.get("/ui/api/presets/..%2Fpyproject.toml").status_code in (400, 404)

        serving = client.get("/ui/api/serving").json()
        assert serving["model_id"] is None
        assert serving["backend"] == "heuristic"
        paths = {e["path"] for e in serving["endpoints"]}
        assert "/v1/kev/score_spans" in paths and "/v1/kev/guard" in paths
        assert serving["endpoints"][0]["url"].startswith("http://testserver/v1/kev/")
        assert client.get("/v1/kev/health").status_code == 200

    def test_errors_map_to_http_status(self, client: TestClient) -> None:
        assert client.get("/ui/api/datasets/nope").status_code == 404
        assert client.get("/ui/api/datasets/bad%20name").status_code == 400
        assert client.get("/ui/api/models/preset:../x").status_code == 400
        assert client.get("/ui/api/jobs/nope").status_code == 404
        r = client.post(
            "/ui/api/train",
            json={"model_name": "m", "dataset": "nope", "preset": "train_default.yaml"},
        )
        assert r.status_code == 404

    def test_traces_upload_validation_and_size_limit(self, workspace: Workspace) -> None:
        app = create_gui_app(workspace, allowed_hosts={"testserver"}, max_upload_bytes=64)
        with TestClient(app) as c:
            r = c.post(
                "/ui/api/datasets/up/traces",
                content=b"not json\n",
                headers={"content-type": "application/x-ndjson"},
            )
            assert r.status_code == 400
            r = c.post(
                "/ui/api/datasets/up2/traces",
                content=b'{"a": "' + b"x" * 200 + b'"}\n',
                headers={"content-type": "application/x-ndjson"},
            )
            assert r.status_code == 413
            assert c.get("/ui/api/datasets").json() == []


def test_gui_end_to_end_dataset_train_eval_bench(client: TestClient, workspace: Workspace) -> None:
    # 1. Synthetic dataset via `kev extract` job (non-exclusive)
    r = client.post(
        "/ui/api/datasets/synthetic",
        json={"name": "syn", "num_tasks": 12, "val_ratio": 0.25, "exclude_task_ids": ["t-x"]},
    )
    assert r.status_code == 202, r.text
    job = _wait_job(client, r.json()["id"])
    assert job["state"] == "succeeded", client.get(f"/ui/api/jobs/{job['id']}/log").text
    ds = client.get("/ui/api/datasets/syn").json()
    assert ds["layout"] == "flat" and ds["status"] == "ready"
    assert ds["splits"][0]["counts"]["span_train"] > 0
    assert (workspace.datasets_dir / "syn" / "exclude_tasks.txt").read_text() == "t-x\n"
    preview = client.get("/ui/api/datasets/syn/preview", params={"file": "span_val"}).json()
    assert preview["rows"]

    # Duplicate name -> 409
    r = client.post("/ui/api/datasets/synthetic", json={"name": "syn", "num_tasks": 4})
    assert r.status_code == 409

    # 2. Train -> calibrate -> eval chain (exclusive job, dummy backbone)
    r = client.post(
        "/ui/api/train",
        json={
            "model_name": "m1",
            "dataset": "syn",
            "preset": "train_default.yaml",
            "overrides": {"epochs": 2, "backend": "torch"},
            "calibrate_after": True,
            "eval_after": True,
            "budget": 300,
        },
    )
    assert r.status_code == 202, r.text
    job = _wait_job(client, r.json()["id"])
    stderr = client.get(f"/ui/api/jobs/{job['id']}/log", params={"stream": "stderr"}).text
    assert job["state"] == "succeeded", stderr
    assert [s["name"] for s in job["steps"]] == ["train", "calibrate", "eval"]

    model = client.get("/ui/api/models/m1").json()
    assert model["status"] == "ready" and model["has_weights"] and model["calibrated"]
    assert model["dataset"] == "syn"
    assert "epochs: 2" in model["config_yaml"]
    assert model["train_log"], "train_log.jsonl should be parsed"
    assert model["eval"]["command"] == "eval" and model["eval"]["eval_split"] == "val"
    assert model["calibration"]["command"] == "calibrate"
    caches = list(workspace.cache_dir.glob("*.npz"))
    assert len(caches) == 1 and caches[0].name.startswith("syn__flat__dummy-hash-64__t256")

    # 3. Bench job writes bench.json
    r = client.post("/ui/api/models/m1/bench", json={"num_runs": 3, "num_spans": 4})
    assert r.status_code == 202
    assert _wait_job(client, r.json()["id"])["state"] == "succeeded"
    assert client.get("/ui/api/models/m1").json()["bench"]["command"] == "bench"

    # 4. Serving model cannot be deleted
    client.app.state.gui_service.set_serving_model_id("m1")
    assert client.delete("/ui/api/models/m1").status_code == 409
    assert next(m for m in client.get("/ui/api/models").json() if m["id"] == "m1")["serving"]
    client.app.state.gui_service.set_serving_model_id(None)
    assert client.delete("/ui/api/models/m1").status_code == 200
    assert client.get("/ui/api/models/m1").status_code == 404

    # 5. Job listing persisted on disk
    jobs = client.get("/ui/api/jobs").json()
    assert len(jobs) >= 3
    status = json.loads((workspace.jobs_dir / jobs[0]["id"] / "status.json").read_text())
    assert status["state"] == "succeeded"


def test_static_ui_is_served(client: TestClient) -> None:
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (302, 307) and r.headers["location"] == "/ui/"
    page = client.get("/ui/")
    assert page.status_code == 200 and "CommandKev" in page.text
    assert 'src="app.js"' in page.text
    js = client.get("/ui/app.js")
    assert js.status_code == 200 and "javascript" in js.headers["content-type"]
    assert "innerHTML" not in js.text  # all dynamic text goes through textContent / DOM nodes
    assert client.get("/ui/style.css").status_code == 200
    i18n = client.get("/ui/i18n.js")
    assert i18n.status_code == 200 and "javascript" in i18n.headers["content-type"]
    assert 'id="lang"' in page.text
    # Native blocking dialogs are replaced by the in-page confirmDialog()
    assert re.search(r"(?<![\w.])confirm\(", js.text) is None
    assert "alert(" not in js.text and "prompt(" not in js.text
    # API routes still take precedence over the static mount
    assert client.get("/ui/api/info").status_code == 200


def test_every_ui_string_has_an_english_translation() -> None:
    static = Path(__file__).resolve().parents[2] / "src" / "commandkev" / "gui" / "static"
    app_js = (static / "app.js").read_text(encoding="utf-8")
    i18n_js = (static / "i18n.js").read_text(encoding="utf-8")
    keys = set(re.findall(r'^\s+"((?:[^"\\]|\\.)*)":', i18n_js, re.M))
    used = set(re.findall(r'\bt\("((?:[^"\\]|\\.)*)"', app_js))
    used |= {
        lbl for lbl in re.findall(r'data-tab="\w+">([^<]+)<', (static / "index.html").read_text())
    }
    assert used, "no t() calls found"
    assert sorted(used - keys) == []
    # No Japanese literal may bypass t() (kvList keys are translated inside kvList).
    jp = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
    for m in re.finditer(r'"(?:[^"\\\n]|\\.)*"', app_js):
        if jp.search(m.group(0)):
            assert app_js[m.start() - 2 : m.start()] == "t(", m.group(0)
