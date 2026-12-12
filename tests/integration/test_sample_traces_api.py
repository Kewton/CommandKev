"""GUI sample-traces endpoint: NDJSON download and upload round trip."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from commandkev.gui.app import create_gui_app
from commandkev.gui.registry import Workspace
from commandkev.schemas import AgentTraceRecord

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


def _parse_ndjson(text: str) -> list[AgentTraceRecord]:
    return [AgentTraceRecord.model_validate(json.loads(line)) for line in text.splitlines() if line]


def test_sample_traces_returns_downloadable_ndjson(client: TestClient) -> None:
    response = client.get("/ui/api/datasets/sample-traces")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    assert "commandkev_sample_traces.jsonl" in response.headers["content-disposition"]
    records = _parse_ndjson(response.text)
    assert len(records) == 9
    assert {record.language for record in records} == {"python", "typescript", "rust"}
    assert all(record.source == "sample" for record in records)


def test_sample_traces_honours_num_tasks_and_seed(client: TestClient) -> None:
    first = client.get("/ui/api/datasets/sample-traces", params={"num_tasks": 3, "seed": 7})
    second = client.get("/ui/api/datasets/sample-traces", params={"num_tasks": 3, "seed": 7})
    assert first.status_code == second.status_code == 200
    assert first.text == second.text
    assert len(_parse_ndjson(first.text)) == 3


@pytest.mark.parametrize("num_tasks", [0, 101])
def test_sample_traces_rejects_out_of_range_num_tasks(client: TestClient, num_tasks: int) -> None:
    response = client.get("/ui/api/datasets/sample-traces", params={"num_tasks": num_tasks})
    assert response.status_code == 422


def test_unknown_dataset_still_returns_404(client: TestClient) -> None:
    assert client.get("/ui/api/datasets/nope").status_code == 404
    assert client.get("/ui/api/datasets/sample-traces").status_code == 200


def test_downloaded_body_uploads_and_extracts(client: TestClient) -> None:
    download = client.get("/ui/api/datasets/sample-traces")
    assert download.status_code == 200
    response = client.post(
        "/ui/api/datasets/sample-001/traces",
        content=download.content,
        headers={"content-type": "application/x-ndjson"},
    )
    assert response.status_code == 202, response.text
    job = _wait_job(client, response.json()["id"])
    assert job["state"] == "succeeded", client.get(f"/ui/api/jobs/{job['id']}/log").text
    dataset = client.get("/ui/api/datasets/sample-001").json()
    assert dataset["source"] == "traces"
    assert dataset["status"] == "ready"
    counts = dataset["splits"][0]["counts"]
    assert counts["span_train"] > 0 and counts["span_val"] > 0
    assert counts["guard_train"] > 0 and counts["guard_val"] > 0
