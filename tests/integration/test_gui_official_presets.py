"""Integration tests for GUI official-preset listing, Pull and Serve (Issue #40)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from commandkev import presets
from commandkev.config import ServeConfig
from commandkev.gui import registry as reg
from commandkev.gui.app import create_gui_app
from commandkev.gui.jobs import Job, JobManager
from commandkev.gui.registry import Workspace
from commandkev.gui.service import KEV_ENDPOINTS
from commandkev.gui.serving import serve_config_for_model

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_BYTES = b"commandkev-test-weights"
META_BYTES = json.dumps(
    {"backbone_id": "Qwen/Qwen3-0.6B-Base", "backbone_hidden_size": 1024}
).encode("utf-8")


def _fake_spec(**overrides: object) -> presets.PresetSpec:
    values: dict[str, object] = {
        "name": "qwen3-0.6b",
        "full_id": "commandkev-multilang-v0.1/qwen3-0.6b",
        "release_tag": "vtest",
        "backbone_id": "Qwen/Qwen3-0.6B-Base",
        "backbone_hidden_size": 1024,
        "weights_asset": "weights.safetensors",
        "weights_sha256": hashlib.sha256(WEIGHTS_BYTES).hexdigest(),
        "meta_asset": "meta.json",
        "meta_sha256": hashlib.sha256(META_BYTES).hexdigest(),
        "description": "test official preset",
        "max_tokens": 128,
        "truncation_strategy": "head_tail",
        "micro_batch_size": 24,
    }
    values.update(overrides)
    return presets.PresetSpec(**values)  # type: ignore[arg-type]


@pytest.fixture
def official(monkeypatch: pytest.MonkeyPatch) -> presets.PresetSpec:
    """Replace the network-backed catalog with one test preset (no downloads)."""
    spec = _fake_spec()
    monkeypatch.setattr(presets, "PRESET_CATALOG", {spec.name: spec})
    monkeypatch.setattr(presets, "_PRESET_ALIASES", {spec.full_id: spec.name})
    return spec


def _write_preset(root: Path, spec: presets.PresetSpec) -> Path:
    preset_dir = root / spec.full_id
    preset_dir.mkdir(parents=True, exist_ok=True)
    (preset_dir / "model.safetensors").write_bytes(WEIGHTS_BYTES)
    (preset_dir / "model.head_meta.json").write_bytes(META_BYTES)
    return preset_dir


class RecordingJobManager(JobManager):
    """JobManager that records submissions instead of spawning `kev` subprocesses."""

    def __init__(self, jobs_dir: Path) -> None:
        super().__init__(jobs_dir)
        self.records: list[Job] = []
        self.submitted: list[dict] = []
        self._seq = 0

    def submit(self, **kwargs) -> Job:  # type: ignore[no-untyped-def]
        self._seq += 1
        job = Job(
            id=f"job-{self._seq}",
            kind=kwargs["kind"],
            title=kwargs["title"],
            steps=list(kwargs["steps"]),
            exclusive=kwargs["exclusive"],
            target=dict(kwargs.get("target") or {}),
            step_states=[{"state": "pending", "exit_code": None} for _ in kwargs["steps"]],
        )
        self.records.append(job)
        self.submitted.append(kwargs)
        return job

    def list_jobs(self) -> list[dict]:
        return [job.as_dict() for job in self.records]


def _workspace(
    tmp_path: Path,
    *,
    presets_dirs: list[Path],
    presets_cache_dir: Path | None = None,
) -> Workspace:
    return Workspace.create(
        tmp_path / "workspace",
        configs_dir=REPO_ROOT / "configs",
        presets_dirs=presets_dirs,
        presets_cache_dir=presets_cache_dir,
    )


def test_workspace_defaults_presets_dirs_to_single_dir(tmp_path: Path) -> None:
    presets_dir = tmp_path / "presets"
    legacy = Workspace.create(tmp_path / "legacy", presets_dir=presets_dir)
    assert legacy.presets_dirs == (presets_dir.resolve(),)
    assert reg.preset_search_dirs(legacy) == (presets_dir.resolve(),)

    empty = Workspace.create(tmp_path / "empty")
    assert empty.presets_dirs == ()
    assert reg.preset_search_dirs(empty) == ()


def test_presets_dirs_unspecified_matches_presets_dir(tmp_path: Path, official) -> None:
    presets_dir = tmp_path / "presets"
    _write_preset(presets_dir, official)
    legacy = Workspace.create(tmp_path / "legacy", presets_dir=presets_dir)
    explicit = Workspace.create(tmp_path / "explicit", presets_dirs=[presets_dir])
    assert [m["id"] for m in reg.list_models(legacy)] == [
        m["id"] for m in reg.list_models(explicit)
    ]


def test_workspace_searches_multiple_dirs_and_first_wins(tmp_path: Path, official) -> None:
    local = tmp_path / "artifacts" / "presets"
    local.mkdir(parents=True)
    cache = tmp_path / "cache" / "presets"
    ws = _workspace(tmp_path, presets_dirs=[local, cache])
    model_id = f"preset:{official.full_id}"

    assert reg.list_models(ws) == []

    cached = _write_preset(cache, official)
    assert model_id in {m["id"] for m in reg.list_models(ws)}
    resolved, read_only = reg.resolve_model_dir(ws, model_id)
    assert resolved == cached.resolve() and read_only is True

    first = _write_preset(local, official)
    resolved, _ = reg.resolve_model_dir(ws, model_id)
    assert resolved == first.resolve()
    assert [m["id"] for m in reg.list_models(ws)].count(model_id) == 1


def test_pull_completion_is_recognized_without_restart(tmp_path: Path, official) -> None:
    # Repo-internal launch: artifacts/presets exists but is empty. First launch: cache missing.
    local = tmp_path / "artifacts" / "presets"
    local.mkdir(parents=True)
    cache = tmp_path / "cache" / "presets"
    ws = _workspace(tmp_path, presets_dirs=[local, cache], presets_cache_dir=cache)
    model_id = f"preset:{official.full_id}"

    assert reg.list_models(ws) == []

    written = _write_preset(cache, official)
    assert model_id in {m["id"] for m in reg.list_models(ws)}
    assert reg.resolve_model_dir(ws, model_id)[0] == written.resolve()

    cfg = serve_config_for_model(ws, model_id, ServeConfig(), backend="torch")
    assert cfg.weights_path == str((written / "model.safetensors").resolve())


def test_official_presets_endpoint_reports_download_state(tmp_path: Path, official) -> None:
    cache = tmp_path / "cache" / "presets"
    ws = _workspace(tmp_path, presets_dirs=[cache], presets_cache_dir=cache)
    with TestClient(create_gui_app(ws, allowed_hosts={"testserver"})) as client:
        rows = client.get("/ui/api/official-presets").json()
        assert len(rows) == 1
        assert rows[0]["name"] == official.name
        assert rows[0]["model_id"] == f"preset:{official.full_id}"
        assert rows[0]["description"] == official.description
        assert rows[0]["downloaded"] is False and rows[0]["local_path"] is None

        written = _write_preset(cache, official)
        row = client.get("/ui/api/official-presets").json()[0]
        assert row["downloaded"] is True
        assert row["local_path"] == str(written.resolve())


@pytest.fixture
def pull_rig(tmp_path: Path, official) -> tuple[TestClient, RecordingJobManager, Path]:
    cache = tmp_path / "cache" / "presets"
    ws = _workspace(tmp_path, presets_dirs=[cache], presets_cache_dir=cache)
    jobs = RecordingJobManager(ws.jobs_dir)
    with TestClient(create_gui_app(ws, job_manager=jobs, allowed_hosts={"testserver"})) as client:
        yield client, jobs, cache


def test_pull_returns_job_dict_and_builds_cli_argv(
    pull_rig: tuple[TestClient, RecordingJobManager, Path], official
) -> None:
    client, jobs, cache = pull_rig
    response = client.post(f"/ui/api/official-presets/{official.name}/pull")
    assert response.status_code == 202, response.text
    body = response.json()
    assert body["id"] == "job-1"
    assert body["kind"] == "preset.pull"
    assert body["state"] == "queued"
    assert [step["name"] for step in body["steps"]] == ["pull"]

    submitted = jobs.submitted[0]
    assert submitted["exclusive"] is False
    assert submitted["target"] == {"preset": official.name}
    assert submitted["steps"][0].argv == [
        "pull",
        official.name,
        "--cache-dir",
        str(cache.resolve()),
    ]


def test_duplicate_pull_conflicts_and_unknown_is_404(
    pull_rig: tuple[TestClient, RecordingJobManager, Path], official
) -> None:
    client, _, _ = pull_rig
    assert client.post(f"/ui/api/official-presets/{official.name}/pull").status_code == 202
    assert client.post(f"/ui/api/official-presets/{official.name}/pull").status_code == 409
    assert client.post("/ui/api/official-presets/not-a-preset/pull").status_code == 404


def test_pull_requires_a_cache_dir(tmp_path: Path, official) -> None:
    ws = _workspace(tmp_path, presets_dirs=[tmp_path / "presets"])
    jobs = RecordingJobManager(ws.jobs_dir)
    with TestClient(create_gui_app(ws, job_manager=jobs, allowed_hosts={"testserver"})) as client:
        response = client.post(f"/ui/api/official-presets/{official.name}/pull")
        assert response.status_code == 409


def test_pull_post_is_guarded_by_loopback_host(tmp_path: Path, official) -> None:
    cache = tmp_path / "cache"
    ws = _workspace(tmp_path, presets_dirs=[cache], presets_cache_dir=cache)
    jobs = RecordingJobManager(ws.jobs_dir)
    with TestClient(create_gui_app(ws, job_manager=jobs)) as client:  # loopback only
        response = client.post(f"/ui/api/official-presets/{official.name}/pull")
        assert response.status_code == 403
    assert jobs.submitted == []


def test_serve_config_inherits_official_inference_settings(tmp_path: Path, official) -> None:
    cache = tmp_path / "cache"
    _write_preset(cache, official)
    ws = _workspace(tmp_path, presets_dirs=[cache])
    cfg = serve_config_for_model(ws, f"preset:{official.full_id}", ServeConfig(), backend="torch")
    assert cfg.backbone.backbone_id == "Qwen/Qwen3-0.6B-Base"
    assert cfg.backbone.max_tokens == official.max_tokens
    assert cfg.backbone.truncation_strategy == official.truncation_strategy
    assert cfg.backbone.micro_batch_size == official.micro_batch_size


def test_metrics_endpoint_is_listed_in_gui_api(tmp_path: Path) -> None:
    assert ("GET", "/v1/kev/metrics") in {(m, p) for m, p, _ in KEV_ENDPOINTS}
    ws = _workspace(tmp_path, presets_dirs=[])
    with TestClient(create_gui_app(ws, allowed_hosts={"testserver"})) as client:
        paths = {
            (e["method"], e["path"]) for e in client.get("/ui/api/serving").json()["endpoints"]
        }
        assert ("GET", "/v1/kev/metrics") in paths
        assert client.get("/v1/kev/metrics").status_code == 200
