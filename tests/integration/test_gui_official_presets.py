"""Integration tests for GUI official-preset listing, Pull and Serve (Issue #40)."""

from __future__ import annotations

import dataclasses
import hashlib
import http.server
import json
import os
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from commandkev import presets
from commandkev.cli import _build_gui_app, build_parser
from commandkev.cli import main as cli_main
from commandkev.config import ServeConfig
from commandkev.gui import app as gui_app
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
        "truncation_strategy": "tail",
        "micro_batch_size": 7,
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


class _StaticHandler(http.server.BaseHTTPRequestHandler):
    files: dict[str, bytes] = {}
    hits: list[str] = []

    def do_GET(self) -> None:
        self.hits.append(self.path)
        payload = self.files.get(self.path)
        if payload is None:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


def _start_mock_release_server(
    files: dict[str, bytes],
) -> tuple[str, http.server.HTTPServer, list[str]]:
    hits: list[str] = []

    class Handler(_StaticHandler):
        pass

    Handler.files = files
    Handler.hits = hits
    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{port}", server, hits


# Run the real `kev pull` CLI in a subprocess while injecting the test catalog. The Pull API
# builds the argv; JobManager only prepends the interpreter/module and appends `--result-json`.
_PULL_CLI_MODULE = """\
import json
import os
import sys

from commandkev import presets

_spec = presets.PresetSpec(**json.loads(os.environ["COMMANDKEV_TEST_PRESET_SPEC"]))
presets.PRESET_CATALOG[_spec.name] = _spec
presets._PRESET_ALIASES[_spec.full_id] = _spec.name

from commandkev.cli import main

sys.exit(main())
"""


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


def _wait_job(client: TestClient, job_id: str, timeout: float = 120.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        info = client.get(f"/ui/api/jobs/{job_id}").json()
        if info["state"] in ("succeeded", "failed", "cancelled"):
            return info
        time.sleep(0.05)
    raise TimeoutError(job_id)


def _build_gui_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *extra: str
) -> tuple[object, Workspace]:
    """Run `kev gui` app construction and return the resolved workspace it passed on."""
    captured: dict[str, Workspace] = {}
    original = gui_app.create_gui_app

    def _capture(workspace: Workspace, **kwargs: object) -> object:
        captured["workspace"] = workspace
        return original(workspace, **kwargs)

    monkeypatch.setattr(gui_app, "create_gui_app", _capture)
    args = build_parser().parse_args(
        [
            "gui",
            "--workspace",
            str(tmp_path / "ws"),
            "--configs-dir",
            str(REPO_ROOT / "configs"),
            *extra,
        ]
    )
    app, _info = _build_gui_app(args)
    return app, captured["workspace"]


def _release_files(spec: presets.PresetSpec) -> dict[str, bytes]:
    return {
        f"/{spec.weights_asset}": WEIGHTS_BYTES,
        f"/{spec.meta_asset}": META_BYTES,
    }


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


@pytest.mark.parametrize("layout", ["cache-only", "repo-and-cache"])
def test_pull_api_runs_real_cli_then_is_recognized_without_restart(
    tmp_path: Path, official, layout: str
) -> None:
    cache = tmp_path / "cache" / "presets"
    if layout == "cache-only":
        presets_dirs = [cache]
    else:
        local = tmp_path / "artifacts" / "presets"
        local.mkdir(parents=True)
        presets_dirs = [local, cache]
    ws = _workspace(tmp_path, presets_dirs=presets_dirs, presets_cache_dir=cache)

    # The subprocess runs the real `kev pull`; only the catalog injection is test-specific.
    (tmp_path / "kev_test_cli.py").write_text(_PULL_CLI_MODULE, encoding="utf-8")
    env = dict(os.environ)
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(tmp_path) + (os.pathsep + existing if existing else "")
    env["COMMANDKEV_TEST_PRESET_SPEC"] = json.dumps(dataclasses.asdict(official))

    base_url, server, hits = _start_mock_release_server(
        {
            f"/{official.weights_asset}": WEIGHTS_BYTES,
            f"/{official.meta_asset}": META_BYTES,
        }
    )
    env["COMMANDKEV_RELEASE_BASE_URL"] = base_url
    jobs = JobManager(ws.jobs_dir, cli_module="kev_test_cli", env=env)
    try:
        with TestClient(
            create_gui_app(ws, job_manager=jobs, allowed_hosts={"testserver"})
        ) as client:
            response = client.post(f"/ui/api/official-presets/{official.name}/pull")
            assert response.status_code == 202, response.text
            job = _wait_job(client, response.json()["id"])
            logs = client.get(f"/ui/api/jobs/{job['id']}/log", params={"stream": "stderr"}).text
            assert job["state"] == "succeeded", logs
            assert hits == [f"/{official.weights_asset}", f"/{official.meta_asset}"]

            target = cache / official.full_id
            weights = (target / "model.safetensors").read_bytes()
            meta = (target / "model.head_meta.json").read_bytes()
            assert weights == WEIGHTS_BYTES and meta == META_BYTES
            assert hashlib.sha256(weights).hexdigest() == official.weights_sha256
            assert hashlib.sha256(meta).hexdigest() == official.meta_sha256
            assert presets.find_verified_preset(official, ws.presets_dirs) == target.resolve()

            model_id = f"preset:{official.full_id}"
            row = client.get("/ui/api/official-presets").json()[0]
            assert row["downloaded"] is True
            assert row["local_path"] == str(target.resolve())
            assert model_id in {m["id"] for m in client.get("/ui/api/models").json()}
            assert reg.resolve_model_dir(ws, model_id)[0] == target.resolve()
            cfg = serve_config_for_model(ws, model_id, ServeConfig(), backend="torch")
            assert cfg.weights_path == str((target / "model.safetensors").resolve())
    finally:
        server.shutdown()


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
def pull_rig(tmp_path: Path, official) -> Iterator[tuple[TestClient, RecordingJobManager, Path]]:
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
    client, jobs, _ = pull_rig
    assert client.post(f"/ui/api/official-presets/{official.name}/pull").status_code == 202
    assert client.post(f"/ui/api/official-presets/{official.name}/pull").status_code == 409
    jobs.records[0].state = "running"
    assert client.post(f"/ui/api/official-presets/{official.name}/pull").status_code == 409
    assert client.post("/ui/api/official-presets/not-a-preset/pull").status_code == 404


@pytest.mark.parametrize("state", ["succeeded", "failed"])
def test_pull_can_restart_after_finished_job(
    pull_rig: tuple[TestClient, RecordingJobManager, Path], official, state: str
) -> None:
    client, jobs, _ = pull_rig
    assert client.post(f"/ui/api/official-presets/{official.name}/pull").status_code == 202
    jobs.records[0].state = state
    assert client.post(f"/ui/api/official-presets/{official.name}/pull").status_code == 202


def test_pull_requires_a_cache_dir(tmp_path: Path, official) -> None:
    ws = _workspace(tmp_path, presets_dirs=[tmp_path / "presets"])
    jobs = RecordingJobManager(ws.jobs_dir)
    with TestClient(create_gui_app(ws, job_manager=jobs, allowed_hosts={"testserver"})) as client:
        response = client.post(f"/ui/api/official-presets/{official.name}/pull")
        assert response.status_code == 409
        assert "cache" in response.json()["detail"].lower()


def test_pull_post_is_guarded_by_loopback_host(tmp_path: Path, official) -> None:
    cache = tmp_path / "cache"
    ws = _workspace(tmp_path, presets_dirs=[cache], presets_cache_dir=cache)
    jobs = RecordingJobManager(ws.jobs_dir)
    with TestClient(create_gui_app(ws, job_manager=jobs)) as client:  # loopback only
        response = client.post(f"/ui/api/official-presets/{official.name}/pull")
        assert response.status_code == 403
    assert jobs.submitted == []


@pytest.mark.parametrize("origin", ["http://evil.example", "null"])
def test_pull_rejects_external_origins(tmp_path: Path, official, origin: str) -> None:
    cache = tmp_path / "cache"
    ws = _workspace(tmp_path, presets_dirs=[cache], presets_cache_dir=cache)
    jobs = RecordingJobManager(ws.jobs_dir)
    with TestClient(create_gui_app(ws, job_manager=jobs)) as client:  # loopback only
        response = client.post(
            f"/ui/api/official-presets/{official.name}/pull",
            headers={"host": "127.0.0.1:8081", "origin": origin},
        )
        assert response.status_code == 403
    assert jobs.submitted == []


def test_official_presets_marks_corrupted_files_as_not_downloaded(tmp_path: Path, official) -> None:
    cache = tmp_path / "cache" / "presets"
    preset_dir = cache / official.full_id
    preset_dir.mkdir(parents=True)
    (preset_dir / "model.safetensors").write_bytes(b"tampered")
    (preset_dir / "model.head_meta.json").write_bytes(META_BYTES)

    ws = _workspace(tmp_path, presets_dirs=[cache], presets_cache_dir=cache)
    with TestClient(create_gui_app(ws, allowed_hosts={"testserver"})) as client:
        row = client.get("/ui/api/official-presets").json()[0]
        assert row["downloaded"] is False
        assert row["local_path"] is None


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


def _pull_subprocess_env(tmp_path: Path, official: presets.PresetSpec) -> dict[str, str]:
    """Env for the GUI Pull job so its `kev pull` subprocess uses the test catalog."""
    (tmp_path / "kev_test_cli.py").write_text(_PULL_CLI_MODULE, encoding="utf-8")
    env = dict(os.environ)
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(tmp_path) + (os.pathsep + existing if existing else "")
    env["COMMANDKEV_TEST_PRESET_SPEC"] = json.dumps(dataclasses.asdict(official))
    return env


def test_gui_pull_with_presets_dir_is_recognized_without_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, official
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COMMANDKEV_CACHE_DIR", str(tmp_path / "cache"))
    explicit = tmp_path / "explicit"
    explicit.mkdir()

    _app, ws = _build_gui_workspace(tmp_path, monkeypatch, "--presets-dir", str(explicit))
    cache = ws.presets_cache_dir
    assert cache is not None
    assert reg.preset_search_dirs(ws) == (explicit.resolve(), cache)

    env = _pull_subprocess_env(tmp_path, official)
    base_url, server, hits = _start_mock_release_server(_release_files(official))
    env["COMMANDKEV_RELEASE_BASE_URL"] = base_url
    jobs = JobManager(ws.jobs_dir, cli_module="kev_test_cli", env=env)
    try:
        with TestClient(
            create_gui_app(ws, job_manager=jobs, allowed_hosts={"testserver"})
        ) as client:
            model_id = f"preset:{official.full_id}"
            assert client.get("/ui/api/official-presets").json()[0]["downloaded"] is False

            response = client.post(f"/ui/api/official-presets/{official.name}/pull")
            assert response.status_code == 202, response.text
            job = _wait_job(client, response.json()["id"])
            logs = client.get(f"/ui/api/jobs/{job['id']}/log", params={"stream": "stderr"}).text
            assert job["state"] == "succeeded", logs
            assert hits == [f"/{official.weights_asset}", f"/{official.meta_asset}"]

            target = cache / official.full_id
            assert (target / "model.safetensors").read_bytes() == WEIGHTS_BYTES
            row = client.get("/ui/api/official-presets").json()[0]
            assert row["downloaded"] is True
            assert row["local_path"] == str(target.resolve())
            assert model_id in {m["id"] for m in client.get("/ui/api/models").json()}
            cfg = serve_config_for_model(ws, model_id, ServeConfig(), backend="torch")
            assert cfg.weights_path == str((target / "model.safetensors").resolve())
            assert list(explicit.iterdir()) == []
    finally:
        server.shutdown()


def test_gui_pull_with_presets_dir_saves_to_cache_despite_repo_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, official
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COMMANDKEV_CACHE_DIR", str(tmp_path / "cache"))
    local_dir = _write_preset(tmp_path / "artifacts" / "presets", official)
    explicit = tmp_path / "explicit"
    explicit.mkdir()

    _app, ws = _build_gui_workspace(tmp_path, monkeypatch, "--presets-dir", str(explicit))
    cache = ws.presets_cache_dir
    assert cache is not None

    env = _pull_subprocess_env(tmp_path, official)
    base_url, server, hits = _start_mock_release_server(_release_files(official))
    env["COMMANDKEV_RELEASE_BASE_URL"] = base_url
    jobs = JobManager(ws.jobs_dir, cli_module="kev_test_cli", env=env)
    try:
        with TestClient(
            create_gui_app(ws, job_manager=jobs, allowed_hosts={"testserver"})
        ) as client:
            response = client.post(f"/ui/api/official-presets/{official.name}/pull")
            assert response.status_code == 202, response.text
            job = _wait_job(client, response.json()["id"])
            logs = client.get(f"/ui/api/jobs/{job['id']}/log", params={"stream": "stderr"}).text
            assert job["state"] == "succeeded", logs
            # Download (not a no-op reuse of the repo-local copy) happened.
            assert hits == [f"/{official.weights_asset}", f"/{official.meta_asset}"]

            target = cache / official.full_id
            assert (target / "model.safetensors").read_bytes() == WEIGHTS_BYTES
            assert (target / "model.head_meta.json").read_bytes() == META_BYTES
            assert (local_dir / "model.safetensors").read_bytes() == WEIGHTS_BYTES
            assert (local_dir / "model.head_meta.json").read_bytes() == META_BYTES
            assert list(explicit.iterdir()) == []
            row = client.get("/ui/api/official-presets").json()[0]
            assert row["downloaded"] is True
            assert row["local_path"] == str(target.resolve())
    finally:
        server.shutdown()


def test_gui_presets_dir_wins_over_pull_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, official
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COMMANDKEV_CACHE_DIR", str(tmp_path / "cache"))
    explicit = tmp_path / "explicit"
    cache = tmp_path / "cache" / "presets"
    _write_preset(explicit, official)
    _write_preset(cache, official)

    _app, ws = _build_gui_workspace(tmp_path, monkeypatch, "--presets-dir", str(explicit))
    model_id = f"preset:{official.full_id}"
    chosen, read_only = reg.resolve_model_dir(ws, model_id)
    assert chosen == (explicit / official.full_id).resolve()
    assert read_only is True
    assert reg.preset_search_dirs(ws) == (explicit.resolve(), cache.resolve())
    assert [m["id"] for m in reg.list_models(ws)].count(model_id) == 1


def test_gui_presets_dir_matching_cache_is_not_duplicated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COMMANDKEV_CACHE_DIR", str(tmp_path / "cache"))
    cache = (tmp_path / "cache" / "presets").resolve()

    _app, ws = _build_gui_workspace(tmp_path, monkeypatch, "--presets-dir", str(cache))
    assert ws.presets_dirs == (cache,)
    assert reg.preset_search_dirs(ws) == (cache,)


def test_gui_presets_dir_expands_tilde_and_dedupes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("COMMANDKEV_CACHE_DIR", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)

    _app, ws = _build_gui_workspace(
        tmp_path, monkeypatch, "--presets-dir", "~/.cache/commandkev/presets"
    )
    expected = (home / ".cache" / "commandkev" / "presets").resolve()
    assert ws.presets_dirs == (expected,)
    assert ws.presets_dir == expected
    assert reg.preset_search_dirs(ws) == (expected,)


def test_pull_without_cache_dir_uses_repo_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], official
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COMMANDKEV_CACHE_DIR", str(tmp_path / "cache"))
    local_dir = _write_preset(tmp_path / "artifacts" / "presets", official)

    base_url, server, hits = _start_mock_release_server(_release_files(official))
    monkeypatch.setenv("COMMANDKEV_RELEASE_BASE_URL", base_url)
    try:
        assert cli_main(["pull", official.name]) == 0
        pulled = json.loads(capsys.readouterr().out)["pulled"][0]
        assert pulled["downloaded"] is False
        assert Path(pulled["preset_dir"]).resolve() == local_dir
        assert hits == []
        assert not (tmp_path / "cache" / "presets" / official.full_id).exists()
    finally:
        server.shutdown()
