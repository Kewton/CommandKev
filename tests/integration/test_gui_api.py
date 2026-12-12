"""Integration tests for the GUI management API (`/ui/api/*`) and the local-only guard."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from commandkev.config import ServeConfig
from commandkev.core.engine import CommandKevEngine
from commandkev.gui.app import create_gui_app, is_local_request_allowed
from commandkev.gui.registry import Workspace
from commandkev.schemas import ScoreSpansRequest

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


STATIC_DIR = REPO_ROOT / "src" / "commandkev" / "gui" / "static"
SCENARIOS_JS = STATIC_DIR / "scenarios.js"
SCENARIOS_JSON_RE = re.compile(
    r"/\*SCENARIOS_JSON_START\*/(.*?)/\*SCENARIOS_JSON_END\*/", re.DOTALL
)
NAV_TABS = ["home", "playground", "integrate", "models", "data", "train", "jobs"]
# Only third-party runtime dependencies are forbidden; an XML namespace URL is not a CDN.
CDN_MARKERS = (
    "//cdn.",
    "unpkg.com",
    "jsdelivr",
    "cdnjs.cloudflare.com",
    "fonts.googleapis.com",
    "esm.sh",
)


def _scenarios() -> dict[str, dict]:
    match = SCENARIOS_JSON_RE.search(SCENARIOS_JS.read_text(encoding="utf-8"))
    assert match is not None, "scenarios.js must keep its JSON markers"
    data = json.loads(match.group(1))
    by_key = {item["key"]: item for item in data}
    assert {"pytest", "grep", "nudge"} <= set(by_key)
    return by_key


def _score_payload(scenario: dict, *, session_id: str | None = None) -> dict:
    payload = {
        "intent": scenario["intent"],
        "raw_text": scenario["raw_text"],
        "source_type": scenario["source_type"],
        "token_budget": scenario["token_budget"],
        "tool_name": scenario["tool_name"],
        "is_error": scenario["is_error"],
    }
    if session_id is not None:
        payload["session_id"] = session_id
    return payload


def test_static_ui_is_served(client: TestClient) -> None:
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (302, 307) and r.headers["location"] == "/ui/"
    page = client.get("/ui/")
    assert page.status_code == 200 and "CommandKev" in page.text
    assert 'src="app.js"' in page.text
    assert 'id="lang"' in page.text
    assert client.get("/ui/style.css").status_code == 200

    assert re.findall(r'data-tab="(\w+)"', page.text) == NAV_TABS
    app_js = client.get("/ui/app.js")
    assert app_js.status_code == 200 and "javascript" in app_js.headers["content-type"]
    # The default route is #home; #inference stays as a compatibility alias for #playground.
    assert '|| "home"' in app_js.text
    assert '"#home"' in app_js.text
    assert '"inference"' in app_js.text

    js_files = sorted(STATIC_DIR.glob("*.js"))
    assert len(js_files) >= 6
    for path in js_files:
        res = client.get(f"/ui/{path.name}")
        assert res.status_code == 200, path.name
        assert "javascript" in res.headers["content-type"], path.name
        text = res.text
        # XSS-safe rendering: every dynamic value goes through textContent / DOM nodes.
        assert "innerHTML" not in text, path.name
        # Native blocking dialogs are replaced by the in-page confirmDialog().
        assert re.search(r"(?<![\w.])confirm\(", text) is None, path.name
        assert "alert(" not in text, path.name
        assert "prompt(" not in text, path.name
        # Build-free UI: no external CDN / third-party runtime.
        for marker in CDN_MARKERS:
            assert marker not in text, (path.name, marker)
    for marker in CDN_MARKERS:
        assert marker not in page.text

    # API routes still take precedence over the static mount
    assert client.get("/ui/api/info").status_code == 200


def test_serving_lists_all_six_kev_endpoints(client: TestClient) -> None:
    serving = client.get("/ui/api/serving").json()
    paths = [e["path"] for e in serving["endpoints"]]
    assert len(paths) == 6
    assert "/v1/kev/metrics" in paths


def test_every_ui_string_has_an_english_translation() -> None:
    i18n_js = (STATIC_DIR / "i18n.js").read_text(encoding="utf-8")
    keys = set(re.findall(r'^\s+"((?:[^"\\]|\\.)*)":', i18n_js, re.M))
    used: set[str] = set()
    scripts = [p for p in sorted(STATIC_DIR.glob("*.js")) if p.name != "i18n.js"]
    for path in scripts:
        used |= set(re.findall(r'\bt\("((?:[^"\\]|\\.)*)"', path.read_text(encoding="utf-8")))
    index_html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    used |= set(re.findall(r'data-tab="\w+">([^<]+)<', index_html))
    # Section labels and the like are translated through data-i18n.
    used |= set(re.findall(r'data-i18n="([^"]+)"', index_html))
    # kvList translates its object keys at render time, so they are not t("...") literals.
    used |= {"構造", "作成元", "状態", "作成日時", "種別", "作成", "開始", "終了", "対象"}
    assert used, "no t() calls found"
    assert sorted(used - keys) == []
    # No Japanese literal may bypass t(); i18n.js is the dictionary itself.
    jp = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
    for path in scripts:
        source = path.read_text(encoding="utf-8")
        for match in re.finditer(r'"(?:[^"\\\n]|\\.)*"', source):
            if jp.search(match.group(0)):
                assert source[match.start() - 2 : match.start()] == "t(", (
                    path.name,
                    match.group(0),
                )


def test_every_view_mount_sets_root() -> None:
    mount_re = re.compile(r"\bmount\([^)]*\)\s*\{")
    mounts = 0
    for path in sorted(STATIC_DIR.glob("*.js")):
        source = path.read_text(encoding="utf-8")
        for match in mount_re.finditer(source):
            mounts += 1
            body = source[match.end() : match.end() + 400]
            assert "this.root = root;" in body, f"{path.name} mount() must set this.root"
    assert mounts >= 7, "expected a mount() for every view"


def test_home_kpis_use_measured_values_not_fixed_latency() -> None:
    views = (STATIC_DIR / "views_ops.js").read_text(encoding="utf-8")
    assert "1.2 ms" not in views
    assert 't("モデル有効化後に計測開始")' not in views
    assert 'const dash = "—";' in views
    assert "hasRequests ?" in views
    assert "hasTokens ?" in views


def test_models_restores_metrics_column_and_backend_controls() -> None:
    views = (STATIC_DIR / "views_ops.js").read_text(encoding="utf-8")
    assert 't("評価指標")' in views
    assert '${t("状態")} / ${t("操作")}' in views
    assert 't("heuristic に戻す")' in views
    assert 't("推論バックエンド")' in views
    assert 't("取込: {origin}"' in views
    # Only official preset pulls may be shown as "Pulling"; train/eval/bench are not pulls.
    assert 'job.kind === "preset.pull"' in views


def test_models_updates_elapsed_banners_without_a_signature_redraw() -> None:
    views = (STATIC_DIR / "views_ops.js").read_text(encoding="utf-8")
    # The duration is refreshed before the unchanged-signature early return.
    assert (
        "if (sig === this.renderSig) {\n"
        "      if (this.updateElapsed) this.updateElapsed();\n"
        "      return;"
    ) in views
    assert "this.updateElapsed = () => {" in views
    assert "fmtDuration(switchStarted)" in views
    assert "fmtDuration(job.started_at)" in views
    # Only the banner text node is updated; the link and selects are untouched.
    assert "label.nodeValue = t(" in views
    assert 'const link = h("a"' in views
    assert 'replace(banner, label, " ", link);' in views
    assert "this.renderSig = sig;" in views
    # References are released when the view unmounts.
    assert "this.updateElapsed = null;" in views


def test_playground_sample_dropdown_is_grouped_and_busy_locked() -> None:
    views = (STATIC_DIR / "views_ops.js").read_text(encoding="utf-8")
    assert 't("見本ログ（言語別）")' in views
    assert "PRIMARY_SCENARIO_KEYS" in views
    assert "SCENARIO_GROUP_ORDER" in views
    assert "if (this.scenarioSel) this.scenarioSel.disabled = busy;" in views
    assert "if (this.scenarioSel) this.scenarioSel.value = key;" in views
    assert "this.applyScenario(this.scenarioSel.value);" in views


def test_playground_keeps_update_session_option() -> None:
    views = (STATIC_DIR / "views_ops.js").read_text(encoding="utf-8")
    assert 't("セッション更新")' in views
    assert "update_session: Boolean(this.updateSession?.checked)" in views
    # Unknown scenario keys from later Issues fall back to the key as the label.
    assert "default: return key;" in views


def test_review_r1_runtime_guards() -> None:
    views = (STATIC_DIR / "views_ops.js").read_text(encoding="utf-8")
    lab = (STATIC_DIR / "views_lab.js").read_text(encoding="utf-8")
    # Only the pull job started (or joined) by this attempt may fail the retry.
    assert "let pullJobId = null;" in views
    assert "j.id === pullJobId" in views
    # switchServing already reports its own failure; enableRecommended must not re-toast.
    assert "if (!switched) return;" in views
    assert "if (!switched) throw new Error(preset.name);" not in views
    # Chips and the run button are locked while compressing or replaying.
    assert "syncBusyControls" in views
    assert "this.running || this.replaying" in views
    # Running jobs update the existing log node and preserve the scroll position.
    assert "updateLog(" in lab
    assert "logToken" in lab
    assert "el.scrollTop" in lab


def test_review_r2_runtime_guards() -> None:
    views = (STATIC_DIR / "views_ops.js").read_text(encoding="utf-8")
    lab = (STATIC_DIR / "views_lab.js").read_text(encoding="utf-8")
    # Integrate must redraw when serving appears or the endpoint count changes.
    assert "function integrateSignature" in views
    assert "serving?.endpoints?.length ?? 0" in views
    assert "integrateSignature(ctx.store.serving) !== this.sig" in views
    # A model drawer must react to serving/switching, not just pull state.
    assert "|${serving}|${switching}" in views
    # Model screen and train selects only redraw when their content changes.
    assert "renderSig" in views
    assert "syncSelect" in lab
    # Playground replay is generation-scoped and cannot mix scenarios.
    assert "generation" in views
    assert "this.runCompression(ctx, { replay: true })" in views
    # Progress and drawer fetches discard stale responses.
    assert "progressToken" in lab
    assert "drawerLoadToken" in views


def test_playground_scenarios_compress_and_keep_protected_spans(
    client: TestClient,
) -> None:
    scenarios = _scenarios()
    for key in ("pytest", "grep"):
        scenario = scenarios[key]
        r = client.post("/v1/kev/score_spans", json=_score_payload(scenario))
        assert r.status_code == 200, r.text
        spans = r.json()["spans"]
        assert spans
        tokens_in = sum(s["token_count"] for s in spans)
        tokens_out = sum(s["token_count"] for s in spans if s["selected"])
        assert tokens_out < tokens_in, key
        if key == "pytest":
            protected = [s for s in spans if s["protected"]]
            assert protected, "the pytest traceback must stay protected"
            assert all(s["selected"] for s in protected)


def test_repeated_error_scenario_returns_a_nudge_and_counts_it(client: TestClient) -> None:
    scenario = _scenarios()["nudge"]
    session_id = "scenario-nudge"
    advisory = None
    for _ in range(3):
        r = client.post(
            "/v1/kev/score_spans",
            json=_score_payload(scenario, session_id=session_id),
        )
        assert r.status_code == 200, r.text
        advisory = r.json()["advisory"]
    assert advisory is not None
    assert advisory["trigger"] == "semantic_error_repeat"
    assert advisory["recommended_nudge"]
    metrics = client.get("/v1/kev/metrics").json()
    assert metrics["advisory_semantic_repeat"] >= 1


@pytest.mark.asyncio
async def test_shadow_mode_never_returns_a_nudge() -> None:
    scenario = _scenarios()["nudge"]
    engine = CommandKevEngine(ServeConfig(backend="heuristic", mode="shadow"))
    try:
        for _ in range(3):
            res = await engine.score_spans(
                ScoreSpansRequest(
                    session_id="shadow-nudge",
                    intent=scenario["intent"],
                    raw_text=scenario["raw_text"],
                    source_type=scenario["source_type"],
                    token_budget=scenario["token_budget"],
                    tool_name=scenario["tool_name"],
                    is_error=scenario["is_error"],
                )
            )
            assert res.advisory is None
        assert engine.metrics()["advisory_semantic_repeat"] == 0
    finally:
        engine.close()
