"""Static checks that pin the release and packaging workflows (#38)."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
GUI_STATIC = REPO_ROOT / "src" / "commandkev" / "gui" / "static"

WHEEL_BUNDLE_TOKENS = [
    "zipfile",
    "commandkev/gui/static/",
    "commandkev/resources/configs/",
    "commandkev/gui/static/i18n.js",
    "commandkev/gui/static/scenarios.js",
    "commandkev/gui/static/ui.js",
    "commandkev/gui/static/views_ops.js",
    "commandkev/gui/static/views_lab.js",
    "commandkev/resources/hooks/kev_hook.py",
    "/workspace/",
    ".safetensors",
    ".npz",
    ".jsonl",
]

BUNDLED_FILES = [
    "commandkev/gui/static/index.html",
    "commandkev/gui/static/app.js",
    "commandkev/gui/static/style.css",
    "commandkev/gui/static/i18n.js",
    "commandkev/gui/static/scenarios.js",
    "commandkev/gui/static/ui.js",
    "commandkev/gui/static/views_ops.js",
    "commandkev/gui/static/views_lab.js",
    "commandkev/resources/configs/heuristic.yaml",
    "commandkev/resources/hooks/kev_hook.py",
]

WHEEL_VERIFY_STEPS = [
    ("ci.yml", "wheel"),
    ("release.yml", "build"),
]


def _load(name: str) -> dict[str, Any]:
    data = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    assert isinstance(data, dict), name
    return data


def _triggers(workflow: dict[str, Any]) -> dict[str, Any]:
    # PyYAML resolves the unquoted `on` key to the boolean True (YAML 1.1).
    triggers = workflow.get("on", workflow.get(True))
    assert isinstance(triggers, dict)
    return triggers


def _step_names(job: dict[str, Any]) -> list[str]:
    return [str(step.get("name", "")) for step in job.get("steps", [])]


def _job_run_text(job: dict[str, Any]) -> str:
    return "\n".join(str(step.get("run", "")) for step in job.get("steps", []))


def _pypi_publish_steps(job: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        step
        for step in job.get("steps", [])
        if str(step.get("uses", "")).startswith("pypa/gh-action-pypi-publish@")
    ]


def test_release_triggers_are_release_and_workflow_dispatch_only() -> None:
    triggers = _triggers(_load("release.yml"))
    assert set(triggers) == {"release", "workflow_dispatch"}
    assert triggers["release"] == {"types": ["published"]}
    assert "push" not in triggers


def test_release_jobs_form_build_then_smoke_then_publish() -> None:
    jobs = _load("release.yml")["jobs"]
    assert set(jobs) == {"build", "smoke", "publish-pypi", "publish-testpypi"}
    assert jobs["smoke"]["needs"] == "build"
    assert jobs["publish-pypi"]["needs"] == "smoke"
    assert jobs["publish-testpypi"]["needs"] == "smoke"


def test_only_publish_jobs_may_write_id_token() -> None:
    workflow = _load("release.yml")
    assert workflow["permissions"] == {"contents": "read"}
    for job_id, job in workflow["jobs"].items():
        permissions = job.get("permissions")
        if job_id.startswith("publish"):
            assert permissions == {"id-token": "write"}, job_id
        else:
            assert permissions in (None, {"contents": "read"}), job_id


def test_publish_jobs_use_trusted_publishing_and_expected_environments() -> None:
    jobs = _load("release.yml")["jobs"]

    pypi = jobs["publish-pypi"]
    assert pypi["environment"]["name"] == "pypi"
    assert pypi["if"] == "github.event_name == 'release'"
    pypi_steps = _pypi_publish_steps(pypi)
    assert len(pypi_steps) == 1
    assert "repository-url" not in pypi_steps[0]["with"]

    testpypi = jobs["publish-testpypi"]
    assert testpypi["environment"]["name"] == "testpypi"
    assert testpypi["if"] == "github.event_name == 'workflow_dispatch'"
    testpypi_steps = _pypi_publish_steps(testpypi)
    assert len(testpypi_steps) == 1
    assert testpypi_steps[0]["with"]["repository-url"] == "https://test.pypi.org/legacy/"


def test_release_checks_version_consistency_before_building() -> None:
    build = _load("release.yml")["jobs"]["build"]
    names = _step_names(build)
    version = names.index("Verify version consistency")
    build_step = names.index("Build distributions")
    verify = names.index("Verify wheel contents")
    assert version < build_step < verify

    version_step = build["steps"][version]
    assert version_step["env"]["EVENT_NAME"] == "${{ github.event_name }}"
    assert "tag_name" in version_step["env"]["RELEASE_TAG"]
    run_text = str(version_step["run"])
    for token in ("pyproject.toml", "__version__", "EVENT_NAME", "RELEASE_TAG"):
        assert token in run_text
    assert "uv run --no-project" in run_text


def test_release_build_verifies_wheel_bundle() -> None:
    build_run = _job_run_text(_load("release.yml")["jobs"]["build"])
    assert "uv build" in build_run
    assert "uv run --no-project" in build_run
    for token in WHEEL_BUNDLE_TOKENS:
        assert token in build_run


def test_release_smoke_installs_the_wheel_outside_the_repository() -> None:
    smoke = _load("release.yml")["jobs"]["smoke"]
    uses = [str(step.get("uses", "")) for step in smoke["steps"]]
    assert not any(use.startswith("actions/checkout@") for use in uses)
    setup_uv = next(
        step
        for step in smoke["steps"]
        if str(step.get("uses", "")).startswith("astral-sh/setup-uv@")
    )
    assert "enable-cache" not in setup_uv.get("with", {})

    run_text = _job_run_text(smoke)
    assert "RUNNER_TEMP" in run_text
    assert 'cd "$work"' in run_text
    assert "--help" in run_text
    assert "pull --list" in run_text
    assert "importlib.resources" in run_text
    assert "[server]" in run_text
    assert "wheels=(" in run_text
    assert "kill -0" in run_text
    assert "Traceback" in run_text
    assert "/v1/kev/health" in run_text


def test_ci_builds_and_verifies_the_wheel_on_pull_requests() -> None:
    workflow = _load("ci.yml")
    assert "pull_request" in _triggers(workflow)

    jobs = workflow["jobs"]
    assert "lint-and-test" in jobs
    assert any("pytest" in str(step.get("run", "")) for step in jobs["lint-and-test"]["steps"])

    wheel_run = _job_run_text(jobs["wheel"])
    assert "uv build" in wheel_run
    assert "uv run --no-project" in wheel_run
    for token in WHEEL_BUNDLE_TOKENS:
        assert token in wheel_run


def _wheel_verify_script(workflow_name: str, job_id: str) -> str:
    steps = _load(workflow_name)["jobs"][job_id]["steps"]
    run = next(str(step["run"]) for step in steps if step.get("name") == "Verify wheel contents")
    match = re.search(r"<<'PY'\n(?P<script>.*?)\nPY\s*$", run, re.DOTALL)
    assert match is not None, workflow_name
    return match.group("script")


def _write_synthetic_dist(dist: Path, names: list[str]) -> None:
    dist.mkdir()
    with zipfile.ZipFile(dist / "commandkev-0.0.0-py3-none-any.whl", "w") as archive:
        for name in names:
            archive.writestr(name, "")
    with tarfile.open(dist / "commandkev-0.0.0.tar.gz", "w:gz"):
        pass


def _run_wheel_verify(root: Path, script: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )


def test_ci_and_release_run_the_same_wheel_verification_script() -> None:
    extracted = [_wheel_verify_script(workflow, job) for workflow, job in WHEEL_VERIFY_STEPS]
    assert extracted[0] == extracted[1]


def test_wheel_verification_requires_hooks_and_i18n_files() -> None:
    script = _wheel_verify_script("ci.yml", "wheel")
    for name in (
        "commandkev/gui/static/i18n.js",
        "commandkev/gui/static/scenarios.js",
        "commandkev/gui/static/ui.js",
        "commandkev/gui/static/views_ops.js",
        "commandkev/gui/static/views_lab.js",
        "commandkev/resources/hooks/kev_hook.py",
    ):
        assert f'"{name}"' in script
    assert "wheel is missing required bundled files" in script


def _required_entries(workflow: str, job: str) -> list[str]:
    script = _wheel_verify_script(workflow, job)
    match = re.search(r"^required = (\[.*?^\])", script, re.DOTALL | re.MULTILINE)
    assert match is not None, workflow
    entries = ast.literal_eval(match.group(1))
    assert isinstance(entries, list), workflow
    return entries


@pytest.mark.parametrize(("workflow", "job"), WHEEL_VERIFY_STEPS)
def test_wheel_verification_requires_every_bundled_gui_asset(workflow: str, job: str) -> None:
    required = _required_entries(workflow, job)
    bundled = {
        f"commandkev/gui/static/{path.name}"
        for path in GUI_STATIC.iterdir()
        if path.suffix in {".js", ".css", ".html"}
    }
    assert bundled, "expected GUI static assets"
    missing = sorted(bundled - set(required))
    assert not missing, f"{workflow} wheel verification does not require {missing}"


@pytest.mark.parametrize(("workflow", "job"), WHEEL_VERIFY_STEPS)
def test_wheel_verification_accepts_a_wheel_with_every_required_file(
    tmp_path: Path, workflow: str, job: str
) -> None:
    _write_synthetic_dist(tmp_path / "dist", BUNDLED_FILES)

    result = _run_wheel_verify(tmp_path, _wheel_verify_script(workflow, job))

    assert result.returncode == 0, result.stderr
    assert "wheel ok" in result.stdout


@pytest.mark.parametrize(("workflow", "job"), WHEEL_VERIFY_STEPS)
@pytest.mark.parametrize(
    "missing",
    [
        "commandkev/gui/static/i18n.js",
        "commandkev/gui/static/scenarios.js",
        "commandkev/gui/static/ui.js",
        "commandkev/gui/static/views_ops.js",
        "commandkev/gui/static/views_lab.js",
        "commandkev/resources/hooks/kev_hook.py",
    ],
)
def test_wheel_verification_rejects_a_wheel_missing_a_required_file(
    tmp_path: Path, workflow: str, job: str, missing: str
) -> None:
    names = [name for name in BUNDLED_FILES if name != missing]
    _write_synthetic_dist(tmp_path / "dist", names)

    result = _run_wheel_verify(tmp_path, _wheel_verify_script(workflow, job))

    assert result.returncode != 0
    assert missing in result.stderr
    assert "wheel is missing required bundled files" in result.stderr
