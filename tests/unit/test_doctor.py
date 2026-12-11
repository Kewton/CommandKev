"""Unit and integration-style tests for the offline-first `kev doctor` (#31)."""

from __future__ import annotations

import argparse
import contextlib
import json
import socket
import threading
import urllib.request
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

import commandkev.doctor as doctor
from commandkev.doctor import Check

HEALTH_PAYLOAD = {
    "status": "ok",
    "version": "0.2.0",
    "backend": "mlx",
    "mode": "active",
    "loaded_heads": [],
    "active_sessions": 2,
    "backbone_id": "Qwen/Qwen3-0.6B-Base",
}


def _args(**overrides) -> argparse.Namespace:
    values = {"host": "127.0.0.1", "port": 8081, "online": False}
    values.update(overrides)
    return argparse.Namespace(**values)


def _mlx_info(
    *,
    available: bool = True,
    metal: bool = True,
    missing: list[str] | None = None,
    error: str | None = None,
) -> dict:
    return {
        "available": available,
        "metal": metal,
        "missing": missing if missing is not None else [],
        "error": error,
    }


def _torch_info(**overrides) -> dict:
    info = {
        "available": True,
        "cuda": False,
        "mps": False,
        "device_name": None,
        "compute_capability": None,
        "bf16_native": False,
        "error": None,
    }
    info.update(overrides)
    return info


def _patch_checks(monkeypatch: pytest.MonkeyPatch, statuses: dict[str, str]) -> None:
    def make(check_id: str):
        status = statuses.get(check_id, "ok")

        def fake(*args, **kwargs) -> Check:
            return Check(check_id, check_id, status, "detail", None)

        return fake

    monkeypatch.setattr(doctor, "_check_python", make("python"))
    monkeypatch.setattr(doctor, "_check_inference_backend", make("inference"))
    monkeypatch.setattr(doctor, "_check_server_packages", make("server"))
    monkeypatch.setattr(doctor, "_check_presets_and_cache", make("presets"))
    monkeypatch.setattr(doctor, "_check_port_and_server", make("port"))
    monkeypatch.setattr(doctor, "_check_hook", make("hook"))
    monkeypatch.setattr(doctor, "_check_network", make("network"))
    monkeypatch.setattr(
        doctor,
        "_check_offline",
        lambda: Check("network", "network", "ok", "Offline (default).", None),
    )


def _prepare_offline_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Point every state/cache path at ``tmp_path`` and stay offline."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("COMMANDKEV_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("COMMANDKEV_CACHE_DIR", str(tmp_path / "kev-cache"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf-home"))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)


def _make_hf_cache(root: Path, repo_id: str, revision: str = "abc123") -> Path:
    """Create the on-disk HF snapshot layout needed by ``is_hf_repo_cached``."""
    repo_dir = root / f"models--{repo_id.replace('/', '--')}"
    snapshot = repo_dir / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    refs = repo_dir / "refs"
    refs.mkdir()
    (refs / "main").write_text(revision, encoding="utf-8")
    return repo_dir


def _write_hook_status(path: Path, **overrides) -> None:
    payload = {
        "schema_version": 1,
        "status": "ok",
        "base_url": "http://127.0.0.1:8081",
        "consecutive_failures": 0,
        "last_ok_at": "2026-12-11T00:00:00Z",
        "last_error_at": None,
        "last_error": None,
        "updated_at": "2026-12-11T00:00:00Z",
    }
    payload.update(overrides)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.mark.parametrize(
    ("statuses", "expected_status", "expected_exit"),
    [
        ({}, "ok", 0),
        ({"inference": "warn"}, "warn", 0),
        ({"hook": "warn", "presets": "warn"}, "warn", 0),
        ({"server": "fail"}, "fail", 1),
        ({"python": "fail", "inference": "warn"}, "fail", 1),
    ],
)
def test_cmd_doctor_exit_code_follows_worst_check(
    monkeypatch: pytest.MonkeyPatch,
    statuses: dict[str, str],
    expected_status: str,
    expected_exit: int,
) -> None:
    _patch_checks(monkeypatch, statuses)

    result = doctor.cmd_doctor(_args())

    assert result.exit_code == expected_exit
    assert result.summary["status"] == expected_status
    assert result.summary["command"] == "doctor"
    assert [check["id"] for check in result.summary["checks"]] == [
        "python",
        "inference",
        "server",
        "presets",
        "port",
        "hook",
        "network",
    ]


def test_cmd_doctor_default_output_is_human_readable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_checks(monkeypatch, {"inference": "warn"})

    result = doctor.cmd_doctor(_args())

    assert result.text is not None
    assert "CommandKev doctor" in result.text
    assert "[warn]" in result.text
    assert "Result: warn" in result.text


def test_cmd_doctor_summary_round_trips_through_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _patch_checks(monkeypatch, {})
    result = doctor.cmd_doctor(_args())

    encoded = json.dumps(result.summary, ensure_ascii=False)
    target = tmp_path / "doctor.json"
    target.write_text(encoded, encoding="utf-8")

    assert json.loads(target.read_text(encoding="utf-8")) == result.summary


def test_cmd_doctor_offline_never_touches_the_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_checks(monkeypatch, {})

    def fail() -> Check:
        raise AssertionError("network must not be probed without --online")

    monkeypatch.setattr(doctor, "_check_network", fail)

    result = doctor.cmd_doctor(_args(online=False))

    assert result.summary["online"] is False
    network = next(c for c in result.summary["checks"] if c["id"] == "network")
    assert "Offline" in network["detail"]


def test_cmd_doctor_online_runs_the_network_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_checks(monkeypatch, {})
    monkeypatch.setattr(
        doctor,
        "_check_network",
        lambda: Check("network", "Network", "warn", "half reachable", None),
    )

    result = doctor.cmd_doctor(_args(online=True))

    assert result.summary["online"] is True
    network = next(c for c in result.summary["checks"] if c["id"] == "network")
    assert network["status"] == "warn"


def test_register_subparser_wires_flags_and_defaults() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="subcommand", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true")
    common.add_argument("--result-json", default=None)
    doctor.register_subparser(sub, common)

    defaults = parser.parse_args(["doctor"])
    assert defaults.host == "127.0.0.1"
    assert defaults.port == 8081
    assert defaults.online is False
    assert defaults.json is False
    assert defaults.result_json is None

    overridden = parser.parse_args(
        ["doctor", "--host", "0.0.0.0", "--port", "9000", "--online", "--json"]
    )
    assert overridden.host == "0.0.0.0"
    assert overridden.port == 9000
    assert overridden.online is True
    assert overridden.json is True


def test_overall_status_prefers_fail_then_warn() -> None:
    assert (
        doctor._overall_status([Check("a", "a", "ok", ""), Check("b", "b", "warn", "")]) == "warn"
    )
    assert (
        doctor._overall_status([Check("a", "a", "warn", ""), Check("b", "b", "fail", "")]) == "fail"
    )
    assert doctor._overall_status([Check("a", "a", "ok", "")]) == "ok"


def test_python_check_fails_below_311(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor.sys, "version_info", (3, 10, 6))

    check = doctor._check_python()

    assert check.status == "fail"
    assert "3.11" in (check.detail or "") + (check.hint or "")


def test_server_packages_missing_is_a_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "_module_present", lambda name: name != "fastapi")

    check = doctor._check_server_packages()

    assert check.status == "fail"
    assert "fastapi" in check.detail
    assert check.hint is not None
    assert "commandkev[" in check.hint


def test_server_packages_present_is_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "_module_present", lambda name: True)

    check = doctor._check_server_packages()

    assert check.status == "ok"
    assert "fastapi" in check.detail
    assert "uvicorn" in check.detail


def test_server_package_names_come_from_deps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "SERVER_PACKAGES", ["custom-server-package"])
    monkeypatch.setattr(doctor, "_module_present", lambda name: False)

    check = doctor._check_server_packages()

    assert "custom-server-package" in check.detail


def test_probe_mlx_reports_which_package_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(doctor, "_module_present", lambda name: name == "mlx")

    info = doctor._probe_mlx()

    assert info["available"] is False
    assert info["missing"] == ["mlx_lm"]
    assert "mlx_lm" in info["error"]


def test_inference_apple_silicon_mlx_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(doctor, "_probe_mlx", lambda: _mlx_info())

    def fail() -> dict:
        raise AssertionError("torch must not be probed when MLX is ready")

    monkeypatch.setattr(doctor, "_probe_torch", fail)

    check = doctor._check_inference_backend()

    assert check.status == "ok"
    assert "Metal" in check.detail


def test_inference_apple_silicon_metal_failure_warns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(doctor, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(
        doctor,
        "_probe_mlx",
        lambda: _mlx_info(available=True, metal=False, error="RuntimeError: no Metal"),
    )

    check = doctor._check_inference_backend()

    assert check.status == "warn"
    assert "Metal" in check.detail


def test_inference_apple_without_mlx_needs_mps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(
        doctor,
        "_probe_mlx",
        lambda: _mlx_info(available=False, metal=False, missing=["mlx", "mlx_lm"]),
    )
    monkeypatch.setattr(doctor, "_probe_torch", lambda: _torch_info(mps=True))
    monkeypatch.setattr(doctor, "_module_present", lambda name: True)

    check = doctor._check_inference_backend()

    assert check.status == "ok"
    assert "MPS" in check.detail
    assert check.hint is not None
    assert "commandkev[" in check.hint


def test_inference_apple_without_mlx_or_mps_warns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(doctor, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(
        doctor,
        "_probe_mlx",
        lambda: _mlx_info(available=False, metal=False, missing=["mlx", "mlx_lm"]),
    )
    monkeypatch.setattr(doctor, "_probe_torch", lambda: _torch_info(mps=False))
    monkeypatch.setattr(doctor, "_module_present", lambda name: True)

    check = doctor._check_inference_backend()

    assert check.status == "warn"
    assert "timeout_ms=300" in check.detail
    assert check.hint is not None


def test_inference_reports_missing_mlx_lm_wording(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(
        doctor,
        "_probe_mlx",
        lambda: _mlx_info(available=False, metal=False, missing=["mlx_lm"]),
    )
    monkeypatch.setattr(doctor, "_probe_torch", lambda: _torch_info(mps=True))
    monkeypatch.setattr(doctor, "_module_present", lambda name: True)

    check = doctor._check_inference_backend()

    assert check.status == "ok"
    assert "mlx-lm is missing" in check.detail


def test_inference_cpu_only_warns_about_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "is_apple_silicon", lambda: False)
    monkeypatch.setattr(doctor, "_probe_torch", lambda: _torch_info())
    monkeypatch.setattr(doctor, "_module_present", lambda name: True)

    check = doctor._check_inference_backend()

    assert check.status == "warn"
    assert "timeout_ms=300" in check.detail
    assert "qwen3-0.6b" in check.detail
    assert "HeuristicBackend" in check.detail
    assert check.hint is not None


def test_inference_cuda_below_sm80_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "is_apple_silicon", lambda: False)
    monkeypatch.setattr(
        doctor,
        "_probe_torch",
        lambda: _torch_info(
            cuda=True,
            device_name="Tesla T4",
            compute_capability=(7, 5),
            bf16_native=False,
        ),
    )
    monkeypatch.setattr(doctor, "_module_present", lambda name: True)

    check = doctor._check_inference_backend()

    assert check.status == "warn"
    assert "7.5" in check.detail
    assert "float16" in check.detail


def test_inference_cuda_sm80_is_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "is_apple_silicon", lambda: False)
    monkeypatch.setattr(
        doctor,
        "_probe_torch",
        lambda: _torch_info(
            cuda=True,
            device_name="NVIDIA A10G",
            compute_capability=(8, 6),
            bf16_native=True,
        ),
    )
    monkeypatch.setattr(doctor, "_module_present", lambda name: True)

    check = doctor._check_inference_backend()

    assert check.status == "ok"
    assert "A10G" in check.detail


def test_inference_torch_without_transformers_warns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(doctor, "is_apple_silicon", lambda: False)
    monkeypatch.setattr(doctor, "_probe_torch", lambda: _torch_info())
    monkeypatch.setattr(doctor, "_module_present", lambda name: name != "transformers")

    check = doctor._check_inference_backend()

    assert check.status == "warn"
    assert "transformers" in check.detail


def test_inference_without_any_accelerator_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "is_apple_silicon", lambda: False)
    monkeypatch.setattr(
        doctor,
        "_probe_torch",
        lambda: _torch_info(available=False, error="ModuleNotFoundError: torch"),
    )

    check = doctor._check_inference_backend()

    assert check.status == "warn"
    assert "heuristic" in check.detail
    assert check.hint is not None


def test_inference_reports_non_module_import_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "is_apple_silicon", lambda: False)
    monkeypatch.setattr(
        doctor,
        "_probe_torch",
        lambda: _torch_info(available=False, error="OSError: libtorch missing"),
    )

    check = doctor._check_inference_backend()

    assert check.status == "warn"
    assert "torch failed to import" in check.detail
    assert "libtorch missing" in check.detail


def test_presets_check_reports_verified_preset_and_empty_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _prepare_offline_env(monkeypatch, tmp_path)
    spec = SimpleNamespace(name="qwen3-0.6b", backbone_id="Qwen/Qwen3-0.6B-Base")
    monkeypatch.setattr(doctor.presets, "list_presets", lambda: [spec])
    monkeypatch.setattr(
        doctor.presets, "find_verified_preset", lambda *args, **kwargs: Path("preset")
    )

    check = doctor._check_presets_and_cache()

    assert check.status == "ok"
    assert "qwen3-0.6b" in check.detail
    assert "no base model" in check.detail
    assert check.hint is None


def test_presets_check_suggests_pull_when_nothing_is_verified(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _prepare_offline_env(monkeypatch, tmp_path)
    spec = SimpleNamespace(name="qwen3-0.6b", backbone_id="Qwen/Qwen3-0.6B-Base")
    monkeypatch.setattr(doctor.presets, "list_presets", lambda: [spec])
    monkeypatch.setattr(doctor.presets, "find_verified_preset", lambda *args, **kwargs: None)

    check = doctor._check_presets_and_cache()

    assert check.status == "ok"
    assert "No verified presets" in check.detail
    assert check.hint == "kev pull qwen3-0.6b"


def test_presets_check_reflects_hf_home_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _prepare_offline_env(monkeypatch, tmp_path)
    _make_hf_cache(tmp_path / "hf-home" / "hub", "org/home-model")
    monkeypatch.setattr(
        doctor.presets,
        "list_presets",
        lambda: [
            SimpleNamespace(name="home", backbone_id="org/home-model"),
            SimpleNamespace(name="absent", backbone_id="org/absent"),
        ],
    )

    check = doctor._check_presets_and_cache()

    assert "base model cached locally: org/home-model" in check.detail
    assert "org/absent" not in check.detail


def test_presets_check_prefers_hf_hub_cache_over_hf_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _prepare_offline_env(monkeypatch, tmp_path)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub-cache"))
    _make_hf_cache(tmp_path / "hf-home" / "hub", "org/home-model")
    _make_hf_cache(tmp_path / "hub-cache", "org/hub-model")
    monkeypatch.setattr(
        doctor.presets,
        "list_presets",
        lambda: [
            SimpleNamespace(name="home", backbone_id="org/home-model"),
            SimpleNamespace(name="hub", backbone_id="org/hub-model"),
        ],
    )

    check = doctor._check_presets_and_cache()

    assert "org/hub-model" in check.detail
    assert "org/home-model" not in check.detail


def _prepare_hook_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("COMMANDKEV_STATE_DIR", str(tmp_path / "state"))
    return doctor.hook_status.hook_last_status_path()


@pytest.mark.parametrize("case", ["missing", "ok", "consecutive_failures"])
def test_hook_check_reads_real_hook_status_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, case: str
) -> None:
    status_path = _prepare_hook_env(monkeypatch, tmp_path)
    if case == "ok":
        _write_hook_status(status_path)
    elif case == "consecutive_failures":
        _write_hook_status(
            status_path,
            status="unreachable",
            consecutive_failures=3,
            last_ok_at=None,
            last_error_at="2026-12-11T00:01:00Z",
            last_error="Connection refused",
        )

    check = doctor._check_hook()

    if case == "missing":
        assert check.status == "ok"
        assert "No CommandKev hook status recorded yet." in check.detail
    elif case == "ok":
        assert check.status == "ok"
        assert "2026-12-11T00:00:00Z" in check.detail
    else:
        assert check.status == "warn"
        assert "3 consecutive failures" in check.detail
        assert check.hint == "kev up --preset qwen3-0.6b"


FULL_HANDLER_SCENARIOS = [
    pytest.param(
        True,
        _mlx_info(),
        _torch_info(),
        {},
        "ok",
        "ok",
        False,
        id="mlx",
    ),
    pytest.param(
        False,
        None,
        _torch_info(
            cuda=True,
            device_name="NVIDIA A10G",
            compute_capability=(8, 6),
            bf16_native=True,
        ),
        {},
        "ok",
        "ok",
        False,
        id="cuda",
    ),
    pytest.param(
        False,
        None,
        _torch_info(),
        {},
        "warn",
        "warn",
        True,
        id="cpu-only",
    ),
    pytest.param(
        True,
        _mlx_info(),
        _torch_info(),
        {"fastapi": False, "uvicorn": False},
        "fail",
        "ok",
        False,
        id="server-extra-missing",
    ),
]


@pytest.mark.parametrize(
    (
        "apple_silicon",
        "mlx_info",
        "torch_info",
        "presence",
        "expected_overall",
        "expected_inference",
        "expect_hint",
    ),
    FULL_HANDLER_SCENARIOS,
)
def test_cmd_doctor_runs_all_real_checks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    apple_silicon: bool,
    mlx_info: dict | None,
    torch_info: dict,
    presence: dict[str, bool],
    expected_overall: str,
    expected_inference: str,
    expect_hint: bool,
) -> None:
    _prepare_offline_env(monkeypatch, tmp_path)
    monkeypatch.setattr(doctor, "is_apple_silicon", lambda: apple_silicon)
    monkeypatch.setattr(doctor, "_probe_mlx", lambda: mlx_info or _mlx_info())
    monkeypatch.setattr(doctor, "_probe_torch", lambda: torch_info)
    monkeypatch.setattr(doctor, "_module_present", lambda name: presence.get(name, True))

    result = doctor.cmd_doctor(_args(host="127.0.0.1", port=0))

    assert result.summary["status"] == expected_overall
    assert result.exit_code == (1 if expected_overall == "fail" else 0)
    checks = {check["id"]: check for check in result.summary["checks"]}
    assert set(checks) == {"python", "inference", "server", "presets", "port", "hook", "network"}
    assert checks["inference"]["status"] == expected_inference
    assert bool(checks["inference"]["hint"]) is expect_hint
    assert checks["python"]["status"] == "ok"
    assert checks["presets"]["status"] == "ok"
    assert checks["port"]["status"] == "ok"
    assert checks["hook"]["status"] == "ok"
    assert checks["network"]["status"] == "ok"
    if expected_overall == "fail":
        assert checks["server"]["status"] == "fail"
        assert checks["server"]["hint"] is not None
        assert "commandkev[" in checks["server"]["hint"]
    else:
        assert checks["server"]["status"] == "ok"


def test_cmd_doctor_offline_makes_no_external_urlopen(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _prepare_offline_env(monkeypatch, tmp_path)
    monkeypatch.setattr(doctor, "is_apple_silicon", lambda: False)
    monkeypatch.setattr(doctor, "_probe_torch", lambda: _torch_info())
    monkeypatch.setattr(doctor, "_module_present", lambda name: True)
    calls: list[str] = []
    real_urlopen = urllib.request.urlopen

    def guarded(target, *args, **kwargs):
        url = target.full_url if isinstance(target, urllib.request.Request) else str(target)
        calls.append(url)
        return real_urlopen(target, *args, **kwargs)

    monkeypatch.setattr(urllib.request, "urlopen", guarded)

    result = doctor.cmd_doctor(_args(port=0))

    assert result.summary["online"] is False
    assert all("github.com" not in url and "huggingface.co" not in url for url in calls)


def test_json_output_and_result_json_file_match(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _prepare_offline_env(monkeypatch, tmp_path)
    monkeypatch.setattr(doctor, "is_apple_silicon", lambda: False)
    monkeypatch.setattr(doctor, "_probe_torch", lambda: _torch_info())
    monkeypatch.setattr(doctor, "_module_present", lambda name: True)
    from commandkev.cli import _write_result_json

    result = doctor.cmd_doctor(_args(port=0))
    target = tmp_path / "doctor-result.json"
    _write_result_json(target, result.summary)

    stdout_payload = json.dumps(result.summary, indent=2, ensure_ascii=False)
    assert json.loads(target.read_text(encoding="utf-8")) == json.loads(stdout_payload)
    assert result.text is not None


@contextlib.contextmanager
def _json_server(payload: dict, status: int = 200) -> Iterator[SimpleNamespace]:
    paths: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - http.server naming
            paths.append(self.path)
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_HEAD(self) -> None:  # noqa: N802 - http.server naming
            paths.append(self.path)
            self.send_response(status)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, format, *args) -> None:  # noqa: A002 - base signature
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield SimpleNamespace(port=int(server.server_address[1]), paths=paths)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_port_check_detects_running_server_via_loopback() -> None:
    with _json_server(HEALTH_PAYLOAD) as server:
        check = doctor._check_port_and_server("0.0.0.0", server.port)

    assert check.status == "ok"
    assert "/v1/kev/health" in server.paths
    assert f"127.0.0.1:{server.port}" in check.detail
    assert "backend=mlx" in check.detail
    assert "mode=active" in check.detail
    assert "Qwen/Qwen3-0.6B-Base" in check.detail
    assert "active_sessions=2" in check.detail


def test_port_check_warns_when_another_service_holds_the_port() -> None:
    with _json_server({"hello": "world"}) as server:
        check = doctor._check_port_and_server("127.0.0.1", server.port)

    assert check.status == "warn"
    assert "non-CommandKev" in check.detail


def test_port_check_reports_free_port() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])

    check = doctor._check_port_and_server("127.0.0.1", port)

    assert check.status == "ok"
    assert "free" in check.detail


def test_port_check_warns_when_a_non_http_listener_holds_the_port() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = int(listener.getsockname()[1])

        check = doctor._check_port_and_server("127.0.0.1", port)

    assert check.status == "warn"
    assert "already in use" in check.detail


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("::1", "[::1]"),
        ("[::1]", "[::1]"),
        ("127.0.0.1", "127.0.0.1"),
        ("localhost", "localhost"),
    ],
)
def test_url_host_brackets_ipv6(host: str, expected: str) -> None:
    assert doctor._url_host(host) == expected


def test_probe_health_brackets_ipv6_and_bypasses_proxies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict = {}

    class FakeOpener:
        def open(self, request, timeout=None):
            captured["url"] = request.full_url
            captured["timeout"] = timeout
            raise OSError("stop")

    def fake_build_opener(*handlers):
        captured["handlers"] = handlers
        return FakeOpener()

    monkeypatch.setattr(doctor.urllib.request, "build_opener", fake_build_opener)

    assert doctor._probe_health("::1", 8081) is None
    assert captured["url"] == "http://[::1]:8081/v1/kev/health"
    assert captured["timeout"] == doctor.PROBE_TIMEOUT_S
    handler = captured["handlers"][0]
    assert isinstance(handler, urllib.request.ProxyHandler)
    assert handler.proxies == {}


def test_port_is_free_uses_getaddrinfo_family(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded: dict = {}

    class FakeSock:
        def __init__(self, family, socktype, proto):
            recorded["family"] = family

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def bind(self, sockaddr):
            recorded["sockaddr"] = sockaddr

    monkeypatch.setattr(
        doctor.socket,
        "getaddrinfo",
        lambda *args, **kwargs: [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", 8081, 0, 0))],
    )
    monkeypatch.setattr(doctor.socket, "socket", FakeSock)

    assert doctor._port_is_free("::1", 8081) is True
    assert recorded["family"] == socket.AF_INET6
    assert recorded["sockaddr"][0] == "::1"


def test_head_ok_returns_true_for_2xx() -> None:
    with _json_server({}, status=200) as server:
        assert doctor._head_ok(f"http://127.0.0.1:{server.port}/") is True


def test_head_ok_returns_false_for_4xx() -> None:
    with _json_server({}, status=404) as server:
        assert doctor._head_ok(f"http://127.0.0.1:{server.port}/") is False


def test_head_ok_returns_false_on_exception() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])

    assert doctor._head_ok(f"http://127.0.0.1:{port}/", timeout=0.5) is False


def test_network_check_ok_when_both_targets_are_reachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(doctor, "_head_ok", lambda url: True)

    check = doctor._check_network()

    assert check.status == "ok"
    assert "GitHub Releases: reachable" in check.detail
    assert "Hugging Face Hub: reachable" in check.detail


def test_network_check_fails_when_a_target_is_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(doctor, "_head_ok", lambda url: "huggingface.co" not in url)

    check = doctor._check_network()

    assert check.status == "fail"
    assert "Hugging Face Hub: unreachable" in check.detail
