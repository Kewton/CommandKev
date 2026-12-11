"""Unit tests for the offline-first `kev doctor` diagnostics (#31)."""

from __future__ import annotations

import argparse
import contextlib
import json
import socket
import threading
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


def test_inference_apple_silicon_mlx_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(
        doctor,
        "_probe_mlx",
        lambda: {"available": True, "metal": True, "error": None},
    )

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
        lambda: {"available": True, "metal": False, "error": "RuntimeError: no Metal"},
    )

    check = doctor._check_inference_backend()

    assert check.status == "warn"
    assert "Metal" in check.detail


def test_inference_cpu_only_warns_about_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "is_apple_silicon", lambda: False)
    monkeypatch.setattr(
        doctor,
        "_probe_torch",
        lambda: {
            "available": True,
            "cuda": False,
            "device_name": None,
            "compute_capability": None,
            "bf16_native": False,
            "error": None,
        },
    )
    monkeypatch.setattr(doctor, "_module_present", lambda name: True)

    check = doctor._check_inference_backend()

    assert check.status == "warn"
    assert "timeout_ms=300" in check.detail
    assert "qwen3-0.6b" in check.detail
    assert "HeuristicBackend" in check.detail


def test_inference_cuda_below_sm80_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "is_apple_silicon", lambda: False)
    monkeypatch.setattr(
        doctor,
        "_probe_torch",
        lambda: {
            "available": True,
            "cuda": True,
            "device_name": "Tesla T4",
            "compute_capability": (7, 5),
            "bf16_native": False,
            "error": None,
        },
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
        lambda: {
            "available": True,
            "cuda": True,
            "device_name": "NVIDIA A10G",
            "compute_capability": (8, 6),
            "bf16_native": True,
            "error": None,
        },
    )
    monkeypatch.setattr(doctor, "_module_present", lambda name: True)

    check = doctor._check_inference_backend()

    assert check.status == "ok"
    assert "A10G" in check.detail


def test_inference_torch_without_transformers_warns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(doctor, "is_apple_silicon", lambda: False)
    monkeypatch.setattr(
        doctor,
        "_probe_torch",
        lambda: {
            "available": True,
            "cuda": False,
            "device_name": None,
            "compute_capability": None,
            "bf16_native": False,
            "error": None,
        },
    )
    monkeypatch.setattr(doctor, "_module_present", lambda name: name != "transformers")

    check = doctor._check_inference_backend()

    assert check.status == "warn"
    assert "transformers" in check.detail


def test_inference_without_any_accelerator_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "is_apple_silicon", lambda: False)
    monkeypatch.setattr(
        doctor,
        "_probe_torch",
        lambda: {
            "available": False,
            "cuda": False,
            "device_name": None,
            "compute_capability": None,
            "bf16_native": False,
            "error": "ModuleNotFoundError: torch",
        },
    )

    check = doctor._check_inference_backend()

    assert check.status == "warn"
    assert "heuristic" in check.detail
    assert check.hint is not None


def test_presets_check_reports_verified_and_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = SimpleNamespace(name="qwen3-0.6b", backbone_id="Qwen/Qwen3-0.6B-Base")
    monkeypatch.setattr(doctor.presets, "list_presets", lambda: [spec])
    monkeypatch.setattr(
        doctor.presets, "find_verified_preset", lambda *args, **kwargs: Path("preset")
    )
    monkeypatch.setattr(doctor.paths, "is_hf_repo_cached", lambda repo: True)

    check = doctor._check_presets_and_cache()

    assert check.status == "ok"
    assert "qwen3-0.6b" in check.detail
    assert "Qwen/Qwen3-0.6B-Base" in check.detail
    assert check.hint is None


def test_presets_check_suggests_pull_when_nothing_is_verified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = SimpleNamespace(name="qwen3-0.6b", backbone_id="Qwen/Qwen3-0.6B-Base")
    monkeypatch.setattr(doctor.presets, "list_presets", lambda: [spec])
    monkeypatch.setattr(doctor.presets, "find_verified_preset", lambda *args, **kwargs: None)
    monkeypatch.setattr(doctor.paths, "is_hf_repo_cached", lambda repo: False)

    check = doctor._check_presets_and_cache()

    assert check.status == "ok"
    assert "No verified presets" in check.detail
    assert check.hint == "kev pull qwen3-0.6b"


def test_hook_check_without_status_file_is_informational(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        doctor.hook_status, "find_claude_code_hook_settings", lambda project_dir: []
    )
    monkeypatch.setattr(doctor.hook_status, "read_hook_status", lambda: None)
    monkeypatch.setattr(
        doctor.hook_status,
        "summarize_hook_status",
        lambda status: {
            "level": "unknown",
            "message": "No CommandKev hook status recorded yet.",
            "hint": None,
        },
    )

    check = doctor._check_hook()

    assert check.status == "ok"
    assert "No CommandKev hook" in check.detail


def test_hook_check_reports_ok_status(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        doctor.hook_status,
        "find_claude_code_hook_settings",
        lambda project_dir: [Path("settings.json")],
    )
    monkeypatch.setattr(doctor.hook_status, "read_hook_status", lambda: object())
    monkeypatch.setattr(
        doctor.hook_status,
        "summarize_hook_status",
        lambda status: {"level": "ok", "message": "Hook is reachable.", "hint": None},
    )

    check = doctor._check_hook()

    assert check.status == "ok"
    assert "registered in 1" in check.detail


def test_hook_check_warns_on_consecutive_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        doctor.hook_status, "find_claude_code_hook_settings", lambda project_dir: []
    )
    monkeypatch.setattr(doctor.hook_status, "read_hook_status", lambda: object())
    monkeypatch.setattr(
        doctor.hook_status,
        "summarize_hook_status",
        lambda status: {
            "level": "warn",
            "message": "hook unreachable (4 consecutive failures)",
            "hint": "kev up --preset qwen3-0.6b",
        },
    )

    check = doctor._check_hook()

    assert check.status == "warn"
    assert check.hint == "kev up --preset qwen3-0.6b"


@contextlib.contextmanager
def _json_server(payload: dict) -> Iterator[int]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - http.server naming
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args) -> None:  # noqa: A002 - base signature
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield int(server.server_address[1])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_port_check_detects_running_server_via_loopback() -> None:
    with _json_server(HEALTH_PAYLOAD) as port:
        check = doctor._check_port_and_server("0.0.0.0", port)

    assert check.status == "ok"
    assert "mlx" in check.detail
    assert "Qwen/Qwen3-0.6B-Base" in check.detail
    assert "active_sessions=2" in check.detail


def test_port_check_warns_when_another_service_holds_the_port() -> None:
    with _json_server({"hello": "world"}) as port:
        check = doctor._check_port_and_server("127.0.0.1", port)

    assert check.status == "warn"
    assert "non-CommandKev" in check.detail


def test_port_check_reports_free_port() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])

    check = doctor._check_port_and_server("127.0.0.1", port)

    assert check.status == "ok"
    assert "free" in check.detail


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
