"""Environment diagnostics for ``kev doctor`` (offline by default).

The handler returns a :class:`~commandkev.cli_result.CliResult` so subcommand
registration (Issue #41) stays in ``cli.py``. Every probe is defensive: a broken
optional package or an unreachable port is reported as a check result instead of
raising, and the network is only touched with ``--online``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import socket
import sys
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import __version__, paths, presets, tls
from .cli_result import CliResult
from .deps import PACKAGE_EXTRAS, install_hint, is_apple_silicon
from .integrations import hook_status

MIN_PYTHON = (3, 11)
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8081
PROBE_TIMEOUT_S = 0.5
ONLINE_TIMEOUT_S = 5.0
GITHUB_RELEASES_URL = "https://github.com/Kewton/CommandKev/releases"
HUGGINGFACE_HUB_URL = "https://huggingface.co"
CPU_ONLY_DETAIL = (
    "CPU-only environment: with the default timeout_ms=300, qwen3-0.6b will likely "
    "exceed the budget and fall back to HeuristicBackend on every request. "
    "Prefer the 'heuristic' backend or raise timeout_ms."
)
CPU_ONLY_HINT = "Use kev serve --backend heuristic, or raise timeout_ms in the serve config"
SERVER_PACKAGES = [name for name, extra in PACKAGE_EXTRAS.items() if extra == "server"]


@dataclass(frozen=True)
class Check:
    """One diagnostic result: a stable id, severity, prose and optional fix hint."""

    id: str
    title: str
    status: str
    detail: str
    hint: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "status": self.status,
            "detail": self.detail,
            "hint": self.hint,
        }


def _module_present(name: str) -> bool:
    """Return whether ``name`` can be imported, without importing it."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _probe_mlx() -> dict[str, Any]:
    """Report MLX availability and whether a tiny Metal operation initializes."""
    missing = [name for name in ("mlx", "mlx_lm") if not _module_present(name)]
    if missing:
        return {
            "available": False,
            "metal": False,
            "missing": missing,
            "error": "missing " + ", ".join(missing),
        }
    try:
        import mlx.core as mx

        mx.eval(mx.array([0.0]))
    except Exception as exc:
        return {
            "available": True,
            "metal": False,
            "missing": [],
            "error": f"{type(exc).__name__}: {exc}",
        }
    return {"available": True, "metal": True, "missing": [], "error": None}


def _probe_torch() -> dict[str, Any]:
    """Report PyTorch availability, CUDA device details and native bf16 support."""
    info: dict[str, Any] = {
        "available": False,
        "cuda": False,
        "mps": False,
        "device_name": None,
        "compute_capability": None,
        "bf16_native": False,
        "error": None,
    }
    try:
        import torch
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
        return info
    info["available"] = True
    try:
        mps_backend = getattr(torch.backends, "mps", None)
        info["mps"] = bool(mps_backend is not None and mps_backend.is_available())
    except Exception:
        info["mps"] = False
    try:
        if not torch.cuda.is_available():
            return info
        info["cuda"] = True
        try:
            info["device_name"] = torch.cuda.get_device_name(0)
        except Exception:
            info["device_name"] = None
        try:
            info["compute_capability"] = tuple(
                int(part) for part in torch.cuda.get_device_capability(0)
            )
        except Exception:
            info["compute_capability"] = None
        capability = info["compute_capability"]
        # ROCm reports hip; native bf16 is not gated by CUDA compute capability there.
        info["bf16_native"] = bool(getattr(torch.version, "hip", None)) or bool(
            capability and capability[0] >= 8
        )
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def _check_python() -> Check:
    """Check the Python version, OS/architecture and the commandkev version."""
    version = platform.python_version()
    detail = (
        f"Python {version} on {platform.system()} {platform.machine()}; commandkev {__version__}"
    )
    if sys.version_info >= MIN_PYTHON:
        return Check("python", "Python & packages", "ok", detail)
    required = f"{MIN_PYTHON[0]}.{MIN_PYTHON[1]}"
    return Check(
        "python",
        "Python & packages",
        "fail",
        f"{detail} (requires Python {required}+)",
        f"Install Python {required}+ and reinstall commandkev",
    )


def _check_inference_backend() -> Check:
    """Check MLX (Apple Silicon) or PyTorch/CUDA availability and latency risk."""
    title = "Inference backend"
    mlx_info = _probe_mlx() if is_apple_silicon() else None
    mlx_note = ""
    if mlx_info is not None:
        if mlx_info["available"] and mlx_info["metal"]:
            return Check(
                "inference",
                title,
                "ok",
                "mlx / mlx-lm available and Metal initialized successfully.",
            )
        if mlx_info["available"]:
            return Check(
                "inference",
                title,
                "warn",
                f"mlx / mlx-lm installed but Metal initialization failed: {mlx_info['error']}",
                install_hint("mlx"),
            )
        if mlx_info.get("missing") == ["mlx_lm"]:
            mlx_note = "mlx is installed but mlx-lm is missing. "

    torch_info = _probe_torch()
    if not torch_info["available"]:
        error = torch_info.get("error")
        hint = install_hint("mlx" if mlx_info is not None else "torch")
        if error and not error.startswith("ModuleNotFoundError"):
            detail = f"torch failed to import ({error}); only the heuristic backend can run."
        elif mlx_info is None:
            detail = "torch is not installed; only the heuristic backend can run."
        else:
            detail = (
                "No accelerated backend available: mlx / mlx-lm and torch are both "
                "absent; only the heuristic backend can run."
            )
        return Check("inference", title, "warn", mlx_note + detail, hint)

    if not _module_present("transformers"):
        return Check(
            "inference",
            title,
            "warn",
            mlx_note + "torch is installed but transformers is missing; the HuggingFace backbone "
            "cannot load.",
            install_hint("torch"),
        )

    if torch_info["cuda"]:
        capability = torch_info["compute_capability"]
        capability_text = ".".join(str(part) for part in capability) if capability else "unknown"
        device = torch_info["device_name"] or "CUDA device"
        if not torch_info["bf16_native"]:
            return Check(
                "inference",
                title,
                "warn",
                f"CUDA device {device} (compute capability {capability_text}) lacks native "
                "bfloat16 (SM < 8.0); CommandKev falls back to float16.",
                "Expect slightly higher latency; consider a GPU with compute capability 8.0+",
            )
        return Check(
            "inference",
            title,
            "ok",
            f"PyTorch CUDA backend available: {device} "
            f"(compute capability {capability_text}, native bfloat16).",
        )

    if mlx_info is not None:
        if torch_info["mps"]:
            return Check(
                "inference",
                title,
                "ok",
                mlx_note + "PyTorch backend is available on Apple Silicon via MPS.",
                install_hint("mlx"),
            )
        return Check(
            "inference",
            title,
            "warn",
            mlx_note + CPU_ONLY_DETAIL,
            CPU_ONLY_HINT,
        )
    return Check("inference", title, "warn", CPU_ONLY_DETAIL, CPU_ONLY_HINT)


def _check_server_packages() -> Check:
    """Check the server extra required by ``kev serve`` and the GUI."""
    missing = [name for name in SERVER_PACKAGES if not _module_present(name)]
    if missing:
        return Check(
            "server",
            "Server packages",
            "fail",
            f"Missing server package(s): {', '.join(missing)}. The /v1/kev/* server cannot start.",
            install_hint("server"),
        )
    return Check(
        "server",
        "Server packages",
        "ok",
        f"{', '.join(SERVER_PACKAGES)} are installed.",
    )


def _check_presets_and_cache() -> Check:
    """Check verified presets and the local Hugging Face cache (never the network)."""
    title = "Presets & HF cache"
    search_dirs = [Path("artifacts/presets"), presets.default_presets_cache_dir()]
    specs = presets.list_presets()
    verified: list[str] = []
    for spec in specs:
        try:
            if presets.find_verified_preset(spec, search_dirs) is not None:
                verified.append(spec.name)
        except Exception:
            continue

    cached: list[str] = []
    for spec in specs:
        if spec.backbone_id in cached:
            continue
        try:
            if paths.is_hf_repo_cached(spec.backbone_id):
                cached.append(spec.backbone_id)
        except Exception:
            continue

    parts = [
        "Verified presets: " + ", ".join(verified)
        if verified
        else "No verified presets in artifacts/presets or the preset cache"
    ]
    parts.append(
        "base model cached locally: " + ", ".join(cached)
        if cached
        else "no base model in the local Hugging Face cache (first run downloads it)"
    )
    hint = None if verified else "kev pull qwen3-0.6b"
    return Check("presets", title, "ok", "; ".join(parts), hint)


def _check_hook() -> Check:
    """Check the Claude Code hook registration and its last recorded status."""
    title = "Claude Code hook"
    try:
        settings = hook_status.find_claude_code_hook_settings(Path.cwd())
    except Exception:
        settings = []
    try:
        status = hook_status.read_hook_status()
    except Exception:
        status = None
    summary = hook_status.summarize_hook_status(status)
    message = summary.get("message") or ""
    if settings:
        prefix = f"hook registered in {len(settings)} Claude Code settings file(s)."
    else:
        prefix = "No CommandKev hook registered in Claude Code settings."
    check_status = "warn" if summary.get("level") == "warn" else "ok"
    return Check("hook", title, check_status, f"{prefix} {message}".strip(), summary.get("hint"))


def _url_host(host: str) -> str:
    """Bracket IPv6 literals so they can be embedded in a URL authority."""
    if ":" in host and not host.startswith("["):
        return f"[{host}]"
    return host


def _probe_health(host: str, port: int) -> dict[str, Any] | None:
    """Return the decoded ``/v1/kev/health`` payload, or ``None`` when unreachable."""
    probe_host = _url_host(paths.normalize_probe_host(host))
    url = f"http://{probe_host}:{port}/v1/kev/health"
    request = urllib.request.Request(
        url, headers={"User-Agent": f"CommandKev-Doctor/{__version__}"}
    )
    # Loopback probes must not be routed through HTTP(S)_PROXY.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=PROBE_TIMEOUT_S) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def _port_is_free(host: str, port: int) -> bool:
    """Return whether a listener can bind ``host:port`` right now."""
    probe_host = paths.normalize_probe_host(host)
    try:
        addresses = socket.getaddrinfo(probe_host, port, type=socket.SOCK_STREAM)
    except OSError:
        return False
    for family, socktype, proto, _canonname, sockaddr in addresses:
        try:
            with socket.socket(family, socktype, proto) as sock:
                sock.bind(sockaddr)
        except OSError:
            continue
        return True
    return False


def _check_port_and_server(host: str, port: int) -> Check:
    """Detect a running CommandKev server, a foreign listener, or a free port."""
    title = "Port & running server"
    probe_host = paths.normalize_probe_host(host)
    payload = _probe_health(host, port)
    if payload is not None and "status" in payload and "backend" in payload:
        detail = (
            f"CommandKev server is running at {probe_host}:{port} "
            f"(backend={payload.get('backend')}, mode={payload.get('mode')}, "
            f"backbone_id={payload.get('backbone_id')}, "
            f"active_sessions={payload.get('active_sessions')})."
        )
        return Check("port", title, "ok", detail)
    if payload is not None:
        return Check(
            "port",
            title,
            "warn",
            f"Port {port} on {probe_host} is occupied by a non-CommandKev service.",
            "Stop the other process or choose a different --port",
        )
    if _port_is_free(host, port):
        return Check(
            "port",
            title,
            "ok",
            f"Port {port} on {probe_host} is free; no CommandKev server is running.",
            "kev serve --preset qwen3-0.6b",
        )
    return Check(
        "port",
        title,
        "warn",
        f"Port {port} on {probe_host} is already in use by another process.",
        "Stop the other process or choose a different --port",
    )


def _head_ok(url: str, timeout: float = ONLINE_TIMEOUT_S) -> bool:
    """Send a lightweight HEAD request; every failure means unreachable."""
    request = urllib.request.Request(
        url, method="HEAD", headers={"User-Agent": f"CommandKev-Doctor/{__version__}"}
    )
    try:
        with tls.urlopen(request, timeout=timeout) as response:
            return 200 <= int(response.status) < 400
    except Exception:
        return False


def _check_network() -> Check:
    """Probe GitHub Releases and Hugging Face Hub (only with ``--online``)."""
    targets = [
        ("GitHub Releases", GITHUB_RELEASES_URL),
        ("Hugging Face Hub", HUGGINGFACE_HUB_URL),
    ]
    results = [(label, _head_ok(url)) for label, url in targets]
    detail = "; ".join(f"{label}: {'reachable' if ok else 'unreachable'}" for label, ok in results)
    if all(ok for _, ok in results):
        return Check("network", "Network", "ok", detail)
    return Check(
        "network",
        "Network",
        "fail",
        detail,
        "Check your network or proxy; omit --online to run offline",
    )


def _check_offline() -> Check:
    """Record that network checks are skipped under the offline default."""
    return Check(
        "network",
        "Network",
        "ok",
        "Offline (default). Pass --online to probe GitHub Releases and Hugging Face Hub.",
    )


def _overall_status(checks: Sequence[Check]) -> str:
    """Collapse individual severities into one overall status."""
    statuses = {check.status for check in checks}
    if "fail" in statuses:
        return "fail"
    if "warn" in statuses:
        return "warn"
    return "ok"


def _format_text(checks: Sequence[Check], overall: str) -> str:
    """Render the human-readable checklist (the ``--json`` payload carries the same)."""
    lines = [f"CommandKev doctor {__version__}"]
    for check in checks:
        lines.append(f"  [{check.status:4}] {check.title}: {check.detail}")
        if check.hint:
            lines.append(f"           hint: {check.hint}")
    failures = sum(1 for check in checks if check.status == "fail")
    warnings = sum(1 for check in checks if check.status == "warn")
    lines.extend(
        [
            "",
            f"Result: {overall} ({failures} failure(s), {warnings} warning(s))",
        ]
    )
    return "\n".join(lines)


def cmd_doctor(args: argparse.Namespace) -> CliResult:
    """Run every offline-safe check (plus network with ``--online``) and report."""
    host = getattr(args, "host", DEFAULT_HOST)
    port = getattr(args, "port", DEFAULT_PORT)
    online = bool(getattr(args, "online", False))
    checks = [
        _check_python(),
        _check_inference_backend(),
        _check_server_packages(),
        _check_presets_and_cache(),
        _check_port_and_server(host, port),
        _check_hook(),
        _check_network() if online else _check_offline(),
    ]
    overall = _overall_status(checks)
    summary = {
        "command": "doctor",
        "version": __version__,
        "status": overall,
        "online": online,
        "host": host,
        "port": port,
        "checks": [check.as_dict() for check in checks],
        "counts": {
            "ok": sum(1 for check in checks if check.status == "ok"),
            "warn": sum(1 for check in checks if check.status == "warn"),
            "fail": sum(1 for check in checks if check.status == "fail"),
        },
    }
    return CliResult(
        summary=summary,
        exit_code=1 if overall == "fail" else 0,
        text=_format_text(checks, overall),
    )


def register_subparser(subparsers: Any, common: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register the ``doctor`` subcommand; ``cli.py`` wires this in Issue #41."""
    parser = subparsers.add_parser(
        "doctor",
        parents=[common],
        help="Diagnose this environment (offline by default)",
        description=(
            "Check Python, inference backends, server packages, presets, the local "
            "port and the Claude Code hook. Network probes require --online."
        ),
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help="Host to probe for a server (default: %(default)s)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help="Port to probe (default: %(default)s)",
    )
    parser.add_argument(
        "--online",
        action="store_true",
        help="Also probe GitHub Releases and Hugging Face Hub (default: offline)",
    )
    return parser


__all__ = ["Check", "cmd_doctor", "register_subparser"]
