"""Guided errors for the optional extras required by backend and server code paths.

Standard library only: importing this module must never require an optional extra, so
it can be used from ``main()`` before any backend or server package is imported.
"""

from __future__ import annotations

import importlib
import platform
import sys
from types import ModuleType

# Top-level import names that map to an optional extra declared in ``pyproject.toml``.
PACKAGE_EXTRAS: dict[str, str] = {
    "fastapi": "server",
    "uvicorn": "server",
    "mlx": "mlx",
    "mlx_lm": "mlx",
    "torch": "torch",
    "transformers": "torch",
}

_INSTALL_COMMANDS: dict[str, str] = {
    "mlx": 'pip install "commandkev[mlx,server]" (Apple Silicon)',
    "torch": 'pip install "commandkev[torch,server]" (Linux/CUDA/CPU)',
    "server": (
        'pip install "commandkev[mlx,server]" (Apple Silicon) or '
        'pip install "commandkev[torch,server]" (Linux/CUDA/CPU)'
    ),
}


def is_apple_silicon() -> bool:
    """Return True on macOS running on Apple Silicon (the MLX target)."""
    return sys.platform == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}


def default_platform_extra() -> str:
    """Return the extra a first-time user on this platform most likely needs."""
    return "mlx" if is_apple_silicon() else "torch"


def install_hint(extra: str | None = None) -> str:
    """Return a copy-pasteable install command for an extra (platform-aware by default)."""
    resolved = extra or default_platform_extra()
    return _INSTALL_COMMANDS.get(resolved, _INSTALL_COMMANDS[default_platform_extra()])


class MissingDependencyError(RuntimeError):
    """An optional dependency is absent; carries the install command that fixes it.

    Subclasses ``RuntimeError`` so existing ``except RuntimeError`` paths (for example the
    GUI hot-swap worker) keep catching it.
    """

    def __init__(self, module: str, *, purpose: str, extra: str | None = None) -> None:
        self.module = module
        self.purpose = purpose
        self.extra = extra or PACKAGE_EXTRAS.get(module) or default_platform_extra()
        super().__init__(
            f"Missing optional dependency '{module}' required for {purpose}. "
            f"Install with: {install_hint(self.extra)}"
        )


def convert_import_error(
    exc: ImportError,
    *,
    purpose: str,
    extra: str | None = None,
) -> MissingDependencyError | None:
    """Translate a missing optional package into a guided error.

    Only ``ModuleNotFoundError`` whose top-level ``name`` maps to a declared extra is
    converted. A plain ``ImportError`` (for example a version mismatch while importing
    an installed package) and unrelated modules are left to the caller to re-raise.
    """
    if not isinstance(exc, ModuleNotFoundError) or not exc.name:
        return None
    module = exc.name.split(".")[0]
    if module not in PACKAGE_EXTRAS:
        return None
    return MissingDependencyError(module, purpose=purpose, extra=extra)


def require_dependency(module: str, *, purpose: str, extra: str | None = None) -> ModuleType:
    """Import an optional module, converting a missing dependency into a guided error."""
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as exc:
        missing = convert_import_error(exc, purpose=purpose, extra=extra)
        if missing is not None:
            raise missing from exc
        raise
