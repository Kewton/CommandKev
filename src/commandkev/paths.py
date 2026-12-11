"""Environment-derived filesystem paths shared by the CLI, doctor and daemons.

Values resolve from ``os.environ`` on every call rather than at import time, so
tests (and long-lived processes) can change the environment between calls.
"""

from __future__ import annotations

import os
from pathlib import Path

STATE_DIR_ENV = "COMMANDKEV_STATE_DIR"
XDG_STATE_HOME_ENV = "XDG_STATE_HOME"
HF_HUB_CACHE_ENV = "HF_HUB_CACHE"
HF_HOME_ENV = "HF_HOME"


def default_state_dir() -> Path:
    """Return the CommandKev state directory without creating it.

    Precedence: ``COMMANDKEV_STATE_DIR`` -> ``$XDG_STATE_HOME/commandkev`` ->
    ``~/.local/state/commandkev``.
    """
    override = os.environ.get(STATE_DIR_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    xdg_state = os.environ.get(XDG_STATE_HOME_ENV, "").strip()
    base = Path(xdg_state).expanduser() if xdg_state else Path.home() / ".local" / "state"
    return base / "commandkev"


def ensure_state_dir() -> Path:
    """Create the state directory with owner-only permissions and return it."""
    path = default_state_dir()
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    return path


def default_hf_hub_cache_dir() -> Path:
    """Return the Hugging Face Hub cache directory without creating it.

    Precedence: ``HF_HUB_CACHE`` -> ``$HF_HOME/hub`` -> ``~/.cache/huggingface/hub``.
    """
    override = os.environ.get(HF_HUB_CACHE_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    hf_home = os.environ.get(HF_HOME_ENV, "").strip()
    base = Path(hf_home).expanduser() if hf_home else Path.home() / ".cache" / "huggingface"
    return base / "hub"


def is_hf_repo_cached(repo_id: str) -> bool:
    """Return whether ``config.json`` for ``repo_id`` is in the local HF cache.

    Never touches the network. ``huggingface_hub`` is used when available; the
    on-disk snapshot layout is inspected otherwise. Every failure means ``False``.
    """
    try:
        cache_dir = default_hf_hub_cache_dir()
    except Exception:
        return False
    try:
        from huggingface_hub import try_to_load_from_cache
    except Exception:
        return _is_hf_repo_cached_on_disk(repo_id, cache_dir)
    try:
        cached = try_to_load_from_cache(
            repo_id=repo_id,
            filename="config.json",
            cache_dir=str(cache_dir),
        )
    except Exception:
        return False
    return isinstance(cached, str)


def _is_hf_repo_cached_on_disk(repo_id: str, cache_dir: Path) -> bool:
    try:
        snapshots = cache_dir / f"models--{repo_id.replace('/', '--')}" / "snapshots"
        if not snapshots.is_dir():
            return False
        return any(
            (snapshot / "config.json").is_file()
            for snapshot in snapshots.iterdir()
            if snapshot.is_dir()
        )
    except Exception:
        return False


def normalize_probe_host(host: str) -> str:
    """Return a connectable probe host for wildcard or empty listener addresses."""
    cleaned = host.strip()
    if cleaned in {"", "0.0.0.0", "::"}:
        return "127.0.0.1"
    return cleaned
