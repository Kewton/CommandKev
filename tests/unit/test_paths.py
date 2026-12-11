"""Unit tests for environment-derived path helpers."""

from __future__ import annotations

import stat
import sys
from pathlib import Path

import pytest

from commandkev import paths


def _clear_path_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        paths.STATE_DIR_ENV,
        paths.XDG_STATE_HOME_ENV,
        paths.HF_HUB_CACHE_ENV,
        paths.HF_HOME_ENV,
    ):
        monkeypatch.delenv(name, raising=False)


def test_default_state_dir_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_path_env(monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))

    assert paths.default_state_dir() == tmp_path / "home" / ".local" / "state" / "commandkev"

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))
    assert paths.default_state_dir() == tmp_path / "xdg-state" / "commandkev"

    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path / "explicit"))
    assert paths.default_state_dir() == tmp_path / "explicit"


def test_default_state_dir_reads_environment_on_each_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_path_env(monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    first = paths.default_state_dir()
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path / "later"))
    assert paths.default_state_dir() == tmp_path / "later"
    assert first != paths.default_state_dir()


def test_ensure_state_dir_creates_owner_only_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_path_env(monkeypatch)
    target = tmp_path / "state" / "commandkev"
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(target))

    created = paths.ensure_state_dir()

    assert created == target
    assert created.is_dir()
    assert stat.S_IMODE(created.stat().st_mode) == 0o700
    assert paths.ensure_state_dir() == target


def test_default_hf_hub_cache_dir_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_path_env(monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))

    assert paths.default_hf_hub_cache_dir() == tmp_path / "home" / ".cache" / "huggingface" / "hub"

    monkeypatch.setenv(paths.HF_HOME_ENV, str(tmp_path / "hf-home"))
    assert paths.default_hf_hub_cache_dir() == tmp_path / "hf-home" / "hub"

    monkeypatch.setenv(paths.HF_HUB_CACHE_ENV, str(tmp_path / "hub-cache"))
    assert paths.default_hf_hub_cache_dir() == tmp_path / "hub-cache"


def _make_hf_cache(root: Path, repo_id: str, revision: str = "abc123") -> Path:
    repo_dir = root / f"models--{repo_id.replace('/', '--')}"
    snapshot = repo_dir / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    refs = repo_dir / "refs"
    refs.mkdir()
    (refs / "main").write_text(revision, encoding="utf-8")
    return repo_dir


def test_is_hf_repo_cached_uses_huggingface_hub_when_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("huggingface_hub")
    _clear_path_env(monkeypatch)
    monkeypatch.setenv(paths.HF_HUB_CACHE_ENV, str(tmp_path))
    _make_hf_cache(tmp_path, "test-org/present")

    assert paths.is_hf_repo_cached("test-org/present") is True
    assert paths.is_hf_repo_cached("test-org/absent") is False


def test_is_hf_repo_cached_falls_back_to_snapshot_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_path_env(monkeypatch)
    monkeypatch.setenv(paths.HF_HUB_CACHE_ENV, str(tmp_path))
    _make_hf_cache(tmp_path, "test-org/present")
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)

    assert paths.is_hf_repo_cached("test-org/present") is True
    assert paths.is_hf_repo_cached("test-org/absent") is False


def test_is_hf_repo_cached_ignores_snapshots_without_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_path_env(monkeypatch)
    monkeypatch.setenv(paths.HF_HUB_CACHE_ENV, str(tmp_path))
    snapshot = tmp_path / "models--test-org--no-config" / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)

    assert paths.is_hf_repo_cached("test-org/no-config") is False


@pytest.mark.parametrize("host", ["", "   ", "0.0.0.0", "::"])
def test_normalize_probe_host_maps_wildcards_to_loopback(host: str) -> None:
    assert paths.normalize_probe_host(host) == "127.0.0.1"


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1", "192.168.1.10"])
def test_normalize_probe_host_keeps_connectable_hosts(host: str) -> None:
    assert paths.normalize_probe_host(host) == host
