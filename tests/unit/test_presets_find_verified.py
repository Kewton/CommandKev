"""Unit tests for ``find_verified_preset`` and the versioned Auto-Pull User-Agent."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from commandkev import presets
from commandkev.presets import PresetSpec, find_verified_preset

WEIGHTS = b"fake-weights-payload"
META = json.dumps({"backbone_id": "Qwen/Qwen3-0.6B-Base", "hidden_size": 64}).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _spec() -> PresetSpec:
    return PresetSpec(
        name="test-find-0.6b",
        full_id="test-pkg/test-find-0.6b",
        release_tag="v0.1.2",
        backbone_id="Qwen/Qwen3-0.6B-Base",
        backbone_hidden_size=1024,
        weights_asset="test.safetensors",
        weights_sha256=_sha256(WEIGHTS),
        meta_asset="test.head_meta.json",
        meta_sha256=_sha256(META),
        description="find_verified_preset fixture",
    )


def _write_preset(root: Path, spec: PresetSpec, *, weights: bytes = WEIGHTS) -> Path:
    preset_dir = root / spec.full_id
    preset_dir.mkdir(parents=True)
    (preset_dir / "model.safetensors").write_bytes(weights)
    (preset_dir / "model.head_meta.json").write_bytes(META)
    return preset_dir


def test_find_verified_preset_returns_verified_directory(tmp_path: Path) -> None:
    spec = _spec()
    preset_dir = _write_preset(tmp_path / "cache", spec)

    assert find_verified_preset(spec, [tmp_path / "cache"]) == preset_dir


def test_find_verified_preset_skips_corrupted_copy(tmp_path: Path) -> None:
    spec = _spec()
    _write_preset(tmp_path / "corrupt", spec, weights=b"tampered")
    verified_dir = _write_preset(tmp_path / "good", spec)

    search_dirs = [tmp_path / "corrupt", tmp_path / "good"]
    assert find_verified_preset(spec, search_dirs) == verified_dir


def test_find_verified_preset_respects_search_order(tmp_path: Path) -> None:
    spec = _spec()
    first = _write_preset(tmp_path / "first", spec)
    _write_preset(tmp_path / "second", spec)

    assert find_verified_preset(spec, [tmp_path / "first", tmp_path / "second"]) == first


def test_find_verified_preset_returns_none_when_absent(tmp_path: Path) -> None:
    spec = _spec()
    _write_preset(tmp_path / "corrupt", spec, weights=b"tampered")

    assert find_verified_preset(spec, [tmp_path / "corrupt", tmp_path / "missing"]) is None


def test_find_verified_preset_rejects_tampered_meta(tmp_path: Path) -> None:
    spec = _spec()
    preset_dir = _write_preset(tmp_path / "cache", spec)
    (preset_dir / "model.head_meta.json").write_bytes(b"tampered-meta")

    assert find_verified_preset(spec, [tmp_path / "cache"]) is None


def test_find_verified_preset_resolves_catalog_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _spec()
    monkeypatch.setitem(presets.PRESET_CATALOG, spec.name, spec)
    preset_dir = _write_preset(tmp_path / "cache", spec)

    assert find_verified_preset(spec.name, [tmp_path / "cache"]) == preset_dir


class _FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def read(self, size: int = -1) -> bytes:
        payload, self._payload = self._payload, b""
        return payload

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        return False


def test_auto_pull_user_agent_contains_package_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}

    def fake_urlopen(request: Any, timeout: float | None = None) -> _FakeResponse:
        captured["request"] = request
        return _FakeResponse(WEIGHTS)

    monkeypatch.setattr(presets.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(presets, "__version__", "9.9.9-test")
    dest = tmp_path / "model.safetensors"

    presets._download_verified("http://example.invalid/weights", dest, _sha256(WEIGHTS))

    assert dest.read_bytes() == WEIGHTS
    user_agent = captured["request"].get_header("User-agent")
    assert user_agent == "CommandKev-AutoPull/9.9.9-test"
