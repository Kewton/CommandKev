"""Unit tests for official preset catalog and SHA-256 verified Auto-Pull loader."""

from __future__ import annotations

import hashlib
import http.server
import json
import threading
from pathlib import Path

import pytest

from commandkev import presets
from commandkev.cli import build_parser, main
from commandkev.presets import (
    PresetIntegrityError,
    PresetNotFoundError,
    PresetSpec,
    build_serve_config_for_preset,
    ensure_preset,
    lookup_preset,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return f"http://127.0.0.1:{port}", server, hits


def test_lookup_preset_supports_short_full_and_prefixed_names() -> None:
    s1 = lookup_preset("qwen3-0.6b")
    s2 = lookup_preset("commandkev-multilang-v0.1/qwen3-0.6b")
    s3 = lookup_preset("preset:commandkev-multilang-v0.1/qwen3-0.6b")
    assert s1 == s2 == s3
    assert s1.backbone_id == "Qwen/Qwen3-0.6B-Base"

    with pytest.raises(PresetNotFoundError, match="Unknown CommandKev preset"):
        lookup_preset("does-not-exist")


def test_ensure_preset_downloads_verifies_caches_and_reconstructs_serve_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_weights = b"fake-safetensors-payload-v012"
    fake_meta = json.dumps(
        {
            "schema_version": "0.1.1",
            "backbone_id": "Qwen/Qwen3-0.6B-Base",
            "backbone_hidden_size": 1024,
            "hidden_size": 64,
            "adapter_config": {"hidden_size": 64, "intermediate_size": 128},
        }
    ).encode("utf-8")
    spec = PresetSpec(
        name="test-0.6b",
        full_id="test-pkg/test-0.6b",
        release_tag="v0.1.2",
        backbone_id="Qwen/Qwen3-0.6B-Base",
        backbone_hidden_size=1024,
        weights_asset="test-0.6b.safetensors",
        weights_sha256=_sha256_bytes(fake_weights),
        meta_asset="test-0.6b.head_meta.json",
        meta_sha256=_sha256_bytes(fake_meta),
        description="test preset",
    )
    monkeypatch.setitem(presets.PRESET_CATALOG, "test-0.6b", spec)
    monkeypatch.setitem(presets._PRESET_ALIASES, spec.full_id, "test-0.6b")

    base_url, server, hits = _start_mock_release_server(
        {
            f"/{spec.weights_asset}": fake_weights,
            f"/{spec.meta_asset}": fake_meta,
        }
    )
    try:
        cache_dir = tmp_path / "cache"
        r1 = ensure_preset(
            "test-0.6b",
            cache_dir=cache_dir,
            local_presets_dir=tmp_path / "absent",
            base_url=base_url,
        )
        assert r1.downloaded is True
        assert r1.weights_path.read_bytes() == fake_weights
        assert r1.meta_path.read_bytes() == fake_meta
        assert (r1.preset_dir / "head_meta.json").is_file()
        assert len(hits) == 2

        # Second call MUST hit verified disk cache with zero network requests
        r2 = ensure_preset(
            f"preset:{spec.full_id}",
            cache_dir=cache_dir,
            local_presets_dir=tmp_path / "absent",
            base_url=base_url,
        )
        assert r2.downloaded is False
        assert r2.weights_path == r1.weights_path
        assert len(hits) == 2

        serve_cfg = build_serve_config_for_preset(r2, backend="torch", mode="shadow")
        assert serve_cfg.backend == "torch"
        assert serve_cfg.mode == "shadow"
        assert serve_cfg.weights_path == str(r2.weights_path)
        assert serve_cfg.backbone.backbone_id == "Qwen/Qwen3-0.6B-Base"
        assert serve_cfg.backbone.hidden_size == 1024
        assert serve_cfg.adapter.hidden_size == 64
    finally:
        server.shutdown()


def test_ensure_preset_rejects_corrupted_sha256_and_cleans_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = PresetSpec(
        name="bad-sha",
        full_id="test-pkg/bad-sha",
        release_tag="v0.1.2",
        backbone_id="Qwen/Qwen3-0.6B-Base",
        backbone_hidden_size=1024,
        weights_asset="bad.safetensors",
        weights_sha256="0" * 64,
        meta_asset="bad.head_meta.json",
        meta_sha256="1" * 64,
        description="corrupted preset",
    )
    monkeypatch.setitem(presets.PRESET_CATALOG, "bad-sha", spec)
    base_url, server, _ = _start_mock_release_server({"/bad.safetensors": b"tampered"})
    try:
        cache_dir = tmp_path / "cache"
        with pytest.raises(PresetIntegrityError, match="SHA-256 mismatch"):
            ensure_preset(
                "bad-sha",
                cache_dir=cache_dir,
                local_presets_dir=tmp_path / "absent",
                base_url=base_url,
            )
        target_dir = cache_dir / spec.full_id
        assert not (target_dir / "model.safetensors").exists()
        assert list(target_dir.glob("*.tmp")) == []
    finally:
        server.shutdown()


def test_cli_pull_list_and_serve_preset_args(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["pull", "--list"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["command"] == "pull"
    names = {p["name"] for p in out["presets"]}
    assert {"qwen3-0.6b", "qwen3.5-4b"} <= names

    args = build_parser().parse_args(["serve", "--preset", "qwen3-0.6b", "--port", "18081"])
    assert args.preset == "qwen3-0.6b"
    assert args.port == 18081
