"""Network-free tests for HTTPS certificate handling in presets and doctor (#58)."""

from __future__ import annotations

import hashlib
import ssl
import sys

import pytest

import commandkev.doctor as doctor
import commandkev.presets as presets
import commandkev.tls as tls
from commandkev.cli import main


class _FakeResponse:
    def __init__(self, payload: bytes, status: int = 200) -> None:
        self.payload = payload
        self.status = status
        self.offset = 0

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            size = len(self.payload) - self.offset
        chunk = self.payload[self.offset : self.offset + size]
        self.offset += len(chunk)
        return chunk

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False


class _SpyContext:
    def __init__(self) -> None:
        self.loaded: list[str] = []

    def load_verify_locations(self, cafile: str) -> None:
        self.loaded.append(cafile)


def _clear_ca_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)


def test_download_uses_certifi_ca_when_default_context_is_empty(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    _clear_ca_env(monkeypatch)
    monkeypatch.setattr(
        ssl, "create_default_context", lambda: ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    )
    payload = b"preset-payload"
    captured: dict[str, ssl.SSLContext] = {}

    def fake_urlopen(request, timeout=None, context=None):
        captured["context"] = context
        return _FakeResponse(payload)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    dest = tmp_path / "model.safetensors"
    presets._download_verified(
        "https://example.invalid/model.safetensors", dest, hashlib.sha256(payload).hexdigest()
    )

    assert captured["context"] is not None
    assert captured["context"].get_ca_certs()
    assert dest.read_bytes() == payload


def test_ensure_preset_downloads_with_certifi_ca(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _clear_ca_env(monkeypatch)
    monkeypatch.setattr(
        ssl, "create_default_context", lambda: ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    )
    weights = b"tls-weights"
    meta = b"tls-meta"
    spec = presets.PresetSpec(
        name="tls-test",
        full_id="test-pkg/tls-test",
        release_tag="v0.1.2",
        backbone_id="Qwen/Qwen3-0.6B-Base",
        backbone_hidden_size=1024,
        weights_asset="tls-test.safetensors",
        weights_sha256=hashlib.sha256(weights).hexdigest(),
        meta_asset="tls-test.head_meta.json",
        meta_sha256=hashlib.sha256(meta).hexdigest(),
        description="tls test",
    )
    monkeypatch.setitem(presets.PRESET_CATALOG, "tls-test", spec)
    monkeypatch.setitem(presets._PRESET_ALIASES, spec.full_id, "tls-test")
    contexts: list[ssl.SSLContext | None] = []

    def fake_urlopen(request, timeout=None, context=None):
        contexts.append(context)
        return _FakeResponse(meta if request.full_url.endswith(spec.meta_asset) else weights)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    resolved = presets.ensure_preset(
        "tls-test",
        cache_dir=tmp_path / "cache",
        local_presets_dir=tmp_path / "absent",
        base_url="https://example.invalid/releases",
    )

    assert resolved.downloaded is True
    assert len(contexts) == 2
    assert all(context is not None and context.get_ca_certs() for context in contexts)


def test_create_ssl_context_adds_certifi_ca(monkeypatch: pytest.MonkeyPatch) -> None:
    import certifi

    _clear_ca_env(monkeypatch)
    spy = _SpyContext()
    monkeypatch.setattr(ssl, "create_default_context", lambda: spy)

    assert tls.create_ssl_context() is spy
    assert spy.loaded == [certifi.where()]


def test_create_ssl_context_prefers_user_ca_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    spy = _SpyContext()
    monkeypatch.setattr(ssl, "create_default_context", lambda: spy)
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "ca.pem"))
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)

    assert tls.create_ssl_context() is spy
    assert spy.loaded == []


def test_create_ssl_context_without_certifi(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_ca_env(monkeypatch)
    spy = _SpyContext()
    monkeypatch.setattr(ssl, "create_default_context", lambda: spy)
    monkeypatch.setitem(sys.modules, "certifi", None)

    assert tls.create_ssl_context() is spy
    assert spy.loaded == []


def test_doctor_head_ok_uses_ssl_context(monkeypatch: pytest.MonkeyPatch) -> None:
    sentinel = object()
    monkeypatch.setattr(tls, "create_ssl_context", lambda: sentinel)
    captured: dict[str, object] = {}

    def fake_urlopen(request, timeout=None, context=None):
        captured["context"] = context
        return _FakeResponse(b"", status=200)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    assert doctor._head_ok("https://example.invalid") is True
    assert captured["context"] is sentinel


def test_doctor_head_ok_swallows_certificate_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_cert_error(*args, **kwargs):
        raise ssl.SSLCertVerificationError(
            "CERTIFICATE_VERIFY_FAILED: unable to get local issuer certificate"
        )

    monkeypatch.setattr("urllib.request.urlopen", raise_cert_error)

    assert doctor._head_ok("https://example.invalid") is False


def test_pull_reports_certificate_guidance_without_traceback(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    def raise_cert_error(*args, **kwargs):
        raise ssl.SSLCertVerificationError(
            "CERTIFICATE_VERIFY_FAILED: unable to get local issuer certificate"
        )

    monkeypatch.setattr("urllib.request.urlopen", raise_cert_error)

    rc = main(["pull", "qwen3-0.6b", "--force", "--cache-dir", str(tmp_path / "cache")])
    captured = capsys.readouterr()

    assert rc == 1
    assert "Cannot verify the HTTPS certificate" in captured.err
    assert "Traceback" not in captured.err
    assert "Traceback" not in captured.out


def test_serve_reports_certificate_guidance_without_traceback(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    def raise_cert_error(*args, **kwargs):
        raise ssl.SSLCertVerificationError(
            "CERTIFICATE_VERIFY_FAILED: unable to get local issuer certificate"
        )

    monkeypatch.setattr("urllib.request.urlopen", raise_cert_error)

    rc = main(["serve", "--preset", "qwen3-0.6b", "--cache-dir", str(tmp_path / "cache")])
    captured = capsys.readouterr()

    assert rc == 1
    assert "Cannot verify the HTTPS certificate" in captured.err
    assert "Traceback" not in captured.err
    assert "Traceback" not in captured.out
