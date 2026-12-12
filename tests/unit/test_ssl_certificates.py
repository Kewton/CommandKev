"""Network-free tests for HTTPS certificate handling in presets and doctor (#58)."""

from __future__ import annotations

import hashlib
import ssl
import sys
import urllib.error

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
        self.calls: list[tuple[str | None, str | None]] = []

    def load_verify_locations(
        self,
        cafile: str | None = None,
        capath: str | None = None,
        cadata: str | None = None,
    ) -> None:
        self.calls.append((cafile, capath))


def _clear_ca_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)


def _wrap_cert_error() -> urllib.error.URLError:
    return urllib.error.URLError(
        ssl.SSLCertVerificationError(
            "CERTIFICATE_VERIFY_FAILED: unable to get local issuer certificate"
        )
    )


def _non_certificate_errors() -> list[BaseException]:
    return [
        urllib.error.URLError(ConnectionRefusedError("connection refused")),
        urllib.error.HTTPError("https://example.invalid", 404, "Not Found", {}, None),
        presets.PresetIntegrityError(
            "SHA-256 mismatch for https://example.invalid/CERTIFICATE_VERIFY_FAILED.pem"
        ),
    ]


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
    assert spy.calls == [(certifi.where(), None)]


@pytest.mark.parametrize("env_var", ["SSL_CERT_FILE", "SSL_CERT_DIR"])
def test_create_ssl_context_prefers_user_ca_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path, env_var: str
) -> None:
    _clear_ca_env(monkeypatch)
    spy = _SpyContext()
    monkeypatch.setattr(ssl, "create_default_context", lambda: spy)
    ca_path = str(tmp_path / "ca")
    monkeypatch.setenv(env_var, ca_path)

    expected = (ca_path, None) if env_var == "SSL_CERT_FILE" else (None, ca_path)
    assert tls.create_ssl_context() is spy
    assert spy.calls == [expected]


def test_create_ssl_context_without_certifi(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_ca_env(monkeypatch)
    spy = _SpyContext()
    monkeypatch.setattr(ssl, "create_default_context", lambda: spy)
    monkeypatch.setitem(sys.modules, "certifi", None)

    assert tls.create_ssl_context() is spy
    assert spy.calls == []


def test_is_certificate_error_accepts_wrapped_ssl_error() -> None:
    assert tls.is_certificate_error(_wrap_cert_error()) is True


@pytest.mark.parametrize(
    "exc", _non_certificate_errors(), ids=["url-error", "http-error", "integrity-error"]
)
def test_is_certificate_error_rejects_other_errors(exc: BaseException) -> None:
    assert tls.is_certificate_error(exc) is False


@pytest.mark.parametrize(
    "exc", _non_certificate_errors(), ids=["url-error", "http-error", "integrity-error"]
)
def test_download_verified_preserves_other_errors(
    exc: BaseException, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    _clear_ca_env(monkeypatch)

    def raise_exc(*args, **kwargs):
        raise exc

    monkeypatch.setattr("urllib.request.urlopen", raise_exc)
    dest = tmp_path / "model.safetensors"

    with pytest.raises(type(exc)) as raised:
        presets._download_verified("https://example.invalid/model.safetensors", dest, "0" * 64)

    assert raised.value is exc
    assert not dest.exists()


def test_doctor_head_ok_uses_certifi_ca(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_ca_env(monkeypatch)
    monkeypatch.setattr(
        ssl, "create_default_context", lambda: ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    )
    captured: dict[str, ssl.SSLContext] = {}

    def fake_urlopen(request, timeout=None, context=None):
        captured["context"] = context
        return _FakeResponse(b"", status=200)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    assert doctor._head_ok("https://example.invalid") is True
    assert captured["context"] is not None
    assert captured["context"].get_ca_certs()


def test_doctor_head_ok_swallows_certificate_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_cert_error(*args, **kwargs):
        raise _wrap_cert_error()

    monkeypatch.setattr("urllib.request.urlopen", raise_cert_error)

    assert doctor._head_ok("https://example.invalid") is False


def test_doctor_head_ok_survives_broken_ssl_cert_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    pem = tmp_path / "broken.pem"
    pem.write_text("not a certificate")
    monkeypatch.setenv("SSL_CERT_FILE", str(pem))
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)

    def fake_urlopen(request, timeout=None, context=None):
        return _FakeResponse(b"", status=200)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    assert doctor._head_ok("https://example.invalid") is False


def test_pull_reports_certificate_guidance_without_traceback(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_ca_env(monkeypatch)

    def raise_cert_error(*args, **kwargs):
        raise _wrap_cert_error()

    monkeypatch.setattr("urllib.request.urlopen", raise_cert_error)

    rc = main(["pull", "qwen3-0.6b", "--force", "--cache-dir", str(tmp_path / "cache")])
    captured = capsys.readouterr()

    assert rc == 1
    assert "Cannot verify the HTTPS certificate" in captured.err
    assert "<urlopen error" not in captured.err
    assert "Traceback" not in captured.err
    assert "Traceback" not in captured.out


def test_serve_reports_certificate_guidance_without_traceback(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _clear_ca_env(monkeypatch)

    def raise_cert_error(*args, **kwargs):
        raise _wrap_cert_error()

    monkeypatch.setattr("urllib.request.urlopen", raise_cert_error)

    rc = main(["serve", "--preset", "qwen3-0.6b", "--cache-dir", str(tmp_path / "cache")])
    captured = capsys.readouterr()

    assert rc == 1
    assert "Cannot verify the HTTPS certificate" in captured.err
    assert "<urlopen error" not in captured.err
    assert "Traceback" not in captured.err
    assert "Traceback" not in captured.out
