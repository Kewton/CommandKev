"""Integration tests for the dependency-free `commandkev.client` (live HTTP server)."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer

import pytest
from kev_live_server import free_port, live_server
from pydantic import ValidationError

from commandkev.client import (
    AsyncKevClient,
    KevClient,
    KevClientError,
    append_nudge,
    normalize_base_url,
    selected_text,
)
from commandkev.config import ServeConfig
from commandkev.schemas import GuardAdvisory

pytestmark = pytest.mark.integration

FAILING_LOG = "\n".join(
    [
        "tests/test_calc.py::test_add PASSED",
        "tests/test_calc.py::test_divide FAILED",
        "Traceback (most recent call last):",
        '  File "src/calc.py", line 12, in divide_values',
        "ZeroDivisionError: division by zero",
        "FAILED tests/test_calc.py::test_divide - ZeroDivisionError: division by zero",
    ]
)


@pytest.fixture(scope="module")
def active_url() -> Iterator[str]:
    with live_server(ServeConfig(backend="heuristic", mode="active")) as url:
        yield url


@pytest.fixture(scope="module")
def shadow_url() -> Iterator[str]:
    with live_server(ServeConfig(backend="heuristic", mode="shadow")) as url:
        yield url


@pytest.fixture
def dead_url() -> str:
    return f"http://127.0.0.1:{free_port()}"  # nothing listens here


@pytest.fixture
def error_url() -> Iterator[str]:
    """A server that answers every request with HTTP 500 (or slow responses on /slow)."""

    class Handler(BaseHTTPRequestHandler):
        def _reply(self) -> None:
            body = b'{"detail":"boom"}'
            self.send_response(500)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = do_DELETE = _reply  # noqa: N815

        def log_message(self, *args: object) -> None:
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()


@pytest.fixture
def slow_url() -> Iterator[str]:
    """A server that accepts the connection but never answers in time."""
    stop = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def _reply(self) -> None:
            stop.wait(5)

        do_GET = do_POST = do_DELETE = _reply  # noqa: N815

        def log_message(self, *args: object) -> None:
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        stop.set()
        srv.shutdown()


# ----------------------------------------------------------------------- config


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("http://127.0.0.1:8081", "http://127.0.0.1:8081"),
        ("http://127.0.0.1:8081/", "http://127.0.0.1:8081"),
        ("http://127.0.0.1:8081/v1/kev", "http://127.0.0.1:8081"),
        ("http://127.0.0.1:8081/v1/kev/", "http://127.0.0.1:8081"),
        ("127.0.0.1:9000", "http://127.0.0.1:9000"),
        ("https://kev.example/prefix/v1/kev", "https://kev.example/prefix"),
    ],
)
def test_normalize_base_url(raw: str, expected: str) -> None:
    assert normalize_base_url(raw) == expected


def test_env_configuration(monkeypatch: pytest.MonkeyPatch, active_url: str) -> None:
    monkeypatch.setenv("COMMANDKEV_BASE_URL", f"{active_url}/v1/kev")
    monkeypatch.setenv("COMMANDKEV_TIMEOUT", "0.75")
    kev = KevClient()
    assert kev.base_url == active_url and kev.timeout == pytest.approx(0.75)
    assert kev.health().status == "ok"
    monkeypatch.delenv("COMMANDKEV_BASE_URL")
    monkeypatch.delenv("COMMANDKEV_TIMEOUT")
    assert KevClient().base_url == "http://127.0.0.1:8081"


# ----------------------------------------------------------------- happy paths


def test_all_methods_against_live_server(active_url: str) -> None:
    kev = KevClient(active_url, session_id="s-happy")
    h = kev.health()
    assert h.status == "ok" and h.backend == "heuristic" and h.mode == "active"

    res = kev.score_spans(
        intent="Fix ZeroDivisionError",
        raw_text=FAILING_LOG,
        source_type="test_log",
        token_budget=40,
    )
    assert not res.fallback_used and res.session_id == "s-happy"
    assert len(res.spans) > 1 and res.selected_span_ids
    assert "ZeroDivisionError" in selected_text(res)
    assert all(s.selected for s in res.spans if s.protected)

    g = kev.guard(
        proposed_action="pytest tests/test_calc.py",
        target_files=["src/calc.py"],
        allowed_scope=["src/calc.py"],
        failed_attempts=[
            {"action": "pytest tests/test_calc.py", "error_type": "ZeroDivisionError"}
        ],
    )
    assert not g.fallback_used and isinstance(g.allow, bool)

    ev = kev.record_event("failure", "pytest tests/test_calc.py", error_type="ZeroDivisionError")
    assert ev.session_id == "s-happy" and ev.failed_attempt_count == 1
    ev = kev.record_event(
        "edit", "edit src/calc.py", target_files=["src/calc.py"], tool_name="edit"
    )
    assert ev.advisory is not None and ev.advisory.edit_count == 1

    m = kev.metrics()
    assert isinstance(m, dict) and m.get("available") is not False
    assert kev.end_session().deleted is True
    assert kev.end_session().deleted is False  # already evicted


def test_post_tool_guard_v2_semantic_repeat_returns_nudge(active_url: str) -> None:
    kev = KevClient(active_url, session_id="s-repeat")
    nudges = []
    for _ in range(3):
        res = kev.score_spans(
            intent="Fix ZeroDivisionError",
            raw_text=FAILING_LOG,
            source_type="test_log",
            tool_name="bash",
            is_error=True,
        )
        if res.advisory and res.advisory.recommended_nudge:
            nudges.append(res.advisory)
    assert [a.trigger for a in nudges] == ["semantic_error_repeat"]
    out = append_nudge("compressed output", nudges[0])
    assert out.splitlines()[-1].startswith("[Kev Advisory]")
    assert out.splitlines()[0] == "compressed output"


def test_post_tool_guard_v2_stagnation_via_events(active_url: str) -> None:
    kev = KevClient(active_url, session_id="s-stag")
    triggers = [kev.record_event("read_only", tool_name="read").advisory for _ in range(14)]
    assert triggers[-1] is not None and triggers[-1].trigger == "exploration_stagnation"
    assert all(a is None or a.trigger == "none" for a in triggers[:-1])


def test_shadow_mode_never_returns_advisory(shadow_url: str) -> None:
    kev = KevClient(shadow_url, session_id="s-shadow")
    for _ in range(4):
        res = kev.score_spans(
            intent="x",
            raw_text=FAILING_LOG,
            source_type="test_log",
            tool_name="bash",
            is_error=True,
        )
        assert res.advisory is None and res.mode == "shadow"
        assert all(s.selected for s in res.spans)  # shadow keeps everything


def test_async_client(active_url: str) -> None:
    async def run() -> None:
        kev = AsyncKevClient(active_url, session_id="s-async")
        assert (await kev.health()).status == "ok"
        res = await kev.score_spans(intent="x", raw_text=FAILING_LOG, source_type="test_log")
        assert not res.fallback_used
        assert (await kev.record_event("bash_ok", tool_name="bash")).backend_used == "heuristic"
        assert (await kev.guard(proposed_action="ls")).allow in (True, False)
        assert isinstance(await kev.metrics(), dict)
        assert (await kev.end_session()).deleted is True

    asyncio.run(run())


# ------------------------------------------------------------------- fail-open


@pytest.mark.parametrize("which", ["dead_url", "error_url", "slow_url"])
def test_fail_open_contract(which: str, request: pytest.FixtureRequest) -> None:
    url = request.getfixturevalue(which)
    kev = KevClient(url, timeout=0.3, session_id="s-down")
    expected_reason = {
        "dead_url": "client_connection_error",
        "error_url": "client_http_500",
        "slow_url": "client_timeout",
    }[which]

    res = kev.score_spans(intent="x", raw_text=FAILING_LOG, source_type="test_log")
    assert res.fallback_used and res.fallback_reason == expected_reason
    assert [s.span_id for s in res.spans] == ["raw-0000"]
    assert selected_text(res) == FAILING_LOG  # tool output is never lost

    spans = [{"span_id": "a", "text": "one"}, {"span_id": "b", "text": "two", "protected": True}]
    res = kev.score_spans(intent="x", spans=spans)
    assert res.selected_span_ids == ["a", "b"] and selected_text(res) == "one\ntwo"
    assert res.advisory is None

    g = kev.guard(proposed_action="rm -rf /")
    assert g.allow is True and g.blocked is False and g.reasons == []
    assert g.fallback_used and g.fallback_reason == expected_reason

    ev = kev.record_event("failure", "pytest", error_type="E")
    assert ev.advisory is None and ev.backend_used == "client_fallback"
    assert kev.end_session().deleted is False
    h = kev.health()
    assert h.status == "degraded" and h.backend == "unreachable"
    assert kev.metrics() == {"available": False, "error": expected_reason}


def test_strict_mode_raises(dead_url: str, error_url: str) -> None:
    for url, reason in ((dead_url, "client_connection_error"), (error_url, "client_http_500")):
        kev = KevClient(url, timeout=0.3, strict=True, session_id="s")
        for call in (
            lambda k=kev: k.score_spans(intent="x", raw_text="y"),
            lambda k=kev: k.guard(proposed_action="ls"),
            lambda k=kev: k.record_event("bash_ok"),
            lambda k=kev: k.end_session(),
            kev.health,
            kev.metrics,
        ):
            with pytest.raises(KevClientError) as ei:
                call()
            assert ei.value.reason == reason


def test_async_fail_open(dead_url: str) -> None:
    async def run() -> None:
        kev = AsyncKevClient(dead_url, timeout=0.3, session_id="s")
        res = await kev.score_spans(intent="x", raw_text="keep me")
        assert res.fallback_used and selected_text(res) == "keep me"
        assert (await kev.guard(proposed_action="ls")).allow is True

    asyncio.run(run())


def test_invalid_arguments_raise_before_sending(dead_url: str) -> None:
    kev = KevClient(dead_url, session_id="s")
    with pytest.raises(ValidationError):
        kev.record_event("bogus")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        kev.score_spans(intent="x", raw_text="y", token_budget=0)
    with pytest.raises(ValueError, match="session_id"):
        KevClient(dead_url).record_event("bash_ok")


def test_bad_response_fails_open() -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            body = json.dumps({"unexpected": True}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        kev = KevClient(f"http://127.0.0.1:{srv.server_address[1]}", timeout=1)
        g = kev.guard(proposed_action="ls")
        assert g.allow and g.fallback_reason == "client_bad_response"
    finally:
        srv.shutdown()


def test_append_nudge_and_selected_text_helpers() -> None:
    assert append_nudge("out", None) == "out"
    assert append_nudge("out", GuardAdvisory()) == "out"
    adv = GuardAdvisory(trigger="semantic_error_repeat", recommended_nudge="[Kev Advisory] stop")
    assert append_nudge("out", adv) == "out\n[Kev Advisory] stop"
    assert append_nudge("out\n", adv) == "out\n[Kev Advisory] stop"
    assert append_nudge("", adv) == "[Kev Advisory] stop"
