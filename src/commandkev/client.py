"""Lightweight HTTP client for the CommandKev `/v1/kev/*` API (minimal dependencies).

Designed to be embedded into AI coding agents:

* **Fail-Open by default** — connection errors, timeouts, HTTP errors and malformed
  responses never raise; every method returns a safe value so the agent keeps going:

  ============== ===========================================================================
  method         fallback value
  ============== ===========================================================================
  score_spans    every input span kept (``selected=True``); ``raw_text`` becomes one span
  guard          ``allow=True``, ``blocked=False``
  record_event   empty ledger response, ``advisory=None``
  end_session    ``deleted=False``
  health         ``status="degraded"``
  metrics        ``{"available": False, "error": ...}``
  ============== ===========================================================================

  Fallback responses carry ``fallback_used=True`` / ``fallback_reason="client_*"`` (where the
  schema has those fields). Pass ``strict=True`` to raise :class:`KevClientError` instead.
  Invalid *arguments* (e.g. an unknown ``event_type``) always raise ``pydantic.ValidationError``
  before any request is sent.

* **Minimal dependencies** — the HTTP transport is standard library only
  (``urllib.request``); the async client runs the same calls in a worker thread via
  ``asyncio.to_thread``. Response schema validation uses ``pydantic``.

* **Configuration** — ``base_url`` / ``timeout`` arguments, or the ``COMMANDKEV_BASE_URL`` /
  ``COMMANDKEV_TIMEOUT`` environment variables. Both ``http://127.0.0.1:8081`` and
  ``http://127.0.0.1:8081/v1/kev`` are accepted as base URLs.

Example::

    from commandkev.client import KevClient, append_nudge, selected_text

    kev = KevClient(session_id="task-42")
    res = kev.score_spans(intent=task, raw_text=tool_output, source_type="test_log",
                          tool_name="bash", is_error=exit_code != 0)
    observation = append_nudge(selected_text(res), res.advisory)
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, ValidationError

from . import __version__
from .schemas import (
    FailedAttempt,
    GuardAdvisory,
    GuardRequest,
    GuardResponse,
    GuardSignal,
    HealthResponse,
    ScoredSpan,
    ScoreSpansRequest,
    ScoreSpansResponse,
    SessionDeleteResponse,
    SessionEventRequest,
    SessionEventResponse,
    SpanItem,
)

BASE_URL_ENV = "COMMANDKEV_BASE_URL"
TIMEOUT_ENV = "COMMANDKEV_TIMEOUT"
DEFAULT_BASE_URL = "http://127.0.0.1:8081"
DEFAULT_TIMEOUT = 2.0
API_PREFIX = "/v1/kev"
FALLBACK_BACKEND = "client_fallback"
RAW_TEXT_SPAN_ID = "raw-0000"

EventType = Literal["observation", "action", "failure", "intent", "edit", "bash_ok", "read_only"]
SourceType = Literal["generic", "test_log", "grep_output"]

_M = TypeVar("_M", bound=BaseModel)

__all__ = [
    "AsyncKevClient",
    "KevClient",
    "KevClientError",
    "append_nudge",
    "normalize_base_url",
    "selected_text",
]


class KevClientError(RuntimeError):
    """Raised in ``strict`` mode when the CommandKev server cannot answer properly."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(f"{reason}: {message}")
        self.reason = reason


def normalize_base_url(url: str | None = None) -> str:
    """Return the server root URL (no trailing slash, no ``/v1/kev`` suffix)."""
    raw = (url if url is not None else os.environ.get(BASE_URL_ENV, "")).strip() or DEFAULT_BASE_URL
    if "://" not in raw:
        raw = f"http://{raw}"
    raw = raw.rstrip("/")
    if raw.endswith(API_PREFIX):
        raw = raw[: -len(API_PREFIX)].rstrip("/")
    return raw


def _default_timeout(timeout: float | None) -> float:
    if timeout is not None:
        return float(timeout)
    env = os.environ.get(TIMEOUT_ENV)
    if env:
        try:
            value = float(env)
            if value > 0:
                return value
        except ValueError:
            pass
    return DEFAULT_TIMEOUT


def selected_text(response: ScoreSpansResponse, separator: str = "\n") -> str:
    """Join the selected spans in their original order (the compressed tool output)."""
    return separator.join(span.text for span in response.spans if span.selected)


def append_nudge(text: str, advisory: GuardAdvisory | None) -> str:
    """Append a Guard v2 Soft Nudge as one trailing line (APC-safe: never rewrites history)."""
    if advisory is None or not advisory.recommended_nudge:
        return text
    sep = "" if not text or text.endswith("\n") else "\n"
    return f"{text}{sep}{advisory.recommended_nudge}"


class _Transport:
    """Minimal JSON-over-HTTP transport with Fail-Open error classification."""

    def __init__(self, base_url: str | None, timeout: float | None) -> None:
        self.base_url = normalize_base_url(base_url)
        self.timeout = _default_timeout(timeout)

    def url(self, path: str) -> str:
        return f"{self.base_url}{API_PREFIX}{path}"

    def request(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        """Perform a request; raise ``KevClientError`` with a ``client_*`` reason on failure."""
        data = None
        headers = {"accept": "application/json", "user-agent": f"commandkev-client/{__version__}"}
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["content-type"] = "application/json"
        req = urllib.request.Request(self.url(path), data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
                payload = resp.read()
        except urllib.error.HTTPError as exc:
            detail = ""
            with contextlib.suppress(Exception):  # best effort
                detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise KevClientError(f"client_http_{exc.code}", detail or str(exc)) from exc
        except TimeoutError as exc:
            raise KevClientError("client_timeout", str(exc)) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise KevClientError("client_timeout", str(exc.reason)) from exc
            raise KevClientError("client_connection_error", str(exc.reason)) from exc
        except (ConnectionError, OSError) as exc:
            raise KevClientError("client_connection_error", str(exc)) from exc
        try:
            return json.loads(payload.decode("utf-8")) if payload else {}
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise KevClientError("client_bad_response", str(exc)) from exc


def _parse(model: type[_M], data: Any) -> _M:
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        raise KevClientError("client_bad_response", str(exc)) from exc


class KevClient:
    """Synchronous CommandKev client (standard-library HTTP transport, Fail-Open by default).

    Args:
        base_url: Server root or ``.../v1/kev`` URL (default: ``$COMMANDKEV_BASE_URL`` or
            ``http://127.0.0.1:8081``).
        timeout: Per-request timeout in seconds (default: ``$COMMANDKEV_TIMEOUT`` or 2.0).
        strict: Raise :class:`KevClientError` instead of returning fallback values.
        session_id: Default session id used when a method call does not pass one.
    """

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout: float | None = None,
        strict: bool = False,
        session_id: str | None = None,
    ) -> None:
        self._transport = _Transport(base_url, timeout)
        self.strict = strict
        self.session_id = session_id

    @property
    def base_url(self) -> str:
        return self._transport.base_url

    @property
    def timeout(self) -> float:
        return self._transport.timeout

    def _sid(self, session_id: str | None) -> str | None:
        return session_id if session_id is not None else self.session_id

    def _require_sid(self, session_id: str | None) -> str:
        sid = self._sid(session_id)
        if not sid:
            raise ValueError("session_id is required (pass it or set KevClient(session_id=...))")
        return sid

    def _call(self, method: str, path: str, body: dict[str, Any] | None, model: type[_M]) -> _M:
        return _parse(model, self._transport.request(method, path, body))

    # ------------------------------------------------------------------ API

    def score_spans(
        self,
        *,
        intent: str,
        raw_text: str | None = None,
        spans: Sequence[SpanItem | dict[str, Any]] | None = None,
        source_type: SourceType = "generic",
        token_budget: int = 500,
        session_id: str | None = None,
        update_session: bool = False,
        head_names: list[str] | None = None,
        tool_name: str = "",
        is_error: bool = False,
        target_files: Sequence[str] | None = None,
    ) -> ScoreSpansResponse:
        """Score / select spans of a tool output under ``token_budget``.

        Passing ``session_id`` + ``tool_name`` / ``is_error`` / ``target_files`` also feeds the
        Post-Tool Guard v2 trackers and may return an ``advisory`` with a Soft Nudge.
        """
        req = ScoreSpansRequest(
            session_id=self._sid(session_id),
            intent=intent,
            spans=[
                s if isinstance(s, SpanItem) else SpanItem.model_validate(s) for s in spans or []
            ],
            raw_text=raw_text,
            source_type=source_type,
            token_budget=token_budget,
            head_names=head_names,
            update_session=update_session,
            tool_name=tool_name,
            is_error=is_error,
            target_files=list(target_files or []),
        )
        t0 = time.perf_counter()
        try:
            return self._call(
                "POST", "/score_spans", req.model_dump(exclude_none=True), ScoreSpansResponse
            )
        except KevClientError as exc:
            if self.strict:
                raise
            return _fallback_score_spans(req, exc.reason, t0)

    def guard(
        self,
        *,
        proposed_action: str,
        target_files: Sequence[str] | None = None,
        allowed_scope: Sequence[str] | None = None,
        failed_attempts: Sequence[FailedAttempt | dict[str, Any]] | None = None,
        session_id: str | None = None,
        head_name: str = "guard",
    ) -> GuardResponse:
        """Experimental pre-tool check (``repeat_failure`` / ``scope_drift``)."""
        req = GuardRequest(
            session_id=self._sid(session_id),
            proposed_action=proposed_action,
            target_files=list(target_files or []),
            allowed_scope=list(allowed_scope or []),
            failed_attempts=[
                a if isinstance(a, FailedAttempt) else FailedAttempt.model_validate(a)
                for a in failed_attempts or []
            ],
            head_name=head_name,
        )
        t0 = time.perf_counter()
        try:
            return self._call("POST", "/guard", req.model_dump(exclude_none=True), GuardResponse)
        except KevClientError as exc:
            if self.strict:
                raise
            return _fallback_guard(req, exc.reason, t0)

    def record_event(
        self,
        event_type: EventType,
        text: str = "",
        *,
        session_id: str | None = None,
        error_type: str = "",
        error_message: str = "",
        target_files: Sequence[str] | None = None,
        tool_name: str = "",
        is_error: bool = False,
        max_span_score: float | None = None,
    ) -> SessionEventResponse:
        """Record a session event (``edit`` / ``bash_ok`` / ``read_only`` / ``failure`` / ...)."""
        sid = self._require_sid(session_id)
        req = SessionEventRequest(
            event_type=event_type,
            text=text,
            error_type=error_type,
            error_message=error_message,
            target_files=list(target_files or []),
            tool_name=tool_name,
            is_error=is_error,
            max_span_score=max_span_score,
        )
        path = f"/sessions/{urllib.parse.quote(sid, safe='')}/events"
        try:
            return self._call("POST", path, req.model_dump(exclude_none=True), SessionEventResponse)
        except KevClientError:
            if self.strict:
                raise
            return SessionEventResponse(
                session_id=sid,
                turn_count=0,
                failed_attempt_count=0,
                drift_score=0.0,
                backend_used=FALLBACK_BACKEND,
                advisory=None,
            )

    def end_session(self, session_id: str | None = None) -> SessionDeleteResponse:
        """Evict a session (call when the agent task finishes)."""
        sid = self._require_sid(session_id)
        try:
            return self._call(
                "DELETE",
                f"/sessions/{urllib.parse.quote(sid, safe='')}",
                None,
                SessionDeleteResponse,
            )
        except KevClientError:
            if self.strict:
                raise
            return SessionDeleteResponse(session_id=sid, deleted=False)

    def health(self) -> HealthResponse:
        """Server status; ``status="degraded"`` / ``backend="unreachable"`` when unreachable."""
        try:
            return self._call("GET", "/health", None, HealthResponse)
        except KevClientError:
            if self.strict:
                raise
            return HealthResponse(
                status="degraded",
                version=__version__,
                backend="unreachable",
                mode="active",
                loaded_heads=[],
                active_sessions=0,
                backbone_id="",
            )

    def metrics(self) -> dict[str, Any]:
        """Server telemetry counters (``GET /v1/kev/metrics``)."""
        try:
            data = self._transport.request("GET", "/metrics")
            if not isinstance(data, dict):
                raise KevClientError("client_bad_response", "metrics is not a JSON object")
            return data
        except KevClientError as exc:
            if self.strict:
                raise
            return {"available": False, "error": exc.reason}


class AsyncKevClient:
    """Asyncio wrapper around :class:`KevClient` (runs requests in a worker thread)."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout: float | None = None,
        strict: bool = False,
        session_id: str | None = None,
    ) -> None:
        self.sync = KevClient(base_url, timeout=timeout, strict=strict, session_id=session_id)

    @property
    def base_url(self) -> str:
        return self.sync.base_url

    async def score_spans(self, **kwargs: Any) -> ScoreSpansResponse:
        return await asyncio.to_thread(lambda: self.sync.score_spans(**kwargs))

    async def guard(self, **kwargs: Any) -> GuardResponse:
        return await asyncio.to_thread(lambda: self.sync.guard(**kwargs))

    async def record_event(
        self, event_type: EventType, text: str = "", **kwargs: Any
    ) -> SessionEventResponse:
        return await asyncio.to_thread(lambda: self.sync.record_event(event_type, text, **kwargs))

    async def end_session(self, session_id: str | None = None) -> SessionDeleteResponse:
        return await asyncio.to_thread(lambda: self.sync.end_session(session_id))

    async def health(self) -> HealthResponse:
        return await asyncio.to_thread(self.sync.health)

    async def metrics(self) -> dict[str, Any]:
        return await asyncio.to_thread(self.sync.metrics)


# --------------------------------------------------------------------- fallbacks


def _elapsed_ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


def _fallback_score_spans(req: ScoreSpansRequest, reason: str, t0: float) -> ScoreSpansResponse:
    items = list(req.spans)
    if not items and req.raw_text:
        items = [SpanItem(span_id=RAW_TEXT_SPAN_ID, text=req.raw_text, source_type=req.source_type)]
    spans = [
        ScoredSpan(
            span_id=s.span_id,
            text=s.text,
            protected=s.protected,
            calibrated_prob=0.0,
            ranking_score=0.0,
            selected=True,
            token_count=s.token_count or 0,
        )
        for s in items
    ]
    return ScoreSpansResponse(
        session_id=req.session_id,
        mode="active",
        backend_used=FALLBACK_BACKEND,
        fallback_used=True,
        fallback_reason=reason,
        latency_ms=_elapsed_ms(t0),
        selected_span_ids=[s.span_id for s in spans],
        spans=spans,
        advisory=None,
    )


def _fallback_guard(req: GuardRequest, reason: str, t0: float) -> GuardResponse:
    return GuardResponse(
        session_id=req.session_id,
        mode="active",
        backend_used=FALLBACK_BACKEND,
        fallback_used=True,
        fallback_reason=reason,
        latency_ms=_elapsed_ms(t0),
        allow=True,
        blocked=False,
        reasons=[],
        signal=GuardSignal(
            repeat_failure_prob=0.0,
            scope_drift_prob=0.0,
            repeat_failure_triggered=False,
            scope_drift_triggered=False,
        ),
    )
