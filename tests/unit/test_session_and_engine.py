"""Unit tests for SessionStore (LRU/TTL) and CommandKevEngine (Fail-Open/Shadow/Semaphore)."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from commandkev.backends.heuristic import HeuristicBackend
from commandkev.backends.protocol import (
    EncodedTextResult,
    GuardBackendResult,
    ScoreSpansBackendResult,
    TrainStepMetrics,
)
from commandkev.config import ServeConfig
from commandkev.core.engine import CommandKevEngine
from commandkev.core.session import SessionStore
from commandkev.schemas import (
    FailedAttempt,
    GuardRequest,
    HeadMeta,
    ScoreSpansRequest,
    SessionEventRequest,
    SpanItem,
)


class _ManualClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _ControllableBackend:
    """Test double simulating slow or failing GPU backends."""

    backend_name: str = "mock_gpu"
    backbone_id: str = "dummy-hash-64"

    def __init__(
        self,
        *,
        hidden_size: int = 32,
        delay_seconds: float = 0.0,
        raise_error: bool = False,
        low_span_prob: float = 0.05,
        guard_probs: tuple[float, float] = (0.92, 0.15),
    ) -> None:
        self.hidden_size = hidden_size
        self.delay_seconds = delay_seconds
        self.raise_error = raise_error
        self.low_span_prob = low_span_prob
        self.guard_probs = guard_probs
        self.active_calls = 0
        self.max_concurrent_calls = 0
        self.completed_event = threading.Event()

    @property
    def loaded_heads(self) -> list[str]:
        return ["span_scorer", "guard"]

    def _run_hook(self) -> None:
        self.active_calls += 1
        self.max_concurrent_calls = max(self.max_concurrent_calls, self.active_calls)
        try:
            if self.delay_seconds > 0.0:
                time.sleep(self.delay_seconds)
            if self.raise_error:
                raise RuntimeError("simulated GPU failure")
        finally:
            self.active_calls -= 1
            self.completed_event.set()

    def encode_texts(self, texts: list[str]) -> EncodedTextResult:
        self._run_hook()
        arr = np.ones((len(texts), self.hidden_size), dtype=np.float32) * 0.25
        return EncodedTextResult(repr_vecs=arr, coarse_vecs=arr.copy())

    def score_spans(
        self,
        *,
        intent: str,
        spans: list[SpanItem],
        session_state: np.ndarray | None = None,
        head_names: list[str] | None = None,
    ) -> ScoreSpansBackendResult:
        del intent, session_state
        self._run_hook()
        probs = [self.low_span_prob for _ in spans]
        active = head_names or ["span_scorer"]
        return ScoreSpansBackendResult(
            calibrated_probs=probs,
            raw_logits=[-2.9 for _ in spans],
            head_probs={h: list(probs) for h in active},
            intent_sims=[0.1 for _ in spans],
            session_sims=[0.9 for _ in spans],
            intent_coarse=np.ones((self.hidden_size,), dtype=np.float32),
        )

    def score_guard(
        self,
        *,
        proposed_action: str,
        failed_history: str,
        session_state: np.ndarray | None = None,
        target_files: list[str] | None = None,
        allowed_scope: list[str] | None = None,
        failed_attempts: list[FailedAttempt] | None = None,
        head_name: str = "guard",
    ) -> GuardBackendResult:
        del proposed_action, failed_history, session_state, target_files
        del allowed_scope, failed_attempts, head_name
        self._run_hook()
        return GuardBackendResult(
            repeat_failure_prob=self.guard_probs[0],
            scope_drift_prob=self.guard_probs[1],
            repeat_failure_logit=2.4,
            scope_drift_logit=-1.7,
        )

    def train_step_spans(
        self, micro_batches: list[dict[str, Any]], **kwargs: Any
    ) -> TrainStepMetrics:
        raise NotImplementedError

    def train_step_guard(
        self, micro_batches: list[dict[str, Any]], **kwargs: Any
    ) -> TrainStepMetrics:
        raise NotImplementedError

    def save_weights(self, path: str | Path) -> tuple[Path, Path]:
        raise NotImplementedError

    def load_weights(self, path: str | Path, *, mount_head_name: str | None = None) -> HeadMeta:
        raise NotImplementedError


class TestSessionStore:
    def test_lru_eviction_and_ttl_gc(self) -> None:
        clock = _ManualClock()
        store = SessionStore(max_sessions=2, ttl_seconds=60.0, clock=clock)

        s1 = store.get_or_create("s1")
        s1.update_coarse_state(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
        clock.advance(10.0)
        store.get_or_create("s2")
        clock.advance(10.0)
        # Touch s1 so s2 becomes least recently used
        assert store.get("s1") is not None
        store.get_or_create("s3")

        assert store.get("s2") is None
        assert store.get("s1") is not None
        assert store.get("s3") is not None

        # Advance past TTL -> all evicted
        clock.advance(65.0)
        assert store.active_count == 0
        assert store.get("s1") is None

    def test_coarse_state_aggregations_and_failure_ledger(self) -> None:
        store = SessionStore(max_failed_attempts=2)
        rec = store.get_or_create("s1")

        d0 = rec.update_coarse_state(np.array([1.0, 0.0], dtype=np.float32))
        d1 = rec.update_coarse_state(np.array([0.0, 1.0], dtype=np.float32))
        d2 = rec.update_coarse_state(np.array([0.0, 1.0], dtype=np.float32))
        assert d0 == pytest.approx(0.0)
        assert d1 == pytest.approx(1.0, abs=1e-5)
        assert d2 == pytest.approx(0.0, abs=1e-5)

        last_vec = rec.get_coarse_state(aggregation="last")
        weighted_vec = rec.get_coarse_state(aggregation="weighted", decay_factor=0.5)
        attn_vec = rec.get_coarse_state(aggregation="attention")
        assert last_vec is not None and np.allclose(last_vec, [0.0, 1.0])
        assert weighted_vec is not None and weighted_vec[1] > weighted_vec[0]
        assert attn_vec is not None and attn_vec[1] > attn_vec[0]

        rec.record_failure(FailedAttempt(action="cmd1", error_type="E1"))
        rec.record_failure(FailedAttempt(action="cmd2", error_type="E2"))
        rec.record_failure(FailedAttempt(action="cmd3", error_type="E3"))
        assert len(rec.failed_attempts) == 2
        rendered = rec.format_failed_history()
        assert "cmd1" not in rendered
        assert "cmd2" in rendered and "cmd3" in rendered


class TestEngineSafetyGuarantees:
    async def test_fail_open_on_artificial_delay_and_preserves_protected_spans(self) -> None:
        slow_backend = _ControllableBackend(delay_seconds=0.25)
        sem = asyncio.Semaphore(1)
        engine = CommandKevEngine(
            ServeConfig(timeout_ms=40, mode="active"),
            backend=slow_backend,
            gpu_semaphore=sem,
        )
        try:
            req = ScoreSpansRequest(
                session_id="sess-timeout",
                intent="fix division bug in calc.py",
                token_budget=5,  # intentionally tiny budget
                spans=[
                    SpanItem(
                        span_id="noise",
                        text="all unrelated checks passed smoothly",
                        protected=False,
                    ),
                    SpanItem(
                        span_id="tb",
                        text="Traceback (most recent call last):\n  File 'calc.py', line 9\nFAILED test_div",
                        protected=False,  # caller omitted protected flag; engine must still protect!
                    ),
                ],
            )
            t0 = time.monotonic()
            resp = await engine.score_spans(req)
            elapsed_ms = (time.monotonic() - t0) * 1000.0

            assert resp.fallback_used is True
            assert resp.fallback_reason == "timeout"
            assert resp.backend_used == "heuristic"
            assert elapsed_ms < 180.0
            # Traceback/FAILED span MUST be protected and selected despite tiny budget
            tb_span = next(s for s in resp.spans if s.span_id == "tb")
            assert tb_span.protected is True
            assert tb_span.selected is True
            assert "tb" in resp.selected_span_ids

            # Semaphore must NOT be released prematurely while the worker is still running!
            assert sem.locked() is True
            await asyncio.to_thread(slow_backend.completed_event.wait, 1.0)
            await asyncio.sleep(0.02)
            assert sem.locked() is False
        finally:
            engine.close()

    async def test_fail_open_on_semaphore_contention_and_backend_exception(self) -> None:
        sem = asyncio.Semaphore(1)
        await sem.acquire()  # simulate Heavy Lane holding GPU
        backend = _ControllableBackend(delay_seconds=0.0)
        engine = CommandKevEngine(
            ServeConfig(timeout_ms=30),
            backend=backend,
            gpu_semaphore=sem,
        )
        try:
            resp = await engine.guard(
                GuardRequest(
                    proposed_action="pytest tests/test_a.py",
                    failed_attempts=[FailedAttempt(action="pytest tests/test_a.py")],
                )
            )
            assert resp.fallback_used is True
            assert resp.fallback_reason == "semaphore_timeout"
            assert resp.backend_used == "heuristic"
        finally:
            sem.release()
            engine.close()

        err_backend = _ControllableBackend(raise_error=True)
        err_engine = CommandKevEngine(ServeConfig(timeout_ms=200), backend=err_backend)
        try:
            resp2 = await err_engine.score_spans(
                ScoreSpansRequest(
                    intent="check",
                    spans=[SpanItem(span_id="s1", text="FAILED test_x")],
                )
            )
            assert resp2.fallback_used is True
            assert resp2.fallback_reason == "backend_error:RuntimeError"
            assert "s1" in resp2.selected_span_ids
        finally:
            err_engine.close()

    async def test_calibrated_prob_is_separated_from_dual_score_ranking_score(self) -> None:
        mock = _ControllableBackend(low_span_prob=0.60)
        engine = CommandKevEngine(
            ServeConfig(
                timeout_ms=300,
                stale_gap_penalty=0.20,
                dual_score_session_weight=0.25,
            ),
            backend=mock,
        )
        try:
            await engine.record_session_event(
                "s-dual",
                SessionEventRequest(event_type="intent", text="initial session context"),
            )
            resp = await engine.score_spans(
                ScoreSpansRequest(
                    session_id="s-dual",
                    intent="fix parser",
                    spans=[SpanItem(span_id="c1", text="def parse(): pass")],
                )
            )
            span = resp.spans[0]
            assert span.calibrated_prob == pytest.approx(0.60)
            # Ranking score applies session blending & stale_gap penalty without altering calibrated_prob
            assert span.ranking_score != pytest.approx(span.calibrated_prob)
        finally:
            engine.close()

    async def test_shadow_mode_is_strictly_non_destructive(self) -> None:
        mock = _ControllableBackend(low_span_prob=0.05, guard_probs=(0.95, 0.85))
        engine = CommandKevEngine(
            ServeConfig(mode="shadow", timeout_ms=300),
            backend=mock,
        )
        try:
            spans_resp = await engine.score_spans(
                ScoreSpansRequest(
                    session_id="s-shadow",
                    intent="fix bug",
                    token_budget=5,
                    spans=[
                        SpanItem(span_id="a", text="long noisy log output " * 10),
                        SpanItem(span_id="b", text="FAILED test_bug"),
                    ],
                )
            )
            assert spans_resp.mode == "shadow"
            assert set(spans_resp.selected_span_ids) == {"a", "b"}
            assert all(s.selected is True for s in spans_resp.spans)
            assert spans_resp.shadow is not None
            assert spans_resp.shadow.would_keep_span_ids == ["b"]

            guard_resp = await engine.guard(
                GuardRequest(
                    session_id="s-shadow",
                    proposed_action="edit unrelated/file.py",
                )
            )
            assert guard_resp.mode == "shadow"
            assert guard_resp.allow is True
            assert guard_resp.blocked is False
            assert guard_resp.reasons == []
            assert guard_resp.signal.repeat_failure_triggered is True
            assert guard_resp.shadow is not None
            assert guard_resp.shadow.would_block is True
        finally:
            engine.close()

    async def test_heuristic_guard_detects_repeat_failure_and_scope_drift(self) -> None:
        engine = CommandKevEngine(ServeConfig(mode="active"), backend=HeuristicBackend())
        try:
            await engine.record_session_event(
                "s-guard",
                SessionEventRequest(
                    event_type="failure",
                    text="pytest tests/test_parser.py",
                    error_type="AssertionError",
                    error_message="expected 2 got 1",
                    target_files=["src/parser.py"],
                ),
            )
            resp = await engine.guard(
                GuardRequest(
                    session_id="s-guard",
                    proposed_action="pytest tests/test_parser.py",
                    target_files=["docs/unrelated.md"],
                    allowed_scope=["src/parser.py", "tests/test_parser.py"],
                )
            )
            assert resp.blocked is True
            assert resp.allow is False
            assert "repeat_failure" in resp.reasons
            assert "scope_drift" in resp.reasons
        finally:
            engine.close()
