"""CommandKev inference engine: Fail-Open timer, GPU semaphore, Dual Score selection, Shadow Mode."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

from .. import __version__
from ..backends.heuristic import HeuristicBackend
from ..backends.protocol import (
    EncodedTextResult,
    GuardBackendResult,
    ScoreSpansBackendResult,
    SignalBackend,
)
from ..chunkers import (
    chunk_grep_output,
    chunk_test_log,
    contains_protected_marker,
    estimate_tokens,
)
from ..config import ServeConfig
from ..schemas import (
    FailedAttempt,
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
    ShadowMetadata,
    SpanItem,
)
from .session import SessionStore

_logger = logging.getLogger(__name__)
_T = TypeVar("_T")


class CommandKevEngine:
    """Async-safe System-1 signal engine wrapping a trainable or heuristic backend."""

    def __init__(
        self,
        config: ServeConfig | None = None,
        *,
        backend: SignalBackend | None = None,
        fallback_backend: HeuristicBackend | None = None,
        gpu_semaphore: asyncio.Semaphore | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config or ServeConfig()
        self.fallback_backend = fallback_backend or HeuristicBackend(
            hidden_size=self.config.adapter.hidden_size,
            backbone_id="heuristic-v1",
        )
        self.backend: SignalBackend = backend if backend is not None else self.fallback_backend
        self._gpu_semaphore = gpu_semaphore
        self._clock = clock
        self._sessions = SessionStore(
            max_sessions=self.config.max_sessions,
            ttl_seconds=self.config.session_ttl_seconds,
            max_failed_attempts=self.config.max_failed_attempts,
            clock=clock,
        )
        # Single-worker executor serializes synchronous GPU/MLX calls safely.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="commandkev-infer")

    @property
    def sessions(self) -> SessionStore:
        return self._sessions

    def set_gpu_semaphore(self, semaphore: asyncio.Semaphore | None) -> None:
        """Inject or replace the external GPU arbitration semaphore."""
        self._gpu_semaphore = semaphore

    def close(self) -> None:
        """Release executor resources."""
        self._executor.shutdown(wait=False)

    def _warmup_sync(self) -> None:
        """Pre-compile backend GPU/Metal kernels on the inference executor thread."""
        if self.backend.backend_name == "heuristic":
            return
        warmup_spans = [
            SpanItem(span_id="warm-0", text="Traceback File src/app.py line 10 ValueError"),
            SpanItem(span_id="warm-1", text="PASSED tests/test_app.py::test_ok in 0.01s"),
        ]
        try:
            self.backend.score_spans(
                intent="Fix ValueError in src/app.py",
                spans=warmup_spans,
            )
            self.backend.score_guard(
                proposed_action="pytest tests/test_app.py",
                failed_history="pytest tests/test_app.py ValueError",
            )
        except Exception as exc:  # pragma: no cover - best-effort startup warmup
            _logger.warning("Backend warmup failed (%s); continuing lazily", type(exc).__name__)

    async def warmup(self) -> None:
        """Warm up non-heuristic backends inside the single-worker inference thread."""
        if self.backend.backend_name == "heuristic":
            return
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, self._warmup_sync)

    async def _run_with_guard(self, fn: Callable[[], _T]) -> tuple[_T | None, str | None]:
        """Run a synchronous backend call with semaphore arbitration and strict Fail-Open timeout."""
        timeout_s = self.config.timeout_ms / 1000.0
        deadline = self._clock() + timeout_s
        sem = self._gpu_semaphore
        acquired = False

        if sem is not None:
            remaining = max(0.0, deadline - self._clock())
            try:
                await asyncio.wait_for(sem.acquire(), timeout=remaining)
                acquired = True
            except TimeoutError:
                _logger.warning(
                    "GPU semaphore acquisition timed out after %dms; falling back",
                    self.config.timeout_ms,
                )
                return None, "semaphore_timeout"

        loop = asyncio.get_running_loop()

        def _deadline_checked_fn() -> _T | None:
            # Skip work if the request already timed out while queued on the executor thread.
            if self._clock() >= deadline:
                return None
            return fn()

        async def _execute_and_release() -> _T | None:
            try:
                return await loop.run_in_executor(self._executor, _deadline_checked_fn)
            finally:
                if acquired and sem is not None:
                    sem.release()

        task = asyncio.create_task(_execute_and_release())

        def _swallow_detached_exc(done_task: asyncio.Task[_T | None]) -> None:
            if not done_task.cancelled():
                _ = done_task.exception()

        remaining = max(0.0, deadline - self._clock())
        try:
            result = await asyncio.wait_for(asyncio.shield(task), timeout=remaining)
            if result is None:
                return None, "timeout"
            return result, None
        except TimeoutError:
            task.add_done_callback(_swallow_detached_exc)
            _logger.warning(
                "Backend inference timed out after %dms; failing open to heuristic",
                self.config.timeout_ms,
            )
            return None, "timeout"
        except Exception as exc:
            _logger.warning(
                "Backend inference raised %s; failing open to heuristic",
                type(exc).__name__,
            )
            return None, f"backend_error:{type(exc).__name__}"

    def _prepare_spans(self, request: ScoreSpansRequest) -> list[SpanItem]:
        spans = list(request.spans)
        if not spans and request.raw_text:
            if request.source_type == "test_log":
                spans = chunk_test_log(request.raw_text)
            elif request.source_type == "grep_output":
                spans = chunk_grep_output(request.raw_text)
            else:
                spans = [
                    SpanItem(
                        span_id="raw-0000",
                        text=request.raw_text,
                        source_type="generic",
                        protected=contains_protected_marker(request.raw_text),
                        token_count=estimate_tokens(request.raw_text),
                    )
                ]

        normalized: list[SpanItem] = []
        for item in spans:
            # Belt-and-suspenders: Traceback / FAILED lines can never lose protection.
            is_protected = item.protected or contains_protected_marker(item.text)
            tok_count = (
                item.token_count if item.token_count is not None else estimate_tokens(item.text)
            )
            normalized.append(
                item.model_copy(
                    update={
                        "protected": is_protected,
                        "token_count": tok_count,
                    }
                )
            )
        return normalized

    def _compute_ranking_scores(
        self,
        spans: list[SpanItem],
        result: ScoreSpansBackendResult,
        *,
        has_session_state: bool,
    ) -> list[float]:
        """Compute budget-selection ranking scores without mutating calibrated probabilities."""
        stale_penalty = self.config.stale_gap_penalty
        session_w = self.config.dual_score_session_weight if has_session_state else 0.0

        ranking_scores: list[float] = []
        for idx, span in enumerate(spans):
            cal_prob = result.calibrated_probs[idx]
            intent_sim = result.intent_sims[idx] if idx < len(result.intent_sims) else cal_prob
            session_sim = result.session_sims[idx] if idx < len(result.session_sims) else 0.0
            stale_gap = max(0.0, session_sim - intent_sim) if has_session_state else 0.0

            score = (
                (1.0 - session_w) * cal_prob
                + session_w * session_sim
                + 0.05 * max(0.0, min(1.0, span.retrieval_score))
                - stale_penalty * stale_gap
            )
            ranking_scores.append(float(score))
        return ranking_scores

    def _select_under_budget(
        self,
        spans: list[SpanItem],
        ranking_scores: list[float],
        token_budget: int,
    ) -> set[int]:
        """Always keep protected spans; fill remaining token budget greedily by ranking score."""
        selected: set[int] = set()
        used_tokens = 0

        for idx, span in enumerate(spans):
            if span.protected:
                selected.add(idx)
                used_tokens += span.token_count or 0

        non_protected = [idx for idx, span in enumerate(spans) if not span.protected]
        non_protected.sort(key=lambda i: (-ranking_scores[i], i))

        for idx in non_protected:
            cost = spans[idx].token_count or 0
            if used_tokens + cost <= token_budget:
                selected.add(idx)
                used_tokens += cost
        return selected

    async def score_spans(self, request: ScoreSpansRequest) -> ScoreSpansResponse:
        """Score candidate spans with Fail-Open protection, Dual Score pruning, and Shadow Mode."""
        t0 = self._clock()
        spans = self._prepare_spans(request)

        if not spans:
            elapsed_ms = (self._clock() - t0) * 1000.0
            return ScoreSpansResponse(
                session_id=request.session_id,
                mode=self.config.mode,
                backend_used=self.backend.backend_name,
                fallback_used=False,
                latency_ms=elapsed_ms,
                selected_span_ids=[],
                spans=[],
                shadow=ShadowMetadata(latency_ms=elapsed_ms, backend=self.backend.backend_name)
                if self.config.mode == "shadow"
                else None,
            )

        session_rec = (
            self._sessions.get_or_create(request.session_id)
            if request.session_id is not None
            else None
        )
        session_state = (
            session_rec.get_coarse_state(
                aggregation=self.config.session_aggregation,
                decay_factor=self.config.session_decay_factor,
            )
            if session_rec is not None
            else None
        )

        fallback_used = False
        fallback_reason: str | None = None
        backend_used = self.backend.backend_name

        if self.backend.backend_name == "heuristic":
            backend_result: ScoreSpansBackendResult = self.backend.score_spans(
                intent=request.intent,
                spans=spans,
                session_state=session_state,
                head_names=request.head_names,
            )
        else:
            guarded_result, reason = await self._run_with_guard(
                lambda: self.backend.score_spans(
                    intent=request.intent,
                    spans=spans,
                    session_state=session_state,
                    head_names=request.head_names,
                )
            )
            if guarded_result is None:
                fallback_used = True
                fallback_reason = reason
                backend_used = self.fallback_backend.backend_name
                backend_result = self.fallback_backend.score_spans(
                    intent=request.intent,
                    spans=spans,
                    session_state=session_state,
                    head_names=request.head_names,
                )
            else:
                backend_result = guarded_result

        if request.update_session and session_rec is not None:
            if backend_result.intent_coarse is not None:
                session_rec.update_coarse_state(backend_result.intent_coarse)
            else:
                enc = self.fallback_backend.encode_texts([request.intent])
                if enc.coarse_vecs.shape[0] > 0:
                    session_rec.update_coarse_state(enc.coarse_vecs[0])

        ranking_scores = self._compute_ranking_scores(
            spans,
            backend_result,
            has_session_state=session_state is not None,
        )
        would_keep_indices = self._select_under_budget(spans, ranking_scores, request.token_budget)
        would_keep_ids = [spans[i].span_id for i in sorted(would_keep_indices)]

        is_shadow = self.config.mode == "shadow"
        elapsed_ms = (self._clock() - t0) * 1000.0

        scored_spans: list[ScoredSpan] = []
        shadow_scores: dict[str, float] = {}
        for idx, span in enumerate(spans):
            per_head = {
                h_name: float(h_probs[idx])
                for h_name, h_probs in backend_result.head_probs.items()
                if idx < len(h_probs)
            }
            cal_prob = float(backend_result.calibrated_probs[idx])
            shadow_scores[span.span_id] = cal_prob
            scored_spans.append(
                ScoredSpan(
                    span_id=span.span_id,
                    text=span.text,
                    protected=span.protected,
                    calibrated_prob=cal_prob,
                    ranking_score=ranking_scores[idx],
                    selected=True if is_shadow else (idx in would_keep_indices),
                    token_count=span.token_count or 0,
                    head_scores=per_head,
                )
            )

        selected_ids = [s.span_id for s in scored_spans if s.selected]
        shadow_meta: ShadowMetadata | None = None
        if is_shadow:
            shadow_meta = ShadowMetadata(
                enabled=True,
                would_keep_span_ids=would_keep_ids,
                scores=shadow_scores,
                latency_ms=elapsed_ms,
                backend=backend_used,
            )
            _logger.info(
                "shadow score_spans session=%s backend=%s kept=%d/%d latency_ms=%.2f",
                request.session_id,
                backend_used,
                len(would_keep_ids),
                len(spans),
                elapsed_ms,
            )

        return ScoreSpansResponse(
            session_id=request.session_id,
            mode=self.config.mode,
            backend_used=backend_used,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
            latency_ms=elapsed_ms,
            selected_span_ids=selected_ids,
            spans=scored_spans,
            shadow=shadow_meta,
        )

    async def guard(self, request: GuardRequest) -> GuardResponse:
        """Evaluate repeat_failure and scope_drift risks with Fail-Open and Shadow Mode."""
        t0 = self._clock()
        session_rec = (
            self._sessions.get_or_create(request.session_id)
            if request.session_id is not None
            else None
        )
        session_state = (
            session_rec.get_coarse_state(
                aggregation=self.config.session_aggregation,
                decay_factor=self.config.session_decay_factor,
            )
            if session_rec is not None
            else None
        )

        combined_failures: list[FailedAttempt] = []
        if session_rec is not None:
            combined_failures.extend(session_rec.failed_attempts)
        combined_failures.extend(request.failed_attempts)

        failed_history_lines: list[str] = []
        for att in combined_failures[-8:]:
            parts = [f"action={att.action}"]
            if att.error_type:
                parts.append(f"error_type={att.error_type}")
            if att.error_message:
                parts.append(f"error={att.error_message}")
            if att.target_files:
                parts.append(f"files={', '.join(att.target_files)}")
            failed_history_lines.append(" | ".join(parts))
        failed_history = "\n".join(failed_history_lines)

        fallback_used = False
        fallback_reason: str | None = None
        backend_used = self.backend.backend_name

        if self.backend.backend_name == "heuristic":
            guard_res: GuardBackendResult = self.backend.score_guard(
                proposed_action=request.proposed_action,
                failed_history=failed_history,
                session_state=session_state,
                target_files=request.target_files,
                allowed_scope=request.allowed_scope,
                failed_attempts=combined_failures,
                head_name=request.head_name,
            )
        else:
            guarded_res, reason = await self._run_with_guard(
                lambda: self.backend.score_guard(
                    proposed_action=request.proposed_action,
                    failed_history=failed_history,
                    session_state=session_state,
                    target_files=request.target_files,
                    allowed_scope=request.allowed_scope,
                    failed_attempts=combined_failures,
                    head_name=request.head_name,
                )
            )
            if guarded_res is None:
                fallback_used = True
                fallback_reason = reason
                backend_used = self.fallback_backend.backend_name
                guard_res = self.fallback_backend.score_guard(
                    proposed_action=request.proposed_action,
                    failed_history=failed_history,
                    session_state=session_state,
                    target_files=request.target_files,
                    allowed_scope=request.allowed_scope,
                    failed_attempts=combined_failures,
                    head_name=request.head_name,
                )
            else:
                guard_res = guarded_res

        eff_repeat_th = self.config.repeat_failure_threshold
        eff_drift_th = self.config.scope_drift_threshold
        head_specs = getattr(self.backend, "head_specs", None)
        if (
            not fallback_used
            and isinstance(head_specs, dict)
            and request.head_name in head_specs
            and head_specs[request.head_name].recommended_threshold is not None
        ):
            rec_ths = head_specs[request.head_name].threshold_vector(default=eff_repeat_th)
            eff_repeat_th, eff_drift_th = rec_ths[0], rec_ths[1]

        repeat_triggered = guard_res.repeat_failure_prob >= eff_repeat_th
        drift_triggered = guard_res.scope_drift_prob >= eff_drift_th

        reasons: list[str] = []
        if repeat_triggered:
            reasons.append("repeat_failure")
        if drift_triggered:
            reasons.append("scope_drift")

        would_block = bool(reasons)
        signal = GuardSignal(
            repeat_failure_prob=float(guard_res.repeat_failure_prob),
            scope_drift_prob=float(guard_res.scope_drift_prob),
            repeat_failure_triggered=repeat_triggered,
            scope_drift_triggered=drift_triggered,
        )

        is_shadow = self.config.mode == "shadow"
        elapsed_ms = (self._clock() - t0) * 1000.0
        shadow_meta: ShadowMetadata | None = None
        if is_shadow:
            shadow_meta = ShadowMetadata(
                enabled=True,
                would_block=would_block,
                scores={
                    "repeat_failure": signal.repeat_failure_prob,
                    "scope_drift": signal.scope_drift_prob,
                },
                latency_ms=elapsed_ms,
                backend=backend_used,
            )
            _logger.info(
                "shadow guard session=%s backend=%s would_block=%s repeat=%.3f drift=%.3f latency_ms=%.2f",
                request.session_id,
                backend_used,
                would_block,
                signal.repeat_failure_prob,
                signal.scope_drift_prob,
                elapsed_ms,
            )

        return GuardResponse(
            session_id=request.session_id,
            mode=self.config.mode,
            backend_used=backend_used,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
            latency_ms=elapsed_ms,
            allow=True if is_shadow else (not would_block),
            blocked=False if is_shadow else would_block,
            reasons=[] if is_shadow else reasons,
            signal=signal,
            shadow=shadow_meta,
        )

    async def record_session_event(
        self,
        session_id: str,
        request: SessionEventRequest,
    ) -> SessionEventResponse:
        """Update session coarse state and failure ledger with an incoming agent event."""
        rec = self._sessions.get_or_create(session_id)
        backend_used = self.backend.backend_name

        if self.backend.backend_name == "heuristic":
            enc: EncodedTextResult = self.backend.encode_texts([request.text])
        else:
            guarded_enc, _reason = await self._run_with_guard(
                lambda: self.backend.encode_texts([request.text])
            )
            if guarded_enc is None:
                backend_used = self.fallback_backend.backend_name
                enc = self.fallback_backend.encode_texts([request.text])
            else:
                enc = guarded_enc

        drift = 0.0
        if enc.coarse_vecs.shape[0] > 0:
            drift = rec.update_coarse_state(enc.coarse_vecs[0])

        if request.event_type == "failure":
            rec.record_failure(
                FailedAttempt(
                    action=request.text,
                    error_type=request.error_type,
                    error_message=request.error_message,
                    target_files=list(request.target_files),
                    timestamp=self._clock(),
                )
            )

        return SessionEventResponse(
            session_id=session_id,
            turn_count=rec.turn_count,
            failed_attempt_count=len(rec.failed_attempts),
            drift_score=drift,
            backend_used=backend_used,
        )

    def delete_session(self, session_id: str) -> SessionDeleteResponse:
        """Delete a session immediately."""
        deleted = self._sessions.delete(session_id)
        return SessionDeleteResponse(session_id=session_id, deleted=deleted)

    def health(self) -> HealthResponse:
        """Return live engine health and loaded head metadata."""
        return HealthResponse(
            status="ok",
            version=__version__,
            backend=self.backend.backend_name,
            mode=self.config.mode,
            loaded_heads=self.backend.loaded_heads,
            active_sessions=self._sessions.active_count,
            backbone_id=self.backend.backbone_id,
        )
