"""CommandKev inference engine: Fail-Open timer, GPU semaphore, Dual Score selection, Shadow Mode."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

import numpy as np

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
    ShadowMetadata,
    SpanItem,
)
from .session import SessionRecord, SessionStore, extract_error_type

_logger = logging.getLogger(__name__)
_T = TypeVar("_T")


def _release_accelerator_memory() -> None:
    """Best-effort GC + accelerator cache release after dropping a backend."""
    import gc
    import sys

    gc.collect()
    mx = sys.modules.get("mlx.core")
    if mx is not None:
        clear = getattr(mx, "clear_cache", None) or getattr(
            getattr(mx, "metal", None), "clear_cache", None
        )
        if callable(clear):
            try:
                clear()
            except Exception:  # pragma: no cover - platform dependent
                _logger.debug("mlx clear_cache failed", exc_info=True)
    torch = sys.modules.get("torch")
    if torch is not None:
        for dev in ("cuda", "mps"):
            mod = getattr(torch, dev, None)
            try:
                if mod is not None and mod.is_available():
                    mod.empty_cache()
            except Exception:  # pragma: no cover - platform dependent
                _logger.debug("torch.%s.empty_cache failed", dev, exc_info=True)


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
        self._gpu_semaphore = (
            gpu_semaphore
            if gpu_semaphore is not None
            else asyncio.Semaphore(self.config.max_concurrent_forwards)
        )
        self._clock = clock
        self._sessions = SessionStore(
            max_sessions=self.config.max_sessions,
            ttl_seconds=self.config.session_ttl_seconds,
            max_failed_attempts=self.config.max_failed_attempts,
            error_history_size=self.config.semantic_error_history_size,
            clock=clock,
        )
        self._switching = False
        self._swap_lock = asyncio.Lock()
        # Single-worker executor serializes synchronous GPU/MLX calls safely.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="commandkev-infer")
        self._latencies_ms: deque[float] = deque(maxlen=4096)
        self._metrics: dict[str, int] = {
            "kev_requests": 0,
            "kev_score_spans_requests": 0,
            "kev_guard_requests": 0,
            "kev_event_requests": 0,
            "kev_fallbacks": 0,
            "tokens_in": 0,
            "tokens_out": 0,
            "guard_triggers": 0,
            "advisory_semantic_repeat": 0,
            "advisory_stagnation": 0,
        }
        self._session_metrics: dict[str, dict[str, int]] = {}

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
        self._warmup_backend(self.backend)

    def _warmup_backend(self, backend: SignalBackend) -> None:
        if backend.backend_name == "heuristic":
            return
        warmup_spans = [
            SpanItem(span_id="warm-0", text="Traceback File src/app.py line 10 ValueError"),
            SpanItem(span_id="warm-1", text="PASSED tests/test_app.py::test_ok in 0.01s"),
        ]
        try:
            backend.score_spans(
                intent="Fix ValueError in src/app.py",
                spans=warmup_spans,
            )
            backend.score_guard(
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

    async def _call_backend(
        self, fn: Callable[[SignalBackend], _T]
    ) -> tuple[_T, str, bool, str | None]:
        """Run `fn` on the serving backend with Fail-Open.

        Returns `(result, backend_used, fallback_used, fallback_reason)`. While a backend swap is
        in progress, requests are answered by the heuristic fallback immediately (reason
        `switching`) instead of waiting for `timeout_ms` behind the loading executor.
        """
        fallback = self.fallback_backend
        if self._switching:
            return fn(fallback), fallback.backend_name, True, "switching"
        backend = self.backend
        if backend.backend_name == "heuristic":
            return fn(backend), backend.backend_name, False, None
        result, reason = await self._run_with_guard(lambda: fn(backend))
        if result is None:
            return fn(fallback), fallback.backend_name, True, reason
        return result, backend.backend_name, False, None

    @property
    def switching(self) -> bool:
        """True while `swap_backend()` is releasing / loading / warming up a backend."""
        return self._switching

    async def swap_backend(
        self,
        loader: Callable[[], SignalBackend | None],
        *,
        reset_sessions: bool = True,
        config_updates: dict[str, Any] | None = None,
    ) -> SignalBackend:
        """Hot-swap the serving backend without holding two models in memory.

        1. Mark the engine as switching (requests fail open to the heuristic immediately).
        2. Drop the old backend and release accelerator caches.
        3. Build + warm up the new backend via `loader()` on the inference executor thread
           (`None` means "serve with the heuristic backend").
        4. Install it and clear the switching flag.

        Sessions are reset because coarse states from a different model live in an incompatible
        latent space. If loading fails, the engine stays on the heuristic backend and re-raises.
        """
        async with self._swap_lock:
            self._switching = True
            self.backend = self.fallback_backend  # drop the only engine reference to the old one
            if reset_sessions:
                self._sessions.clear()
            loop = asyncio.get_running_loop()
            try:
                new_backend = await loop.run_in_executor(
                    self._executor, self._release_and_load, loader
                )
                self.backend = new_backend if new_backend is not None else self.fallback_backend
                if config_updates:
                    self.config = self.config.model_copy(update=config_updates)
                return self.backend
            except BaseException:
                self.backend = self.fallback_backend
                raise
            finally:
                if reset_sessions:
                    self._sessions.clear()
                self._switching = False

    def _release_and_load(self, loader: Callable[[], SignalBackend | None]) -> SignalBackend | None:
        _release_accelerator_memory()
        backend = loader()
        if backend is not None:
            self._warmup_backend(backend)
        return backend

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

        backend_result: ScoreSpansBackendResult
        backend_result, backend_used, fallback_used, fallback_reason = await self._call_backend(
            lambda b: b.score_spans(
                intent=request.intent,
                spans=spans,
                session_state=session_state,
                head_names=request.head_names,
            )
        )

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
        advisory: GuardAdvisory | None = None
        if session_rec is not None:
            tool_low = request.tool_name.strip().lower()
            if request.is_error:
                err_idx = self._select_error_span_index(spans, backend_result.calibrated_probs)
                repr_vec: np.ndarray | None = None
                if (
                    backend_result.span_repr_vecs is not None
                    and err_idx < backend_result.span_repr_vecs.shape[0]
                ):
                    repr_vec = backend_result.span_repr_vecs[err_idx]
                session_rec.record_error_observation(
                    spans[err_idx].text,
                    repr_vec=repr_vec,
                    min_cos64=self.config.semantic_error_min_cos64,
                    hybrid_threshold=self.config.semantic_error_hybrid_threshold,
                )
                advisory = self._evaluate_session_advisory(
                    session_rec,
                    check_semantic_error=True,
                    check_stagnation=True,
                )
            elif tool_low in {"read", "grep", "glob", "read_only_bash"}:
                max_prob = (
                    max(backend_result.calibrated_probs)
                    if backend_result.calibrated_probs
                    else None
                )
                session_rec.record_read_observation(
                    max_span_score=max_prob,
                    cold_threshold=self.config.stagnation_cold_relevance_threshold,
                )
                advisory = self._evaluate_session_advisory(
                    session_rec,
                    check_semantic_error=False,
                    check_stagnation=True,
                )
            elif tool_low == "bash":
                session_rec.record_bash_success()
                advisory = self._evaluate_session_advisory(
                    session_rec,
                    check_semantic_error=False,
                    check_stagnation=True,
                )
            elif tool_low in {"edit", "write"}:
                session_rec.record_source_edit(
                    request.target_files,
                    is_explicit_edit=(tool_low == "edit"),
                )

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
        toks_in = sum(s.token_count for s in scored_spans)
        toks_out = sum(s.token_count for s in scored_spans if s.selected)
        self._record_telemetry(
            kind="score_spans",
            session_id=request.session_id,
            latency_ms=elapsed_ms,
            fallback_used=fallback_used,
            tokens_in=toks_in,
            tokens_out=toks_out,
            advisory_trigger=advisory.trigger if advisory is not None else "none",
        )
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
            advisory=advisory,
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

        guard_res: GuardBackendResult
        guard_res, backend_used, fallback_used, fallback_reason = await self._call_backend(
            lambda b: b.score_guard(
                proposed_action=request.proposed_action,
                failed_history=failed_history,
                session_state=session_state,
                target_files=request.target_files,
                allowed_scope=request.allowed_scope,
                failed_attempts=combined_failures,
                head_name=request.head_name,
            )
        )

        eff_repeat_th = self.config.repeat_failure_threshold
        eff_drift_th = self.config.scope_drift_threshold
        head_specs = getattr(self.backend, "head_specs", None) if not fallback_used else None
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
        self._record_telemetry(
            kind="guard",
            session_id=request.session_id,
            latency_ms=elapsed_ms,
            fallback_used=fallback_used,
            guard_triggered=would_block,
        )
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

    @staticmethod
    def _select_error_span_index(spans: list[SpanItem], probs: list[float]) -> int:
        """Select the most informative error-bearing span index (preferring root traceback tail)."""
        for idx in range(len(spans) - 1, -1, -1):
            if extract_error_type(spans[idx].text):
                return idx
        for idx in range(len(spans) - 1, -1, -1):
            if spans[idx].protected:
                return idx
        if probs and len(probs) == len(spans):
            return max(range(len(spans)), key=lambda i: probs[i])
        return len(spans) - 1

    def _evaluate_session_advisory(
        self,
        session_rec: SessionRecord,
        *,
        check_semantic_error: bool,
        check_stagnation: bool,
    ) -> GuardAdvisory | None:
        """Evaluate Guard v2 advisory while enforcing shadow-mode non-intervention."""
        is_shadow = self.config.mode == "shadow"
        advisory = session_rec.evaluate_advisory(
            check_semantic_error=check_semantic_error,
            check_stagnation=check_stagnation,
            cooldown_turns=self.config.advisory_cooldown_turns,
            error_streak_threshold=self.config.semantic_error_streak_threshold,
            read_only_streak_threshold=self.config.stagnation_read_only_streak,
            cold_read_streak_threshold=self.config.stagnation_cold_read_streak,
            no_edit_turn_cap=self.config.stagnation_no_edit_turn_cap,
            record_fire=True,
        )
        if is_shadow:
            if advisory.trigger != "none":
                _logger.info(
                    "shadow advisory session=%s trigger=%s reason=%s",
                    session_rec.session_id,
                    advisory.trigger,
                    advisory.reason,
                )
            return None
        return advisory

    async def record_session_event(
        self,
        session_id: str,
        request: SessionEventRequest,
    ) -> SessionEventResponse:
        """Update session coarse state, failure ledger, and Guard v2 trackers."""
        rec = self._sessions.get_or_create(session_id)
        advisory: GuardAdvisory | None = None
        drift = 0.0
        backend_used = self.backend.backend_name

        if request.event_type == "edit":
            is_explicit_edit = request.tool_name.strip().lower() != "write"
            rec.record_source_edit(
                list(request.target_files),
                is_explicit_edit=is_explicit_edit,
            )
            if self.config.mode != "shadow":
                advisory = GuardAdvisory(
                    trigger="none",
                    consecutive_same_error=rec.consecutive_same_error,
                    last_error_cosine_sim=round(rec.last_error_cosine_sim, 4),
                    last_error_hybrid_sim=round(rec.last_error_hybrid_sim, 4),
                    read_only_streak=rec.read_only_streak,
                    cold_read_streak=rec.cold_read_streak,
                    edit_count=rec.source_edit_count,
                )
        elif request.event_type == "bash_ok":
            rec.record_bash_success()
            advisory = self._evaluate_session_advisory(
                rec,
                check_semantic_error=False,
                check_stagnation=True,
            )
        elif request.event_type == "read_only":
            rec.record_read_observation(
                max_span_score=request.max_span_score,
                cold_threshold=self.config.stagnation_cold_relevance_threshold,
            )
            advisory = self._evaluate_session_advisory(
                rec,
                check_semantic_error=False,
                check_stagnation=True,
            )
        else:
            enc: EncodedTextResult
            enc, backend_used, _fallback_used, _reason = await self._call_backend(
                lambda b: b.encode_texts([request.text])
            )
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
                err_text = request.text
                if request.error_message and request.error_message not in err_text:
                    err_text = f"{err_text}\n{request.error_message}".strip()
                repr_vec = enc.repr_vecs[0] if enc.repr_vecs.shape[0] > 0 else None
                rec.record_error_observation(
                    err_text,
                    repr_vec=repr_vec,
                    explicit_error_type=request.error_type,
                    min_cos64=self.config.semantic_error_min_cos64,
                    hybrid_threshold=self.config.semantic_error_hybrid_threshold,
                )
                advisory = self._evaluate_session_advisory(
                    rec,
                    check_semantic_error=True,
                    check_stagnation=True,
                )

        self._record_telemetry(
            kind="event",
            session_id=session_id,
            latency_ms=0.0,
            fallback_used=False,
            advisory_trigger=advisory.trigger if advisory is not None else "none",
        )
        return SessionEventResponse(
            session_id=session_id,
            turn_count=rec.turn_count,
            failed_attempt_count=len(rec.failed_attempts),
            drift_score=drift,
            backend_used=backend_used,
            advisory=advisory,
        )

    def _record_telemetry(
        self,
        *,
        kind: str,
        session_id: str | None,
        latency_ms: float,
        fallback_used: bool,
        tokens_in: int = 0,
        tokens_out: int = 0,
        guard_triggered: bool = False,
        advisory_trigger: str = "none",
    ) -> None:
        self._metrics["kev_requests"] += 1
        if kind == "score_spans":
            self._metrics["kev_score_spans_requests"] += 1
            self._latencies_ms.append(float(latency_ms))
        elif kind == "guard":
            self._metrics["kev_guard_requests"] += 1
            self._latencies_ms.append(float(latency_ms))
        elif kind == "event":
            self._metrics["kev_event_requests"] += 1
        if fallback_used:
            self._metrics["kev_fallbacks"] += 1
        self._metrics["tokens_in"] += int(tokens_in)
        self._metrics["tokens_out"] += int(tokens_out)
        if guard_triggered:
            self._metrics["guard_triggers"] += 1
        if advisory_trigger == "semantic_error_repeat":
            self._metrics["advisory_semantic_repeat"] += 1
        elif advisory_trigger == "exploration_stagnation":
            self._metrics["advisory_stagnation"] += 1

        if session_id:
            sm = self._session_metrics.setdefault(
                session_id,
                {
                    "kev_requests": 0,
                    "kev_fallbacks": 0,
                    "tokens_in": 0,
                    "tokens_out": 0,
                    "guard_triggers": 0,
                    "advisory_semantic_repeat": 0,
                    "advisory_stagnation": 0,
                },
            )
            sm["kev_requests"] += 1
            if fallback_used:
                sm["kev_fallbacks"] += 1
            sm["tokens_in"] += int(tokens_in)
            sm["tokens_out"] += int(tokens_out)
            if guard_triggered:
                sm["guard_triggers"] += 1
            if advisory_trigger == "semantic_error_repeat":
                sm["advisory_semantic_repeat"] += 1
            elif advisory_trigger == "exploration_stagnation":
                sm["advisory_stagnation"] += 1

    def metrics(self) -> dict[str, Any]:
        """Return live telemetry summary (latency percentiles, fallbacks, token savings, guard triggers)."""
        lats = list(self._latencies_ms)
        p50 = round(float(np.percentile(lats, 50)), 2) if lats else 0.0
        p95 = round(float(np.percentile(lats, 95)), 2) if lats else 0.0
        return {
            **self._metrics,
            "kev_latency_p50_ms": p50,
            "kev_latency_p95_ms": p95,
            "active_sessions": self._sessions.active_count,
            "max_concurrent_forwards": self.config.max_concurrent_forwards,
            "backend": self.backend.backend_name,
            "mode": self.config.mode,
            "sessions": dict(self._session_metrics),
        }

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
            switching=self._switching,
        )
