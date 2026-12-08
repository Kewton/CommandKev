"""Zero-dependency deterministic fallback backend for cold-start and Fail-Open operation."""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from ..chunkers.test_log import contains_protected_marker
from ..schemas import FailedAttempt, HeadMeta, SpanItem
from .protocol import (
    EncodedTextResult,
    GuardBackendResult,
    ScoreSpansBackendResult,
    TrainStepMetrics,
)

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_./-]{1,}")
_PATH_RE = re.compile(r"[A-Za-z0-9_./-]+\.(?:py|ts|tsx|js|rs|go|java|cpp|c|h|yaml|yml|json|toml)")
_ERROR_KW_RE = re.compile(
    r"(?:Traceback|FAILED|ERROR|AssertionError|TypeError|ValueError|KeyError|AttributeError|Exception)",
    re.IGNORECASE,
)


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _logit(p: float) -> float:
    clipped = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(clipped / (1.0 - clipped))


def _tokenize(text: str) -> set[str]:
    return {tok.lower() for tok in _TOKEN_RE.findall(text)}


def _extract_paths(text: str) -> set[str]:
    return {m.lower() for m in _PATH_RE.findall(text)}


def _hash_embed(text: str, dim: int) -> np.ndarray:
    vec = np.zeros((dim,), dtype=np.float32)
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return vec
    for tok in tokens:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class HeuristicBackend:
    """Deterministic, zero-ML-dependency backend used for cold start and Fail-Open."""

    backend_name: str = "heuristic"

    def __init__(self, *, hidden_size: int = 64, backbone_id: str = "heuristic-v1") -> None:
        self.hidden_size = hidden_size
        self.backbone_id = backbone_id
        self._heads: list[str] = ["span_scorer", "guard"]

    @property
    def loaded_heads(self) -> list[str]:
        return list(self._heads)

    def encode_texts(self, texts: list[str]) -> EncodedTextResult:
        if not texts:
            empty = np.zeros((0, self.hidden_size), dtype=np.float32)
            return EncodedTextResult(repr_vecs=empty, coarse_vecs=empty)
        vecs = np.stack([_hash_embed(t, self.hidden_size) for t in texts], axis=0)
        return EncodedTextResult(repr_vecs=vecs, coarse_vecs=vecs.copy())

    def score_spans(
        self,
        *,
        intent: str,
        spans: list[SpanItem],
        session_state: np.ndarray | None = None,
        head_names: list[str] | None = None,
    ) -> ScoreSpansBackendResult:
        if not spans:
            return ScoreSpansBackendResult(calibrated_probs=[], raw_logits=[])

        intent_tokens = _tokenize(intent)
        intent_paths = _extract_paths(intent)
        intent_vec = _hash_embed(intent, self.hidden_size)

        probs: list[float] = []
        logits: list[float] = []
        intent_sims: list[float] = []
        session_sims: list[float] = []
        span_vecs: list[np.ndarray] = []

        for span in spans:
            span_tokens = _tokenize(span.text)
            span_paths = _extract_paths(span.text)
            span_vec = _hash_embed(span.text, self.hidden_size)
            span_vecs.append(span_vec)

            overlap = (
                len(intent_tokens & span_tokens) / max(len(intent_tokens), 1)
                if intent_tokens
                else 0.0
            )
            path_match = 1.0 if (intent_paths and (intent_paths & span_paths)) else 0.0
            has_error = 1.0 if _ERROR_KW_RE.search(span.text) else 0.0
            is_protected = span.protected or contains_protected_marker(span.text)

            i_sim = max(0.0, _cosine(intent_vec, span_vec))
            s_sim = (
                max(0.0, _cosine(session_state, span_vec))
                if session_state is not None and session_state.shape == (self.hidden_size,)
                else 0.0
            )
            intent_sims.append(i_sim)
            session_sims.append(s_sim)

            raw = (
                -1.8
                + (2.4 if is_protected else 0.0)
                + (1.4 * has_error)
                + (1.8 * path_match)
                + (2.2 * overlap)
                + (0.8 * max(0.0, min(1.0, span.retrieval_score)))
                + (0.5 * i_sim)
            )
            prob = _sigmoid(raw)
            probs.append(prob)
            logits.append(raw)

        active_heads = head_names or ["span_scorer"]
        head_probs = {name: list(probs) for name in active_heads}
        return ScoreSpansBackendResult(
            calibrated_probs=probs,
            raw_logits=logits,
            head_probs=head_probs,
            intent_sims=intent_sims,
            session_sims=session_sims,
            intent_coarse=intent_vec,
            span_repr_vecs=np.stack(span_vecs, axis=0) if span_vecs else None,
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
        del session_state, head_name
        action_tokens = _tokenize(proposed_action)
        action_files = {f.lower() for f in (target_files or [])} | _extract_paths(proposed_action)

        max_repeat_sim = 0.0
        if failed_attempts:
            for attempt in failed_attempts:
                att_tokens = _tokenize(
                    f"{attempt.action} {attempt.error_type} {attempt.error_message}"
                )
                att_files = {f.lower() for f in attempt.target_files} | _extract_paths(
                    attempt.action
                )
                tok_overlap = (
                    len(action_tokens & att_tokens) / max(len(action_tokens | att_tokens), 1)
                    if (action_tokens or att_tokens)
                    else 0.0
                )
                file_overlap = 1.0 if (action_files and (action_files & att_files)) else 0.0
                exact_action = (
                    1.0
                    if proposed_action.strip().lower() == attempt.action.strip().lower()
                    and proposed_action.strip()
                    else 0.0
                )
                sim = max(exact_action, 0.65 * tok_overlap + 0.35 * file_overlap)
                max_repeat_sim = max(max_repeat_sim, sim)
        elif failed_history.strip():
            hist_tokens = _tokenize(failed_history)
            if action_tokens and hist_tokens:
                max_repeat_sim = len(action_tokens & hist_tokens) / max(len(action_tokens), 1)

        repeat_prob = min(max(0.05 + 0.90 * max_repeat_sim, 0.01), 0.99)

        # Scope drift estimation: prefer explicit target_files; fall back to paths in action text.
        scope_files = {f.lower() for f in (target_files or []) if f.strip()} or _extract_paths(
            proposed_action
        )
        drift_ratio = 0.0
        if allowed_scope and scope_files:
            norm_scope = [s.lower().rstrip("/") for s in allowed_scope if s.strip()]
            out_of_scope = 0
            for path in scope_files:
                in_scope = any(
                    path == prefix or path.startswith(prefix + "/") or prefix in path
                    for prefix in norm_scope
                )
                if not in_scope:
                    out_of_scope += 1
            drift_ratio = out_of_scope / max(len(scope_files), 1)

        drift_prob = min(max(0.05 + 0.90 * drift_ratio, 0.01), 0.99)
        return GuardBackendResult(
            repeat_failure_prob=repeat_prob,
            scope_drift_prob=drift_prob,
            repeat_failure_logit=_logit(repeat_prob),
            scope_drift_logit=_logit(drift_prob),
        )

    def train_step_spans(
        self,
        micro_batches: list[dict[str, Any]],
        **kwargs: Any,
    ) -> TrainStepMetrics:
        raise NotImplementedError("HeuristicBackend does not support gradient training")

    def train_step_guard(
        self,
        micro_batches: list[dict[str, Any]],
        **kwargs: Any,
    ) -> TrainStepMetrics:
        raise NotImplementedError("HeuristicBackend does not support gradient training")

    def save_weights(self, path: str | Path) -> tuple[Path, Path]:
        raise NotImplementedError("HeuristicBackend has no trainable weights to save")

    def load_weights(
        self,
        path: str | Path,
        *,
        mount_head_name: str | None = None,
    ) -> HeadMeta:
        raise NotImplementedError("HeuristicBackend does not load learned weights")
