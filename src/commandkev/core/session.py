"""In-memory session coarse-state store with LRU eviction, TTL GC, and failure ledger."""

from __future__ import annotations

import math
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from ..schemas import FailedAttempt


def cosine_distance(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> float:
    """Return cosine distance ``1 - cos(a, b)`` clamped to ``[0.0, 2.0]``."""
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < eps or nb < eps:
        return 0.0
    cos = float(np.dot(a, b) / (na * nb))
    cos = max(-1.0, min(1.0, cos))
    return max(0.0, 1.0 - cos)


@dataclass
class SessionRecord:
    """Per-session coarse latent history and failed-attempt ledger."""

    session_id: str
    created_at: float
    last_accessed: float
    max_history: int = 32
    max_failed_attempts: int = 32
    turn_count: int = 0
    coarse_history: deque[np.ndarray] = field(init=False)
    drift_history: list[float] = field(default_factory=list)
    failed_attempts: deque[FailedAttempt] = field(init=False)

    def __post_init__(self) -> None:
        self.coarse_history = deque(maxlen=self.max_history)
        self.failed_attempts = deque(maxlen=self.max_failed_attempts)

    def update_coarse_state(self, coarse_vec: np.ndarray) -> float:
        """Append a new coarse vector `(D,)` and return cosine drift against the previous turn."""
        vec = np.asarray(coarse_vec, dtype=np.float32).reshape(-1)
        drift = 0.0
        if self.coarse_history and self.coarse_history[-1].shape == vec.shape:
            drift = cosine_distance(self.coarse_history[-1], vec)
        self.coarse_history.append(vec.copy())
        self.turn_count += 1
        self.drift_history.append(drift)
        return drift

    def record_failure(self, attempt: FailedAttempt) -> None:
        """Append a failed action to the bounded failure ledger."""
        self.failed_attempts.append(attempt)

    def format_failed_history(self, limit: int = 8) -> str:
        """Render the most recent failed attempts as a compact text summary."""
        if not self.failed_attempts:
            return ""
        recent = list(self.failed_attempts)[-limit:]
        lines: list[str] = []
        for item in recent:
            files = ", ".join(item.target_files)
            parts = [f"action={item.action}"]
            if item.error_type:
                parts.append(f"error_type={item.error_type}")
            if item.error_message:
                parts.append(f"error={item.error_message}")
            if files:
                parts.append(f"files={files}")
            lines.append(" | ".join(parts))
        return "\n".join(lines)

    def get_coarse_state(
        self,
        *,
        aggregation: Literal["weighted", "attention", "last"] = "weighted",
        decay_factor: float = 0.75,
    ) -> np.ndarray | None:
        """Aggregate turn coarse vectors across session history (ported from photon_mlx.session)."""
        if not self.coarse_history:
            return None

        vecs = [v for v in self.coarse_history if v.size > 0 and np.all(np.isfinite(v))]
        if not vecs:
            return None

        if aggregation == "last" or len(vecs) == 1:
            return vecs[-1].astype(np.float32, copy=True)

        if aggregation == "weighted":
            n = len(vecs)
            weights = [decay_factor ** (n - 1 - i) for i in range(n)]
            w_sum = sum(weights)
            if not math.isfinite(w_sum) or w_sum <= 0.0:
                return vecs[-1].astype(np.float32, copy=True)
            acc = np.zeros_like(vecs[-1], dtype=np.float32)
            for w, v in zip(weights, vecs, strict=True):
                if v.shape == acc.shape:
                    acc += float(w) * v
            return (acc / float(w_sum)).astype(np.float32)

        if aggregation == "attention":
            current = vecs[-1]
            past = [v for v in vecs[:-1] if v.shape == current.shape]
            if not past:
                return current.astype(np.float32, copy=True)
            sims = np.array([1.0 - cosine_distance(current, p) for p in past], dtype=np.float32)
            sims -= float(np.max(sims))
            exp_s = np.exp(sims)
            probs = exp_s / max(float(np.sum(exp_s)), 1e-8)
            acc = np.zeros_like(current, dtype=np.float32)
            for p_w, v in zip(probs, past, strict=True):
                acc += float(p_w) * v
            return acc.astype(np.float32)

        raise ValueError(f"Unsupported aggregation mode: {aggregation!r}")


class SessionStore:
    """LRU + TTL in-memory session state store."""

    def __init__(
        self,
        *,
        max_sessions: int = 256,
        ttl_seconds: float = 1800.0,
        max_history: int = 32,
        max_failed_attempts: int = 32,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_sessions = max_sessions
        self._ttl_seconds = ttl_seconds
        self._max_history = max_history
        self._max_failed_attempts = max_failed_attempts
        self._clock = clock
        self._sessions: OrderedDict[str, SessionRecord] = OrderedDict()

    def cleanup_expired(self) -> int:
        """Evict all sessions whose idle time exceeds `ttl_seconds`."""
        now = self._clock()
        expired = [
            sid
            for sid, rec in self._sessions.items()
            if (now - rec.last_accessed) > self._ttl_seconds
        ]
        for sid in expired:
            del self._sessions[sid]
        return len(expired)

    def get(self, session_id: str) -> SessionRecord | None:
        """Look up an active session without creating a new one."""
        self.cleanup_expired()
        rec = self._sessions.get(session_id)
        if rec is None:
            return None
        rec.last_accessed = self._clock()
        self._sessions.move_to_end(session_id)
        return rec

    def get_or_create(self, session_id: str) -> SessionRecord:
        """Return an existing active session or create one, enforcing LRU capacity."""
        self.cleanup_expired()
        now = self._clock()
        rec = self._sessions.get(session_id)
        if rec is not None:
            rec.last_accessed = now
            self._sessions.move_to_end(session_id)
            return rec

        while len(self._sessions) >= self._max_sessions:
            self._sessions.popitem(last=False)

        rec = SessionRecord(
            session_id=session_id,
            created_at=now,
            last_accessed=now,
            max_history=self._max_history,
            max_failed_attempts=self._max_failed_attempts,
        )
        self._sessions[session_id] = rec
        return rec

    def delete(self, session_id: str) -> bool:
        """Delete a session by id. Returns True if it existed."""
        self.cleanup_expired()
        return self._sessions.pop(session_id, None) is not None

    def clear(self) -> int:
        """Drop every session (e.g. after swapping to a model with a different latent space)."""
        n = len(self._sessions)
        self._sessions.clear()
        return n

    @property
    def active_count(self) -> int:
        self.cleanup_expired()
        return len(self._sessions)
