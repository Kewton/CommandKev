"""In-memory session coarse-state store with LRU eviction, TTL GC, and failure ledger."""

from __future__ import annotations

import math
import re
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from ..schemas import FailedAttempt, GuardAdvisory

_GENERIC_ERROR_TYPES = frozenset({"", "error", "tool_error", "bash_error", "exit_error", "unknown"})
_PY_EXC_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9_]*(?:Error|Exception|Warning|Failure|Fault|Mismatch))\b"
)
_RUST_ERR_RE = re.compile(r"\b(error\[E\d{4}\])", re.IGNORECASE)
_TS_ERR_RE = re.compile(r"\b(TS\d{4})\b")
_PANIC_RE = re.compile(r"(panicked at)", re.IGNORECASE)
_HEX_RE = re.compile(r"0x[0-9a-f]+")
_LINE_NUM_RE = re.compile(r"line \d+")
_SEC_RE = re.compile(r"\d+\.\d+s")
_BARE_NUM_RE = re.compile(r"\b\d+\b")
_NORM_TOKEN_RE = re.compile(r"[a-z_][a-z0-9_./:-]{2,}")


def is_scratch_repro_path(path: str) -> bool:
    """Return True when a file path is a temporary or scratch reproduction script."""
    low = path.lower().strip()
    if not low:
        return False
    base = Path(low).name
    return (
        low.startswith("/tmp/")
        or low.startswith("/var/tmp/")
        or base.startswith("repro")
        or base.startswith("tmp_")
        or base.startswith("debug_")
        or base.startswith("scratch_")
        or "repro_" in base
        or "_repro" in base
    )


def extract_error_type(text: str, explicit_error_type: str = "") -> str:
    """Extract a canonical concrete error/exception class name from text if present."""
    exp = explicit_error_type.strip().lower()
    if exp and exp not in _GENERIC_ERROR_TYPES:
        return exp
    if not text:
        return ""
    # Prefer Rust/TS compiler codes if present
    m_rs = _RUST_ERR_RE.search(text)
    if m_rs:
        return m_rs.group(1).lower()
    m_ts = _TS_ERR_RE.search(text)
    if m_ts:
        return m_ts.group(1).lower()
    if _PANIC_RE.search(text):
        return "panicked_at"
    # Python/JS/Java exception names: take the last match (root cause in tracebacks)
    matches = _PY_EXC_RE.findall(text)
    if matches:
        return matches[-1].lower()
    return ""


def normalize_error_tokens(text: str) -> frozenset[str]:
    """Normalize transient numbers/addresses/timings and extract stable error tokens."""
    lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith("$ ")]
    cleaned = "\n".join(lines).lower()
    cleaned = _HEX_RE.sub("<hex>", cleaned)
    cleaned = _LINE_NUM_RE.sub("line <n>", cleaned)
    cleaned = _SEC_RE.sub("<sec>", cleaned)
    cleaned = _BARE_NUM_RE.sub("<n>", cleaned)
    return frozenset(_NORM_TOKEN_RE.findall(cleaned))


def _cosine_similarity(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> float | None:
    if a.shape != b.shape or a.size == 0:
        return None
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if not (math.isfinite(na) and math.isfinite(nb)) or na < eps or nb < eps:
        return None
    cos = float(np.dot(a, b) / (na * nb))
    if not math.isfinite(cos):
        return None
    return max(-1.0, min(1.0, cos))


@dataclass(slots=True)
class ErrorSignature:
    """Compact signature of a failed tool execution for zero-retraining semantic repeat detection."""

    error_type: str
    tokens: frozenset[str]
    normalized_text: str
    repr_vec: np.ndarray | None = None


def build_error_signature(
    text: str,
    *,
    repr_vec: np.ndarray | None = None,
    explicit_error_type: str = "",
) -> ErrorSignature:
    """Build a normalized error signature from raw failure text and optional 64d repr vector."""
    vec: np.ndarray | None = None
    if repr_vec is not None:
        arr = np.asarray(repr_vec, dtype=np.float32).reshape(-1)
        if arr.size > 0 and np.all(np.isfinite(arr)):
            vec = arr.copy()
    return ErrorSignature(
        error_type=extract_error_type(text, explicit_error_type=explicit_error_type),
        tokens=normalize_error_tokens(text),
        normalized_text=" ".join(text.lower().split())[:256],
        repr_vec=vec,
    )


def compute_error_similarity(
    a: ErrorSignature,
    b: ErrorSignature,
    *,
    min_cos64: float = 0.90,
) -> tuple[float, float]:
    """Compute `(cos64, hybrid_sim)` combining error-type gate, 64d cosine, and token Jaccard."""
    cos64: float | None = None
    if a.repr_vec is not None and b.repr_vec is not None:
        cos64 = _cosine_similarity(a.repr_vec, b.repr_vec)

    if a.error_type and b.error_type and a.error_type != b.error_type:
        return (cos64 if cos64 is not None else 0.0, 0.0)

    if a.tokens and b.tokens:
        j_norm = len(a.tokens & b.tokens) / len(a.tokens | b.tokens)
    elif a.normalized_text and a.normalized_text == b.normalized_text:
        j_norm = 1.0
    else:
        j_norm = 0.0

    if cos64 is not None:
        if cos64 < min_cos64:
            return (cos64, 0.0)
        hybrid = 0.4 * cos64 + 0.6 * j_norm
        return (cos64, hybrid)
    return (0.0, j_norm)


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
    error_history_size: int = 5
    turn_count: int = 0
    tool_turn_count: int = 0
    source_edit_count: int = 0
    read_only_streak: int = 0
    cold_read_streak: int = 0
    no_edit_cap_fired: bool = False
    last_nudge_turn: int = -10_000
    consecutive_same_error: int = 0
    last_error_cosine_sim: float = 0.0
    last_error_hybrid_sim: float = 0.0
    coarse_history: deque[np.ndarray] = field(init=False)
    drift_history: list[float] = field(default_factory=list)
    failed_attempts: deque[FailedAttempt] = field(init=False)
    error_history: deque[ErrorSignature] = field(init=False)

    def __post_init__(self) -> None:
        self.coarse_history = deque(maxlen=self.max_history)
        self.failed_attempts = deque(maxlen=self.max_failed_attempts)
        self.error_history = deque(maxlen=self.error_history_size)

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

    def record_source_edit(
        self,
        target_files: list[str] | None = None,
        *,
        is_explicit_edit: bool = True,
    ) -> bool:
        """Track a source edit; scratch repro files do not count as real source edits."""
        self.tool_turn_count += 1
        files = [f.strip() for f in (target_files or []) if f and f.strip()]
        if files:
            is_real_source_edit = any(not is_scratch_repro_path(p) for p in files)
        else:
            is_real_source_edit = is_explicit_edit
        if is_real_source_edit:
            self.source_edit_count += 1
            self.read_only_streak = 0
            self.cold_read_streak = 0
        return is_real_source_edit

    def record_bash_success(self) -> None:
        """Reset semantic error streak and read-only streak after a successful Bash execution."""
        self.tool_turn_count += 1
        self.consecutive_same_error = 0
        self.last_error_cosine_sim = 0.0
        self.last_error_hybrid_sim = 0.0
        self.error_history.clear()
        self.read_only_streak = 0
        self.cold_read_streak = 0

    def record_read_observation(
        self,
        *,
        max_span_score: float | None = None,
        cold_threshold: float = 0.45,
        increment_turn: bool = True,
    ) -> None:
        """Record a read-only exploration turn (`Read`/`Grep`/`Glob`/read-only `Bash`)."""
        if increment_turn:
            self.tool_turn_count += 1
        self.read_only_streak += 1
        if max_span_score is not None:
            if max_span_score < cold_threshold:
                self.cold_read_streak += 1
            else:
                self.cold_read_streak = 0

    def record_error_observation(
        self,
        text: str,
        *,
        repr_vec: np.ndarray | None = None,
        explicit_error_type: str = "",
        min_cos64: float = 0.90,
        hybrid_threshold: float = 0.72,
        increment_turn: bool = True,
    ) -> tuple[float, float]:
        """Record a tool error signature and update the consecutive semantic-error streak."""
        if increment_turn:
            self.tool_turn_count += 1
        self.read_only_streak = 0
        self.cold_read_streak = 0

        sig = build_error_signature(
            text,
            repr_vec=repr_vec,
            explicit_error_type=explicit_error_type,
        )
        best_cos64 = 0.0
        best_hybrid = 0.0
        for prev in self.error_history:
            cos64, hyb = compute_error_similarity(sig, prev, min_cos64=min_cos64)
            if hyb > best_hybrid or (hyb == best_hybrid and cos64 > best_cos64):
                best_cos64 = cos64
                best_hybrid = hyb

        self.last_error_cosine_sim = best_cos64
        self.last_error_hybrid_sim = best_hybrid
        if self.error_history and best_hybrid >= hybrid_threshold:
            self.consecutive_same_error += 1
        else:
            self.consecutive_same_error = 1
        self.error_history.append(sig)
        return (best_cos64, best_hybrid)

    def evaluate_advisory(
        self,
        *,
        check_semantic_error: bool,
        check_stagnation: bool,
        cooldown_turns: int = 4,
        error_streak_threshold: int = 3,
        read_only_streak_threshold: int = 14,
        cold_read_streak_threshold: int = 6,
        no_edit_turn_cap: int = 26,
        record_fire: bool = True,
    ) -> GuardAdvisory:
        """Evaluate Post-Tool Guard v2 Soft Nudge triggers with cooldown enforcement."""
        base_kwargs = {
            "consecutive_same_error": self.consecutive_same_error,
            "last_error_cosine_sim": round(self.last_error_cosine_sim, 4),
            "last_error_hybrid_sim": round(self.last_error_hybrid_sim, 4),
            "read_only_streak": self.read_only_streak,
            "cold_read_streak": self.cold_read_streak,
            "edit_count": self.source_edit_count,
        }
        if (self.tool_turn_count - self.last_nudge_turn) <= cooldown_turns:
            return GuardAdvisory(trigger="none", **base_kwargs)

        if check_semantic_error and self.consecutive_same_error >= error_streak_threshold:
            if record_fire:
                self.last_nudge_turn = self.tool_turn_count
            return GuardAdvisory(
                trigger="semantic_error_repeat",
                reason=(
                    f"same_error_streak={self.consecutive_same_error}"
                    f":hybrid={self.last_error_hybrid_sim:.2f}"
                ),
                recommended_nudge=(
                    f"[Kev Advisory] Same error pattern repeated {self.consecutive_same_error}x "
                    f"(sim={self.last_error_hybrid_sim:.2f}). Your current hypothesis is not "
                    "resolving the root cause. Pause patching and inspect the failing call site "
                    "or switch strategy."
                ),
                **base_kwargs,
            )

        if check_stagnation and self.source_edit_count == 0:
            if self.tool_turn_count >= no_edit_turn_cap and not self.no_edit_cap_fired:
                if record_fire:
                    self.no_edit_cap_fired = True
                    self.last_nudge_turn = self.tool_turn_count
                return GuardAdvisory(
                    trigger="exploration_stagnation",
                    reason=f"no_edit_turn_cap={self.tool_turn_count}",
                    recommended_nudge=(
                        f"[Kev Advisory] {self.tool_turn_count} tool turns elapsed with 0 source "
                        "edits. Stop broad exploration: form a concrete hypothesis, edit the "
                        "target file, and run a focused test."
                    ),
                    **base_kwargs,
                )
            if self.read_only_streak >= read_only_streak_threshold:
                if record_fire:
                    self.last_nudge_turn = self.tool_turn_count
                return GuardAdvisory(
                    trigger="exploration_stagnation",
                    reason=f"read_only_streak={self.read_only_streak}",
                    recommended_nudge=(
                        f"[Kev Advisory] {self.read_only_streak} consecutive read-only turns with "
                        "0 source edits. You likely have enough context to test a hypothesis: "
                        "edit the target file or run a targeted reproduction."
                    ),
                    **base_kwargs,
                )
            if self.cold_read_streak >= cold_read_streak_threshold:
                if record_fire:
                    self.last_nudge_turn = self.tool_turn_count
                return GuardAdvisory(
                    trigger="exploration_stagnation",
                    reason=f"cold_read_streak={self.cold_read_streak}",
                    recommended_nudge=(
                        f"[Kev Advisory] {self.cold_read_streak} consecutive low-relevance reads "
                        "with 0 source edits. Narrow your search to the failing module or test "
                        "a concrete edit now."
                    ),
                    **base_kwargs,
                )

        return GuardAdvisory(trigger="none", **base_kwargs)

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
        error_history_size: int = 5,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_sessions = max_sessions
        self._ttl_seconds = ttl_seconds
        self._max_history = max_history
        self._max_failed_attempts = max_failed_attempts
        self._error_history_size = error_history_size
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
            error_history_size=self._error_history_size,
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
