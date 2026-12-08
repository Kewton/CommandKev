"""Unit tests for `CommandKevEngine.swap_backend()` (hot-swap without double residency)."""

from __future__ import annotations

import asyncio
import threading

import pytest

from commandkev.backends.heuristic import HeuristicBackend
from commandkev.config import ServeConfig
from commandkev.core.engine import CommandKevEngine
from commandkev.schemas import GuardRequest, ScoreSpansRequest, SessionEventRequest, SpanItem


class _FakeModelBackend(HeuristicBackend):
    """Heuristic maths under a non-heuristic name so the engine takes the guarded path."""

    backend_name = "fake-model"

    def __init__(self, tag: str = "m") -> None:
        super().__init__(hidden_size=64, backbone_id=f"fake-{tag}")
        self.warmed = 0

    def score_spans(self, **kwargs):  # type: ignore[override]
        self.warmed += 1
        return super().score_spans(**kwargs)


def _spans_request(session_id: str | None = None) -> ScoreSpansRequest:
    return ScoreSpansRequest(
        session_id=session_id,
        intent="fix ValueError",
        spans=[
            SpanItem(span_id="a", text="Traceback ValueError"),
            SpanItem(span_id="b", text="ok"),
        ],
    )


@pytest.fixture
def engine():
    eng = CommandKevEngine(ServeConfig(timeout_ms=2000))
    yield eng
    eng.close()


async def test_swap_installs_new_backend_warms_up_and_resets_sessions(
    engine: CommandKevEngine,
) -> None:
    await engine.record_session_event("s1", SessionEventRequest(event_type="intent", text="x"))
    assert engine.sessions.active_count == 1

    new = _FakeModelBackend("a")
    installed = await engine.swap_backend(lambda: new, config_updates={"mode": "shadow"})
    assert installed is new and engine.backend is new
    assert new.warmed >= 1, "new backend must be warmed up before serving"
    assert engine.sessions.active_count == 0
    assert engine.config.mode == "shadow"
    assert engine.switching is False

    res = await engine.score_spans(_spans_request())
    assert res.backend_used == "fake-model" and res.fallback_used is False
    assert engine.health().backbone_id == "fake-a"


async def test_requests_fail_open_immediately_while_switching(engine: CommandKevEngine) -> None:
    release = threading.Event()
    started = threading.Event()
    new = _FakeModelBackend("slow")

    def _slow_loader():
        started.set()
        assert release.wait(10)
        return new

    swap = asyncio.create_task(engine.swap_backend(_slow_loader))
    for _ in range(200):
        if started.is_set():
            break
        await asyncio.sleep(0.01)
    assert engine.switching and engine.health().switching

    loop = asyncio.get_running_loop()
    t0 = loop.time()
    res = await engine.score_spans(_spans_request())
    guard = await engine.guard(GuardRequest(proposed_action="pytest"))
    elapsed = loop.time() - t0
    assert res.fallback_used and res.fallback_reason == "switching"
    assert res.backend_used == "heuristic"
    assert guard.fallback_used and guard.fallback_reason == "switching"
    assert elapsed < 1.0, "must not wait for timeout_ms behind the loading executor"

    release.set()
    await swap
    assert engine.backend is new and not engine.switching


async def test_old_backend_is_dropped_before_loading(engine: CommandKevEngine) -> None:
    first = _FakeModelBackend("first")
    await engine.swap_backend(lambda: first)
    seen: list[object] = []

    def _loader():
        seen.append(engine.backend)  # the engine must no longer reference the old backend
        return _FakeModelBackend("second")

    await engine.swap_backend(_loader)
    assert seen == [engine.fallback_backend]


async def test_failed_load_stays_on_heuristic_and_reraises(engine: CommandKevEngine) -> None:
    await engine.swap_backend(lambda: _FakeModelBackend("ok"))

    def _boom():
        raise RuntimeError("weights mismatch")

    with pytest.raises(RuntimeError, match="weights mismatch"):
        await engine.swap_backend(_boom)
    assert engine.backend is engine.fallback_backend
    assert engine.switching is False
    res = await engine.score_spans(_spans_request())
    assert res.backend_used == "heuristic" and res.fallback_used is False


async def test_swap_to_none_serves_heuristic(engine: CommandKevEngine) -> None:
    await engine.swap_backend(lambda: _FakeModelBackend("x"))
    await engine.swap_backend(lambda: None)
    assert engine.backend is engine.fallback_backend


async def test_concurrent_swaps_are_serialized(engine: CommandKevEngine) -> None:
    order: list[str] = []

    def _loader(tag: str):
        def _inner():
            order.append(f"start-{tag}")
            order.append(f"end-{tag}")
            return _FakeModelBackend(tag)

        return _inner

    await asyncio.gather(engine.swap_backend(_loader("a")), engine.swap_backend(_loader("b")))
    assert order in (
        ["start-a", "end-a", "start-b", "end-b"],
        ["start-b", "end-b", "start-a", "end-a"],
    )
