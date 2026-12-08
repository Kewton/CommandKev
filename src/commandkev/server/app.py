"""FastAPI sub-router (`/v1/kev/*`) for mounting into CommandInfer or running standalone."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI

from .. import __version__
from ..config import ServeConfig
from ..core.engine import CommandKevEngine
from ..schemas import (
    GuardRequest,
    GuardResponse,
    HealthResponse,
    ScoreSpansRequest,
    ScoreSpansResponse,
    SessionDeleteResponse,
    SessionEventRequest,
    SessionEventResponse,
)


def create_kev_router(
    engine: CommandKevEngine,
    *,
    gpu_semaphore: asyncio.Semaphore | None = None,
    prefix: str = "/v1/kev",
) -> APIRouter:
    """Create the mountable FastAPI router exposing `/v1/kev/*` endpoints."""
    if gpu_semaphore is not None:
        engine.set_gpu_semaphore(gpu_semaphore)

    router = APIRouter(prefix=prefix, tags=["commandkev"])

    @router.post("/score_spans", response_model=ScoreSpansResponse)
    async def post_score_spans(request: ScoreSpansRequest) -> ScoreSpansResponse:
        return await engine.score_spans(request)

    @router.post("/guard", response_model=GuardResponse)
    async def post_guard(request: GuardRequest) -> GuardResponse:
        return await engine.guard(request)

    @router.post("/sessions/{session_id}/events", response_model=SessionEventResponse)
    async def post_session_event(
        session_id: str,
        request: SessionEventRequest,
    ) -> SessionEventResponse:
        return await engine.record_session_event(session_id, request)

    @router.delete("/sessions/{session_id}", response_model=SessionDeleteResponse)
    async def delete_session(session_id: str) -> SessionDeleteResponse:
        return engine.delete_session(session_id)

    @router.get("/health", response_model=HealthResponse)
    async def get_health() -> HealthResponse:
        return engine.health()

    @router.get("/metrics")
    async def get_metrics() -> dict[str, object]:
        return engine.metrics()

    return router


def create_app(
    config: ServeConfig | None = None,
    *,
    engine: CommandKevEngine | None = None,
    gpu_semaphore: asyncio.Semaphore | None = None,
) -> FastAPI:
    """Create a standalone FastAPI application serving CommandKev."""
    resolved_engine = (
        engine
        if engine is not None
        else CommandKevEngine(config=config, gpu_semaphore=gpu_semaphore)
    )

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if resolved_engine.backend.backend_name != "heuristic":
            await resolved_engine.warmup()
        try:
            yield
        finally:
            if engine is None:
                resolved_engine.close()

    app = FastAPI(
        title="CommandKev",
        version=__version__,
        lifespan=_lifespan,
    )
    app.state.kev_engine = resolved_engine
    app.include_router(create_kev_router(resolved_engine, gpu_semaphore=gpu_semaphore))
    return app
