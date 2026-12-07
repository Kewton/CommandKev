"""Integration tests for FastAPI `/v1/kev/*` router and standalone app."""

from __future__ import annotations

import asyncio

import httpx
import pytest
from fastapi import FastAPI

from commandkev.config import ServeConfig
from commandkev.core.engine import CommandKevEngine
from commandkev.server import create_app, create_kev_router

pytestmark = pytest.mark.integration


class TestFastApiEndpoints:
    async def test_full_endpoint_lifecycle(self) -> None:
        app = create_app(ServeConfig(backend="heuristic", mode="active"))
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            health = await client.get("/v1/kev/health")
            assert health.status_code == 200
            h_body = health.json()
            assert h_body["status"] == "ok"
            assert h_body["backend"] == "heuristic"
            assert h_body["active_sessions"] == 0

            ev = await client.post(
                "/v1/kev/sessions/sess-1/events",
                json={
                    "event_type": "failure",
                    "text": "pytest tests/test_calc.py",
                    "error_type": "ZeroDivisionError",
                    "error_message": "division by zero",
                    "target_files": ["src/calc.py"],
                },
            )
            assert ev.status_code == 200
            assert ev.json()["turn_count"] == 1
            assert ev.json()["failed_attempt_count"] == 1

            # raw_text with source_type=test_log triggers automatic chunking & protection
            score_resp = await client.post(
                "/v1/kev/score_spans",
                json={
                    "session_id": "sess-1",
                    "intent": "fix ZeroDivisionError in src/calc.py",
                    "source_type": "test_log",
                    "raw_text": (
                        "tests/test_ok.py::test_pass PASSED\n"
                        "Traceback (most recent call last):\n"
                        '  File "src/calc.py", line 12, in div\n'
                        "ZeroDivisionError: division by zero\n"
                        "FAILED tests/test_calc.py::test_div\n"
                    ),
                    "token_budget": 10,
                },
            )
            assert score_resp.status_code == 200
            s_body = score_resp.json()
            assert any(
                s["protected"] and s["selected"] and "ZeroDivisionError" in s["text"]
                for s in s_body["spans"]
            )

            guard_resp = await client.post(
                "/v1/kev/guard",
                json={
                    "session_id": "sess-1",
                    "proposed_action": "pytest tests/test_calc.py",
                    "target_files": ["src/calc.py"],
                    "allowed_scope": ["src/calc.py", "tests/test_calc.py"],
                },
            )
            assert guard_resp.status_code == 200
            g_body = guard_resp.json()
            assert g_body["blocked"] is True
            assert "repeat_failure" in g_body["reasons"]

            # Delete session
            del_resp = await client.delete("/v1/kev/sessions/sess-1")
            assert del_resp.status_code == 200
            assert del_resp.json() == {"session_id": "sess-1", "deleted": True}

            del_again = await client.delete("/v1/kev/sessions/sess-1")
            assert del_again.json() == {"session_id": "sess-1", "deleted": False}

    async def test_subrouter_mount_with_external_semaphore_and_shadow_mode(self) -> None:
        host_app = FastAPI(title="CommandInfer-Host")
        shared_gpu_sem = asyncio.Semaphore(1)
        engine = CommandKevEngine(ServeConfig(backend="heuristic", mode="shadow"))
        host_app.include_router(create_kev_router(engine, gpu_semaphore=shared_gpu_sem))

        transport = httpx.ASGITransport(app=host_app)
        try:
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await client.post(
                    "/v1/kev/guard",
                    json={
                        "proposed_action": "pytest tests/test_a.py",
                        "failed_attempts": [{"action": "pytest tests/test_a.py"}],
                    },
                )
                assert resp.status_code == 200
                body = resp.json()
                assert body["mode"] == "shadow"
                assert body["allow"] is True
                assert body["blocked"] is False
                assert body["shadow"]["would_block"] is True

                # Strict Pydantic extra="forbid" returns 422 on unknown keys
                bad = await client.post(
                    "/v1/kev/score_spans",
                    json={"intent": "test", "unknown_field": 123},
                )
                assert bad.status_code == 422
        finally:
            engine.close()
