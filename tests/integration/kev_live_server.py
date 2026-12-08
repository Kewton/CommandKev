"""Helpers to run a real CommandKev HTTP server (uvicorn) in a background thread for tests."""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import uvicorn

from commandkev.config import ServeConfig
from commandkev.core.engine import CommandKevEngine
from commandkev.server import create_app


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextmanager
def live_server(
    config: ServeConfig | None = None, *, backend: Any = None, app: Any = None
) -> Iterator[str]:
    """Serve `create_app()` (or a given ASGI app) on 127.0.0.1:<free port>; yield the base URL."""
    if app is None:
        cfg = config or ServeConfig(backend="heuristic", mode="active")
        engine = CommandKevEngine(cfg, backend=backend) if backend is not None else None
        app = create_app(cfg, engine=engine) if engine is not None else create_app(cfg)
    port = free_port()
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="on")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not server.started:
        if time.monotonic() > deadline or not thread.is_alive():
            raise RuntimeError("live server failed to start")
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)
