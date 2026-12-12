"""FastAPI app for the CommandKev GUI: `/ui/api/*` management API + `/v1/kev/*` serving API."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from fastapi import APIRouter, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .. import __version__
from ..config import ServeConfig
from ..core.engine import CommandKevEngine
from ..data.samples import (
    DEFAULT_NUM_TASKS,
    DEFAULT_SEED,
    MAX_NUM_TASKS,
    generate_sample_traces,
    traces_to_jsonl,
)
from ..server.app import create_kev_router
from . import imports
from . import registry as reg
from .jobs import JobManager
from .registry import ConflictError, NotFoundError, RegistryError, Workspace
from .service import GuiService
from .serving import ServingManager

DEFAULT_ALLOWED_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
MUTATING_METHODS: frozenset[str] = frozenset({"POST", "PUT", "PATCH", "DELETE"})
DEFAULT_MAX_UPLOAD_BYTES = 64 * 1024 * 1024
STATIC_DIR = Path(__file__).parent / "static"


# ---------------------------------------------------------------------------
# Request bodies
# ---------------------------------------------------------------------------


class SyntheticDatasetRequest(BaseModel):
    name: str
    num_tasks: int = 24
    seed: int = 42
    val_ratio: float = 0.25
    group_key: Literal["task_id", "repo"] = "task_id"
    exclude_task_ids: list[str] = Field(default_factory=list)


class CorpusDatasetRequest(BaseModel):
    name: str
    dataset_id: str = "SWE-bench/SWE-smith-trajectories"
    resolved: int = 0
    unresolved: int = 0
    holdout_repos: list[str] = Field(default_factory=list)
    seed: int = 42
    exclude_task_ids: list[str] = Field(default_factory=list)


class TrainRequest(BaseModel):
    model_name: str
    dataset: str
    split: str = reg.FLAT_SPLIT
    preset: str
    overrides: dict[str, Any] = Field(default_factory=dict)
    calibrate_after: bool = True
    eval_after: bool = True
    eval_split: Literal["val", "test"] = "val"
    budget: int = 500


class ModelEvalRequest(BaseModel):
    dataset: str
    split: str = reg.FLAT_SPLIT
    eval_split: Literal["val", "test"] = "val"
    budget: int = 500


class BenchRequest(BaseModel):
    num_runs: int = 20
    num_spans: int = 16


class ImportCommitRequest(BaseModel):
    preset: str | None = None
    source: str = "colab"
    note: str = ""


class AssignConfigRequest(BaseModel):
    preset: str


class ServingSwitchRequest(BaseModel):
    model_id: str | None = None  # None -> heuristic backend
    backend: Literal["auto", "mlx", "torch"] = "auto"


# ---------------------------------------------------------------------------
# Local-only request guard (CSRF / DNS rebinding)
# ---------------------------------------------------------------------------


def _hostname(host_header: str) -> str:
    """Extract the hostname from a Host header value (handles IPv6 brackets and ports)."""
    host_header = host_header.strip().lower()
    if host_header.startswith("["):
        return host_header[1 : host_header.find("]")] if "]" in host_header else host_header
    return host_header.rsplit(":", 1)[0] if host_header.count(":") == 1 else host_header


def is_local_request_allowed(
    method: str, path: str, headers: Any, allowed_hosts: Iterable[str]
) -> tuple[bool, str]:
    """Return `(allowed, reason)` for mutating `/ui/api/*` requests."""
    if method.upper() not in MUTATING_METHODS or not path.startswith("/ui/api"):
        return True, ""
    host = headers.get("host") or ""
    if _hostname(host) not in {h.lower() for h in allowed_hosts}:
        return False, f"Host {host!r} is not allowed"
    origin = headers.get("origin")
    if origin is not None:
        if origin == "null":
            return False, "Opaque Origin is not allowed"
        if urlsplit(origin).netloc.lower() != host.lower():
            return False, f"Cross-origin request from {origin!r} is not allowed"
    return True, ""


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------


async def _read_limited_body(request: Request, max_bytes: int) -> bytes:
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > max_bytes:
        raise HTTPException(status_code=413, detail=f"Upload exceeds {max_bytes} bytes")
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(status_code=413, detail=f"Upload exceeds {max_bytes} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


def _job_or_404(service: GuiService, job_id: str) -> dict[str, Any]:
    info = service.jobs.get_job(job_id)
    if info is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return info


def create_gui_router(
    service: GuiService,
    *,
    engine: CommandKevEngine,
    serving: ServingManager,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
) -> APIRouter:
    """Create the `/ui/api/*` management router."""
    router = APIRouter(prefix="/ui/api", tags=["commandkev-gui"])
    ws = service.ws

    @router.get("/info")
    async def get_info() -> dict[str, Any]:
        return {
            "version": __version__,
            "workspace": str(ws.root),
            "configs_dir": str(ws.configs_dir) if ws.configs_dir else None,
            "presets_dir": str(ws.presets_dir) if ws.presets_dir else None,
            "max_upload_bytes": max_upload_bytes,
        }

    # ---------------------------------------------------------------- datasets

    @router.get("/datasets")
    async def get_datasets() -> list[dict[str, Any]]:
        return reg.list_datasets(ws)

    # Declared before `/datasets/{name}` so the literal path always wins.
    @router.get("/datasets/sample-traces", response_class=Response)
    async def get_sample_traces(
        num_tasks: int = Query(DEFAULT_NUM_TASKS, ge=1, le=MAX_NUM_TASKS),
        seed: int = Query(DEFAULT_SEED),
    ) -> Response:
        """Return startup `AgentTraceRecord` samples as NDJSON, ready to re-upload."""
        traces = generate_sample_traces(num_tasks, seed=seed)
        return Response(
            content=traces_to_jsonl(traces),
            media_type="application/x-ndjson",
            headers={
                "Content-Disposition": 'attachment; filename="commandkev_sample_traces.jsonl"'
            },
        )

    @router.get("/datasets/{name}")
    async def get_dataset(name: str) -> dict[str, Any]:
        return reg.describe_dataset(ws, name)

    @router.get("/datasets/{name}/preview")
    async def get_dataset_preview(
        name: str,
        split: str = Query(reg.FLAT_SPLIT),
        file: str = Query("span_train"),
        limit: int = Query(5, ge=1, le=100),
    ) -> dict[str, Any]:
        rows = reg.preview_dataset(ws, name, split=split, file=file, limit=limit)
        return {"name": name, "split": split, "file": file, "rows": rows}

    @router.delete("/datasets/{name}")
    async def delete_dataset(name: str) -> dict[str, Any]:
        service.delete_dataset(name)
        return {"deleted": name}

    @router.post("/datasets/synthetic", status_code=202)
    async def post_synthetic(body: SyntheticDatasetRequest) -> dict[str, Any]:
        job = service.create_synthetic_dataset(
            body.name,
            num_tasks=body.num_tasks,
            seed=body.seed,
            val_ratio=body.val_ratio,
            group_key=body.group_key,
            exclude_task_ids=body.exclude_task_ids,
        )
        return job.as_dict()

    @router.post("/datasets/corpus", status_code=202)
    async def post_corpus(body: CorpusDatasetRequest) -> dict[str, Any]:
        job = service.build_public_corpus(
            body.name,
            dataset_id=body.dataset_id,
            resolved=body.resolved,
            unresolved=body.unresolved,
            holdout_repos=body.holdout_repos,
            seed=body.seed,
            exclude_task_ids=body.exclude_task_ids,
        )
        return job.as_dict()

    @router.post("/datasets/{name}/traces", status_code=202)
    async def post_traces(
        name: str,
        request: Request,
        seed: int = Query(42),
        val_ratio: float = Query(0.25),
        group_key: Literal["task_id", "repo"] = Query("task_id"),
        exclude_task_ids: str = Query("", description="Comma-separated task IDs"),
    ) -> dict[str, Any]:
        """Upload traces as a raw `application/x-ndjson` body (no multipart dependency)."""
        reg.validate_name(name, kind="dataset name")
        data = await _read_limited_body(request, max_upload_bytes)
        job = service.create_dataset_from_traces(
            name,
            data,
            seed=seed,
            val_ratio=val_ratio,
            group_key=group_key,
            exclude_task_ids=[t for t in exclude_task_ids.split(",") if t.strip()],
        )
        return job.as_dict()

    # ---------------------------------------------------------------- presets

    @router.get("/presets")
    async def get_presets() -> list[dict[str, Any]]:
        return reg.list_config_presets(ws)

    @router.get("/presets/{name}")
    async def get_preset(name: str) -> dict[str, Any]:
        path = reg.resolve_config_preset(ws, name)
        return {"name": name, "yaml": path.read_text(encoding="utf-8")}

    @router.get("/official-presets")
    def get_official_presets() -> list[dict[str, Any]]:
        return service.list_official_presets()

    @router.post("/official-presets/{name}/pull", status_code=202)
    async def post_official_preset_pull(name: str) -> dict[str, Any]:
        job = service.pull_official_preset(name)
        return job.as_dict()

    # ---------------------------------------------------------------- models

    @router.get("/models")
    async def get_models() -> list[dict[str, Any]]:
        serving = service.serving_model_id
        return [{**m, "serving": m["id"] == serving} for m in reg.list_models(ws)]

    @router.post("/train", status_code=202)
    async def post_train(body: TrainRequest) -> dict[str, Any]:
        job = service.start_training(
            body.model_name,
            dataset=body.dataset,
            split=body.split,
            preset=body.preset,
            overrides=body.overrides,
            calibrate_after=body.calibrate_after,
            eval_after=body.eval_after,
            eval_split=body.eval_split,
            budget=body.budget,
        )
        return job.as_dict()

    # ---------------------------------------------------------------- imports

    @router.get("/model-imports")
    async def get_model_imports() -> list[dict[str, Any]]:
        return imports.list_pending_imports(ws)

    @router.get("/model-imports/{name}")
    async def get_model_import(name: str) -> dict[str, Any]:
        return imports.staging_status(ws, name)

    @router.put("/model-imports/{name}/files/{filename}")
    async def put_model_import_file(name: str, filename: str, request: Request) -> dict[str, Any]:
        """Upload one file of an import as a raw body (no multipart dependency)."""
        reg.validate_name(name, kind="model name")
        if filename not in imports.IMPORT_FILES:
            raise RegistryError(
                f"Unsupported import file {filename!r}; allowed: {sorted(imports.IMPORT_FILES)}"
            )
        data = await _read_limited_body(request, max_upload_bytes)
        return imports.stage_file(ws, name, filename, data)

    @router.post("/model-imports/{name}/commit")
    async def post_model_import_commit(name: str, body: ImportCommitRequest) -> dict[str, Any]:
        info = imports.commit_import(
            ws, name, preset=body.preset or None, source=body.source, note=body.note
        )
        info["serving"] = False
        return info

    @router.delete("/model-imports/{name}")
    async def delete_model_import(name: str) -> dict[str, Any]:
        return {"discarded": imports.discard_staging(ws, name)}

    # Action routes are declared before the catch-all `{model_id:path}` routes.
    @router.post("/models/{model_id:path}/config")
    async def post_model_config(model_id: str, body: AssignConfigRequest) -> dict[str, Any]:
        info = imports.assign_config(ws, model_id, body.preset)
        info["serving"] = info["id"] == service.serving_model_id
        return info

    @router.post("/models/{model_id:path}/calibrate", status_code=202)
    async def post_calibrate(model_id: str, body: ModelEvalRequest) -> dict[str, Any]:
        job = service.start_model_eval(
            model_id,
            dataset=body.dataset,
            split=body.split,
            calibrate=True,
            evaluate=False,
        )
        return job.as_dict()

    @router.post("/models/{model_id:path}/eval", status_code=202)
    async def post_eval(model_id: str, body: ModelEvalRequest) -> dict[str, Any]:
        job = service.start_model_eval(
            model_id,
            dataset=body.dataset,
            split=body.split,
            calibrate=False,
            evaluate=True,
            eval_split=body.eval_split,
            budget=body.budget,
        )
        return job.as_dict()

    @router.post("/models/{model_id:path}/bench", status_code=202)
    async def post_bench(model_id: str, body: BenchRequest) -> dict[str, Any]:
        job = service.start_model_bench(model_id, num_runs=body.num_runs, num_spans=body.num_spans)
        return job.as_dict()

    @router.get("/models/{model_id:path}")
    async def get_model(model_id: str) -> dict[str, Any]:
        info = reg.describe_model(ws, model_id)
        info["serving"] = info["id"] == service.serving_model_id
        return info

    @router.delete("/models/{model_id:path}")
    async def delete_model(model_id: str) -> dict[str, Any]:
        service.delete_model(model_id)
        return {"deleted": model_id}

    # ---------------------------------------------------------------- jobs

    @router.get("/jobs")
    async def get_jobs() -> list[dict[str, Any]]:
        return service.jobs.list_jobs()

    @router.get("/jobs/{job_id}")
    async def get_job(job_id: str) -> dict[str, Any]:
        return _job_or_404(service, job_id)

    @router.get("/jobs/{job_id}/log", response_class=Response)
    async def get_job_log(
        job_id: str,
        stream: Literal["stdout", "stderr"] = Query("stdout"),
        tail: int = Query(65536, ge=1, le=4 * 1024 * 1024),
    ) -> Response:
        _job_or_404(service, job_id)
        text = service.jobs.read_log(job_id, stream=stream, tail_bytes=tail)
        return Response(content=text, media_type="text/plain; charset=utf-8")

    @router.post("/jobs/{job_id}/cancel")
    async def post_cancel(job_id: str) -> dict[str, Any]:
        _job_or_404(service, job_id)
        return {"cancelled": service.jobs.cancel(job_id), "job": service.jobs.get_job(job_id)}

    # ---------------------------------------------------------------- serving

    @router.get("/serving")
    async def get_serving(request: Request) -> dict[str, Any]:
        base_url = str(request.base_url)
        return {
            "model_id": service.serving_model_id,
            "backend": engine.backend.backend_name,
            "mode": engine.config.mode,
            "timeout_ms": engine.config.timeout_ms,
            "health": engine.health().model_dump(mode="json"),
            "base_url": base_url.rstrip("/"),
            "endpoints": service.endpoints(base_url),
            "docs_url": f"{base_url.rstrip('/')}/docs",
            "training_active": service.jobs.has_active_exclusive(),
            "switching": engine.switching or serving.busy,
            "switch": serving.state.as_dict(),
        }

    @router.post("/serving", status_code=202)
    async def post_serving(body: ServingSwitchRequest) -> dict[str, Any]:
        """Start a background hot-swap of the serving model (`model_id: null` -> heuristic)."""
        return {"switch": serving.request_switch(body.model_id, backend=body.backend)}

    return router


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def _install_error_handlers(app: FastAPI) -> None:
    def _handler(status: int) -> Callable[[Request, Exception], Awaitable[JSONResponse]]:
        async def _h(_request: Request, exc: Exception) -> JSONResponse:
            return JSONResponse(status_code=status, content={"detail": str(exc)})

        return _h

    # Starlette resolves handlers via the exception MRO, so subclasses map correctly.
    app.add_exception_handler(NotFoundError, _handler(404))
    app.add_exception_handler(ConflictError, _handler(409))
    app.add_exception_handler(RegistryError, _handler(400))


def create_gui_app(
    workspace: Workspace,
    *,
    config: ServeConfig | None = None,
    engine: CommandKevEngine | None = None,
    job_manager: JobManager | None = None,
    allowed_hosts: Iterable[str] | None = None,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    serving_model_id: str | None = None,
    serving_backend: Literal["auto", "mlx", "torch"] = "auto",
) -> FastAPI:
    """Create the GUI app serving `/ui/api/*`, `/v1/kev/*`, and (if present) `/ui/` static files."""
    resolved_engine = engine if engine is not None else CommandKevEngine(config=config)
    jobs = job_manager if job_manager is not None else JobManager(workspace.jobs_dir)
    service = GuiService(workspace, jobs)
    serving = ServingManager(workspace, resolved_engine, service)
    service.protected_model_ids = lambda: serving.protected_model_ids
    hosts = frozenset(allowed_hosts) if allowed_hosts is not None else DEFAULT_ALLOWED_HOSTS

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        serving.bind_loop(asyncio.get_running_loop())
        if serving_model_id is not None:
            serving.request_switch(serving_model_id, backend=serving_backend)  # background load
        elif resolved_engine.backend.backend_name != "heuristic":
            await resolved_engine.warmup()
        try:
            yield
        finally:
            # Terminate running job process groups so training never outlives the server.
            jobs.shutdown()
            if engine is None:
                resolved_engine.close()

    app = FastAPI(title="CommandKev GUI", version=__version__, lifespan=_lifespan)
    app.state.kev_engine = resolved_engine
    app.state.gui_service = service
    app.state.serving_manager = serving
    _install_error_handlers(app)

    @app.middleware("http")
    async def _local_only_guard(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        ok, reason = is_local_request_allowed(
            request.method, request.url.path, request.headers, hosts
        )
        if not ok:
            return JSONResponse(status_code=403, content={"detail": reason})
        return await call_next(request)

    app.include_router(create_kev_router(resolved_engine))
    app.include_router(
        create_gui_router(
            service, engine=resolved_engine, serving=serving, max_upload_bytes=max_upload_bytes
        )
    )

    if (STATIC_DIR / "index.html").is_file():
        from fastapi.responses import RedirectResponse
        from fastapi.staticfiles import StaticFiles

        @app.get("/", include_in_schema=False)
        async def _root() -> RedirectResponse:
            return RedirectResponse(url="/ui/")

        app.mount("/ui", StaticFiles(directory=STATIC_DIR, html=True), name="ui")

    return app
