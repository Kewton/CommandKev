"""Serving-model management for the GUI: resolve a model to a ServeConfig and hot-swap it."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Literal

from ..config import BackboneConfig, ServeConfig, load_train_config
from ..core.engine import CommandKevEngine
from ..schemas import AdapterConfig
from . import registry as reg
from .registry import ConflictError, RegistryError, Workspace

_logger = logging.getLogger(__name__)

ServingBackendName = Literal["auto", "mlx", "torch"]


def serve_config_for_model(
    ws: Workspace,
    model_id: str,
    base: ServeConfig,
    *,
    backend: ServingBackendName = "auto",
) -> ServeConfig:
    """Build the ServeConfig needed to serve `model_id` (workspace model or read-only preset).

    Workspace models carry the exact `config.yaml` used for training. Presets only ship
    `head_meta.json`, so backbone / adapter settings are reconstructed from it.
    """
    if backend not in ("auto", "mlx", "torch"):
        raise RegistryError("backend must be 'auto', 'mlx', or 'torch'")
    model_dir, _read_only = reg.resolve_model_dir(ws, model_id)
    weights = model_dir / "model.safetensors"
    if not weights.is_file():
        raise ConflictError(f"Model '{model_id}' has no trained weights yet")

    preset_spec = None
    if model_id.startswith(reg.PRESET_PREFIX):
        from ..presets import PresetNotFoundError, lookup_preset

        try:
            preset_spec = lookup_preset(model_id)
        except PresetNotFoundError:
            preset_spec = None

    cfg_path = model_dir / "config.yaml"
    if cfg_path.is_file():
        train_cfg = load_train_config(cfg_path)
        backbone, adapter = train_cfg.backbone, train_cfg.adapter
    else:
        meta_path = model_dir / "model.head_meta.json"
        if not meta_path.is_file():
            meta_path = model_dir / "head_meta.json"
        meta = reg.read_json(meta_path)
        if not isinstance(meta, dict) or not meta.get("backbone_id"):
            raise RegistryError(f"Model '{model_id}' has no usable head_meta.json")
        backbone_id = str(meta["backbone_id"])
        backbone_updates: dict[str, Any] = {}
        if preset_spec is not None:
            backbone_updates = {
                "max_tokens": preset_spec.max_tokens,
                "truncation_strategy": preset_spec.truncation_strategy,
                "micro_batch_size": preset_spec.micro_batch_size,
            }
        backbone = BackboneConfig(
            kind="dummy" if backbone_id.startswith("dummy") else "auto",
            backbone_id=backbone_id,
            hidden_size=int(
                meta.get("backbone_hidden_size")
                or (preset_spec.backbone_hidden_size if preset_spec is not None else 64)
            ),
            **backbone_updates,
        )
        adapter = AdapterConfig.model_validate(meta.get("adapter_config") or {})

    return base.model_copy(
        update={
            "backend": backend,
            "weights_path": str(weights),
            "extra_head_paths": {},
            "backbone": backbone,
            "adapter": adapter,
        }
    )


@dataclass
class SwitchState:
    status: Literal["idle", "switching", "error"] = "idle"
    target: str | None = None
    backend: str | None = None
    error: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    history: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "target": self.target,
            "backend": self.backend,
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


class ServingManager:
    """Owns the serving-model selection and drives `CommandKevEngine.swap_backend()`."""

    def __init__(self, ws: Workspace, engine: CommandKevEngine, service: Any) -> None:
        self.ws = ws
        self.engine = engine
        self.service = service
        self.base_config = engine.config
        self.state = SwitchState()
        self._task: asyncio.Task[None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._backend_choice: ServingBackendName = "auto"
        service.add_model_updated_listener(self._on_model_updated)

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    @property
    def busy(self) -> bool:
        return self._task is not None and not self._task.done()

    @property
    def protected_model_ids(self) -> set[str]:
        """Models that must not be deleted: the serving one and an in-flight switch target."""
        ids = {self.service.serving_model_id}
        if self.busy:
            ids.add(self.state.target)
        return {i for i in ids if i}

    def request_switch(
        self, model_id: str | None, *, backend: ServingBackendName = "auto"
    ) -> dict[str, Any]:
        """Validate synchronously, then swap in the background (loading may take minutes)."""
        if self.busy:
            raise ConflictError(f"A model switch to '{self.state.target}' is already in progress")
        cfg: ServeConfig | None = None
        if model_id is not None:
            cfg = serve_config_for_model(self.ws, model_id, self.base_config, backend=backend)
        self._loop = self._loop or asyncio.get_running_loop()
        self.state = SwitchState(
            status="switching",
            target=model_id,
            backend=backend if model_id else "heuristic",
            started_at=reg.utc_now_iso(),
        )
        self._backend_choice = backend
        self._task = self._loop.create_task(self._switch(model_id, cfg))
        return self.state.as_dict()

    async def wait(self) -> None:
        if self._task is not None:
            await asyncio.shield(self._task)

    async def _switch(self, model_id: str | None, cfg: ServeConfig | None) -> None:
        from ..cli import _build_serving_backend

        loader = (lambda: _build_serving_backend(cfg)) if cfg is not None else (lambda: None)
        updates = (
            {
                "weights_path": cfg.weights_path,
                "backbone": cfg.backbone,
                "adapter": cfg.adapter,
                "backend": cfg.backend,
            }
            if cfg is not None
            else {"weights_path": None, "backend": "heuristic"}
        )
        try:
            await self.engine.swap_backend(loader, reset_sessions=True, config_updates=updates)
        except Exception as exc:  # noqa: BLE001 - surface any load failure to the GUI
            _logger.exception("Switching serving model to %s failed", model_id)
            self.service.set_serving_model_id(None)
            self.state.status = "error"
            self.state.error = f"{type(exc).__name__}: {exc}"
        else:
            self.service.set_serving_model_id(model_id)
            self.state.status = "idle"
        finally:
            self.state.finished_at = reg.utc_now_iso()

    def _on_model_updated(self, model_id: str, event: str) -> None:
        """Re-load the serving model after re-calibration so new temperatures take effect.

        Called from job worker threads, so the switch is scheduled onto the event loop.
        """
        if event != "calibrated" or model_id != self.service.serving_model_id:
            return
        loop = self._loop
        if loop is None or loop.is_closed():
            return

        def _schedule() -> None:
            if self.busy:
                _logger.info("Skip auto-reload of %s: a switch is already running", model_id)
                return
            try:
                self.request_switch(model_id, backend=self._backend_choice)
            except Exception:  # noqa: BLE001
                _logger.exception("Auto-reload of re-calibrated model %s failed", model_id)

        loop.call_soon_threadsafe(_schedule)
