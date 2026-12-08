"""Import externally trained weights (e.g. Google Colab) into the GUI workspace.

Flow (no multipart dependency, one raw-body upload per file):

1. `stage_file()` puts whitelisted files into `workspace/models/.staging/<name>/`
2. `commit_import()` validates the pair (schema, SHA-256 pairing, tensor keys / shapes /
   finiteness via `weights.load_weights`), optionally checks a training preset against the
   artifact and stores it as `config.yaml`, then atomically moves the directory to
   `workspace/models/<name>/`.

`assign_config()` attaches a training preset to an existing workspace model that has weights
but no `config.yaml`, enabling local calibrate / eval / bench.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from ..config import TrainConfig
from ..schemas import HeadMeta
from ..weights import WeightCompatibilityError, load_weights
from . import registry as reg
from .registry import ConflictError, RegistryError, Workspace

STAGING_DIRNAME = ".staging"
WEIGHTS_FILE = "model.safetensors"
META_FILE = "model.head_meta.json"
REQUIRED_FILES: tuple[str, ...] = (WEIGHTS_FILE, META_FILE)
OPTIONAL_FILES: tuple[str, ...] = ("train_log.jsonl", "eval.json", "calibration.json")
IMPORT_FILES: frozenset[str] = frozenset(REQUIRED_FILES + OPTIONAL_FILES)
ADAPTER_FIELDS: tuple[str, ...] = (
    "hidden_size",
    "intermediate_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "chunk_sizes",
    "encoder_layers_per_level",
)


def staging_root(ws: Workspace) -> Path:
    return ws.models_dir / STAGING_DIRNAME


def staging_path(ws: Workspace, name: str) -> Path:
    reg.validate_name(name, kind="model name")
    root = staging_root(ws)
    return reg.ensure_within(root, root / name)


def _ensure_name_available(ws: Workspace, name: str) -> None:
    if ws.model_path(name).exists():
        raise ConflictError(f"Model already exists: {name}")


def stage_file(ws: Workspace, name: str, filename: str, data: bytes) -> dict[str, Any]:
    """Store one uploaded file in the staging area for `name`."""
    if filename not in IMPORT_FILES:
        raise RegistryError(
            f"Unsupported import file {filename!r}; allowed: {sorted(IMPORT_FILES)}"
        )
    _ensure_name_available(ws, name)
    if not data:
        raise RegistryError(f"{filename} is empty")
    stage = staging_path(ws, name)
    stage.mkdir(parents=True, exist_ok=True)
    target = reg.ensure_within(stage, stage / filename)
    tmp = target.with_name(f".{filename}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, target)
    return staging_status(ws, name)


def staging_status(ws: Workspace, name: str) -> dict[str, Any]:
    stage = staging_path(ws, name)
    files = {
        f: (stage / f).stat().st_size
        for f in sorted(IMPORT_FILES)
        if stage.is_dir() and (stage / f).is_file()
    }
    return {
        "name": name,
        "files": files,
        "missing": [f for f in REQUIRED_FILES if f not in files],
        "ready": all(f in files for f in REQUIRED_FILES),
    }


def discard_staging(ws: Workspace, name: str) -> bool:
    stage = staging_path(ws, name)
    if not stage.is_dir():
        return False
    shutil.rmtree(stage)
    return True


def validate_artifact(model_dir: Path) -> HeadMeta:
    """Validate a weights + head_meta pair without loading any backbone."""
    try:
        meta_raw = json.loads((model_dir / META_FILE).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RegistryError(f"{META_FILE} is not valid JSON: {exc}") from exc
    if not isinstance(meta_raw, dict) or not meta_raw.get("weights_sha256"):
        raise RegistryError(
            f"{META_FILE} has no weights_sha256, so the weights/metadata pairing cannot be "
            "verified. Re-export with `kev train` / `kev calibrate`."
        )
    try:
        _tensors, meta = load_weights(model_dir / WEIGHTS_FILE, verify_sha256=True)
    except WeightCompatibilityError as exc:
        hint = ""
        if "SHA-256" in str(exc):
            hint = (
                " (the files are not a matching pair: e.g. best.safetensors with "
                "model.head_meta.json; upload model.safetensors with model.head_meta.json, "
                "or best.safetensors renamed together with best.head_meta.json)"
            )
        raise RegistryError(f"Weights validation failed: {exc}{hint}") from exc
    if meta.artifact_type != "bundle":
        raise RegistryError(
            f"Only bundle artifacts (adapter + heads) can be imported, got {meta.artifact_type!r}"
        )
    _validate_optional_files(model_dir)
    return meta


def _validate_optional_files(model_dir: Path) -> None:
    for fname in ("eval.json", "calibration.json"):
        path = model_dir / fname
        if path.is_file():
            data = reg.read_json(path)
            if not isinstance(data, dict):
                raise RegistryError(f"{fname} must contain a JSON object")
    log = model_dir / "train_log.jsonl"
    if log.is_file():
        with log.open("r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                try:
                    json.loads(line)
                except json.JSONDecodeError as exc:
                    raise RegistryError(f"train_log.jsonl line {lineno}: {exc.msg}") from exc


def check_preset_compat(cfg: TrainConfig, meta: HeadMeta) -> None:
    """Ensure a training preset describes the same backbone / adapter as the artifact."""
    problems: list[str] = []
    if cfg.backbone.backbone_id != meta.backbone_id:
        problems.append(
            f"backbone_id: preset={cfg.backbone.backbone_id!r} model={meta.backbone_id!r}"
        )
    if cfg.backbone.hidden_size != meta.backbone_hidden_size:
        problems.append(
            f"backbone.hidden_size: preset={cfg.backbone.hidden_size} "
            f"model={meta.backbone_hidden_size}"
        )
    if cfg.adapter.hidden_size != meta.hidden_size:
        problems.append(
            f"adapter.hidden_size: preset={cfg.adapter.hidden_size} model={meta.hidden_size}"
        )
    if meta.adapter_config is not None:
        for field_name in ADAPTER_FIELDS:
            want = getattr(cfg.adapter, field_name)
            got = getattr(meta.adapter_config, field_name)
            if want != got:
                problems.append(f"adapter.{field_name}: preset={want!r} model={got!r}")
    if problems:
        raise RegistryError("Preset does not match the model: " + "; ".join(problems))


def _load_preset(ws: Workspace, preset: str) -> TrainConfig:
    return reg.build_train_config(ws, preset, None)


def commit_import(
    ws: Workspace,
    name: str,
    *,
    preset: str | None = None,
    source: str = "import",
    note: str = "",
) -> dict[str, Any]:
    """Validate the staged files and move them to `workspace/models/<name>/`."""
    _ensure_name_available(ws, name)
    stage = staging_path(ws, name)
    status = staging_status(ws, name)
    if not stage.is_dir() or not status["ready"]:
        raise RegistryError(f"Missing required files for import: {status['missing']}")
    if not source or len(source) > 32 or not reg.NAME_RE.fullmatch(source):
        raise RegistryError("source must be a short label like 'colab'")

    meta = validate_artifact(stage)
    if preset:
        cfg = _load_preset(ws, preset)
        check_preset_compat(cfg, meta)
        reg.atomic_write_text(stage / "config.yaml", reg.dump_train_config(cfg))

    reg.atomic_write_json(
        stage / reg.MANIFEST_NAME,
        {
            "name": name,
            "status": "ready",
            "source": source,
            "imported_at": reg.utc_now_iso(),
            "created_at": meta.created_at,
            "created_by_backend": meta.created_by_backend,
            "weights_sha256": meta.weights_sha256,
            "preset": preset,
            "note": note[:500],
            "files": sorted(status["files"]),
        },
    )
    os.replace(stage, ws.model_path(name))
    return reg.describe_model(ws, name)


def assign_config(ws: Workspace, model_id: str, preset: str) -> dict[str, Any]:
    """Attach a compatible training preset as `config.yaml` to a workspace model."""
    model_dir, read_only = reg.resolve_model_dir(ws, model_id)
    if read_only:
        raise ConflictError(f"Preset model is read-only: {model_id}")
    if (model_dir / "config.yaml").is_file():
        raise ConflictError(f"Model '{model_id}' already has a training config")
    if not (model_dir / WEIGHTS_FILE).is_file():
        raise ConflictError(f"Model '{model_id}' has no weights")
    try:
        _tensors, meta = load_weights(model_dir / WEIGHTS_FILE, verify_sha256=True)
    except WeightCompatibilityError as exc:
        raise RegistryError(f"Weights validation failed: {exc}") from exc
    cfg = _load_preset(ws, preset)
    check_preset_compat(cfg, meta)
    reg.atomic_write_text(model_dir / "config.yaml", reg.dump_train_config(cfg))
    reg.update_manifest(model_dir, preset=preset, config_assigned_at=reg.utc_now_iso())
    return reg.describe_model(ws, model_id)


def list_pending_imports(ws: Workspace) -> list[dict[str, Any]]:
    root = staging_root(ws)
    if not root.is_dir():
        return []
    return [
        staging_status(ws, child.name)
        for child in sorted(root.iterdir())
        if child.is_dir() and reg.NAME_RE.fullmatch(child.name)
    ]
