"""Filesystem-backed registry for GUI datasets, models, and config presets.

Everything lives under a single `workspace/` root (no database):

```
workspace/
  datasets/<name>/   manifest.json + flat (`kev extract`) or corpus (`kev corpus build`) layout
  models/<name>/     model.safetensors, *.head_meta.json, config.yaml, train_log.jsonl, ...
  cache/             shared Backbone Feature Cache `.npz` files
  jobs/<job_id>/     status.json, stdout.log, stderr.log, result_<n>.json
```

Pretrained presets (e.g. `artifacts/presets/`) are exposed read-only.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Any

import yaml

from ..config import TrainConfig

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
MANIFEST_NAME = "manifest.json"
PRESET_PREFIX = "preset:"

FLAT_SPLIT = "."
CORPUS_SPLITS: tuple[str, ...] = ("repo_stratified_task_split", "unseen_repo_split")
SPLIT_KINDS: tuple[str, ...] = ("train", "val", "test")
EXAMPLE_KINDS: tuple[str, ...] = ("span", "guard")
PREVIEW_FILES: frozenset[str] = frozenset(
    {f"{ex}_{sp}" for ex in EXAMPLE_KINDS for sp in SPLIT_KINDS}
    | {"all_span", "all_guard", "traces", "synthetic_traces"}
)

# Training hyper-parameters the GUI may override on top of a preset YAML.
TRAINING_OVERRIDE_KEYS: frozenset[str] = frozenset(
    {
        "epochs",
        "backend",
        "learning_rate",
        "micro_batch_size",
        "seed",
        "weight_decay",
        "gradient_accumulation_steps",
    }
)


class RegistryError(ValueError):
    """Invalid request against the workspace registry (maps to HTTP 400)."""


class NotFoundError(RegistryError):
    """Requested dataset / model / preset does not exist (maps to HTTP 404)."""


class ConflictError(RegistryError):
    """Operation conflicts with current state (maps to HTTP 409)."""


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def validate_name(name: str, *, kind: str = "name") -> str:
    """Validate a user-supplied resource name (no separators, no leading dot)."""
    if not isinstance(name, str) or not NAME_RE.fullmatch(name):
        raise RegistryError(
            f"Invalid {kind} {name!r}: use 1-64 chars of [A-Za-z0-9._-], starting alphanumeric"
        )
    return name


def ensure_within(base: Path, candidate: Path) -> Path:
    """Resolve `candidate` and guarantee it stays inside `base` (path traversal guard)."""
    base_resolved = base.resolve()
    resolved = candidate.resolve()
    if resolved != base_resolved and base_resolved not in resolved.parents:
        raise RegistryError(f"Path escapes allowed root: {candidate}")
    return resolved


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, data: Any) -> None:
    atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=False))


def read_json(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def count_jsonl(path: Path) -> int:
    """Count non-empty lines of a JSONL file (0 if missing)."""
    if not path.is_file():
        return 0
    n = 0
    with path.open("rb") as fh:
        for line in fh:
            if line.strip():
                n += 1
    return n


def read_jsonl_head(path: Path, limit: int) -> list[Any]:
    rows: list[Any] = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if len(rows) >= limit:
                break
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError:
                rows.append({"_raw": stripped[:2000]})
    return rows


def _sanitize_component(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "x"


@dataclass(frozen=True)
class Workspace:
    """Resolved workspace roots used by the GUI."""

    root: Path
    configs_dir: Path | Traversable | None = None
    presets_dir: Path | None = None
    presets_dirs: tuple[Path, ...] = ()
    presets_cache_dir: Path | None = None

    @classmethod
    def create(
        cls,
        root: str | Path,
        *,
        configs_dir: str | Path | Traversable | None = None,
        presets_dir: str | Path | None = None,
        presets_dirs: Sequence[str | Path] | None = None,
        presets_cache_dir: str | Path | None = None,
    ) -> Workspace:
        if not configs_dir:
            resolved_configs: Path | Traversable | None = None
        elif isinstance(configs_dir, (str, os.PathLike)):
            resolved_configs = Path(configs_dir).resolve()
        else:
            resolved_configs = configs_dir
        resolved_presets_dir = Path(presets_dir).resolve() if presets_dir else None
        if presets_dirs is None:
            resolved_presets_dirs = (resolved_presets_dir,) if resolved_presets_dir else ()
        else:
            resolved_presets_dirs = tuple(Path(d).resolve() for d in presets_dirs)
        ws = cls(
            root=Path(root).resolve(),
            configs_dir=resolved_configs,
            presets_dir=resolved_presets_dir,
            presets_dirs=resolved_presets_dirs,
            presets_cache_dir=Path(presets_cache_dir).resolve() if presets_cache_dir else None,
        )
        ws.ensure()
        return ws

    @property
    def datasets_dir(self) -> Path:
        return self.root / "datasets"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def cache_dir(self) -> Path:
        return self.root / "cache"

    @property
    def jobs_dir(self) -> Path:
        return self.root / "jobs"

    def ensure(self) -> None:
        for d in (self.datasets_dir, self.models_dir, self.cache_dir, self.jobs_dir):
            d.mkdir(parents=True, exist_ok=True)

    def dataset_path(self, name: str) -> Path:
        validate_name(name, kind="dataset name")
        return ensure_within(self.datasets_dir, self.datasets_dir / name)

    def model_path(self, name: str) -> Path:
        validate_name(name, kind="model name")
        return ensure_within(self.models_dir, self.models_dir / name)

    def feature_cache_path(
        self, dataset: str, split: str, backbone_id: str, max_tokens: int, truncation: str
    ) -> Path:
        """Shared Feature Cache path; key covers everything that changes backbone outputs."""
        split_part = "flat" if split == FLAT_SPLIT else split
        fname = "__".join(
            [
                _sanitize_component(dataset),
                _sanitize_component(split_part),
                _sanitize_component(backbone_id),
                f"t{int(max_tokens)}-{_sanitize_component(truncation)}",
            ]
        )
        return ensure_within(self.cache_dir, self.cache_dir / f"{fname}.npz")


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


def _split_counts(split_dir: Path) -> dict[str, int]:
    return {
        f"{ex}_{sp}": count_jsonl(split_dir / f"{ex}_{sp}.jsonl")
        for ex in EXAMPLE_KINDS
        for sp in SPLIT_KINDS
        if (split_dir / f"{ex}_{sp}.jsonl").is_file()
    }


def detect_layout(ds_dir: Path) -> str:
    """Return `corpus`, `flat`, or `empty` for a dataset directory."""
    if any((ds_dir / s).is_dir() for s in CORPUS_SPLITS):
        return "corpus"
    if any((ds_dir / f"{ex}_train.jsonl").is_file() for ex in EXAMPLE_KINDS):
        return "flat"
    return "empty"


def list_dataset_splits(ds_dir: Path) -> list[dict[str, Any]]:
    """Enumerate trainable splits (`--data-dir` candidates) with example counts."""
    layout = detect_layout(ds_dir)
    if layout == "flat":
        return [{"split": FLAT_SPLIT, "counts": _split_counts(ds_dir)}]
    if layout == "corpus":
        return [
            {"split": s, "counts": _split_counts(ds_dir / s)}
            for s in CORPUS_SPLITS
            if (ds_dir / s).is_dir()
        ]
    return []


def describe_dataset(ws: Workspace, name: str) -> dict[str, Any]:
    ds_dir = ws.dataset_path(name)
    if not ds_dir.is_dir():
        raise NotFoundError(f"Dataset not found: {name}")
    manifest = read_json(ds_dir / MANIFEST_NAME, default={}) or {}
    layout = detect_layout(ds_dir)
    info: dict[str, Any] = {
        "name": name,
        "layout": layout,
        "source": manifest.get("source", "unknown"),
        "created_at": manifest.get("created_at"),
        "status": manifest.get("status", "ready" if layout != "empty" else "empty"),
        "splits": list_dataset_splits(ds_dir),
        "manifest": manifest,
    }
    if layout == "corpus":
        info["all_counts"] = {
            "all_span": count_jsonl(ds_dir / "all_span.jsonl"),
            "all_guard": count_jsonl(ds_dir / "all_guard.jsonl"),
        }
        holdout = read_json(ds_dir / "unseen_repo_split" / "holdout_repos.json")
        if holdout is not None:
            info["holdout_repos"] = holdout
    return info


def list_datasets(ws: Workspace) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for child in sorted(ws.datasets_dir.iterdir()) if ws.datasets_dir.is_dir() else []:
        if child.is_dir() and NAME_RE.fullmatch(child.name):
            out.append(describe_dataset(ws, child.name))
    return out


def resolve_dataset_split_dir(ws: Workspace, name: str, split: str) -> Path:
    """Return the `--data-dir` for a dataset split, validating it exists."""
    ds_dir = ws.dataset_path(name)
    if not ds_dir.is_dir():
        raise NotFoundError(f"Dataset not found: {name}")
    split = split or FLAT_SPLIT
    valid = {s["split"] for s in list_dataset_splits(ds_dir)}
    if split not in valid:
        raise RegistryError(
            f"Split {split!r} not available for dataset {name!r} (available: {sorted(valid)})"
        )
    if split == FLAT_SPLIT:
        return ds_dir
    return ensure_within(ds_dir, ds_dir / split)


def preview_dataset(
    ws: Workspace, name: str, *, split: str = FLAT_SPLIT, file: str = "span_train", limit: int = 5
) -> list[Any]:
    if file not in PREVIEW_FILES:
        raise RegistryError(f"Unsupported preview file {file!r}")
    ds_dir = ws.dataset_path(name)
    if not ds_dir.is_dir():
        raise NotFoundError(f"Dataset not found: {name}")
    if file.startswith("all_") or "traces" in file:
        base = ds_dir
    else:
        base = resolve_dataset_split_dir(ws, name, split)
    limit = max(1, min(int(limit), 100))
    return read_jsonl_head(ensure_within(ds_dir, base / f"{file}.jsonl"), limit)


def create_dataset_dir(ws: Workspace, name: str, *, source: str, params: dict[str, Any]) -> Path:
    """Create a new (empty) dataset directory with a `pending` manifest."""
    ds_dir = ws.dataset_path(name)
    if ds_dir.exists():
        raise ConflictError(f"Dataset already exists: {name}")
    ds_dir.mkdir(parents=True)
    write_dataset_manifest(
        ds_dir,
        {
            "name": name,
            "source": source,
            "params": params,
            "created_at": utc_now_iso(),
            "status": "pending",
        },
    )
    return ds_dir


def write_dataset_manifest(ds_dir: Path, manifest: dict[str, Any]) -> None:
    atomic_write_json(ds_dir / MANIFEST_NAME, manifest)


def update_manifest(dir_path: Path, **updates: Any) -> dict[str, Any]:
    manifest = read_json(dir_path / MANIFEST_NAME, default={}) or {}
    manifest.update(updates)
    atomic_write_json(dir_path / MANIFEST_NAME, manifest)
    return manifest


def delete_dataset(ws: Workspace, name: str) -> None:
    ds_dir = ws.dataset_path(name)
    if not ds_dir.is_dir():
        raise NotFoundError(f"Dataset not found: {name}")
    shutil.rmtree(ds_dir)


def validate_traces_jsonl(data: bytes) -> int:
    """Validate an uploaded traces JSONL payload (each non-empty line a JSON object)."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RegistryError("Upload must be UTF-8 encoded JSONL") from exc
    n = 0
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RegistryError(f"Invalid JSON on line {lineno}: {exc.msg}") from exc
        if not isinstance(obj, dict):
            raise RegistryError(f"Line {lineno} is not a JSON object")
        n += 1
    if n == 0:
        raise RegistryError("Upload contains no JSONL records")
    return n


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def _find_head_meta(model_dir: Path) -> Path | None:
    for cand in (model_dir / "model.head_meta.json", model_dir / "head_meta.json"):
        if cand.is_file():
            return cand
    return None


def _is_calibrated(head_meta: dict[str, Any] | None, model_dir: Path) -> bool:
    if (model_dir / "calibration.json").is_file():
        return True
    if not head_meta:
        return False
    for spec in (head_meta.get("heads") or {}).values():
        temp = spec.get("temperature")
        temps = temp if isinstance(temp, list) else [temp]
        if any(t is not None and abs(float(t) - 1.0) > 1e-9 for t in temps):
            return True
    return False


def _summarize_eval(eval_report: dict[str, Any] | None) -> dict[str, Any]:
    """Pick headline metrics from a `kev eval` summary without assuming a fixed schema."""
    if not eval_report:
        return {}
    wanted = ("recall", "f1", "ece", "fpr", "tpr", "nll")
    out: dict[str, Any] = {}

    def _walk(obj: Any, prefix: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                _walk(v, f"{prefix}.{k}" if prefix else str(k))
        elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
            leaf = prefix.rsplit(".", 1)[-1].lower()
            if any(w in leaf for w in wanted):
                out[prefix] = obj

    _walk(eval_report, "")
    return dict(list(out.items())[:12])


def _model_info(model_id: str, model_dir: Path, *, read_only: bool) -> dict[str, Any]:
    meta_path = _find_head_meta(model_dir)
    head_meta = read_json(meta_path) if meta_path else None
    manifest = read_json(model_dir / MANIFEST_NAME, default={}) or {}
    eval_report = read_json(model_dir / "eval.json")
    weights = model_dir / "model.safetensors"
    heads = (head_meta or {}).get("heads") or {}
    return {
        "id": model_id,
        "name": model_dir.name if not read_only else model_id[len(PRESET_PREFIX) :],
        "source": "preset" if read_only else "workspace",
        "origin": manifest.get("source"),  # e.g. "colab" for imported weights
        "read_only": read_only,
        "status": manifest.get("status", "ready" if weights.is_file() else "incomplete"),
        "has_weights": weights.is_file(),
        "has_config": (model_dir / "config.yaml").is_file(),
        "backbone_id": (head_meta or {}).get("backbone_id"),
        "backbone_hidden_size": (head_meta or {}).get("backbone_hidden_size"),
        "hidden_size": (head_meta or {}).get("hidden_size"),
        "heads": sorted(heads.keys()),
        "calibrated": _is_calibrated(head_meta, model_dir),
        "created_at": manifest.get("created_at") or (head_meta or {}).get("created_at"),
        "dataset": manifest.get("dataset"),
        "split": manifest.get("split"),
        "metrics": _summarize_eval(eval_report),
    }


def preset_search_dirs(ws: Workspace) -> tuple[Path, ...]:
    """Preset roots to scan, in priority order (local dirs before the shared cache)."""
    if ws.presets_dirs:
        return ws.presets_dirs
    return (ws.presets_dir,) if ws.presets_dir is not None else ()


def _iter_preset_model_dirs(presets_dir: Path) -> list[Path]:
    if not presets_dir.is_dir():
        return []
    return sorted({p.parent for p in presets_dir.rglob("model.safetensors") if p.is_file()})


def resolve_model_dir(ws: Workspace, model_id: str) -> tuple[Path, bool]:
    """Resolve a model id to `(directory, read_only)`."""
    if model_id.startswith(PRESET_PREFIX):
        rel = model_id[len(PRESET_PREFIX) :]
        parts = rel.split("/")
        if not rel or any(not NAME_RE.fullmatch(p) for p in parts):
            raise RegistryError(f"Invalid preset model id {model_id!r}")
        for presets_dir in preset_search_dirs(ws):
            model_dir = ensure_within(presets_dir, presets_dir.joinpath(*parts))
            if (model_dir / "model.safetensors").is_file():
                return model_dir, True
        raise NotFoundError(f"Model not found: {model_id}")
    model_dir = ws.model_path(model_id)
    if not model_dir.is_dir():
        raise NotFoundError(f"Model not found: {model_id}")
    return model_dir, False


def list_models(ws: Workspace) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if ws.models_dir.is_dir():
        for child in sorted(ws.models_dir.iterdir()):
            if child.is_dir() and NAME_RE.fullmatch(child.name):
                out.append(_model_info(child.name, child, read_only=False))
    seen: set[str] = set()
    for presets_dir in preset_search_dirs(ws):
        for model_dir in _iter_preset_model_dirs(presets_dir):
            rel = model_dir.relative_to(presets_dir).as_posix()
            if all(NAME_RE.fullmatch(p) for p in rel.split("/")):
                model_id = f"{PRESET_PREFIX}{rel}"
                if model_id in seen:
                    continue
                seen.add(model_id)
                out.append(_model_info(model_id, model_dir, read_only=True))
    return out


def read_train_log(model_dir: Path, limit: int = 5000) -> list[dict[str, Any]]:
    entries = read_jsonl_head(model_dir / "train_log.jsonl", limit)
    return [e for e in entries if isinstance(e, dict)]


def describe_model(ws: Workspace, model_id: str) -> dict[str, Any]:
    model_dir, read_only = resolve_model_dir(ws, model_id)
    info = _model_info(model_id, model_dir, read_only=read_only)
    meta_path = _find_head_meta(model_dir)
    config_path = model_dir / "config.yaml"
    info.update(
        {
            "head_meta": read_json(meta_path) if meta_path else None,
            "config_yaml": config_path.read_text(encoding="utf-8")
            if config_path.is_file()
            else None,
            "manifest": read_json(model_dir / MANIFEST_NAME, default={}),
            "train_log": read_train_log(model_dir),
            "eval": read_json(model_dir / "eval.json"),
            "calibration": read_json(model_dir / "calibration.json"),
            "bench": read_json(model_dir / "bench.json"),
        }
    )
    return info


def create_model_dir(ws: Workspace, name: str, *, manifest: dict[str, Any]) -> Path:
    model_dir = ws.model_path(name)
    if model_dir.exists():
        raise ConflictError(f"Model already exists: {name}")
    model_dir.mkdir(parents=True)
    atomic_write_json(model_dir / MANIFEST_NAME, {"created_at": utc_now_iso(), **manifest})
    return model_dir


def delete_model(ws: Workspace, model_id: str) -> None:
    model_dir, read_only = resolve_model_dir(ws, model_id)
    if read_only:
        raise ConflictError(f"Preset model is read-only: {model_id}")
    shutil.rmtree(model_dir)


# ---------------------------------------------------------------------------
# Config presets
# ---------------------------------------------------------------------------


def _classify_config(data: Any) -> str:
    if isinstance(data, dict) and ("training" in data or "heads" in data):
        return "train"
    if isinstance(data, dict) and ("mode" in data or "timeout_ms" in data):
        return "serve"
    return "unknown"


def _config_preset_files(configs_dir: Path | Traversable) -> list[Path | Traversable]:
    """List YAML preset files in a real directory or a packaged `Traversable`."""
    if isinstance(configs_dir, Path):
        return sorted(configs_dir.glob("*.y*ml"))
    return sorted(
        (child for child in configs_dir.iterdir() if child.name.endswith((".yaml", ".yml"))),
        key=lambda child: child.name,
    )


def list_config_presets(ws: Workspace) -> list[dict[str, Any]]:
    if ws.configs_dir is None or not ws.configs_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for path in _config_preset_files(ws.configs_dir):
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            data = None
        backbone = (data or {}).get("backbone") if isinstance(data, dict) else None
        out.append(
            {
                "name": path.name,
                "kind": _classify_config(data),
                "backbone_id": (backbone or {}).get("backbone_id")
                if isinstance(backbone, dict)
                else None,
            }
        )
    return out


def resolve_config_preset(ws: Workspace, name: str) -> Path | Traversable:
    if ws.configs_dir is None:
        raise NotFoundError("No configs directory configured")
    if not NAME_RE.fullmatch(name) or not name.endswith((".yaml", ".yml")):
        raise RegistryError(f"Invalid config preset name {name!r}")
    if isinstance(ws.configs_dir, Path):
        path: Path | Traversable = ensure_within(ws.configs_dir, ws.configs_dir / name)
    else:
        path = ws.configs_dir / name
    if not path.is_file():
        raise NotFoundError(f"Config preset not found: {name}")
    return path


def build_train_config(
    ws: Workspace, preset: str, overrides: dict[str, Any] | None = None
) -> TrainConfig:
    """Load a train preset YAML and apply whitelisted `training.*` overrides (validated)."""
    path = resolve_config_preset(ws, preset)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if _classify_config(data) != "train":
        raise RegistryError(f"Config preset {preset!r} is not a training config")
    overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
    unknown = set(overrides) - TRAINING_OVERRIDE_KEYS
    if unknown:
        raise RegistryError(f"Unsupported training overrides: {sorted(unknown)}")
    training = dict(data.get("training") or {})
    training.update(overrides)
    data["training"] = training
    try:
        return TrainConfig.model_validate(data)
    except ValueError as exc:
        raise RegistryError(f"Invalid training config: {exc}") from exc


def dump_train_config(cfg: TrainConfig) -> str:
    return yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
