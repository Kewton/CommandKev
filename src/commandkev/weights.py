"""Cross-platform `.safetensors` + `<stem>.head_meta.json` I/O and compatibility guards.

All tensors are serialized via ``safetensors.numpy`` as contiguous ``float32`` arrays
using a backend-agnostic key naming convention so MLX and PyTorch load each other's
weights directly with zero conversion.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file, save_file

from .schemas import SCHEMA_VERSION, AdapterConfig, HeadMeta, HeadSpec

SUPPORTED_SCHEMA_VERSIONS: frozenset[str] = frozenset({SCHEMA_VERSION})


class WeightCompatibilityError(ValueError):
    """Raised when weight tensors or metadata fail strict compatibility checks."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(64 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def meta_path_for(weights_path: str | Path) -> Path:
    """Return the primary `<stem>.head_meta.json` sidecar path for a `.safetensors` file."""
    p = Path(weights_path)
    return p.with_name(f"{p.stem}.head_meta.json")


def resolve_meta_path(weights_path: str | Path) -> Path:
    """Locate `<stem>.head_meta.json` first, falling back to `<dir>/head_meta.json`."""
    p = Path(weights_path)
    primary = meta_path_for(p)
    if primary.is_file():
        return primary
    fallback = p.parent / "head_meta.json"
    if fallback.is_file():
        return fallback
    raise WeightCompatibilityError(
        f"Metadata file not found for {p}: expected {primary.name} or head_meta.json"
    )


def expected_adapter_shapes(
    adapter_cfg: AdapterConfig,
    backbone_hidden_size: int,
) -> dict[str, tuple[int, ...]]:
    """Compute the exact canonical key -> shape mapping for PHOTON Hierarchical Adapter."""
    d = adapter_cfg.hidden_size
    inter = adapter_cfg.intermediate_size
    q_dim = adapter_cfg.num_attention_heads * adapter_cfg.head_dim
    kv_dim = adapter_cfg.num_key_value_heads * adapter_cfg.head_dim

    shapes: dict[str, tuple[int, ...]] = {
        "adapter.input_pre_norm.weight": (backbone_hidden_size,),
        "adapter.input_proj.weight": (d, backbone_hidden_size),
        "adapter.input_norm.weight": (d,),
        "adapter.level_weights": (adapter_cfg.levels + 1,),
        "adapter.output_norm.weight": (d,),
    }
    for lv, chunk_size in enumerate(adapter_cfg.chunk_sizes):
        shapes[f"adapter.chunkers.{lv}.proj.weight"] = (d, chunk_size * d)
        for layer_idx in range(adapter_cfg.encoder_layers_per_level[lv]):
            prefix = f"adapter.encoders.{lv}.{layer_idx}"
            shapes[f"{prefix}.attn_norm.weight"] = (d,)
            shapes[f"{prefix}.attn.q_proj.weight"] = (q_dim, d)
            shapes[f"{prefix}.attn.k_proj.weight"] = (kv_dim, d)
            shapes[f"{prefix}.attn.v_proj.weight"] = (kv_dim, d)
            shapes[f"{prefix}.attn.o_proj.weight"] = (d, q_dim)
            shapes[f"{prefix}.ffn_norm.weight"] = (d,)
            shapes[f"{prefix}.ffn.gate_proj.weight"] = (inter, d)
            shapes[f"{prefix}.ffn.up_proj.weight"] = (inter, d)
            shapes[f"{prefix}.ffn.down_proj.weight"] = (d, inter)
    return shapes


def expected_head_shapes(
    head_name: str,
    spec: HeadSpec,
    hidden_size: int,
) -> dict[str, tuple[int, ...]]:
    """Compute the exact canonical key -> shape mapping for a signal head."""
    in_dim = 5 * hidden_size
    h_dim = spec.head_hidden_dim
    out_dim = spec.out_dim
    prefix = f"heads.{head_name}"
    return {
        f"{prefix}.fc1.weight": (h_dim, in_dim),
        f"{prefix}.fc1.bias": (h_dim,),
        f"{prefix}.norm.weight": (h_dim,),
        f"{prefix}.fc2.weight": (out_dim, h_dim),
        f"{prefix}.fc2.bias": (out_dim,),
        f"{prefix}.residual_alpha": (out_dim,),
    }


def expected_artifact_shapes(meta: HeadMeta) -> dict[str, tuple[int, ...]]:
    """Return the exact expected tensor shapes for the given artifact metadata."""
    shapes: dict[str, tuple[int, ...]] = {}
    if meta.artifact_type in ("bundle", "adapter"):
        if meta.adapter_config is None:
            raise WeightCompatibilityError(
                f"artifact_type={meta.artifact_type!r} missing adapter_config"
            )
        shapes.update(expected_adapter_shapes(meta.adapter_config, meta.backbone_hidden_size))
    if meta.artifact_type in ("bundle", "head"):
        for name, spec in meta.heads.items():
            shapes.update(expected_head_shapes(name, spec, meta.hidden_size))
    return shapes


def _normalize_tensors(tensors: dict[str, Any]) -> dict[str, np.ndarray]:
    """Convert backend tensors into contiguous float32 NumPy arrays with finiteness check."""
    normalized: dict[str, np.ndarray] = {}
    for key, arr in tensors.items():
        if hasattr(arr, "detach"):
            np_arr = arr.detach().cpu().float().numpy()
        else:
            np_arr = np.asarray(arr, dtype=np.float32)
        np_arr = np.ascontiguousarray(np_arr, dtype=np.float32)
        if not np.all(np.isfinite(np_arr)):
            raise WeightCompatibilityError(f"Tensor {key!r} contains NaN or Inf values")
        normalized[key] = np_arr
    return normalized


def validate_tensors_against_meta(
    tensors: dict[str, np.ndarray],
    meta: HeadMeta,
) -> None:
    """Strictly verify tensor keys, shapes, and finiteness against `HeadMeta`."""
    if meta.schema_version not in SUPPORTED_SCHEMA_VERSIONS:
        raise WeightCompatibilityError(
            f"Unsupported schema_version={meta.schema_version!r}; "
            f"supported={sorted(SUPPORTED_SCHEMA_VERSIONS)}"
        )

    expected = expected_artifact_shapes(meta)
    actual_keys = set(tensors.keys())
    expected_keys = set(expected.keys())

    missing = sorted(expected_keys - actual_keys)
    extra = sorted(actual_keys - expected_keys)
    if missing or extra:
        raise WeightCompatibilityError(
            f"Weight key mismatch for artifact_type={meta.artifact_type!r}: "
            f"missing={missing[:5]} ({len(missing)} total), "
            f"unexpected={extra[:5]} ({len(extra)} total)"
        )

    for key, exp_shape in expected.items():
        arr = tensors[key]
        if tuple(arr.shape) != exp_shape:
            raise WeightCompatibilityError(
                f"Shape mismatch for {key!r}: expected {exp_shape}, got {tuple(arr.shape)}"
            )
        if not np.all(np.isfinite(arr)):
            raise WeightCompatibilityError(f"Non-finite values detected in tensor {key!r}")


def save_weights(
    weights_path: str | Path,
    tensors: dict[str, Any],
    meta: HeadMeta,
    *,
    write_legacy_meta_alias: bool = False,
) -> tuple[Path, Path]:
    """Atomically save `.safetensors` weights and paired `<stem>.head_meta.json`.

    Returns ``(weights_path, meta_path)``.
    """
    w_path = Path(weights_path)
    if w_path.suffix != ".safetensors":
        w_path = w_path.with_suffix(".safetensors")
    w_path.parent.mkdir(parents=True, exist_ok=True)

    normalized = _normalize_tensors(tensors)
    validate_tensors_against_meta(normalized, meta)

    header_meta = {
        "schema_version": meta.schema_version,
        "artifact_type": meta.artifact_type,
        "backbone_id": meta.backbone_id,
        "backbone_hidden_size": str(meta.backbone_hidden_size),
        "hidden_size": str(meta.hidden_size),
    }

    tmp_weights = w_path.with_name(f".{w_path.name}.tmp")
    save_file(normalized, str(tmp_weights), metadata=header_meta)
    os.replace(tmp_weights, w_path)

    weights_sha256 = _sha256_file(w_path)
    final_meta = meta.model_copy(update={"weights_sha256": weights_sha256})

    m_path = meta_path_for(w_path)
    tmp_meta = m_path.with_name(f".{m_path.name}.tmp")
    payload = json.dumps(final_meta.model_dump(mode="json"), indent=2, ensure_ascii=False)
    tmp_meta.write_text(payload + "\n", encoding="utf-8")
    os.replace(tmp_meta, m_path)

    if write_legacy_meta_alias:
        alias_path = w_path.parent / "head_meta.json"
        if alias_path != m_path:
            tmp_alias = alias_path.with_name(f".{alias_path.name}.tmp")
            tmp_alias.write_text(payload + "\n", encoding="utf-8")
            os.replace(tmp_alias, alias_path)

    return w_path, m_path


def load_weights(
    weights_path: str | Path,
    *,
    expected_backbone_id: str | None = None,
    expected_backbone_hidden_size: int | None = None,
    expected_hidden_size: int | None = None,
    expected_adapter_config: AdapterConfig | None = None,
    expected_artifact_type: str | None = None,
    mount_head_name: str | None = None,
    verify_sha256: bool = True,
) -> tuple[dict[str, np.ndarray], HeadMeta]:
    """Load and validate `.safetensors` weights + paired metadata.

    When loading ``artifact_type == "head"`` with ``mount_head_name`` set, validates
    the saved keys first and then remaps ``heads.<saved_name>.*`` to
    ``heads.<mount_head_name>.*`` in both the returned tensor dict and ``HeadMeta``.
    """
    w_path = Path(weights_path)
    if not w_path.is_file():
        raise WeightCompatibilityError(f"Weights file not found: {w_path}")

    m_path = resolve_meta_path(w_path)
    try:
        raw_meta = json.loads(m_path.read_text(encoding="utf-8"))
        meta = HeadMeta.model_validate(raw_meta)
    except Exception as exc:
        raise WeightCompatibilityError(f"Invalid metadata in {m_path}: {exc}") from exc

    if meta.schema_version not in SUPPORTED_SCHEMA_VERSIONS:
        raise WeightCompatibilityError(
            f"Unsupported schema_version={meta.schema_version!r} in {m_path}"
        )

    if expected_artifact_type is not None and meta.artifact_type != expected_artifact_type:
        raise WeightCompatibilityError(
            f"Expected artifact_type={expected_artifact_type!r}, got {meta.artifact_type!r}"
        )

    if expected_backbone_id is not None and meta.backbone_id != expected_backbone_id:
        raise WeightCompatibilityError(
            f"backbone_id mismatch: expected {expected_backbone_id!r}, got {meta.backbone_id!r}"
        )

    if (
        expected_backbone_hidden_size is not None
        and meta.backbone_hidden_size != expected_backbone_hidden_size
    ):
        raise WeightCompatibilityError(
            f"backbone_hidden_size mismatch: expected {expected_backbone_hidden_size}, "
            f"got {meta.backbone_hidden_size}"
        )

    if expected_hidden_size is not None and meta.hidden_size != expected_hidden_size:
        raise WeightCompatibilityError(
            f"hidden_size mismatch: expected {expected_hidden_size}, got {meta.hidden_size}"
        )

    if expected_adapter_config is not None and meta.adapter_config is not None:
        for field_name in (
            "hidden_size",
            "intermediate_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "chunk_sizes",
            "encoder_layers_per_level",
        ):
            exp_val = getattr(expected_adapter_config, field_name)
            got_val = getattr(meta.adapter_config, field_name)
            if exp_val != got_val:
                raise WeightCompatibilityError(
                    f"adapter_config.{field_name} mismatch: expected {exp_val!r}, got {got_val!r}"
                )

    if verify_sha256 and meta.weights_sha256 is not None:
        actual_sha = _sha256_file(w_path)
        if actual_sha != meta.weights_sha256:
            raise WeightCompatibilityError(
                f"SHA-256 mismatch for {w_path}: expected {meta.weights_sha256[:12]}..., "
                f"got {actual_sha[:12]}..."
            )

    raw_tensors = load_file(str(w_path))
    tensors = _normalize_tensors(raw_tensors)
    validate_tensors_against_meta(tensors, meta)

    if mount_head_name is not None:
        if meta.artifact_type != "head":
            raise WeightCompatibilityError(
                f"mount_head_name is only supported for artifact_type='head', "
                f"got {meta.artifact_type!r}"
            )
        saved_name, spec = next(iter(meta.heads.items()))
        if mount_head_name != saved_name:
            old_prefix = f"heads.{saved_name}."
            new_prefix = f"heads.{mount_head_name}."
            tensors = {
                (new_prefix + k[len(old_prefix) :] if k.startswith(old_prefix) else k): v
                for k, v in tensors.items()
            }
            meta = meta.model_copy(update={"heads": {mount_head_name: spec}})

    return tensors, meta


def update_head_temperature(
    weights_path: str | Path,
    head_name: str,
    temperature: float | list[float],
    *,
    recommended_threshold: float | list[float] | None = None,
) -> HeadMeta:
    """Update `heads.<head_name>.temperature` (and optional threshold) atomically."""
    w_path = Path(weights_path)
    m_path = resolve_meta_path(w_path)
    raw_meta = json.loads(m_path.read_text(encoding="utf-8"))
    meta = HeadMeta.model_validate(raw_meta)
    if head_name not in meta.heads:
        raise WeightCompatibilityError(
            f"Head {head_name!r} not found in {m_path} (available={sorted(meta.heads)})"
        )
    old_spec = meta.heads[head_name]
    new_spec = HeadSpec(
        head_type=old_spec.head_type,
        head_hidden_dim=old_spec.head_hidden_dim,
        out_dim=old_spec.out_dim,
        temperature=temperature,
        recommended_threshold=(
            recommended_threshold
            if recommended_threshold is not None
            else old_spec.recommended_threshold
        ),
        residual_init=old_spec.residual_init,
    )
    updated_heads = dict(meta.heads)
    updated_heads[head_name] = new_spec
    updated_meta = meta.model_copy(update={"heads": updated_heads})

    tmp_meta = m_path.with_name(f".{m_path.name}.tmp")
    payload = json.dumps(updated_meta.model_dump(mode="json"), indent=2, ensure_ascii=False)
    tmp_meta.write_text(payload + "\n", encoding="utf-8")
    os.replace(tmp_meta, m_path)
    return updated_meta
