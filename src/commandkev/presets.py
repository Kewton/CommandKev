"""Official pretrained preset catalog and SHA-256 verified Auto-Pull loader.

Preset weights (`.safetensors` + `model.head_meta.json`) are distributed via GitHub Releases
rather than committed directly to Git. On first use (`kev serve --preset qwen3-0.6b`,
`kev pull qwen3-0.6b`, or `kev gui --model preset:...`), CommandKev checks local
`artifacts/presets/` and `~/.cache/commandkev/presets/`, downloading and verifying exact
SHA-256 checksums atomically when absent.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import __version__, tls
from .config import BackboneConfig, ServeConfig
from .schemas import AdapterConfig

DEFAULT_RELEASE_TAG = "v0.1.2"
DEFAULT_RELEASE_BASE_URL = (
    f"https://github.com/Kewton/CommandKev/releases/download/{DEFAULT_RELEASE_TAG}"
)
CACHE_DIR_ENV = "COMMANDKEV_CACHE_DIR"
RELEASE_BASE_URL_ENV = "COMMANDKEV_RELEASE_BASE_URL"


class PresetNotFoundError(ValueError):
    """Raised when a requested preset name is not in the official catalog."""


class PresetIntegrityError(ValueError):
    """Raised when a downloaded preset asset fails SHA-256 verification."""


@dataclass(frozen=True)
class PresetSpec:
    """Immutable metadata for an official pretrained CommandKev preset."""

    name: str
    full_id: str
    release_tag: str
    backbone_id: str
    backbone_hidden_size: int
    weights_asset: str
    weights_sha256: str
    meta_asset: str
    meta_sha256: str
    description: str
    max_tokens: int = 128
    truncation_strategy: str = "head_tail"
    micro_batch_size: int = 24

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "full_id": self.full_id,
            "release_tag": self.release_tag,
            "backbone_id": self.backbone_id,
            "backbone_hidden_size": self.backbone_hidden_size,
            "weights_asset": self.weights_asset,
            "weights_sha256": self.weights_sha256,
            "meta_asset": self.meta_asset,
            "meta_sha256": self.meta_sha256,
            "description": self.description,
        }


@dataclass(frozen=True)
class ResolvedPreset:
    """Resolved on-disk paths for a verified preset."""

    spec: PresetSpec
    preset_root: Path
    preset_dir: Path
    weights_path: Path
    meta_path: Path
    downloaded: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "preset": self.spec.name,
            "full_id": self.spec.full_id,
            "backbone_id": self.spec.backbone_id,
            "preset_dir": str(self.preset_dir),
            "weights_path": str(self.weights_path),
            "meta_path": str(self.meta_path),
            "weights_sha256": self.spec.weights_sha256,
            "meta_sha256": self.spec.meta_sha256,
            "downloaded": self.downloaded,
        }


PRESET_CATALOG: dict[str, PresetSpec] = {
    "qwen3-0.6b": PresetSpec(
        name="qwen3-0.6b",
        full_id="commandkev-multilang-v0.1/qwen3-0.6b",
        release_tag=DEFAULT_RELEASE_TAG,
        backbone_id="Qwen/Qwen3-0.6B-Base",
        backbone_hidden_size=1024,
        weights_asset="commandkev-multilang-v0.1-qwen3-0.6b.safetensors",
        weights_sha256="68353c1e5bd013a9a23ec0c97f4da505cc469b85bffa5b454cc95fb087490276",
        meta_asset="commandkev-multilang-v0.1-qwen3-0.6b.head_meta.json",
        meta_sha256="49c4bd11a0d06e095bce58eb57c14f3d7dbd4c6e2199363fcc3677069402e8c0",
        description=(
            "Recommended low-latency default (Qwen3-0.6B-Base, 424-session Py/TS/Rust corpus, "
            "p50 ~42ms / p95 ~111ms on Apple Silicon MLX)."
        ),
    ),
    "qwen3.5-4b": PresetSpec(
        name="qwen3.5-4b",
        full_id="commandkev-multilang-v0.1/qwen3.5-4b",
        release_tag=DEFAULT_RELEASE_TAG,
        backbone_id="Qwen/Qwen3.5-4B-Base",
        backbone_hidden_size=2560,
        weights_asset="commandkev-multilang-v0.1-qwen3.5-4b.safetensors",
        weights_sha256="4ad9837aa39c2542cc40d26976e1d5ae10a0379f0849ad04e38eed317b4e6edb",
        meta_asset="commandkev-multilang-v0.1-qwen3.5-4b.head_meta.json",
        meta_sha256="76bf2da0bf42d084f1d06d4d2d4b5e0694bcb78c05c564d2ed112cc4f28e7cf9",
        description=(
            "Higher-capacity multilingual preset (Qwen3.5-4B-Base, 424-session Py/TS/Rust corpus)."
        ),
    ),
}

_PRESET_ALIASES: dict[str, str] = {spec.full_id: key for key, spec in PRESET_CATALOG.items()}


def default_presets_cache_dir() -> Path:
    """Return the writable cache directory for downloaded CommandKev presets."""
    override = os.environ.get(CACHE_DIR_ENV, "").strip()
    if override:
        return Path(override).expanduser() / "presets"
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "commandkev" / "presets"


def list_presets() -> list[PresetSpec]:
    """Return all official presets in deterministic catalog order."""
    return list(PRESET_CATALOG.values())


def lookup_preset(name: str) -> PresetSpec:
    """Resolve a short name (`qwen3-0.6b`) or full id (`preset:commandkev-multilang-v0.1/qwen3-0.6b`)."""
    cleaned = name.strip()
    if cleaned.startswith("preset:"):
        cleaned = cleaned[len("preset:") :].strip()
    key = _PRESET_ALIASES.get(cleaned, cleaned)
    if key in PRESET_CATALOG:
        return PRESET_CATALOG[key]
    available = ", ".join(sorted(PRESET_CATALOG))
    raise PresetNotFoundError(
        f"Unknown CommandKev preset {name!r}. Available official presets: {available}"
    )


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_verified_preset_dir(preset_dir: Path, spec: PresetSpec) -> tuple[Path, Path] | None:
    weights = preset_dir / "model.safetensors"
    meta = preset_dir / "model.head_meta.json"
    if not meta.is_file():
        meta = preset_dir / "head_meta.json"
    if not weights.is_file() or not meta.is_file():
        return None
    if _file_sha256(weights) != spec.weights_sha256:
        return None
    if _file_sha256(meta) != spec.meta_sha256:
        return None
    return weights, meta


def find_verified_preset(
    name_or_spec: str | PresetSpec, search_dirs: Sequence[Path]
) -> Path | None:
    """Return the first preset directory under ``search_dirs`` that verifies by SHA-256.

    ``search_dirs`` are preset roots (the same shape ``artifacts/presets`` and
    ``~/.cache/commandkev/presets`` have); the first root holding a verified copy of
    ``<root>/<full_id>`` wins. Returns ``None`` when no candidate verifies.
    """
    spec = lookup_preset(name_or_spec) if isinstance(name_or_spec, str) else name_or_spec
    for root in search_dirs:
        candidate = Path(root).expanduser() / spec.full_id
        if _is_verified_preset_dir(candidate, spec) is not None:
            return candidate
    return None


def _download_verified(
    url: str, dest: Path, expected_sha256: str, *, timeout_s: float = 60.0
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    hasher = hashlib.sha256()
    req = urllib.request.Request(url, headers={"User-Agent": f"CommandKev-AutoPull/{__version__}"})
    try:
        with (
            tls.urlopen(req, timeout=timeout_s) as resp,
            tmp.open("wb") as out,
        ):
            for chunk in iter(lambda: resp.read(65536), b""):
                out.write(chunk)
                hasher.update(chunk)
        actual = hasher.hexdigest()
        if actual != expected_sha256:
            raise PresetIntegrityError(
                f"SHA-256 mismatch for {url}: expected {expected_sha256}, got {actual}"
            )
        os.replace(tmp, dest)
    except Exception as exc:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        if tls.is_certificate_error(exc):
            raise tls.CertificateVerifyError(tls.CERTIFICATE_HELP) from exc
        raise


def ensure_preset(
    name: str,
    *,
    cache_dir: str | Path | None = None,
    local_presets_dir: str | Path | None = "artifacts/presets",
    base_url: str | None = None,
    force: bool = False,
    timeout_s: float = 60.0,
) -> ResolvedPreset:
    """Resolve an official preset locally or Auto-Pull it with SHA-256 verification."""
    spec = lookup_preset(name)

    if not force and local_presets_dir is not None:
        local_root = Path(local_presets_dir)
        local_dir = local_root / spec.full_id
        found = _is_verified_preset_dir(local_dir, spec)
        if found is not None:
            weights, meta = found
            return ResolvedPreset(
                spec=spec,
                preset_root=local_root,
                preset_dir=local_dir,
                weights_path=weights,
                meta_path=meta,
                downloaded=False,
            )

    root = Path(cache_dir).expanduser() if cache_dir is not None else default_presets_cache_dir()
    target_dir = root / spec.full_id
    if not force:
        found = _is_verified_preset_dir(target_dir, spec)
        if found is not None:
            weights, meta = found
            return ResolvedPreset(
                spec=spec,
                preset_root=root,
                preset_dir=target_dir,
                weights_path=weights,
                meta_path=meta,
                downloaded=False,
            )

    release_base = (
        base_url or os.environ.get(RELEASE_BASE_URL_ENV, "").strip() or DEFAULT_RELEASE_BASE_URL
    ).rstrip("/")
    weights_url = f"{release_base}/{spec.weights_asset}"
    meta_url = f"{release_base}/{spec.meta_asset}"
    weights_dest = target_dir / "model.safetensors"
    meta_dest = target_dir / "model.head_meta.json"

    print(
        f"[commandkev] Pulling preset '{spec.name}' ({spec.release_tag}) -> {target_dir}",
        file=sys.stderr,
        flush=True,
    )
    _download_verified(weights_url, weights_dest, spec.weights_sha256, timeout_s=timeout_s)
    _download_verified(meta_url, meta_dest, spec.meta_sha256, timeout_s=timeout_s)

    # Also keep `head_meta.json` alias for tools/GUI expecting either filename.
    alias_meta = target_dir / "head_meta.json"
    alias_meta.write_bytes(meta_dest.read_bytes())

    return ResolvedPreset(
        spec=spec,
        preset_root=root,
        preset_dir=target_dir,
        weights_path=weights_dest,
        meta_path=meta_dest,
        downloaded=True,
    )


def build_serve_config_for_preset(
    resolved: ResolvedPreset,
    base_cfg: ServeConfig | None = None,
    *,
    backend: str | None = None,
    mode: str | None = None,
) -> ServeConfig:
    """Build a ready-to-serve `ServeConfig` from a verified `ResolvedPreset`."""
    meta = json.loads(resolved.meta_path.read_text(encoding="utf-8"))
    cfg = base_cfg if base_cfg is not None else ServeConfig()
    backbone_id = str(meta.get("backbone_id") or resolved.spec.backbone_id)
    backbone_hidden = int(meta.get("backbone_hidden_size") or resolved.spec.backbone_hidden_size)
    adapter = AdapterConfig.model_validate(meta.get("adapter_config") or {})
    backbone = BackboneConfig(
        kind="auto",
        backbone_id=backbone_id,
        hidden_size=backbone_hidden,
        max_tokens=resolved.spec.max_tokens,
        truncation_strategy=resolved.spec.truncation_strategy,
        micro_batch_size=resolved.spec.micro_batch_size,
    )
    return cfg.model_copy(
        update={
            "backend": backend or "auto",
            "mode": mode or "active",
            "weights_path": str(resolved.weights_path),
            "extra_head_paths": {},
            "backbone": backbone,
            "adapter": adapter,
        }
    )
