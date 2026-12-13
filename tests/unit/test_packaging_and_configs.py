"""Packaging metadata and bundled config preset integrity (#30)."""

from __future__ import annotations

import tomllib
from pathlib import Path

import yaml

from commandkev import __version__
from commandkev.config import load_serve_config, load_train_config
from commandkev.schemas import AdapterConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "configs"
BUNDLED_DIR = REPO_ROOT / "src" / "commandkev" / "resources" / "configs"
PYPROJECT = REPO_ROOT / "pyproject.toml"

LEGACY_ADAPTER_KEYS = frozenset(
    {"rope_scaling_type", "chunker_type", "pooling_type", "use_level_fusion"}
)


def _config_names(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.iterdir() if path.suffix in {".yaml", ".yml"})


def test_bundled_configs_match_root_configs() -> None:
    names = _config_names(CONFIGS_DIR)
    assert names, "repository configs/ must contain presets"
    assert names == _config_names(BUNDLED_DIR)
    for name in names:
        assert (BUNDLED_DIR / name).read_bytes() == (CONFIGS_DIR / name).read_bytes(), name


def test_package_data_includes_bundled_configs() -> None:
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    package_data = data["tool"]["setuptools"]["package-data"]
    assert package_data["commandkev.resources.configs"] == ["*.yaml", "*.yml"]


def test_all_bundled_yaml_configs_validate() -> None:
    for name in _config_names(BUNDLED_DIR):
        path = BUNDLED_DIR / name
        if name.startswith("serve_"):
            load_serve_config(path)
        else:
            load_train_config(path)


def test_serve_qwen3_uses_auto_backend_and_current_adapter_keys() -> None:
    for directory in (CONFIGS_DIR, BUNDLED_DIR):
        data = yaml.safe_load((directory / "serve_qwen3_0.6b.yaml").read_text(encoding="utf-8"))
        assert data["backend"] == "auto"
        adapter = data["adapter"]
        assert not (set(adapter) & LEGACY_ADAPTER_KEYS)
        assert set(adapter) <= set(AdapterConfig.model_fields)
        assert adapter["rope_scaling"] == "none"
        # Must match the official model's head_meta.json (see Issue #86).
        assert adapter["rope_theta"] == 1000000.0


def test_serve_qwen3_adapter_matches_the_training_preset() -> None:
    for directory in (CONFIGS_DIR, BUNDLED_DIR):
        serve = load_serve_config(directory / "serve_qwen3_0.6b.yaml")
        preset = load_train_config(directory / "preset_qwen3_0.6b.yaml")
        assert serve.adapter == preset.adapter


def test_version_matches_package_version() -> None:
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    assert data["project"]["version"] == __version__
