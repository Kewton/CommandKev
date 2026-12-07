"""Unit tests for cross-platform `.safetensors` + `<stem>.head_meta.json` I/O."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from commandkev.schemas import AdapterConfig, HeadMeta, HeadSpec
from commandkev.weights import (
    WeightCompatibilityError,
    expected_adapter_shapes,
    expected_artifact_shapes,
    expected_head_shapes,
    load_weights,
    meta_path_for,
    save_weights,
    update_head_temperature,
)


def _tiny_adapter_cfg() -> AdapterConfig:
    return AdapterConfig(
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=8,
        chunk_sizes=[4, 4],
        encoder_layers_per_level=[1, 1],
        max_position_embeddings=64,
    )


def _random_tensors_for(meta: HeadMeta, seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        key: rng.standard_normal(shape).astype(np.float32)
        for key, shape in expected_artifact_shapes(meta).items()
    }


def _bundle_meta() -> HeadMeta:
    return HeadMeta(
        artifact_type="bundle",
        backbone_id="dummy-hash-64",
        backbone_hidden_size=64,
        hidden_size=32,
        adapter_config=_tiny_adapter_cfg(),
        heads={
            "span_scorer": HeadSpec(
                head_type="span_scorer",
                head_hidden_dim=16,
                out_dim=1,
                temperature=1.25,
            ),
            "guard": HeadSpec(
                head_type="guard",
                head_hidden_dim=16,
                out_dim=2,
                temperature=[0.9, 1.3],
            ),
        },
        created_by_backend="torch",
    )


class TestWeightRoundTrip:
    def test_bundle_save_and_load_exact_round_trip(self, tmp_path: Path) -> None:
        meta = _bundle_meta()
        tensors = _random_tensors_for(meta)

        w_path, m_path = save_weights(tmp_path / "model.safetensors", tensors, meta)
        assert w_path.is_file()
        assert m_path == meta_path_for(w_path)
        assert m_path.name == "model.head_meta.json"

        loaded_tensors, loaded_meta = load_weights(
            w_path,
            expected_backbone_id="dummy-hash-64",
            expected_backbone_hidden_size=64,
            expected_hidden_size=32,
            expected_adapter_config=_tiny_adapter_cfg(),
            expected_artifact_type="bundle",
        )
        assert loaded_meta.weights_sha256 is not None
        assert set(loaded_tensors.keys()) == set(tensors.keys())
        for key, arr in tensors.items():
            np.testing.assert_array_equal(loaded_tensors[key], arr)

    def test_adapter_and_multiple_heads_coexist_in_same_directory(self, tmp_path: Path) -> None:
        adapter_meta = HeadMeta(
            artifact_type="adapter",
            backbone_id="dummy-hash-64",
            backbone_hidden_size=64,
            hidden_size=32,
            adapter_config=_tiny_adapter_cfg(),
        )
        head_a_meta = HeadMeta(
            artifact_type="head",
            backbone_id="dummy-hash-64",
            backbone_hidden_size=64,
            hidden_size=32,
            heads={
                "test_log": HeadSpec(
                    head_type="span_scorer",
                    head_hidden_dim=16,
                    out_dim=1,
                    temperature=1.1,
                )
            },
        )
        head_b_meta = HeadMeta(
            artifact_type="head",
            backbone_id="dummy-hash-64",
            backbone_hidden_size=64,
            hidden_size=32,
            heads={
                "guard": HeadSpec(
                    head_type="guard",
                    head_hidden_dim=16,
                    out_dim=2,
                    temperature=[1.0, 0.8],
                )
            },
        )

        w_adapter, m_adapter = save_weights(
            tmp_path / "adapter.safetensors",
            _random_tensors_for(adapter_meta, seed=1),
            adapter_meta,
        )
        w_head_a, m_head_a = save_weights(
            tmp_path / "test_log.safetensors",
            _random_tensors_for(head_a_meta, seed=2),
            head_a_meta,
        )
        w_head_b, m_head_b = save_weights(
            tmp_path / "guard.safetensors",
            _random_tensors_for(head_b_meta, seed=3),
            head_b_meta,
        )

        assert len({m_adapter.name, m_head_a.name, m_head_b.name}) == 3

        # Mount head_a under a different runtime alias
        remapped_tensors, remapped_meta = load_weights(
            w_head_a,
            expected_backbone_id="dummy-hash-64",
            expected_hidden_size=32,
            expected_artifact_type="head",
            mount_head_name="code_search",
        )
        assert list(remapped_meta.heads.keys()) == ["code_search"]
        assert all(k.startswith("heads.code_search.") for k in remapped_tensors)
        assert set(remapped_tensors.keys()) == set(
            expected_head_shapes("code_search", remapped_meta.heads["code_search"], 32).keys()
        )

        # Adapter and guard head still load cleanly from the same directory
        a_tensors, _ = load_weights(w_adapter, expected_artifact_type="adapter")
        assert set(a_tensors.keys()) == set(expected_adapter_shapes(_tiny_adapter_cfg(), 64).keys())
        g_tensors, _ = load_weights(w_head_b, expected_artifact_type="head")
        assert all(k.startswith("heads.guard.") for k in g_tensors)

    def test_legacy_head_meta_json_fallback(self, tmp_path: Path) -> None:
        meta = _bundle_meta()
        tensors = _random_tensors_for(meta)
        w_path, m_path = save_weights(
            tmp_path / "model.safetensors",
            tensors,
            meta,
            write_legacy_meta_alias=True,
        )
        m_path.unlink()
        assert (tmp_path / "head_meta.json").is_file()

        loaded, loaded_meta = load_weights(w_path, expected_backbone_id="dummy-hash-64")
        assert len(loaded) == len(tensors)
        assert loaded_meta.backbone_id == "dummy-hash-64"

    def test_update_head_temperature(self, tmp_path: Path) -> None:
        meta = _bundle_meta()
        tensors = _random_tensors_for(meta)
        w_path, _ = save_weights(tmp_path / "model.safetensors", tensors, meta)

        updated = update_head_temperature(w_path, "span_scorer", 0.72)
        assert updated.heads["span_scorer"].temperature == pytest.approx(0.72)

        updated_guard = update_head_temperature(w_path, "guard", [0.65, 1.45])
        assert updated_guard.heads["guard"].temperature == [0.65, 1.45]

        _, reloaded_meta = load_weights(w_path)
        assert reloaded_meta.heads["span_scorer"].temperature == pytest.approx(0.72)
        assert reloaded_meta.heads["guard"].temperature == [0.65, 1.45]


class TestCompatibilityGuards:
    def test_rejects_backbone_id_mismatch(self, tmp_path: Path) -> None:
        meta = _bundle_meta()
        w_path, _ = save_weights(tmp_path / "model.safetensors", _random_tensors_for(meta), meta)

        with pytest.raises(WeightCompatibilityError, match="backbone_id mismatch"):
            load_weights(w_path, expected_backbone_id="Qwen/Qwen3-0.6B")

    def test_rejects_hidden_size_and_adapter_mismatch(self, tmp_path: Path) -> None:
        meta = _bundle_meta()
        w_path, _ = save_weights(tmp_path / "model.safetensors", _random_tensors_for(meta), meta)

        with pytest.raises(WeightCompatibilityError, match="hidden_size mismatch"):
            load_weights(w_path, expected_hidden_size=128)

        other_adapter = _tiny_adapter_cfg().model_copy(update={"intermediate_size": 128})
        with pytest.raises(WeightCompatibilityError, match="adapter_config.intermediate_size"):
            load_weights(w_path, expected_adapter_config=other_adapter)

    def test_rejects_sha256_tampering(self, tmp_path: Path) -> None:
        meta = _bundle_meta()
        w_path, _ = save_weights(tmp_path / "model.safetensors", _random_tensors_for(meta), meta)

        data = bytearray(w_path.read_bytes())
        data[-1] ^= 0xFF
        w_path.write_bytes(bytes(data))

        with pytest.raises(WeightCompatibilityError, match="SHA-256 mismatch"):
            load_weights(w_path)

    def test_rejects_nan_and_missing_keys_on_save(self, tmp_path: Path) -> None:
        meta = _bundle_meta()
        tensors = _random_tensors_for(meta)

        nan_tensors = dict(tensors)
        bad = nan_tensors["adapter.input_proj.weight"].copy()
        bad[0, 0] = np.nan
        nan_tensors["adapter.input_proj.weight"] = bad
        with pytest.raises(WeightCompatibilityError, match="NaN or Inf"):
            save_weights(tmp_path / "nan.safetensors", nan_tensors, meta)

        missing_tensors = dict(tensors)
        missing_tensors.pop("heads.guard.fc2.bias")
        with pytest.raises(WeightCompatibilityError, match="Weight key mismatch"):
            save_weights(tmp_path / "missing.safetensors", missing_tensors, meta)

    def test_rejects_unsupported_schema_version(self, tmp_path: Path) -> None:
        meta = _bundle_meta()
        w_path, m_path = save_weights(
            tmp_path / "model.safetensors", _random_tensors_for(meta), meta
        )
        raw = json.loads(m_path.read_text(encoding="utf-8"))
        raw["schema_version"] = "99.0"
        m_path.write_text(json.dumps(raw), encoding="utf-8")

        with pytest.raises(WeightCompatibilityError, match="Unsupported schema_version"):
            load_weights(w_path)
