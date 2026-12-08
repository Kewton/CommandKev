"""Cross-platform numerical parity tests between MLX and PyTorch backends (atol=1e-4)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from commandkev.backends.backbone import DummyBackbone, compute_level_valid_steps, pad_hidden_batch
from commandkev.backends.torch_backend import TorchSignalBackend, precompute_rope_torch
from commandkev.schemas import AdapterConfig, HeadSpec, SpanItem
from commandkev.weights import WeightCompatibilityError

pytest.importorskip("mlx.core", reason="MLX is only available on Apple Silicon")

from commandkev.backends.mlx_backend import MlxSignalBackend, precompute_rope_mlx  # noqa: E402

pytestmark = pytest.mark.parity

PARITY_ATOL = 1e-4


def _parity_adapter_cfg(
    *, rope_scaling: str = "none", rope_scale_factor: float = 1.0
) -> AdapterConfig:
    return AdapterConfig(
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,  # exercises GQA expansion parity too!
        head_dim=8,
        chunk_sizes=[4, 4],
        encoder_layers_per_level=[1, 1],
        max_position_embeddings=64,
        rope_scaling=rope_scaling,  # type: ignore[arg-type]
        rope_scale_factor=rope_scale_factor,
    )


def _parity_heads() -> dict[str, HeadSpec]:
    return {
        "span_scorer": HeadSpec(
            head_type="span_scorer",
            head_hidden_dim=24,
            out_dim=1,
            temperature=1.35,
        ),
        "guard": HeadSpec(
            head_type="guard",
            head_hidden_dim=24,
            out_dim=2,
            temperature=[0.75, 1.45],
        ),
    }


def _make_span_micro_batch(backbone: DummyBackbone, cfg: AdapterConfig) -> dict[str, np.ndarray]:
    i_h, i_v = backbone.encode_batch(
        ["fix ZeroDivisionError in src/calc.py divide function"],
        alignment=cfg.chunk_alignment,
        max_position_embeddings=cfg.max_position_embeddings,
    )
    s_h, s_v = backbone.encode_batch(
        [
            "Traceback (most recent call last): File src/calc.py line 12 ZeroDivisionError",
            "tests/test_utils.py::test_format PASSED in 0.01s",
            "src/calc.py:12: return a / b",
        ],
        alignment=cfg.chunk_alignment,
        max_position_embeddings=cfg.max_position_embeddings,
    )
    c_h, c_v = backbone.encode_batch(
        ["previous turn inspected src/calc.py and ran pytest"],
        alignment=cfg.chunk_alignment,
        max_position_embeddings=cfg.max_position_embeddings,
    )
    return {
        "intent_hidden": i_h,
        "intent_valid": i_v,
        "spans_hidden": s_h,
        "spans_valid": s_v,
        "session_hidden": c_h,
        "session_valid": c_v,
        "labels": np.array([1.0, 0.0, 1.0], dtype=np.float32),
    }


def _make_guard_micro_batch(backbone: DummyBackbone, cfg: AdapterConfig) -> dict[str, np.ndarray]:
    a_h, a_v = backbone.encode_batch(
        ["pytest tests/test_calc.py", "edit docs/readme.md"],
        alignment=cfg.chunk_alignment,
        max_position_embeddings=cfg.max_position_embeddings,
    )
    f_h, f_v = backbone.encode_batch(
        ["pytest tests/test_calc.py failed ZeroDivisionError", ""],
        alignment=cfg.chunk_alignment,
        max_position_embeddings=cfg.max_position_embeddings,
    )
    return {
        "action_hidden": a_h,
        "action_valid": a_v,
        "failed_hidden": f_h,
        "failed_valid": f_v,
        "session_hidden": None,
        "session_valid": None,
        "targets": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    }


class TestLowLevelParity:
    @pytest.mark.parametrize(
        ("scaling", "factor"),
        [("none", 1.0), ("ntk", 1.0), ("ntk", 4.0)],
    )
    def test_rope_tables_match(self, scaling: str, factor: float) -> None:
        cos_mx, sin_mx = precompute_rope_mlx(
            dim=16, max_len=64, theta=1_000_000.0, scaling=scaling, scale_factor=factor
        )
        cos_pt, sin_pt = precompute_rope_torch(
            dim=16, max_len=64, theta=1_000_000.0, scaling=scaling, scale_factor=factor
        )
        np.testing.assert_allclose(np.asarray(cos_mx), cos_pt.numpy(), atol=1e-6)
        np.testing.assert_allclose(np.asarray(sin_mx), sin_pt.numpy(), atol=1e-6)

    def test_length_normalization_edge_cases(self) -> None:
        seqs = [
            np.zeros((0, 8), dtype=np.float32),  # empty
            np.ones((5, 8), dtype=np.float32),  # partial chunk
            np.ones((80, 8), dtype=np.float32) * 2.0,  # exceeds max_position_embeddings=64
        ]
        batch, valid = pad_hidden_batch(
            seqs, hidden_size=8, alignment=16, max_position_embeddings=64, tail_priority=True
        )
        assert batch.shape == (3, 64, 8)
        assert valid.tolist() == [0, 5, 64]
        steps = compute_level_valid_steps(valid, [4, 4])
        assert steps[0].tolist() == [0, 5, 64]
        assert steps[1].tolist() == [0, 2, 16]
        assert steps[2].tolist() == [0, 1, 4]


class TestCrossBackendWeightParity:
    def test_torch_trained_weights_loaded_directly_in_mlx(self, tmp_path: Path) -> None:
        cfg = _parity_adapter_cfg(rope_scaling="ntk", rope_scale_factor=2.0)
        backbone = DummyBackbone(backbone_id="dummy-hash-64", hidden_size=64)
        heads = _parity_heads()

        torch_be = TorchSignalBackend(
            cfg, backbone=backbone, head_specs=heads, device="cpu", seed=11
        )
        span_mb = _make_span_micro_batch(backbone, cfg)
        guard_mb = _make_guard_micro_batch(backbone, cfg)

        for _ in range(3):
            torch_be.train_step_spans([span_mb], learning_rate=5e-3, recursive_loss_weight=0.1)
            torch_be.train_step_guard([guard_mb], learning_rate=5e-3, recursive_loss_weight=0.1)

        w_path, _ = torch_be.save_weights(tmp_path / "from_torch.safetensors")

        mlx_be = MlxSignalBackend(cfg, backbone=backbone, head_specs=heads, seed=99)
        mlx_be.load_weights(w_path)

        # Edge cases: empty string, short string, long string exceeding max_position_embeddings
        texts = [
            "",
            "short token",
            " ".join(f"tok_{i}" for i in range(100)),
            "Traceback ZeroDivisionError in src/calc.py",
        ]
        pt_enc = torch_be.encode_texts(texts)
        mx_enc = mlx_be.encode_texts(texts)
        np.testing.assert_allclose(mx_enc.repr_vecs, pt_enc.repr_vecs, atol=PARITY_ATOL)
        np.testing.assert_allclose(mx_enc.coarse_vecs, pt_enc.coarse_vecs, atol=PARITY_ATOL)
        # Empty row must stay exactly zero (no NaN)
        np.testing.assert_array_equal(
            mx_enc.repr_vecs[0], np.zeros((cfg.hidden_size,), dtype=np.float32)
        )
        np.testing.assert_array_equal(
            pt_enc.repr_vecs[0], np.zeros((cfg.hidden_size,), dtype=np.float32)
        )

        session_vec = pt_enc.coarse_vecs[3]
        spans = [
            SpanItem(span_id="s1", text="Traceback ZeroDivisionError src/calc.py"),
            SpanItem(span_id="s2", text="tests/test_misc.py PASSED"),
            SpanItem(span_id="s3", text=""),
        ]
        pt_span = torch_be.score_spans(
            intent="fix ZeroDivisionError in src/calc.py",
            spans=spans,
            session_state=session_vec,
        )
        mx_span = mlx_be.score_spans(
            intent="fix ZeroDivisionError in src/calc.py",
            spans=spans,
            session_state=session_vec,
        )
        np.testing.assert_allclose(mx_span.raw_logits, pt_span.raw_logits, atol=PARITY_ATOL)
        np.testing.assert_allclose(
            mx_span.calibrated_probs, pt_span.calibrated_probs, atol=PARITY_ATOL
        )

        pt_guard = torch_be.score_guard(
            proposed_action="pytest tests/test_calc.py",
            failed_history="pytest tests/test_calc.py failed ZeroDivisionError",
            session_state=session_vec,
            target_files=["src/calc.py"],
            allowed_scope=["src/calc.py"],
        )
        mx_guard = mlx_be.score_guard(
            proposed_action="pytest tests/test_calc.py",
            failed_history="pytest tests/test_calc.py failed ZeroDivisionError",
            session_state=session_vec,
            target_files=["src/calc.py"],
            allowed_scope=["src/calc.py"],
        )
        assert abs(mx_guard.repeat_failure_logit - pt_guard.repeat_failure_logit) < PARITY_ATOL
        assert abs(mx_guard.scope_drift_logit - pt_guard.scope_drift_logit) < PARITY_ATOL
        assert abs(mx_guard.repeat_failure_prob - pt_guard.repeat_failure_prob) < PARITY_ATOL
        assert abs(mx_guard.scope_drift_prob - pt_guard.scope_drift_prob) < PARITY_ATOL

    def test_mlx_trained_weights_loaded_directly_in_torch(self, tmp_path: Path) -> None:
        cfg = _parity_adapter_cfg()
        backbone = DummyBackbone(backbone_id="dummy-hash-64", hidden_size=64)
        heads = _parity_heads()

        mlx_be = MlxSignalBackend(cfg, backbone=backbone, head_specs=heads, seed=21)
        span_mb = _make_span_micro_batch(backbone, cfg)
        guard_mb = _make_guard_micro_batch(backbone, cfg)

        for _ in range(3):
            mlx_be.train_step_spans(
                [span_mb, span_mb], learning_rate=5e-3, recursive_loss_weight=0.05
            )
            mlx_be.train_step_guard([guard_mb], learning_rate=5e-3, recursive_loss_weight=0.05)

        w_path, _ = mlx_be.save_weights(tmp_path / "from_mlx.safetensors")

        torch_be = TorchSignalBackend(
            cfg, backbone=backbone, head_specs=heads, device="cpu", seed=77
        )
        torch_be.load_weights(w_path)

        spans = [
            SpanItem(span_id="a", text="FAILED src/calc.py division by zero"),
            SpanItem(span_id="b", text="unrelated logging message"),
        ]
        mx_span = mlx_be.score_spans(intent="fix division by zero", spans=spans)
        pt_span = torch_be.score_spans(intent="fix division by zero", spans=spans)
        np.testing.assert_allclose(pt_span.raw_logits, mx_span.raw_logits, atol=PARITY_ATOL)
        np.testing.assert_allclose(
            pt_span.calibrated_probs, mx_span.calibrated_probs, atol=PARITY_ATOL
        )

        mx_guard = mlx_be.score_guard(
            proposed_action="edit docs/readme.md",
            failed_history="pytest failed",
        )
        pt_guard = torch_be.score_guard(
            proposed_action="edit docs/readme.md",
            failed_history="pytest failed",
        )
        assert abs(pt_guard.repeat_failure_prob - mx_guard.repeat_failure_prob) < PARITY_ATOL
        assert abs(pt_guard.scope_drift_prob - mx_guard.scope_drift_prob) < PARITY_ATOL

    def test_dynamic_head_mount_and_multi_head_parity(self, tmp_path: Path) -> None:
        cfg = _parity_adapter_cfg()
        backbone = DummyBackbone(backbone_id="dummy-hash-64", hidden_size=64)

        torch_be = TorchSignalBackend(
            cfg, backbone=backbone, head_specs=_parity_heads(), device="cpu"
        )
        w_adapter, _ = torch_be.save_weights(
            tmp_path / "adapter.safetensors", artifact_type="adapter"
        )
        w_head, _ = torch_be.save_weights(
            tmp_path / "span_head.safetensors", artifact_type="head", head_name="span_scorer"
        )

        # Mount the same head file under a second alias on both MLX and PyTorch
        mlx_be = MlxSignalBackend(cfg, backbone=backbone, head_specs={})
        mlx_be.load_weights(w_adapter)
        mlx_be.load_weights(w_head, mount_head_name="test_log")
        mlx_be.load_weights(w_head, mount_head_name="code_search")

        torch_be2 = TorchSignalBackend(cfg, backbone=backbone, head_specs={}, device="cpu")
        torch_be2.load_weights(w_adapter)
        torch_be2.load_weights(w_head, mount_head_name="test_log")
        torch_be2.load_weights(w_head, mount_head_name="code_search")

        spans = [SpanItem(span_id="s1", text="src/calc.py:12: return a / b")]
        mx_out = mlx_be.score_spans(
            intent="check calc", spans=spans, head_names=["test_log", "code_search"]
        )
        pt_out = torch_be2.score_spans(
            intent="check calc", spans=spans, head_names=["test_log", "code_search"]
        )
        assert set(mx_out.head_probs.keys()) == {"test_log", "code_search"}
        np.testing.assert_allclose(
            mx_out.calibrated_probs, pt_out.calibrated_probs, atol=PARITY_ATOL
        )

    def test_backbone_id_mismatch_raises_explicit_error_on_both_backends(
        self, tmp_path: Path
    ) -> None:
        cfg = _parity_adapter_cfg()
        backbone_a = DummyBackbone(backbone_id="backbone-a", hidden_size=64)
        backbone_b = DummyBackbone(backbone_id="backbone-b", hidden_size=64)

        torch_a = TorchSignalBackend(
            cfg, backbone=backbone_a, head_specs=_parity_heads(), device="cpu"
        )
        w_path, _ = torch_a.save_weights(tmp_path / "a.safetensors")

        mlx_b = MlxSignalBackend(cfg, backbone=backbone_b, head_specs=_parity_heads())
        torch_b = TorchSignalBackend(
            cfg, backbone=backbone_b, head_specs=_parity_heads(), device="cpu"
        )

        with pytest.raises(WeightCompatibilityError, match="backbone_id mismatch"):
            mlx_b.load_weights(w_path)
        with pytest.raises(WeightCompatibilityError, match="backbone_id mismatch"):
            torch_b.load_weights(w_path)
