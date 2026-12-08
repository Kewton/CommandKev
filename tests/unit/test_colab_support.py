"""Unit & pipeline tests for Google Colab (T4/L4/A100) support, Feature Cache persistence, and MLX-free Linux compatibility."""

from __future__ import annotations

import builtins
import json
import logging
import sys
import types
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from commandkev.backends import backbone as backbone_mod
from commandkev.backends import torch_backend as torch_backend_mod
from commandkev.backends.backbone import (
    DummyBackbone,
    HuggingFaceBackbone,
    cuda_native_bf16_supported,
)
from commandkev.backends.torch_backend import TorchSignalBackend, TorchSignalModel
from commandkev.cli import main as cli_main
from commandkev.data import BackboneFeatureCache
from commandkev.schemas import AdapterConfig, SpanItem
from commandkev.train.trainer import select_backend_name

REPO_ROOT = Path(__file__).resolve().parents[2]


def _small_adapter_cfg() -> AdapterConfig:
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


class TestCudaNativeBf16AndT4Fallback:
    def test_cuda_native_bf16_supported_rejects_t4_even_with_emulation_true(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (7, 5))
        monkeypatch.setattr(
            torch.cuda,
            "is_bf16_supported",
            lambda including_emulation=True: bool(including_emulation),
        )
        assert cuda_native_bf16_supported(torch.device("cuda")) is False

    def test_cuda_native_bf16_supported_when_is_bf16_supported_false(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

        def _raise_cap(_dev: Any = None) -> tuple[int, int]:
            raise RuntimeError("mocked no driver capability")

        monkeypatch.setattr(torch.cuda, "get_device_capability", _raise_cap)
        monkeypatch.setattr(
            torch.cuda,
            "is_bf16_supported",
            lambda including_emulation=True: False,
        )
        assert cuda_native_bf16_supported("cuda:0") is False

    @pytest.mark.parametrize("capability", [(8, 0), (8, 9), (9, 0)])
    def test_cuda_native_bf16_supported_true_on_ampere_ada_hopper(
        self, monkeypatch: pytest.MonkeyPatch, capability: tuple[int, int]
    ) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: capability)
        monkeypatch.setattr(
            torch.cuda,
            "is_bf16_supported",
            lambda including_emulation=True: True,
        )
        assert cuda_native_bf16_supported(torch.device("cuda")) is True

    def test_cuda_native_bf16_supported_false_for_cpu_device(self) -> None:
        assert cuda_native_bf16_supported(torch.device("cpu")) is False
        assert cuda_native_bf16_supported("cpu") is False

    def test_torch_backend_t4_fallback_logs_warning_trains_saves_and_matches_mlx(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setattr(
            torch_backend_mod, "cuda_native_bf16_supported", lambda _dev=None: False
        )
        monkeypatch.setattr(TorchSignalModel, "to", lambda self, *_a, **_kw: self)

        cfg = _small_adapter_cfg()
        bb = DummyBackbone(backbone_id="dummy-hash-64", hidden_size=64)

        with caplog.at_level(logging.WARNING, logger="commandkev.backends.torch_backend"):
            be = TorchSignalBackend(cfg, backbone=bb, device="cuda", use_amp=True, seed=13)

        assert be.use_amp is False
        assert be.amp_dtype is None
        assert isinstance(be._amp_ctx(), nullcontext)
        assert any("bfloat16" in rec.message and "float32" in rec.message for rec in caplog.records)

        # Execute real train step + float32 safetensors export on CPU tensors
        be.device = torch.device("cpu")
        i_h, i_v = bb.encode_batch(
            ["Fix ZeroDivisionError in src/calc.py"],
            alignment=cfg.chunk_alignment,
            max_position_embeddings=cfg.max_position_embeddings,
        )
        s_h, s_v = bb.encode_batch(
            [
                "Traceback File src/calc.py ZeroDivisionError",
                "tests/test_ok.py PASSED",
            ],
            alignment=cfg.chunk_alignment,
            max_position_embeddings=cfg.max_position_embeddings,
        )
        metrics = be.train_step_spans(
            [
                {
                    "intent_hidden": i_h,
                    "intent_valid": i_v,
                    "spans_hidden": s_h,
                    "spans_valid": s_v,
                    "session_hidden": None,
                    "session_valid": None,
                    "labels": np.array([1.0, 0.0], dtype=np.float32),
                }
            ],
            learning_rate=3e-3,
        )
        assert np.isfinite(metrics.total_loss)

        w_path, m_path = be.save_weights(tmp_path / "t4_fallback.safetensors")
        assert w_path.is_file() and m_path.is_file()

        # Verify zero-conversion MLX weight parity when running on Apple Silicon
        if select_backend_name("auto") == "mlx":
            from commandkev.backends.mlx_backend import MlxSignalBackend

            mlx_be = MlxSignalBackend(cfg, backbone=bb, head_specs={})
            mlx_be.load_weights(w_path)
            spans = [
                SpanItem(span_id="s1", text="Traceback File src/calc.py ZeroDivisionError"),
                SpanItem(span_id="s2", text="tests/test_ok.py PASSED"),
            ]
            pt_out = be.score_spans(intent="Fix ZeroDivisionError in src/calc.py", spans=spans)
            mx_out = mlx_be.score_spans(intent="Fix ZeroDivisionError in src/calc.py", spans=spans)
            np.testing.assert_allclose(mx_out.raw_logits, pt_out.raw_logits, atol=1e-4)
            np.testing.assert_allclose(mx_out.calibrated_probs, pt_out.calibrated_probs, atol=1e-4)

    def test_torch_backend_ampere_enables_bf16_amp(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(torch_backend_mod, "cuda_native_bf16_supported", lambda _dev=None: True)
        monkeypatch.setattr(TorchSignalModel, "to", lambda self, *_a, **_kw: self)

        be = TorchSignalBackend(
            _small_adapter_cfg(),
            backbone=DummyBackbone(backbone_id="dummy-hash-64", hidden_size=64),
            device="cuda",
            use_amp=True,
        )
        assert be.use_amp is True
        assert be.amp_dtype is torch.bfloat16

    @pytest.mark.parametrize(
        ("native_bf16", "legacy_dtype_kwarg", "expected_dtype"),
        [
            (False, False, torch.float16),
            (False, True, torch.float16),
            (True, False, torch.bfloat16),
        ],
    )
    def test_huggingface_backbone_dtype_selection_and_legacy_fallback(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        native_bf16: bool,
        legacy_dtype_kwarg: bool,
        expected_dtype: torch.dtype,
    ) -> None:
        captured_calls: list[dict[str, Any]] = []

        class _FakeTokenizer:
            pad_token = "<pad>"
            eos_token = "<eos>"
            pad_token_id = 0
            eos_token_id = 1

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                del add_special_tokens
                return [1, 2] if text.strip() else []

        class _FakeModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(4))
                self.config = types.SimpleNamespace(hidden_size=16)

            def to(self, *_args: Any, **_kwargs: Any) -> _FakeModel:
                return self

        class _FakeAutoTokenizer:
            @classmethod
            def from_pretrained(cls, _source: str, **_kwargs: Any) -> _FakeTokenizer:
                return _FakeTokenizer()

        class _FakeAutoModel:
            @classmethod
            def from_pretrained(cls, _source: str, **kwargs: Any) -> _FakeModel:
                captured_calls.append(dict(kwargs))
                if legacy_dtype_kwarg and "dtype" in kwargs:
                    raise TypeError("from_pretrained() got an unexpected keyword argument 'dtype'")
                return _FakeModel()

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoTokenizer = _FakeAutoTokenizer  # type: ignore[attr-defined]
        fake_transformers.AutoModel = _FakeAutoModel  # type: ignore[attr-defined]

        monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
        monkeypatch.setattr(
            backbone_mod, "cuda_native_bf16_supported", lambda _dev=None: native_bf16
        )

        with caplog.at_level(logging.WARNING, logger="commandkev.backends.backbone"):
            bb = HuggingFaceBackbone("Qwen/Qwen3-0.6B-Base", device="cuda")

        assert bb.hidden_size == 16
        assert bb._dtype is expected_dtype
        if legacy_dtype_kwarg:
            assert len(captured_calls) == 2
            assert captured_calls[0]["dtype"] is expected_dtype
            assert captured_calls[1]["torch_dtype"] is expected_dtype
        else:
            assert len(captured_calls) == 1
            assert captured_calls[0]["dtype"] is expected_dtype

        if not native_bf16:
            assert any("float16" in rec.message for rec in caplog.records)
        else:
            assert not any("float16" in rec.message for rec in caplog.records)


class TestAtomicFeatureCacheAndCliPersistence:
    def test_atomic_save_preserves_existing_file_on_write_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bb = DummyBackbone(backbone_id="dummy-hash-64", hidden_size=64)
        cache_no_ext = tmp_path / "drive_sim" / "features_v0.1"
        cache = BackboneFeatureCache(bb, disk_cache_path=cache_no_ext)
        cache.get_sequence("Traceback ZeroDivisionError")

        saved_path = cache.save_to_disk()
        assert saved_path == tmp_path / "drive_sim" / "features_v0.1.npz"
        assert saved_path.is_file()
        assert not list(saved_path.parent.glob("*.tmp"))
        original_bytes = saved_path.read_bytes()

        # Simulate a disconnect/I/O error mid-write: original .npz must stay intact and .tmp cleaned up
        def _failing_savez(*_args: Any, **_kwargs: Any) -> None:
            raise OSError("Simulated Google Drive FUSE disconnect")

        monkeypatch.setattr(np, "savez", _failing_savez)
        with pytest.raises(OSError, match="Simulated Google Drive FUSE disconnect"):
            cache.save_to_disk()

        assert saved_path.read_bytes() == original_bytes
        assert not list(saved_path.parent.glob("*.tmp"))

    def test_cli_pipeline_persists_and_reuses_feature_cache(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        drive_root = tmp_path / "drive" / "MyDrive" / "commandkev"
        data_dir = drive_root / "data"
        run1_dir = drive_root / "runs" / "run1"
        run2_dir = drive_root / "runs" / "run2"
        cache_file = drive_root / "cache" / "features.npz"
        cfg_path = str(REPO_ROOT / "configs" / "train_default.yaml")

        assert (
            cli_main(
                [
                    "extract",
                    "--synthetic",
                    "12",
                    "--out-dir",
                    str(data_dir),
                    "--val-ratio",
                    "0.25",
                    "--group-key",
                    "task_id",
                ]
            )
            == 0
        )
        capsys.readouterr()

        # First train: populates and atomically persists .npz Feature Cache
        assert (
            cli_main(
                [
                    "train",
                    "--config",
                    cfg_path,
                    "--data-dir",
                    str(data_dir),
                    "--out-dir",
                    str(run1_dir),
                    "--feature-cache",
                    str(cache_file),
                    "--backend",
                    "torch",
                    "--epochs",
                    "3",
                ]
            )
            == 0
        )
        tr1 = json.loads(capsys.readouterr().out)
        assert tr1["feature_cache_path"] == str(cache_file)
        assert cache_file.is_file()
        assert tr1["cache_misses"] > 0
        assert (run1_dir / "model.safetensors").is_file()
        assert (run1_dir / "model.head_meta.json").is_file()
        assert (run1_dir / "best.safetensors").is_file()
        assert (run1_dir / "train_log.jsonl").is_file()

        # Second train (disconnect recovery): reuses persisted .npz with 0 backbone misses!
        assert (
            cli_main(
                [
                    "train",
                    "--config",
                    cfg_path,
                    "--data-dir",
                    str(data_dir),
                    "--out-dir",
                    str(run2_dir),
                    "--feature-cache",
                    str(cache_file),
                    "--backend",
                    "torch",
                    "--epochs",
                    "2",
                ]
            )
            == 0
        )
        tr2 = json.loads(capsys.readouterr().out)
        assert tr2["cache_misses"] == 0
        assert tr2["cache_hit_rate"] == pytest.approx(1.0)

        # Calibrate & eval also accept and reuse --feature-cache
        assert (
            cli_main(
                [
                    "calibrate",
                    "--weights",
                    tr1["weights_path"],
                    "--config",
                    cfg_path,
                    "--data-dir",
                    str(data_dir),
                    "--feature-cache",
                    str(cache_file),
                    "--backend",
                    "torch",
                ]
            )
            == 0
        )
        cal_out = json.loads(capsys.readouterr().out)
        assert cal_out["command"] == "calibrate"

        assert (
            cli_main(
                [
                    "eval",
                    "--weights",
                    tr1["weights_path"],
                    "--config",
                    cfg_path,
                    "--data-dir",
                    str(data_dir),
                    "--feature-cache",
                    str(cache_file),
                    "--budget",
                    "500",
                    "--backend",
                    "torch",
                ]
            )
            == 0
        )
        ev_out = json.loads(capsys.readouterr().out)
        assert ev_out["command"] == "eval"


class TestLinuxMlxFreeCompatibility:
    def test_select_backend_auto_falls_back_to_torch_without_mlx(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real_import = builtins.__import__

        def _block_mlx(
            name: str,
            globals_: Any = None,
            locals_: Any = None,
            fromlist: tuple[str, ...] = (),
            level: int = 0,
        ) -> Any:
            if name == "mlx" or name.startswith("mlx."):
                raise ImportError("No module named 'mlx'")
            return real_import(name, globals_, locals_, fromlist, level)

        monkeypatch.delitem(sys.modules, "mlx", raising=False)
        monkeypatch.delitem(sys.modules, "mlx.core", raising=False)
        monkeypatch.setattr(builtins, "__import__", _block_mlx)

        assert select_backend_name("auto") == "torch"
        assert backbone_mod._mlx_lm_available() is False
