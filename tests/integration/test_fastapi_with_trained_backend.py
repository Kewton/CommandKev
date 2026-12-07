"""Integration tests mounting trained MLX / PyTorch backends behind FastAPI `/v1/kev/*`."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest

from commandkev.backends.backbone import build_backbone
from commandkev.config import (
    BackboneConfig,
    EarlyStoppingConfig,
    ServeConfig,
    TrainConfig,
    TrainingHyperparams,
)
from commandkev.core.engine import CommandKevEngine
from commandkev.data import extract_from_traces, generate_synthetic_traces, split_by_group
from commandkev.schemas import AdapterConfig, HeadSpec
from commandkev.server import create_app
from commandkev.train import select_backend_name, train_model

pytestmark = pytest.mark.integration


def _available_backends() -> list[str]:
    backends = ["torch"]
    if select_backend_name("auto") == "mlx":
        backends.append("mlx")
    return backends


@pytest.mark.parametrize("backend_name", _available_backends())
async def test_trained_backend_served_over_fastapi_with_dynamic_heads(
    tmp_path: Path,
    backend_name: str,
) -> None:
    adapter_cfg = AdapterConfig(
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=8,
        chunk_sizes=[4, 4],
        encoder_layers_per_level=[1, 1],
        max_position_embeddings=128,
    )
    bb_cfg = BackboneConfig(kind="dummy", backbone_id="dummy-hash-64", hidden_size=64)
    train_cfg = TrainConfig(
        backbone=bb_cfg,
        adapter=adapter_cfg,
        heads={
            "span_scorer": HeadSpec(
                head_type="span_scorer", head_hidden_dim=24, out_dim=1, temperature=1.0
            ),
            "guard": HeadSpec(
                head_type="guard", head_hidden_dim=24, out_dim=2, temperature=[1.0, 1.0]
            ),
        },
        training=TrainingHyperparams(
            backend=backend_name,  # type: ignore[arg-type]
            epochs=3,
            micro_batch_size=8,
            early_stopping=EarlyStoppingConfig(enabled=False),
        ),
    )

    traces = generate_synthetic_traces(num_tasks=10, seed=9)
    sp_all, g_all = extract_from_traces(traces)
    sp_tr, sp_val = split_by_group(sp_all, val_ratio=0.2, seed=9)
    g_tr, g_val = split_by_group(g_all, val_ratio=0.2, seed=9)

    res = train_model(
        train_cfg,
        span_train=sp_tr,
        span_val=sp_val,
        guard_train=g_tr,
        guard_val=g_val,
        output_dir=tmp_path / f"ckpt_{backend_name}",
        backend_name=backend_name,
    )

    # Export span_scorer head separately and dynamically mount under alias `test_log`
    backbone = build_backbone(bb_cfg)
    if backend_name == "mlx":
        from commandkev.backends.mlx_backend import MlxSignalBackend

        backend = MlxSignalBackend(adapter_cfg, backbone=backbone, head_specs={})
    else:
        from commandkev.backends.torch_backend import TorchSignalBackend

        backend = TorchSignalBackend(adapter_cfg, backbone=backbone, head_specs={}, device="cpu")

    backend.load_weights(res.weights_path)
    head_file, _ = backend.save_weights(
        tmp_path / f"test_log_{backend_name}.safetensors",
        artifact_type="head",
        head_name="span_scorer",
    )
    backend.load_weights(head_file, mount_head_name="test_log")

    serve_cfg = ServeConfig(
        backend=backend_name,  # type: ignore[arg-type]
        mode="active",
        timeout_ms=500,
        backbone=bb_cfg,
        adapter=adapter_cfg,
    )
    engine = CommandKevEngine(serve_cfg, backend=backend, gpu_semaphore=asyncio.Semaphore(1))
    app = create_app(serve_cfg, engine=engine)

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            health = await client.get("/v1/kev/health")
            assert health.status_code == 200
            hb = health.json()
            assert hb["backend"] == backend_name
            assert set(hb["loaded_heads"]) == {"guard", "span_scorer", "test_log"}

            ev = await client.post(
                "/v1/kev/sessions/live-1/events",
                json={
                    "event_type": "intent",
                    "text": "Fix ZeroDivisionError in src/calc.py",
                },
            )
            assert ev.status_code == 200
            assert ev.json()["backend_used"] == backend_name

            sp = await client.post(
                "/v1/kev/score_spans",
                json={
                    "session_id": "live-1",
                    "intent": "Fix ZeroDivisionError in src/calc.py",
                    "head_names": ["span_scorer", "test_log"],
                    "update_session": True,
                    "spans": [
                        {
                            "span_id": "err",
                            "text": "Traceback File src/calc.py ZeroDivisionError FAILED",
                        },
                        {
                            "span_id": "ok",
                            "text": "tests/test_banner.py::test_header PASSED",
                        },
                    ],
                },
            )
            assert sp.status_code == 200
            sb = sp.json()
            assert sb["backend_used"] == backend_name
            assert sb["fallback_used"] is False
            assert set(sb["spans"][0]["head_scores"].keys()) == {"span_scorer", "test_log"}
            assert "err" in sb["selected_span_ids"]

            gd = await client.post(
                "/v1/kev/guard",
                json={
                    "session_id": "live-1",
                    "proposed_action": "pytest tests/test_calc.py",
                    "target_files": ["src/calc.py"],
                    "allowed_scope": ["src/calc.py"],
                },
            )
            assert gd.status_code == 200
            gb = gd.json()
            assert gb["backend_used"] == backend_name
            assert 0.0 <= gb["signal"]["repeat_failure_prob"] <= 1.0
            assert 0.0 <= gb["signal"]["scope_drift_prob"] <= 1.0
    finally:
        engine.close()
