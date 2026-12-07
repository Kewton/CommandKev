# CommandKev

**Trainable, Local-First & Stateful System-1 Signal Engine** for autonomous coding agents (`CommandAgent`, `CommandInfer`).

CommandKev does not decode a single text token. Using a bottom-up **PHOTON Hierarchical Adapter** (`token -> mid -> top`) over a frozen backbone, it maintains long-horizon session context (Coarse State) in memory and returns calibrated probability/score arrays in a single forward pass:

- **Span Scoring (`SpanScorerHead`)**: Ranks test-log / grep spans under a strict token budget while unconditionally protecting `Traceback` / `FAILED` / pytest assertion spans.
- **Action Guard (`GuardHead`)**: Estimates calibrated `repeat_failure` and `scope_drift` probabilities before an agent loops or edits outside its target scope.
- **Cross-Platform Weight Parity (MLX ⇄ PyTorch)**: Train on NVIDIA CUDA (PyTorch) or Apple Silicon (MLX) and load the exact same `.safetensors` + `<stem>.head_meta.json` directly on the other backend with zero conversion (`atol=1e-4` verified).
- **Production Safety**: Strict Fail-Open timeout (`timeout_ms=300` -> `HeuristicBackend`), external `asyncio.Semaphore` GPU arbitration, Shadow Mode (`mode: "shadow"`), and LRU + TTL session GC.

---

## Architecture

1. **Frozen Backbone** (`src/commandkev/backends/backbone.py`): `DummyBackbone` (deterministic hash-projection for CI/tests) or lazy `HuggingFaceBackbone` (`Qwen/Qwen3-0.6B`, etc.). Backbone weights are never serialized into head artifacts.
2. **Trainable PHOTON Hierarchical Adapter** (`adapter.*`): `input_proj` → `input_norm` → multi-level `ConcatChunker`/`LinearChunker` + LLaMA-style `TransformerBlock` (real `cos`/`sin` RoPE with optional NTK scaling, GQA, SwiGLU, RMSNorm) → per-level masked mean pooling → learnable level fusion → `output_norm`.
3. **Dynamically Mountable Multi-Heads + Temperature Scaling** (`heads.<name>.*`): Attach/detach `SpanScorerHead` (`test_log`, `code_search`, ...) and `GuardHead` independently via `.safetensors` + `<stem>.head_meta.json`.

---

## Installation (`uv`)

Requires Python 3.11+.

```bash
# Apple Silicon (MLX + PyTorch CPU parity + FastAPI server + dev tools)
uv sync --extra mlx --extra torch --extra server --extra dev

# NVIDIA GPU (PyTorch CUDA + FastAPI server)
uv sync --extra torch --extra server

# Optional HuggingFace backbone support (`Qwen/Qwen3-0.6B`, etc.)
uv sync --extra torch --extra train
```

---

## Quickstart CLI (`kev`)

```bash
# 1. Extract leak-free (task_id-grouped) train/val datasets from traces + git diff
#    (omit --traces to generate deterministic synthetic traces)
uv run kev extract --synthetic 24 --out-dir /tmp/kev_data --val-ratio 0.25 --group-key task_id

# 2. Train PHOTON Adapter + SpanScorerHead + GuardHead (with Backbone Feature Cache)
uv run kev train --config configs/train_default.yaml --data-dir /tmp/kev_data --out-dir /tmp/kev_ckpt --backend auto

# 3. Calibrate Temperature Scaling on validation set (updates model.head_meta.json)
uv run kev calibrate --weights /tmp/kev_ckpt/model.safetensors --config configs/train_default.yaml --data-dir /tmp/kev_data

# 4. Evaluate Recall@Budget, Guard FPR/TPR/F1, ECE, NLL, and p50/p95 latency
uv run kev eval --weights /tmp/kev_ckpt/model.safetensors --config configs/train_default.yaml --data-dir /tmp/kev_data --budget 500

# 5. Benchmark live forward pass latency
uv run kev bench --weights /tmp/kev_ckpt/model.safetensors --config configs/train_default.yaml --num-runs 20 --num-spans 16

# 6. Serve `/v1/kev/*` standalone (or shadow mode for initial production validation)
uv run kev serve --config configs/serve_default.yaml --weights /tmp/kev_ckpt/model.safetensors --mode shadow --port 8081
```

---

## HTTP API (`/v1/kev/*`)

| Method & Path | Description |
| :--- | :--- |
| `POST /v1/kev/score_spans` | Score spans (or auto-chunk `raw_text` with `source_type="test_log"\|"grep_output"`), returning calibrated probabilities, Dual Score selection, and mandatory failure protection |
| `POST /v1/kev/guard` | Evaluate `repeat_failure` and `scope_drift` probabilities against session failure ledger & allowed scope |
| `POST /v1/kev/sessions/{session_id}/events` | Update session Coarse State and failure ledger |
| `DELETE /v1/kev/sessions/{session_id}` | Evict a session immediately (TTL auto-GC also runs on access) |
| `GET /v1/kev/health` | Return backend status, mode, loaded heads, active session count, and `backbone_id` |

---

## Cross-Platform Weight Parity & Metadata Guard

Every `.safetensors` artifact is saved atomically alongside `<stem>.head_meta.json` (with `head_meta.json` read fallback):

- Verifies `schema_version`, `backbone_id`, `backbone_hidden_size`, `hidden_size`, `adapter_config`, tensor key/shape exact match, finite values, and SHA-256 digest on load.
- Mismatched `backbone_id` or dimensions raise `WeightCompatibilityError` immediately.
- Weights trained on PyTorch load directly into MLX (and vice versa) with maximum absolute inference error `< 1e-4`.

---

## CommandInfer Integration

See [docs/commandinfer_integration.md](docs/commandinfer_integration.md) for the 3-file integration guide (FastAPI sub-router mount with shared `asyncio.Semaphore` and sidecar launch for `CommandInfer`).

---

## Development & Verification

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run pytest -v
```
