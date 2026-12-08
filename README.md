# CommandKev

**Trainable, Local-First & Stateful System-1 Signal Engine** for autonomous coding agents (`CommandAgent`, `CommandInfer`).

CommandKev does not decode a single text token. Using a bottom-up **PHOTON-inspired Hierarchical Adapter** (see [Background & Lineage](#background--lineage)) (`token -> mid -> top`) over a frozen backbone, it maintains long-horizon session context (Coarse State) in memory and returns calibrated probability/score arrays in a single forward pass:

- **Span Scoring (`SpanScorerHead`)**: Ranks test-log / grep spans under a strict token budget while unconditionally protecting `Traceback` / `FAILED` / pytest assertion spans.
- **Action Guard (`GuardHead`)**: Estimates calibrated `repeat_failure` and `scope_drift` probabilities before an agent loops or edits outside its target scope.
- **Cross-Platform Weight Parity (MLX ⇄ PyTorch)**: Train on NVIDIA CUDA (PyTorch) or Apple Silicon (MLX) and load the exact same `.safetensors` + `<stem>.head_meta.json` directly on the other backend with zero conversion (`atol=1e-4` verified).
- **Production Safety**: Strict Fail-Open timeout (`timeout_ms=300` -> `HeuristicBackend`), external `asyncio.Semaphore` GPU arbitration, Shadow Mode (`mode: "shadow"`), and LRU + TTL session GC.

---

## Architecture

1. **Frozen Backbone** (`src/commandkev/backends/backbone.py`):
   - `MlxNativeBackbone` (Apple Silicon zero-copy `mlx-lm` hidden state extraction skipping Vision Tower, Head-Tail truncation, dynamic batching).
   - `HuggingFaceBackbone` (NVIDIA CUDA / Linux / CPU PyTorch Transformers) and `DummyBackbone` (deterministic hash-projection for CI/tests).
   - One-line switchable presets: `configs/preset_qwen3_0.6b.yaml`, `configs/preset_qwen3.5_0.8b.yaml`, `configs/preset_qwen3.5_4b.yaml`.
   - Backbone weights are never serialized into head artifacts.
2. **Trainable PHOTON-inspired Low-Rank Bottleneck Adapter** (`adapter.*`): `RMSNorm(D_in)` (optional L2 norm) → training-only `FeatureDropout` → Low-Rank `input_proj` (`D_in -> 64`) → `input_norm` → multi-level `ConcatChunker`/`LinearChunker` + LLaMA-style `TransformerBlock` (real `cos`/`sin` RoPE with optional NTK scaling, GQA, SwiGLU, RMSNorm) → per-level masked mean pooling → learnable level fusion → `output_norm`.
3. **Dynamically Mountable Multi-Heads + Regularized Calibration** (`heads.<name>.*`): Attach/detach `SpanScorerHead` and `GuardHead` independently with learnable cosine-similarity Residual Prior (`residual_alpha`), L2-regularized Temperature Scaling ($T \in [0.5, 3.0]$), and joint-FPR-bounded `recommended_threshold` saved in `<stem>.head_meta.json`.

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
#    (supports --exclude-tasks-file / --exclude-task-ids to guard against benchmark contamination;
#     omit --traces to generate deterministic synthetic traces)
uv run kev extract --synthetic 24 --out-dir /tmp/kev_data --val-ratio 0.25 --group-key task_id

# 2. Train PHOTON-inspired Adapter + SpanScorerHead + GuardHead (with Backbone Feature Cache)
#    (use configs/preset_qwen3_0.6b.yaml, preset_qwen3.5_0.8b.yaml, or preset_qwen3.5_4b.yaml for real models)
uv run kev train --config configs/train_default.yaml --data-dir /tmp/kev_data --out-dir /tmp/kev_ckpt --backend auto

# 3. Calibrate Temperature Scaling on validation set (updates model.head_meta.json)
uv run kev calibrate --weights /tmp/kev_ckpt/model.safetensors --config configs/train_default.yaml --data-dir /tmp/kev_data

# 4. Evaluate Recall@Budget, Guard FPR/TPR/F1, ECE, NLL, and p50/p95 latency
uv run kev eval --weights /tmp/kev_ckpt/model.safetensors --config configs/train_default.yaml --data-dir /tmp/kev_data --budget 500

# 5. Benchmark live forward pass latency
uv run kev bench --weights /tmp/kev_ckpt/model.safetensors --config configs/train_default.yaml --num-runs 20 --num-spans 16

# 6. Serve `/v1/kev/*` standalone (or shadow mode for initial production validation)
#    (or use `uv run kev gui` for the browser GUI + API; see "Local GUI" below)
uv run kev serve --config configs/serve_default.yaml --weights /tmp/kev_ckpt/model.safetensors --mode shadow --port 8081

# 7. Build and audit a multi-language corpus (Source A MIT/Apache-2.0 SWE traces + Source B non-destructive git replay)
uv run kev corpus build --out-dir workspace/datasets/corpus_400 --public-swe-resolved 200 --public-swe-unresolved 100 --exclude-tasks-file workspace/datasets/exclude_swebench_verified.txt
uv run kev corpus stats --corpus-dir workspace/datasets/corpus_400 --exclude-tasks-file workspace/datasets/exclude_swebench_verified.txt
```

---

## Local GUI (`kev gui`)

A dependency-free browser GUI for managing datasets and models, running training jobs, and trying out inference. It serves the management UI **and** the `/v1/kev/*` API from one process, so the model you select in the GUI is exactly the one the API serves.

Requires the `server` extra (plus `mlx` and/or `torch` for trained models), e.g. `uv sync --extra mlx --extra torch --extra server`.

```bash
uv run kev gui                                   # http://127.0.0.1:8081/ui/
uv run kev gui --port 8090 --workspace ./workspace --mode shadow
uv run kev gui --model my-model --backend auto   # serve a workspace model at startup
uv run kev gui --model preset:commandkev-multilang-v0.1/qwen3-0.6b
```

<details open>
<summary><b>Data</b> — create a synthetic dataset and preview span / guard records</summary>

![Data tab](docs/assets/gui-1-data.gif)

</details>

<details>
<summary><b>Train</b> — train → calibrate → eval as one job, with a live loss curve and metrics</summary>

![Train tab](docs/assets/gui-2-train.gif)

</details>

<details>
<summary><b>Inference</b> — hot-swap to the Qwen3-0.6B preset on MLX, try Score Spans, copy curl / endpoints</summary>

![Inference tab](docs/assets/gui-3-inference.gif)

</details>

The UI is available in English and Japanese (switch in the top-right corner; the default follows the browser language).

| Tab | What you can do |
| :--- | :--- |
| **Data** | List datasets (flat `kev extract` layout and `kev corpus build` layout with `repo_stratified_task_split` / `unseen_repo_split`), preview records, delete, and create datasets: synthetic traces, uploaded trace JSONL, or the public SWE corpus |
| **Models** | Workspace models plus read-only presets (`artifacts/presets/`): heads, temperatures / recommended thresholds, loss curve, eval / calibration / bench results; run calibrate, eval (`val` or `test` split), bench; switch the serving model; **import weights trained elsewhere** (e.g. Google Colab) with SHA-256 pairing / shape / preset compatibility checks, and assign a training preset to enable local calibrate / eval / bench |
| **Train** | Pick dataset + split + config preset (`configs/*.yaml`), override `epochs` / `backend` / `learning_rate` / `micro_batch_size` / `seed`, optionally chain calibrate → eval, and watch the loss curve live |
| **Jobs** | Job queue with per-step status, executed `kev` commands, stdout / stderr tail, and cancel |
| **Inference** | Hot-swap the serving model (`auto` / `mlx` / `torch`), Score Spans and Guard playgrounds, session events, copyable `curl` examples, and the endpoint list / Swagger UI link |

How it works:

- **Importing Colab weights**: see [Colab guide §5-3](docs/colab_training.md). Upload `model.safetensors` + `model.head_meta.json` (optionally `train_log.jsonl`, `eval.json`, `calibration.json`); files are staged under `models/.staging/` and only moved into `models/<name>/` after validation.
- **Workspace** (`--workspace`, default `./workspace`, git-ignored): `datasets/<name>/`, `models/<name>/` (weights, `config.yaml` with the applied overrides, `train_log.jsonl`, `eval.json`, `calibration.json`, `bench.json`), `cache/` (Backbone Feature Cache shared across train → calibrate → eval), and `jobs/<id>/` (status, stdout / stderr logs, results). Datasets written by the CLI to `workspace/datasets/<name>` show up automatically.
- **Jobs** run the regular `kev` CLI as subprocesses in their own process group and collect results via `--result-json`. Training / calibration / evaluation / bench run one at a time to avoid GPU contention; stopping the GUI terminates running jobs.
- **Model switching** drops the current backend and releases accelerator caches *before* loading the new one (no double residency). While switching, the API keeps answering through the heuristic fallback (`fallback_reason: "switching"`). All sessions are reset because coarse states from another model are not compatible. Re-calibrating the serving model reloads it automatically.

Security notes:

- The GUI has **no authentication**. It binds to `127.0.0.1` by default; mutating `/ui/api/*` requests are rejected unless the `Host` header is a loopback / bound address (extend with `--allow-host`) and any `Origin` matches it (CSRF / DNS-rebinding guard). Binding to a non-loopback address prints a warning.
- Uploads and paths are confined to the workspace (plus read-only `configs/` and presets). `corpus build --replay-repo` (git replay with real test execution) is intentionally **CLI-only**.
- The first run of a preset with a real backbone (e.g. Qwen) downloads the model from its upstream source; progress appears in the job log.

---

## HTTP API (`/v1/kev/*`)

| Method & Path | Description |
| :--- | :--- |
| `POST /v1/kev/score_spans` | Score spans (or auto-chunk `raw_text` with `source_type="test_log"\|"grep_output"`), returning calibrated probabilities, Dual Score selection, and mandatory failure protection |
| `POST /v1/kev/guard` | Evaluate `repeat_failure` and `scope_drift` probabilities against session failure ledger & allowed scope |
| `POST /v1/kev/sessions/{session_id}/events` | Update session Coarse State and failure ledger |
| `DELETE /v1/kev/sessions/{session_id}` | Evict a session immediately (TTL auto-GC also runs on access) |
| `GET /v1/kev/health` | Return backend status, mode, loaded heads, active session count, `backbone_id`, and `switching` (true while the serving model is being hot-swapped) |

When the serving backend is unavailable (timeout, error, or an in-progress model switch), responses fail open to the heuristic backend and report it via `fallback_used` / `fallback_reason` (`timeout`, `semaphore_timeout`, `backend_error:*`, `switching`).

---

## Cross-Platform Weight Parity & Metadata Guard

Every `.safetensors` artifact is saved atomically alongside `<stem>.head_meta.json` (with `head_meta.json` read fallback):

- Verifies `schema_version`, `backbone_id`, `backbone_hidden_size`, `hidden_size`, `adapter_config`, tensor key/shape exact match, finite values, and SHA-256 digest on load.
- Mismatched `backbone_id` or dimensions raise `WeightCompatibilityError` immediately.
- Weights trained on PyTorch load directly into MLX (and vice versa) with maximum absolute inference error `< 1e-4`.

---

## CommandInfer Integration & Google Colab Training

- **CommandInfer Integration**: See [docs/commandinfer_integration.md](docs/commandinfer_integration.md) for the 3-file integration guide (FastAPI sub-router mount with shared `asyncio.Semaphore` and sidecar launch for `CommandInfer`).
- **Google Colab Training & MLX Weight Transfer**: See [docs/colab_training.md](docs/colab_training.md) for T4 / L4 / A100 training with Google Drive Feature Cache persistence, zero-conversion weight carry-back to Apple Silicon (MLX), and `colab-mcp` usage.

---

## Development & Verification

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run pytest -v
```

---

## Background & Lineage

CommandKev applies the **bottom-up hierarchical encoder** idea from the PHOTON paper to *discriminative* signals (span ranking and action guarding) rather than token generation:

> Yuma Ichikawa, Naoya Takagi, Takumi Nakagawa, Yuzi Kanazawa, Akira Sakai, et al. *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation.* ACL 2026. [arXiv:2512.20687](https://arxiv.org/abs/2512.20687)

| PHOTON (paper) | CommandKev |
| :--- | :--- |
| Bottom-up chunked hierarchical encoder | PHOTON-inspired Adapter (`token -> mid -> top`) |
| Persistent coarse stream (no bottom-up re-encoding) | Per-session Coarse State kept in memory |
| Level-wise reconstruction loss | `recursive_consistency_loss` |
| Top-down decoder / token generation | **Not implemented** — replaced by `SpanScorerHead` / `GuardHead` |

CommandKev does **not** implement PHOTON's top-down decoder and does not reproduce the paper's generation throughput or memory-efficiency results.

The MLX blocks, trainer, and session aggregation are ported from the author's own earlier open-source project [**photon-mlx**](https://github.com/Kewton/photon-mlx) (PHOTON-RepoRAG, MIT License), which used the same hierarchical working memory as a judgment layer for multi-turn RAG evidence selection. Source comments referencing `photon_mlx` point to that project.

---

## Independent Clean-Room Implementation Disclaimer

CommandKev is an independent open-source implementation licensed under the Apache License, Version 2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). It was written from the publicly available PHOTON paper and the author's own [photon-mlx](https://github.com/Kewton/photon-mlx) project. It is not affiliated with, endorsed by, or derived from the official PHOTON / Fujitsu Kozuchi PHOTON implementation, any other proprietary codebase, or any third-party model provider. "PHOTON" refers to the architecture described in the cited paper; references to it in this repository describe conceptual inspiration only. Any pretrained backbone weights referenced in configuration examples (e.g., Qwen models) are downloaded directly by the user from their respective upstream sources under their own licenses and are not redistributed with this repository.
