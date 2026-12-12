# CommandKev

[![CI](https://github.com/Kewton/CommandKev/actions/workflows/ci.yml/badge.svg)](https://github.com/Kewton/CommandKev/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kewton/CommandKev/blob/main/notebooks/colab_quickstart.ipynb)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/Kewton/CommandKev/blob/main/LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://github.com/Kewton/CommandKev/blob/main/pyproject.toml)
[![Latest release](https://img.shields.io/github/v/release/Kewton/CommandKev)](https://github.com/Kewton/CommandKev/releases)

**Local-First, Stateful System-1 Signal Sidecar** for autonomous coding agents ([`CommandAgent`](https://github.com/Kewton/CommandAgent), [`CommandInfer`](https://github.com/Kewton/CommandInfer)).

CommandKev does not decode a single text token. Using a bottom-up **PHOTON-inspired Hierarchical Adapter** (see [Background & Lineage](#background--lineage)) (`token -> mid -> top`) over a frozen 0.6B backbone, it scores tool outputs in a single forward pass—**reversibly compressing 128 KB-scale tool outputs in ~42 ms without degrading Prefix Cache hit rate (96.36%) or SWE-bench Verified solve rate (45.8%), while cutting parallel GPU compute time (-7.2%), prefill time (-10.5%), peak inference RSS (-14.5%), and worst-case tail latency (-24.6%)**.

---

## Pick your route (30 seconds)

Every route uses the same `kev` CLI and the default port `8081`.

### Route A — Use it in Claude Code now (3 commands)

```bash
# Install (Apple Silicon MLX; Linux/CUDA/CPU: 'commandkev[torch,server]')
uv tool install 'commandkev[mlx,server]'

# Start the server, connect Claude Code, and verify
kev up --preset qwen3-0.6b
kev init claude-code
kev status
```

- Route A runs in the default `--mode active`, so Post-Tool Guard v2 Soft Nudges are visible immediately. Tool output compression is for custom agent integrations (Route B).
- The first run downloads the base model (~1.2 GB) plus the small verified head weights; give it a minute.
- Before embedding CommandKev in a production agent, start with `--mode shadow` (log only) and review the output first.
- `kev up` runs the server in the background; stop it with `kev down`. `kev doctor` checks the environment.

### Route B — Embed it in your own AI agent

PyPI installs do not include `examples/`, so start with the client:

```python
from commandkev.client import KevClient, append_nudge, selected_text

kev = KevClient(session_id=task_id)          # reads COMMANDKEV_BASE_URL / COMMANDKEV_TIMEOUT
res = kev.score_spans(
    intent=intent,
    raw_text=tool_output,
    source_type="test_log",
    token_budget=500,
    tool_name="bash",
    is_error=exit_code != 0,
)
observation = append_nudge(selected_text(res), res.advisory)   # compressed output + at most one nudge line
```

- Full guide (modes, thresholds, Fail-Open contract): [English](https://github.com/Kewton/CommandKev/blob/main/docs/agent_integration.en.md) / [日本語](https://github.com/Kewton/CommandKev/blob/main/docs/agent_integration.ja.md)
- Repository-bundled sample loop: [`examples/agent_loop.py`](https://github.com/Kewton/CommandKev/blob/main/examples/agent_loop.py)
- Move from `--mode shadow` to `active` after review: [Shadow Mode → active](https://github.com/Kewton/CommandKev/blob/main/docs/agent_integration.en.md#6-operations)

### Route C — Explore data, training and inference in the local GUI

```bash
uv tool install 'commandkev[mlx,server]'   # Linux/CUDA/CPU: 'commandkev[torch,server]'
kev gui
```

Open http://127.0.0.1:8081/ui/. The **Models** tab can pull official presets with one click (no `kev pull` needed). Training config presets (YAML) use `./configs` when present, fall back to the package-bundled presets otherwise, and can be pointed at another directory with `--configs-dir`.

Run the same GUI in the background with `kev up --gui` (`--workspace`, `--model`, `--presets-dir`, `--configs-dir`, `--allow-host`, `--max-upload-mb` are accepted). `kev status` shows its URL and workspace, and `kev down` stops it (`serve` and `gui` cannot share a port):

```bash
kev up --gui --model preset:qwen3-0.6b
kev status
kev down
```

- Step-by-step tutorial: [English](https://github.com/Kewton/CommandKev/blob/main/docs/tutorial/gui.en.md) / [日本語](https://github.com/Kewton/CommandKev/blob/main/docs/tutorial/gui.ja.md)

---

## Feature Status

| Component | Status | Verified Behavior |
| :--- | :---: | :--- |
| **Post-Tool Context Gate (`SpanScorerHead`)** | **Production-ready** | E2E verified on SWE-bench Verified 24 tasks (`45.8% -> 45.8%` solve-rate parity, up to **89.5%** single-turn compression, **72.9%** avg on `>=3k`-token turns, real-world reversible Blob `sed -n` reinspect, **0/1,218** fallbacks, p50 **41.7 ms** / p95 **111.1 ms**). |
| **Post-Tool Stateful Guard v2 (`advisory`)** | **Production-ready (Zero-Retraining)** | Reuses the exact same `v0.1.2` `qwen3-0.6b` weights (0 retraining) to emit APC-safe 1-line Soft Nudges on `semantic_error_repeat` (error-type gate + 64d cosine + normalized Jaccard, `0/11` PASS FPR) and `exploration_stagnation` (`75.0%` action conversion rate from read-only loops to source edits; `-25%` empty patches; **11/11** PASS tasks preserved with 0 regressions). |
| **Pre-Tool Action Guard (`GuardHead`)** | **Experimental** | Achieves **F1 0.887** (`FPR 2.35%`) on offline unseen-repo hold-out (`Py/TS/Rust`); serves as an optional pre-tool safety valve alongside Post-Tool Guard v2. |
| **Cross-Platform Weight Parity (MLX ⇄ PyTorch)** | **Production-ready** | Train on NVIDIA CUDA (PyTorch) or Apple Silicon (MLX) and load the exact same `.safetensors` + `.head_meta.json` directly on the other backend (`atol=1e-4` verified). |
| **Fail-Open & Concurrency Controls** | **Production-ready** | Strict Fail-Open timeout (`timeout_ms=300` -> `HeuristicBackend`), `max_concurrent_forwards` GPU semaphore, Shadow Mode (`mode: "shadow"`), and LRU + TTL session GC. |

---

## Verify the server with curl

Preset head weights (~896 KB) are downloaded and SHA-256 verified from [GitHub Releases (`v0.1.2`)](https://github.com/Kewton/CommandKev/releases/tag/v0.1.2) into `~/.cache/commandkev/presets/`; the backbone is fetched from its upstream source on first use (see [docs/presets_v0.1.md](https://github.com/Kewton/CommandKev/blob/main/docs/presets_v0.1.md)).

```bash
kev up --preset qwen3-0.6b          # start in the background if it is not running yet

curl -s http://127.0.0.1:8081/v1/kev/health

curl -s http://127.0.0.1:8081/v1/kev/score_spans \
  -H 'Content-Type: application/json' \
  -d '{
    "session_id": "demo-1",
    "intent": "Fix AssertionError in src/calc.py",
    "token_budget": 120,
    "spans": [
      {"span_id": "s0", "text": "tests/test_ok.py::test_1 PASSED\ntests/test_ok.py::test_2 PASSED", "source_type": "test_log", "protected": false, "token_count": 40},
      {"span_id": "s1", "text": "Traceback (most recent call last):\n  File \"src/calc.py\", line 42\nAssertionError: expected 0 got None", "source_type": "test_log", "protected": true, "token_count": 35}
    ]
  }' | python3 -m json.tool

curl -s http://127.0.0.1:8081/v1/kev/metrics
```

Official presets can also be downloaded or inspected explicitly:

```bash
kev pull --list
kev pull qwen3-0.6b
```

---

## Verified E2E Benchmark (`v0.2.0`)

Measured end-to-end on **SWE-bench Verified 24 tasks** (`oMLX 0.8.5`, `Qwen4-35B-A3B-oQ4e-mtp`, Apple M3 Ultra 256 GB, 4-parallel, 1800s cap, `max_iterations=40`, kernel-isolated Docker `--isolate-network`, official `swebench 5.0.2` Docker grading; see [`CommandInfer#18`](https://github.com/Kewton/CommandInfer/pull/18) and [`CommandAgent#1315`](https://github.com/Kewton/CommandAgent/pull/1315)):

| Metric | Kev OFF (Baseline) | Kev ON (`v0.1.2` SpanScorer) | Kev ON + Guard v2 (Zero-Retraining) | Guard v2 vs OFF |
| :--- | :---: | :---: | :---: | :---: |
| **SWE-bench Verified Resolved** | **11 / 24 (45.8%)** | **11 / 24 (45.8%)** | **11 / 24 (45.8%)** | **±0 (11/11 exact parity)** |
| **Empty Patches (`0 B`) / Timeouts** | 4 / 24 ・ 0 | 4 / 24 ・ 0 | **3 / 24 ・ 0** | **-25.0% empty patches** |
| **Batch Wall-Clock (4-parallel)** | 4,163.2 s (69.4 m) | 3,963.9 s (66.1 m) | **3,688.7 s (61.5 m)** | **-474.5 s (-11.4%)** |
| **Median (p50) / Max Tail Wall-Clock** | 664.8 s / 1,213.5 s | 676.2 s / **915.3 s** | **542.2 s** / 954.1 s | **-18.4% / -21.4%** |
| **Total GPU Request Time (`request_seconds`)** | 14,185.4 s | 13,170.2 s | **12,259.9 s** | **-1,925.5 s (-13.6%)** |
| **Total Decode Time (`generation_seconds`)** | 12,572.7 s | 11,727.5 s | **10,692.6 s** | **-1,880.1 s (-15.0%)** |
| **KV Prefix Cache Hit Rate (APC)** | 96.26% | **96.36%** | **96.19%** | **non-destructive** |
| **Peak Inference RSS (`omlx_rss_gb_max`)** | 43.89 GB | 37.51 GB | **33.10 GB** | **-10.79 GB (-24.6%)** |
| **Fast Signal Lane Latency / Fallbacks** | — | p50 41.7 ms / p95 111.1 ms (`0/1,218`) | **p50 42.1 ms / p95 108.2 ms (`0/1,139`)** | **0.0% fallback, 0 errors** |
| **Guard v2 Advisories / Action Conversion** | — | — | **16 nudges (3 semantic / 13 stagnation)** | **75.0% (9/12) converted to edits** |

> **Honest scope note**: CommandKev does **not** magically boost SWE-bench solve rate above the base LLM, nor does it rewrite past conversation turns (preserving ~96.2% APC Prefix Cache hit rate). Its proven value is **zero-regression, reversible compression of large tool outputs (~42 ms) + zero-retraining Post-Tool Stateful Guard v2**, cutting batch wall-clock (-11.4%), GPU compute time (-13.6%), peak inference RSS (-24.6%), tail latency (-21.4%), and empty patches (-25.0%) under concurrent agent execution. Preset weights are certified zero-contamination against all 500 SWE-bench Verified tasks (`excluded_overlap_count == 0`; see [docs/presets_v0.1.md](https://github.com/Kewton/CommandKev/blob/main/docs/presets_v0.1.md)).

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

## Installation

Requires Python 3.11+. Extra names match [`pyproject.toml`](https://github.com/Kewton/CommandKev/blob/main/pyproject.toml).

```bash
# Install as a CLI (Apple Silicon: MLX + FastAPI server)
uv tool install 'commandkev[mlx,server]'

# Linux / Windows (NVIDIA CUDA or CPU): PyTorch + transformers + FastAPI server
uv tool install 'commandkev[torch,server]'
```

For development inside a checkout, sync the extras instead (`torch` already includes `transformers`):

```bash
uv sync --extra mlx --extra torch --extra server --extra dev   # Apple Silicon
uv sync --extra torch --extra server --extra dev               # Linux / Windows
```

---

## Training & Advanced CLI (`kev`)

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
uv run kev gui --model preset:qwen3-0.6b          # short preset names work too (auto-pull)
uv run kev gui --model preset:commandkev-multilang-v0.1/qwen3-0.6b
```

<details open>
<summary><b>Data</b> — create a synthetic dataset and preview span / guard records</summary>

![Data tab](https://raw.githubusercontent.com/Kewton/CommandKev/main/docs/assets/gui-1-data.gif)

</details>

<details>
<summary><b>Train</b> — train → calibrate → eval as one job, with a live loss curve and metrics</summary>

![Train tab](https://raw.githubusercontent.com/Kewton/CommandKev/main/docs/assets/gui-2-train.gif)

</details>

<details>
<summary><b>Inference</b> — hot-swap to the Qwen3-0.6B preset on MLX, try Score Spans, copy curl / endpoints</summary>

![Inference tab](https://raw.githubusercontent.com/Kewton/CommandKev/main/docs/assets/gui-3-inference.gif)

</details>

The UI is available in English and Japanese (switch in the top-right corner; the default follows the browser language).

**Step-by-step tutorial** with screenshots: [English](https://github.com/Kewton/CommandKev/blob/main/docs/tutorial/gui.en.md) / [日本語](https://github.com/Kewton/CommandKev/blob/main/docs/tutorial/gui.ja.md) — data → train → evaluate → import → inference → API, from a fresh clone and an empty workspace.

| Tab | What you can do |
| :--- | :--- |
| **Data** | List datasets (flat `kev extract` layout and `kev corpus build` layout with `repo_stratified_task_split` / `unseen_repo_split`), preview records, delete, and create datasets: synthetic traces, uploaded trace JSONL, or the public SWE corpus |
| **Models** | Workspace models plus read-only presets (`artifacts/presets/`, or the `kev pull` cache): heads, temperatures / recommended thresholds, loss curve, eval / calibration / bench results; run calibrate, eval (`val` or `test` split), bench; switch the serving model; **import weights trained elsewhere** (e.g. Google Colab) with SHA-256 pairing / shape / preset compatibility checks, and assign a training preset to enable local calibrate / eval / bench |
| **Train** | Pick dataset + split + config preset (`configs/*.yaml`), override `epochs` / `backend` / `learning_rate` / `micro_batch_size` / `seed`, optionally chain calibrate → eval, and watch the loss curve live |
| **Jobs** | Job queue with per-step status, executed `kev` commands, stdout / stderr tail, and cancel |
| **Inference** | Hot-swap the serving model (`auto` / `mlx` / `torch`), Score Spans and Guard playgrounds, session events, copyable `curl` examples, and the endpoint list / Swagger UI link |

How it works:

- **Importing Colab weights**: see [Colab guide §5-3](https://github.com/Kewton/CommandKev/blob/main/docs/colab_training.md). Upload `model.safetensors` + `model.head_meta.json` (optionally `train_log.jsonl`, `eval.json`, `calibration.json`); files are staged under `models/.staging/` and only moved into `models/<name>/` after validation.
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
| `GET /v1/kev/metrics` | Return aggregate and per-session Fast Signal Lane telemetry (`kev_requests`, `kev_fallbacks`, `tokens_in`/`tokens_out`, `guard_triggers`, `kev_latency_p50_ms`, `kev_latency_p95_ms`, `max_concurrent_forwards`) |

When the serving backend is unavailable (timeout, error, or an in-progress model switch), responses fail open to the heuristic backend and report it via `fallback_used` / `fallback_reason` (`timeout`, `semaphore_timeout`, `backend_error:*`, `switching`).

---

## Cross-Platform Weight Parity & Metadata Guard

Every `.safetensors` artifact is saved atomically alongside `<stem>.head_meta.json` (with `head_meta.json` read fallback):

- Verifies `schema_version`, `backbone_id`, `backbone_hidden_size`, `hidden_size`, `adapter_config`, tensor key/shape exact match, finite values, and SHA-256 digest on load.
- Mismatched `backbone_id` or dimensions raise `WeightCompatibilityError` immediately.
- Weights trained on PyTorch load directly into MLX (and vice versa) with maximum absolute inference error `< 1e-4`.

---

## CommandInfer Integration & Google Colab Training

- **AI Agent Integration (Startup)**: See [docs/agent_integration.en.md](https://github.com/Kewton/CommandKev/blob/main/docs/agent_integration.en.md) ([日本語](https://github.com/Kewton/CommandKev/blob/main/docs/agent_integration.ja.md)) for the 5-minute quickstart, the Fail-Open Python client (`commandkev.client`: standard-library HTTP, `pydantic` schema validation), the LLM-free sample loop (`examples/agent_loop.py`) and Claude Code hooks (`examples/claude_code_hooks/`).
- **CommandInfer Integration**: See [docs/commandinfer_integration.md](https://github.com/Kewton/CommandKev/blob/main/docs/commandinfer_integration.md) for the 3-file integration guide (FastAPI sub-router mount with shared `asyncio.Semaphore` and sidecar launch for `CommandInfer`).
- **Google Colab Training & MLX Weight Transfer**: Open the [1-click Colab quickstart notebook](https://colab.research.google.com/github/Kewton/CommandKev/blob/main/notebooks/colab_quickstart.ipynb) for the official preset demo and the full extract → train → calibrate → eval → download pipeline, or see [docs/colab_training.md](https://github.com/Kewton/CommandKev/blob/main/docs/colab_training.md) for T4 / L4 / A100 training with Google Drive Feature Cache persistence, zero-conversion weight carry-back to Apple Silicon (MLX), and `colab-mcp` usage.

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

CommandKev is an independent open-source implementation licensed under the Apache License, Version 2.0 (see [LICENSE](https://github.com/Kewton/CommandKev/blob/main/LICENSE) and [NOTICE](https://github.com/Kewton/CommandKev/blob/main/NOTICE)). It was written from the publicly available PHOTON paper and the author's own [photon-mlx](https://github.com/Kewton/photon-mlx) project. It is not affiliated with, endorsed by, or derived from the official PHOTON / Fujitsu Kozuchi PHOTON implementation, any other proprietary codebase, or any third-party model provider. "PHOTON" refers to the architecture described in the cited paper; references to it in this repository describe conceptual inspiration only. Any pretrained backbone weights referenced in configuration examples (e.g., Qwen models) are downloaded directly by the user from their respective upstream sources under their own licenses and are not redistributed with this repository.
