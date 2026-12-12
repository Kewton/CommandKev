# CommandKev

[![CI](https://github.com/Kewton/CommandKev/actions/workflows/ci.yml/badge.svg)](https://github.com/Kewton/CommandKev/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kewton/CommandKev/blob/main/notebooks/colab_quickstart.ipynb)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/Kewton/CommandKev/blob/main/LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://github.com/Kewton/CommandKev/blob/main/pyproject.toml)
[![Latest release](https://img.shields.io/github/v/release/Kewton/CommandKev)](https://github.com/Kewton/CommandKev/releases)

**Local-First, Stateful System-1 Signal Sidecar** for autonomous coding agents ([`CommandAgent`](https://github.com/Kewton/CommandAgent), [`CommandInfer`](https://github.com/Kewton/CommandInfer)).

CommandKev does not decode a single text token. Using a bottom-up **PHOTON-inspired Hierarchical Adapter** (see [Background & Lineage](#background--lineage)) (`token -> mid -> top`) over a frozen 0.6B backbone, it scores tool outputs in a single forward pass—**reversibly compressing 128 KB-scale tool outputs in ~42 ms without degrading Prefix Cache hit rate (96.36%) or SWE-bench Verified solve rate (45.8%), while cutting parallel GPU compute time (-7.2%), prefill time (-10.5%), peak inference RSS (-14.5%), and worst-case tail latency (-24.6%)**.

---

## Quickstart

Install, download the default model, try it in the local GUI, then integrate it into your agent. Follow the four steps in order; each one ends with a way to confirm it worked. Requires Python 3.11+.

### 1. Install

```bash
# Apple Silicon (MLX)
uv tool install 'commandkev[mlx,server]'

# Linux / Windows (NVIDIA CUDA or CPU): PyTorch + transformers
uv tool install 'commandkev[torch,server]'
```

`server` brings the FastAPI / uvicorn server and `mlx` or `torch` brings the inference backend. Extra names match [`pyproject.toml`](https://github.com/Kewton/CommandKev/blob/main/pyproject.toml). Training your own model adds the `train` extra only when you need `datasets` (the public SWE corpus); see [Training & Advanced CLI](#training--advanced-cli-kev).

Check the environment with:

```bash
kev doctor
```

`kev doctor` checks Python, the inference backend, the `server` extra, presets, the local port and the Claude Code hook. Add `--online` to also probe GitHub Releases and Hugging Face.

### 2. Download the default model

```bash
kev pull qwen3-0.6b
```

This downloads the official `qwen3-0.6b` head weights (about 896 KB) from [GitHub Releases](https://github.com/Kewton/CommandKev/releases/tag/v0.1.2) into `~/.cache/commandkev/presets/` and verifies their SHA-256. The base backbone (about 1.2 GB) is fetched from its upstream source on first use, not by `kev pull`.

The JSON printed by `kev pull` lists the cached preset paths together with `weights_sha256` and `meta_sha256`; `kev pull --list` shows every official preset and `kev pull --all` fetches them all. See [`docs/presets_v0.1.md`](https://github.com/Kewton/CommandKev/blob/main/docs/presets_v0.1.md) for the preset catalogue.

### 3. Try it in the local GUI

```bash
kev gui --model preset:qwen3-0.6b
```

Open http://127.0.0.1:8081/ui/. The GUI opens on **Home**, which shows serving status, live `/v1/kev/metrics` KPIs and a short quickstart. Use **Playground** to run Score Spans on the bundled sample logs and see the Before / After compression and Guard v2 Soft Nudges, and **Models** to switch models or inspect presets. **Integrate** has copyable Claude Code / Python / curl snippets, and the Lab screens (**Datasets**, **Train**, **Jobs**) cover training.

- The first run downloads the base model (about 1.2 GB); the Home banner shows a switch in progress until the model is serving.
- To open the GUI first and enable the model from Home instead, run `kev gui` and press **Enable official model**. The button reads **Enable qwen3-0.6b (Recommended)** only while the preset has not been downloaded yet.
- To keep it in the background, use `kev up --gui --model preset:qwen3-0.6b`; `kev status` prints the GUI URL and workspace, and `kev down` stops it.

Confirm it worked: Home shows a green serving dot, Playground returns a compressed result with token counts, and `curl -s http://127.0.0.1:8081/v1/kev/health` reports `backend` (`mlx` or `torch`), `backbone_id` and `switching: false`. While the model is still loading, `backend` is `heuristic` and `switching` is `true`.

### 4. Integrate it into your agent

Your own agent is the main path: call `/v1/kev/*` over HTTP, or use the bundled Python client (`commandkev.client`, standard-library HTTP plus `pydantic`, Fail-Open by default). The GUI and `kev up` serve the same API, so you can connect while the GUI is running. If you stopped the GUI, start the API in the background first (the same port cannot serve both `kev gui` and `kev up`, so stop one before starting the other):

```bash
kev up --preset qwen3-0.6b
kev status
```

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

The CLI from step 1 lives in its own `uv tool` environment. To import `KevClient`, install `commandkev` in your agent's Python environment too (`pip install commandkev`; no extra is needed).

For a production agent, start in `--mode shadow` (log only, no compression or nudges; run `kev down` first if the server is already running, then `kev up --preset qwen3-0.6b --mode shadow`) and review `/v1/kev/metrics` before switching to `--mode active`: [Shadow Mode → active](https://github.com/Kewton/CommandKev/blob/main/docs/agent_integration.en.md#6-operations). The repository-bundled sample loop is [`examples/agent_loop.py`](https://github.com/Kewton/CommandKev/blob/main/examples/agent_loop.py) (it is not part of the PyPI package).

The same API over HTTP:

```bash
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

Confirm it worked: `curl -s http://127.0.0.1:8081/v1/kev/health` reports `backend`, `backbone_id` and `switching`, and `kev status` shows the request counts and compression from `/v1/kev/metrics`.

Full guide (modes, thresholds, Fail-Open contract, the sample loop): [English](https://github.com/Kewton/CommandKev/blob/main/docs/agent_integration.en.md) / [日本語](https://github.com/Kewton/CommandKev/blob/main/docs/agent_integration.ja.md).

**Quick try in Claude Code (Nudge only).** `kev init claude-code` installs Post-Tool hooks that pass Guard v2's one-line Soft Nudge to Claude as `additionalContext`. It does **not** compress tool output; compression is the custom-agent path above. Remove the hook with `kev init claude-code --uninstall`. The hook targets macOS / Linux (POSIX) only.

### Before you expose it

- **Local by default.** `/v1/kev/*` has no authentication. The GUI and server bind to `127.0.0.1`; do not expose them publicly.
- **Certificate errors.** python.org's Python on macOS does not use the macOS certificate store, so `kev pull` or `kev doctor --online` can fail with `CERTIFICATE_VERIFY_FAILED`. Run `Install Certificates.command`, or set `SSL_CERT_FILE` to a CA bundle (for example `python -m certifi`). CommandKev also falls back to `certifi`'s bundle.
- **Port 8081 is already in use.** The default port is `8081`, and `kev gui` and `kev up` cannot share a port. Run `kev down`, or start the server and the management commands with `--port` (for example `kev up --port 8090`, `kev status --port 8090`). The client has no `--port` flag: pass `KevClient(base_url="http://127.0.0.1:8090")` or set `COMMANDKEV_BASE_URL`, and pass `--base-url http://127.0.0.1:8090` to `kev init claude-code`.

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

## Training & Advanced CLI (`kev`)

You can train the small PHOTON-inspired adapter and the signal heads on your own data. The backbone stays frozen; the weights you produce are a few MB and load on both MLX and PyTorch without conversion.

| Environment | GUI | CLI |
| :--- | :--- | :--- |
| Mac (Apple Silicon, MLX) | `kev gui` **Train** tab | `kev extract` → `kev train` → `kev calibrate` → `kev eval` / `kev bench` |
| NVIDIA GPU (Linux / Windows, PyTorch CUDA) | `kev gui` **Train** tab | same, with `--backend torch` |
| Google Colab (T4 / L4 / A100) | Train on Colab, then **+ Import weights (Colab etc.)** in the GUI | run the CLI in the Colab notebook |

**Extras.** Synthetic data and your own traces train with `commandkev[mlx,server]` (Mac) or `commandkev[torch,server]` (NVIDIA / CPU). Add `train` (which brings `datasets`) only for the public SWE corpus. On Colab, install `commandkev[train]` and reuse Colab's CUDA PyTorch; `server` is not needed.

**Minimal CLI example.** Without `--config`, `kev train` uses the built-in dummy config, so this runs from a PyPI install with no download. For real backbones, extract the bundled YAMLs and pass `--config` (see the guides below).

```bash
kev extract --synthetic 24 --out-dir /tmp/kev_data --val-ratio 0.25 --group-key task_id
kev train --data-dir /tmp/kev_data --out-dir /tmp/kev_ckpt --backend auto --epochs 3
kev calibrate --weights /tmp/kev_ckpt/model.safetensors --data-dir /tmp/kev_data --backend auto
kev eval --weights /tmp/kev_ckpt/model.safetensors --data-dir /tmp/kev_data --budget 500 --backend auto
kev bench --weights /tmp/kev_ckpt/model.safetensors --num-runs 3 --num-spans 8 --backend auto
```

**Train on Colab and use it locally.** The detailed walkthrough is in the [Colab guide](https://github.com/Kewton/CommandKev/blob/main/docs/colab_training.md) ([日本語](https://github.com/Kewton/CommandKev/blob/main/docs/colab_training.ja.md) / [English](https://github.com/Kewton/CommandKev/blob/main/docs/colab_training.en.md)):

1. Prepare training data and put it on Google Drive (create it locally and upload it, or run `kev extract` / `kev corpus build` inside Colab). If you build a corpus, train on its `repo_stratified_task_split/` directory, not the parent folder.
2. Install CommandKev in Colab with `commandkev[train]`; Colab's CUDA PyTorch is reused and `server` is not needed.
3. Run `kev train` → `kev calibrate` → (optionally) `kev eval`, saving the run to Drive.
4. Download the `model.safetensors` and `model.head_meta.json` produced after calibration, plus the generated `serve_config.yaml` used by `kev up --config` in step 5.
5. Use them locally: **+ Import weights (Colab etc.)** in `kev gui`, or `kev up --weights ... --config ...` (`kev serve` works the same way).

Carry back only the small adapter and head weights (a few MB); the local Kev fetches the backbone from Hugging Face. Pair `model.safetensors` with the `model.head_meta.json` written by the same `kev calibrate` run (`best.safetensors` plus `model.head_meta.json` fails the SHA-256 check). Keep Colab and the local install on the same version (`<version>`).

**Full guides** — installation extras, choosing data, training and calibrating on Mac / NVIDIA GPU, using the weights, and comparing against the official preset: [English](https://github.com/Kewton/CommandKev/blob/main/docs/training.en.md) / [日本語](https://github.com/Kewton/CommandKev/blob/main/docs/training.ja.md).

---

## Local GUI (`kev gui`)

A browser GUI for the serving status, trying Score Spans and Guard v2, managing datasets and models, and running training jobs. It serves the management UI (`/ui/`) and the `/v1/kev/*` API from **one process**, so the model you enable in the GUI is exactly the one the API serves. Requires the `server` extra plus `mlx` and/or `torch` for trained models.

```bash
kev gui                                   # http://127.0.0.1:8081/ui/
kev gui --model preset:qwen3-0.6b         # serve the preset at startup (auto-pull)
kev gui --port 8090 --workspace ./workspace --mode shadow
```

| Screen | What you can do |
| :--- | :--- |
| **Home** | Serving status, live `/v1/kev/metrics` KPIs, a short quickstart and the session list |
| **Playground** | Score Spans Before / After compression and Guard v2 Soft Nudges; the Experimental Pre-Tool `/guard` is separated |
| **Integrate** | Copyable Claude Code / Python / `curl` snippets that reflect the running URL, plus every endpoint |
| **Models** | Official presets and workspace models in one list; calibrate / evaluate / bench, switch the serving model, import weights |
| **Datasets** | Create synthetic, trace or public-SWE datasets; preview records and splits |
| **Train** | Pick a training template (YAML) and run train → calibrate → evaluate as one job |
| **Jobs** | Running and finished jobs, executed commands, stdout / stderr, cancel |

Switch language (Japanese / English) and theme (Auto / Light / Dark) at the **bottom of the sidebar**; the first visit follows the browser language and `prefers-color-scheme`.

The GUI has **no authentication** and binds to `127.0.0.1` by default. Uploads and paths are confined to the workspace, and `git replay` (`kev corpus build --replay-repo`) is CLI-only. See [Security notes](https://github.com/Kewton/CommandKev/blob/main/docs/tutorial/gui.en.md#11-security-notes) for `--host`, `--allow-host` and CSRF / DNS-rebinding protection.

**Step-by-step tutorial** with screenshots: [English](https://github.com/Kewton/CommandKev/blob/main/docs/tutorial/gui.en.md) / [日本語](https://github.com/Kewton/CommandKev/blob/main/docs/tutorial/gui.ja.md) — data → train → evaluate → import → inference → API, from a fresh install and an empty workspace.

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
- **Google Colab Training & MLX Weight Transfer**: Open the [1-click Colab quickstart notebook](https://colab.research.google.com/github/Kewton/CommandKev/blob/main/notebooks/colab_quickstart.ipynb) to run inference on bundled samples (Part 1), train on sample data (Part 2), run inference with the weights you just trained inside Colab (Part 3), and optionally verify and download them (Part 4), or see the [Colab guide](https://github.com/Kewton/CommandKev/blob/main/docs/colab_training.md) ([日本語](https://github.com/Kewton/CommandKev/blob/main/docs/colab_training.ja.md) / [English](https://github.com/Kewton/CommandKev/blob/main/docs/colab_training.en.md)) for T4 / L4 / A100 training with Google Drive Feature Cache persistence, zero-conversion weight carry-back to Apple Silicon (MLX), and `colab-mcp` usage.

---

## Development & Verification

For development inside a checkout, sync the extras instead of installing the tool:

```bash
uv sync --extra mlx --extra torch --extra server --extra dev   # Apple Silicon
uv sync --extra torch --extra server --extra dev               # Linux / Windows
```

Then run the gates:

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
