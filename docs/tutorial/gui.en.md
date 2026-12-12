# GUI Tutorial (`kev gui`)

English | [日本語](gui.ja.md)

This tutorial walks through the browser GUI (`kev gui`) end to end: checking the serving status, trying compression, connecting an agent, and training / evaluating custom models. Starting from a fresh install and an empty workspace, you can reproduce every step as written.

- Screenshots were taken with the English UI (the Japanese tutorial uses the Japanese UI).
- The short clips (GIFs) are shared by both tutorials and were recorded with the English UI.
- Time: about 15 minutes, not counting the preset download (training uses a dummy backbone and finishes in seconds).

---

## 1. Introduction

The new GUI is laid out as **left sidebar (two sections) + main content + right slide-in details drawer**. It opens on **Home**, so a first-time user immediately sees what is running and what to do next.

| Section | Screen | What you can do |
| :--- | :--- | :--- |
| **Use & monitor** | **Home** (`#home`) | Serving status, live `/v1/kev/metrics` KPIs, a three-step quickstart, and the session list |
| | **Playground** (`#playground`) | Before / After compression of large logs and Guard v2 Soft Nudges. The Experimental Pre-Tool `/guard` is separated |
| | **Integrate** (`#integrate`) | Claude Code / Python / `curl` snippets that reflect the running URL, plus every endpoint |
| | **Models** (`#models`) | One unified list of official presets and custom models, a right-hand details drawer, and a Colab import modal |
| **Train & Lab** | **Datasets** (`#data`) | Create datasets, list them, preview records |
| | **Train** (`#train`) | Pick a training template (YAML) and run train → calibrate → evaluate as one job |
| | **Jobs** (`#jobs`) | Running and finished jobs, executed commands, stdout / stderr, cancel |

Overall flow:

```text
 Home ──▶ Enable a model ──▶ Playground (compression / nudge) ──▶ Integrate ──▶ Use from your agent
 (#home)     (#models)          (#playground)                     (#integrate)    /v1/kev/*

 Lab: Datasets ──▶ Train ──▶ Models (evaluate / calibrate / bench)
      (#data)      (#train)    (#models)
```

- The default screen is `#home`. The old `#inference` address is redirected to `#playground`.
- Deep links `#models?id=...` / `#train?dataset=...` / `#jobs?id=...` keep working.
- The GUI serves the management UI (`/ui/`) and the inference API (`/v1/kev/*`) from **one process**. The model you enable in the GUI is exactly the one the API uses.

---

## 2. Install and start

Install the CLI, check the environment, download the default preset, and open the GUI.

```bash
# Apple Silicon (MLX)
uv tool install 'commandkev[mlx,server]'

# Linux / Windows (NVIDIA CUDA or CPU): PyTorch + transformers
uv tool install 'commandkev[torch,server]'

kev doctor            # Python, inference backend, server extra, presets, local port
kev pull qwen3-0.6b   # official preset used for inference (SHA-256 verified)

kev gui --model preset:qwen3-0.6b   # open http://127.0.0.1:8081/ui/ in a browser
```

The first launch downloads the base model (about 1.2 GB) before the preset can serve; `kev pull` downloads the small head weights (about 896 KB) and verifies their SHA-256. The GUI opens on **Home**, and the Playground, Models and Integrate screens are described below.

Presets saved by `kev pull` (`~/.cache/commandkev/presets/`) show up in the model list automatically when `kev gui` starts. To open the GUI first and enable the preset from Home instead, run `kev gui` and press **Enable official model**. The button reads **Enable qwen3-0.6b (Recommended)** only while the preset has not been downloaded yet. To keep the GUI in the background, use `kev up --gui --model preset:qwen3-0.6b`; `kev status` shows its URL and workspace, and `kev down` stops it.

**Working from a checkout (development):** clone the repository and sync the extras instead of installing the tool.

```bash
git clone https://github.com/Kewton/CommandKev.git && cd CommandKev
uv sync --extra mlx --extra torch --extra server   # not on Apple Silicon: --extra torch --extra server
```

Then prefix the commands above with `uv run` (`uv run kev doctor`, `uv run kev pull qwen3-0.6b`, `uv run kev gui --model preset:qwen3-0.6b`).

Main options:

| Option | Default | Description |
| :--- | :--- | :--- |
| `--workspace` | `./workspace` | Folder for datasets, models and jobs |
| `--port` / `--host` | `8081` / `127.0.0.1` | Port and address to listen on |
| `--model` | none (heuristic) | Model to serve at startup (a workspace model name or `preset:<name>`) |
| `--backend` | `auto` | Inference backend for `--model` (`auto` / `mlx` / `torch`) |
| `--mode` | `active` | `active` or `shadow` (see [section 4](#4-playground)) |
| `--presets-dir` | none (`./artifacts/presets`, then the `kev pull` cache) | Read-only preset dirs, searched in order: the given dir first, then the `kev pull` cache |
| `--configs-dir` | `./configs`, else the package-bundled presets | Location of training templates (YAML) |
| `--allow-host` | none | Extra accepted `Host` header (repeatable; see [section 11](#11-security-notes)) |

**Language and theme**: use the bottom of the sidebar to switch language (Japanese / English) and theme (Auto / Light / Dark). The first visit follows the browser language and `prefers-color-scheme`.

![Right after start](assets/en/01-start.png)

The top of the sidebar shows the version, the workspace name, and the serving status. A green dot means a real model is serving, an orange dot means `heuristic` standby, and a blue dot means a switch is in progress.

---

## 3. Home (`#home`)

Home answers "what is happening right now" on one screen.

### State-aware hero banner

- **No model selected (`heuristic`)**: an onboarding banner appears. Press **Enable official model** to pull the preset if needed and switch to it automatically when the download finishes (or switch immediately if it is already downloaded). The button reads **Enable qwen3-0.6b (Recommended)** only while the preset has not been downloaded yet. **Browse models** lets you choose manually.
- **A real model is serving**: the banner shows the model, backend, mode, backbone and API URL, with shortcuts for **Try Playground**, **Integration guide** and **Switch model**.

### Live KPIs (`GET /v1/kev/metrics`)

Four cards refresh every 2.5 seconds. Values are measured even while `heuristic` is serving; a metric with no requests yet, or a failed metrics fetch, shows "—". A fetch failure never stops the rest of the page.

1. **Token reduction**: the reduction from `tokens_in` to `tokens_out`, and the number of tokens saved
2. **Inference latency**: `kev_latency_p50_ms` / `kev_latency_p95_ms`
3. **Total requests / Fail-Open**: `kev_requests` / `kev_fallbacks` and the fallback rate
4. **Guard v2 Soft Nudges**: `advisory_semantic_repeat` / `advisory_stagnation` counts

### Quickstart and sessions

The quickstart has three steps: (1) enable an official model, (2) try compression and nudges, (3) connect your agent. Step 1 reflects its completion automatically.

**Sessions (cumulative)** shows the per-session requests, tokens saved, nudges and fallbacks from `metrics.sessions`. `active_sessions` is the number of sessions open right now, which is a different value from the cumulative row count.

---

## 4. Playground

`#playground` has two tabs:

- **Post-Tool Compression & Guard v2 (Recommended)**
- **Pre-Tool Guard (Experimental)**

### Post-Tool Compression & Guard v2

Pressing a scenario chip fills the form and immediately runs `score_spans`.

Next to the chips, a **sample-log dropdown** lists every bundled sample grouped by language (Python / TypeScript / Rust / grep). Selecting one fills the form and runs `score_spans` immediately, just like a chip. All samples are original logs: a Python AssertionError, `tsc` type errors, a jest failure, `cargo build` compile errors, a `cargo test` panic and a long fully passing pytest log. The `tsc` / jest / Rust error lines are protected; warnings and successful lines are not.

1. **Large pytest log**: see how a noisy test log compresses while the traceback and `FAILED` lines stay.
2. **Noisy grep output**: only the relevant source hits survive from a large set of doc / config matches.
3. **Repeated error**: sending the same error in one session returns a Guard v2 Soft Nudge on the third run. **Run 3 times (reproduce the nudge)** does this for you, and you can watch the consecutive count (1/3 → 3/3) and reset the session.

The form accepts `intent` / `token_budget` / `source_type` / `tool_name` / `is_error`. `session_id` and `update_session` are under **Advanced options**.

After running, a **Before / After two-column comparison** appears:

- Left: the original tool output (estimated token count)
- Right: the compressed output actually sent to the LLM, with a reduction badge, processing time, protected-span highlights and a copy button
- If `advisory.recommended_nudge` exists, the **APC-safe one-line Soft Nudge** is appended

Per-span scores and the `curl` command are collapsed into `<details>`.

![Score Spans result](assets/en/14-score-spans.png)

### Pre-Tool Guard (Experimental)

A yellow alert at the top states that this is Experimental and recommends validating in Shadow Mode. Enter `proposed_action` / `target_files` / `allowed_scope` / `failed_attempts` and press **Run guard** to see the `repeat_failure` and `scope_drift` probabilities and the `BLOCK` / `ALLOW` decision. Sessions can be sent events and deleted here too. Each form shows a copyable `curl` example.

![Guard and sessions](assets/en/15-guard-session.png)

**Shadow Mode**: with `kev gui --mode shadow`, nothing is compressed, blocked or nudged; the server only logs what it would have done. Results carry a `mode: shadow` badge and no nudge is returned. Start production rollouts in shadow.

Clip:

![Playground tab](../assets/gui-3-inference.gif)

---

## 5. Integrate (`#integrate`)

Copyable snippets that reflect the running server's `base_url`, switchable by tab.

- **Claude Code**: register the Post-Tool Guard v2 (Soft Nudge) hook with `kev init claude-code --base-url <url>`, then check the connection and serving state with `kev status`. Your existing settings are preserved, and Fail-Open keeps Claude Code running even if the server stops.
- **Python (`KevClient`)**: the minimal Fail-Open client for any Python agent.
- **HTTP / curl**: minimal `health` / `metrics` / `score_spans` calls.

```bash
uv run kev init claude-code --base-url http://127.0.0.1:8081
uv run kev status
```

**API endpoints** lists all six endpoints, including `/v1/kev/metrics`, each with a copy button. There are also links to Swagger UI (`/docs`) and `openapi.json`.

![API endpoints](assets/en/16-api-endpoints.png)

---

## 6. Datasets (Lab)

> **Tip**: for inference alone the official preset is enough, so no dataset is needed.

The **Datasets** screen shows the list first; **+ Create dataset** opens the creation panel. There are three ways to create a dataset:

| Method | What it does | Good for |
| :--- | :--- | :--- |
| **Synthetic** | Generates test logs, grep outputs and guard examples | Trying things out, this tutorial |
| **Upload traces** | Extracts training data from agent run records (`AgentTraceRecord` JSONL) | Training on your own agent's data |
| **Public SWE corpus** | Builds from Hugging Face datasets such as `SWE-bench/SWE-smith-trajectories` | Serious training |

### Sample traces (startup)

The **Upload traces** tab has **Download sample JSONL** and **Try now with sample data**. The
samples cover Python / TypeScript / Rust (three tasks each) and can be extracted as-is; the
minimal `AgentTraceRecord` shape is collapsed under **Minimal AgentTraceRecord example**.

```bash
uv run kev sample-traces --out /tmp/sample_traces.jsonl
uv run kev extract --traces /tmp/sample_traces.jsonl --out-dir artifacts/datasets/sample
```

**Try now with sample data** fetches `GET /ui/api/datasets/sample-traces` and uploads the
response to the regular trace endpoint as `sample-001`, `sample-002`, ... (double clicks are
ignored while the upload runs).

Get data in three stages: (1) sample / synthetic data to check the pipeline, (2) the public
SWE corpus for practical training, (3) `git replay` to adapt to your own repository.

Create synthetic data: enter `tutorial-syn` as the dataset name and press **Generate synthetic data**.

![Synthetic data form](assets/en/02-data-synthetic-form.png)

The job finishes in a few seconds and the dataset appears in the list. Click its row to open the parameters and a preview of its records in the right-hand drawer (an opened row is hard to miss).

![Dataset details](assets/en/03-data-detail.png)

The public SWE corpus form lets you set the number of resolved / unresolved trajectories and repositories to hold out from training.

![Public SWE corpus form](assets/en/04-data-corpus-form.png)

There are two dataset layouts:

- **flat**: datasets built from synthetic data or traces. One split (`(flat)`) containing train / val / test.
- **corpus**: datasets built from the public SWE corpus, with two splits that divide the data differently:
  - `repo_stratified_task_split`: split by task. Tasks from the same repository can appear in both train and val/test.
  - `unseen_repo_split`: split by repository. val/test only contain repositories never seen in training, which is better for checking generalization.

> [!NOTE]
> Datasets created by the CLI (`kev extract`, `kev corpus build`) under `workspace/datasets/<name>/` also show up automatically. `git replay` (`kev corpus build --replay-repo ...`), which actually runs tests in a local repository, is CLI-only for safety.

Clip:

![Data tab](../assets/gui-1-data.gif)

---

## 7. Train (Lab)

Press **Train on this data** in the dataset drawer, or open the **Train** screen.

To avoid confusion with model presets, the training YAML is called a **training template (YAML)** (it is not an official preset).

| Training template | Backbone | Use |
| :--- | :--- | :--- |
| `train_default.yaml` | dummy (`dummy-hash-64`) | Smoke testing. Finishes in seconds, no download |
| `preset_qwen3_0.6b.yaml` | `Qwen/Qwen3-0.6B-Base` | Practical model. Light enough to train on Apple Silicon |
| `preset_qwen3.5_0.8b.yaml` / `preset_qwen3.5_4b.yaml` | Qwen3.5 family | Larger models, for GPUs (e.g. Colab) |

Selecting a Qwen template shows a note that the first run downloads the backbone and extracts features.

![Selecting a Qwen template](assets/en/05-train-preset-qwen.png)

This tutorial uses `train_default.yaml`. Enter `tutorial-dummy` as the model name and `3` epochs.

- The front form only holds **output model name, dataset / split, training template, and after-training calibrate / evaluate**.
- **Advanced overrides (hyperparameters)** is collapsed into `<details>` (epochs / backend / learning_rate / micro_batch_size / seed). Empty fields use the template's values.
- **Inspect the template YAML** is also collapsed into `<details>`.

![Training form](assets/en/06-train-form.png)

Press **Start training**. "Progress" shows the loss curve and the evaluation results.

![Training progress and evaluation](assets/en/07-train-progress.png)

**Reading the loss curve**: training is going well when both `train_loss` (training data) and `val_loss` (validation data) go down. If `train_loss` keeps falling while `val_loss` starts rising, the model is overfitting (use fewer epochs or more data).

**Checking and cancelling jobs**: the **Jobs** screen shows per-step status, the exact `kev` commands that ran, and the stdout / stderr logs. **Cancel** stops a running job. Train / calibrate / evaluate / bench jobs run one at a time to avoid GPU contention.

![Job details](assets/en/08-jobs-detail.png)

Clip:

![Train tab](../assets/gui-2-train.gif)

---

## 8. Models (`#models`)

Official presets and workspace models live in **one deduplicated list**. Filter chips switch between **All**, **Official presets** and **Local / Imported**.

Above the list are the **Inference backend** selector (`auto` / `mlx` / `torch`), **Return to heuristic** (releases the loaded model), and **+ Import weights (Colab etc.)**.

- State and action share one "Status / Actions" column: `Serving` / `Pulling…` / `Ready` (**Use**) / `Not downloaded` (**Pull**).
- The "Evaluation metrics" column shows `recall_at_budget` / `guard_f1` / `guard_fpr` / `span_ece` for side-by-side comparison.
- Workspace models that are training, failed or incomplete show their status (`training` / `failed` / `incomplete`) and never a Pull button. Only not-downloaded official presets can be pulled.
- **While a model switch is in progress, every Use button is disabled** so it cannot be double-clicked.
- Pulling shows an inline progress banner with elapsed time and a link to the job; switching shows elapsed time only. A failed background load shows an error banner with `serving.switch.error`.
- Clicking a row opens the **right slide-in details drawer**: model metadata, head temperature / recommended thresholds, the loss curve, eval / calibration / bench results, training-template assignment and deletion.
- Clicking a not-downloaded official preset shows its catalog information and a Pull button in the drawer, without calling the model detail endpoint.

Press **Use** in the row (or in the drawer) to switch the serving model. The selected backend is used for the switch. Here we choose the official preset `commandkev-multilang-v0.1/qwen3-0.6b`.

![Switch confirmation](assets/en/12-inference-switch-confirm.png)

About switching:

- While switching, requests are answered by the heuristic fallback (Fail-Open, `fallback_reason: "switching"`). The API never goes down.
- The old model is released before the new one is loaded, so memory is not used twice.
- All sessions are reset on switch.
- **Return to heuristic** releases the loaded model and returns to the heuristic backend (all sessions are reset).

![Serving model](assets/en/13-inference-model.png)

### Evaluate and compare models

In the model drawer you can run **Calibrate**, **Evaluate** and **Bench** on another dataset or split (`val` / `test`). Press **Bench** here to measure inference latency.

![Model details](assets/en/09-model-detail.png)

Main metrics in **Evaluation (eval.json)**:

| Metric | Meaning | Better |
| :--- | :--- | :--- |
| `recall_at_budget` | How many must-keep spans (error lines etc.) were kept within the token budget | closer to 1 |
| `span_ece` | Calibration error of span probabilities (gap between predicted probability and actual accuracy) | closer to 0 |
| `guard_f1` | F1 score of the Guard decisions | closer to 1 |
| `guard_fpr` | Guard false-positive rate (share of actions blocked that should not have been) | closer to 0 |
| `latency_p50_ms` / `latency_p95_ms` | Inference latency during evaluation (median / 95th percentile) | lower |

- **Calibration (calibration.json)**: NLL and ECE before → after calibration. Lower "after" values mean probabilities are closer to actual accuracy.
- **Benchmark (bench.json)**: inference latency (p50 / p95) of `score_spans` and `guard`.
- **Comparing**: the "Evaluation metrics" column of the list puts `recall_at_budget` / `guard_f1` / `guard_fpr` / `span_ece` of all models side by side.

> [!NOTE]
> A dummy backbone trained on synthetic data scores almost perfectly. These numbers only show that the pipeline works; they are not real accuracy.

### Import a model trained on Colab

Weights trained on Google Colab or elsewhere are registered from the modal opened by **+ Import weights (Colab etc.)** at the top right of the Models screen (see the [Colab guide](../colab_training.md), Japanese, for training on Colab).

1. Choose `model.safetensors` and `model.head_meta.json` (required). Adding `train_log.jsonl` / `eval.json` / `calibration.json` shows the loss curve and results as well.
2. The `head_meta` summary (backbone, dimensions, heads) appears, and a training template with a matching backbone is selected automatically ("✓ backbone match").
3. Enter a model name and press **Import**.

![Import form](assets/en/10-import-form.png)

The import validates the following and shows an error instead of registering the model if anything is wrong:

- format and version of `head_meta.json`
- the SHA-256 of `model.safetensors` matches the one recorded in `head_meta` (mixing up the pre-calibration `best.safetensors` fails here)
- tensor names, shapes and values (no NaN / infinity)
- if a training template is assigned, backbone and dimensions match

The imported model appears in the list marked "imported: colab". With a training template assigned, you can also calibrate / evaluate / bench it locally.

![Model list](assets/en/11-models-list.png)

> [!TIP]
> This tutorial uses the files of the model trained in section 7 in place of real Colab outputs.

---

## 9. Use it as an API

There are six endpoints (the **Integrate** screen shows the same list with copy buttons):

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `POST` | `/v1/kev/score_spans` | Tool output compression and Guard v2 (pass `tool_name` / `is_error` / `session_id`) |
| `POST` | `/v1/kev/guard` | Pre-tool check (Experimental) |
| `POST` | `/v1/kev/sessions/{id}/events` | Record a session event |
| `DELETE` | `/v1/kev/sessions/{id}` | Delete a session |
| `GET` | `/v1/kev/health` | Health check (model, mode, heads) |
| `GET` | `/v1/kev/metrics` | Request counts, latency, compression, Soft Nudge counts, ... |

```bash
curl -s http://127.0.0.1:8081/v1/kev/health
curl -s http://127.0.0.1:8081/v1/kev/metrics
curl -sS -X POST http://127.0.0.1:8081/v1/kev/score_spans \
  -H 'content-type: application/json' \
  -d '{"intent":"Fix the failing test","raw_text":"FAILED tests/test_calc.py::test_divide","source_type":"test_log","token_budget":200,"tool_name":"bash","is_error":true}'
```

**Swagger UI** (http://127.0.0.1:8081/docs) shows each endpoint's request and response and lets you call them in place.

![Swagger UI](assets/en/17-swagger.png)

To wire CommandKev into your own agent (Python client, sample agent loop, Claude Code hooks, moving from Shadow Mode to production), see the [AI agent integration guide](../agent_integration.en.md).

---

## 10. Troubleshooting

| Symptom | Check |
| :--- | :--- |
| Inference results show `Fail-Open` | A model switch is in progress (`switching`), or the response exceeded `timeout_ms` (default 300 ms). Wait for the switch to finish; check that no training job runs at the same time |
| First training / inference is very slow | The Qwen backbone is being downloaded for the first time. Follow the progress in the job log |
| Actions fail with `403` | The GUI checks the `Host` header and `Origin`. If you access it by a name other than `127.0.0.1` / `localhost`, start it with `--allow-host <name>` |
| A job ends as `failed` | Open the job in the Jobs screen and read the end of the `stderr` log. The executed commands are shown, so you can reproduce it with the CLI |
| Home KPIs stay at "—" | There are no requests yet, or the metrics fetch failed. Run the Playground or check `curl http://127.0.0.1:8081/v1/kev/metrics`. Even under `heuristic`, measured values appear once requests exist |
| Presets missing from the model list | Check that `kev pull qwen3-0.6b` was run. Start with `kev gui --model preset:qwen3-0.6b`, or point `--presets-dir` at the preset folder |
| Import fails with a SHA-256 error | Make sure `model.safetensors` and `model.head_meta.json` come from the same (calibrated) run. `best.safetensors` cannot be used |

---

## 11. Security notes

- The GUI has **no authentication**. By default it only listens on `127.0.0.1` (your own machine).
- **Do not expose it publicly.** If you bind it with `--host 0.0.0.0` or similar, anyone who can reach it can run jobs and delete models (a warning is printed at startup).
- Mutating requests are only accepted when the `Host` header is loopback (or a name allowed with `--allow-host`) and the `Origin` matches (CSRF / DNS-rebinding protection).
- Uploads and file access are confined to the workspace.
- `git replay` (`kev corpus build --replay-repo`), which actually runs tests in a local repository, cannot be started from the GUI (CLI-only).

---

## Appendix: regenerating the screenshots

All screenshots can be regenerated with `scripts/capture_gui_tutorial.py` (Playwright with Google Chrome). See the comment at the top of the script for usage.
