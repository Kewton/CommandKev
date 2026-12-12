# GUI Tutorial (`kev gui`)

English | [日本語](gui.ja.md)

This tutorial walks through the browser GUI (`kev gui`) end to end: creating data, training and evaluating, importing a model trained elsewhere, trying inference, and calling the API. Starting from a fresh clone and an empty workspace, you can reproduce every step as written.

- Screenshots were taken with the English UI (the Japanese tutorial uses the Japanese UI).
- The short clips (GIFs) are shared by both tutorials and were recorded with the English UI.
- Time: about 15 minutes, not counting the preset download (training uses a dummy backbone and finishes in seconds).

---

## 1. Introduction

What the GUI does:

| Tab | What you can do |
| :--- | :--- |
| **Data** | Create datasets (synthetic, uploaded traces, public SWE corpus), list, preview and delete them |
| **Train** | Train with a dataset and a config preset. Train → calibrate → evaluate runs as one job, with a live loss curve |
| **Jobs** | Running and finished jobs, per-step status, the executed `kev` commands, logs, cancel |
| **Models** | Model details (heads, loss curve, eval / calibration / bench results), run calibrate / eval / bench, import weights trained elsewhere (e.g. Google Colab) |
| **Inference** | Switch the serving model, try Score Spans and Guard, sessions, `curl` examples, list of API endpoints |

Overall flow:

```text
 Data ──▶ Train ──▶ Eval / calibrate / bench ──▶ Use for inference ──▶ API (/v1/kev/*)
 (Data)    (Train)      (Models)                    (Inference)          called by your agent
                          ▲
      weights trained on Colab etc. ── import (Models)
```

The GUI serves the management UI (`/ui/`) and the inference API (`/v1/kev/*`) from **one process**. The model you select in the GUI is exactly the one the API uses.

---

## 2. Install and start

```bash
git clone https://github.com/Kewton/CommandKev.git && cd CommandKev
uv sync --extra mlx --extra torch --extra server   # not on Apple Silicon: --extra torch --extra server

# Official preset used for inference (qwen3-0.6b); SHA-256 verified
uv run kev pull qwen3-0.6b

uv run kev gui            # open http://127.0.0.1:8081/ui/ in a browser
```

Presets saved by `kev pull` (`~/.cache/commandkev/presets/`) show up in the model list automatically when `kev gui` starts. To start with the preset already loaded for inference (downloaded automatically if missing):

```bash
uv run kev gui --model preset:qwen3-0.6b
```

Main options:

| Option | Default | Description |
| :--- | :--- | :--- |
| `--workspace` | `./workspace` | Folder for datasets, models and jobs |
| `--port` / `--host` | `8081` / `127.0.0.1` | Port and address to listen on |
| `--model` | none (heuristic) | Model to serve at startup (a workspace model name or `preset:<name>`) |
| `--backend` | `auto` | Inference backend for `--model` (`auto` / `mlx` / `torch`) |
| `--mode` | `active` | `active` or `shadow` (see [section 7](#7-try-inference)) |
| `--presets-dir` | none (`./artifacts/presets`, then the `kev pull` cache) | Read-only preset dirs, searched in order: the given dir first, then the `kev pull` cache |
| `--configs-dir` | `./configs`, else the package-bundled presets | Location of training config presets (YAML) |
| `--allow-host` | none | Extra accepted `Host` header (repeatable; see [section 10](#10-security-notes)) |

**Official presets**: instead of `kev pull`, press **Pull** in the **Official presets** panel of the **Models** tab to download one (SHA-256 verified). Training config presets (YAML) use `./configs` unless `--configs-dir` is given; when that directory does not exist, the package-bundled presets are used.

**Language**: switch between "日本語 / EN" in the top-right menu. The first visit follows the browser language.

![Right after start](assets/en/01-start.png)

The header shows the serving model (`heuristic` right after start), the version and the workspace folder name.

---

## 3. Prepare data

**Data** → "Create dataset" offers three ways to create a dataset:

| Method | What it does | Good for |
| :--- | :--- | :--- |
| **Synthetic** | Generates test logs, grep outputs and guard examples | Trying things out, this tutorial |
| **Upload traces** | Extracts training data from agent run records (`AgentTraceRecord` JSONL) | Training on your own agent's data |
| **Public SWE corpus** | Builds from Hugging Face datasets such as `SWE-bench/SWE-smith-trajectories` | Serious training |

Create synthetic data: enter `tutorial-syn` as the dataset name and press **Generate synthetic data**.

![Synthetic data form](assets/en/02-data-synthetic-form.png)

The job finishes in a few seconds and the dataset appears in the list. Click its row to see the parameters and a preview of its records (pick a split and a file).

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

## 4. Train

Press **Train on this data** in the dataset details, or open the **Train** tab.

Choosing a **config preset**:

| Preset | Backbone | Use |
| :--- | :--- | :--- |
| `train_default.yaml` | dummy (`dummy-hash-64`) | Smoke testing. Finishes in seconds, no download |
| `preset_qwen3_0.6b.yaml` | `Qwen/Qwen3-0.6B-Base` | Practical model. Light enough to train on Apple Silicon |
| `preset_qwen3.5_0.8b.yaml` / `preset_qwen3.5_4b.yaml` | Qwen3.5 family | Larger models, for GPUs (e.g. Colab) |

Selecting a Qwen preset shows a note that the first run downloads the backbone and extracts features.

![Selecting a Qwen preset](assets/en/05-train-preset-qwen.png)

This tutorial uses `train_default.yaml`. Enter `tutorial-dummy` as the model name and `3` epochs.

- **Overrides** (epochs / backend / learning_rate / micro_batch_size / seed): empty fields use the preset's values.
- With **Calibrate** and **Evaluate** checked under "After training", train → calibrate → evaluate runs as one job.

![Training form](assets/en/06-train-form.png)

Press **Start training**. "Progress" shows the loss curve and the evaluation results.

![Training progress and evaluation](assets/en/07-train-progress.png)

**Reading the loss curve**: training is going well when both `train_loss` (training data) and `val_loss` (validation data) go down. If `train_loss` keeps falling while `val_loss` starts rising, the model is overfitting (use fewer epochs or more data).

**Checking and cancelling jobs**: the **Jobs** tab shows per-step status, the exact `kev` commands that ran, and the stdout / stderr logs. **Cancel** stops a running job. Train / calibrate / evaluate / bench jobs run one at a time to avoid GPU contention.

![Job details](assets/en/08-jobs-detail.png)

Clip:

![Train tab](../assets/gui-2-train.gif)

---

## 5. Evaluate and compare models

Click `tutorial-dummy` in the **Models** tab. Under "Actions" you can run **Calibrate**, **Evaluate** and **Bench** on another dataset or split (`val` / `test`). Press **Bench** here to measure inference latency.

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
- **Comparing**: the "Key metrics" column of the list puts `recall_at_budget` / `guard_f1` / `guard_fpr` / `span_ece` of all models side by side.

> [!NOTE]
> A dummy backbone trained on synthetic data scores almost perfectly. These numbers only show that the pipeline works; they are not real accuracy.

---

## 6. Import a model trained on Colab

Weights trained on Google Colab or elsewhere can be registered from "Import a model" at the bottom of the Models tab (see the [Colab guide](../colab_training.md), Japanese, for training on Colab).

1. Choose `model.safetensors` and `model.head_meta.json` (required). Adding `train_log.jsonl` / `eval.json` / `calibration.json` shows the loss curve and results as well.
2. The `head_meta` summary (backbone, dimensions, heads) appears, and a training config with a matching backbone is selected automatically ("✓ backbone match").
3. Enter a model name and press **Import**.

![Import form](assets/en/10-import-form.png)

The import validates the following and shows an error instead of registering the model if anything is wrong:

- format and version of `head_meta.json`
- the SHA-256 of `model.safetensors` matches the one recorded in `head_meta` (mixing up the pre-calibration `best.safetensors` fails here)
- tensor names, shapes and values (no NaN / infinity)
- if a training config is assigned, backbone and dimensions match

The imported model appears in the list marked "imported: colab". With a training config assigned, you can also calibrate / evaluate / bench it locally.

![Model list](assets/en/11-models-list.png)

> [!TIP]
> This tutorial uses the files of the model trained in section 4 in place of real Colab outputs.

---

## 7. Try inference

In the **Inference** tab, pick the serving model and press **Switch**. Choose the official preset `commandkev-multilang-v0.1/qwen3-0.6b`.

![Switch confirmation](assets/en/12-inference-switch-confirm.png)

About switching:

- While switching, requests are answered by the heuristic fallback (Fail-Open, `fallback_reason: "switching"`). The API never goes down.
- The old model is released before the new one is loaded, so memory is not used twice.
- All sessions are reset on switch.

![Serving model](assets/en/13-inference-model.png)

### Score Spans (tool output compression)

Paste a test log or similar and press **Run score_spans**. You get an importance score per span (group of lines) and the spans kept within the token budget:

- **protected**: spans that are always kept, such as Traceback and `FAILED` lines
- **selected / dropped**: spans kept / dropped within the token budget
- `calibrated_prob`: calibrated probability that the span matters
- badges: backend used, whether Fail-Open happened, mode (`active` / `shadow`), latency

![Score Spans result](assets/en/14-score-spans.png)

### Guard (pre-tool check, Experimental)

**Run guard** scores an action that is about to run (`proposed_action`) for repeating the same failure (`repeat_failure`) and drifting out of the task scope (`scope_drift`), and returns `BLOCK` above the thresholds.

> [!WARNING]
> This playground exercises the **pre-tool `GuardHead` (Experimental)**. With the v0.1 presets its decisions are unstable on short, hand-written inputs like these. In the example below it returns `BLOCK` for `scope_drift` even though the test run is within scope. It is not recommended for production.
>
> The production-ready **Post-Tool Stateful Guard v2** (detects the same error repeating, or exploration without edits, and returns a one-line Soft Nudge) is called after tools run. See the [AI agent integration guide](../agent_integration.en.md).

"Sessions" sends events (`failure` / `edit` / `bash_ok` / `read_only` ...) to a session and shows the `advisory` (Guard v2's decision) in the response. Sending the same `failure` three times returns a `recommended_nudge` (in `active` mode).

![Guard and sessions](assets/en/15-guard-session.png)

Each form shows a `curl` example of the same request below it, ready to copy into a terminal.

**Shadow Mode**: with `kev gui --mode shadow`, nothing is compressed, blocked or nudged; the server only logs what it would have done, and results carry a `mode: shadow` badge. Start production rollouts in shadow.

Clip:

![Inference tab](../assets/gui-3-inference.gif)

---

## 8. Use it as an API

"API endpoints" at the bottom of the Inference tab lists the available endpoints.

![API endpoints](assets/en/16-api-endpoints.png)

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
```

**Swagger UI** (http://127.0.0.1:8081/docs) shows each endpoint's request and response and lets you call them in place.

![Swagger UI](assets/en/17-swagger.png)

To wire CommandKev into your own agent (Python client, sample agent loop, Claude Code hooks, moving from Shadow Mode to production), see the [AI agent integration guide](../agent_integration.en.md).

---

## 9. Troubleshooting

| Symptom | Check |
| :--- | :--- |
| Inference results show `Fail-Open` | A model switch is in progress (`switching`), or the response exceeded `timeout_ms` (default 300 ms). Wait for the switch to finish; check that no training job runs at the same time |
| First training / inference is very slow | The Qwen backbone is being downloaded for the first time. Follow the progress in the job log |
| Actions fail with `403` | The GUI checks the `Host` header and `Origin`. If you access it by a name other than `127.0.0.1` / `localhost`, start it with `--allow-host <name>` |
| A job ends as `failed` | Open the job in the Jobs tab and read the end of the `stderr` log. The executed commands are shown, so you can reproduce it with the CLI |
| Presets missing from the model list | Check that `kev pull qwen3-0.6b` was run. Start with `kev gui --model preset:qwen3-0.6b`, or point `--presets-dir` at the preset folder |
| Import fails with a SHA-256 error | Make sure `model.safetensors` and `model.head_meta.json` come from the same (calibrated) run. `best.safetensors` cannot be used |

---

## 10. Security notes

- The GUI has **no authentication**. By default it only listens on `127.0.0.1` (your own machine).
- **Do not expose it publicly.** If you bind it with `--host 0.0.0.0` or similar, anyone who can reach it can run jobs and delete models (a warning is printed at startup).
- Mutating requests are only accepted when the `Host` header is loopback (or a name allowed with `--allow-host`) and the `Origin` matches (CSRF / DNS-rebinding protection).
- Uploads and file access are confined to the workspace.
- `git replay` (`kev corpus build --replay-repo`), which actually runs tests in a local repository, cannot be started from the GUI (CLI-only).

---

## Appendix: regenerating the screenshots

All screenshots can be regenerated with `scripts/capture_gui_tutorial.py` (Playwright with Google Chrome). See the comment at the top of the script for usage.
