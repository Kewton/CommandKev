# Train on Google Colab

[日本語](colab_training.ja.md) | [Train a model (Mac / NVIDIA GPU)](training.en.md)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kewton/CommandKev/blob/main/notebooks/colab_quickstart.ipynb)

This guide trains the CommandKev adapter and heads on a Google Colab NVIDIA GPU runtime (free **T4**, **L4**, **A100**) and brings the calibrated weights back to your machine. You carry back only a few MB of adapter and heads; the backbone is fetched automatically from Hugging Face by the local Kev. Weights trained with PyTorch load in Mac (MLX) without conversion.

> [!NOTE]
> The Colab-specific Python code on this page (environment variables, config extraction, `serve_config.yaml` creation and zip packaging) was run with the Drive paths replaced by a temporary directory and without network access. The quickstart notebook was run on a Colab T4 with the sample data and `preset_qwen3_0.6b.yaml`: inference, training, and inference with the trained weights. Running the steps on this page one by one on Colab, L4 / A100 and the other templates are not verified. Time and memory numbers without a measured source are labelled as guides.

## What this guide covers

- To try it in one click, use [`notebooks/colab_quickstart.ipynb`](../notebooks/colab_quickstart.ipynb). Its forms run Part 1 (inference with bundled samples) → Part 2 (train, calibrate, eval on sample data) → Part 3 (inference with the trained weights) → Part 4 (verify and download the weights, optional) end to end.
- This page is the reference for settings, Google Drive layout, carrying weights back, and troubleshooting.
- For training locally on Mac or an NVIDIA GPU, see [Train a model](training.en.md).

## 1. Overall flow

1. Prepare training data and put it on Google Drive (create it locally and upload it, or create it inside Colab with `kev extract` / `kev corpus build`).
2. Install CommandKev in Colab with the `train` extra, reusing the CUDA PyTorch that Colab already has. The `server` extra is not needed.
3. Run `kev train` → `kev calibrate` → (optionally) `kev eval`, and save the results to Drive.
4. Download `model.safetensors`, `model.head_meta.json` and `serve_config.yaml`.
5. Use them locally: **+ Import weights (Colab etc.)** in the GUI, or `kev up --weights ... --config ...` (`kev serve` works the same way).

## 2. GPU and dtype

CommandKev picks the dtype from the CUDA device Compute Capability (`major >= 8`) and `torch.cuda.is_bf16_supported(including_emulation=False)`. On a GPU without native `bf16` such as the T4, it falls back to `float16` / `float32` without crashing.

| Colab GPU | VRAM | Compute Capability | Suggested template and `backbone.micro_batch_size` guide |
| :--- | :---: | :---: | :--- |
| **T4 (free tier)** | 15 GB | 7.5 (Turing) | `preset_qwen3_0.6b.yaml` / `preset_qwen3.5_0.8b.yaml` (`backbone.micro_batch_size: 16`), `preset_qwen3.5_4b.yaml` (`backbone.micro_batch_size: 4–8`) |
| **L4** | 24 GB | 8.9 (Ada) | All templates are comfortable (`preset_qwen3.5_4b.yaml`: `backbone.micro_batch_size: 16–24`) |
| **A100** | 40 / 80 GB | 8.0 (Ampere) | All templates are fast (`backbone.micro_batch_size: 24–32`) |

The backbone stays frozen, so most GPU memory goes to the backbone. The adapter and heads are a few MB. Saved `.safetensors` files are always `float32`. If memory is short, lower `backbone.micro_batch_size` in the YAML.

### Choosing the GPU

The quickstart notebook sets `metadata.accelerator`, so Colab opens it on a T4. If it was not selected, choose **Runtime → Change runtime type → Hardware accelerator: T4 GPU** and run it again. This setting does not apply to a scratch notebook opened by `colab-mcp`.

### Spotting a CPU run

- `gpu_report()` in the environment cell prints `No CUDA GPU detected`.
- The notebook raises before the real-model steps (Part 1 `preset`, Part 2 and Part 3 with a real backbone) and prints how to switch to a GPU and how to continue on the CPU. Only `CONTINUE_ON_CPU` (default off) lets a CPU run finish; one request takes tens of seconds.
- `fallback_used=True` is not a real-model result. `fallback_reason` is `timeout` when the deadline was hit and `semaphore_timeout` when an earlier request was still using the model; the guidance also says whether a GPU is present.
- Only the server the notebook starts gets `timeout_ms=120000`. The `serve_config.yaml` you carry back and the `kev serve` default stay at 300 ms.

## 3. Drive and environment variables

A Colab runtime loses `/content` on idle disconnect or the time limit. Keep **the model cache on the fast local SSD and the data, Feature Cache, checkpoints and logs on Google Drive**.

**Important:** `export` in a `!` or `%%bash` cell does not persist to the next cell. Set environment variables in a Python cell with `os.environ[...]`. Later `%%bash` cells inherit them.

First, mount Drive in a Python cell.

```python
from google.colab import drive

drive.mount("/content/drive")
```

Then set the paths in a Python cell. `RUN_DIR` and `CACHE_FILE` are the same ones used later in "Carry the weights back".

<!-- colab-settings -->
```python
import os
from pathlib import Path

drive_root = Path(os.environ.get("KEV_DRIVE_ROOT", "/content/drive/MyDrive/commandkev"))
os.environ["KEV_DRIVE_ROOT"] = str(drive_root)
os.environ["HF_HOME"] = os.environ.get("HF_HOME", "/content/.cache/huggingface")
os.environ["KEV_CONFIGS_DIR"] = os.environ.get("KEV_CONFIGS_DIR", "/content/configs")
os.environ["RUN_DIR"] = str(drive_root / "runs" / "qwen3_0.6b_run")
os.environ["CACHE_FILE"] = str(drive_root / "cache" / "qwen3_0.6b_features.npz")
for path in (drive_root / "data", drive_root / "cache", Path(os.environ["HF_HOME"])):
    path.mkdir(parents=True, exist_ok=True)
```

For gated models or rate limits, read a Hugging Face token from Colab Secrets (Python cell).

```python
import os

from google.colab import userdata

os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
```

## 4. Install

Keep Colab and your local CommandKev on the **same version**. Different weight metadata formats (`schema_version`) cannot be loaded. This guide writes the version as `<version>`; replace it with your local version.

### From PyPI (recommended)

Do not install the `torch` extra, which would overwrite Colab's CUDA PyTorch. Install only the `train` extra (`server` is not needed). Run the next block in a `%%bash` cell.

```bash
pip install 'commandkev[train]==<version>'
kev --help
```

Extract the settings into `/content/configs` (Python cell).

<!-- colab-extract-configs -->
```python
import os
from importlib.resources import files
from pathlib import Path

configs_dir = Path(os.environ["KEV_CONFIGS_DIR"])
configs_dir.mkdir(parents=True, exist_ok=True)
bundled = files("commandkev.resources.configs")
for name in (
    "train_default.yaml",
    "preset_qwen3_0.6b.yaml",
    "preset_qwen3.5_0.8b.yaml",
    "preset_qwen3.5_4b.yaml",
):
    (configs_dir / name).write_text(
        bundled.joinpath(name).read_text(encoding="utf-8"), encoding="utf-8"
    )
```

### From a git clone

Use the matching tag. Run the next block in a `%%bash` cell.

```bash
git clone --branch v<version> https://github.com/Kewton/CommandKev.git
cd /content/CommandKev
pip install -e '.[train]'
kev --help
```

With a `git clone`, the settings live in `./configs` at the repository root. Set `os.environ["KEV_CONFIGS_DIR"] = "/content/CommandKev/configs"` in the Python settings cell.

Right after `pip install -e`, the running IPython kernel has not loaded the new `.pth`, so `import commandkev` in the same kernel can raise `ModuleNotFoundError`. Restart the runtime and re-run the settings cell.

Confirm that the GPU is visible (`%%bash` cell).

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

## 5. Prepare training data

For a smoke test, create synthetic data inside Colab (`%%bash` cell).

```bash
kev extract --synthetic 24 --out-dir "$KEV_DRIVE_ROOT/data/smoke" --val-ratio 0.25 --group-key task_id
```

For your own traces, pass the `kev extract` `--out-dir` as `--data-dir`.

```bash
kev extract --traces "$KEV_DRIVE_ROOT/data/traces.jsonl" --out-dir "$KEV_DRIVE_ROOT/data/my_traces" --val-ratio 0.25 --group-key task_id
```

To build the public SWE corpus (`%%bash` cell), it uses `datasets` from the `train` extra.

```bash
kev corpus build --out-dir "$KEV_DRIVE_ROOT/data/corpus" --public-swe-resolved 200 --public-swe-unresolved 100
```

`kev corpus build` writes `repo_stratified_task_split/` and `unseen_repo_split/` under `--out-dir`. Pass the **split directory** as the training `--data-dir`. Passing the parent directory succeeds on zero examples instead of failing.

- `repo_stratified_task_split/`: task-level train / val / test split
- `unseen_repo_split/`: repository-level split (val / test use repositories unseen in training)

## 6. Train, calibrate and eval

First confirm that the whole path runs with `train_default.yaml` (dummy backbone). Run the next block in a `%%bash` cell.

```bash
kev train --config "$KEV_CONFIGS_DIR/train_default.yaml" --data-dir "$KEV_DRIVE_ROOT/data/smoke" --out-dir "$RUN_DIR" --feature-cache "$CACHE_FILE" --backend torch --epochs 3
kev calibrate --weights "$RUN_DIR/model.safetensors" --config "$KEV_CONFIGS_DIR/train_default.yaml" --data-dir "$KEV_DRIVE_ROOT/data/smoke" --feature-cache "$CACHE_FILE" --backend torch
kev eval --weights "$RUN_DIR/model.safetensors" --config "$KEV_CONFIGS_DIR/train_default.yaml" --data-dir "$KEV_DRIVE_ROOT/data/smoke" --feature-cache "$CACHE_FILE" --budget 500 --backend torch --result-json "$RUN_DIR/eval.json"
kev bench --config "$KEV_CONFIGS_DIR/train_default.yaml" --weights "$RUN_DIR/model.safetensors" --backend torch --num-runs 10 --num-spans 16
```

Then train a real backbone (`%%bash` cell). On a T4, start from `preset_qwen3_0.6b.yaml`. Pass `repo_stratified_task_split/` as `--data-dir`; evaluation can use `--eval-split test`.

```bash
kev train --config "$KEV_CONFIGS_DIR/preset_qwen3_0.6b.yaml" --data-dir "$KEV_DRIVE_ROOT/data/corpus/repo_stratified_task_split" --out-dir "$RUN_DIR" --feature-cache "$CACHE_FILE" --backend torch
kev calibrate --weights "$RUN_DIR/model.safetensors" --config "$KEV_CONFIGS_DIR/preset_qwen3_0.6b.yaml" --data-dir "$KEV_DRIVE_ROOT/data/corpus/repo_stratified_task_split" --feature-cache "$CACHE_FILE" --backend torch
kev eval --weights "$RUN_DIR/model.safetensors" --config "$KEV_CONFIGS_DIR/preset_qwen3_0.6b.yaml" --data-dir "$KEV_DRIVE_ROOT/data/corpus/repo_stratified_task_split" --eval-split test --budget 500 --backend torch --result-json "$RUN_DIR/eval.json"
```

Keeping `--feature-cache` on Drive lets you resume after a runtime disconnect without re-running backbone inference. `kev train` resets `train_log.jsonl` in `--out-dir` at startup, so retry with a new `--out-dir` and share only the `--feature-cache`.

By default `kev train` restores the best weights into `model.safetensors` (`restore_best`), so normally `model.safetensors` is what you carry back. To use `best.safetensors`, first run `kev calibrate --weights "$RUN_DIR/best.safetensors" ...` on Colab.

## 7. Carry the weights back

From `$RUN_DIR` on Drive, download the **files produced after calibration**. At minimum you need these two.

```text
model.safetensors
model.head_meta.json
```

On load, `weights.py` compares the `.safetensors` SHA-256 with `weights_sha256` in `head_meta.json`. Pairing `best.safetensors` with `model.head_meta.json` raises `WeightCompatibilityError`. If you use `best.safetensors`, calibrate that file and pair it with `best.head_meta.json`.

Create the serving `serve_config.yaml` in the same `$RUN_DIR` (Python cell). `RUN_DIR` is the one set in section 3.

<!-- colab-serve-config -->
```python
import os
from pathlib import Path

import yaml

from commandkev.config import load_train_config

configs_dir = Path(os.environ["KEV_CONFIGS_DIR"])
train_config_name = os.environ.get("KEV_TRAIN_CONFIG", "preset_qwen3_0.6b.yaml")
train_cfg = load_train_config(configs_dir / train_config_name)
run_dir = Path(os.environ["RUN_DIR"])
serve_config_path = run_dir / "serve_config.yaml"
serve_config_path.write_text(
    yaml.safe_dump(
        {
            "backend": "auto",
            "mode": "active",
            "backbone": train_cfg.backbone.model_dump(mode="json"),
            "adapter": train_cfg.adapter.model_dump(mode="json"),
        },
        sort_keys=False,
    ),
    encoding="utf-8",
)
```

If you trained with a different training template, set `KEV_TRAIN_CONFIG` to that YAML name (the default is `preset_qwen3_0.6b.yaml`).

Package the files into a zip (Python cell). Include `serve_config.yaml`, plus `train_log.jsonl`, `eval.json` and `calibration.json` when they exist.

<!-- colab-package-weights -->
```python
import hashlib
import os
import zipfile
from pathlib import Path

run_dir = Path(os.environ["RUN_DIR"])
export_dir = Path(os.environ["KEV_DRIVE_ROOT"]) / "exports"
export_dir.mkdir(parents=True, exist_ok=True)
zip_path = export_dir / f"{run_dir.name}.zip"

package_files = [
    run_dir / "model.safetensors",
    run_dir / "model.head_meta.json",
    run_dir / "serve_config.yaml",
]
for name in ("train_log.jsonl", "eval.json", "calibration.json"):
    candidate = run_dir / name
    if candidate.is_file():
        package_files.append(candidate)

manifest = []
for path in package_files:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest.append(f"{digest}  {path.name}")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in package_files:
        archive.write(path, arcname=path.name)
    archive.writestr("SHA256SUMS.txt", "\n".join(manifest) + "\n")
print(zip_path)
```

Finally, download it (Colab Python cell).

```python
from google.colab import files

files.download(str(zip_path))
```

On the local machine, unzip the downloaded file before using `kev up`.

## 8. Use it locally

### Import in the GUI

In the **Models** tab of `kev gui`, open **+ Import weights (Colab etc.)** and choose `model.safetensors` and `model.head_meta.json`. Assign the same training template you used on Colab (for example `preset_qwen3_0.6b.yaml`). The template whose `backbone_id` matches the `head_meta` is shown as "✓ backbone match".

### Serve from the CLI

```bash
kev up --weights model.safetensors --config serve_config.yaml --mode shadow
kev status
kev down
```

`kev serve` accepts the same settings. The `backend: auto` in `serve_config.yaml` is used, so `--backend` can be omitted.

```bash
kev serve --config serve_config.yaml --weights model.safetensors --mode shadow --port 8081
```

Mac selects MLX and an NVIDIA GPU / CPU selects PyTorch. The backbone is fetched automatically from Hugging Face on first use.

To use a backbone stored locally, keep `backbone.backbone_id` identical to training and point `backbone.model_path` at the local directory (for example `backbone_id: "Qwen/Qwen3-0.6B-Base"`, `model_path: "/path/to/models/Qwen3-0.6B-Base"`). `~` is not expanded, so use an absolute path. A different `backbone_id` raises `WeightCompatibilityError`.

Do not use `serve_default.yaml` or `serve_qwen3_0.6b.yaml` with trained weights. `serve_default.yaml` fails to load real-model weights, and `serve_qwen3_0.6b.yaml` loads but silently changes results because `backbone.max_tokens` (128) differs from training (256).

## 9. Semi-automate with colab-mcp

Register Google's [`colab-mcp`](https://github.com/googlecolab/colab-mcp) with an MCP client (Antigravity / Claude Code / Cursor) to let a local AI agent run cells and read logs on Colab.

- **Set Google Chrome as the default browser.** Fully headless runs are not possible; a logged-in Chrome is the connection source. If macOS keeps Safari as the default browser, Private Network Access (PNA) restrictions block the local WebSocket and `open_colab_browser_connection` times out.
- The user approves the `drive.mount()` OAuth prompt once in the browser.
- Notebooks opened by `colab-mcp` start on a CPU runtime. Choose T4 / L4 / A100 from the menu before training. The quickstart's `metadata.accelerator` does not apply here.
- `/content` in a scratch notebook disappears when the session ends. Always write important data and weights to Drive.

## 10. Troubleshooting

- **Training finishes on zero examples**: `--data-dir` points at the corpus parent directory. Pass `repo_stratified_task_split/` or `unseen_repo_split/`.
- **`ModuleNotFoundError` after `pip install -e`**: the running kernel has not loaded the `.pth`. Restart the runtime and re-run the settings cell.
- **The runtime disconnected**: reconnect, redo `drive.mount()` and the settings cell, and retry with the same `--feature-cache` and a new `--out-dir`.
- **`WeightCompatibilityError`**: the downloaded `model.safetensors` and `model.head_meta.json` are not a pair, or the `schema_version` differs from your local CommandKev. Match the versions and carry the two post-calibration files as a pair.
- **`backbone_id` mismatch**: when importing in the GUI, assign the same training template you used for training. For a local backbone, set `backbone.model_path` and keep `backbone_id` unchanged.
- **`bf16` warnings**: normal on a T4; it falls back to `float16` / `float32`.
- **No GPU and `fallback_used=True`**: the runtime is a CPU. Choose **Runtime → Change runtime type → T4 GPU**; the runtime restarts, so **run the notebook from the first cell again**. With `CONTINUE_ON_CPU` off the notebook stops with an exception before the real-model step (before `fallback_used=True`) and prints how to switch. Turn on `CONTINUE_ON_CPU` only to stay on the CPU (one request takes tens of seconds). `fallback_reason=timeout` means the deadline was hit; `semaphore_timeout` means an earlier request was still using the model. `kev logs` names the cause in its last lines.
- **Out of disk**: `uv sync` downloads a separate CUDA PyTorch. `pip install 'commandkev[train]==<version>'` in this guide reuses Colab's PyTorch and downloads no extra torch.
