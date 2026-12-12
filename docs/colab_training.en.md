# Train on Google Colab

[日本語](colab_training.ja.md)・[Train a model (Mac / NVIDIA GPU)](training.en.md)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kewton/CommandKev/blob/main/notebooks/colab_quickstart.ipynb)

This guide trains the CommandKev adapter and heads on a Google Colab NVIDIA GPU runtime (free **T4**, **L4**, **A100**) and brings the calibrated weights back to your machine. You carry back only a few MB of adapter and heads; the backbone is fetched automatically from Hugging Face by the local Kev. Weights trained with PyTorch load in Mac (MLX) without conversion.

> [!NOTE]
> This page assumes a real Colab runtime. Run the notebook once on your runtime to confirm it end to end before relying on it. Time and memory numbers without a measured source are labelled as guides.

## What this guide covers

- To try it in one click, use [`notebooks/colab_quickstart.ipynb`](../notebooks/colab_quickstart.ipynb). Its forms run Part 1 (try the official preset) → Part 2 (train, calibrate, eval) → Part 3 (verify and download the weights) end to end.
- This page is the reference for settings, Google Drive layout, carrying weights back, and troubleshooting.
- For training locally on Mac or an NVIDIA GPU, see [Train a model](training.en.md).

## 1. Overall flow

1. Prepare training data and put it on Google Drive (create it locally and upload it, or create it inside Colab with `kev extract` / `kev corpus build`).
2. Install CommandKev in Colab with the `train` extra, reusing the CUDA PyTorch that Colab already has. The `server` extra is not needed.
3. Run `kev train` → `kev calibrate` → (optionally) `kev eval`, and save the results to Drive.
4. Download the `model.safetensors` and `model.head_meta.json` produced after calibration.
5. Use them locally: **+ Import weights (Colab etc.)** in the GUI, or `kev up --weights ... --config ...` (`kev serve` works the same way).

## 2. GPU and dtype

CommandKev picks the dtype from the CUDA device Compute Capability (`major >= 8`) and `torch.cuda.is_bf16_supported(including_emulation=False)`. On a GPU without native `bf16` such as the T4, it falls back to `float16` / `float32` without crashing.

| Colab GPU | VRAM | Compute Capability | Suggested template and `micro_batch_size` guide |
| :--- | :---: | :---: | :--- |
| **T4 (free tier)** | 15 GB | 7.5 (Turing) | `preset_qwen3_0.6b.yaml` / `preset_qwen3.5_0.8b.yaml` (`micro_batch_size: 16`), `preset_qwen3.5_4b.yaml` (`micro_batch_size: 4–8`) |
| **L4** | 24 GB | 8.9 (Ada) | All templates are comfortable (`preset_qwen3.5_4b.yaml`: `micro_batch_size: 16–24`) |
| **A100** | 40 / 80 GB | 8.0 (Ampere) | All templates are fast (`micro_batch_size: 24–32`) |

The backbone stays frozen, so most GPU memory goes to the backbone. The adapter and heads are a few MB. Saved `.safetensors` files are always `float32`.

## 3. Google Drive and matching versions

A Colab runtime loses `/content` on idle disconnect or the time limit. Keep **the model cache on the fast local SSD and the data, Feature Cache, checkpoints and logs on Google Drive**.

```python
from google.colab import drive

drive.mount("/content/drive")
```

```bash
export KEV_DRIVE_ROOT="/content/drive/MyDrive/commandkev"
mkdir -p "$KEV_DRIVE_ROOT/data" "$KEV_DRIVE_ROOT/cache" "$KEV_DRIVE_ROOT/runs"

export HF_HOME="/content/.cache/huggingface"
mkdir -p "$HF_HOME"
```

Keep Colab and your local CommandKev on the **same version**. Different weight metadata formats (`schema_version`) cannot be loaded. This guide writes the version as `<version>`; replace it with your local version.

```bash
pip install 'commandkev[train]==<version>'
```

If you install from the repository, use the matching tag.

```bash
git clone --branch v<version> https://github.com/Kewton/CommandKev.git
```

For gated models or rate limits, read a Hugging Face token from Colab Secrets.

```python
import os

from google.colab import userdata

os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
```

## 4. Install

Install only the `train` extra. Do not install the `torch` extra, which would overwrite Colab's CUDA PyTorch.

```bash
pip install 'commandkev[train]==<version>'
kev --help
```

To install from a `git clone`, use `pip install -e '.[train]'` instead of a virtual environment.

```bash
cd /content/CommandKev
pip install -e '.[train]'
kev --help
```

Confirm that the GPU is visible.

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

## 5. Prepare training data

For a smoke test, create synthetic data inside Colab.

```bash
kev extract --synthetic 24 --out-dir "$KEV_DRIVE_ROOT/data/smoke" --val-ratio 0.25 --group-key task_id
```

For your own traces or the public SWE corpus, put them under `$KEV_DRIVE_ROOT/data/corpus` on Drive or create them inside Colab. Importing the public corpus uses `datasets` from the `train` extra.

```bash
kev corpus build --out-dir "$KEV_DRIVE_ROOT/data/corpus" --public-swe-resolved 200 --public-swe-unresolved 100
```

When installed from PyPI, the settings YAML files ship inside the package. Extract them with the code below.

```python
from importlib.resources import files
from pathlib import Path

configs_dir = Path("/content/configs")
configs_dir.mkdir(exist_ok=True)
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

## 6. Train, calibrate and eval

First confirm that the whole path runs with `train_default.yaml` (dummy backbone).

```bash
export RUN_DIR="$KEV_DRIVE_ROOT/runs/smoke_$(date +%Y%m%d_%H%M%S)"
export CACHE_FILE="$KEV_DRIVE_ROOT/cache/smoke_features.npz"

kev train --config /content/configs/train_default.yaml --data-dir "$KEV_DRIVE_ROOT/data/smoke" --out-dir "$RUN_DIR" --feature-cache "$CACHE_FILE" --backend torch --epochs 3
kev calibrate --weights "$RUN_DIR/model.safetensors" --config /content/configs/train_default.yaml --data-dir "$KEV_DRIVE_ROOT/data/smoke" --feature-cache "$CACHE_FILE" --backend torch
kev eval --weights "$RUN_DIR/model.safetensors" --config /content/configs/train_default.yaml --data-dir "$KEV_DRIVE_ROOT/data/smoke" --feature-cache "$CACHE_FILE" --budget 500 --backend torch
kev bench --config /content/configs/train_default.yaml --weights "$RUN_DIR/model.safetensors" --backend torch --num-runs 10 --num-spans 16
```

Then train a real backbone. On a T4, start from `preset_qwen3_0.6b.yaml`.

```bash
export PRESET="/content/configs/preset_qwen3_0.6b.yaml"
export RUN_DIR="$KEV_DRIVE_ROOT/runs/qwen3_0.6b_$(date +%Y%m%d_%H%M%S)"
export CACHE_FILE="$KEV_DRIVE_ROOT/cache/qwen3_0.6b_features.npz"

kev train --config "$PRESET" --data-dir "$KEV_DRIVE_ROOT/data/corpus" --out-dir "$RUN_DIR" --feature-cache "$CACHE_FILE" --backend torch
kev calibrate --weights "$RUN_DIR/model.safetensors" --config "$PRESET" --data-dir "$KEV_DRIVE_ROOT/data/corpus" --feature-cache "$CACHE_FILE" --backend torch
kev eval --weights "$RUN_DIR/model.safetensors" --config "$PRESET" --data-dir "$KEV_DRIVE_ROOT/data/corpus" --feature-cache "$CACHE_FILE" --budget 500 --backend torch --result-json "$RUN_DIR/eval.json"
```

Keeping `--feature-cache` on Drive lets you resume after a runtime disconnect without re-running backbone inference. `kev train` resets `train_log.jsonl` in `--out-dir` at startup, so retry with a new `--out-dir` and share only the `--feature-cache`.

## 7. Carry the weights back

From `$RUN_DIR` on Drive, download the **two files produced after calibration**.

```text
model.safetensors
model.head_meta.json
```

On load, `weights.py` compares the `.safetensors` SHA-256 with `weights_sha256` in `head_meta.json`. Pairing `best.safetensors` with `model.head_meta.json` raises `WeightCompatibilityError`. If you use `best.safetensors`, pair it with the post-calibration `best.head_meta.json`.

Creating a serving `serve_config.yaml` from the training template makes local serving a one-line command.

```python
from pathlib import Path

import yaml

from commandkev.config import load_train_config

train_cfg = load_train_config("/content/configs/preset_qwen3_0.6b.yaml")
run_dir = Path("/content/drive/MyDrive/commandkev/runs/qwen3_0.6b_run")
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

Do not use `serve_default.yaml` or `serve_qwen3_0.6b.yaml` with trained weights. Their backbone settings do not match the training run.

## 8. Use it locally

### Import in the GUI

In the **Models** tab of `kev gui`, open **+ Import weights (Colab etc.)** and choose `model.safetensors` and `model.head_meta.json`. Assign the same training template you used on Colab (for example `preset_qwen3_0.6b.yaml`). The template whose `backbone_id` matches the `head_meta` is shown as "✓ backbone match".

### Serve from the CLI

```bash
kev up --weights model.safetensors --config serve_config.yaml --mode shadow
kev status
kev down
```

`kev serve` accepts the same settings.

```bash
kev serve --config serve_config.yaml --weights model.safetensors --backend mlx --mode shadow --port 8081
```

Pass `--backend mlx` on Mac, or `--backend torch` on an NVIDIA GPU / CPU. The backbone is fetched automatically from Hugging Face on first use.

## 9. Semi-automate with colab-mcp

Register Google's [`colab-mcp`](https://github.com/googlecolab/colab-mcp) with an MCP client (Antigravity / Claude Code / Cursor) to let a local AI agent run cells and read logs on Colab.

- Set Google Chrome as the default browser. Fully headless runs are not possible; a logged-in Chrome is the connection source.
- The user approves the `drive.mount()` OAuth prompt once in the browser.
- Notebooks opened by `colab-mcp` start on a CPU runtime. Choose T4 / L4 / A100 from the menu before training.
- `/content` in a scratch notebook disappears when the session ends. Always write important data and weights to Drive.

## 10. Troubleshooting

- **The runtime disconnected**: reconnect, run `drive.mount()` again, and retry with the same `--feature-cache` and a new `--out-dir`.
- **`WeightCompatibilityError`**: the downloaded `model.safetensors` and `model.head_meta.json` are not a pair, or the `schema_version` differs from your local CommandKev. Match the versions and carry the two post-calibration files as a pair.
- **`backbone_id` mismatch**: when importing in the GUI, assign the same training template you used for training.
- **`bf16` warnings**: normal on a T4; it falls back to `float16` / `float32`.
- **Out of disk**: `uv sync` downloads a separate CUDA PyTorch. `pip install 'commandkev[train]==<version>'` in this guide reuses Colab's PyTorch and downloads no extra torch.
