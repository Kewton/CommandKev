# Train a model (Mac / NVIDIA GPU / Colab)

[日本語](training.ja.md)

This guide trains the CommandKev adapter and heads (`SpanScorerHead` / `GuardHead`) on your own data. Only the small adapter and heads are trained; the backbone (for example `Qwen/Qwen3-0.6B-Base`) stays frozen. The resulting weights are a few MB.

This page covers Mac (Apple Silicon, MLX) and NVIDIA GPU (Linux / Windows, PyTorch CUDA). For Google Colab, see the [Colab training guide](colab_training.en.md).

> [!NOTE]
> The commands on this page were actually run on Mac (Apple Silicon, MLX) and CPU (PyTorch). NVIDIA GPU and Windows are not verified. Time and memory numbers without a measured source are labelled as guides.

## Environment and operation combinations

| Environment | GUI | CLI |
| :--- | :--- | :--- |
| Mac (Apple Silicon, MLX) | The **Train** tab in `kev gui` | [Mac CLI](#train-on-mac-apple-silicon) |
| NVIDIA GPU (Linux / Windows, PyTorch CUDA) | The **Train** tab in `kev gui` | [NVIDIA GPU CLI](#train-on-an-nvidia-gpu) |
| Google Colab (T4 / L4 / A100) | Train on Colab, then [import](#import-in-the-gui) | [Colab training guide](colab_training.en.md) |

The GUI Train tab runs the dataset, the training template (YAML) and the after-training calibrate / evaluate steps as one job. For the screen flow, see [GUI tutorial section 7](tutorial/gui.en.md#7-train-lab).

## Prepare training data

Training needs `span_train.jsonl` / `span_val.jsonl` / `guard_train.jsonl` / `guard_val.jsonl`. Choose one of the three sources below.

### Synthetic data (smoke test)

```bash
kev extract --synthetic 24 --out-dir data --val-ratio 0.25 --group-key task_id
```

This finishes in seconds and needs no download. Use it first to confirm that train, calibrate and eval run end to end.

### Your own traces

Build training data from agent run records (JSONL in the `AgentTraceRecord` format).

```bash
kev extract --traces traces.jsonl --out-dir data --val-ratio 0.25 --group-key task_id
```

### Public SWE corpus

```bash
kev corpus build --out-dir workspace/datasets/corpus_400 --public-swe-resolved 200 --public-swe-unresolved 100
```

Importing the public corpus uses Hugging Face `datasets`, so it needs the `train` extra (`datasets`, `transformers`). Synthetic data and your own traces do not need the `train` extra.

## Use the bundled configs

If you installed from PyPI, there is no `configs/` in your directory. The configs ship inside the package; extract them into a local `configs/` with the code below, then pass `--config configs/train_default.yaml`.

<!-- training-extract-configs -->
```python
from importlib.resources import files
from pathlib import Path

configs_dir = Path("configs")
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

A CLI installed with `uv tool install` lives in its own environment, so your local `python` cannot run the code above. To train from the CLI, install into a virtual environment and use `python -m commandkev.cli`. The GUI resolves the bundled configs itself, so no extraction is needed there.

## Install

| Environment | GUI / serving | CLI training |
| :--- | :--- | :--- |
| Mac (Apple Silicon) | `uv tool install 'commandkev[mlx,server]'` | `pip install 'commandkev[mlx,server]'` |
| NVIDIA GPU | `uv tool install 'commandkev[torch,server]'` | `pip install 'commandkev[torch,server]'` |
| Public SWE corpus | add `train` to the above | add `train` to the above |

For CLI training, create a virtual environment first.

```bash
python -m venv .venv
source .venv/bin/activate
pip install 'commandkev[torch,server]'
python -m commandkev.cli --help
```

On Mac, use `commandkev[mlx,server]` instead of `commandkev[torch,server]`. The `train` extra is only needed for the public SWE corpus.

## Minimal procedure (common)

Run train, calibrate, eval and bench end to end with `train_default.yaml` (dummy backbone) and synthetic data. This assumes `configs/` was extracted in the previous section.

<!-- training-minimal-pipeline -->
```bash
kev extract --synthetic 24 --out-dir data --val-ratio 0.25 --group-key task_id
kev train --config configs/train_default.yaml --data-dir data --out-dir run --feature-cache cache/features.npz --backend torch --epochs 3
kev calibrate --weights run/model.safetensors --config configs/train_default.yaml --data-dir data --feature-cache cache/features.npz --backend torch
kev eval --weights run/model.safetensors --config configs/train_default.yaml --data-dir data --feature-cache cache/features.npz --budget 500 --backend torch
kev bench --config configs/train_default.yaml --weights run/model.safetensors --backend torch --num-runs 3 --num-spans 8
```

`kev train` writes `run/model.safetensors` and `run/model.head_meta.json`, and `kev calibrate` updates `model.head_meta.json` in place. Reusing the same `--feature-cache` path skips backbone re-inference after the first run.

Confirm that the weights load.

<!-- training-load-weights -->
```python
from commandkev.weights import load_weights

tensors, meta = load_weights("run/model.safetensors", verify_sha256=True)
print(len(tensors), meta.backbone_id, sorted(meta.heads))
```

## Train on Mac (Apple Silicon)

### GUI

```bash
uv tool install 'commandkev[mlx,server]'
kev gui
```

1. Create synthetic data in the **Datasets** tab.
2. In the **Train** tab, choose `train_default.yaml` as the training template, enter `3` epochs, and press **Start training**.
3. Once the smoke test passes, switch the template to `preset_qwen3_0.6b.yaml`. The first run downloads the backbone and extracts features.

### CLI

```bash
kev train --config configs/preset_qwen3_0.6b.yaml --data-dir data --out-dir run_qwen --feature-cache cache/qwen_features.npz --backend mlx
kev calibrate --weights run_qwen/model.safetensors --config configs/preset_qwen3_0.6b.yaml --data-dir data --feature-cache cache/qwen_features.npz --backend mlx
kev eval --weights run_qwen/model.safetensors --config configs/preset_qwen3_0.6b.yaml --data-dir data --feature-cache cache/qwen_features.npz --budget 500 --backend mlx
```

`preset_qwen3_0.6b.yaml` uses `backbone.kind: auto`, so Mac selects the MLX native backbone. Passing `--backend mlx` explicitly forces MLX on any environment.

## Train on an NVIDIA GPU

An NVIDIA GPU uses PyTorch (CUDA). Pass `--backend torch` (on Linux, `auto` also selects torch).

### GUI

```bash
uv tool install 'commandkev[torch,server]'
kev gui
```

The GUI flow matches Mac. Start with `preset_qwen3_0.6b.yaml`, and try `preset_qwen3.5_4b.yaml` when GPU memory allows.

### CLI

```bash
kev train --config configs/preset_qwen3_0.6b.yaml --data-dir data --out-dir run_qwen --feature-cache cache/qwen_features.npz --backend torch
kev calibrate --weights run_qwen/model.safetensors --config configs/preset_qwen3_0.6b.yaml --data-dir data --feature-cache cache/qwen_features.npz --backend torch
kev eval --weights run_qwen/model.safetensors --config configs/preset_qwen3_0.6b.yaml --data-dir data --feature-cache cache/qwen_features.npz --budget 500 --backend torch
```

## Use the trained weights

### Create serve_config.yaml

Build a serving `serve_config.yaml` from the training YAML. Copy `backbone` and `adapter` from the training config.

<!-- training-serve-config -->
```python
from pathlib import Path

import yaml

from commandkev.config import load_train_config

train_cfg = load_train_config("configs/train_default.yaml")
run_dir = Path("run")
run_dir.mkdir(exist_ok=True)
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

Do not use `serve_default.yaml` (heuristic) or `serve_qwen3_0.6b.yaml` (official preset) with trained weights. Their backbone settings do not match the training run, so loading fails.

### Serve from the CLI

```bash
kev serve --config run/serve_config.yaml --weights run/model.safetensors --backend mlx --mode shadow --port 8081
```

To run it in the background, use `kev up`.

```bash
kev up --weights run/model.safetensors --config run/serve_config.yaml --mode shadow
kev status
kev down
```

Pass `mlx` for `--backend` on Mac, or `torch` on an NVIDIA GPU / CPU.

### Import in the GUI

In the **Models** tab of `kev gui`, open **+ Import weights (Colab etc.)**, then choose `model.safetensors` and `model.head_meta.json`. Assign the same training template (YAML) you trained with. After importing, press **Use** to switch inference to it.

For the full walkthrough, see [GUI tutorial section 8](tutorial/gui.en.md#8-models-models).

## Compare with the official preset

Compare your weights with an official preset by running `kev eval` on the same data with the same token budget. First fetch the official preset.

```bash
kev pull qwen3-0.6b
```

Build an evaluation config from the preset `model.head_meta.json` (use the path `kev pull` prints).

```python
import json
from pathlib import Path

import yaml

from commandkev.config import TrainConfig

preset_dir = Path.home() / ".cache" / "commandkev" / "presets" / "commandkev-multilang-v0.1" / "qwen3-0.6b"
meta = json.loads((preset_dir / "model.head_meta.json").read_text(encoding="utf-8"))
cfg = TrainConfig.model_validate(
    {
        "backbone": {
            "kind": "auto",
            "backbone_id": meta["backbone_id"],
            "hidden_size": meta["backbone_hidden_size"],
        },
        "adapter": meta["adapter_config"],
        "heads": meta["heads"],
    }
)
Path("eval_preset.yaml").write_text(
    yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
)
```

Evaluate both weight sets with the same `--config eval_preset.yaml`, the same `--data-dir`, and the same `--budget 500`.

```bash
kev eval --weights run_qwen/model.safetensors --config eval_preset.yaml --data-dir data --budget 500 --backend torch --result-json trained_eval.json
kev eval --weights ~/.cache/commandkev/presets/commandkev-multilang-v0.1/qwen3-0.6b/model.safetensors --config eval_preset.yaml --data-dir data --budget 500 --backend torch --result-json preset_eval.json
```

Higher `recall_at_budget` is better, lower `span_ece` and `guard_fpr` are better, and higher `guard_f1` is better. Synthetic-data values only show that the pipeline works; do not use them to judge model quality. Compare on your own traces or a public corpus.

## Time and memory guide

| Environment | Guide |
| :--- | :--- |
| Synthetic data + `train_default.yaml` | Seconds (no download) |
| Mac (MLX) + `preset_qwen3_0.6b.yaml` | After the first backbone download (about 1.2 GB), time scales with data and epochs. Memory is the backbone (~1.2 GB) plus a few MB of adapter |
| NVIDIA GPU + `preset_qwen3_0.6b.yaml` | A T4-class 15 GB GPU should be enough. Start from the preset `micro_batch_size` |
| NVIDIA GPU + `preset_qwen3.5_4b.yaml` | Needs more GPU memory. On a T4, use `backbone.micro_batch_size: 4` as a guide |
| Google Colab | See the per-GPU table in the [Colab training guide](colab_training.en.md) |

Anything that is not a measurement is labelled as a guide. Real numbers depend on your data size, backbone and GPU.

## Notes

- Do not commit weights or datasets. `.safetensors` / `.npz` / `.jsonl` are `.gitignore`d.
- Serve and import the `model.safetensors` + `model.head_meta.json` pair produced after `kev calibrate`. Mixing `best.safetensors` with `model.head_meta.json` fails the SHA-256 check.
- When training and serving across Colab and a local machine, keep the same CommandKev version. Different weight metadata formats (`schema_version`) cannot be loaded.
- A training YAML is a **training template**, while a model fetched by `kev pull` is an **official preset**.
