# Train a model (Mac / NVIDIA GPU / Colab)

[日本語](training.ja.md)

This guide trains the CommandKev adapter and heads (`SpanScorerHead` / `GuardHead`) on your own data. Only the small adapter and heads are trained; the backbone (for example `Qwen/Qwen3-0.6B-Base`) stays frozen. The resulting weights are a few MB.

This page covers Mac (Apple Silicon, MLX) and NVIDIA GPU (Linux / Windows, PyTorch CUDA). For Google Colab, see the [Colab training guide](colab_training.en.md).

> [!NOTE]
> The commands on this page were run on Mac (a temporary environment with only Apple Silicon MLX) and CPU (a temporary environment with only PyTorch): the synthetic-data + `train_default.yaml` minimal procedure and `kev up` → `/v1/kev/health`. The official-preset comparison was run once, using weights trained on synthetic data with `Qwen/Qwen3-0.6B-Base` for one epoch. On a Colab T4, only the [quickstart notebook](colab_training.en.md) was run. Other NVIDIA GPUs, Windows, the public SWE corpus, your own traces and GUI clicks are not verified. Time and memory numbers without a measured source are labelled as guides.

## Environment and operation combinations

| Environment | GUI | CLI |
| :--- | :--- | :--- |
| Mac (Apple Silicon, MLX) | The **Train** tab in `kev gui` | [Mac CLI](#train-on-mac-apple-silicon) |
| NVIDIA GPU (Linux / Windows, PyTorch CUDA) | The **Train** tab in `kev gui` | [NVIDIA GPU CLI](#train-on-an-nvidia-gpu) |
| Google Colab (T4 / L4 / A100) | Train on Colab, then [import](#import-in-the-gui) | [Colab training guide](colab_training.en.md) |

The GUI Train tab runs the dataset, the training template (YAML) and the after-training calibrate / evaluate steps as one job. For the screen flow, see [GUI tutorial section 7](tutorial/gui.en.md#7-train-lab).

## Install

| Environment | GUI / serving | CLI training |
| :--- | :--- | :--- |
| Mac (Apple Silicon) | `uv tool install 'commandkev[mlx,server]'` | `pip install 'commandkev[mlx,server]'` |
| NVIDIA GPU | `uv tool install 'commandkev[torch,server]'` | `pip install 'commandkev[torch,server]'` |
| Public SWE corpus | add `train` to the above | add `train` to the above |

The `train` extra (`datasets`, `transformers`) is only needed to import the public SWE corpus. Synthetic data and your own traces do not need it.

For CLI training, create a virtual environment first. The examples below use `kev`; if `kev` is not on PATH, use `python -m commandkev.cli` instead.

```bash
python -m venv .venv
source .venv/bin/activate
pip install 'commandkev[torch,server]'
kev --help
```

On Mac, use `commandkev[mlx,server]` instead of `commandkev[torch,server]`. If you only use the GUI and serving through `uv tool install`, the GUI resolves the bundled configs itself.

## Use the bundled configs

If you installed from PyPI, there is no `configs/` in your directory. The configs ship inside the package; run the code below with the virtual environment's `python` to extract them into a local `configs/`.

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

A `uv tool install` environment is dedicated to `kev`, so your local `python` cannot import `commandkev` from it. To train from the CLI, install into a virtual environment, run the code above with that `python`, and then use `kev train --config configs/...`.

## Prepare training data

Training needs `span_train.jsonl` / `span_val.jsonl` / `guard_train.jsonl` / `guard_val.jsonl`. To evaluate on the `test` split, it also uses `span_test.jsonl` / `guard_test.jsonl`.

### Synthetic data (smoke test)

```bash
kev extract --synthetic 24 --out-dir data --val-ratio 0.25 --group-key task_id
```

This finishes in seconds and needs no download. Pass this `data` directory as `--data-dir`.

### Sample data (no download)

`kev sample-traces` writes Python / TypeScript / Rust `AgentTraceRecord` samples (9 tasks by default) as JSONL. Pass the file straight to `kev extract --traces`.

```bash
kev sample-traces --out traces.jsonl
kev extract --traces traces.jsonl --out-dir data --val-ratio 0.25 --group-key task_id
```

### Your own traces

Build training data from agent run records (JSONL in the `AgentTraceRecord` format). Pass the `kev extract` `--out-dir` as `--data-dir`.

```bash
kev extract --traces traces.jsonl --out-dir data --val-ratio 0.25 --group-key task_id
```

### Public SWE corpus

```bash
kev corpus build --out-dir workspace/datasets/corpus_400 --public-swe-resolved 200 --public-swe-unresolved 100
```

`kev corpus build` writes `repo_stratified_task_split/` and `unseen_repo_split/` under `--out-dir`. Pass the **split directory** as the training `--data-dir`. Passing the parent directory, such as `--data-dir workspace/datasets/corpus_400`, does not fail: training succeeds on zero examples. Always pass the split directory, for example `--data-dir workspace/datasets/corpus_400/repo_stratified_task_split`. Evaluation can use `--eval-split test`.

- `repo_stratified_task_split/`: task-level train / val / test split
- `unseen_repo_split/`: repository-level split (val / test use repositories unseen in training)

To prevent benchmark contamination, exclude the task IDs used for evaluation. `--exclude-tasks-file` accepts a newline-delimited text file (lines starting with `#` are comments) or JSON (`["id", ...]` / `{"task_ids": [...]}`).

```bash
kev corpus build --out-dir workspace/datasets/corpus_400 --public-swe-resolved 200 --public-swe-unresolved 100 --exclude-tasks-file workspace/datasets/exclude_swebench_verified.txt
kev corpus stats --corpus-dir workspace/datasets/corpus_400 --exclude-tasks-file workspace/datasets/exclude_swebench_verified.txt
```

`kev corpus build` skips excluded tasks while it imports the public corpus (`excluded_skipped` counts them). As a safety net it stops with `DataContaminationError` if one is still present. `kev corpus stats` reports `excluded_overlap_count` (number of overlapping tasks) and `excluded_overlap_zero` (true when it is 0), so confirm it is 0.

`kev extract` accepts the same exclusion through `--exclude-tasks-file` or `--exclude-task-ids` (comma-separated / repeatable).

```bash
kev extract --traces traces.jsonl --out-dir data --val-ratio 0.25 --group-key task_id --exclude-tasks-file workspace/datasets/exclude_swebench_verified.txt
kev extract --traces traces.jsonl --out-dir data --val-ratio 0.25 --group-key task_id --exclude-task-ids swe-1,swe-2
```

## Minimal procedure (common)

Run train, calibrate, eval and bench end to end with `train_default.yaml` (dummy backbone) and synthetic data. This assumes `configs/` was extracted in the previous section. `--backend auto` selects MLX when it is installed, otherwise PyTorch.

<!-- training-minimal-pipeline -->
```bash
kev extract --synthetic 24 --out-dir data --val-ratio 0.25 --group-key task_id
kev train --config configs/train_default.yaml --data-dir data --out-dir run --feature-cache cache/features.npz --backend auto --epochs 3
kev calibrate --weights run/model.safetensors --config configs/train_default.yaml --data-dir data --feature-cache cache/features.npz --backend auto
kev eval --weights run/model.safetensors --config configs/train_default.yaml --data-dir data --feature-cache cache/features.npz --budget 500 --backend auto
kev bench --config configs/train_default.yaml --weights run/model.safetensors --backend auto --num-runs 3 --num-spans 8
```

`kev train` writes `run/model.safetensors` and `run/model.head_meta.json`, and `kev calibrate` updates `run/model.head_meta.json` in place. Reusing the same `--feature-cache` path skips backbone re-inference after the first run.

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

`preset_qwen3_0.6b.yaml` uses `backbone.kind: auto`, so a Mac with `[mlx,server]` selects the MLX native backbone. `--backend mlx` only works where MLX is installed.

## Train on an NVIDIA GPU

An NVIDIA GPU uses PyTorch (CUDA). Pass `--backend torch` (`auto` also selects torch).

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

Do not use `serve_default.yaml` or `serve_qwen3_0.6b.yaml` with trained weights. They behave differently.

- `serve_default.yaml`: for the heuristic / dummy path. Real-model weights fail to **load**, because the backbone dimensions do not match.
- `serve_qwen3_0.6b.yaml`: loading succeeds, but `backbone.max_tokens` (128) differs from the training template (256), so **results change silently**.

### Serve from the CLI

```bash
kev serve --config run/serve_config.yaml --weights run/model.safetensors --backend auto --mode shadow --port 8081
```

To run it in the background, use `kev up`. The `backend: auto` in `serve_config.yaml` is used, so `--backend` can be omitted.

```bash
kev up --weights run/model.safetensors --config run/serve_config.yaml --mode shadow
kev status
kev down
```

### Import in the GUI

In the **Models** tab of `kev gui`, open **+ Import weights (Colab etc.)**, then choose `model.safetensors` and `model.head_meta.json`. Assign the same training template (YAML) you trained with. After importing, press **Use** to switch inference to it.

For the full walkthrough, see [GUI tutorial section 8](tutorial/gui.en.md#8-models-models).

By default `kev train` restores the best weights into `model.safetensors` (`restore_best`), so normally you can use `model.safetensors` as is. To use `best.safetensors`, first run `kev calibrate --weights best.safetensors ...` on that file. Pairing `best.safetensors` with `model.head_meta.json` fails the SHA-256 check.

## Compare with the official preset

Compare your weights with an official preset by running `kev eval` on the same data, the same split and the same token budget. Use data that was not used for training or calibration; a corpus split has a `test` split, so `--eval-split test` is recommended.

Evaluate your own weights with the **training YAML** (for example `configs/preset_qwen3_0.6b.yaml`). Evaluate the official preset with a **dedicated YAML built from the preset `model.head_meta.json`**. First fetch the official preset.

```bash
kev pull qwen3-0.6b
```

The official-preset YAML takes `max_tokens` (128), `truncation_strategy` and `micro_batch_size` from the `commandkev.presets` preset definition, in addition to `head_meta.json`. Omitting them falls back to `max_tokens` 256, which changes the conditions the preset was trained under.

<!-- training-eval-preset -->
```python
import json
import os
from pathlib import Path

import yaml

from commandkev.config import TrainConfig
from commandkev.presets import PRESET_CATALOG, default_presets_cache_dir

preset_name = os.environ.get("KEV_PRESET", "qwen3-0.6b")
spec = PRESET_CATALOG[preset_name]
cache_dir = Path(os.environ.get("KEV_PRESET_CACHE", str(default_presets_cache_dir())))
preset_dir = Path(os.environ.get("KEV_PRESET_DIR", str(cache_dir / spec.full_id)))
meta = json.loads((preset_dir / "model.head_meta.json").read_text(encoding="utf-8"))
cfg = TrainConfig.model_validate(
    {
        "backbone": {
            "kind": "auto",
            "backbone_id": meta["backbone_id"],
            "hidden_size": meta["backbone_hidden_size"],
            "max_tokens": spec.max_tokens,
            "truncation_strategy": spec.truncation_strategy,
            "micro_batch_size": spec.micro_batch_size,
        },
        "adapter": meta["adapter_config"],
        "heads": meta["heads"],
    }
)
Path("eval_preset.yaml").write_text(
    yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
)
```

Evaluate both weight sets with the same `--data-dir`, the same `--eval-split`, and the same `--budget 500`.

```bash
kev eval --weights run_qwen/model.safetensors --config configs/preset_qwen3_0.6b.yaml --data-dir data --budget 500 --backend auto --result-json trained_eval.json
kev eval --weights ~/.cache/commandkev/presets/commandkev-multilang-v0.1/qwen3-0.6b/model.safetensors --config eval_preset.yaml --data-dir data --budget 500 --backend auto --result-json preset_eval.json
```

For a corpus, pass `--data-dir workspace/datasets/corpus_400/repo_stratified_task_split --eval-split test` to both. If you changed `COMMANDKEV_CACHE_DIR`, replace the official preset `--weights` with the `weights_path` printed by `kev pull`. Do not share `--feature-cache` between the two YAMLs, because their `backbone.max_tokens` differ.

Higher `recall_at_budget` is better, lower `span_ece` and `guard_fpr` are better, and higher `guard_f1` is better. Synthetic-data values only show that the pipeline works; do not use them to judge model quality. Compare on your own traces or a public corpus.

## Time and memory guide

| Environment | Guide |
| :--- | :--- |
| Synthetic data + `train_default.yaml` | Seconds (no download) |
| Mac (MLX) + `preset_qwen3_0.6b.yaml` | After the first backbone download (about 1.2 GB), time scales with data and epochs. Memory is the backbone (~1.2 GB) plus a few MB of adapter |
| NVIDIA GPU + `preset_qwen3_0.6b.yaml` | A T4-class 15 GB GPU should be enough. Start `backbone.micro_batch_size` from the preset value |
| NVIDIA GPU + `preset_qwen3.5_4b.yaml` | Needs more GPU memory. On a T4, use `backbone.micro_batch_size: 4` as a guide |
| Google Colab | See the per-GPU table in the [Colab training guide](colab_training.en.md) |

Anything that is not a measurement is labelled as a guide. Real numbers depend on your data size, backbone and GPU.

## Notes

- Do not commit weights or datasets. `.safetensors` / `.npz` / `.jsonl` are `.gitignore`d.
- Serve and import the `model.safetensors` + `model.head_meta.json` pair produced after `kev calibrate`.
- When training and serving across Colab and a local machine, keep the same CommandKev version. Different weight metadata formats (`schema_version`) cannot be loaded.
- A training YAML is a **training template**, while a model fetched by `kev pull` is an **official preset**.
