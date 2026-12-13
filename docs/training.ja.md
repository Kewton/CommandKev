# モデルを学習する（Mac / NVIDIA GPU / Colab）

[English](training.en.md)

CommandKev のアダプターとヘッド（`SpanScorerHead` / `GuardHead`）を、自分のデータで学習する手順です。学習するのは小さなアダプターとヘッドだけで、バックボーン（例: `Qwen/Qwen3-0.6B-Base`）は凍結したまま使います。できた重みは数 MB です。

このページでは、Mac（Apple Silicon、MLX）と NVIDIA GPU（Linux / Windows、PyTorch CUDA）を扱います。Google Colab は [Colab 学習ガイド](colab_training.ja.md) を参照してください。

> [!NOTE]
> このページのコマンドは、Mac（Apple Silicon、MLX だけを入れた一時環境）と CPU（PyTorch だけを入れた一時環境）で、合成データ + `train_default.yaml` の最小手順と `kev up` → `/v1/kev/health` を実行して確認しています。公式プリセットとの比較は、`Qwen/Qwen3-0.6B-Base` を合成データで 1 epoch 学習した重みと公式プリセットで 1 回実行して確認しています。Colab の T4 では、[クイックスタートのノートブック](colab_training.ja.md)だけを実行して確認しています。それ以外の NVIDIA GPU、Windows、公開 SWE コーパス、自分のトレース、GUI のクリック操作は未確認です。時間とメモリの数値は、実測の出典がないものは「目安」としています。

## 環境と操作の組み合わせ

| 環境 | GUI | CLI |
| :--- | :--- | :--- |
| Mac（Apple Silicon、MLX） | `kev gui` の **学習** タブ | [Mac の CLI](#macapple-siliconで学習する) |
| NVIDIA GPU（Linux / Windows、PyTorch CUDA） | `kev gui` の **学習** タブ | [NVIDIA GPU の CLI](#nvidia-gpu-で学習する) |
| Google Colab（T4 / L4 / A100） | Colab で学習し、[取り込む](#gui-で取り込む) | [Colab 学習ガイド](colab_training.ja.md) |

GUI の学習タブは、データセット・学習テンプレート（YAML）・学習後の較正 / 評価を 1 つのジョブとして実行します。画面の操作は [GUI チュートリアル 7 章](tutorial/gui.ja.md#7-学習lab) を参照してください。

## インストール

| 環境 | GUI / 配信 | CLI での学習 |
| :--- | :--- | :--- |
| Mac（Apple Silicon） | `uv tool install 'commandkev[mlx,server]'` | `pip install 'commandkev[mlx,server]'` |
| NVIDIA GPU | `uv tool install 'commandkev[torch,server]'` | `pip install 'commandkev[torch,server]'` |
| 公開 SWE コーパスを使う場合 | 上に `train` を追加 | 上に `train` を追加 |

`train` extra（`datasets`、`transformers`）が要るのは、公開 SWE コーパスを取り込むときだけです。合成データと自分のトレースの学習には要りません。

CLI での学習は、仮想環境を作ってから入れます。以下の例は `kev` で書きますが、`kev` が PATH に無い場合は `python -m commandkev.cli` に置き換えてください。

```bash
python -m venv .venv
source .venv/bin/activate
pip install 'commandkev[torch,server]'
kev --help
```

Mac では `commandkev[torch,server]` の代わりに `commandkev[mlx,server]` を入れます。`uv tool install` で GUI と配信だけを使う場合、同梱の設定は GUI が自分で解決します。

## 同梱の設定を使う

PyPI から入れた場合、`configs/` は手元にありません。設定はパッケージに同梱されているので、仮想環境の `python` で次のコードを実行し、カレントディレクトリの `configs/` に取り出します。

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

`uv tool install` の環境は `kev` 専用で、手元の `python` からは `commandkev` を import できません。CLI で学習するときは仮想環境に入れ、その `python` で上のコードを実行してから `kev train --config configs/...` を使ってください。

## 学習データを用意する

学習には `span_train.jsonl` / `span_val.jsonl` / `guard_train.jsonl` / `guard_val.jsonl` が必要です。評価に `test` split を使う場合は、`span_test.jsonl` / `guard_test.jsonl` も使います。

### 合成データ（動作確認）

```bash
kev extract --synthetic 24 --out-dir data --val-ratio 0.25 --group-key task_id
```

数秒で終わり、ダウンロードも不要です。学習の `--data-dir` には、この `data` をそのまま渡します。

### 見本データ（ダウンロード不要）

`kev sample-traces` は、Python / TypeScript / Rust の `AgentTraceRecord` 見本（既定 9 件）を JSONL に書き出します。`kev extract --traces` にそのまま渡せます。

```bash
kev sample-traces --out traces.jsonl
kev extract --traces traces.jsonl --out-dir data --val-ratio 0.25 --group-key task_id
```

### 自分のトレース

エージェントの実行記録（`AgentTraceRecord` 形式の JSONL）から学習データを作ります。`--data-dir` には `kev extract` の `--out-dir` を渡します。

```bash
kev extract --traces traces.jsonl --out-dir data --val-ratio 0.25 --group-key task_id
```

### 公開 SWE コーパス

```bash
kev corpus build --out-dir workspace/datasets/corpus_400 --public-swe-resolved 200 --public-swe-unresolved 100
```

`kev corpus build` は、`--out-dir` の下に `repo_stratified_task_split/` と `unseen_repo_split/` を作ります。学習の `--data-dir` には **split のフォルダ** を渡してください。`--data-dir workspace/datasets/corpus_400` のように親フォルダを渡すと、学習はエラーにならず、0 件のデータで「成功」してしまいます。`--data-dir workspace/datasets/corpus_400/repo_stratified_task_split` のように、必ず split のフォルダを指定してください。評価では `--eval-split test` を使えます。

- `repo_stratified_task_split/`: タスク単位で train / val / test に分割
- `unseen_repo_split/`: リポジトリ単位で分割（val / test は学習で見ていないリポジトリ）

ベンチマークとの汚染を防ぐため、評価に使うタスク ID を除外します。`--exclude-tasks-file` は、1 行 1 ID のテキスト（`#` で始まる行はコメント）または JSON（`["id", ...]` / `{"task_ids": [...]}`）を受け付けます。

```bash
kev corpus build --out-dir workspace/datasets/corpus_400 --public-swe-resolved 200 --public-swe-unresolved 100 --exclude-tasks-file workspace/datasets/exclude_swebench_verified.txt
kev corpus stats --corpus-dir workspace/datasets/corpus_400 --exclude-tasks-file workspace/datasets/exclude_swebench_verified.txt
```

`kev corpus build` は、公開コーパスの取り込みのときに除外タスクを飛ばします（件数は `excluded_skipped`）。それでも残っていた場合は、安全のため `DataContaminationError` で止まります。`kev corpus stats` は `excluded_overlap_count`（重なったタスク数）と `excluded_overlap_zero`（0 なら true）を返すので、0 であることを確かめてください。

`kev extract` にも同じ除外を適用できます。`--exclude-tasks-file` か、`--exclude-task-ids`（カンマ区切り / 繰り返し指定）を使います。

```bash
kev extract --traces traces.jsonl --out-dir data --val-ratio 0.25 --group-key task_id --exclude-tasks-file workspace/datasets/exclude_swebench_verified.txt
kev extract --traces traces.jsonl --out-dir data --val-ratio 0.25 --group-key task_id --exclude-task-ids swe-1,swe-2
```

## 最小の手順（共通）

`train_default.yaml`（ダミーのバックボーン）と合成データで、学習・較正・評価・ベンチを最後まで通します。`configs/` は前の節で取り出した前提です。`--backend auto` は、MLX が入っていれば MLX、無ければ PyTorch を選びます。

<!-- training-minimal-pipeline -->
```bash
kev extract --synthetic 24 --out-dir data --val-ratio 0.25 --group-key task_id
kev train --config configs/train_default.yaml --data-dir data --out-dir run --feature-cache cache/features.npz --backend auto --epochs 3
kev calibrate --weights run/model.safetensors --config configs/train_default.yaml --data-dir data --feature-cache cache/features.npz --backend auto
kev eval --weights run/model.safetensors --config configs/train_default.yaml --data-dir data --feature-cache cache/features.npz --budget 500 --backend auto
kev bench --config configs/train_default.yaml --weights run/model.safetensors --backend auto --num-runs 3 --num-spans 8
```

`kev train` は `run/model.safetensors` と `run/model.head_meta.json` を書き、`kev calibrate` は `run/model.head_meta.json` をその場で更新します。`--feature-cache` を同じパスに指定すると、2 回目以降はバックボーンの再推論を省略できます。

重みが読めることを確かめます。

<!-- training-load-weights -->
```python
from commandkev.weights import load_weights

tensors, meta = load_weights("run/model.safetensors", verify_sha256=True)
print(len(tensors), meta.backbone_id, sorted(meta.heads))
```

## Mac（Apple Silicon）で学習する

### GUI

```bash
uv tool install 'commandkev[mlx,server]'
kev gui
```

1. **データ** タブで合成データを作ります。
2. **学習** タブで、学習テンプレートに `train_default.yaml`、epochs に `3` を入れて **学習を開始** を押します。
3. 動作確認が済んだら、テンプレートを `preset_qwen3_0.6b.yaml` に替えます。初回はバックボーンのダウンロードと特徴抽出が入ります。

### CLI

```bash
kev train --config configs/preset_qwen3_0.6b.yaml --data-dir data --out-dir run_qwen --feature-cache cache/qwen_features.npz --backend mlx
kev calibrate --weights run_qwen/model.safetensors --config configs/preset_qwen3_0.6b.yaml --data-dir data --feature-cache cache/qwen_features.npz --backend mlx
kev eval --weights run_qwen/model.safetensors --config configs/preset_qwen3_0.6b.yaml --data-dir data --feature-cache cache/qwen_features.npz --budget 500 --backend mlx
```

`preset_qwen3_0.6b.yaml` は `backbone.kind: auto` なので、`[mlx,server]` を入れた Mac では MLX のネイティブバックボーンが選ばれます。`--backend mlx` は MLX を入れた環境でのみ使えます。

## NVIDIA GPU で学習する

NVIDIA GPU では PyTorch（CUDA）を使います。`--backend torch` を指定してください（`auto` でも torch が選ばれます）。

### GUI

```bash
uv tool install 'commandkev[torch,server]'
kev gui
```

操作は Mac の GUI と同じです。学習テンプレートは `preset_qwen3_0.6b.yaml` から始め、GPU メモリに余裕があれば `preset_qwen3.5_4b.yaml` を試してください。

### CLI

```bash
kev train --config configs/preset_qwen3_0.6b.yaml --data-dir data --out-dir run_qwen --feature-cache cache/qwen_features.npz --backend torch
kev calibrate --weights run_qwen/model.safetensors --config configs/preset_qwen3_0.6b.yaml --data-dir data --feature-cache cache/qwen_features.npz --backend torch
kev eval --weights run_qwen/model.safetensors --config configs/preset_qwen3_0.6b.yaml --data-dir data --feature-cache cache/qwen_features.npz --budget 500 --backend torch
```

## 学習した重みを使う

### serve_config.yaml を作る

学習に使った YAML から、配信用の `serve_config.yaml` を作ります。`backbone` と `adapter` を学習時の設定から写すのがポイントです。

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

学習した重みには、`serve_default.yaml` と `serve_qwen3_0.6b.yaml` を使わないでください。挙動が違います。

- `serve_default.yaml`: ヒューリスティック / ダミー用です。実モデルの重みは、バックボーンの次元が合わず**読み込みエラー**になります。
- `serve_qwen3_0.6b.yaml`: 読み込みは通りますが、`backbone.max_tokens`（128）が学習テンプレート（256）と違うため、**結果が黙って変わります**。

### CLI で配信する

```bash
kev serve --config run/serve_config.yaml --weights run/model.safetensors --backend auto --mode shadow --port 8081
```

バックグラウンドで動かすときは `kev up` を使います。`serve_config.yaml` の `backend: auto` が選ばれるので、`--backend` は省略できます。

```bash
kev up --weights run/model.safetensors --config run/serve_config.yaml --mode shadow
kev status
kev down
```

### GUI で取り込む

`kev gui` の **モデル** タブで **＋ Colab 等からモデルを取り込む** を開き、`model.safetensors` と `model.head_meta.json` を選びます。学習テンプレートには、学習で使った YAML と同じものを割り当ててください。取り込み後は **使う** で推論に切り替えられます。

手順の詳細は [GUI チュートリアル 8 章](tutorial/gui.ja.md#8-モデルmodels) を参照してください。

`kev train` は既定で最良の重みを `model.safetensors` に戻す（`restore_best`）ので、通常は `model.safetensors` をそのまま使えます。`best.safetensors` を使いたい場合は、先にそのファイルに対して `kev calibrate --weights best.safetensors ...` を実行してください。`best.safetensors` と `model.head_meta.json` を組にすると SHA-256 が合わずにエラーになります。

## 公式プリセットと比べる

学習した重みの良し悪しは、公式プリセットと同じデータ・同じ split・同じトークン予算で `kev eval` を実行して比べます。評価には、学習と較正に使っていないデータを使ってください。コーパスの split には `test` があるので `--eval-split test` を勧めます。

自分の重みは、**学習に使った YAML**（例: `configs/preset_qwen3_0.6b.yaml`）で評価します。公式プリセットは、プリセットの `model.head_meta.json` から作った **専用の YAML** で評価します。まず公式プリセットを取得します。

```bash
kev pull qwen3-0.6b
```

公式プリセット用の YAML は、`head_meta.json` に加えて、`commandkev.presets` のプリセット定義から `max_tokens`（128）・`truncation_strategy`・`micro_batch_size` を入れます。省くと `max_tokens` が 256 になり、公式プリセットの学習時と条件が変わります。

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

同じ `--data-dir`・同じ `--eval-split`・同じ `--budget 500` で、2 つの重みを評価します。

```bash
kev eval --weights run_qwen/model.safetensors --config configs/preset_qwen3_0.6b.yaml --data-dir data --budget 500 --backend auto --result-json trained_eval.json
kev eval --weights ~/.cache/commandkev/presets/commandkev-multilang-v0.1/qwen3-0.6b/model.safetensors --config eval_preset.yaml --data-dir data --budget 500 --backend auto --result-json preset_eval.json
```

コーパスで比べるときは、両方に `--data-dir workspace/datasets/corpus_400/repo_stratified_task_split --eval-split test` を指定します。`COMMANDKEV_CACHE_DIR` を変えている場合は、公式プリセットの `--weights` を `kev pull` が表示する `weights_path` に置き換えてください。2 つの YAML は `backbone.max_tokens` が違うため、`--feature-cache` は共有しないでください。

`recall_at_budget` は 1 に近いほど、`span_ece` と `guard_fpr` は 0 に近いほど、`guard_f1` は 1 に近いほど良い値です。合成データの値はパイプラインが動くことの確認用で、モデルの実力の比較には使えません。自分のトレースや公開コーパスで比べてください。

## 所要時間とメモリの目安

| 環境 | 目安 |
| :--- | :--- |
| 合成データ + `train_default.yaml` | 数秒（ダウンロード不要） |
| Mac（MLX）+ `preset_qwen3_0.6b.yaml` | バックボーンの初回ダウンロード（約 1.2 GB）のあと、データ量と epochs に比例。メモリはバックボーン約 1.2 GB + アダプター数 MB |
| NVIDIA GPU + `preset_qwen3_0.6b.yaml` | GPU メモリは T4 15 GB 級で足りる目安。`backbone.micro_batch_size` はプリセットの値から始める |
| NVIDIA GPU + `preset_qwen3.5_4b.yaml` | より大きな GPU メモリが必要。T4 では `backbone.micro_batch_size: 4` の目安 |
| Google Colab | [Colab 学習ガイド](colab_training.ja.md) の GPU 別表を参照 |

実測値ではないものは「目安」としています。手元のデータ量・バックボーン・GPU で変わります。

## 注意

- 重みとデータセットはコミットしないでください。`.safetensors` / `.npz` / `.jsonl` は `.gitignore` の対象です。
- 配信・取り込みに使うのは、`kev calibrate` が終わった後の `model.safetensors` と `model.head_meta.json` の組です。
- Colab と手元で学習・配信するときは、CommandKev の版をそろえてください。重みのメタデータの形式（`schema_version`）が違うと読み込めません。
- 学習用の YAML は **学習テンプレート**、`kev pull` で取得するモデルは **公式プリセット** と呼び分けています。
