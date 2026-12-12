# Google Colab で学習する

[English](colab_training.en.md) ・ [モデルを学習する（Mac / NVIDIA GPU）](training.ja.md)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kewton/CommandKev/blob/main/notebooks/colab_quickstart.ipynb)

Google Colab の NVIDIA GPU ランタイム（無料枠 **T4**、**L4**、**A100**）で、CommandKev のアダプターとヘッドを学習し、較正済みの重みを手元へ持ち帰る手順です。持ち帰るのは数 MB のアダプターとヘッドだけで、バックボーンは手元の Kev が Hugging Face から自動で取得します。PyTorch で学習した重みは、Mac（MLX）でも変換なしに使えます。

> [!NOTE]
> このページは Colab 実機での実行を前提とした手順です。初回はノートブックを 1 回実行して、手元の版で最後まで通ることを確認してください。時間とメモリの数値は、実測の出典がないものは「目安」としています。

## このガイドの位置づけ

- 1 クリックで試すだけなら [`notebooks/colab_quickstart.ipynb`](../notebooks/colab_quickstart.ipynb) を使ってください。Part 1（公式プリセットの体感）→ Part 2（学習・較正・評価）→ Part 3（重みの確認とダウンロード）をフォームだけで完走します。
- このページは、設定値・Drive の使い方・持ち帰り方・トラブル時の詳細を確認するためのリファレンスです。
- Mac と NVIDIA GPU の手元での学習は [モデルを学習する](training.ja.md) を参照してください。

## 1. 全体の流れ

1. 学習データを用意して Google Drive に置きます（手元で作って上げるか、Colab の中で `kev extract` / `kev corpus build` で作ります）。
2. Colab に CommandKev を入れます。`train` extra を使い、Colab に最初から入っている CUDA 版 PyTorch を再利用します。`server` extra は不要です。
3. `kev train` → `kev calibrate` →（任意で）`kev eval` を実行し、結果を Drive に保存します。
4. 較正が終わった後の `model.safetensors` と `model.head_meta.json` を手元にダウンロードします。
5. 手元で使います。GUI の **＋ Colab 等からモデルを取り込む**、または `kev up --weights ... --config ...`（`kev serve` も同じ）です。

## 2. GPU と dtype

CommandKev は CUDA デバイスの Compute Capability（`major >= 8`）と `torch.cuda.is_bf16_supported(including_emulation=False)` を見て dtype を選びます。T4 のように `bf16` ネイティブ非対応の GPU でも、クラッシュせずに `float16` / `float32` へフォールバックします。

| Colab GPU | VRAM | Compute Capability | 推奨テンプレートと `micro_batch_size` の目安 |
| :--- | :---: | :---: | :--- |
| **T4（無料枠）** | 15 GB | 7.5 (Turing) | `preset_qwen3_0.6b.yaml` / `preset_qwen3.5_0.8b.yaml`（`micro_batch_size: 16`）、`preset_qwen3.5_4b.yaml`（`micro_batch_size: 4〜8`） |
| **L4** | 24 GB | 8.9 (Ada) | 全テンプレートが快適（`preset_qwen3.5_4b.yaml`: `micro_batch_size: 16〜24`） |
| **A100** | 40 / 80 GB | 8.0 (Ampere) | 全テンプレートが高速（`micro_batch_size: 24〜32`） |

バックボーンは凍結したままなので、GPU メモリの大半はバックボーンが使います。アダプターとヘッドは数 MB です。保存される `.safetensors` は常に `float32` です。

## 3. Google Drive と版をそろえる

Colab のランタイムはアイドル切断や上限時間で `/content` が消えます。**モデルキャッシュはローカル SSD、学習データ・Feature Cache・チェックポイント・ログは Google Drive** に分けるのがおすすめです。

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

Colab と手元の CommandKev は**同じ版**にそろえてください。重みのメタデータの形式（`schema_version`）が違うと読み込めません。このガイドでは版を `<version>` と書きます。手元の版に合わせて読み替えてください。

```bash
pip install 'commandkev[train]==<version>'
```

リポジトリから入れる場合も、同じ版のタグを使ってください。

```bash
git clone --branch v<version> https://github.com/Kewton/CommandKev.git
```

Gated モデルやレート制限のために Hugging Face トークンを使う場合は、Colab Secrets から読み込みます。

```python
import os

from google.colab import userdata

os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
```

## 4. インストール

`train` extra だけを入れます。Colab の CUDA 版 PyTorch を上書きしないよう、`torch` extra は入れません。

```bash
pip install 'commandkev[train]==<version>'
kev --help
```

`git clone` から入れる場合は、仮想環境を作らずに `pip install -e '.[train]'` で入れます。

```bash
cd /content/CommandKev
pip install -e '.[train]'
kev --help
```

GPU が見えているか確かめます。

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

## 5. 学習データを用意する

合成データで動作確認するなら、Colab の中で作れます。

```bash
kev extract --synthetic 24 --out-dir "$KEV_DRIVE_ROOT/data/smoke" --val-ratio 0.25 --group-key task_id
```

自分のトレースや公開 SWE コーパスを使う場合は、Drive の `$KEV_DRIVE_ROOT/data/corpus` に置くか、Colab の中で作ります。公開コーパスの取り込みには `train` extra の `datasets` を使います。

```bash
kev corpus build --out-dir "$KEV_DRIVE_ROOT/data/corpus" --public-swe-resolved 200 --public-swe-unresolved 100
```

PyPI から入れた場合、設定 YAML はパッケージに同梱されています。次のコードで取り出します。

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

## 6. 学習・較正・評価

まずは `train_default.yaml`（ダミーのバックボーン）で、最後まで通ることを確かめます。

```bash
export RUN_DIR="$KEV_DRIVE_ROOT/runs/smoke_$(date +%Y%m%d_%H%M%S)"
export CACHE_FILE="$KEV_DRIVE_ROOT/cache/smoke_features.npz"

kev train --config /content/configs/train_default.yaml --data-dir "$KEV_DRIVE_ROOT/data/smoke" --out-dir "$RUN_DIR" --feature-cache "$CACHE_FILE" --backend torch --epochs 3
kev calibrate --weights "$RUN_DIR/model.safetensors" --config /content/configs/train_default.yaml --data-dir "$KEV_DRIVE_ROOT/data/smoke" --feature-cache "$CACHE_FILE" --backend torch
kev eval --weights "$RUN_DIR/model.safetensors" --config /content/configs/train_default.yaml --data-dir "$KEV_DRIVE_ROOT/data/smoke" --feature-cache "$CACHE_FILE" --budget 500 --backend torch
kev bench --config /content/configs/train_default.yaml --weights "$RUN_DIR/model.safetensors" --backend torch --num-runs 10 --num-spans 16
```

次に、実バックボーンで学習します。T4 では `preset_qwen3_0.6b.yaml` から始めてください。

```bash
export PRESET="/content/configs/preset_qwen3_0.6b.yaml"
export RUN_DIR="$KEV_DRIVE_ROOT/runs/qwen3_0.6b_$(date +%Y%m%d_%H%M%S)"
export CACHE_FILE="$KEV_DRIVE_ROOT/cache/qwen3_0.6b_features.npz"

kev train --config "$PRESET" --data-dir "$KEV_DRIVE_ROOT/data/corpus" --out-dir "$RUN_DIR" --feature-cache "$CACHE_FILE" --backend torch
kev calibrate --weights "$RUN_DIR/model.safetensors" --config "$PRESET" --data-dir "$KEV_DRIVE_ROOT/data/corpus" --feature-cache "$CACHE_FILE" --backend torch
kev eval --weights "$RUN_DIR/model.safetensors" --config "$PRESET" --data-dir "$KEV_DRIVE_ROOT/data/corpus" --feature-cache "$CACHE_FILE" --budget 500 --backend torch --result-json "$RUN_DIR/eval.json"
```

`--feature-cache` を Drive に置くと、ランタイムが切れて再実行してもバックボーンの再推論を省略できます。`kev train` は起動時に `--out-dir` の `train_log.jsonl` を初期化するので、やり直すときは新しい `--out-dir` を指定し、`--feature-cache` だけ共有してください。

## 7. 重みを持ち帰る

Drive の `$RUN_DIR` から、**較正が終わった後の 2 ファイル**をダウンロードします。

```text
model.safetensors
model.head_meta.json
```

`weights.py` は読み込み時に `.safetensors` の SHA-256 を `head_meta.json` の `weights_sha256` と照合します。`best.safetensors` と `model.head_meta.json` を組み合わせると `WeightCompatibilityError` になります。`best.safetensors` を使うときは、同じく較正後の `best.head_meta.json` と組にしてください。

学習テンプレートから配信用の `serve_config.yaml` を作っておくと、手元での配信が 1 コマンドになります。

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

`serve_default.yaml` と `serve_qwen3_0.6b.yaml` は学習した重みには使わないでください。バックボーンの指定が学習時と一致しないためです。

## 8. 手元で使う

### GUI で取り込む

`kev gui` の **モデル** タブで **＋ Colab 等からモデルを取り込む** を開き、`model.safetensors` と `model.head_meta.json` を選びます。学習テンプレートには、Colab で使ったものと同じ YAML（例: `preset_qwen3_0.6b.yaml`）を割り当てます。`head_meta` の `backbone_id` と一致するテンプレートが「✓ backbone 一致」として表示されます。

### CLI で配信する

```bash
kev up --weights model.safetensors --config serve_config.yaml --mode shadow
kev status
kev down
```

`kev serve` でも同じ設定を使えます。

```bash
kev serve --config serve_config.yaml --weights model.safetensors --backend mlx --mode shadow --port 8081
```

Mac では `--backend mlx`、NVIDIA GPU / CPU では `--backend torch` を指定します。バックボーンは初回利用時に Hugging Face から自動で取得されます。

## 9. colab-mcp で半自動化する

Google 公式の [`colab-mcp`](https://github.com/googlecolab/colab-mcp) を MCP クライアント（Antigravity / Claude Code / Cursor など）へ登録すると、ローカルの AI エージェントから Colab のセル実行とログ取得を操作できます。

- 既定ブラウザを Google Chrome にしてください。ヘッドレス完全無人実行はできず、ログイン済みの Chrome が接続元として必要です。
- `drive.mount()` の OAuth 承認は、初回だけユーザーがブラウザで行います。
- `colab-mcp` が開くノートブックは既定で CPU ランタイムです。学習前にメニューから T4 / L4 / A100 を選んでください。
- スクラッチノートブックの `/content` はセッション終了で消えます。重要なデータと重みは必ず Drive へ書き出してください。

## 10. トラブルシューティング

- **ランタイムが切れた**: 再接続して `drive.mount()` をやり直し、同じ `--feature-cache` と新しい `--out-dir` で再実行します。
- **`WeightCompatibilityError`**: 持ち帰った `model.safetensors` と `model.head_meta.json` の組が違うか、`schema_version` が手元の CommandKev と違います。版をそろえ、較正後の 2 ファイルを組で持ってきてください。
- **`backbone_id` が違う**: GUI で取り込むときに、学習で使ったのと同じ学習テンプレートを割り当ててください。
- **`bf16` の警告が出る**: T4 では正常です。`float16` / `float32` へ自動でフォールバックしています。
- **ディスクが足りない**: `uv sync` は CUDA 版 PyTorch を別途ダウンロードします。このガイドの `pip install 'commandkev[train]==<version>'` は Colab の PyTorch を使うため、追加のダウンロードはありません。
