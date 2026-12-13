# Google Colab で学習する

[English](colab_training.en.md) ・ [モデルを学習する（Mac / NVIDIA GPU）](training.ja.md)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kewton/CommandKev/blob/main/notebooks/colab_quickstart.ipynb)

Google Colab の NVIDIA GPU ランタイム（無料枠 **T4**、**L4**、**A100**）で、CommandKev のアダプターとヘッドを学習し、較正済みの重みを手元へ持ち帰る手順です。持ち帰るのは数 MB のアダプターとヘッドだけで、バックボーンは手元の Kev が Hugging Face から自動で取得します。PyTorch で学習した重みは、Mac（MLX）でも変換なしに使えます。

> [!NOTE]
> このページの Colab 固有の Python コード（環境変数、設定の取り出し、`serve_config.yaml` の作成、zip の作成）は、Drive のパスを一時フォルダに置き換えてネットワーク無しで実行して確認しています。クイックスタートのノートブックは、Colab の T4 で見本データと `preset_qwen3_0.6b.yaml` を使い、推論・学習・学習した重みでの推論まで実行して確認しています。このページの手順を Colab で 1 つずつ実行すること、L4 / A100、ほかのテンプレートは未確認です。時間とメモリの数値は、実測の出典がないものは「目安」としています。

## このガイドの位置づけ

- 1 クリックで試すだけなら [`notebooks/colab_quickstart.ipynb`](../notebooks/colab_quickstart.ipynb) を使ってください。Part 1（見本での推論）→ Part 2（見本データでの学習・較正・評価）→ Part 3（学習した重みでの推論）→ Part 4（重みの確認とダウンロード、任意）をフォームだけで完走します。
- このページは、設定値・Drive の使い方・持ち帰り方・トラブル時の詳細を確認するためのリファレンスです。
- Mac と NVIDIA GPU の手元での学習は [モデルを学習する](training.ja.md) を参照してください。

## 1. 全体の流れ

1. 学習データを用意して Google Drive に置きます（手元で作って上げるか、Colab の中で `kev extract` / `kev corpus build` で作ります）。
2. Colab に CommandKev を入れます。`train` extra を使い、Colab に最初から入っている CUDA 版 PyTorch を再利用します。`server` extra は不要です。
3. `kev train` → `kev calibrate` →（任意で）`kev eval` を実行し、結果を Drive に保存します。
4. `model.safetensors` と `model.head_meta.json`、および `serve_config.yaml` を手元にダウンロードします。
5. 手元で使います。GUI の **＋ Colab 等からモデルを取り込む**、または `kev up --weights ... --config ...`（`kev serve` も同じ）です。

## 2. GPU と dtype

CommandKev は CUDA デバイスの Compute Capability（`major >= 8`）と `torch.cuda.is_bf16_supported(including_emulation=False)` を見て dtype を選びます。T4 のように `bf16` ネイティブ非対応の GPU でも、クラッシュせずに `float16` / `float32` へフォールバックします。

| Colab GPU | VRAM | Compute Capability | 推奨テンプレートと `backbone.micro_batch_size` の目安 |
| :--- | :---: | :---: | :--- |
| **T4（無料枠）** | 15 GB | 7.5 (Turing) | `preset_qwen3_0.6b.yaml` / `preset_qwen3.5_0.8b.yaml`（`backbone.micro_batch_size: 16`）、`preset_qwen3.5_4b.yaml`（`backbone.micro_batch_size: 4〜8`） |
| **L4** | 24 GB | 8.9 (Ada) | 全テンプレートが快適（`preset_qwen3.5_4b.yaml`: `backbone.micro_batch_size: 16〜24`） |
| **A100** | 40 / 80 GB | 8.0 (Ampere) | 全テンプレートが高速（`backbone.micro_batch_size: 24〜32`） |

バックボーンは凍結したままなので、GPU メモリの大半はバックボーンが使います。アダプターとヘッドは数 MB です。保存される `.safetensors` は常に `float32` です。メモリが足りないときは、設定 YAML の `backbone.micro_batch_size` を下げてください。

### GPU を選ぶ

クイックスタートのノートブックは `metadata.accelerator` に GPU を指定しているので、Colab で開くと T4 が選ばれます。選ばれていないときは、**ランタイム → ランタイムのタイプを変更 → ハードウェア アクセラレータ: T4 GPU** を選び、もう一度実行してください。`colab-mcp` が開くスクラッチノートブックには、この指定は効きません。

### CPU で動いてしまったときの見分け方

- 環境のセルの `gpu_report()` が `No CUDA GPU detected` と表示します。
- ノートブックは実モデルの処理（Part 1 の `preset`、Part 2 と Part 3 の実バックボーン）の前で例外で止まり、GPU への切り替え方と CPU で続ける方法を表示します。設定の `CONTINUE_ON_CPU`（既定オフ）をオンにしたときだけ CPU で最後まで進みます。CPU では 1 リクエストに数十秒かかります。
- 結果の `fallback_used=True` は実モデルの結果ではありません。`fallback_reason` が `timeout` なら制限時間、`semaphore_timeout` なら前のリクエストの処理待ちです。案内には GPU の有無も表示します。
- ノートブックが自分で起動するサーバーだけ `timeout_ms` を 120000 にします。手元に持ち帰る `serve_config.yaml` と `kev serve` の既定は 300 ms のままです。

## 3. Drive と環境変数

Colab のランタイムはアイドル切断や上限時間で `/content` が消えます。**モデルキャッシュはローカル SSD、学習データ・Feature Cache・チェックポイント・ログは Google Drive** に分けるのがおすすめです。

**重要:** `!` や `%%bash` のセルで実行した `export` は、次のセルに残りません。環境変数は Python セルの `os.environ[...]` で設定してください。以降の `%%bash` セルは、その環境変数を引き継ぎます。

まず、Python セルで Drive をマウントします。

```python
from google.colab import drive

drive.mount("/content/drive")
```

次に、Python セルでパスを設定します。`RUN_DIR` と `CACHE_FILE` は、後の「重みを持ち帰る」でも同じものを使います。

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

Gated モデルやレート制限のために Hugging Face トークンを使う場合は、Colab Secrets から読み込みます（Python セル）。

```python
import os

from google.colab import userdata

os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
```

## 4. インストール

Colab と手元の CommandKev は**同じ版**にそろえてください。重みのメタデータの形式（`schema_version`）が違うと読み込めません。このガイドでは版を `<version>` と書きます。手元の版に合わせて読み替えてください。

### PyPI から入れる（推奨）

Colab の CUDA 版 PyTorch を上書きしないよう、`torch` extra は入れません。`train` extra だけを入れます（`server` extra は不要です）。次のブロックは `%%bash` セルで実行します。

```bash
pip install 'commandkev[train]==<version>'
kev --help
```

設定ファイルは `/content/configs` に取り出します（Python セル）。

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

### git clone から入れる

同じ版のタグを使います。次のブロックは `%%bash` セルで実行します。

```bash
git clone --branch v<version> https://github.com/Kewton/CommandKev.git
cd /content/CommandKev
pip install -e '.[train]'
kev --help
```

`git clone` した場合、設定はリポジトリ直下の `./configs` にあります。Python セルで `os.environ["KEV_CONFIGS_DIR"] = "/content/CommandKev/configs"` を設定してください。

`pip install -e` の直後は、起動済みの IPython カーネルが新しい `.pth` を読み込んでおらず、同じカーネルから `import commandkev` すると `ModuleNotFoundError` になることがあります。その場合はランタイムを再起動してから、上の設定セルをやり直してください。

GPU が見えているか確かめます（`%%bash` セル）。

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

## 5. 学習データを用意する

合成データで動作確認するなら、Colab の中で作れます（`%%bash` セル）。

```bash
kev extract --synthetic 24 --out-dir "$KEV_DRIVE_ROOT/data/smoke" --val-ratio 0.25 --group-key task_id
```

自分のトレースを使う場合も、`kev extract` の `--out-dir` をそのまま `--data-dir` に渡します。

```bash
kev extract --traces "$KEV_DRIVE_ROOT/data/traces.jsonl" --out-dir "$KEV_DRIVE_ROOT/data/my_traces" --val-ratio 0.25 --group-key task_id
```

公開 SWE コーパスを作る場合（`%%bash` セル）。`train` extra の `datasets` を使います。

```bash
kev corpus build --out-dir "$KEV_DRIVE_ROOT/data/corpus" --public-swe-resolved 200 --public-swe-unresolved 100
```

`kev corpus build` は `--out-dir` の下に `repo_stratified_task_split/` と `unseen_repo_split/` を作ります。学習の `--data-dir` には **split のフォルダ** を渡してください。親フォルダを渡すと、エラーにならず 0 件で学習が終わってしまいます。

- `repo_stratified_task_split/`: タスク単位で train / val / test に分割
- `unseen_repo_split/`: リポジトリ単位で分割（val / test は学習で見ていないリポジトリ）

## 6. 学習・較正・評価

まずは `train_default.yaml`（ダミーのバックボーン）で、最後まで通ることを確かめます。次のブロックは `%%bash` セルで実行します。

```bash
kev train --config "$KEV_CONFIGS_DIR/train_default.yaml" --data-dir "$KEV_DRIVE_ROOT/data/smoke" --out-dir "$RUN_DIR" --feature-cache "$CACHE_FILE" --backend torch --epochs 3
kev calibrate --weights "$RUN_DIR/model.safetensors" --config "$KEV_CONFIGS_DIR/train_default.yaml" --data-dir "$KEV_DRIVE_ROOT/data/smoke" --feature-cache "$CACHE_FILE" --backend torch
kev eval --weights "$RUN_DIR/model.safetensors" --config "$KEV_CONFIGS_DIR/train_default.yaml" --data-dir "$KEV_DRIVE_ROOT/data/smoke" --feature-cache "$CACHE_FILE" --budget 500 --backend torch --result-json "$RUN_DIR/eval.json"
kev bench --config "$KEV_CONFIGS_DIR/train_default.yaml" --weights "$RUN_DIR/model.safetensors" --backend torch --num-runs 10 --num-spans 16
```

次に、実バックボーンで学習します（`%%bash` セル）。T4 では `preset_qwen3_0.6b.yaml` から始めてください。`--data-dir` は `repo_stratified_task_split/` を指定します。評価では `--eval-split test` を使えます。

```bash
kev train --config "$KEV_CONFIGS_DIR/preset_qwen3_0.6b.yaml" --data-dir "$KEV_DRIVE_ROOT/data/corpus/repo_stratified_task_split" --out-dir "$RUN_DIR" --feature-cache "$CACHE_FILE" --backend torch
kev calibrate --weights "$RUN_DIR/model.safetensors" --config "$KEV_CONFIGS_DIR/preset_qwen3_0.6b.yaml" --data-dir "$KEV_DRIVE_ROOT/data/corpus/repo_stratified_task_split" --feature-cache "$CACHE_FILE" --backend torch
kev eval --weights "$RUN_DIR/model.safetensors" --config "$KEV_CONFIGS_DIR/preset_qwen3_0.6b.yaml" --data-dir "$KEV_DRIVE_ROOT/data/corpus/repo_stratified_task_split" --eval-split test --budget 500 --backend torch --result-json "$RUN_DIR/eval.json"
```

`--feature-cache` を Drive に置くと、ランタイムが切れて再実行してもバックボーンの再推論を省略できます。`kev train` は起動時に `--out-dir` の `train_log.jsonl` を初期化するので、やり直すときは新しい `--out-dir` を指定し、`--feature-cache` だけ共有してください。

`kev train` は既定で最良の重みを `model.safetensors` に戻す（`restore_best`）ので、通常は `model.safetensors` をそのまま持ち帰れます。`best.safetensors` を使う場合は、Colab の中で先に `kev calibrate --weights "$RUN_DIR/best.safetensors" ...` を実行してください。

## 7. 重みを持ち帰る

Drive の `$RUN_DIR` から、**較正が終わった後のファイル**をダウンロードします。最低限必要なのは次の 2 つです。

```text
model.safetensors
model.head_meta.json
```

`weights.py` は読み込み時に `.safetensors` の SHA-256 を `head_meta.json` の `weights_sha256` と照合します。`best.safetensors` と `model.head_meta.json` を組み合わせると `WeightCompatibilityError` になります。`best.safetensors` を使うときは、そのファイルに対して `kev calibrate` を実行し、`best.head_meta.json` と組にしてください。

手元での配信に使う `serve_config.yaml` も、同じ `$RUN_DIR` に作ります（Python セル）。`RUN_DIR` は 3 章で設定したものと同じです。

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

別の学習テンプレートで学習した場合は、`KEV_TRAIN_CONFIG` をその YAML 名に合わせてください（既定は `preset_qwen3_0.6b.yaml`）。

持ち帰るファイルを zip にまとめます（Python セル）。`serve_config.yaml` を含め、存在すれば `train_log.jsonl`・`eval.json`・`calibration.json` も入れます。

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

最後にダウンロードします（Colab の Python セル）。

```python
from google.colab import files

files.download(str(zip_path))
```

手元では、ダウンロードした zip を展開してから `kev up` を使ってください。

## 8. 手元で使う

### GUI で取り込む

`kev gui` の **モデル** タブで **＋ Colab 等からモデルを取り込む** を開き、`model.safetensors` と `model.head_meta.json` を選びます。学習テンプレートには、Colab で使ったものと同じ YAML（例: `preset_qwen3_0.6b.yaml`）を割り当てます。`head_meta` の `backbone_id` と一致するテンプレートが「✓ backbone 一致」として表示されます。

### CLI で配信する

```bash
kev up --weights model.safetensors --config serve_config.yaml --mode shadow
kev status
kev down
```

`kev serve` でも同じ設定を使えます。`serve_config.yaml` の `backend: auto` が選ばれるため、`--backend` は省略できます。

```bash
kev serve --config serve_config.yaml --weights model.safetensors --mode shadow --port 8081
```

Mac では MLX、NVIDIA GPU / CPU では PyTorch が選ばれます。バックボーンは初回利用時に Hugging Face から自動で取得されます。

手元に保存済みのバックボーンを使う場合は、設定 YAML で `backbone.backbone_id` を学習時と完全に一致させたまま、`backbone.model_path` にローカルディレクトリを指定してください（例: `backbone_id: "Qwen/Qwen3-0.6B-Base"`、`model_path: "/path/to/models/Qwen3-0.6B-Base"`）。`~` は展開されないため、絶対パスを書きます。`backbone_id` が違うと `WeightCompatibilityError` になります。

学習した重みには、`serve_default.yaml` と `serve_qwen3_0.6b.yaml` を使わないでください。`serve_default.yaml` は実モデルの重みで読み込みエラーになり、`serve_qwen3_0.6b.yaml` は `backbone.max_tokens`（128）が学習時（256）と違うため、結果が黙って変わります。

## 9. colab-mcp で半自動化する

Google 公式の [`colab-mcp`](https://github.com/googlecolab/colab-mcp) を MCP クライアント（Antigravity / Claude Code / Cursor など）へ登録すると、ローカルの AI エージェントから Colab のセル実行とログ取得を操作できます。

- **既定ブラウザを Google Chrome にしてください。** ヘッドレス完全無人実行はできず、ログイン済みの Chrome が接続元として必要です。macOS の既定ブラウザが Safari のままだと、Private Network Access (PNA) 制限でローカル WebSocket 接続がブロックされ、`open_colab_browser_connection` がタイムアウトします。
- `drive.mount()` の OAuth 承認は、初回だけユーザーがブラウザで行います。
- `colab-mcp` が開くノートブックは既定で CPU ランタイムです。学習前にメニューから T4 / L4 / A100 を選んでください。クイックスタートの `metadata.accelerator` はここには効きません。
- スクラッチノートブックの `/content` はセッション終了で消えます。重要なデータと重みは必ず Drive へ書き出してください。

## 10. トラブルシューティング

- **学習が 0 件で終わる**: `--data-dir` にコーパスの親フォルダを渡しています。`repo_stratified_task_split/` または `unseen_repo_split/` を指定してください。
- **`pip install -e` の後で `ModuleNotFoundError`**: 起動済みカーネルが `.pth` を読み込んでいません。ランタイムを再起動し、設定セルをやり直してください。
- **ランタイムが切れた**: 再接続して `drive.mount()` と設定セルをやり直し、同じ `--feature-cache` と新しい `--out-dir` で再実行します。
- **`WeightCompatibilityError`**: 持ち帰った `model.safetensors` と `model.head_meta.json` の組が違うか、`schema_version` が手元の CommandKev と違います。版をそろえ、較正後の 2 ファイルを組で持ってきてください。
- **`backbone_id` が違う**: GUI で取り込むときに、学習で使ったのと同じ学習テンプレートを割り当ててください。ローカルのバックボーンを使う場合は `backbone.model_path` を指定し、`backbone_id` は変えないでください。
- **`bf16` の警告が出る**: T4 では正常です。`float16` / `float32` へ自動でフォールバックしています。
- **GPU が使われず `fallback_used=True` になる**: 実行環境が CPU です。**ランタイム → ランタイムのタイプを変更 → T4 GPU** を選ぶとランタイムが新しくなるので、**最初のセルから実行し直してください**。`CONTINUE_ON_CPU` がオフなら、`fallback_used=True` になる前に実モデルの処理の前で例外で止まり、切り替え方を表示します。CPU のまま進める場合だけ `CONTINUE_ON_CPU` をオンにします（1 リクエストに数十秒かかります）。`fallback_reason` が `timeout` なら制限時間、`semaphore_timeout` なら前のリクエストの処理待ちです。原因は `kev logs` の末尾に出ます。
- **ディスクが足りない**: `uv sync` は CUDA 版 PyTorch を別途ダウンロードします。このガイドの `pip install 'commandkev[train]==<version>'` は Colab の PyTorch を使うため、追加のダウンロードはありません。
