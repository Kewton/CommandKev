# Google Colab 学習ガイド & Apple Silicon (MLX) 重み持ち帰り手順

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kewton/CommandKev/blob/main/notebooks/colab_quickstart.ipynb)

> [!TIP]
> **まず 1 クリックで試す:** [`notebooks/colab_quickstart.ipynb`](../notebooks/colab_quickstart.ipynb) は Part 1（公式プリセットの体感）→ Part 2（学習・較正・評価）→ Part 3（重みの確認とダウンロード）を Colab フォームだけで完走します。このページは、各手順の設定値・Drive の使い方・トラブル時の詳細を確認するためのリファレンスです。

Google Colab の NVIDIA GPU ランタイム（無料枠 **T4** および **L4 / A100**）上で CommandKev の学習パイプライン（`kev extract` → `kev train` → `kev calibrate` → `kev eval`）を実行し、較正済みの重み（`.safetensors` + `<stem>.head_meta.json`）を**変換なし**でローカルの Apple Silicon（MLX）へ持ち帰るための手順書です。

あわせて、Google 公式 [`colab-mcp`](https://github.com/googlecolab/colab-mcp) を用いてローカル AI エージェントから Colab 上の実験・学習を半自動実行する手順と注意点もまとめます。

---

## 1. GPU 別スペックと自動 dtype フォールバック挙動

CommandKev は起動時に CUDA デバイスの Compute Capability（`major >= 8`）および `torch.cuda.is_bf16_supported(including_emulation=False)` を判定し、T4 のような `bf16` ネイティブ非対応 GPU でもクラッシュせずに安全動作します。

| Colab GPU | VRAM | Compute Capability | `HuggingFaceBackbone` dtype | `TorchSignalBackend` AMP (`use_amp: true`) | 推奨プリセット・`micro_batch_size` 目安 |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **T4（無料枠）** | 15 GB | 7.5 (Turing) | `float16` へ自動フォールバック（警告ログ出力） | `float32` へ自動フォールバック（警告ログ出力） | `preset_qwen3_0.6b.yaml` / `preset_qwen3.5_0.8b.yaml`（`micro_batch_size: 16`）、`preset_qwen3.5_4b.yaml`（`micro_batch_size: 4〜8`） |
| **L4** | 24 GB | 8.9 (Ada) | `bfloat16`（ネイティブ） | `bfloat16` AMP | 全プリセット快適（`preset_qwen3.5_4b.yaml`: `micro_batch_size: 16〜24`） |
| **A100** | 40 / 80 GB | 8.0 (Ampere) | `bfloat16`（ネイティブ） | `bfloat16` AMP | 全プリセット高速（`micro_batch_size: 24〜32`） |

> [!NOTE]
> `TorchSignalBackend`（PHOTON Adapter + Multi-Heads）は数 MB と軽量なため、T4 では数値安定性と MLX パリティ維持を優先して `float32` へフォールバックします。一方、サイズが大きい凍結 `HuggingFaceBackbone` は T4 15GB VRAM に 4B モデルを収めるため `float16` へ自動フォールバックします。保存される `.safetensors` は常に contiguous `float32` になります。

---

## 2. Google Drive マウントとディレクトリ配置方針

Colab ランタイムはアイドル切断（最大 90 分）や上限時間（最大 12 時間）で `/content` 配下が揮発します。**モデルキャッシュは高速なローカル SSD、学習データ・Feature Cache・チェックポイント・ログは Google Drive** に分離配置するのが推奨です。

```python
from google.colab import drive

drive.mount("/content/drive")
```

```bash
# 永続化先（Google Drive）
export KEV_DRIVE_ROOT="/content/drive/MyDrive/commandkev"
mkdir -p "$KEV_DRIVE_ROOT/data" "$KEV_DRIVE_ROOT/cache" "$KEV_DRIVE_ROOT/runs"

# HuggingFace モデルキャッシュは高速なローカル SSD へ配置（Drive 上は I/O が遅いため非推奨）
export HF_HOME="/content/.cache/huggingface"
mkdir -p "$HF_HOME"
```

Gated モデルやレート制限回避のために HuggingFace トークンを使う場合は、Colab Secrets から読み込みます。

```python
import os
from google.colab import userdata

os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
```

---

## 3. インストール手順（Colab プリインストール PyTorch の活用）

### 方法 A（推奨・高速）: `pip install -e ".[train]"`

Colab にプリインストール済みの CUDA 版 PyTorch をそのまま再利用するため、数十秒でセットアップが完了します。

```bash
cd /content
git clone https://github.com/Kewton/CommandKev.git
cd /content/CommandKev

# 既存の CUDA 版 torch を上書きせず、CommandKev + transformers/datasets のみ導入
pip install -e ".[train]"

# GPU・CLI 認識確認
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
kev --help
```

> [!TIP]
> - `pyproject.toml` は PEP 639（`setuptools>=77`）を使用しているため、`pip install` に `--no-build-isolation` は付けず標準のビルド分離でインストールしてください（Colab 既定の古い `setuptools` で失敗するのを防ぎます）。
> - Colab の既定 `transformers` が古い場合は `pip install -U transformers` で Qwen3 / Qwen3.5 対応版へ更新してください。
> - `pip install -e` 実行直後、`kev` CLI はサブプロセスとしてそのまま動作しますが、**同一の稼働中 IPython カーネルから直接 `import commandkev` する場合**は、起動済みカーネルが新規 `.pth` を読み込んでいないため `ModuleNotFoundError` になることがあります。その場合はランタイムを再起動するか、セル先頭で `import importlib, sys; sys.path.insert(0, "/content/CommandKev/src"); importlib.invalidate_caches()` を実行してください。

### 方法 B（ロックファイル厳密再現）: `uv sync --extra torch --extra train`

`uv.lock` に完全一致する環境を再現したい場合に使用します。

```bash
pip install uv
cd /content/CommandKev
uv sync --extra torch --extra train

# uv sync は .venv を作成するため、以降すべてのコマンドは `uv run` 経由で実行する
uv run kev --help
```

> [!WARNING]
> `uv sync --extra torch --extra train` は `.venv` 内に PyPI 版 `torch`＋CUDA ライブラリ（約 3〜4 GB）を別途ダウンロードします。Colab のディスク空き容量と CUDA ドライバ互換に注意してください。

---

## 4. 一気通貫パイプライン実行（Smoke Test → 実 Backbone 学習）

### 4-1. スモークテスト（`DummyBackbone` / 数秒で完走）

まず `configs/train_default.yaml`（`backbone.kind: "dummy"`）で、Drive への全出力（データ・Feature Cache・チェックポイント・ログ）と MLX 非搭載環境での動作を確認します。

```bash
export RUN_DIR="$KEV_DRIVE_ROOT/runs/smoke_$(date +%Y%m%d_%H%M%S)"
export CACHE_FILE="$KEV_DRIVE_ROOT/cache/dummy_features.npz"

# 1. 合成データ生成 & リーク防止分割（task_id 単位）
kev extract \
  --synthetic 24 \
  --out-dir "$KEV_DRIVE_ROOT/data/smoke" \
  --val-ratio 0.25 \
  --group-key task_id

# 2. 学習（Feature Cache を Drive へアトミック保存）
kev train \
  --config configs/train_default.yaml \
  --data-dir "$KEV_DRIVE_ROOT/data/smoke" \
  --out-dir "$RUN_DIR" \
  --feature-cache "$CACHE_FILE" \
  --backend torch \
  --epochs 5

# 3. 較正（model.head_meta.json をインプレース更新、Feature Cache 再利用）
kev calibrate \
  --weights "$RUN_DIR/model.safetensors" \
  --config configs/train_default.yaml \
  --data-dir "$KEV_DRIVE_ROOT/data/smoke" \
  --feature-cache "$CACHE_FILE" \
  --backend torch

# 4. 評価（Feature Cache 再利用）
kev eval \
  --weights "$RUN_DIR/model.safetensors" \
  --config configs/train_default.yaml \
  --data-dir "$KEV_DRIVE_ROOT/data/smoke" \
  --feature-cache "$CACHE_FILE" \
  --budget 500 \
  --backend torch
```

### 4-2. 実 Backbone 学習（`Qwen/Qwen3-0.6B-Base` / `Qwen/Qwen3.5-4B-Base`）

実データ（`kev extract --traces ...` または `kev corpus build ...`）を `$KEV_DRIVE_ROOT/data/corpus` へ配置し、プリセット YAML を指定して学習します。

```bash
export PRESET="configs/preset_qwen3_0.6b.yaml"  # L4/A100 なら configs/preset_qwen3.5_4b.yaml も可
export RUN_DIR="$KEV_DRIVE_ROOT/runs/qwen3_0.6b_$(date +%Y%m%d_%H%M%S)"
export CACHE_FILE="$KEV_DRIVE_ROOT/cache/qwen3_0.6b_features.npz"

kev train \
  --config "$PRESET" \
  --data-dir "$KEV_DRIVE_ROOT/data/corpus" \
  --out-dir "$RUN_DIR" \
  --feature-cache "$CACHE_FILE" \
  --backend torch

kev calibrate \
  --weights "$RUN_DIR/model.safetensors" \
  --config "$PRESET" \
  --data-dir "$KEV_DRIVE_ROOT/data/corpus" \
  --feature-cache "$CACHE_FILE" \
  --backend torch

kev eval \
  --weights "$RUN_DIR/model.safetensors" \
  --config "$PRESET" \
  --data-dir "$KEV_DRIVE_ROOT/data/corpus" \
  --feature-cache "$CACHE_FILE" \
  --budget 500 \
  --backend torch | tee "$RUN_DIR/eval_report.json"
```

### 4-3. ランタイム切断耐性・リカバリ方針

- **Feature Cache（`.npz`）**: `kev train` の 1 エポック目で全 train/val テキストの Backbone 特徴抽出が完了した直後に、一時ファイル経由（`os.replace`）でアトミック保存されます。ランタイム切断後に再実行しても `--feature-cache` を同じパスへ指定すれば、**Backbone 再推論ゼロ**で即座に再学習・較正・評価を再開できます。
- **チェックポイント**: 検証損失が改善するたびに `$RUN_DIR/best.safetensors` + `$RUN_DIR/best.head_meta.json` が Drive へアトミック保存されます。
- **再実行時の注意**: `kev train` は起動時に `--out-dir` 内の `train_log.jsonl` を初期化するため、切断後のやり直し時は**新しい `--out-dir`**（例: `runs/qwen3_0.6b_retry1`）を指定し、`--feature-cache` のみ既存ファイルを共有してください。

---

## 5. Apple Silicon（MLX）への重み持ち帰り手順（変換なし）

### 5-1. 回収する成果物ペア

Google Drive（`$RUN_DIR`）から、**必ず較正（`kev calibrate`）完了後のペア 2 ファイル**をローカル Apple Silicon マシンへダウンロードします。

```text
model.safetensors
model.head_meta.json
```

> [!CAUTION]
> `weights.py` はロード時に `.safetensors` の SHA-256 ダイジェストを `head_meta.json` の `weights_sha256` と厳密照合します。`best.safetensors` と `model.head_meta.json` のような別ファイルの組み合わせは `WeightCompatibilityError` になります。また、Colab とローカル Apple Silicon 間で CommandKev の `schema_version`（現行 `"0.1.1"`）を揃えてください。

### 5-2. ローカル Apple Silicon（MLX）でのロード・推論・サービング

```bash
# ローカル Apple Silicon リポジトリ直下で実行
mkdir -p artifacts/from_colab
cp ~/Downloads/model.safetensors ~/Downloads/model.head_meta.json artifacts/from_colab/

# MLX バックエンドでそのまま評価・ベンチマーク
uv run kev eval \
  --weights artifacts/from_colab/model.safetensors \
  --config configs/preset_qwen3_0.6b.yaml \
  --data-dir /path/to/local_val_data \
  --backend mlx \
  --budget 500

uv run kev bench \
  --weights artifacts/from_colab/model.safetensors \
  --config configs/preset_qwen3_0.6b.yaml \
  --backend mlx \
  --num-runs 20 \
  --num-spans 16

# Shadow Mode でローカル FastAPI サーバーを起動して検証
uv run kev serve \
  --config configs/serve_default.yaml \
  --weights artifacts/from_colab/model.safetensors \
  --backend mlx \
  --mode shadow \
  --port 8081
```

> [!TIP]
> ローカルの MLX 環境で HuggingFace Hub の代わりにローカル保存済みモデルディレクトリを参照したい場合は、設定 YAML で **`backbone.backbone_id` を学習時と完全一致させたまま**、`backbone.model_path` にローカルディレクトリを指定してください（例: `backbone_id: "Qwen/Qwen3-0.6B-Base"`, `model_path: "~/models/Qwen3-0.6B-Base"`）。`backbone_id` が異なると `WeightCompatibilityError` が発生します。

### 5-3. ローカル GUI（`kev gui`）で使う

持ち帰った重みは、ローカル GUI のモデルタブ「モデルを取り込む」からブラウザ操作だけで登録・検証・推論切替できます。画面付きの手順は [GUI チュートリアル §6](tutorial/gui.ja.md#6-colab-で学習したモデルを取り込む)（[English](tutorial/gui.en.md#6-import-a-model-trained-on-colab)）を参照してください。

```bash
uv run kev gui --workspace workspace   # http://127.0.0.1:8081/ui/
```

1. **モデル** タブ →「モデルを取り込む（Colab 等で学習した重み）」で `model.safetensors` と `model.head_meta.json` を選択（任意で `$RUN_DIR/train_log.jsonl` と、`kev calibrate --result-json calibration.json` / `kev eval --result-json eval.json` で保存した結果ファイルも同梱すると、学習曲線・較正結果・評価指標がそのまま表示されます）
2. **学習設定（プリセット）** に学習時と同じ YAML（例: `preset_qwen3_0.6b.yaml`）を選択。`head_meta` の `backbone_id` と一致するプリセットが「✓ backbone 一致」として先頭に表示されます
3. **取り込む** を押すと、取り込み前に次を検証し、`workspace/models/<name>/` へ登録します
   - `head_meta.json` のスキーマ・`schema_version`
   - `model.safetensors` の SHA-256 と `weights_sha256` の一致（`best.safetensors` との取り違えはここでエラー）
   - テンソルのキー・形状・有限性
   - プリセット指定時は `backbone_id` / `backbone.hidden_size` / `adapter.*` の一致（不一致ならエラー）
4. モデル詳細の **推論で使う** で MLX（または PyTorch）へ切り替え、推論タブの Score Spans / Guard で動作確認。プリセットを割り当てていれば、ローカルデータでの **較正 / 評価 / ベンチ** も GUI から実行できます

> [!NOTE]
> 取り込み時にプリセットを割り当てなかった場合も推論はできます。後からモデル詳細の「学習設定を割り当てる」でプリセットを指定すると、較正・評価・ベンチが有効になります。
>
> 代替として `uv run kev gui --presets-dir artifacts` で起動すると、`artifacts/from_colab/` が読み取り専用モデル `preset:from_colab` として表示されます（推論切替のみ、較正・評価・ベンチ不可）。

### 5-4. クロスプラットフォーム数値パリティ確認

ローカル Apple Silicon（MLX + PyTorch CPU 共存環境）で、持ち帰った重みの完全一致を確認できます。

```python
import numpy as np
from commandkev.config import load_train_config
from commandkev.schemas import SpanItem
from commandkev.train.trainer import build_trainable_backend

cfg = load_train_config("configs/train_default.yaml")  # 実モデル時は対応プリセットを指定
weights = "artifacts/from_colab/model.safetensors"

pt = build_trainable_backend(cfg, backend_name="torch")
mx = build_trainable_backend(cfg, backend_name="mlx")
pt.load_weights(weights)
mx.load_weights(weights)

spans = [
    SpanItem(span_id="s1", text="Traceback File src/calc.py ZeroDivisionError", protected=True),
    SpanItem(span_id="s2", text="tests/test_utils.py::test_ok PASSED in 0.01s"),
]
out_pt = pt.score_spans(intent="Fix ZeroDivisionError in src/calc.py", spans=spans)
out_mx = mx.score_spans(intent="Fix ZeroDivisionError in src/calc.py", spans=spans)

max_diff = float(np.max(np.abs(np.array(out_pt.calibrated_probs) - np.array(out_mx.calibrated_probs))))
print(f"max_abs_diff={max_diff:.2e}")
```

**許容誤差の目安**:
- **同一 Backbone 特徴入力 / `DummyBackbone` での Adapter + Head 一致**: `atol=1e-4`（`tests/parity/test_mlx_torch_parity.py` で自動検証）
- **実 LLM Backbone（Colab `HuggingFaceBackbone` vs Apple Silicon `MlxNativeBackbone`）込みの E2E 比較**: `atol=1e-3`、特徴コサイン類似度 `> 0.999`

---

## 6. `colab-mcp` を使った半自動実験・学習ワークフロー

Google 公式の `colab-mcp` を MCP クライアント（Antigravity / Claude Code / Cursor 等）へ登録すると、ローカル AI エージェントから Colab GPU ランタイム上のセル実行・ログ取得を直接操作できます。

### 6-1. MCP クライアント設定例

```json
{
  "mcpServers": {
    "colab-mcp": {
      "command": "uvx",
      "args": ["git+https://github.com/googlecolab/colab-mcp"]
    }
  }
}
```

### 6-2. 推奨実行フロー

1. **Chrome 接続**: MCP ツール（`open_colab_browser_connection` 等）を呼び出し、Google アカウントでログイン済みの Chrome ブラウザで Colab へ接続する（ランタイムタイプは T4 / L4 / A100 を選択）。
2. **Drive マウントの初回承認（重要）**: 最初のセルで `from google.colab import drive; drive.mount("/content/drive")` を実行し、**ユーザーが Chrome 上の OAuth 承認ポップアップを 1 回クリック**してマウントを完了させる。
3. **エージェントへの委譲**: マウント完了後、ローカル AI エージェントからリポジトリ clone → `pip install -e ".[train]"` → `kev extract / train / calibrate / eval` の各セルを順次実行させ、JSON サマリや `train_log.jsonl` を取得してハイパーパラメータ調整・評価ゲート確認を回す。
4. **成果物回収**: 完了後、Google Drive（`$KEV_DRIVE_ROOT/runs/<run>/model.safetensors` と `model.head_meta.json`）をローカル Apple Silicon へ同期し、5 章の手順で MLX ロード・パリティ確認を行う。

### 6-3. `colab-mcp` 運用上の注意点

- **既定ブラウザを Google Chrome に設定（必須）**: ヘッドレス完全無人実行はできず、Google ログイン済みの Chrome ウィンドウが接続元として必要です。macOS の既定ブラウザが **Safari** のままだと Private Network Access (PNA) 制限でローカル WebSocket 接続がブロックされ `open_colab_browser_connection` がタイムアウトするため、事前に OS のデフォルトブラウザを Google Chrome へ変更してください。
- **GPU ランタイムへの切替**: `colab-mcp` が新規オープンするスクラッチノートブックは既定で CPU ランタイムで起動するため、GPU 学習を行う前に Chrome 上の Colab メニュー（`ランタイム -> ランタイムのタイプを変更`）から **T4 / L4 / A100 GPU** を選択してください。
- **スクラッチノートブック仕様**: `colab-mcp` が開く環境は一時的なスクラッチノートブックとして扱われるため、`/content` 配下のコード・データはセッション終了で消えます。重要なデータ・Feature Cache・重みは必ず Google Drive（`/content/drive/MyDrive/...`）へ書き出してください。
- **Google Drive OAuth 承認**: `drive.mount()` の認可ダイアログは MCP エージェント単独では突破できないため、必ず初回のみユーザーがブラウザ上で承認してください。
- **タイムアウト時の再接続**: 長時間学習やアイドルでランタイムが切れた場合は、Chrome 側で再接続 → `drive.mount()` 再実行 → 同じ `--feature-cache`（Drive 上の `.npz`）を指定して新しい `--out-dir` で再実行すれば、特徴抽出をやり直さずに復帰できます。
- **リポジトリ衛生**: ダウンロードした `.safetensors` / `.npz` / `.jsonl` は `.gitignore` 対象です。誤って Git コミットしないよう注意してください。
