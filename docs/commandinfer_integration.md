# CommandInfer 統合ガイド（3ファイル以内）

`CommandKev` を `CommandInfer` の **Fast Signal Lane（`/v1/kev/*`）** として組み込むための最小手順（**変更対象 3 ファイル以内**）です。
運用環境に合わせて以下の 2 パターンから選択できます。

- **パターン A（推奨：FastAPI ゲートウェイ / oMLX・vLLM プロキシ同居）**: 同一 FastAPI サーバーに `create_kev_router()` をマウントし、Heavy Lane（30B 生成モデル）と共通の `asyncio.Semaphore` で GPU 競合を調停する構成。
- **パターン B（現行 `CommandInfer` CLI / RunPod ランタイム向けサイドカー起動）**: `kev serve` をサブプロセス／サイドカーとして起動し、`COMMANDKEV_BASE_URL` 経由で `CommandAgent` へ提供する構成。

---

## パターン A: FastAPI サブルーター統合＋GPU Semaphore 共有（変更 2〜3 ファイル）

### 1. 依存追加（`pyproject.toml` — 1 ファイル目）

```toml
dependencies = [
    # 既存依存 ...
    "commandkev[mlx,server]",  # Apple Silicon の場合（NVIDIA GPU は "commandkev[torch,server]"）
]
```

### 2. FastAPI アプリへマウント＆セマフォ共有（サーバーエントリポイント — 2 ファイル目）

Heavy Lane（生成リクエスト）と Fast Signal Lane（`/v1/kev/*`）で同じ `asyncio.Semaphore` を共有します。`CommandKevEngine` はセマフォ獲得待ち時間も含めて `timeout_ms`（デフォルト `300ms`）で監視し、Heavy Lane が GPU を占有していても自動で `HeuristicBackend` へ **Fail-Open** します。

```python
import asyncio
from fastapi import FastAPI
from commandkev.cli import _build_serving_backend
from commandkev.config import load_serve_config
from commandkev.core.engine import CommandKevEngine
from commandkev.server import create_kev_router

app = FastAPI(title="CommandInfer")

# Heavy Lane（生成モデル）と共有する GPU 調停セマフォ
gpu_semaphore = asyncio.Semaphore(1)

kev_cfg = load_serve_config("configs/kev_serve.yaml")
kev_backend = _build_serving_backend(kev_cfg)
kev_engine = CommandKevEngine(kev_cfg, backend=kev_backend, gpu_semaphore=gpu_semaphore)

# 1行で /v1/kev/{score_spans, guard, sessions/{id}/events, sessions/{id}, health, metrics} をマウント
app.include_router(create_kev_router(kev_engine, gpu_semaphore=gpu_semaphore))

# Heavy Lane 側（例: /v1/chat/completions）も同一セマフォを使用:
# async with gpu_semaphore:
#     return await heavy_lane_generate(request)
```

### 3. 設定ファイル配置（`configs/kev_serve.yaml` — 3 ファイル目）

導入初期は **`mode: "shadow"`** で開始し、既存のワークフローを一切ブロック・削除せずにレイテンシとスコアを監査します。

```yaml
backend: "auto"          # Apple Silicon は mlx、NVIDIA は torch を自動選択
mode: "shadow"           # 検証完了後に "active" へ切替
timeout_ms: 300          # セマフォ待ち込みの Fail-Open タイムアウト
session_ttl_seconds: 1800
max_sessions: 256
repeat_failure_threshold: 0.7
scope_drift_threshold: 0.7
weights_path: "artifacts/kev/model.safetensors"
extra_head_paths: {}     # 例: { "test_log": "artifacts/kev/test_log.safetensors" }

backbone:
  kind: "auto"           # Apple Silicon は mlx、NVIDIA は torch を自動選択
  backbone_id: "Qwen/Qwen3-0.6B-Base"
  hidden_size: 1024
  max_tokens: 128
  truncation_strategy: head_tail
  micro_batch_size: 24
  device: auto

adapter:
  hidden_size: 64
  intermediate_size: 128
  num_attention_heads: 4
  num_key_value_heads: 4
  head_dim: 16
  chunk_sizes: [4, 4]
  encoder_layers_per_level: [1, 1]
  max_position_embeddings: 256
```

> 公式プリセット `qwen3-0.6b`（`Qwen/Qwen3-0.6B-Base`）の設定例は `configs/serve_qwen3_0.6b.yaml` にあります。公式プリセットを使う場合は `kev pull qwen3-0.6b` で SHA-256 検証済みの重みを取得してから `weights_path` にそのパスを指定します。自分で学習した重みを使う場合は、`serve_qwen3_0.6b.yaml` ではなく、学習に使った YAML から作った `serve_config.yaml` を使ってください（作り方は [学習ガイド](training.ja.md) の「serve_config.yaml を作る」を参照）。

---

## パターン B: 現行 `CommandInfer`（`runtime/entrypoint.sh` / `cli.py`）向けサイドカー起動（変更 2 ファイル）

現行の `CommandInfer` は RunPod / vLLM 向けオーケストレータのため、FastAPI ゲートウェイを持たない環境では `kev serve` をローカル／コンテナ内サイドカーとして併用できます。

### 1. コンテナ起動スクリプト（`runtime/entrypoint.sh` — 1 ファイル目）

`vllm serve` を `exec` する直前に、`ENABLE_COMMANDKEV=1` 時のみバックグラウンドで Fast Signal Lane を起動します（ポート `8081`）。

```bash
if is_truthy "${ENABLE_COMMANDKEV:-false}"; then
  log "Starting CommandKev Fast Signal Lane on 127.0.0.1:${KEV_PORT:-8081} (mode=${KEV_MODE:-shadow})"
  # 公式プリセットを使う場合（初回に SHA-256 検証つきで自動ダウンロード）
  #   kev serve --preset qwen3-0.6b --mode "${KEV_MODE:-shadow}" --host 127.0.0.1 --port "${KEV_PORT:-8081}" &
  # 自前の重みを使う場合（学習時の設定から作った serve_config.yaml を使います）
  kev serve \
    --config "${KEV_CONFIG:-/workspace/kev/serve_config.yaml}" \
    --weights "${KEV_WEIGHTS:-/workspace/kev/model.safetensors}" \
    --mode "${KEV_MODE:-shadow}" \
    --host 127.0.0.1 \
    --port "${KEV_PORT:-8081}" &
fi
```

`serve_config.yaml` は、学習に使った YAML の `backbone` と `adapter` から作ります。作り方は [学習ガイド](training.ja.md) の「serve_config.yaml を作る」を参照してください。`serve_default.yaml` はヒューリスティック / ダミー用で、実モデルの重みはバックボーンの次元が合わず読み込みエラーになります。

### 2. 子プロセス環境変数注入（`cli.py` または `batch.py` — 2 ファイル目）

既存の `COMMANDINFER_*` 環境変数注入ブロックへ `COMMANDKEV_BASE_URL` を 1 行追加します。

```python
env["COMMANDKEV_BASE_URL"] = os.environ.get("COMMANDKEV_BASE_URL", "http://127.0.0.1:8081/v1/kev")
```

---

## Shadow Mode → 本番切替の推奨運用手順

1. **Shadow Mode 起動**: `mode: "shadow"` でマウントまたは起動し、`GET /v1/kev/health` が `"status": "ok"` を返すことを確認。
2. **データ抽出・学習・較正**: 収集したトレース JSONL と `git diff` を以下へ投入：
   ```bash
   kev extract --traces logs/agent_traces.jsonl --out-dir data/kev --group-key task_id
   kev train --config configs/train_default.yaml --data-dir data/kev --out-dir artifacts/kev
   kev calibrate --weights artifacts/kev/model.safetensors --config configs/train_default.yaml --data-dir data/kev
   ```
3. **ゲート確認**:
   ```bash
   kev eval --weights artifacts/kev/model.safetensors --config configs/train_default.yaml --data-dir data/kev --budget 500
   ```
   `recall_at_budget >= 0.95`、`guard_fpr` が許容範囲内、`latency_p95_ms <= 150ms` を確認後、`mode: "active"` へ切り替えます。
4. **クロスプラットフォーム配布**: NVIDIA GPU Pod 上で学習・較正した `model.safetensors` と `model.head_meta.json` のペアを、そのまま Apple Silicon（M3 Ultra 等）へコピーすれば変換なしで `backend: "mlx"` からロードできます。
