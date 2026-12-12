# GUI チュートリアル（`kev gui`）

[English](gui.en.md) | 日本語

ブラウザ GUI（`kev gui`）を使って、データの作成から学習・評価、外部で学習したモデルの取り込み、推論の確認、API 呼び出しまでを一通り体験するチュートリアルです。リポジトリを新しくクローンし、空のワークスペースから始めて、この手順どおりに再現できます。

- 画面のスクリーンショットは日本語 UI で撮影しています（英語版のチュートリアルは英語 UI）。
- 操作クリップ（GIF）は日英共通で、英語 UI で撮影したものです。
- 所要時間：プリセットのダウンロードを除いて約 15 分（学習にはダミーのバックボーンを使うので、数秒で終わります）。

---

## 1. はじめに

GUI でできること：

| タブ | できること |
| :--- | :--- |
| **データ** | データセットの作成（合成データ・トレースのアップロード・公開 SWE コーパス）、一覧、中身のプレビュー、削除 |
| **学習** | データセットと設定プリセットを選んで学習。学習 → 較正 → 評価を 1 つのジョブとして続けて実行し、学習曲線をリアルタイムに表示 |
| **ジョブ** | 実行中・完了したジョブの一覧、ステップごとの状態、実行した `kev` コマンド、ログ、キャンセル |
| **モデル** | モデルの詳細（ヘッド、学習曲線、評価・較正・ベンチの結果）、較正・評価・ベンチの実行、外部（Google Colab など）で学習した重みの取り込み |
| **推論** | 推論に使うモデルの切り替え、Score Spans と Guard の動作確認、セッション、`curl` の例、API エンドポイントの一覧 |

全体の流れ：

```text
 データ ──▶ 学習 ──▶ 評価・較正・ベンチ ──▶ 推論で使う ──▶ API (/v1/kev/*)
 (データタブ)  (学習タブ)    (モデルタブ)             (推論タブ)       エージェントから呼び出す
                              ▲
             Colab などで学習した重み ── 取り込み（モデルタブ）
```

GUI は管理画面（`/ui/`）と推論 API（`/v1/kev/*`）を **1 つのプロセス** で提供します。GUI で選んだモデルが、そのまま API で使われるモデルになります。

---

## 2. インストールと起動

```bash
git clone https://github.com/Kewton/CommandKev.git && cd CommandKev
uv sync --extra mlx --extra torch --extra server   # Apple Silicon 以外は --extra torch --extra server

# 推論で使う公式プリセット（qwen3-0.6b）をダウンロード（SHA-256 を検証）
uv run kev pull qwen3-0.6b

uv run kev gui            # http://127.0.0.1:8081/ui/ をブラウザで開く
```

`kev pull` で保存したプリセット（`~/.cache/commandkev/presets/`）は、`kev gui` を起動するとモデル一覧に自動で表示されます。プリセットを読み込んだ状態で起動したい場合は、次のようにします（未ダウンロードなら自動でダウンロードします）。

```bash
uv run kev gui --model preset:qwen3-0.6b
```

主なオプション：

| オプション | 既定値 | 説明 |
| :--- | :--- | :--- |
| `--workspace` | `./workspace` | データセット・モデル・ジョブを保存するフォルダ |
| `--port` / `--host` | `8081` / `127.0.0.1` | 待ち受けるポートとアドレス |
| `--model` | なし（ヒューリスティック） | 起動時に推論で使うモデル（ワークスペースのモデル名、または `preset:<名前>`） |
| `--backend` | `auto` | `--model` の推論バックエンド（`auto` / `mlx` / `torch`） |
| `--mode` | `active` | `active` または `shadow`（[7 章](#7-推論を試す)を参照） |
| `--presets-dir` | なし（`./artifacts/presets` → `kev pull` の保存先の順に探索） | 読み取り専用プリセットの置き場所。指定時はそのフォルダ → `kev pull` の保存先の順に探索 |
| `--configs-dir` | `./configs`、なければパッケージ同梱プリセット | 学習設定プリセット（YAML）の置き場所 |
| `--allow-host` | なし | 追加で許可する `Host` ヘッダー（複数指定可。[10 章](#10-安全上の注意)を参照） |

**公式プリセットの取得**：`kev pull` を使わなくても、**モデル** タブの「公式プリセット」で **Pull** を押すと、1 クリックでダウンロードできます（SHA-256 を検証）。学習設定プリセット（YAML）は、`--configs-dir` を指定しなければカレントの `./configs` を使い、それが無い場合はパッケージ同梱のプリセットにフォールバックします。

**言語の切り替え**：画面右上のメニューで「日本語 / EN」を切り替えます。初回はブラウザの言語設定に従います。

![起動直後の画面](assets/ja/01-start.png)

ヘッダーには、推論中のモデル（起動直後は `heuristic`）、バージョン、ワークスペースのフォルダ名が表示されます。

---

## 3. データを用意する

**データ** タブの「データセットを作成」には 3 つの作成方法があります。

| 方法 | 内容 | 向いている用途 |
| :--- | :--- | :--- |
| **合成データ** | テストログ・grep 出力・ガード用の例を自動生成 | 動作確認、チュートリアル |
| **トレースをアップロード** | エージェントの実行記録（`AgentTraceRecord` 形式の JSONL）から学習データを抽出 | 自分のエージェントのデータで学習したいとき |
| **公開 SWE コーパス** | Hugging Face の `SWE-bench/SWE-smith-trajectories` などから構築 | 本格的な学習 |

ここでは合成データを作ります。データセット名に `tutorial-syn` と入力し、**合成データを生成** を押します。

![合成データのフォーム](assets/ja/02-data-synthetic-form.png)

数秒で作成ジョブが終わり、一覧に表示されます。行をクリックすると、パラメータと中身のプレビュー（split とファイルを選択）が表示されます。

![データセットの詳細](assets/ja/03-data-detail.png)

公開 SWE コーパスのフォームでは、resolved / unresolved の件数と、学習に使わないリポジトリ（ホールドアウト）を指定できます。

![公開 SWE コーパスのフォーム](assets/ja/04-data-corpus-form.png)

データセットの構造は 2 種類あります。

- **flat**：合成データとトレースから作ったデータセット。split は 1 つ（`(flat)`）で、中に train / val / test が入っています。
- **corpus**：公開 SWE コーパスから作ったデータセット。分け方の違う 2 つの split を持ちます。
  - `repo_stratified_task_split`：タスク単位で分割。同じリポジトリのタスクが train と val/test の両方に入ることがあります。
  - `unseen_repo_split`：リポジトリ単位で分割。val/test は学習で見ていないリポジトリだけになり、汎化性能の確認に向いています。

> [!NOTE]
> CLI（`kev extract` や `kev corpus build`）で `workspace/datasets/<名前>/` に作ったデータセットも、自動で一覧に表示されます。ローカルのリポジトリでテストを実際に動かす `git replay`（`kev corpus build --replay-repo ...`）は、安全のため CLI 専用です。

操作の流れ（GIF）：

![データタブの操作](../assets/gui-1-data.gif)

---

## 4. 学習する

データセットの詳細で **このデータで学習** を押すか、**学習** タブを開きます。

**設定プリセット** の選び方：

| プリセット | バックボーン | 用途 |
| :--- | :--- | :--- |
| `train_default.yaml` | ダミー（`dummy-hash-64`） | 動作確認。数秒で終わり、ダウンロードも不要 |
| `preset_qwen3_0.6b.yaml` | `Qwen/Qwen3-0.6B-Base` | 実用モデル。軽量で Apple Silicon でも学習しやすい |
| `preset_qwen3.5_0.8b.yaml` / `preset_qwen3.5_4b.yaml` | Qwen3.5 系 | より大きなモデル。GPU（Colab など）向け |

Qwen のプリセットを選ぶと、初回にバックボーンのダウンロードと特徴抽出が必要になる旨の注意が表示されます。

![Qwen プリセットを選んだとき](assets/ja/05-train-preset-qwen.png)

このチュートリアルでは `train_default.yaml` を使います。モデル名に `tutorial-dummy`、epochs に `3` を入力します。

- **上書き** 欄（epochs / backend / learning_rate / micro_batch_size / seed）は、空欄ならプリセットの値を使います。
- **学習後の処理** で「較正」「評価」にチェックを入れると、学習 → 較正 → 評価を 1 つのジョブとして続けて実行します。

![学習フォーム](assets/ja/06-train-form.png)

**学習を開始** を押すと、「進捗」に学習曲線と評価結果が表示されます。

![学習の進捗と評価結果](assets/ja/07-train-progress.png)

**学習曲線の読み方**：`train_loss`（学習データの損失）と `val_loss`（検証データの損失）がともに下がっていれば順調です。`train_loss` だけが下がり続けて `val_loss` が上がり始めたら、過学習のサインです（epochs を減らす、データを増やす）。

**ジョブの確認とキャンセル**：**ジョブ** タブで、ステップごとの状態、実際に実行した `kev` コマンド、stdout / stderr のログを確認できます。実行中のジョブは **キャンセル** で止められます。学習・較正・評価・ベンチは、GPU の取り合いを避けるため 1 件ずつ順番に実行されます。

![ジョブの詳細](assets/ja/08-jobs-detail.png)

操作の流れ（GIF）：

![学習タブの操作](../assets/gui-2-train.gif)

---

## 5. モデルを評価・比較する

**モデル** タブで `tutorial-dummy` をクリックします。下の「操作」から、別のデータセットや split（`val` / `test`）での **較正**・**評価**・**ベンチ** を実行できます。ここでは **ベンチ** を押して、推論の遅延を測ります。

![モデルの詳細](assets/ja/09-model-detail.png)

**評価（eval.json）** の主な指標：

| 指標 | 意味 | 良い方向 |
| :--- | :--- | :--- |
| `recall_at_budget` | トークン予算内に、残すべきスパン（エラー行など）をどれだけ残せたか | 1 に近いほど良い |
| `span_ece` | スパンの確率の較正誤差（予測した確率と実際の正解率のずれ） | 0 に近いほど良い |
| `guard_f1` | Guard の判定の F1 スコア | 1 に近いほど良い |
| `guard_fpr` | Guard の誤検知率（止めなくてよい操作を止めた割合） | 0 に近いほど良い |
| `latency_p50_ms` / `latency_p95_ms` | 評価時の推論遅延（中央値 / 95 パーセンタイル） | 小さいほど良い |

- **較正（calibration.json）**：較正の前後で NLL と ECE がどう変わったかを表示します。後の値が小さくなっていれば、確率が実際の正解率に近づいています。
- **ベンチ（bench.json）**：`score_spans` と `guard` の推論遅延（p50 / p95）です。
- **比較**：一覧の「主要指標」列で、モデルどうしの `recall_at_budget` / `guard_f1` / `guard_fpr` / `span_ece` を並べて比べられます。

> [!NOTE]
> ダミーのバックボーンで合成データを学習すると、指標はほぼ満点になります。これは動作確認用の結果で、実際の精度ではありません。

---

## 6. Colab で学習したモデルを取り込む

Google Colab などで学習した重みは、モデルタブ下部の「モデルを取り込む」から登録できます（Colab での学習手順は [Colab ガイド](../colab_training.md) を参照）。

1. `model.safetensors` と `model.head_meta.json`（必須）を選びます。`train_log.jsonl` / `eval.json` / `calibration.json` も選ぶと、学習曲線や評価結果がそのまま表示されます。
2. `head_meta` の内容（バックボーン、次元、ヘッド）が表示され、バックボーンの一致する学習設定が「✓ backbone 一致」として自動で選ばれます。
3. モデル名を入力して **取り込む** を押します。

![取り込みフォーム](assets/ja/10-import-form.png)

取り込み時には次の内容を検証します。問題があれば登録せずにエラーを表示します。

- `head_meta.json` の形式とバージョン
- `model.safetensors` の SHA-256 が `head_meta` の記録と一致するか（較正前の `best.safetensors` との取り違えはここでエラーになります）
- テンソルの名前・形・値（NaN や無限大がないか）
- 学習設定を割り当てた場合は、バックボーンと次元が一致するか

取り込んだモデルは「取込: colab」の印付きで一覧に表示されます。学習設定を割り当てておけば、ローカルでの較正・評価・ベンチもできます。

![モデル一覧](assets/ja/11-models-list.png)

> [!TIP]
> このチュートリアルでは、4 章で学習したモデルのファイルを Colab の成果物の代わりに使っています。

---

## 7. 推論を試す

**推論** タブで、推論に使うモデルを選んで **切り替え** を押します。ここでは公式プリセット `commandkev-multilang-v0.1/qwen3-0.6b` を選びます。

![切り替えの確認](assets/ja/12-inference-switch-confirm.png)

切り替えについて：

- 切り替え中のリクエストには、ヒューリスティックで応答します（Fail-Open。`fallback_reason: "switching"`）。API が止まることはありません。
- 旧モデルを解放してから新モデルを読み込むので、メモリを二重に使いません。
- 切り替えると、すべてのセッションがリセットされます。

![推論中のモデル](assets/ja/13-inference-model.png)

### Score Spans（ツール出力の圧縮）

テストログなどを貼り付けて **score_spans を実行** を押すと、スパン（行のまとまり）ごとの重要度と、トークン予算内で残すスパンが表示されます。

- **保護**：Traceback や `FAILED` 行など、必ず残すスパン
- **選択 / 除外**：トークン予算内に残す / 捨てるスパン
- `calibrated_prob`：重要である確率（較正済み）
- バッジ：使われたバックエンド、Fail-Open の有無、モード（`active` / `shadow`）、遅延

![Score Spans の結果](assets/ja/14-score-spans.png)

### Guard（実行前のチェック・Experimental）

**guard を実行** は、これから実行する操作（`proposed_action`）について、同じ失敗の繰り返し（`repeat_failure`）と作業範囲からの逸脱（`scope_drift`）の確率を返し、閾値を超えると `BLOCK` になります。

> [!WARNING]
> このプレイグラウンドで試せるのは、実行前にチェックする **Pre-Tool の `GuardHead`（Experimental）** です。v0.1 プリセットの `GuardHead` は、このような短い手書きの入力では判定が不安定です。下の例でも、作業範囲内のテスト実行なのに `scope_drift` で `BLOCK` になっています。本番での使用はおすすめしません。
>
> 本番で使える **Post-Tool Stateful Guard v2**（同じエラーの繰り返しや、編集しないまま探索が続く停滞を検知して、1 行の Soft Nudge を返す機能）は、ツールの実行後に呼び出します。使い方は [AI エージェント組み込みガイド](../agent_integration.ja.md) を参照してください。

「セッション」では、セッションにイベント（`failure` / `edit` / `bash_ok` / `read_only` など）を送り、応答の `advisory`（Guard v2 の判定）を確認できます。同じエラーの `failure` を 3 回送ると、`recommended_nudge` が返ります（`active` モードのとき）。

![Guard とセッション](assets/ja/15-guard-session.png)

各フォームの下には、同じリクエストを送る `curl` の例が表示されるので、そのままコピーしてターミナルで試せます。

**Shadow Mode**：`kev gui --mode shadow` で起動すると、圧縮もブロックも Soft Nudge も行わず、「本来ならどうしていたか」だけをサーバーのログに記録します。結果のバッジは `mode: shadow` になります。本番に導入するときは shadow から始めてください。

操作の流れ（GIF）：

![推論タブの操作](../assets/gui-3-inference.gif)

---

## 8. API として使う

推論タブ下部の「API エンドポイント」に、使えるエンドポイントの一覧が表示されます。

![API エンドポイント](assets/ja/16-api-endpoints.png)

| メソッド | パス | 用途 |
| :--- | :--- | :--- |
| `POST` | `/v1/kev/score_spans` | ツール出力の圧縮と Guard v2 の判定（`tool_name` / `is_error` / `session_id` を渡す） |
| `POST` | `/v1/kev/guard` | 実行前のチェック（Experimental） |
| `POST` | `/v1/kev/sessions/{id}/events` | セッションへのイベント記録 |
| `DELETE` | `/v1/kev/sessions/{id}` | セッションの削除 |
| `GET` | `/v1/kev/health` | ヘルスチェック（モデル・モード・ヘッド） |
| `GET` | `/v1/kev/metrics` | リクエスト数・遅延・圧縮率・Soft Nudge の発火回数など |

```bash
curl -s http://127.0.0.1:8081/v1/kev/health
curl -s http://127.0.0.1:8081/v1/kev/metrics
```

**Swagger UI**（http://127.0.0.1:8081/docs）では、各エンドポイントの入出力を確認し、その場で実行できます。

![Swagger UI](assets/ja/17-swagger.png)

自分のエージェントに組み込む手順（Python クライアント、サンプルのエージェントループ、Claude Code のフック連携、Shadow Mode から本番への移行）は、[AI エージェント組み込みガイド](../agent_integration.ja.md) を参照してください。

---

## 9. トラブルシューティング

| 症状 | 確認すること |
| :--- | :--- |
| 推論の結果が `Fail-Open` になる | モデルの切り替え中（`switching`）、または応答が `timeout_ms`（既定 300ms）を超えた。切り替えが終わるのを待つ。学習ジョブと同時に動かしていないか確認する |
| 初回の学習・推論がとても遅い | Qwen のバックボーンを初回ダウンロードしている。進捗はジョブのログで確認できる |
| 操作すると `403` になる | GUI は `Host` ヘッダーと `Origin` を確認している。`127.0.0.1` / `localhost` 以外の名前でアクセスする場合は `--allow-host <名前>` を付けて起動する |
| ジョブが `failed` になる | ジョブタブでジョブを開き、`stderr` のログ末尾を確認する。実行されたコマンドも表示されるので、CLI で再現できる |
| プリセットがモデル一覧に出ない | `kev pull qwen3-0.6b` 済みか確認する。`kev gui --model preset:qwen3-0.6b` で起動するか、`--presets-dir` で置き場所を指定する |
| 取り込みで SHA-256 のエラーになる | `model.safetensors` と `model.head_meta.json` が同じ実行（較正後）の組か確認する。`best.safetensors` は使えない |

---

## 10. 安全上の注意

- GUI には **認証がありません**。既定では `127.0.0.1`（自分のマシン）だけで待ち受けます。
- **外部に公開しないでください。** `--host 0.0.0.0` などで公開すると、到達できる人は誰でもジョブの実行やモデルの削除ができます（起動時に警告が表示されます）。
- 変更を伴うリクエストは、`Host` ヘッダーがループバック（または `--allow-host` で許可した名前）で、`Origin` が一致する場合だけ受け付けます（CSRF と DNS リバインディングの対策）。
- アップロードやファイルの読み書きは、ワークスペース内に限られます。
- ローカルのリポジトリでテストを実際に動かす `git replay`（`kev corpus build --replay-repo`）は、GUI からは実行できません（CLI 専用）。

---

## 付録：スクリーンショットの再生成

スクリーンショットは `scripts/capture_gui_tutorial.py`（Playwright と Google Chrome を使用）で一括して作り直せます。使い方はスクリプト冒頭のコメントを参照してください。
