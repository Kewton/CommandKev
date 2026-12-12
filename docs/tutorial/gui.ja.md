# GUI チュートリアル（`kev gui`）

[English](gui.en.md) | 日本語

ブラウザ GUI（`kev gui`）で、稼働状況の確認から圧縮の体感、エージェントへの接続、カスタムモデルの学習・評価までを一通り体験するチュートリアルです。新しくインストールした環境と空のワークスペースから始めて、この手順どおりに再現できます。

- 画面のスクリーンショットは日本語 UI で撮影しています（英語版のチュートリアルは英語 UI）。
- 操作クリップ（GIF）は日英共通で、英語 UI で撮影したものです。
- 所要時間：プリセットのダウンロードを除いて約 15 分（学習にはダミーのバックボーンを使うので、数秒で終わります）。

---

## 1. はじめに

新しい GUI は **左サイドバー（2 セクション）＋ メインコンテンツ ＋ 右スライドイン詳細ドロワー** の構成です。起動直後は **ホーム** が開き、初見でも「今どう動いているか」「次に何をすればよいか」が分かるようになっています。

| セクション | 画面 | できること |
| :--- | :--- | :--- |
| **運用・体験** | **ホーム**（`#home`） | 稼働ステータス、`/v1/kev/metrics` のライブ KPI、3 ステップのクイックスタート、セッション一覧 |
| | **試す**（`#playground`） | 大規模ログの Before / After 圧縮比較と Guard v2 Soft Nudge の体感。Pre-Tool `/guard` は Experimental として分離 |
| | **接続ガイド**（`#integrate`） | 稼働 URL を反映した Claude Code / Python / `curl` のスニペット、全エンドポイント一覧 |
| | **モデル**（`#models`） | 公式プリセットとカスタムモデルの統合一覧、右ドロワー詳細、Colab 取込モーダル |
| **学習・実験 (Lab)** | **データ**（`#data`） | データセットの作成・一覧・プレビュー |
| | **学習**（`#train`） | 学習テンプレート（YAML）を選んで、学習 → 較正 → 評価を 1 ジョブで実行 |
| | **ジョブ**（`#jobs`） | 実行中・完了ジョブの一覧、実行コマンド、stdout / stderr、キャンセル |

全体の流れ：

```text
 ホーム ──▶ モデルを有効化 ──▶ 試す（圧縮 / Nudge） ──▶ 接続ガイド ──▶ エージェントから利用
 (#home)     (#models)          (#playground)             (#integrate)      /v1/kev/*

 Lab: データ ──▶ 学習 ──▶ モデル（評価・較正・ベンチ）
      (#data)    (#train)      (#models)
```

- 既定の画面は `#home` です。旧 `#inference` は `#playground` へ自動で読み替えられます。
- `#models?id=...` / `#train?dataset=...` / `#jobs?id=...` のディープリンクは引き続き使えます。
- GUI は管理画面（`/ui/`）と推論 API（`/v1/kev/*`）を **1 つのプロセス** で提供します。GUI で有効化したモデルが、そのまま API で使われるモデルになります。

---

## 2. インストールと起動

CLI をインストールし、環境を確認して既定のプリセットをダウンロードし、GUI を開きます。

```bash
# Apple Silicon（MLX）
uv tool install 'commandkev[mlx,server]'

# Linux / Windows（NVIDIA CUDA または CPU）：PyTorch + transformers
uv tool install 'commandkev[torch,server]'

kev doctor            # Python・推論バックエンド・server extra・プリセット・ローカルポートを確認
kev pull qwen3-0.6b   # 推論で使う公式プリセット（SHA-256 を検証）

kev gui --model preset:qwen3-0.6b   # http://127.0.0.1:8081/ui/ をブラウザで開く
```

初回起動時は、プリセットで推論できるようになる前にベースモデル（約 1.2 GB）をダウンロードします。`kev pull` は小さなヘッドの重み（約 896 KB）をダウンロードして SHA-256 を検証します。GUI は **ホーム** で開き、試す（Playground）・モデル・接続ガイドの各画面は以下で説明します。

`kev pull` で保存したプリセット（`~/.cache/commandkev/presets/`）は、`kev gui` を起動するとモデル一覧に自動で表示されます。先に GUI を開いてホームから有効化する場合は、`kev gui` を実行して「公式モデルを有効化」を押します（プリセット未取得のときだけ「qwen3-0.6b を有効化 (推奨)」と表示されます）。GUI を裏で動かす場合は `kev up --gui --model preset:qwen3-0.6b` を使います。`kev status` で URL とワークスペースを確認でき、`kev down` で停止します。

**チェックアウトから使う場合（開発向け）：** ツールをインストールする代わりに、リポジトリをクローンして extras を同期します。

```bash
git clone https://github.com/Kewton/CommandKev.git && cd CommandKev
uv sync --extra mlx --extra torch --extra server   # Apple Silicon 以外は --extra torch --extra server
```

以降のコマンドは `uv run` を付けて実行します（`uv run kev doctor`、`uv run kev pull qwen3-0.6b`、`uv run kev gui --model preset:qwen3-0.6b`）。

主なオプション：

| オプション | 既定値 | 説明 |
| :--- | :--- | :--- |
| `--workspace` | `./workspace` | データセット・モデル・ジョブを保存するフォルダ |
| `--port` / `--host` | `8081` / `127.0.0.1` | 待ち受けるポートとアドレス |
| `--model` | なし（ヒューリスティック） | 起動時に推論で使うモデル（ワークスペースのモデル名、または `preset:<名前>`） |
| `--backend` | `auto` | `--model` の推論バックエンド（`auto` / `mlx` / `torch`） |
| `--mode` | `active` | `active` または `shadow`（[4 章](#4-試すplayground)を参照） |
| `--presets-dir` | なし（`./artifacts/presets` → `kev pull` の保存先の順に探索） | 読み取り専用プリセットの置き場所。指定したディレクトリ、`kev pull` の保存先の順に探索 |
| `--configs-dir` | `./configs`、なければパッケージ同梱プリセット | 学習テンプレート（YAML）の置き場所 |
| `--allow-host` | なし | 追加で許可する `Host` ヘッダー（複数指定可。[11 章](#11-安全上の注意)を参照） |

**言語とテーマ**：サイドバー下部で言語（日本語 / English）とテーマ（Auto / Light / Dark）を切り替えます。初回はブラウザの言語設定と `prefers-color-scheme` に従います。

![起動直後のホーム](assets/ja/01-start.png)

サイドバー上部にはバージョンとワークスペース名、稼働ステータスが表示されます。緑ドットは実モデル稼働中、橙ドットは `heuristic` 待機中、青ドットは切替中です。

---

## 3. ホーム（`#home`）

ホームでは、いま何が起きているかを 1 画面で把握できます。

### 状態別ヒーローバナー

- **モデル未選択（`heuristic`）**：オンボーディング用の警告バナーが出ます。「公式モデルを有効化」を押すと、未取得なら Pull を開始し、完了を検知してから自動で推論モデルに切り替えます（取得済みなら即切り替え）。プリセット未取得のときだけ「qwen3-0.6b を有効化 (推奨)」と表示されます。「モデル一覧を見る」から手動で選ぶこともできます。
- **実モデル稼働中**：稼働モデル・backend・mode・backbone・API URL を表示し、「今すぐ試す」「接続方法を見る」「モデルを変更」のショートカットを出します。

### ライブ KPI（`GET /v1/kev/metrics`）

4 枚のカードを 2.5 秒ごとに更新します。モデル未選択（`heuristic`）でも実測値を表示し、まだリクエストがない項目や、メトリクスを取得できなかった項目は「—」になります。取得に失敗しても画面全体は止まりません。

1. **トークン削減率**：`tokens_in` → `tokens_out` の削減率と削減トークン数
2. **推論レイテンシ**：`kev_latency_p50_ms` / `kev_latency_p95_ms`
3. **総リクエスト数 / Fail-Open**：`kev_requests` / `kev_fallbacks` と Fallback 率
4. **Guard v2 Soft Nudge**：`advisory_semantic_repeat` / `advisory_stagnation` の発火数

### クイックスタートとセッション

クイックスタートは「① 公式モデルを有効化 → ② 圧縮と Nudge を体感 → ③ エージェントへ接続」の 3 ステップで、①の完了状態は自動で反映されます。

「セッション（累計）」には `metrics.sessions` のセッション別リクエスト数・削減トークン・Nudge・Fallback を表示します。`active_sessions` は現在の同時セッション数なので、累計の行数とは別の値です。

---

## 4. 試す（Playground）

`#playground` は 2 つのタブに分かれています。

- **Post-Tool 圧縮 & Guard v2（主軸・推奨）**
- **Pre-Tool Guard（Experimental）**

### Post-Tool 圧縮 & Guard v2

シナリオのチップを押すと、入力が埋まり、そのまま `score_spans` が実行されます。

チップに加えて、**見本ログを選ぶプルダウン**があります。Python / TypeScript / Rust / grep の言語別にグループ化され、選ぶとチップと同じく入力が埋まり、そのまま `score_spans` が実行されます。見本はすべて自作ログで、Python の AssertionError、`tsc` の型エラー、jest の失敗、`cargo build` のコンパイルエラー、`cargo test` の panic、成功した長い pytest ログを含みます。`tsc` / jest / Rust のエラー行は保護され、警告や成功の行は保護されません。

1. **大規模 pytest ログ**：ノイズの多いテストログがどれだけ圧縮され、Traceback と `FAILED` が残るかを体感できます。
2. **grep 検索ノイズ**：大量の doc / config ヒットから、関連するソース行だけが残ります。
3. **エラー繰り返し**：同じセッションで同じエラーを送り続けると、3 回目に Guard v2 の Soft Nudge が返ります。「3 回続けて実行（Nudge を再現）」ボタンで再現でき、連続回数（1/3 → 3/3）とセッションのリセットも行えます。

入力欄では `intent` / `token_budget` / `source_type` / `tool_name` / `is_error` を指定できます。`session_id` と `update_session` は **詳細オプション** にあります。

実行後は **Before / After の 2 カラム比較** が表示されます。

- 左：元のツール出力（推定トークン数）
- 右：LLM に実際に渡される圧縮済み出力。削減率バッジ、処理時間、保護スパンのハイライト、コピーボタン
- `advisory.recommended_nudge` がある場合は **APC-safe な 1 行 Soft Nudge** を追記表示

スパンごとのスコア詳細と `curl` コマンドは `<details>` に折りたたまれています。

![Score Spans の結果](assets/ja/14-score-spans.png)

### Pre-Tool Guard（Experimental）

上部の黄色いアラートで、Experimental であることと Shadow Mode での検証を推奨する旨を明記しています。`proposed_action` / `target_files` / `allowed_scope` / `failed_attempts` を入力して `guard` を実行すると、`repeat_failure` と `scope_drift` の確率と `BLOCK` / `ALLOW` が表示されます。セッションイベントの送信・削除もここから行えます。各フォームには同じリクエストの `curl` 例（コピー可能）が付いています。

![Guard とセッション](assets/ja/15-guard-session.png)

**Shadow Mode**：`kev gui --mode shadow` で起動すると、圧縮もブロックも Soft Nudge も行わず、「本来ならどうしていたか」だけをサーバーのログに記録します。結果のバッジは `mode: shadow` になり、Nudge は返りません。本番に導入するときは shadow から始めてください。

操作の流れ（GIF）：

![試すタブの操作](../assets/gui-3-inference.gif)

---

## 5. 接続ガイド（`#integrate`）

稼働中サーバーの `base_url` を自動反映したスニペットを、タブで切り替えてコピーできます。

- **Claude Code**：`kev init claude-code --base-url <url>` で Post-Tool Guard v2（Soft Nudge）のフックを登録し、`kev status` で接続と稼働状態を確認します。既存の設定は壊さず、サーバー停止時も Fail-Open で Claude Code を止めません。
- **Python (`KevClient`)**：任意の Python エージェントへ数行で組み込める Fail-Open クライアントの最小コード。
- **HTTP / curl**：`health` / `metrics` / `score_spans` の最小例。

```bash
uv run kev init claude-code --base-url http://127.0.0.1:8081
uv run kev status
```

**API エンドポイント一覧**には `/v1/kev/metrics` を含む 6 つのエンドポイントが表示され、各行をコピーできます。Swagger UI（`/docs`）と `openapi.json` へのリンクもあります。

![API エンドポイント](assets/ja/16-api-endpoints.png)

---

## 6. データ（Lab）

> **ヒント**: 推論だけ試す場合は公式プリセットで足りるため、データ作成は不要です。

**データ** 画面では、一覧を先に表示し、「＋ データセットを作成」で作成パネルを開きます。作成方法は 3 つです。

| 方法 | 内容 | 向いている用途 |
| :--- | :--- | :--- |
| **合成データ** | テストログ・grep 出力・ガード用の例を自動生成 | 動作確認、チュートリアル |
| **トレースをアップロード** | エージェントの実行記録（`AgentTraceRecord` 形式の JSONL）から学習データを抽出 | 自分のエージェントのデータで学習したいとき |
| **公開 SWE コーパス** | Hugging Face の `SWE-bench/SWE-smith-trajectories` などから構築 | 本格的な学習 |

### サンプルトレース（スタートアップ）

**トレースをアップロード** タブには **サンプル JSONL をダウンロード** と **サンプルデータで今すぐ試す** があります。サンプルは Python / TypeScript / Rust（各 3 件）をカバーし、そのまま抽出に使えます。`AgentTraceRecord` の最小例は **AgentTraceRecord の最小例** に折りたたまれています。

```bash
uv run kev sample-traces --out /tmp/sample_traces.jsonl
uv run kev extract --traces /tmp/sample_traces.jsonl --out-dir artifacts/datasets/sample
```

**サンプルデータで今すぐ試す** は `GET /ui/api/datasets/sample-traces` を取得し、その本文を通常のトレースアップロード先へ `sample-001`、`sample-002`、… として送ります（アップロード中は二重送信を無視します）。

データの入手は 3 段階です。(1) サンプル / 合成データで疎通確認、(2) 公開 SWE コーパスで実用学習、(3) `git replay` で自前リポジトリへ適応。

ここでは合成データを作ります。データセット名に `tutorial-syn` と入力し、**合成データを生成** を押します。

![合成データのフォーム](assets/ja/02-data-synthetic-form.png)

数秒で作成ジョブが終わり、一覧に表示されます。行をクリックすると、右のドロワーにパラメータと中身のプレビューが開きます（行をクリックしたことが見落としにくい配置です）。

![データセットの詳細](assets/ja/03-data-detail.png)

公開 SWE コーパスのフォームでは、resolved / unresolved の件数と、学習に使わないリポジトリ（ホールドアウト）を指定できます。

![公開 SWE コーパスのフォーム](assets/ja/04-data-corpus-form.png)

データセットの構造は 2 種類あります。

- **flat**：合成データとトレースから作ったデータセット。split は 1 つ（`(flat)`）で、中に train / val / test が入っています。
- **corpus**：公開 SWE コーパスから作ったデータセット。次の 2 つの split を持ちます。
  - `repo_stratified_task_split`：タスク単位で分割。同じリポジトリのタスクが train と val/test の両方に入ることがあります。
  - `unseen_repo_split`：リポジトリ単位で分割。val/test は学習で見ていないリポジトリだけになり、汎化性能の確認に向いています。

> [!NOTE]
> CLI（`kev extract` や `kev corpus build`）で `workspace/datasets/<名前>/` に作ったデータセットも、自動で一覧に表示されます。ローカルのリポジトリでテストを実際に動かす `git replay`（`kev corpus build --replay-repo ...`）は、安全のため CLI 専用です。

操作の流れ（GIF）：

![データタブの操作](../assets/gui-1-data.gif)

---

## 7. 学習（Lab）

データセットのドロワーで **このデータで学習** を押すか、**学習** 画面を開きます。

用語の混同を避けるため、学習用の YAML は **「学習テンプレート（YAML）」** と呼びます（モデルの「公式プリセット」とは別物です）。

| 学習テンプレート | バックボーン | 用途 |
| :--- | :--- | :--- |
| `train_default.yaml` | ダミー（`dummy-hash-64`） | 動作確認。数秒で終わり、ダウンロードも不要 |
| `preset_qwen3_0.6b.yaml` | `Qwen/Qwen3-0.6B-Base` | 実用モデル。軽量で Apple Silicon でも学習しやすい |
| `preset_qwen3.5_0.8b.yaml` / `preset_qwen3.5_4b.yaml` | Qwen3.5 系 | より大きなモデル。GPU（Colab など）向け |

Qwen のテンプレートを選ぶと、初回にバックボーンのダウンロードと特徴抽出が必要になる旨の注意が表示されます。

![Qwen テンプレートを選んだとき](assets/ja/05-train-preset-qwen.png)

このチュートリアルでは `train_default.yaml` を使います。モデル名に `tutorial-dummy`、epochs に `3` を入力します。

- 前面のフォームは **出力モデル名・データセット / split・学習テンプレート・学習後の較正 / 評価** だけです。
- **詳細設定（ハイパラ上書き）** は `<details>` に折りたたまれています（epochs / backend / learning_rate / micro_batch_size / seed）。空欄なら学習テンプレートの値を使います。
- **学習テンプレートの YAML 内容を確認** も `<details>` に折りたたまれています。

![学習フォーム](assets/ja/06-train-form.png)

**学習を開始** を押すと、「進捗」に学習曲線と評価結果が表示されます。

![学習の進捗と評価結果](assets/ja/07-train-progress.png)

**学習曲線の読み方**：`train_loss`（学習データの損失）と `val_loss`（検証データの損失）がともに下がっていれば順調です。`train_loss` だけが下がり続けて `val_loss` が上がり始めたら、過学習のサインです（epochs を減らす、データを増やす）。

**ジョブの確認とキャンセル**：**ジョブ** 画面で、ステップごとの状態、実際に実行した `kev` コマンド、stdout / stderr のログを確認できます。実行中のジョブは **キャンセル** で止められます。学習・較正・評価・ベンチは、GPU の取り合いを避けるため 1 件ずつ順番に実行されます。

![ジョブの詳細](assets/ja/08-jobs-detail.png)

操作の流れ（GIF）：

![学習タブの操作](../assets/gui-2-train.gif)

---

## 8. モデル（`#models`）

公式プリセットと workspace モデルは **重複のない 1 つの一覧** にまとまっています。フィルタチップで「すべて / 公式プリセット / ローカル / 取込」を切り替えられます。

一覧の上には **推論バックエンド**（`auto` / `mlx` / `torch`）の選択、**heuristic に戻す**（読み込み済みモデルを解放）、**＋ Colab 等からモデルを取り込む** があります。

- 状態とアクションは 1 列（「状態 / 操作」）に整理されています：`推論中` / `Pull 中…` / `取得済み`（**使う**） / `未取得`（**Pull**）。
- 一覧の「評価指標」列には `recall_at_budget` / `guard_f1` / `guard_fpr` / `span_ece` を表示し、モデルどうしを横並びで比較できます。
- 学習中・失敗・incomplete の workspace モデルは、その状態（`training` / `failed` / `incomplete`）を表示し、Pull ボタンは出しません。Pull の対象は未取得の公式プリセットだけです。
- モデルの切替中は、すべての **使う** ボタンが無効化され、二重クリックを防ぎます。
- Pull 中は経過時間とジョブへのリンク、切替中は経過時間だけのインラインバナーを表示します。バックグラウンドの読み込みに失敗した場合は、`serving.switch.error` を含むエラーバナーが表示されます。
- 行をクリックすると **右スライドインの詳細ドロワー** が開きます。モデルのメタ情報、ヘッドの温度・推奨閾値、学習曲線、評価 / 較正 / ベンチの結果、学習テンプレートの割り当て、削除をここで行えます。
- 未取得の公式プリセットの行をクリックしたときは、カタログ情報と Pull ボタンをドロワーに表示します。

推論に使うモデルを切り替えるには、行の **使う**（またはドロワーの **使う**）を押します。backend は一覧上部で選んだ値が使われます。ここでは公式プリセット `commandkev-multilang-v0.1/qwen3-0.6b` を選びます。

![切り替えの確認](assets/ja/12-inference-switch-confirm.png)

切り替えについて：

- 切り替え中のリクエストには、ヒューリスティックで応答します（Fail-Open。`fallback_reason: "switching"`）。API が止まることはありません。
- 旧モデルを解放してから新モデルを読み込むので、メモリを二重に使いません。
- 切り替えると、すべてのセッションがリセットされます。
- **heuristic に戻す** を押すと、読み込み済みモデルを解放してヒューリスティックに戻せます（セッションはリセット）。

![推論中のモデル](assets/ja/13-inference-model.png)

### モデルを評価・比較する

モデルのドロワーで、別のデータセットや split（`val` / `test`）での **較正**・**評価**・**ベンチ** を実行できます。ここでは **ベンチ** を押して、推論の遅延を測ります。

![モデルの詳細](assets/ja/09-model-detail.png)

**評価（eval.json）** の主な指標：

| 指標 | 意味 | 良い方向 |
| :--- | :--- | :--- |
| `recall_at_budget` | トークン予算内に、残すべきスパン（エラー行など）をどれだけ残せたか | 1 に近いほど良い |
| `span_ece` | スパンの確率の較正誤差（予測した確率と実際の正解率のずれ） | 0 に近いほど良い |
| `guard_f1` | Guard の判定の F1 スコア | 1 に近いほど良い |
| `guard_fpr` | Guard の誤検知率（止めなくてよい操作を止めた割合） | 0 に近いほど良い |
| `latency_p50_ms` / `latency_p95_ms` | 評価時の推論遅延（中央値 / 95 パーセンタイル） | 小さいほど良い |

- **較正（calibration.json）**：較正の前後で NLL と ECE がどう変わったかを表示します。
- **ベンチ（bench.json）**：`score_spans` と `guard` の推論遅延（p50 / p95）です。
- **比較**：一覧の「評価指標」列で、モデルどうしの `recall_at_budget` / `guard_f1` / `guard_fpr` / `span_ece` を並べて比べられます。

> [!NOTE]
> ダミーのバックボーンで合成データを学習すると、指標はほぼ満点になります。これは動作確認用の結果で、実際の精度ではありません。

### Colab で学習したモデルを取り込む

Google Colab などで学習した重みは、モデル画面右上の **＋ Colab 等からモデルを取り込む** から開くモーダルで登録します（Colab での学習手順は [Colab ガイド](../colab_training.md) を参照）。

1. `model.safetensors` と `model.head_meta.json`（必須）を選びます。`train_log.jsonl` / `eval.json` / `calibration.json` も選ぶと、学習曲線や評価結果がそのまま表示されます。
2. `head_meta` の内容（バックボーン、次元、ヘッド）が表示され、バックボーンの一致する学習テンプレートが「✓ backbone 一致」として自動で選ばれます。
3. モデル名を入力して **取り込む** を押します。

![取り込みフォーム](assets/ja/10-import-form.png)

取り込み時には次の内容を検証します。問題があれば登録せずにエラーを表示します。

- `head_meta.json` の形式とバージョン
- `model.safetensors` の SHA-256 が `head_meta` の記録と一致するか（較正前の `best.safetensors` との取り違えはここでエラーになります）
- テンソルの名前・形・値（NaN や無限大がないか）
- 学習テンプレートを割り当てた場合は、バックボーンと次元が一致するか

取り込んだモデルは「取込: colab」の印付きで一覧に表示されます。学習テンプレートを割り当てておけば、ローカルでの較正・評価・ベンチもできます。

![モデル一覧](assets/ja/11-models-list.png)

> [!TIP]
> このチュートリアルでは、7 章で学習したモデルのファイルを Colab の成果物の代わりに使っています。

---

## 9. API として使う

使用できるエンドポイントは次の 6 つです（**接続ガイド** にも同じ一覧とコピーボタンがあります）。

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
curl -sS -X POST http://127.0.0.1:8081/v1/kev/score_spans \
  -H 'content-type: application/json' \
  -d '{"intent":"Fix the failing test","raw_text":"FAILED tests/test_calc.py::test_divide","source_type":"test_log","token_budget":200,"tool_name":"bash","is_error":true}'
```

**Swagger UI**（http://127.0.0.1:8081/docs）では、各エンドポイントの入出力を確認し、その場で実行できます。

![Swagger UI](assets/ja/17-swagger.png)

自分のエージェントに組み込む手順（Python クライアント、サンプルのエージェントループ、Claude Code のフック連携、Shadow Mode から本番への移行）は、[AI エージェント組み込みガイド](../agent_integration.ja.md) を参照してください。

---

## 10. トラブルシューティング

| 症状 | 確認すること |
| :--- | :--- |
| 推論の結果が `Fail-Open` になる | モデルの切り替え中（`switching`）、または応答が `timeout_ms`（既定 300ms）を超えた。切り替えが終わるのを待つ。学習ジョブと同時に動かしていないか確認する |
| 初回の学習・推論がとても遅い | Qwen のバックボーンを初回ダウンロードしている。進捗はジョブのログで確認できる |
| 操作すると `403` になる | GUI は `Host` ヘッダーと `Origin` を確認している。`127.0.0.1` / `localhost` 以外の名前でアクセスする場合は `--allow-host <名前>` を付けて起動する |
| ジョブが `failed` になる | ジョブ画面でジョブを開き、`stderr` のログ末尾を確認する。実行されたコマンドも表示されるので、CLI で再現できる |
| ホームの KPI が「—」のまま | まだリクエストがないか、メトリクスを取得できていません。Playground を実行するか、`curl http://127.0.0.1:8081/v1/kev/metrics` で確認する。`heuristic` でもリクエストがあれば実測値が表示される |
| プリセットがモデル一覧に出ない | `kev pull qwen3-0.6b` 済みか確認する。`kev gui --model preset:qwen3-0.6b` で起動するか、`--presets-dir` で置き場所を指定する |
| 取り込みで SHA-256 のエラーになる | `model.safetensors` と `model.head_meta.json` が同じ実行（較正後）の組か確認する。`best.safetensors` は使えない |

---

## 11. 安全上の注意

- GUI には **認証がありません**。既定では `127.0.0.1`（自分のマシン）だけで待ち受けます。
- **外部に公開しないでください。** `--host 0.0.0.0` などで公開すると、到達できる人は誰でもジョブの実行やモデルの削除ができます（起動時に警告が表示されます）。
- 変更を伴うリクエストは、`Host` ヘッダーがループバック（または `--allow-host` で許可した名前）で、`Origin` が一致する場合だけ受け付けます（CSRF と DNS リバインディングの対策）。
- アップロードやファイルの読み書きは、ワークスペース内に限られます。
- ローカルのリポジトリでテストを実際に動かす `git replay`（`kev corpus build --replay-repo`）は、GUI からは実行できません（CLI 専用）。

---

## 付録：スクリーンショットの再生成

スクリーンショットは `scripts/capture_gui_tutorial.py`（Playwright と Google Chrome を使用）で一括して作り直せます。使い方はスクリプト冒頭のコメントを参照してください。
