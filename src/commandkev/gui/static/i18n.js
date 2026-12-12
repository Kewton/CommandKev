// Minimal i18n for the CommandKev GUI (Japanese source strings -> English).
// Keys are the Japanese UI strings; `{name}` placeholders are filled from `vars`.

const STORAGE_KEY = "commandkev.gui.lang";
export const LANGS = ["en", "ja"];

const EN = {
  // Navigation / chrome
  "運用・体験": "USE & MONITOR",
  "学習・実験 (Lab)": "TRAIN & LAB",
  "ホーム": "Home",
  "試す": "Playground",
  "接続ガイド": "Integrate",
  "モデル": "Models",
  "データ": "Datasets",
  "学習": "Train",
  "ジョブ": "Jobs",
  "稼働中": "Running",
  "待機中 (heuristic)": "Standby (heuristic)",
  "切替中…": "Switching…",
  "更新に失敗しました: {msg}": "Refresh failed: {msg}",
  "API ベース URL をコピー": "Copy API base URL",
  "クリックしてモデルを有効化 →": "Click to enable a model →",
  "現在の稼働状態・トークン削減メトリクス・最短セットアップ導線":
    "Serving status, token-savings metrics and the shortest setup path",
  "Before / After で出力圧縮と Guard v2 Soft Nudge を体感":
    "Try output compression and Guard v2 Soft Nudges with a Before / After view",
  "Claude Code・Python クライアント・HTTP API への接続スニペット":
    "Connection snippets for Claude Code, the Python client and the HTTP API",
  "公式プリセットの取得・切り替えとカスタムモデルの統合管理":
    "Pull and switch official presets and manage custom models in one place",
  "カスタム学習用データセットの作成とプレビュー (Lab)":
    "Create and preview datasets for custom training (Lab)",
  "PHOTON Adapter + Head の学習・較正・評価ジョブ実行 (Lab)":
    "Run train / calibrate / evaluate jobs for the PHOTON adapter and heads (Lab)",
  "バックグラウンド実行履歴とログ確認 (Lab)": "Background job history and logs (Lab)",
  "コピー": "Copy",
  "コピーしました": "Copied to clipboard",
  "閉じる": "Close",
  "確認": "Confirm",
  "キャンセル": "Cancel",
  "実行": "OK",
  "削除": "Delete",
  "削除しました": "Deleted",
  "再読込": "Reload",
  "読み込み中…": "Loading…",
  "なし": "None",
  "(空)": "(empty)",
  "済": "yes",
  "未": "no",
  "ファイルを選択": "Choose file",
  "未選択": "No file selected",
  "名前": "Name",
  "状態": "Status",
  "種別": "Kind",
  "作成": "Created",
  "作成日時": "Created",
  "作成元": "Source",
  "構造": "Layout",
  "経過": "Elapsed",
  "開始": "Started",
  "終了": "Finished",
  "対象": "Target",
  "操作": "Actions",
  "スパン": "Span",
  "スコア": "Score",
  "トークン": "Tokens",
  "抜粋": "Snippet",
  "保護": "protected",
  "選択": "selected",
  "除外": "dropped",
  "閾値超過": "over threshold",
  "{label} (最新 {value})": "{label} (latest {value})",
  "学習ログはまだありません": "No training log yet",

  // Home
  "モデル未選択（ヒューリスティックで応答中）": "No neural model loaded (answering with heuristic)",
  "公式モデル qwen3-0.6b を有効にすると、Apple Silicon（MLX）での実測で約 42ms のレイテンシでツール出力を圧縮し、Guard v2 の Soft Nudge が高精度に動作します。":
    "Enable the official qwen3-0.6b preset to compress tool outputs at about 42 ms (measured on Apple Silicon with MLX) and get accurate Guard v2 Soft Nudges.",
  "qwen3-0.6b を有効化 (推奨)": "Enable qwen3-0.6b (Recommended)",
  "公式モデルを有効化": "Enable official model",
  "モデル一覧を見る": "Browse models",
  "今すぐ試す": "Try Playground",
  "接続方法を見る": "Integration guide",
  "モデルを変更": "Switch model",
  "トークン削減率": "Token reduction",
  "推論レイテンシ": "Inference latency",
  "総リクエスト / Fail-Open": "Total requests / Fail-Open",
  "Guard v2 Soft Nudge": "Guard v2 Soft Nudges",
  "{saved} トークン節約（{in} → {out}）": "{saved} tokens saved ({in} → {out})",
  "Heuristic（ルールベース） · p50 / p95 {p95} ms": "Heuristic (rule based) · p50 / p95 {p95} ms",
  "現在は heuristic（ルールベース）で応答しており、以下はその実測値です。":
    "Currently answering with the heuristic (rule-based) backend; the values below are measured.",
  "p50 / p95 {p95} ms": "p50 / p95 {p95} ms",
  "Fallback {n} ({pct}%)": "Fallback {n} ({pct}%)",
  "再発 {n} · 停滞 {m}": "repeat {n} · stagnation {m}",
  "クイックスタート": "Quickstart",
  "3 ステップで CommandKev の効果を体感・導入できます": "Experience and integrate CommandKev in 3 steps",
  "1. 公式モデルを有効化": "1. Enable an official model",
  "推奨の qwen3-0.6b（896 KB アダプタ）を自動取得して推論にセットします。":
    "Auto-pull the recommended qwen3-0.6b preset (896 KB adapter) and start serving it.",
  "2. 圧縮と Nudge を体感": "2. Try compression & nudges",
  "大規模 pytest ログがどれだけ圧縮され、重要エラーだけ残るかを Before / After で確認できます。":
    "See how noisy pytest logs compress Before / After while preserving critical tracebacks.",
  "3. エージェントへ接続": "3. Connect your agent",
  "Claude Code なら 2 コマンド、独自エージェントなら Python クライアント数行で接続できます。":
    "Two commands for Claude Code, or a few lines with Python KevClient for custom agents.",
  "完了": "Done",
  "推論中: {name}": "Serving: {name}",
  "{n} 件アクティブ": "{n} active",
  "セッションがありません（エージェントが接続するか「試す」を実行すると表示されます）":
    "No sessions yet (connect an agent or run the Playground).",
  "セッション（累計）": "Sessions (cumulative)",
  "セッション別の累計リクエスト・削減トークン・Nudge": "Per-session requests, tokens saved and nudges",
  "セッション ID": "Session ID",
  "リクエスト": "Requests",
  "削減トークン": "Tokens saved",
  "Nudge": "Nudges",
  "Fallback": "Fallback",
  "累計 {n} セッション": "{n} sessions total",
  "メトリクスを取得できませんでした（画面はそのまま使えます）":
    "Could not load metrics (the rest of the page still works)",
  "推奨モデルが見つかりません": "No recommended model found",
  "モデルの有効化に失敗しました: {msg}": "Failed to enable the model: {msg}",
  "モデルを取得しました。切り替えます…": "Model downloaded. Switching…",

  // Playground
  "Post-Tool 圧縮 & Guard v2（主軸・推奨）": "Post-Tool Compression & Guard v2 (Recommended)",
  "Pre-Tool Guard（Experimental）": "Pre-Tool Guard (Experimental)",
  "シナリオを選んで 1 クリック実行": "Pick a scenario and run in one click",
  "大規模 pytest ログ（圧縮を体感）": "Large pytest log (compression)",
  "grep 検索ノイズ（関連行を抽出）": "Noisy grep output (relevance)",
  "エラー繰り返し（Guard v2 Nudge 体感）": "Repeated error (Guard v2 Nudge)",
  "pytest の AssertionError（失敗の詳細）": "pytest AssertionError (failure detail)",
  "tsc の型エラー（error TS）": "tsc type errors (error TS)",
  "jest の失敗（FAIL / Expected）": "jest failure (FAIL / Expected)",
  "cargo build のコンパイルエラー（error[E]）": "cargo build errors (error[E])",
  "cargo test の panic（panicked at）": "cargo test panic (panicked at)",
  "成功した長い pytest ログ（削除の対比）": "Long passing pytest log (drop contrast)",
  "見本ログ（言語別）": "Sample logs (by language)",
  "Python": "Python",
  "TypeScript": "TypeScript",
  "Rust": "Rust",
  "grep": "grep",
  "その他": "Other",
  "タスクの意図 (intent)": "Task intent",
  "トークン予算": "Token budget",
  "ログ種別": "Source type",
  "ツール名": "Tool name",
  "エラー出力として扱う": "Treat as an error output",
  "ツール出力 (Before)": "Tool output (Before)",
  "圧縮を実行": "Run compression",
  "元のツール出力 (Before)": "Original tool output (Before)",
  "LLM に渡される出力 (After)": "Output sent to LLM (After)",
  "{n} トークン": "{n} tokens",
  "スパンごとのスコア詳細を見る": "Inspect per-span scores",
  "{sel}/{total} スパン選択": "{sel}/{total} spans selected",
  "curl コマンドを見る": "Show curl command",
  "Guard v2 Soft Nudge（APC-safe 1 行追記）": "Guard v2 Soft Nudge (APC-safe 1-line suffix)",
  "advisory: {trigger} · 連続 {n} · 類似度 {sim}": "advisory: {trigger} · consecutive {n} · similarity {sim}",
  "出力の圧縮に失敗しました: {msg}": "Compression failed: {msg}",
  "token_budget は 1 以上にしてください": "token_budget must be 1 or greater",
  "入力が空です。シナリオを選ぶか、ツール出力を貼り付けてください。":
    "Input is empty. Pick a scenario or paste a tool output.",
  "圧縮完了: {before} → {after} トークン（-{pct}%）":
    "Compressed: {before} → {after} tokens (-{pct}%)",
  "保護スパンが {n} 件残ります": "{n} protected spans kept",
  "連続失敗: {n} / 3": "Consecutive failures: {n} / 3",
  "3 回続けて実行（Nudge を再現）": "Run 3 times (reproduce the nudge)",
  "セッションをリセット": "Reset session",
  "セッションをリセットしました": "Session reset",
  "同じセッションでエラーを送り続けると、3 回目に Guard v2 の Soft Nudge が返ります。":
    "Sending the same error repeatedly in one session returns a Guard v2 Soft Nudge on the third run.",
  "shadow モードでは Nudge は返りません（ログにだけ記録されます）。":
    "Shadow mode never returns a nudge (it only writes it to the log).",
  "実行中…": "Running…",
  "注意: Pre-Tool /guard は Experimental 機能です": "Note: Pre-Tool /guard is Experimental",
  "v0.1 プリセットの GuardHead は短い手書き入力に対して誤検知することがあります。まずは Shadow Mode で実データを観測してから有効化してください。":
    "The v0.1 GuardHead can over-trigger on short synthetic inputs. Validate in Shadow Mode on real traces before enabling blocking.",
  "guard を試す": "Run guard",
  "proposed_action（これから実行する操作）": "proposed_action (the action about to run)",
  "target_files（カンマ区切り）": "target_files (comma-separated)",
  "allowed_scope（カンマ区切り）": "allowed_scope (comma-separated)",
  "failed_attempts（1 行 1 件: action | error_type | error_message）":
    "failed_attempts (one per line: action | error_type | error_message)",
  "session_id（任意）": "session_id (optional)",
  "error_type（failure 時）": "error_type (for failure)",
  "イベント送信": "Send event",
  "セッション削除": "Delete session",
  "セッションイベント": "Session events",
  "セッションを削除しました": "Session deleted",
  "セッションを削除しますか？": "Delete this session?",
  "mode: {mode}": "mode: {mode}",
  "backend: {backend}": "backend: {backend}",
  "Fail-Open: {reason}": "Fail-Open: {reason}",
  "no fallback": "no fallback",
  "engine {ms} ms / round-trip {rtt} ms": "engine {ms} ms / round-trip {rtt} ms",
  "イベントを送信しました": "Event sent",
  "イベント送信に失敗しました: {msg}": "Failed to send the event: {msg}",
  "guard の実行に失敗しました: {msg}": "Guard failed: {msg}",

  // Integrate
  "稼働中エンドポイント": "Running server endpoint",
  "コピーしてそのまま実行できます（現在のポート設定を自動反映済み）":
    "Ready to copy & run (automatically reflects this server's URL)",
  "Claude Code（最短 2 コマンド）": "Claude Code (two commands)",
  "Python クライアント (KevClient)": "Python client (KevClient)",
  "HTTP / curl": "HTTP / curl",
  "既存の Claude Code 設定を壊さずに Post-Tool Guard v2（Soft Nudge）フックを登録します。サーバー停止時も Fail-Open で Claude Code を止めません。":
    "Registers the Post-Tool Guard v2 (Soft Nudge) hook without clobbering your Claude Code settings. Fail-Open keeps Claude Code running even if the server stops.",
  "任意の Python エージェントへ数行で組み込めます。サーバー停止・タイムアウト時も元の出力をそのまま返しエージェントを止めません。":
    "Embed it into any Python agent in a few lines. On server errors or timeouts it returns the original output and never stops the agent.",
  "どの言語のフレームワークからでも直接呼び出せます。":
    "Call it directly from any language or framework.",
  "API エンドポイント一覧": "API endpoints",
  "Swagger UI を開く": "Open Swagger UI",
  "openapi.json を開く": "Open openapi.json",
  "稼働サーバーが見つかりません。`kev gui` を起動してください。":
    "No running server found. Start `kev gui`.",
  "メソッド": "Method",
  "パス": "Path",
  "用途": "Purpose",

  // Models
  "すべてのモデル（公式プリセット・ローカルモデル）": "All models (official presets & workspace models)",
  "重複なし・1 つのリストで取得から切り替えまで完結します。行をクリックすると右側に詳細が開きます。":
    "Official presets and custom models in one list. Click a row to open details on the right.",
  "Colab 等からモデルを取り込む": "Import weights (Colab etc.)",
  "すべて": "All",
  "公式プリセット": "Official presets",
  "ローカル / 取込": "Local / Imported",
  "推論中": "Serving",
  "取得済み": "Ready",
  "未取得": "Not downloaded",
  "Pull": "Pull",
  "Pull 中…": "Pulling…",
  "使う": "Use",
  "推奨": "Recommended",
  "「{name}」の Pull を開始しました": "Started pulling \"{name}\"",
  "「{label}」への切り替えを開始しました": "Started switching to \"{label}\"",
  "切替中: {target}（{d}）": "Switching to {target} ({d})",
  "Pull 中: {name}（{d}）": "Pulling {name} ({d})",
  "ジョブログを見る": "View job log",
  "モデルがありません": "No models",
  "モデル ID": "Model ID",
  "ヘッド": "Heads",
  "取得元": "Origin",
  "学習データ": "Training data",
  "較正済": "Calibrated",
  "推論中のモデルは削除できません": "The serving model cannot be deleted",
  "同梱プリセット（読み取り専用）です。較正・評価・削除はできません。":
    "Bundled preset (read-only). It cannot be calibrated, evaluated or deleted.",
  "モデル「{id}」を削除しますか？": "Delete model \"{id}\"?",
  "学習曲線": "Loss curve",
  "評価 (eval.json)": "Evaluation (eval.json)",
  "較正 (calibration.json)": "Calibration (calibration.json)",
  "ベンチ (bench.json)": "Benchmark (bench.json)",
  "ヘッド（温度・推奨閾値）": "Heads (temperature / recommended threshold)",
  "温度": "temperature",
  "推奨閾値": "recommended threshold",
  "NLL 前→後": "NLL before → after",
  "ECE 前→後": "ECE before → after",
  "評価指標": "Evaluation metrics",
  "対象データセット": "Dataset",
  "評価 split": "Eval split",
  "較正": "Calibrate",
  "評価": "Evaluate",
  "ベンチ": "Bench",
  "ジョブ実行中のため操作できません。": "A job is running for this model.",
  "学習済みの重みがまだありません。": "No trained weights yet.",
  "学習設定 (config.yaml)": "Training config (config.yaml)",
  "学習テンプレート（YAML）": "Training template (YAML)",
  "学習テンプレートを割り当てました": "Training template assigned",
  "このモデルは推論に使えます。ローカルで較正・評価・ベンチを行うには、学習時と同じ学習テンプレート（YAML）を割り当ててください。backbone・次元が一致しない場合はエラーになります。":
    "This model can be used for inference. To calibrate / evaluate / bench locally, assign the same training template (YAML) used for training. Mismatched backbone or dimensions are rejected.",
  "割り当てる": "Assign",
  "未取得のモデルです。Pull すると詳細な評価指標と学習曲線が表示されます。":
    "This model is not downloaded yet. Pull it to see evaluation metrics and the loss curve.",
  "モデルの取り込み": "Import a model",
  "Google Colab 等で学習・較正した model.safetensors と model.head_meta.json の組を SHA-256 検証して取り込みます。":
    "Import a calibrated model.safetensors + model.head_meta.json pair trained on Google Colab etc. The pairing is verified via SHA-256.",
  "モデル名": "Model name",
  "取得元ラベル": "Source label",
  "model.safetensors（必須）": "model.safetensors (required)",
  "model.head_meta.json（必須）": "model.head_meta.json (required)",
  "train_log.jsonl（任意）": "train_log.jsonl (optional)",
  "eval.json（任意）": "eval.json (optional)",
  "calibration.json（任意）": "calibration.json (optional)",
  "取り込む": "Import",
  "取り込みに失敗しました: {msg}": "Import failed: {msg}",
  "アップロード中…": "Uploading…",
  "アップロード中: {file}": "Uploading: {file}",
  "検証中…": "Validating…",
  "取り込み完了": "Imported",
  "「{id}」を取り込みました": "Imported \"{id}\"",
  "head_meta.json を JSON として読めません": "head_meta.json is not valid JSON",
  "(割り当てない — 推論のみ)": "(none — inference only)",
  "{name}  ({backbone}) ✓ backbone 一致": "{name}  ({backbone}) ✓ backbone match",
  " ✓ backbone 一致": " ✓ backbone match",
  "較正（kev calibrate）済みの model.safetensors と model.head_meta.json の組を選んでください。SHA-256 で組の一致を検証します（best.safetensors との取り違えはエラーになります）。学習テンプレートを割り当てると、ローカルで較正・評価・ベンチが行えます。":
    "Select a calibrated (kev calibrate) model.safetensors + model.head_meta.json pair. The pairing is verified via SHA-256 (mixing in best.safetensors is rejected). Assigning a training template enables local calibrate / eval / bench.",
  "{action} ジョブを開始しました": "Started {action} job",
  "モデルを取得しています…": "Downloading the model…",
  "モデルを切り替えています…": "Switching the model…",
  "推論モデルを「{label}」に切り替えますか？\n切替中のリクエストはヒューリスティックで応答し、全セッションはリセットされます。":
    "Switch the serving model to \"{label}\"?\nRequests during the switch are answered by the heuristic fallback, and all sessions are reset.",
  "切り替える": "Switch",
  "推論バックエンド": "Inference backend",
  "heuristic に戻す": "Return to heuristic",
  "推論モデルを heuristic に戻しますか？\n読み込み済みのモデルを解放し、全セッションはリセットされます。":
    "Return the serving model to heuristic?\nThe loaded model is released and all sessions are reset.",
  "「{target}」に切り替え中です（{d}）。この間の推論はヒューリスティックで応答します。":
    "Switching to \"{target}\" ({d}). Requests are answered by the heuristic fallback meanwhile.",
  "切り替えに失敗しました（{target}）: {error}": "Switch failed ({target}): {error}",
  "学習系ジョブが実行中です。同一マシンでの推論は GPU を奪い合うため遅くなる可能性があります。":
    "A training-type job is running. Inference on the same machine competes for the GPU and may be slower.",
  "取込: {origin}": "imported: {origin}",
  "詳細オプション": "Advanced options",
  "セッション更新": "Update session",
  "session_id を入力してください": "Enter a session_id",
  "モデル名を入力してください": "Enter a model name",
  "model.safetensors と model.head_meta.json を選択してください":
    "Select model.safetensors and model.head_meta.json",

  // Data (Lab)
  "データセット一覧": "Datasets",
  "カスタムモデルの学習・評価に使うデータセット（公式プリセットだけ使う場合は不要です）":
    "Datasets used to train and evaluate custom models (not needed if you only use official presets)",
  "推論だけ試す場合は公式プリセットを使えるため、データ作成は不要です。":
    "For inference only you can use the official presets, so no dataset is needed.",
  "データセットを作成": "Create dataset",
  "データセット名": "Dataset name",
  "タスク数": "Number of tasks",
  "検証比率": "Validation ratio",
  "分割キー": "Split key",
  "除外タスクID（カンマ区切り・任意）": "Excluded task IDs (comma-separated, optional)",
  "合成データ": "Synthetic",
  "合成データを生成": "Generate synthetic data",
  "トレースをアップロード": "Upload traces",
  "トレース JSONL（AgentTraceRecord）": "Trace JSONL (AgentTraceRecord)",
  "サンプルトレース（Python / TypeScript / Rust 各 3 件）をダウンロードし、そのままアップロードして抽出まで試せます。":
    "Download Python / TypeScript / Rust sample traces (three each) and upload them as-is to try extraction.",
  "サンプル JSONL をダウンロード": "Download sample JSONL",
  "サンプルデータで今すぐ試す": "Try now with sample data",
  "サンプルを準備中…": "Preparing sample…",
  "AgentTraceRecord の最小例": "Minimal AgentTraceRecord example",
  "サンプル JSON": "Sample JSON",
  "サンプルデータをアップロードしました。抽出ジョブを開始します":
    "Uploaded the sample data. Starting the extraction job",
  "アップロードして抽出": "Upload & extract",
  "公開 SWE コーパス": "Public SWE corpus",
  "HF データセット ID": "HF dataset ID",
  "resolved 件数": "resolved count",
  "unresolved 件数": "unresolved count",
  "ホールドアウトリポジトリ（カンマ区切り・任意）": "Holdout repositories (comma-separated, optional)",
  "git replay（ローカルリポジトリの再生・テスト実行）は安全のため CLI 専用です: kev corpus build --replay-repo ...":
    "git replay (replaying local repositories and running their tests) is CLI-only for safety: kev corpus build --replay-repo ...",
  "コーパスを構築": "Build corpus",
  "データセットがありません。上のボタンから作成してください。": "No datasets yet. Create one with the button above.",
  "データセット: {name}": "Dataset: {name}",
  "プレビュー": "Preview",
  "プレビューを選択してください": "Select a file to preview",
  "パラメータ": "Parameters",
  "ホールドアウトリポジトリ": "Holdout repositories",
  "作成ジョブ: ": "Created by job: ",
  "ファイル": "File",
  "このデータで学習": "Train on this data",
  "データセット「{name}」を削除しますか？": "Delete dataset \"{name}\"?",
  "合成データの生成を開始しました": "Started generating synthetic data",
  "アップロードしました。抽出ジョブを開始します": "Uploaded. Starting the extraction job",
  "コーパス構築を開始しました": "Started building the corpus",
  "split / 件数": "split / counts",

  // Train (Lab)
  "学習ジョブを作成": "New training job",
  "基本項目を選ぶだけで 学習 → 較正 → 評価 を一括実行します。":
    "Pick the basics and run train → calibrate → evaluate as one job.",
  "モデル名（出力先）": "Model name (output)",
  "詳細設定（ハイパラ上書き）": "Advanced overrides (hyperparameters)",
  "学習を開始": "Start training",
  "学習ジョブを開始しました": "Started training job",
  "学習テンプレートの YAML 内容を確認": "Inspect the template YAML",
  "学習用テンプレートがありません": "No training templates",
  "このテンプレートは {backbone} を使用します。初回はバックボーンのダウンロードと特徴抽出に時間がかかります（進捗はジョブのログで確認できます）。":
    "This template uses {backbone}. The first run takes time to download the backbone and extract features (see the job log for progress).",
  "学習・較正・評価・ベンチは GPU 競合を避けるため 1 件ずつ順番に実行されます（ジョブタブで確認・キャンセルできます）。":
    "Train / calibrate / eval / bench jobs run one at a time to avoid GPU contention (monitor or cancel them in the Jobs tab).",
  "進捗": "Progress",
  "実行中の学習ジョブはありません": "No training job running",
  "経過 {d}": "Elapsed {d}",
  "ログを見る": "View log",
  "モデルを開く": "Open model",
  "評価結果": "Evaluation",
  "テンプレート": "Template",
  "(テンプレート)": "(template)",

  // Jobs (Lab)
  "ジョブ一覧": "Jobs",
  "実行中・最近のバックグラウンド処理": "Running and recent background jobs",
  "ジョブはまだありません": "No jobs yet",
  "ジョブ: {title}": "Job: {title}",
  "ジョブ ID": "Job ID",
  "ステップ": "Steps",
  "ログ（末尾）": "Log (tail)",
  "ログをコピー": "Copy log",
  "このジョブをキャンセルしますか？": "Cancel this job?",
  "キャンセルを要求しました": "Cancellation requested",
};

function detectLang() {
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (LANGS.includes(saved)) return saved;
  } catch (_) { /* storage unavailable */ }
  return (navigator.language || "").toLowerCase().startsWith("ja") ? "ja" : "en";
}

let lang = detectLang();

export function getLang() {
  return lang;
}

export function setLang(next) {
  if (!LANGS.includes(next)) return;
  lang = next;
  try { localStorage.setItem(STORAGE_KEY, next); } catch (_) { /* ignore */ }
  document.documentElement.lang = next;
}

export function t(key, vars) {
  let text = lang === "en" ? (EN[key] ?? key) : key;
  if (vars) text = text.replace(/\{(\w+)\}/g, (m, k) => (vars[k] === undefined || vars[k] === null ? m : String(vars[k])));
  return text;
}

// Exposed for tests: every key must have an English translation.
export const EN_KEYS = Object.keys(EN);
