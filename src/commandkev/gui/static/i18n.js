// Minimal i18n for the CommandKev GUI (Japanese source strings -> English).
// Keys are the Japanese UI strings; `{name}` placeholders are filled from `vars`.

const STORAGE_KEY = "commandkev.gui.lang";
export const LANGS = ["en", "ja"];

const EN = {
  // Navigation / header
  "データ": "Data",
  "モデル": "Models",
  "学習": "Train",
  "ジョブ": "Jobs",
  "推論": "Inference",
  "ワークスペース: {name}": "workspace: {name}",
  "推論: {model}": "Serving: {model}",
  "切替中": "Switching",
  "実行中ジョブ {n}": "Running jobs: {n}",
  "更新に失敗しました: {msg}": "Refresh failed: {msg}",

  // Confirm dialog
  "確認": "Confirm",
  "キャンセル": "Cancel",
  "実行": "OK",
  "ファイルを選択": "Choose file",
  "未選択": "No file selected",

  // Generic
  "再読込": "Reload",
  "削除": "Delete",
  "削除しました": "Deleted",
  "なし": "None",
  "(空)": "(empty)",
  "読み込み中…": "Loading…",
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
  "済": "yes",
  "未": "no",
  "{label} (最新 {value})": "{label} (latest {value})",
  "学習ログはまだありません": "No training log yet",

  // Data view
  "データセット": "Datasets",
  "データセット名": "Dataset name",
  "タスク数": "Number of tasks",
  "検証比率": "Validation ratio",
  "分割キー": "Split key",
  "除外タスクID（カンマ区切り・任意）": "Excluded task IDs (comma-separated, optional)",
  "合成データを生成": "Generate synthetic data",
  "トレース JSONL（AgentTraceRecord）": "Trace JSONL (AgentTraceRecord)",
  "アップロードして抽出": "Upload & extract",
  "HF データセット ID": "HF dataset ID",
  "resolved 件数": "resolved count",
  "unresolved 件数": "unresolved count",
  "ホールドアウトリポジトリ（カンマ区切り・任意）": "Holdout repositories (comma-separated, optional)",
  "git replay（ローカルリポジトリの再生・テスト実行）は安全のため CLI 専用です: kev corpus build --replay-repo ...":
    "git replay (replaying local repositories and running their tests) is CLI-only for safety: kev corpus build --replay-repo ...",
  "コーパスを構築": "Build corpus",
  "合成データ": "Synthetic",
  "トレースをアップロード": "Upload traces",
  "公開 SWE コーパス": "Public SWE corpus",
  "データセットを作成": "Create dataset",
  "split / 件数": "split / counts",
  "データセットがありません。下のフォームから作成してください。": "No datasets yet. Create one with the form below.",
  "プレビューを選択してください": "Select a file to preview",
  "データセット: {name}": "Dataset: {name}",
  "このデータで学習": "Train on this data",
  "パラメータ": "Parameters",
  "ホールドアウトリポジトリ": "Holdout repositories",
  "作成ジョブ: ": "Created by job: ",
  "ファイル": "File",
  "プレビュー": "Preview",
  "データセット「{name}」を削除しますか？": "Delete dataset \"{name}\"?",
  "合成データの生成を開始しました": "Started generating synthetic data",
  "アップロードしました。抽出ジョブを開始します": "Uploaded. Starting the extraction job",
  "コーパス構築を開始しました": "Started building the corpus",

  // Models view
  "公式プリセット": "Official presets",
  "公式プリセットがありません": "No official presets",
  "説明": "Description",
  "取得済み": "Downloaded",
  "未取得": "Not downloaded",
  "Pull": "Pull",
  "Serve": "Serve",
  "Pull 中": "Pulling",
  "「{name}」の Pull を開始しました": "Started pulling \"{name}\"",
  "モデルを取り込む（Colab 等で学習した重み）": "Import a model (weights trained on Colab etc.)",
  "(割り当てない — 推論のみ)": "(none — inference only)",
  "{name}  ({backbone}) ✓ backbone 一致": "{name}  ({backbone}) ✓ backbone match",
  " ✓ backbone 一致": " ✓ backbone match",
  "head_meta.json を JSON として読めません": "head_meta.json is not valid JSON",
  "アップロード中…": "Uploading…",
  "アップロード中: {file}": "Uploading: {file}",
  "検証中…": "Validating…",
  "取り込み完了": "Imported",
  "「{id}」を取り込みました": "Imported \"{id}\"",
  "model.safetensors（必須）": "model.safetensors (required)",
  "model.head_meta.json（必須）": "model.head_meta.json (required)",
  "train_log.jsonl（任意）": "train_log.jsonl (optional)",
  "eval.json（任意）": "eval.json (optional)",
  "calibration.json（任意）": "calibration.json (optional)",
  "モデル名": "Model name",
  "取得元ラベル": "Source label",
  "学習設定（プリセット）": "Training config (preset)",
  "較正（kev calibrate）済みの model.safetensors と model.head_meta.json の組を選んでください。SHA-256 で組の一致を検証します（best.safetensors との取り違えはエラーになります）。プリセットを割り当てると、ローカルで較正・評価・ベンチが行えます。":
    "Select a calibrated (kev calibrate) model.safetensors + model.head_meta.json pair. The pairing is verified via SHA-256 (mixing in best.safetensors is rejected). Assigning a preset enables local calibrate / eval / bench.",
  "取り込む": "Import",
  "推論中": "serving",
  "preset (読取専用)": "preset (read-only)",
  "取込: {origin}": "imported: {origin}",
  "設定未割当": "no config",
  "ヘッド": "Heads",
  "較正済": "Calibrated",
  "主要指標": "Key metrics",
  "学習データ": "Training data",
  "モデルがありません。「学習」タブから作成してください。": "No models yet. Create one from the Train tab.",
  "{action} ジョブを開始しました": "Started {action} job",
  "モデル: {name}": "Model: {name}",
  "ジョブ実行中": "job running",
  "既に推論中です": "Already serving",
  "推論で使う": "Use for inference",
  "推論中のモデルは削除できません": "The serving model cannot be deleted",
  "プリセットは読み取り専用です": "Presets are read-only",
  "同梱プリセット（読み取り専用）です。較正・評価・削除はできません。": "Bundled preset (read-only). It cannot be calibrated, evaluated or deleted.",
  "取得元": "Origin",
  "{origin} (取込 {time})": "{origin} (imported {time})",
  "ヘッド（温度・推奨閾値）": "Heads (temperature / recommended threshold)",
  "学習曲線": "Loss curve",
  "評価 (eval.json)": "Evaluation (eval.json)",
  "較正 (calibration.json)": "Calibration (calibration.json)",
  "NLL 前→後": "NLL before → after",
  "ECE 前→後": "ECE before → after",
  "ベンチ (bench.json)": "Benchmark (bench.json)",
  "操作": "Actions",
  "評価 split": "Eval split",
  "トークン予算": "Token budget",
  "較正": "Calibrate",
  "評価": "Evaluate",
  "ベンチ": "Bench",
  "ジョブ実行中のため操作できません。": "A job is running for this model.",
  "読み取り専用モデルです（推論のみ）。": "Read-only model (inference only).",
  "学習済みの重みがまだありません。": "No trained weights yet.",
  "学習設定 (config.yaml)": "Training config (config.yaml)",
  "学習設定を割り当てました": "Training config assigned",
  "このモデルは推論に使えます。ローカルで較正・評価・ベンチを行うには、学習時と同じ学習設定（プリセット）を割り当ててください。backbone・次元が一致しない場合はエラーになります。":
    "This model can be used for inference. To calibrate / evaluate / bench locally, assign the same training config (preset) used for training. Mismatched backbone or dimensions are rejected.",
  "割り当てる": "Assign",
  "モデル「{id}」を削除しますか？": "Delete model \"{id}\"?",

  // Train view
  "モデル名（出力先）": "Model name (output)",
  "設定プリセット": "Config preset",
  "上書き（空欄はプリセット値）": "Overrides (empty = preset value)",
  "(プリセット)": "(preset)",
  "学習後の処理": "After training",
  "学習を開始": "Start training",
  "学習・較正・評価・ベンチは GPU 競合を避けるため 1 件ずつ順番に実行されます（ジョブタブで確認・キャンセルできます）。":
    "Train / calibrate / eval / bench jobs run one at a time to avoid GPU contention (monitor or cancel them in the Jobs tab).",
  "学習ジョブを作成": "New training job",
  "プリセット内容": "Preset",
  "進捗": "Progress",
  "学習用プリセットがありません": "No training presets",
  "このプリセットは {backbone} を使用します。初回はバックボーンのダウンロードと特徴抽出に時間がかかります（進捗はジョブのログで確認できます）。":
    "This preset uses {backbone}. The first run takes time to download the backbone and extract features (see the job log for progress).",
  "学習ジョブを開始しました": "Started training job",
  "実行中の学習ジョブはありません": "No training job running",
  "経過 {d}": "Elapsed {d}",
  "ログを見る": "View log",
  "モデルを開く": "Open model",
  "評価結果": "Evaluation",

  // Jobs view
  "このジョブをキャンセルしますか？": "Cancel this job?",
  "キャンセルを要求しました": "Cancellation requested",
  "ステップ": "Steps",
  "ジョブはまだありません": "No jobs yet",
  "ジョブ: {title}": "Job: {title}",
  "ログ（末尾）": "Log (tail)",

  // Inference view
  "推論モデルを「{label}」に切り替えますか？\n切替中のリクエストはヒューリスティックで応答し、全セッションはリセットされます。":
    "Switch the serving model to \"{label}\"?\nRequests during the switch are answered by the heuristic fallback, and all sessions are reset.",
  "切り替える": "Switch",
  "「{label}」への切り替えを開始しました": "Started switching to \"{label}\"",
  "実行すると curl 例を表示します": "Run to show a curl example",
  "intent（タスクの意図）": "intent (task intent)",
  "raw_text（テストログ / grep 出力を貼り付け）": "raw_text (paste a test log / grep output)",
  "session_id（任意）": "session_id (optional)",
  "セッション更新": "Update session",
  "score_spans を実行": "Run score_spans",
  "proposed_action（これから実行する操作）": "proposed_action (the action about to run)",
  "target_files（カンマ区切り）": "target_files (comma-separated)",
  "allowed_scope（カンマ区切り）": "allowed_scope (comma-separated)",
  "failed_attempts（1 行 1 件: action | error_type | error_message）": "failed_attempts (one per line: action | error_type | error_message)",
  "guard を実行": "Run guard",
  "error_type（failure 時）": "error_type (for failure)",
  "イベント送信": "Send event",
  "セッション削除": "Delete session",
  "推論モデル": "Serving model",
  "切り替え": "Switch",
  "切替中は Fail-Open（ヒューリスティック）で応答し続けます。旧モデルを解放してから新モデルを読み込むため、メモリを二重に確保しません。切替時に全セッションはリセットされます。":
    "While switching, requests keep being answered via Fail-Open (heuristic). The old model is released before the new one is loaded, so memory is never doubled. All sessions are reset on switch.",
  "動作確認: Score Spans": "Try it: Score Spans",
  "動作確認: Guard": "Try it: Guard",
  "セッション": "Sessions",
  "API エンドポイント": "API endpoints",
  "学習系ジョブが実行中です。同一マシンでの推論は GPU を奪い合うため遅くなる可能性があります。":
    "A training-type job is running. Inference on the same machine competes for the GPU and may be slower.",
  "「{target}」に切り替え中です（{d}）。この間の推論はヒューリスティックで応答します。":
    "Switching to \"{target}\" ({d}). Requests are answered by the heuristic fallback meanwhile.",
  "切り替えに失敗しました（{target}）: {error}": "Switch failed ({target}): {error}",
  "最終切替": "Last switch",
  "使用モデル": "Model",
  "対象データセット": "Dataset",
  "(heuristic — 学習済みモデルなし)": "(heuristic — no trained model)",
  "  (推論中)": "  (serving)",
  "API ドキュメント (Swagger UI) を開く": "Open API docs (Swagger UI)",
  "ヘルスチェック": "Health check",
  "選択 {sel}/{total} スパン、{used}/{budget} トークン": "Selected {sel}/{total} spans, {used}/{budget} tokens",
  "保護": "protected",
  "選択": "selected",
  "除外": "dropped",
  "閾値超過": "over threshold",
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
