# AI エージェント組み込みガイド（スタートアップ）

[English](agent_integration.en.md) | 日本語

CommandKev（`/v1/kev/*`）を任意の AI コーディングエージェントに組み込むための手順です。HTTP を呼べるエージェントであれば、言語やフレームワークを問わず組み込めます。

- 5 分クイックスタート：PyPI からインストール → `kev up` で起動 → `curl` / `kev status` で確認
- Python クライアント `commandkev.client`：HTTP 通信は標準ライブラリのみ、スキーマ検証に `pydantic` を使用。サーバーが落ちていてもエージェントを止めない（Fail-Open）
- Claude Code のフック連携：`kev init claude-code`（推奨）または `examples/claude_code_hooks/` の手動セットアップ
- 運用：Shadow Mode → `active`、`GET /v1/kev/metrics` での観測、閾値の調整

CommandInfer へ組み込む場合は [CommandInfer 統合ガイド](commandinfer_integration.md) も参照してください。

GUI の使い方（データ作成・学習・推論の確認）は [GUI チュートリアル](tutorial/gui.ja.md) を参照してください。

---

## 0. `active` と `shadow` の使い分け

| モード | 目的 | 挙動 |
| :--- | :--- | :--- |
| `active`（既定） | 個人利用で動作をすぐ体感したい | ツール出力の圧縮と Guard v2 の Soft Nudge が有効。本番エージェントでも使える |
| `shadow` | 本番エージェントへ組み込む前の安全性確認 | 圧縮・Nudge・ブロックを行わず、サーバーログに「本来ならどうするか」だけを記録する |

まず `active` で動作を確認し、本番導入前は `shadow` で実トラフィックの誤検知と遅延を確認してから `active` に切り替えます。

---

## 1. 何が得られるか

| 機能 | 状態 | エンドポイント | 役割 |
| :--- | :--- | :--- | :--- |
| **Post-Tool Context Gate**（`SpanScorerHead`） | Production-ready | `POST /score_spans` | ツール出力（テストログ・grep 結果など）をトークン予算内に圧縮。Traceback や `FAILED` 行は必ず残す |
| **Post-Tool Stateful Guard v2**（`advisory`） | Production-ready | `POST /score_spans`、`POST /sessions/{id}/events` | 同じエラーの繰り返し（`semantic_error_repeat`）や、編集しないまま探索を続ける停滞（`exploration_stagnation`）を検知し、**1 行の Soft Nudge** を返す |
| **Pre-Tool Action Guard**（`GuardHead`） | **Experimental** | `POST /guard` | 実行前の操作について `repeat_failure` / `scope_drift` を判定し、`BLOCK` を返すことがある |

> [!IMPORTANT]
> 主軸は **Post-Tool**（実行後の出力圧縮と Guard v2 の advisory）です。Pre-Tool の `/guard` は任意で、v0.1 プリセットの `GuardHead` は短い手書き入力に対して判定が不安定なことが確認されています。使う場合は Shadow Mode から始め、実データで誤検知率を確かめてから有効化してください。

---

## 2. 組み込みポイント

エージェントの 1 ステップ（LLM がツール呼び出しを決める → ツールを実行 → 結果を LLM に返す）の中で、次の位置から呼び出します。

```text
┌─ LLM がツール呼び出しを決定
│
├─ [任意 / Experimental] ツール実行の直前
│     POST /v1/kev/guard                    BLOCK なら実行を見送り、reasons をもとに方向修正を促す
│
├─ ツールを実行
│
├─ [主軸] ツール出力を LLM に渡す前（出力がある場合: bash / read / grep など）
│     POST /v1/kev/score_spans              session_id + tool_name / is_error / target_files を付ける
│       → 選ばれたスパンだけを LLM に渡す（圧縮）
│       → advisory.recommended_nudge があれば、出力の末尾に 1 行だけ追記する
│
├─ [主軸] ツール実行の直後（出力を圧縮しない場合: 編集など）
│     POST /v1/kev/sessions/{id}/events     edit / bash_ok / read_only / failure を記録
│       → advisory.recommended_nudge があれば同様に 1 行追記する
│
└─ タスク終了時
      DELETE /v1/kev/sessions/{id}

監視: GET /v1/kev/health, GET /v1/kev/metrics
```

ポイント：

- **セッション ID はタスク（エージェントの 1 回の実行）ごとに 1 つ** 割り当てます。Guard v2 はセッション単位で「同じエラーが何回続いたか」「編集なしで何ターン読んだか」を数えます。
- `score_spans` に `tool_name` / `is_error` を渡すと、圧縮とセッション記録が 1 回の呼び出しで済みます。

  | `tool_name` | `is_error` | セッションへの記録 |
  | :--- | :--- | :--- |
  | 任意 | `true` | エラー（同じエラーの繰り返しを判定） |
  | `read` / `grep` / `glob` / `read_only_bash` | `false` | 読み取りのみ（停滞を判定） |
  | `bash` | `false` | コマンド成功（エラーと停滞のカウントをリセット） |
  | `edit` / `write` | — | ソースの編集 |

- **Soft Nudge は APC-safe に扱ってください。** 過去の会話は書き換えず、**今回のツール出力の末尾に 1 行だけ** 追記します。こうすると LLM サーバーの KV プレフィックスキャッシュ（APC）が壊れません。
- Soft Nudge が返るのは **`active` モードだけ** です。`shadow` モードではサーバーのログに記録されるだけで、レスポンスの `advisory` は `null` になります。

---

## 3. 5 分クイックスタート

### 3-1. インストールと起動

```bash
# インストール（Apple Silicon は MLX。Linux/CUDA/CPU は 'commandkev[torch,server]'）
uv tool install 'commandkev[mlx,server]'

# バックグラウンドで起動（初回はプリセットとベースモデル ~1.2 GB をダウンロード）
kev up --preset qwen3-0.6b --mode shadow     # 本番導入の最初はこちら
kev status                                   # 状態・遅延・圧縮率を確認
kev down                                     # 停止

# Soft Nudge を実際に受け取って試すときは active で起動
kev up --preset qwen3-0.6b --mode active
kev status
```

フォアグラウンドで動かしたい場合は `kev serve` を使います（`kev up` はこれをバックグラウンドで起動します）。

```bash
kev serve --preset qwen3-0.6b --mode shadow     # 既定ポート 8081
kev serve                                        # モデルなし（ヒューリスティック）でも API と Guard v2 は試せる
```

既定のポートは `8081` です。`kev up` / `kev status` / `kev down` はポート単位で状態を管理します。GUI（`kev gui`）も同じ `/v1/kev/*` を提供するため、GUI で選んだモデルにそのまま接続することもできます。

GUI を裏で起動するには `kev up --gui` を使います。GUI のオプション（`--workspace` / `--model` / `--presets-dir` / `--configs-dir` / `--allow-host` / `--max-upload-mb`）はそのまま渡せます。

```bash
kev up --gui --model preset:qwen3-0.6b   # GUI と /v1/kev/* を裏で起動
kev status                                # GUI の URL とワークスペースを表示
kev down                                  # serve / gui のどちらも停止
```

同じポートで `serve` と `gui` は併存できません。起動中の種類が違うときはエラーになるので、`kev down` するか `--port` を変えてください。

### 3-2. `curl` で確認

```bash
curl -s http://127.0.0.1:8081/v1/kev/health

curl -sS -X POST http://127.0.0.1:8081/v1/kev/score_spans \
  -H 'content-type: application/json' \
  -d '{"session_id":"demo-1","intent":"Fix ZeroDivisionError in src/calc.py",
       "raw_text":"tests/test_util.py::test_fmt PASSED\nTraceback (most recent call last):\n  File \"src/calc.py\", line 12\nZeroDivisionError: division by zero",
       "source_type":"test_log","token_budget":60,"tool_name":"bash","is_error":true}'

curl -s http://127.0.0.1:8081/v1/kev/metrics
```

各エンドポイントの入出力は http://127.0.0.1:8081/docs（Swagger UI）で確認・実行できます。

### 3-3. サンプルのエージェントループを実行

```bash
uv run python examples/agent_loop.py                      # repeat / stagnation の 2 シナリオ
uv run python examples/agent_loop.py --pre-guard          # Pre-Tool /guard も呼ぶ（drift シナリオを追加）
COMMANDKEV_BASE_URL=http://127.0.0.1:8082 uv run python examples/agent_loop.py --json
```

`examples/agent_loop.py` はリポジトリ同梱のサンプルです（PyPI パッケージには含まれません）。`COMMANDKEV_BASE_URL` はポートを変えた場合の例として `8082` を使っています。

LLM を使わず、台本どおりのツール呼び出しを再生します。`active` モードでは次のような Soft Nudge が表示されます。

```text
[06] bash  pytest tests/test_calc.py
     >>> [Kev Advisory] Same error pattern repeated 3x (sim=1.00). Your current hypothesis is not resolving the root cause. ...
[14] grep  grep -rn divide src/ (#13)
     >>> [Kev Advisory] 14 consecutive read-only turns with 0 source edits. ...
```

サーバーを止めた状態で実行しても、すべての呼び出しが Fail-Open で処理され、ループは最後まで完走します。

---

## 4. Python クライアント（`commandkev.client`）

HTTP 通信は標準ライブラリ（`urllib.request`）のみ、リクエスト/レスポンスのスキーマ検証に `pydantic` を使います。`pydantic` は `commandkev` 本体の依存関係に含まれます。

```python
from commandkev.client import KevClient, append_nudge, selected_text

kev = KevClient(session_id=task_id)          # COMMANDKEV_BASE_URL / COMMANDKEV_TIMEOUT を参照

# ツール出力を LLM に渡す前（主軸）
res = kev.score_spans(
    intent=task_description,
    raw_text=tool_output,
    source_type="test_log",                  # "test_log" | "grep_output" | "generic"
    token_budget=500,
    tool_name="bash",                        # "bash" | "read" | "grep" | "glob" | "read_only_bash" | "edit" | "write"
    is_error=exit_code != 0,
    target_files=touched_files,
)
observation = append_nudge(selected_text(res), res.advisory)   # 圧縮済み出力 + 最大 1 行の Nudge

# 出力を圧縮しないツールの直後（編集など）
ev = kev.record_event("edit", "edit src/calc.py", target_files=["src/calc.py"], tool_name="edit")
observation = append_nudge("(edit applied)", ev.advisory)

# 任意（Experimental）：実行前のチェック
g = kev.guard(proposed_action=command, target_files=files, allowed_scope=scope)
if g.blocked:
    ...  # 実行を見送り、g.reasons をもとに LLM へ方向修正を促す

kev.end_session()                            # タスク終了時
```

非同期版は `AsyncKevClient` です（同じメソッドを `await` で呼び出せます）。

```python
from commandkev.client import AsyncKevClient

kev = AsyncKevClient(session_id=task_id)
res = await kev.score_spans(intent=task, raw_text=output, tool_name="bash", is_error=True)
```

### 4-1. 設定

| 引数 / 環境変数 | 既定値 | 説明 |
| :--- | :--- | :--- |
| `base_url` / `COMMANDKEV_BASE_URL` | `http://127.0.0.1:8081` | `http://host:port` と `http://host:port/v1/kev` のどちらでもよい |
| `timeout` / `COMMANDKEV_TIMEOUT` | `2.0` 秒 | 1 リクエストあたりのタイムアウト |
| `strict` | `False` | `True` にすると Fail-Open せず `KevClientError` を送出 |
| `session_id` | `None` | 各メソッドで省略したときに使うセッション ID |

### 4-2. Fail-Open の約束

接続できない・タイムアウト・HTTP エラー・応答の形式が不正、のいずれの場合も例外は投げず、エージェントが安全に続行できる値を返します。

| メソッド | Fail-Open 時の戻り値 |
| :--- | :--- |
| `score_spans()` | 入力スパンをすべて `selected=True` で返す（`raw_text` だけ渡した場合は 1 スパンとしてそのまま返すので、ツール出力は欠けない）。`advisory=None` |
| `guard()` | `allow=True`、`blocked=False` |
| `record_event()` | `advisory=None` |
| `end_session()` | `deleted=False` |
| `health()` | `status="degraded"`、`backend="unreachable"` |
| `metrics()` | `{"available": False, "error": "<reason>"}` |

Fail-Open になった応答は `fallback_used=True` で、`fallback_reason` に `client_connection_error` / `client_timeout` / `client_http_<status>` / `client_bad_response` のいずれかが入ります（スキーマにこれらの項目がある場合）。引数の誤り（存在しない `event_type` など）は、送信前に `pydantic.ValidationError` になります。

### 4-3. Python 以外から使う場合

ただの JSON over HTTP なので、どの言語からでも呼び出せます。クライアントを自作する場合も、上の Fail-Open の約束（特に「`score_spans` が失敗したら元のツール出力をそのまま使う」「`guard` が失敗したら許可する」）を守ってください。

---

## 5. Claude Code のフック連携

`kev init claude-code` で、同梱のフックスクリプト（標準ライブラリのみ、Fail-Open）をインストールし、Claude Code の設定にマージできます。手動でセットアップする場合は「5-2. 手動で行う場合」を参照してください。

### 5-1. 推奨: `kev init claude-code`

```bash
kev init claude-code               # .claude/settings.local.json と .claude/hooks/kev_hook.py
kev init claude-code --shared      # .claude/settings.json（共有・VCS 管理）に書き込む
kev init claude-code --scope user  # ~/.claude/settings.json（全プロジェクト）
kev init claude-code --uninstall   # CommandKev のエントリと kev_hook.py を削除
```

- 既存の `settings*.json` は保持したままマージし、再実行しても重複しません。`--uninstall` は CommandKev の設定エントリとインストール済みの `kev_hook.py` だけを削除し、他の設定・フックは保持します。
- `--dry-run` で差分だけを確認、`--backup` で書き込み前にバックアップできます。
- 既定は Post-Tool（`PostToolUse` / `PostToolUseFailure`）のみで、Guard v2 の 1 行 Soft Nudge を `additionalContext` として渡します。ツール出力そのものは圧縮しません（圧縮は `/score_spans`、自作エージェントへの組み込み）。
- 実行前の `/guard` も試す場合は `--pre-guard`（Experimental）を付けます。`shadow` モードのサーバーはブロックしません。
- フックの対象は macOS / Linux（POSIX）のみです。Windows はサポートされません。

インストール後は `kev status` か `kev doctor` でフックの状態を確認できます。

### 5-2. 手動で行う場合

`examples/claude_code_hooks/` に、Claude Code のフックから CommandKev を呼び出す例があります（標準ライブラリだけで動作し、Fail-Open）。

```bash
mkdir -p .claude/hooks
cp examples/claude_code_hooks/kev_hook.py .claude/hooks/
# settings.example.json の "hooks" を .claude/settings.json にマージする
```

`settings.example.json`（推奨・主軸）：

| フック | 対象ツール | 動作 |
| :--- | :--- | :--- |
| `PostToolUse` | Bash / Edit / Write / NotebookEdit / Read / Grep / Glob | セッションに `edit` / `read_only` / `bash_ok` を記録 |
| `PostToolUseFailure` | Bash / Edit / Write / NotebookEdit | `failure` を記録（エラー文から `error_type` を抽出） |

Guard v2 が `recommended_nudge` を返したときだけ、それを `additionalContext` として 1 行 Claude に渡します。ツールの出力自体は変更しません。セッション ID には Claude Code のセッション ID を使います。

`settings.pretool.example.json`（任意・Experimental）は、`PreToolUse` で Bash / Edit / Write の実行前に `/guard` を呼びます。サーバーが `blocked=true` を返したときだけ `permissionDecision: "deny"` で実行を止めます。`shadow` モードのサーバーは止めないので、最初は shadow で記録だけ取ってください。

### 5-3. 環境変数

| 変数 | 既定値 | 説明 |
| :--- | :--- | :--- |
| `COMMANDKEV_BASE_URL` | `http://127.0.0.1:8081` | サーバーの URL |
| `COMMANDKEV_HOOK_TIMEOUT` | `1.5` 秒 | 1 回のフックでの HTTP タイムアウト |
| `COMMANDKEV_ALLOWED_SCOPE` | なし | `pre` で `/guard` に渡す許可範囲（カンマ区切り） |
| `COMMANDKEV_HOOK_LOG` | なし | 指定したファイルに、フックの呼び出しを 1 行ずつ JSON で追記（デバッグ用） |

### 5-4. 注意

- サーバーが止まっている、タイムアウトした、入力が想定外の形式だった、などの場合、フックは **何も出力せず終了コード 0** で終わります。Claude Code の動作を止めることはありません。
- Bash の「読み取りのみのコマンド」（`ls`、`cat`、`grep`、`git status` など）は、簡易な判定で `read_only` として記録します。リダイレクト（`>`）や `sed -i` を含むコマンドは読み取りのみとは見なしません。
- Claude Code のフック仕様（イベント名、入出力の JSON）は、[公式ドキュメント](https://code.claude.com/docs/en/hooks) の内容に合わせています。仕様が変わった場合は `kev_hook.py` の `build_event()` を調整してください。

---

## 6. 運用

### 6-1. Shadow Mode から `active` へ

1. **Shadow Mode で起動**（`--mode shadow`）。圧縮は行わず（全スパンを `selected=True` で返す）、Guard v2 の Nudge も返しません。ブロックもしません。サーバーログに「本来ならどうしていたか」（`would_keep_span_ids`、`would_block`、shadow advisory）が記録されます。
2. **観測**：`GET /v1/kev/metrics` とサーバーログで、遅延（`kev_latency_p95_ms`）、Fail-Open の回数（`kev_fallbacks`）、圧縮率（`tokens_out / tokens_in`）、advisory の発火回数（`advisory_semantic_repeat` / `advisory_stagnation`）を確認します。
3. **`active` に切り替え**：問題がなければ `kev down` で停止し、`kev up --preset qwen3-0.6b --mode active` で再起動します。Pre-Tool `/guard` を使う場合は、誤ってブロックする率を別途確認してから有効にしてください。

### 6-2. `/metrics` の主な項目

| 項目 | 意味 |
| :--- | :--- |
| `kev_requests` / `kev_score_spans_requests` / `kev_guard_requests` / `kev_event_requests` | リクエスト数 |
| `kev_fallbacks` | サーバー側で Fail-Open（ヒューリスティック判定）になった回数 |
| `tokens_in` / `tokens_out` | 圧縮前後のトークン数（`score_spans`） |
| `advisory_semantic_repeat` / `advisory_stagnation` | Soft Nudge の発火回数 |
| `guard_triggers` | `/guard` が BLOCK 判定を出した回数 |
| `kev_latency_p50_ms` / `kev_latency_p95_ms` | 遅延 |
| `sessions` | セッションごとの内訳 |

### 6-3. 遅延とサーバー側の Fail-Open

- サーバーは `timeout_ms`（既定 300ms）を超えると、ヒューリスティック判定で即座に応答します（`fallback_used=true`）。生成用の LLM と GPU を共有している場合も、エージェントを待たせません。
- 参考値：Apple Silicon + `qwen3-0.6b` で `score_spans` の p50 は数〜数十 ms です（[README](../README.md) の E2E 計測では p50 41.7ms / p95 111.1ms）。
- クライアント側のタイムアウト（`COMMANDKEV_TIMEOUT`）は、サーバーの `timeout_ms` より長めに設定してください（既定 2 秒）。

### 6-4. 閾値の調整（`ServeConfig` / `--config` の YAML）

| 項目 | 既定値 | 意味 |
| :--- | :--- | :--- |
| `semantic_error_streak_threshold` | 3 | 同じエラーが何回続いたら Nudge を出すか |
| `semantic_error_hybrid_threshold` | 0.72 | エラーを「同じ」と見なす類似度 |
| `stagnation_read_only_streak` | 14 | 編集なしの読み取りが何回続いたら Nudge を出すか |
| `stagnation_cold_read_streak` | 6 | 関連度の低い読み取りが何回続いたら Nudge を出すか |
| `stagnation_no_edit_turn_cap` | 26 | 編集なしで何ターン経ったら 1 回だけ Nudge を出すか |
| `advisory_cooldown_turns` | 4 | Nudge を出した後、次を出すまで空けるターン数 |
| `repeat_failure_threshold` / `scope_drift_threshold` | 0.7 / 0.7 | `/guard` の閾値。モデルの `head_meta` に `recommended_threshold` がある場合はそちらが優先される |

---

## 7. トラブルシューティング

まず `kev doctor` を実行してください。Python・推論バックエンド（MLX / torch）・`server` extra・プリセット・ポート・Claude Code フックの状態を確認できます（ネットワーク確認は `kev doctor --online`）。

| 症状 | 確認すること |
| :--- | :--- |
| プリセットのダウンロードや `kev doctor --online` が `CERTIFICATE_VERIFY_FAILED` で失敗する | python.org 版の Python は macOS の証明書ストアを使わない。`Install Certificates.command` を実行するか、`SSL_CERT_FILE` に CA バンドル（例: `python -m certifi`）を指定する。CommandKev は `certifi` の CA バンドルにも自動でフォールバックする |
| `fallback_reason` が `client_connection_error` | サーバーが起動しているか、`COMMANDKEV_BASE_URL` とポートが正しいか。`kev status` で状態を確認 |
| `fallback_reason` が `client_timeout` | 初回のモデル読み込み中ではないか、`COMMANDKEV_TIMEOUT` が短すぎないか |
| 初回の起動・推論がとても遅い | ベースモデル（qwen3-0.6b で約 1.2 GB）を初回ダウンロードしている。`kev logs -f` で進捗を確認 |
| CPU のみの環境で毎回 Fail-Open になる | 既定の `timeout_ms=300` を超えている。`kev serve --backend heuristic` にするか、serve 設定の `timeout_ms` を上げる。`kev doctor` の CPU のみ警告を確認 |
| Linux で `torch` / `transformers` が見つからない | `commandkev[torch,server]` をインストールする（`torch` extra に `transformers` が含まれる） |
| Nudge がまったく返らない | サーバーが `active` モードか（`/health` の `mode`）、毎回同じ `session_id` を渡しているか、`tool_name` / `is_error` を渡しているか |
| すべてのスパンが選ばれ、圧縮されない | Shadow Mode になっていないか、`token_budget` が大きすぎないか |
| `/guard` が頻繁に BLOCK する | Experimental 機能です。Shadow Mode で記録だけ取るか、`/guard` を使わない構成にしてください |
| Claude Code で何も起きない | `kev status` / `kev doctor` でフック状態を確認。`COMMANDKEV_HOOK_LOG` を設定して、フックが呼ばれているか、どのイベントとして記録されたかを確認 |
