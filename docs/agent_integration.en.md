# AI Agent Integration Guide (Startup)

English | [日本語](agent_integration.ja.md)

How to plug CommandKev (`/v1/kev/*`) into any AI coding agent. Any agent that can make HTTP calls can use it, whatever its language or framework.

- 5-minute quickstart: install from PyPI → `kev up` to start → check with `curl` / `kev status`
- Python client `commandkev.client`: standard-library HTTP only, `pydantic` for schema validation; never stops your agent when the server is down (Fail-Open)
- Claude Code hooks: `kev init claude-code` (recommended) or the manual `examples/claude_code_hooks/` setup
- Operations: Shadow Mode → `active`, observing `GET /v1/kev/metrics`, tuning thresholds

For CommandInfer, see also the [CommandInfer integration guide](commandinfer_integration.md) (Japanese).

For the GUI (creating data, training, trying inference), see the [GUI tutorial](tutorial/gui.en.md).

---

## 0. `active` vs `shadow`

| Mode | Purpose | Behavior |
| :--- | :--- | :--- |
| `active` (default) | Personal use; try the behavior right away | Tool output compression and Guard v2 Soft Nudges are enabled. Usable in production agents too |
| `shadow` | Safety check before embedding in a production agent | Nothing is compressed, nudged or blocked; the server only logs what it would have done |

Start in `active` to see the behavior, then review false positives and latency in `shadow` on real traffic before switching a production agent to `active`.

---

## 1. What you get

| Feature | Status | Endpoint | Role |
| :--- | :--- | :--- | :--- |
| **Post-Tool Context Gate** (`SpanScorerHead`) | Production-ready | `POST /score_spans` | Compresses tool output (test logs, grep results, ...) under a token budget; Traceback / `FAILED` lines are always kept |
| **Post-Tool Stateful Guard v2** (`advisory`) | Production-ready | `POST /score_spans`, `POST /sessions/{id}/events` | Detects the same error repeating (`semantic_error_repeat`) and exploration without edits (`exploration_stagnation`), and returns a **one-line Soft Nudge** |
| **Pre-Tool Action Guard** (`GuardHead`) | **Experimental** | `POST /guard` | Scores `repeat_failure` / `scope_drift` for an action before it runs and may return `BLOCK` |

> [!IMPORTANT]
> The main path is **Post-Tool**: output compression plus Guard v2 advisories after a tool runs. The pre-tool `/guard` is optional. The v0.1 preset's `GuardHead` has been observed to be unstable on short hand-written inputs. If you use it, start in Shadow Mode and check its false-positive rate on real traffic before enabling it.

---

## 2. Integration points

Call CommandKev at these points of each agent step (the LLM picks a tool call → the tool runs → the result goes back to the LLM):

```text
┌─ LLM decides on a tool call
│
├─ [optional / Experimental] right before the tool runs
│     POST /v1/kev/guard                    on BLOCK, skip the tool and steer the LLM using `reasons`
│
├─ run the tool
│
├─ [main] before the tool output goes to the LLM (tools with output: bash / read / grep ...)
│     POST /v1/kev/score_spans              with session_id + tool_name / is_error / target_files
│       → pass only the selected spans to the LLM (compression)
│       → if advisory.recommended_nudge is set, append it as ONE trailing line
│
├─ [main] right after the tool runs (tools whose output you don't compress, e.g. edits)
│     POST /v1/kev/sessions/{id}/events     record edit / bash_ok / read_only / failure
│       → append advisory.recommended_nudge the same way
│
└─ when the task ends
      DELETE /v1/kev/sessions/{id}

Monitoring: GET /v1/kev/health, GET /v1/kev/metrics
```

Notes:

- **Use one session id per task** (one agent run). Guard v2 counts per session: how many times the same error repeated, and how many read-only turns passed without an edit.
- Passing `tool_name` / `is_error` to `score_spans` compresses the output and records the step in a single call:

  | `tool_name` | `is_error` | recorded in the session as |
  | :--- | :--- | :--- |
  | any | `true` | error (repeat-error detection) |
  | `read` / `grep` / `glob` / `read_only_bash` | `false` | read-only (stagnation detection) |
  | `bash` | `false` | command succeeded (resets the error and stagnation counters) |
  | `edit` / `write` | — | source edit |

- **Keep Soft Nudges APC-safe.** Never rewrite earlier turns. Append **one line to the end of the current tool output** only, so the LLM server's KV prefix cache (APC) stays intact.
- Soft Nudges are returned **only in `active` mode**. In `shadow` mode they are only logged server-side, and `advisory` is `null` in responses.

---

## 3. 5-minute quickstart

### 3-1. Install and start

```bash
# Install (Apple Silicon MLX; Linux/CUDA/CPU: 'commandkev[torch,server]')
uv tool install 'commandkev[mlx,server]'

# Start in the background (first run downloads the preset and the ~1.2 GB base model)
kev up --preset qwen3-0.6b --mode shadow     # start production rollouts here
kev status                                   # status, latency, compression
kev down                                     # stop

# Use active mode to actually receive Soft Nudges
kev up --preset qwen3-0.6b --mode active
kev status
```

To run in the foreground, use `kev serve` (`kev up` starts it in the background):

```bash
kev serve --preset qwen3-0.6b --mode shadow     # default port 8081
kev serve                                        # without a model (heuristic) you can still try the API and the Guard v2 flow
```

The default port is `8081`. `kev up` / `kev status` / `kev down` track state per port. The GUI (`kev gui`) serves the same `/v1/kev/*`, so you can also connect to the model selected in the GUI.

Start the GUI in the background with `kev up --gui`. The GUI options (`--workspace` / `--model` / `--presets-dir` / `--configs-dir` / `--allow-host` / `--max-upload-mb`) are passed through:

```bash
kev up --gui --model preset:qwen3-0.6b   # GUI + /v1/kev/* in the background
kev status                                # shows the GUI URL and workspace
kev down                                  # stops either serve or gui
```

`serve` and `gui` cannot share a port. Starting one while the other is running is an error, so run `kev down` first or change `--port`.

### 3-2. Check with `curl`

```bash
curl -s http://127.0.0.1:8081/v1/kev/health

curl -sS -X POST http://127.0.0.1:8081/v1/kev/score_spans \
  -H 'content-type: application/json' \
  -d '{"session_id":"demo-1","intent":"Fix ZeroDivisionError in src/calc.py",
       "raw_text":"tests/test_util.py::test_fmt PASSED\nTraceback (most recent call last):\n  File \"src/calc.py\", line 12\nZeroDivisionError: division by zero",
       "source_type":"test_log","token_budget":60,"tool_name":"bash","is_error":true}'

curl -s http://127.0.0.1:8081/v1/kev/metrics
```

Request and response schemas can be explored and tried at http://127.0.0.1:8081/docs (Swagger UI).

### 3-3. Run the sample agent loop

```bash
uv run python examples/agent_loop.py                      # repeat / stagnation scenarios
uv run python examples/agent_loop.py --pre-guard          # also call pre-tool /guard (adds a drift scenario)
COMMANDKEV_BASE_URL=http://127.0.0.1:8082 uv run python examples/agent_loop.py --json
```

`examples/agent_loop.py` is a repository-bundled sample (it is not part of the PyPI package). The `COMMANDKEV_BASE_URL` line uses `8082` as an example of changing the port.

The loop replays scripted tool calls without an LLM. In `active` mode you will see Soft Nudges such as:

```text
[06] bash  pytest tests/test_calc.py
     >>> [Kev Advisory] Same error pattern repeated 3x (sim=1.00). Your current hypothesis is not resolving the root cause. ...
[14] grep  grep -rn divide src/ (#13)
     >>> [Kev Advisory] 14 consecutive read-only turns with 0 source edits. ...
```

With the server stopped, every call fails open and the loop still runs to completion.

---

## 4. Python client (`commandkev.client`)

HTTP transport is standard library only (`urllib.request`); request/response schema validation uses `pydantic`, which is already a dependency of `commandkev`.

```python
from commandkev.client import KevClient, append_nudge, selected_text

kev = KevClient(session_id=task_id)          # reads COMMANDKEV_BASE_URL / COMMANDKEV_TIMEOUT

# Before the tool output goes to the LLM (main path)
res = kev.score_spans(
    intent=task_description,
    raw_text=tool_output,
    source_type="test_log",                  # "test_log" | "grep_output" | "generic"
    token_budget=500,
    tool_name="bash",                        # "bash" | "read" | "grep" | "glob" | "read_only_bash" | "edit" | "write"
    is_error=exit_code != 0,
    target_files=touched_files,
)
observation = append_nudge(selected_text(res), res.advisory)   # compressed output + at most one nudge line

# Right after tools whose output you don't compress (e.g. edits)
ev = kev.record_event("edit", "edit src/calc.py", target_files=["src/calc.py"], tool_name="edit")
observation = append_nudge("(edit applied)", ev.advisory)

# Optional (Experimental): pre-tool check
g = kev.guard(proposed_action=command, target_files=files, allowed_scope=scope)
if g.blocked:
    ...  # skip the tool and steer the LLM using g.reasons

kev.end_session()                            # when the task ends
```

The async variant is `AsyncKevClient`, with the same methods as coroutines:

```python
from commandkev.client import AsyncKevClient

kev = AsyncKevClient(session_id=task_id)
res = await kev.score_spans(intent=task, raw_text=output, tool_name="bash", is_error=True)
```

### 4-1. Configuration

| Argument / env var | Default | Description |
| :--- | :--- | :--- |
| `base_url` / `COMMANDKEV_BASE_URL` | `http://127.0.0.1:8081` | Both `http://host:port` and `http://host:port/v1/kev` are accepted |
| `timeout` / `COMMANDKEV_TIMEOUT` | `2.0` s | Per-request timeout |
| `strict` | `False` | `True` raises `KevClientError` instead of failing open |
| `session_id` | `None` | Session id used when a method call omits it |

### 4-2. Fail-Open contract

Connection errors, timeouts, HTTP errors and malformed responses never raise. Each method returns a value that lets the agent continue safely:

| Method | Fail-Open result |
| :--- | :--- |
| `score_spans()` | every input span with `selected=True`; with only `raw_text`, a single span holding it unchanged, so tool output is never lost. `advisory=None` |
| `guard()` | `allow=True`, `blocked=False` |
| `record_event()` | `advisory=None` |
| `end_session()` | `deleted=False` |
| `health()` | `status="degraded"`, `backend="unreachable"` |
| `metrics()` | `{"available": False, "error": "<reason>"}` |

Fail-open responses have `fallback_used=True`. Where the schema has a `fallback_reason` field, it is one of `client_connection_error` / `client_timeout` / `client_http_<status>` / `client_bad_response`. Invalid arguments (e.g. an unknown `event_type`) raise `pydantic.ValidationError` before anything is sent.

### 4-3. From other languages

The API is plain JSON over HTTP. If you write your own client, keep the same Fail-Open contract: above all, if `score_spans` fails use the original tool output as is, and if `guard` fails allow the action.

---

## 5. Claude Code hooks

`kev init claude-code` installs the bundled hook script (standard library only, Fail-Open) and merges it into your Claude Code settings. For manual setup, see "5-2. Manual setup".

### 5-1. Recommended: `kev init claude-code`

```bash
kev init claude-code               # .claude/settings.local.json and .claude/hooks/kev_hook.py
kev init claude-code --shared      # write .claude/settings.json (shared, version-controlled)
kev init claude-code --scope user  # ~/.claude/settings.json (all projects)
kev init claude-code --uninstall   # remove CommandKev entries and kev_hook.py
```

- Existing `settings*.json` files are merged without dropping unrelated keys or hooks; re-running updates in place. `--uninstall` removes only CommandKev's settings entries and the installed `kev_hook.py`; other settings and hooks are preserved.
- `--dry-run` shows the diff without writing; `--backup` backs up the settings file first.
- By default only the Post-Tool hooks (`PostToolUse` / `PostToolUseFailure`) are installed; they pass Guard v2's one-line Soft Nudge as `additionalContext`. Tool output itself is not compressed (compression is `/score_spans`, for your own agent integration).
- Add `--pre-guard` (Experimental) to also call pre-tool `/guard`. A `shadow` server never blocks.
- The hook targets macOS / Linux (POSIX) only; Windows is not supported.

After installing, check the hook state with `kev status` or `kev doctor`.

### 5-2. Manual setup

`examples/claude_code_hooks/` calls CommandKev from Claude Code hooks (standard library only, Fail-Open).

```bash
mkdir -p .claude/hooks
cp examples/claude_code_hooks/kev_hook.py .claude/hooks/
# merge the "hooks" block of settings.example.json into .claude/settings.json
```

`settings.example.json` (recommended, main path):

| Hook | Tools | Behavior |
| :--- | :--- | :--- |
| `PostToolUse` | Bash / Edit / Write / NotebookEdit / Read / Grep / Glob | Records `edit` / `read_only` / `bash_ok` in the session |
| `PostToolUseFailure` | Bash / Edit / Write / NotebookEdit | Records `failure` (`error_type` is parsed from the error text) |

Only when Guard v2 returns a `recommended_nudge` does the hook pass it to Claude as one line of `additionalContext`. Tool output itself is never modified. The Claude Code session id is used as the CommandKev session id.

`settings.pretool.example.json` (optional, Experimental) calls `/guard` in `PreToolUse` before Bash / Edit / Write. It denies the call with `permissionDecision: "deny"` only when the server returns `blocked=true`. A server in `shadow` mode never blocks, so start in shadow and only record.

### 5-3. Environment variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `COMMANDKEV_BASE_URL` | `http://127.0.0.1:8081` | Server URL |
| `COMMANDKEV_HOOK_TIMEOUT` | `1.5` s | HTTP timeout per hook call |
| `COMMANDKEV_ALLOWED_SCOPE` | none | Allowed paths passed to `/guard` by `pre` (comma-separated) |
| `COMMANDKEV_HOOK_LOG` | none | Append one JSON line per hook call to this file (debugging) |

### 5-4. Notes

- If the server is down, a request times out, or the input has an unexpected shape, the hook **prints nothing and exits 0**. It never stops Claude Code.
- Read-only Bash commands (`ls`, `cat`, `grep`, `git status`, ...) are recorded as `read_only` by a simple heuristic. Commands containing redirection (`>`) or `sed -i` are not treated as read-only.
- The hook follows the [Claude Code hooks documentation](https://code.claude.com/docs/en/hooks) (event names, input/output JSON). If the hook interface changes, adjust `build_event()` in `kev_hook.py`.

---

## 6. Operations

### 6-1. Shadow Mode → `active`

1. **Start in Shadow Mode** (`--mode shadow`). Nothing is compressed (all spans come back with `selected=True`), no Guard v2 nudges are returned, and nothing is blocked. The server log records what it would have done (`would_keep_span_ids`, `would_block`, shadow advisories).
2. **Observe** latency (`kev_latency_p95_ms`), server-side fail-opens (`kev_fallbacks`), compression (`tokens_out / tokens_in`) and advisory counts (`advisory_semantic_repeat` / `advisory_stagnation`) via `GET /v1/kev/metrics` and the server log.
3. **Switch to `active`** by stopping with `kev down` and running `kev up --preset qwen3-0.6b --mode active` again. If you use pre-tool `/guard`, check its false-block rate separately before enabling it.

### 6-2. Main `/metrics` fields

| Field | Meaning |
| :--- | :--- |
| `kev_requests` / `kev_score_spans_requests` / `kev_guard_requests` / `kev_event_requests` | Request counts |
| `kev_fallbacks` | Server-side fail-opens (heuristic fallback) |
| `tokens_in` / `tokens_out` | Tokens before / after compression (`score_spans`) |
| `advisory_semantic_repeat` / `advisory_stagnation` | Soft Nudges fired |
| `guard_triggers` | `/guard` BLOCK decisions |
| `kev_latency_p50_ms` / `kev_latency_p95_ms` | Latency |
| `sessions` | Per-session breakdown |

### 6-3. Latency and server-side Fail-Open

- When `timeout_ms` (default 300 ms) is exceeded, the server answers immediately with the heuristic backend (`fallback_used=true`). Agents are not kept waiting, even when the GPU is shared with the generation LLM.
- Reference: on Apple Silicon with `qwen3-0.6b`, `score_spans` p50 is a few to a few tens of ms. The E2E numbers in the [README](../README.md) are p50 41.7 ms / p95 111.1 ms.
- Keep the client timeout (`COMMANDKEV_TIMEOUT`, default 2 s) longer than the server's `timeout_ms`.

### 6-4. Thresholds (`ServeConfig` / `--config` YAML)

| Field | Default | Meaning |
| :--- | :--- | :--- |
| `semantic_error_streak_threshold` | 3 | Same-error repetitions before a nudge |
| `semantic_error_hybrid_threshold` | 0.72 | Similarity at which errors count as "the same" |
| `stagnation_read_only_streak` | 14 | Read-only turns without edits before a nudge |
| `stagnation_cold_read_streak` | 6 | Low-relevance reads in a row before a nudge |
| `stagnation_no_edit_turn_cap` | 26 | Turns without any edit before a one-time nudge |
| `advisory_cooldown_turns` | 4 | Turns to wait after a nudge before the next one |
| `repeat_failure_threshold` / `scope_drift_threshold` | 0.7 / 0.7 | `/guard` thresholds; the model's `recommended_threshold` in `head_meta` takes precedence |

---

## 7. Troubleshooting

Run `kev doctor` first: it checks Python, the inference backends (MLX / torch), the `server` extra, presets, the port and the Claude Code hook (network probes with `kev doctor --online`).

| Symptom | Check |
| :--- | :--- |
| Preset download or `kev doctor --online` fails with `CERTIFICATE_VERIFY_FAILED` | python.org's Python does not use the macOS certificate store. Run `Install Certificates.command`, or set `SSL_CERT_FILE` to a CA bundle (for example `python -m certifi`). CommandKev also falls back to `certifi`'s CA bundle automatically |
| `fallback_reason` is `client_connection_error` | Is the server running? Are `COMMANDKEV_BASE_URL` and the port correct? Check with `kev status` |
| `fallback_reason` is `client_timeout` | Is the model still loading on first start? Is `COMMANDKEV_TIMEOUT` too short? |
| The first start / inference is very slow | The base model (~1.2 GB for qwen3-0.6b) is being downloaded for the first time. Follow progress with `kev logs -f` |
| Every request fails open on a CPU-only machine | The default `timeout_ms=300` is too short. Use `kev serve --backend heuristic`, or raise `timeout_ms` in the serve config. Check the CPU-only warning from `kev doctor` |
| `torch` / `transformers` is missing on Linux | Install `commandkev[torch,server]` (the `torch` extra includes `transformers`) |
| No nudges at all | Is the server in `active` mode (`mode` in `/health`)? Do you pass the same `session_id` every time, along with `tool_name` / `is_error`? |
| Every span is selected, nothing is compressed | Is the server in Shadow Mode? Is `token_budget` too large? |
| `/guard` blocks too often | It is Experimental. Keep it in Shadow Mode (record only) or don't use `/guard` |
| Nothing happens in Claude Code | Check the hook with `kev status` / `kev doctor`; set `COMMANDKEV_HOOK_LOG` to see that the hook runs and which events it records |
