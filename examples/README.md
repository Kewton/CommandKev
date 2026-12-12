# CommandKev examples

| Path | What it shows |
| :--- | :--- |
| [`agent_loop.py`](agent_loop.py) | LLM-free agent loop wired to CommandKev: output compression + Post-Tool Guard v2 Soft Nudges (+ optional pre-tool `/guard`). Fails open when the server is down. |
| [`sample_traces.py`](sample_traces.py) | Deterministic Python / TypeScript / Rust `AgentTraceRecord` samples for `kev extract --traces` and the GUI trace upload. |
| [`claude_code_hooks/`](claude_code_hooks/) | Claude Code hooks (`PostToolUse` / `PostToolUseFailure` → session events + Soft Nudge via `additionalContext`; optional `PreToolUse` → `/guard`). Standard library only. |

```bash
uv run kev serve --preset qwen3-0.6b --mode active     # or: uv run kev serve (heuristic)
uv run python examples/agent_loop.py [--pre-guard] [--json]
```

See the integration guide: [English](../docs/agent_integration.en.md) / [日本語](../docs/agent_integration.ja.md).

## Startup training data

`*.jsonl` files are never committed (`tests/unit/test_oss_hygiene.py`). Generate a sample on
demand instead. The default is 9 tasks: three each of Python, TypeScript and Rust, with
positive / negative spans and the four Guard shapes (first failure, repeated failure, scope
drift, successful retest).

```bash
# stdout (JSONL); the note goes to stderr
uv run python examples/sample_traces.py > /tmp/sample_traces.jsonl

# or write the file directly
uv run python examples/sample_traces.py --out /tmp/sample_traces.jsonl

# the same generator through the CLI (JSON array with --format json)
uv run kev sample-traces --out /tmp/sample_traces.jsonl --num-tasks 9 --seed 42
uv run kev sample-traces --format json --num-tasks 3
```

Then extract training examples or upload the file to the GUI (**Datasets → + Create dataset
→ Upload traces**):

```bash
uv run kev extract --traces /tmp/sample_traces.jsonl --out-dir artifacts/datasets/sample
uv run kev gui    # open http://127.0.0.1:8081/ui/ and use the Datasets screen
```

The GUI endpoint `GET /ui/api/datasets/sample-traces` serves the same NDJSON, and **Try now
with sample data** uploads it in one click.

### Three ways to get data

1. **Sample / synthetic** — try the pipeline first: `kev sample-traces` (this page), the GUI
   buttons, or `kev extract --synthetic 24 --out-dir artifacts/datasets/synthetic`.
2. **Public SWE corpus** — practical training: `kev corpus build --out-dir ... --public-swe-resolved 50`.
3. **`git replay`** — adapt to your own repository: `kev corpus build --out-dir ... --replay-repo lang:name:path:count`.

Inference alone needs no dataset: use the official preset `qwen3-0.6b` (see the
[GUI tutorial](../docs/tutorial/gui.en.md)).
