# CommandKev examples

| Path | What it shows |
| :--- | :--- |
| [`agent_loop.py`](agent_loop.py) | LLM-free agent loop wired to CommandKev: output compression + Post-Tool Guard v2 Soft Nudges (+ optional pre-tool `/guard`). Fails open when the server is down. |
| [`claude_code_hooks/`](claude_code_hooks/) | Claude Code hooks (`PostToolUse` / `PostToolUseFailure` → session events + Soft Nudge via `additionalContext`; optional `PreToolUse` → `/guard`). Standard library only. |

```bash
uv run kev serve --preset qwen3-0.6b --mode active     # or: uv run kev serve (heuristic)
uv run python examples/agent_loop.py [--pre-guard] [--json]
```

See the integration guide: [English](../docs/agent_integration.en.md) / [日本語](../docs/agent_integration.ja.md).
