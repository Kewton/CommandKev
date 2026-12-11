# Contributing to CommandKev

Thank you for your interest in contributing to CommandKev!

## Development Setup

CommandKev uses Python 3.11+ and [`uv`](https://docs.astral.sh/uv/):

```bash
# macOS (Apple Silicon, MLX + PyTorch CPU parity)
uv sync --extra mlx --extra torch --extra server --extra dev

# Linux / Windows (PyTorch + FastAPI server)
uv sync --extra torch --extra server --extra dev
```

## Before Opening a Pull Request

Run linting, formatting, and tests locally:

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run pytest -v
```

## Guidelines

- **Clean-room & License Hygiene**: Do not commit proprietary logs, raw datasets (`workspace/`), large binaries (`.safetensors`, `.npz`, `.jsonl`), or personal local paths (`/Users/...`).
- **Fail-Open Safety**: Any change to `/v1/kev/*` serving paths must preserve strict Fail-Open behavior (`timeout_ms` -> `HeuristicBackend`) and zero breaking changes for callers.
- **Cross-Backend Parity**: Adapter or head math changes must keep MLX and PyTorch inference outputs numerically consistent (`tests/parity/test_mlx_torch_parity.py`, `atol=1e-4`).
- **License**: All contributions are licensed under the Apache License, Version 2.0.
