# Changelog

All notable changes to CommandKev are documented in this file.

## [0.1.2] - 2026-12-08

### Added
- **Official Preset Auto-Pull (`src/commandkev/presets.py`)**: `kev serve --preset qwen3-0.6b`, `kev pull`, and `kev gui --model preset:...` automatically download and SHA-256 verify pretrained `.safetensors` + `model.head_meta.json` assets from GitHub Releases into `~/.cache/commandkev/presets/`.
- **Fast Signal Lane Production Controls**: `max_concurrent_forwards` GPU semaphore (`ServeConfig`, default `2`), `GET /v1/kev/metrics` latency/compression/session telemetry, and `configs/serve_qwen3_0.6b.yaml`.
- **Local Management GUI (`kev gui`)**: Dependency-free EN/JA browser UI (`Data`, `Models`, `Train`, `Jobs`, `Inference`), live hot-swap serving, external/Colab weight import with SHA-256 & compatibility validation.
- **GitHub Actions CI**: Automated `ruff check`, `ruff format --check`, and `pytest` across Python 3.11 and 3.12.
- **Public Preset & E2E Documentation**: `docs/presets_v0.1.md`, `CONTRIBUTING.md`, `SECURITY.md`, and verified SWE-bench Verified 24-task A/B metrics in `README.md`.

### Verified E2E Results (SWE-bench Verified 24 tasks, 4-parallel, 1800s cap, `oMLX` `Qwen4-35B-A3B-oQ4e-mtp`)
- Official solve rate: **11/24 (45.8%) vs 11/24 (45.8%)** (zero regression)
- GPU request time: **-7.2%**, prefill time: **-10.5%**, worst-case tail latency: **-24.6%**, peak oMLX RSS: **-14.5%**, KV cache hit rate: **96.36% (+0.10 pt)**
- Fast Signal Lane telemetry: **p50 41.7 ms / p95 111.1 ms**, **0 / 1,218 fallbacks (0%)**, **0 HTTP errors**

## [0.1.1] - 2026-12-08
- Multi-language 424-session corpus builder (`kev corpus build/stats`) with SWE-bench Verified exclusion and path anonymization audits.
- PHOTON-inspired low-rank bottleneck adapter, head-tail truncation, residual prior, regularized temperature calibration, and cross-platform MLX ⇄ PyTorch weight parity (`atol=1e-4`).

## [0.1.0] - 2026-12-07
- Initial release of CommandKev System-1 signal engine, FastAPI `/v1/kev/*` endpoints, Fail-Open heuristic fallback, and CLI (`extract`, `train`, `calibrate`, `eval`, `serve`, `bench`).
