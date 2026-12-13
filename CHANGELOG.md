# Changelog

All notable changes to CommandKev are documented in this file.

## [0.3.1] - 2026-12-13

Fixes after v0.3.0: a reliable Colab quickstart, a corrected serving config and up-to-date tutorials (milestone v0.3.1).

### Added
- The Colab quickstart prints how long each inference took and whether it fits the default 300 ms (#91).

### Changed
- `serve_qwen3_0.6b.yaml` uses `rope_theta: 1000000.0`, the value the official `qwen3-0.6b` preset was trained with. **Scores can change slightly if you serve the official weights with this file**; they now match `--preset qwen3-0.6b` (#86).
- The Colab quickstart asks for a T4 GPU and stops before the real model when there is none. Turn on `CONTINUE_ON_CPU` to run on the CPU anyway (#91).
- The GUI tutorial screenshots show the current screens. The three GIF clips of the old screens were removed (#85).

### Fixed
- The Colab quickstart no longer falls back to the heuristic backend because of the default 300 ms timeout: the servers it starts with a real model or trained weights allow 120 seconds. The product default and the packaged `serve_config.yaml` are unchanged (#91).
- The documentation agrees with the GUI and the CLI on command names, button names and positions, and which serving config to use with your own weights (#83, #86, #94).
- CI and the release workflow check that the wheel contains every GUI script (#84).
- The unit tests pass while a CommandKev server is running on port 8081 (#87).

## [0.3.0] - 2026-12-13

From first install to training your own weights: a new GUI, sample data and one-click Colab (milestone v0.3.0).

### Added
- **GUI Before/After playground**: `kev gui` is rebuilt around Home, Playground (compression, Soft Nudge replay, Pre-Tool Guard), a connection guide and one Models list, with Data, Training and Jobs in a Lab section. The HTTP API is unchanged and old deep links keep working (#63).
- **Nine sample logs** in the Playground, grouped by language (pytest, tsc, jest, cargo, grep, ...) (#60).
- **`kev up --gui`**: run the GUI in the background and manage it with `kev status` / `kev logs` / `kev down` (#59).
- **`kev sample-traces`**, `examples/sample_traces.py` and two GUI buttons (download, try now): small, deterministic Python / TypeScript / Rust training samples (#68).
- **Google Colab quickstart notebook**: sample inference, training on sample data and inference with the trained weights, all inside Colab (#69, #78).
- **Training guides** (JA/EN) for Mac (MLX), NVIDIA GPU and Colab, reachable from the README, and a Colab guide in both languages (#62).
- Help text for every `kev` option (#56).

### Changed
- Post-tool compression now protects clear TypeScript, Rust, jest and vitest error lines, as it already did for Python. A log that contains them can keep more lines than before (#60).
- README opens with a four-step quickstart from install to agent integration (#61), and its links also work on the PyPI project page (#55).
- `certifi` is a core dependency (#58).
- CI and the release workflow check that the wheel contains the hook script and the GUI scripts (#54, #60).

### Fixed
- `kev up` / `kev status` / `kev down` work when `HTTP_PROXY` is set (#53).
- Preset downloads work with python.org Python on macOS, and certificate errors are explained instead of printing a traceback (#58).
- `kev gui --presets-dir` also finds presets pulled into the default cache (#52).

## [0.2.1] - 2026-12-12

Zero-friction onboarding (milestone v0.2.1, tracking #29).

### Added
- **`kev up` / `kev down` / `kev status` / `kev logs`**: run the server in the background with a state file and log under the state directory; `status` reports running / starting / stopped / stale / unmanaged, and `down` stops only a CommandKev `serve` process this tool started (#32, #41).
- **`kev doctor`**: offline-first environment check (inference backend MLX / CUDA / MPS / CPU, server extra, presets and Hugging Face cache, local server, Claude Code hook status) with `ok` / `warn` / `fail` and hints; `--online` is the only mode that reaches the network (#31, #41).
- **`kev init claude-code`**: one command to install, update or `--uninstall` the CommandKev hook in Claude Code settings (project or user scope, `--shared`, `--dry-run`, `--backup`, `--base-url`, experimental `--pre-guard`). The bundled hook uses only the standard library, stays Fail-Open, and records `hook_last_status.json` (#33, #39, #41).
- **GUI official presets**: list, one-click pull (SHA-256 verified) and serve official presets from the Models tab (#40, #41).
- **`kev serve` startup banner** in two stages on stderr (before loading the model and before listening) (#41).
- **Release workflow** for PyPI Trusted Publishing with version checks, wheel contents check and an out-of-repository smoke test; CI builds the wheel and checks its contents (#38).

### Changed
- Training config presets are bundled in the package; `kev gui` uses `--configs-dir`, then `./configs`, then the bundled presets (#30).
- A missing optional extra now prints the install command and exits with code 1 instead of a traceback (#30).
- The `torch` extra includes `transformers` (#36).
- README and the agent-integration, CommandInfer and GUI guides (JA/EN) are reorganized around three quickstart routes; the documented port is `8081`; `SECURITY.md` supports the latest release only (#34).

### Fixed
- `build_backbone` with `backend: auto` on MLX, and the legacy keys in `configs/serve_qwen3_0.6b.yaml` (#30).

## [0.2.0] - 2026-12-09

### Added
- **Post-Tool Stateful Guard v2 (zero retraining)**: reuses the `v0.1.2` `qwen3-0.6b` preset weights unchanged and adds two session sensors on top of `score_spans`.
  - `semantic_error_repeat`: detects repeated identical or near-identical tool failures across edits (`error_type` gate, `cos64 >= 0.90`, hybrid `0.4 * cos64 + 0.6 * normalized_jaccard >= 0.72`, `streak >= 3`, reset on `bash_ok`), reusing the already computed 64d span vectors at no extra inference cost.
  - `exploration_stagnation`: detects read-only exploration loops (`read_only_streak >= 14`, `cold_read_streak >= 6`, `no_edit_turn_cap == 26`) while no source file has been edited, ignoring scratch `repro*` and `/tmp/*` files.
- Optional `advisory` response field carrying a one-line soft nudge (`cooldown_turns = 4`, shadow-mode safe). Past turns are never rewritten and nothing is hard-blocked, so the APC prefix cache is preserved and existing clients are unaffected.

### Verified E2E Results (SWE-bench Verified 24 tasks, 4-parallel, `max_iterations=40`, 1800s cap, `oMLX 0.8.5` `Qwen4-35B-A3B-oQ4e-mtp`)
- Resolved: **11/24 (45.8%)**, identical to Kev OFF and `v0.1.2`
- Empty patches: **4 → 3** (-25.0%); batch wall-clock **-11.4%**; median / max tail latency **-18.4% / -21.4%**; total GPU request time **-13.6%**; peak inference RSS **-24.6%** (vs Kev OFF)
- Sidecar latency **p50 42.1 ms / p95 108.2 ms**, **0 / 1,139 fallbacks**, 0 errors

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
