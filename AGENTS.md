# CommandKev repository instructions

> **Audience.** The "Team" and "Issue-driven development" sections describe the
> maintainers' internal multi-agent workflow. External contributors do not need
> them: follow [`CONTRIBUTING.md`](CONTRIBUTING.md) instead.

All paths are relative to the repository root. The Python package lives in
`src/commandkev/`, the CLI entry point is `kev` (`commandkev.cli:main`), and
the project is managed with `uv`.

## Engineering rules

- **Fail-Open.** Any change to a `/v1/kev/*` serving path keeps strict
  Fail-Open behavior: a timeout (`timeout_ms`) or backend error falls back to
  `HeuristicBackend`, and a caller never sees a breaking change. A client or
  hook that cannot reach the server lets the agent continue.
- **Backward compatibility.** Request and response schemas of `/v1/kev/*`, CLI
  flags, `--json` / `--result-json` output and exit codes stay backward
  compatible unless the Issue explicitly authorizes a break.
- **Cross-backend parity.** Adapter or head math changes keep MLX and PyTorch
  outputs numerically consistent (`tests/parity/`, `atol=1e-4`). Such an Issue
  names the parity run in its acceptance criteria, because the verification
  gate does not run `tests/parity/`.
- **Presets.** Official preset weights are pulled from GitHub Releases and
  SHA-256 verified. Do not change a preset's URL or hash outside a release
  Issue, and never commit weights.
- **Clean-room and license hygiene.** Do not commit raw datasets or anything
  under `workspace/`, large binaries (`.safetensors`, `.npz`, `.jsonl`),
  proprietary logs, secrets, or local absolute paths (`tests/unit/test_oss_hygiene.py`
  checks for home-directory paths). All contributions are Apache-2.0.
- **Documentation pairs.** User documentation that exists in Japanese and
  English (`*.ja.md` / `*.en.md`) changes in both files in the same change.
- **Tests.** Add focused tests for behavior changes under `tests/unit/` or
  `tests/integration/`. Never weaken, skip or delete a test or a gate to make a
  change pass.

## Verification

The gate is `.commandmate/verify.yaml` and mirrors CI
(`.github/workflows/ci.yml`):

```bash
uv sync --locked --extra torch --extra train --extra server --extra dev
uv run --no-sync ruff check src tests scripts
uv run --no-sync ruff format --check src tests scripts
uv run --no-sync pytest -q tests/unit tests/integration
```

A dependency change commits the regenerated `uv.lock`. Change the gate only
with the user's confirmation.

## Issue-driven development

Issues are developed through the chain user → PM → development leader →
workers, with Antigravity as the read-only enabler, reviewer and judge. The
single source for roles, authority and flow is
[`docs/dev/team-harness.md`](docs/dev/team-harness.md); `CLAUDE.md` carries the
team table.

Rules for every session in the chain:

- Run `commandmate whoami` first and find your row in the team table.
- A worker implements exactly one Issue inside its worktree, follows its task
  contract (`.commandmate/tasks/issue-<n>.yaml`) and the
  `cmate-worker-development` skill, does not delegate, and never pushes,
  creates a pull request or merges.
- The development leader runs `cmate-orchestrate` with the
  `.commandmate/profile.json` profile on the PM's approved briefs, supervises
  workers and reports to the PM. It does not implement Issue code, does not ask
  the user, does not create pull requests and does not merge.
- "Done" means `commandmate wait <worktree> --instance <id> --verify` exited 0
  (or `commandmate verify` exited 0 on the same head).
- Nobody starts or stops CommandMate, edits Issues, pushes, creates or merges a
  pull request, publishes a release or sends to a paid provider without the
  authority in `docs/dev/team-harness.md` section 2.
- No session sends to, starts, or enables auto-yes for an `antigravity`
  instance. Antigravity is asked only by the PM through
  `scripts/agy-parallel.py` (harness section 4).
- If a brief conflicts with this file, stop and report the conflict instead of
  choosing.
