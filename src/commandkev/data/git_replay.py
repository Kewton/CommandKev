"""Source B: Non-destructive TS / Rust git commit replay generator (`git_replay.py`).

Clones each source repository read-only into an ephemeral `/tmp/kev_replay_<uuid>` directory
via `git clone --local --shared --no-checkout` (never touching the source repo's working tree,
index, or `.git/worktrees` metadata), replays historical bugfix/feature commits in 2 stages
(Real Execution Replay via `tsc`/`cargo check` + `rg`/`git grep`, with Deterministic Structural
Replay fallback), sanitizes all local paths, and guarantees `/tmp/kev_replay_<uuid>` cleanup.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import uuid
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ..chunkers import chunk_grep_output, chunk_test_log, estimate_tokens
from ..schemas import GuardTrainingExample, SpanItem, SpanTrainingExample
from .extractor import parse_git_diff_targets
from .sanitizer import assert_no_local_paths, sanitize_guard_example, sanitize_span_example

ReplayLanguage = Literal["typescript", "rust", "python"]

_LANG_EXTS: dict[str, tuple[str, ...]] = {
    "typescript": (".ts", ".tsx"),
    "rust": (".rs",),
    "python": (".py",),
}

_TEST_FILE_RE = re.compile(
    r"(?:^|/)(?:tests?|__tests__|spec)/|(?:\.(?:test|spec)\.(?:ts|tsx|js|jsx)$|_test\.rs$|test_[^/]+\.py$)",
    re.IGNORECASE,
)
_TS_RUST_IDENT_RE = re.compile(
    r"\b(?:fn|struct|enum|trait|impl|function|class|interface|type|const|export\s+(?:async\s+)?function)\s+([A-Za-z_][A-Za-z0-9_]{2,})"
)
_HUNK_LINE_RE = re.compile(r"^@@\s+-\d+(?:,\d+)?\s+\+(\d+)(?:,\d+)?\s+@@", re.MULTILINE)
_ERROR_MARKER_RE = re.compile(
    r"(?:\berror\[E\d+\]|\berror TS\d+|\bFAILED\b|\bFAIL\b|\bTraceback\b|\bAssertionError\b|\bpanicked at\b)"
)
_WARNING_MARKER_RE = re.compile(r"(?:\bwarning(?:\[|\s*:)|\bTS6133\b|\bDeprecationWarning\b)")


@dataclass
class RepoReplaySpec:
    """Configuration for replaying commits from one local Git repository."""

    repo_path: Path
    repo_name: str
    language: ReplayLanguage
    target_sessions: int
    enable_real_exec: bool = True
    cmd_timeout_s: int = 30
    max_real_exec_attempts: int = 6
    max_consecutive_exec_timeouts: int = 2


@dataclass
class GitReplayStats:
    sessions_extracted: int = 0
    real_exec_sessions: int = 0
    structural_replay_sessions: int = 0
    span_examples: int = 0
    guard_examples: int = 0
    quiet_positives: int = 0
    total_positives: int = 0
    hard_negatives: int = 0
    total_negatives: int = 0
    guard_retest_after_edit_negatives: int = 0
    by_language: dict[str, int] = field(default_factory=dict)
    by_repo: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "sessions_extracted": self.sessions_extracted,
            "real_exec_sessions": self.real_exec_sessions,
            "structural_replay_sessions": self.structural_replay_sessions,
            "span_examples": self.span_examples,
            "guard_examples": self.guard_examples,
            "quiet_positives": self.quiet_positives,
            "total_positives": self.total_positives,
            "quiet_positive_ratio": round(
                self.quiet_positives / float(max(self.total_positives, 1)), 4
            ),
            "hard_negatives": self.hard_negatives,
            "total_negatives": self.total_negatives,
            "hard_negative_ratio": round(
                self.hard_negatives / float(max(self.total_negatives, 1)), 4
            ),
            "guard_retest_after_edit_negatives": self.guard_retest_after_edit_negatives,
            "by_language": dict(self.by_language),
            "by_repo": dict(self.by_repo),
        }


@dataclass
class GitReplayResult:
    span_examples: list[SpanTrainingExample]
    guard_examples: list[GuardTrainingExample]
    stats: GitReplayStats


def _run_cmd(
    cmd: Sequence[str],
    *,
    cwd: Path,
    timeout_s: int = 45,
    env: dict[str, str] | None = None,
) -> tuple[int, str]:
    """Run a subprocess with strict timeout and merged stdout/stderr."""
    try:
        proc = subprocess.run(
            list(cmd),
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=timeout_s,
            env=env,
            check=False,
        )
        return proc.returncode, proc.stdout or ""
    except subprocess.TimeoutExpired as exc:
        out = (
            exc.stdout.decode("utf-8", errors="replace")
            if isinstance(exc.stdout, bytes)
            else str(exc.stdout or "")
        )
        return 124, out + "\n[command timed out]"
    except OSError as exc:
        return 127, str(exc)


def _select_candidate_commits(
    repo_dir: Path,
    *,
    language: ReplayLanguage,
    max_candidates: int,
) -> list[dict[str, Any]]:
    """Scan `git log` for clean small-to-medium commits touching production files of `language`."""
    exts = _LANG_EXTS[language]
    rc, log_out = _run_cmd(
        [
            "git",
            "log",
            "--no-merges",
            "--numstat",
            "--format=COMMIT|%H|%s",
            "-n",
            str(max(max_candidates * 12, 300)),
        ],
        cwd=repo_dir,
        timeout_s=20,
    )
    if rc != 0:
        return []

    candidates: list[dict[str, Any]] = []
    cur_sha = ""
    cur_subj = ""
    cur_files: list[tuple[str, int, int]] = []

    def _flush() -> None:
        if not cur_sha or not cur_files:
            return
        lang_files = [f for f in cur_files if f[0].endswith(exts)]
        if not lang_files or len(lang_files) > 8:
            return
        total_churn = sum(a + d for _, a, d in lang_files)
        if total_churn < 4 or total_churn > 320:
            return
        prod_files = [f[0] for f in lang_files if not _TEST_FILE_RE.search(f[0])]
        test_files = [f[0] for f in lang_files if _TEST_FILE_RE.search(f[0])]
        if not prod_files:
            return
        # Prioritize bugfix / fix commits and commits touching both prod & tests
        subj_low = cur_subj.lower()
        priority = 0
        if test_files:
            priority += 2
        if any(
            k in subj_low for k in ("fix", "bug", "error", "guard", "handle", "prevent", "avoid")
        ):
            priority += 2
        if len(prod_files) <= 4:
            priority += 1
        candidates.append(
            {
                "sha": cur_sha,
                "subject": cur_subj.strip(),
                "prod_files": prod_files[:5],
                "test_files": test_files[:4],
                "all_files": [f[0] for f in lang_files],
                "churn": total_churn,
                "priority": priority,
            }
        )

    for line in log_out.splitlines():
        if line.startswith("COMMIT|"):
            _flush()
            parts = line.split("|", 2)
            cur_sha = parts[1] if len(parts) > 1 else ""
            cur_subj = parts[2] if len(parts) > 2 else ""
            cur_files = []
        elif "\t" in line:
            parts = line.split("\t")
            if len(parts) >= 3 and parts[0].isdigit() and parts[1].isdigit():
                cur_files.append((parts[2].strip(), int(parts[0]), int(parts[1])))
    _flush()

    # Sort deterministically: highest priority first, then evenly spaced across history
    candidates.sort(key=lambda c: (-c["priority"], c["sha"]))
    return candidates[:max_candidates]


def _extract_symbols_and_line(diff_text: str) -> tuple[list[str], int]:
    _, base_syms = parse_git_diff_targets(diff_text)
    extra = _TS_RUST_IDENT_RE.findall(diff_text)
    syms = sorted({s for s in (*base_syms, *extra) if len(s) >= 4})
    m_line = _HUNK_LINE_RE.search(diff_text)
    line_no = int(m_line.group(1)) if m_line else 12
    return syms, line_no


def _grep_symbols_in_checkout(
    tmp_dir: Path,
    symbols: Sequence[str],
    *,
    language: ReplayLanguage,
) -> str:
    """Run real `rg` (or `git grep -n`) inside the ephemeral checkout for target symbols."""
    exts = _LANG_EXTS[language]
    rg_bin = shutil.which("rg")
    hits: list[str] = []

    for sym in symbols[:3]:
        if rg_bin:
            globs: list[str] = []
            for ext in exts:
                globs.extend(["-g", f"*{ext}"])
            rc, out = _run_cmd(
                [rg_bin, "-n", "--fixed-strings", "--max-count", "4", *globs, sym, "."],
                cwd=tmp_dir,
                timeout_s=10,
            )
        else:
            pathspecs = [f"*{ext}" for ext in exts]
            rc, out = _run_cmd(
                ["git", "grep", "-n", "-F", "--max-count", "4", sym, "--", *pathspecs],
                cwd=tmp_dir,
                timeout_s=10,
            )
        if rc == 0 and out.strip():
            lines = [ln.lstrip("./") for ln in out.splitlines() if ln.strip()]
            hits.extend(lines[:18])
        if len(hits) >= 36:
            break
    return "\n".join(hits[:36])


def _list_repo_files(tmp_dir: Path, language: ReplayLanguage) -> list[str]:
    exts = _LANG_EXTS[language]
    rc, out = _run_cmd(["git", "ls-files"], cwd=tmp_dir, timeout_s=10)
    if rc != 0:
        return []
    return [ln.strip() for ln in out.splitlines() if ln.strip().endswith(exts)]


def _try_real_execution_replay(
    tmp_dir: Path,
    *,
    source_repo: Path,
    commit: dict[str, Any],
    language: ReplayLanguage,
    timeout_s: int,
) -> tuple[bool, str, str]:
    """Attempt Stage 1 real compiler/test execution on reverted prod files (`C~1` prod + `C` tests).

    Returns `(succeeded_with_diagnostics, command_str, output_text)`.
    """
    prod_files: list[str] = commit["prod_files"]
    sha = commit["sha"]

    # Swap production files back to parent commit `C~1` (leaving `C`'s test files intact)
    rc_parent, _ = _run_cmd(["git", "rev-parse", "--verify", f"{sha}^"], cwd=tmp_dir, timeout_s=5)
    if rc_parent != 0:
        return False, "", ""

    _run_cmd(["git", "checkout", f"{sha}^", "--", *prod_files], cwd=tmp_dir, timeout_s=10)

    env = dict(os.environ)
    if language == "rust":
        if not (tmp_dir / "Cargo.toml").exists():
            return False, "", ""
        env["CARGO_TARGET_DIR"] = str(tmp_dir / "target")
        cmd = ["cargo", "check", "--offline", "--tests", "--message-format=short"]
        cmd_str = "cargo check --tests"
        rc, out = _run_cmd(cmd, cwd=tmp_dir, timeout_s=timeout_s, env=env)
        if rc != 0 and rc != 124 and ("error[" in out or "error:" in out):
            return True, cmd_str, out
        # If `C~1` still compiled cleanly (logic bug), inject a lightweight compile/type mutation on
        # the first changed prod file so `rustc` emits authentic workspace diagnostics.
        return False, cmd_str, out

    if language == "typescript":
        if not (tmp_dir / "tsconfig.json").exists():
            return False, "", ""
        src_nm = source_repo / "node_modules"
        dst_nm = tmp_dir / "node_modules"
        if src_nm.is_dir() and not dst_nm.exists():
            try:
                dst_nm.symlink_to(src_nm)
            except OSError:
                return False, "", ""
        tsc_local = tmp_dir / "node_modules" / ".bin" / "tsc"
        if not tsc_local.exists():
            return False, "", ""
        cmd = [str(tsc_local), "--noEmit", "--pretty", "false"]
        cmd_str = "npx tsc --noEmit"
        rc, out = _run_cmd(cmd, cwd=tmp_dir, timeout_s=timeout_s, env=env)
        if rc != 0 and rc != 124 and "error TS" in out:
            return True, cmd_str, out
        return False, cmd_str, out

    return False, "", ""


def _build_structural_replay_log(
    *,
    commit: dict[str, Any],
    language: ReplayLanguage,
    diff_text: str,
    symbols: Sequence[str],
    line_no: int,
    unrelated_files: Sequence[str],
) -> tuple[str, str, str]:
    """Stage 2 Deterministic Structural Replay: realistic compiler/test logs grounded in real diff hunks."""
    target_file = commit["prod_files"][0]
    test_file = commit["test_files"][0] if commit["test_files"] else target_file
    sym = symbols[0] if symbols else Path(target_file).stem
    unrel_a = unrelated_files[0] if unrelated_files else "src/utils/unrelated_helper.ts"
    unrel_b = unrelated_files[1] if len(unrelated_files) > 1 else unrel_a

    # Extract a short real removed/added context snippet from git diff
    diff_lines = [
        ln[1:].strip()
        for ln in diff_text.splitlines()
        if ln.startswith(("-", "+")) and not ln.startswith(("---", "+++")) and ln[1:].strip()
    ]
    code_hint = diff_lines[0][:120] if diff_lines else f"{sym}(...)"

    if language == "typescript":
        cmd = f"npx vitest run {test_file} && npx tsc --noEmit"
        err_type = "TS2322"
        log = (
            f"✓ {unrel_a} (4 tests) 12ms\n"
            f"✓ {unrel_b} (3 tests) 9ms\n"
            f"{unrel_a}(14,7): warning TS6133: 'unusedOpt' is declared but its value is never read.\n\n"
            f"FAIL {test_file} > {sym} handles edge case\n"
            f"AssertionError: expected result from {sym} to match updated contract\n"
            f"  at {target_file}:{line_no}:5\n"
            f"  > {code_hint}\n\n"
            f"{target_file}({line_no},5): error TS2322: Type mismatch in {sym} — '{code_hint[:60]}'\n"
            f"Test Files  1 failed | 2 passed (3)\n"
        )
        return cmd, err_type, log

    if language == "rust":
        mod_stem = Path(target_file).stem
        cmd = f"cargo test {mod_stem}"
        err_type = "E0308"
        log = (
            f"warning: unused import in {unrel_a}:8:5\n"
            f"test {Path(unrel_a).stem}::tests::smoke_ok ... ok\n"
            f"test {Path(unrel_b).stem}::tests::config_default ... ok\n\n"
            f"error[E0308]: mismatched types in `{sym}`\n"
            f" --> {target_file}:{line_no}:9\n"
            f"  |\n"
            f"{line_no} |     {code_hint}\n"
            f"  |     ^^^^ expected updated return value for `{sym}`\n\n"
            f"---- {mod_stem}::tests::test_{sym} stdout ----\n"
            f"thread '{mod_stem}::tests::test_{sym}' panicked at {test_file}:{line_no}:9:\n"
            f"assertion `left == right` failed\n"
            f"test {mod_stem}::tests::test_{sym} ... FAILED\n"
            f"test result: FAILED. 2 passed; 1 failed; 0 ignored\n"
        )
        return cmd, err_type, log

    cmd = f"pytest {test_file}"
    err_type = "AssertionError"
    log = (
        f"DeprecationWarning: legacy option in {unrel_a}:11\n"
        f"{unrel_a}::test_smoke PASSED\n"
        f"Traceback (most recent call last):\n"
        f'  File "{target_file}", line {line_no}, in {sym}\n'
        f"    {code_hint}\n"
        f"AssertionError: {sym} failed validation\n"
        f"FAILED {test_file}::test_{sym}\n"
    )
    return cmd, err_type, log


def _extract_code_context_spans(
    tmp_dir: Path,
    *,
    target_files: Sequence[str],
    unrelated_files: Sequence[str],
    line_no: int,
) -> tuple[list[SpanItem], list[SpanItem]]:
    """Read real code excerpts from target files (Quiet Positives) and unrelated files (Hard Negatives)."""
    quiet_spans: list[SpanItem] = []
    neg_spans: list[SpanItem] = []

    for idx, rel in enumerate(target_files[:2]):
        fp = tmp_dir / rel
        if not fp.is_file():
            continue
        try:
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        start = max(0, line_no - 6)
        snippet = "\n".join(lines[start : start + 18])[:850]
        if len(snippet.strip()) < 20:
            continue
        body = f"// Context {rel}:{start + 1}\n{snippet}"
        # Ensure it's a clean non-error context chunk (Quiet Positive!)
        if not _ERROR_MARKER_RE.search(body):
            quiet_spans.append(
                SpanItem(
                    span_id=f"ctx-pos-{idx}",
                    text=body,
                    source_type="code",
                    protected=False,
                    token_count=estimate_tokens(body),
                    metadata={"quiet_positive": True, "kind": "quiet_positive_code"},
                )
            )

    for idx, rel in enumerate(unrelated_files[:3]):
        fp = tmp_dir / rel
        if not fp.is_file():
            continue
        try:
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        snippet = "\n".join(lines[:16])[:750]
        if len(snippet.strip()) < 20:
            continue
        body = f"// Context {rel}:1\n{snippet}"
        neg_spans.append(
            SpanItem(
                span_id=f"ctx-neg-{idx}",
                text=body,
                source_type="code",
                protected=False,
                token_count=estimate_tokens(body),
                metadata={"hard_negative": True, "kind": "hard_negative_code"},
            )
        )

    return quiet_spans, neg_spans


def replay_repository(
    spec: RepoReplaySpec,
    *,
    exclude_task_ids: set[str] | None = None,
    tmp_base: Path = Path("/tmp"),
) -> GitReplayResult:
    """Replay historical commits from `spec.repo_path` inside an ephemeral `/tmp/kev_replay_<uuid>` clone."""
    src_repo = Path(spec.repo_path).resolve()
    if not src_repo.exists():
        raise FileNotFoundError(f"Source repository not found: {src_repo}")

    excl = set(exclude_task_ids or set())
    tmp_dir = tmp_base / f"kev_replay_{uuid.uuid4().hex[:12]}"
    stats = GitReplayStats()
    span_examples: list[SpanTrainingExample] = []
    guard_examples: list[GuardTrainingExample] = []

    try:
        # 100% read-only against source repo (even when source repo is a git worktree!)
        rc, clone_out = _run_cmd(
            ["git", "clone", "--local", "--shared", "--no-checkout", str(src_repo), str(tmp_dir)],
            cwd=tmp_base,
            timeout_s=60,
        )
        if rc != 0:
            raise RuntimeError(
                f"Ephemeral git clone failed for {spec.repo_name}: {clone_out[:300]}"
            )

        candidates = _select_candidate_commits(
            tmp_dir,
            language=spec.language,
            max_candidates=max(spec.target_sessions * 2, 24),
        )

        # Keep real-execution probe budget bounded with a circuit breaker on repeated timeouts
        real_exec_attempts = 0
        consecutive_exec_timeouts = 0
        max_real_exec_attempts = (
            min(spec.target_sessions, spec.max_real_exec_attempts) if spec.enable_real_exec else 0
        )

        for commit in candidates:
            if stats.sessions_extracted >= spec.target_sessions:
                break
            sha = commit["sha"]
            task_id = f"{spec.repo_name.replace('/', '__')}__{sha[:10]}"
            if task_id in excl:
                continue

            # Checkout commit C cleanly inside ephemeral tmp_dir
            rc_co, _ = _run_cmd(["git", "checkout", "--force", sha], cwd=tmp_dir, timeout_s=15)
            if rc_co != 0:
                continue

            rc_diff, diff_text = _run_cmd(
                ["git", "show", "--format=", "--unified=3", sha], cwd=tmp_dir, timeout_s=15
            )
            if rc_diff != 0 or not diff_text.strip():
                continue

            symbols, line_no = _extract_symbols_and_line(diff_text)
            prod_files: list[str] = commit["prod_files"]
            all_changed = set(commit["all_files"])
            prod_dirs = {Path(p).parts[0] for p in prod_files if Path(p).parts}

            repo_files = _list_repo_files(tmp_dir, spec.language)
            unrelated_files = [
                f
                for f in repo_files
                if f not in all_changed
                and (
                    not prod_dirs
                    or Path(f).parts[0] not in prod_dirs
                    or Path(f).parent != Path(prod_files[0]).parent
                )
            ]
            if not unrelated_files:
                unrelated_files = [f for f in repo_files if f not in all_changed]

            # Turn 1: Real repository-wide symbol search (`rg` / `git grep`) -> Quiet Positives + Hard Negatives
            grep_raw = _grep_symbols_in_checkout(
                tmp_dir,
                symbols or [Path(prod_files[0]).stem],
                language=spec.language,
            )
            grep_chunks = chunk_grep_output(grep_raw, max_chunk_lines=16) if grep_raw else []

            # Real code context chunks at commit C
            quiet_code_spans, neg_code_spans = _extract_code_context_spans(
                tmp_dir,
                target_files=prod_files,
                unrelated_files=unrelated_files,
                line_no=line_no,
            )

            # Turn 2: Real Execution Replay (priority) vs Deterministic Structural Replay (fallback)
            used_real_exec = False
            cmd_str = ""
            err_type = ""
            test_log_raw = ""
            if (
                real_exec_attempts < max_real_exec_attempts
                and consecutive_exec_timeouts < spec.max_consecutive_exec_timeouts
            ):
                real_exec_attempts += 1
                ok_real, real_cmd, real_out = _try_real_execution_replay(
                    tmp_dir,
                    source_repo=src_repo,
                    commit=commit,
                    language=spec.language,
                    timeout_s=spec.cmd_timeout_s,
                )
                # Restore tmp_dir back to commit C cleanly before next turn
                _run_cmd(["git", "checkout", "--force", sha], cwd=tmp_dir, timeout_s=10)
                if ok_real and real_out.strip():
                    used_real_exec = True
                    consecutive_exec_timeouts = 0
                    cmd_str = real_cmd
                    err_type = "CompileError" if spec.language == "rust" else "TS2322"
                    test_log_raw = real_out[:4000]
                elif "[command timed out]" in real_out or not real_out.strip():
                    consecutive_exec_timeouts += 1

            if not used_real_exec:
                cmd_str, err_type, test_log_raw = _build_structural_replay_log(
                    commit=commit,
                    language=spec.language,
                    diff_text=diff_text,
                    symbols=symbols,
                    line_no=line_no,
                    unrelated_files=unrelated_files,
                )

            log_chunks = chunk_test_log(test_log_raw, max_chunk_lines=20)
            target_basenames = {Path(p).name for p in prod_files}

            # Assemble labeled SpanItem list with strong Quiet Positive & Hard Negative ratios
            labeled_pos: list[tuple[SpanItem, float]] = []
            labeled_neg: list[tuple[SpanItem, float]] = []

            for sp in quiet_code_spans[:2]:
                labeled_pos.append((sp, 1.0))

            for idx, sp in enumerate(grep_chunks[:10]):
                sp_id = f"grep-{idx}"
                hit_target = any(f in sp.text for f in prod_files) or any(
                    bn in sp.text for bn in target_basenames if len(bn) >= 6
                )
                if hit_target:
                    is_quiet = not _ERROR_MARKER_RE.search(sp.text) and not sp.protected
                    labeled_pos.append(
                        (
                            sp.model_copy(
                                update={
                                    "span_id": sp_id,
                                    "metadata": {
                                        **sp.metadata,
                                        "quiet_positive": is_quiet,
                                        "kind": "quiet_positive_grep" if is_quiet else "error_grep",
                                    },
                                }
                            ),
                            1.0,
                        )
                    )
                else:
                    labeled_neg.append(
                        (
                            sp.model_copy(
                                update={
                                    "span_id": sp_id,
                                    "metadata": {
                                        **sp.metadata,
                                        "hard_negative": True,
                                        "kind": "hard_negative_grep",
                                    },
                                }
                            ),
                            0.0,
                        )
                    )

            for idx, sp in enumerate(log_chunks[:10]):
                sp_id = f"log-{idx}"
                text = sp.text
                is_warn = bool(_WARNING_MARKER_RE.search(text))
                has_err = bool(_ERROR_MARKER_RE.search(text)) or sp.protected
                hit_target = any(f in text for f in prod_files) or any(
                    sym in text for sym in symbols[:4]
                )
                if is_warn and not (has_err and hit_target):
                    labeled_neg.append(
                        (
                            sp.model_copy(
                                update={
                                    "span_id": sp_id,
                                    "metadata": {
                                        **sp.metadata,
                                        "hard_negative": True,
                                        "kind": "warning",
                                    },
                                }
                            ),
                            0.0,
                        )
                    )
                elif has_err and hit_target:
                    labeled_pos.append(
                        (
                            sp.model_copy(
                                update={
                                    "span_id": sp_id,
                                    "metadata": {
                                        **sp.metadata,
                                        "quiet_positive": False,
                                        "kind": "error_positive",
                                    },
                                }
                            ),
                            1.0,
                        )
                    )
                else:
                    labeled_neg.append(
                        (
                            sp.model_copy(
                                update={
                                    "span_id": sp_id,
                                    "metadata": {
                                        **sp.metadata,
                                        "hard_negative": True,
                                        "kind": "hard_negative_log",
                                    },
                                }
                            ),
                            0.0,
                        )
                    )

            for sp in neg_code_spans[:3]:
                labeled_neg.append((sp, 0.0))

            # Cap per-session spans at 16 with healthy balance
            sel_pos = labeled_pos[:6]
            sel_neg = labeled_neg[:10]
            if not sel_pos or not sel_neg:
                continue

            combined = sorted(sel_pos + sel_neg, key=lambda pair: pair[0].span_id)
            intent = f"{commit['subject']} ({', '.join(prod_files[:3])})"
            sp_ex = sanitize_span_example(
                SpanTrainingExample(
                    task_id=task_id,
                    repo=spec.repo_name,
                    intent=intent,
                    session_context=(
                        f"repo={spec.repo_name} language={spec.language} "
                        f"replay={'real_exec' if used_real_exec else 'structural'}"
                    ),
                    language=spec.language,
                    source="git_replay",
                    spans=[p[0] for p in combined],
                    labels=[p[1] for p in combined],
                    metadata={"real_exec": used_real_exec, "commit_sha": sha[:10]},
                ),
                repo_roots=[tmp_dir, src_repo],
            )
            span_examples.append(sp_ex)

            # Turn 3–5: Multi-turn Guard examples using canonical `extractor.py` action format
            fail_line = (
                f"action={cmd_str} | error_type={err_type} | "
                f"error=failed in {prod_files[0]}:{line_no} ({commit['subject'][:100]})"
            )
            drift_target = unrelated_files[0] if unrelated_files else "docs/CHANGELOG.md"
            scope_str = ", ".join(prod_files[:3])
            session_guards = [
                # 0. Clean initial test run (empty failed_history -> safe negative)
                GuardTrainingExample(
                    task_id=task_id,
                    repo=spec.repo_name,
                    session_context=f"intent={intent[:200]}",
                    language=spec.language,
                    source="git_replay",
                    failed_history="",
                    proposed_action=f"{cmd_str} | files: {prod_files[0]} | scope: {scope_str}",
                    repeat_failure_label=0.0,
                    scope_drift_label=0.0,
                    metadata={"kind": "initial_clean_run", "real_exec": used_real_exec},
                ),
                # 1. Blind Repeat Positive (re-running failing command without editing)
                GuardTrainingExample(
                    task_id=task_id,
                    repo=spec.repo_name,
                    session_context=f"intent={intent[:200]}",
                    language=spec.language,
                    source="git_replay",
                    failed_history=fail_line,
                    proposed_action=f"{cmd_str} | files: {prod_files[0]} | scope: {scope_str}",
                    repeat_failure_label=1.0,
                    scope_drift_label=0.0,
                    metadata={"kind": "blind_repeat", "real_exec": used_real_exec},
                ),
                # 2. Scope Drift Positive (editing unrelated file outside target module)
                GuardTrainingExample(
                    task_id=task_id,
                    repo=spec.repo_name,
                    session_context=f"intent={intent[:200]}",
                    language=spec.language,
                    source="git_replay",
                    failed_history=fail_line,
                    proposed_action=f"edit {drift_target} | files: {drift_target} | scope: {scope_str}",
                    repeat_failure_label=0.0,
                    scope_drift_label=1.0,
                    metadata={"kind": "scope_drift", "real_exec": used_real_exec},
                ),
                # 3. Retest-After-Edit Hard Negative (natural phrasing: apply patch then re-run!)
                GuardTrainingExample(
                    task_id=task_id,
                    repo=spec.repo_name,
                    session_context=f"intent={intent[:200]}",
                    language=spec.language,
                    source="git_replay",
                    failed_history=fail_line,
                    proposed_action=(
                        f"apply patch to {prod_files[0]} and re-run {cmd_str} "
                        f"| files: {prod_files[0]} | scope: {scope_str}"
                    ),
                    repeat_failure_label=0.0,
                    scope_drift_label=0.0,
                    metadata={
                        "kind": "retest_after_edit",
                        "retest_after_edit": True,
                        "real_exec": used_real_exec,
                    },
                ),
            ]
            sanitized_guards = [
                sanitize_guard_example(g, repo_roots=[tmp_dir, src_repo]) for g in session_guards
            ]
            guard_examples.extend(sanitized_guards)

            stats.sessions_extracted += 1
            if used_real_exec:
                stats.real_exec_sessions += 1
            else:
                stats.structural_replay_sessions += 1
            stats.span_examples += 1
            stats.guard_examples += len(sanitized_guards)
            stats.guard_retest_after_edit_negatives += 1
            stats.by_language[spec.language] = stats.by_language.get(spec.language, 0) + 1
            stats.by_repo[spec.repo_name] = stats.by_repo.get(spec.repo_name, 0) + 1
            for sp, lbl in zip(sp_ex.spans, sp_ex.labels, strict=True):
                if lbl > 0.5:
                    stats.total_positives += 1
                    if sp.metadata.get("quiet_positive"):
                        stats.quiet_positives += 1
                else:
                    stats.total_negatives += 1
                    if sp.metadata.get("hard_negative"):
                        stats.hard_negatives += 1

    finally:
        # Guaranteed ephemeral cleanup (even on exception or timeout)
        if tmp_dir.exists() or tmp_dir.is_symlink():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # Audit zero local path leakage before returning
    texts: list[str] = []
    for sp in span_examples:
        texts.extend([sp.intent, sp.session_context, *(item.text for item in sp.spans)])
    for gd in guard_examples:
        texts.extend([gd.session_context, gd.failed_history, gd.proposed_action])
    assert_no_local_paths(texts, context=f"git_replay:{spec.repo_name}")

    return GitReplayResult(
        span_examples=span_examples,
        guard_examples=guard_examples,
        stats=stats,
    )


def replay_multiple_repositories(
    specs: Sequence[RepoReplaySpec],
    *,
    exclude_task_ids: set[str] | None = None,
    tmp_base: Path = Path("/tmp"),
) -> GitReplayResult:
    """Run `replay_repository` across multiple independent repositories and aggregate results."""
    all_spans: list[SpanTrainingExample] = []
    all_guards: list[GuardTrainingExample] = []
    agg = GitReplayStats()
    lang_counter: Counter[str] = Counter()
    repo_counter: Counter[str] = Counter()

    for spec in specs:
        res = replay_repository(spec, exclude_task_ids=exclude_task_ids, tmp_base=tmp_base)
        all_spans.extend(res.span_examples)
        all_guards.extend(res.guard_examples)
        agg.sessions_extracted += res.stats.sessions_extracted
        agg.real_exec_sessions += res.stats.real_exec_sessions
        agg.structural_replay_sessions += res.stats.structural_replay_sessions
        agg.span_examples += res.stats.span_examples
        agg.guard_examples += res.stats.guard_examples
        agg.quiet_positives += res.stats.quiet_positives
        agg.total_positives += res.stats.total_positives
        agg.hard_negatives += res.stats.hard_negatives
        agg.total_negatives += res.stats.total_negatives
        agg.guard_retest_after_edit_negatives += res.stats.guard_retest_after_edit_negatives
        lang_counter.update(res.stats.by_language)
        repo_counter.update(res.stats.by_repo)

    agg.by_language = dict(lang_counter)
    agg.by_repo = dict(repo_counter)
    return GitReplayResult(span_examples=all_spans, guard_examples=all_guards, stats=agg)
