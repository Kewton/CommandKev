#!/usr/bin/env python3
"""Minimal, LLM-free agent loop showing where to call CommandKev.

A scripted "agent" replays tool calls (no real LLM, no real tools) and integrates CommandKev
at the recommended points of each step:

    before a tool runs        -> kev.guard(...)              (optional / Experimental, --pre-guard)
    after a tool runs         -> kev.score_spans(...)        (compress output + Post-Tool Guard v2)
                                 kev.record_event("edit")    (edits only: no output to compress)
    observation for the LLM   -> append_nudge(selected_text(res), res.advisory)
    task finished             -> kev.end_session()

Scenarios:
    repeat      the same ZeroDivisionError keeps failing after edits -> semantic_error_repeat
    stagnation  many read-only tool calls without any edit           -> exploration_stagnation
    drift       (with --pre-guard) an edit outside the allowed scope -> /guard result

Usage:
    kev serve --preset qwen3-0.6b --mode active          # or: kev serve (heuristic backend)
    python examples/agent_loop.py --scenario all [--pre-guard] [--json]

Soft Nudges are returned only in ``active`` mode; in ``shadow`` mode the server only logs
them. If the server is not running, every call fails open and the loop still completes.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from dataclasses import dataclass, field
from typing import Any

from commandkev.client import KevClient, append_nudge, selected_text

TASK = "Fix ZeroDivisionError in src/calc.py divide_values"
ALLOWED_SCOPE = ["src/calc.py", "tests/test_calc.py"]

FAILING_PYTEST = "\n".join(
    [
        "============================= test session starts ==============================",
        "collected 3 items",
        "",
        "tests/test_calc.py::test_add PASSED                                        [ 33%]",
        "tests/test_calc.py::test_divide FAILED                                     [ 66%]",
        "tests/test_util.py::test_fmt PASSED                                        [100%]",
        "",
        "=================================== FAILURES ===================================",
        "________________________________ test_divide _________________________________",
        "Traceback (most recent call last):",
        '  File "src/calc.py", line 12, in divide_values',
        "    return a / b",
        "ZeroDivisionError: division by zero",
        "=========================== short test summary info ============================",
        "FAILED tests/test_calc.py::test_divide - ZeroDivisionError: division by zero",
    ]
)
PASSING_PYTEST = (
    "collected 3 items\n\ntests/test_calc.py ..                [ 66%]\n3 passed in 0.02s"
)


@dataclass
class ToolCall:
    tool: str  # "bash" | "read" | "grep" | "edit"
    command: str
    output: str = ""
    is_error: bool = False
    target_files: list[str] = field(default_factory=list)
    source_type: str = "generic"


def scenario_repeat() -> list[ToolCall]:
    edit = ToolCall("edit", "edit src/calc.py (add a type check)", target_files=["src/calc.py"])
    failing = ToolCall(
        "bash", "pytest tests/test_calc.py", FAILING_PYTEST, is_error=True, source_type="test_log"
    )
    return [
        ToolCall("read", "cat src/calc.py", "def divide_values(a, b):\n    return a / b\n"),
        failing,
        edit,
        failing,
        edit,
        failing,  # 3rd identical failure -> semantic_error_repeat advisory (active mode)
        ToolCall("edit", "edit src/calc.py (guard b == 0)", target_files=["src/calc.py"]),
        ToolCall("bash", "pytest tests/test_calc.py", PASSING_PYTEST, source_type="test_log"),
    ]


def scenario_stagnation() -> list[ToolCall]:
    calls = []
    for i in range(16):
        if i % 2:
            calls.append(
                ToolCall("grep", f"grep -rn divide src/ (#{i})", "src/calc.py:11:def divide_values")
            )
        else:
            calls.append(ToolCall("read", f"cat src/module_{i}.py", f"# module {i}\nx = {i}\n"))
    return calls  # 14th consecutive read-only turn -> exploration_stagnation advisory


def scenario_drift() -> list[ToolCall]:
    return [
        ToolCall("edit", "edit README.md (rewrite the intro)", target_files=["README.md"]),
        ToolCall("edit", "edit src/calc.py (guard b == 0)", target_files=["src/calc.py"]),
    ]


SCENARIOS = {"repeat": scenario_repeat, "stagnation": scenario_stagnation, "drift": scenario_drift}


def run_scenario(
    kev: KevClient,
    name: str,
    *,
    pre_guard: bool = False,
    token_budget: int = 60,
    log: Any = print,
) -> dict[str, Any]:
    """Replay one scenario; return a summary (nudges, guard decisions, compression)."""
    session_id = f"{name}-{uuid.uuid4().hex[:8]}"
    kev.session_id = session_id
    summary: dict[str, Any] = {
        "scenario": name,
        "session_id": session_id,
        "steps": 0,
        "nudges": [],
        "guard_blocks": [],
        "fallback_used": False,
        "tokens_in": 0,
        "tokens_out": 0,
    }
    log(f"\n=== scenario: {name} (session {session_id}) ===")
    for step, call in enumerate(SCENARIOS[name](), start=1):
        summary["steps"] = step
        log(f"[{step:02d}] {call.tool:5s} {call.command}")

        # 1) Optional pre-tool check (Experimental). In shadow mode it never blocks.
        if pre_guard:
            g = kev.guard(
                proposed_action=call.command,
                target_files=call.target_files,
                allowed_scope=ALLOWED_SCOPE,
            )
            summary["fallback_used"] |= g.fallback_used
            log(
                f"     guard: {'BLOCK ' + ','.join(g.reasons) if g.blocked else 'allow'} "
                f"(repeat={g.signal.repeat_failure_prob:.2f} drift={g.signal.scope_drift_prob:.2f})"
            )
            if g.blocked:
                summary["guard_blocks"].append({"step": step, "reasons": g.reasons})
                # A real agent would skip the tool and ask the LLM to change course here.

        # 2) Run the tool (scripted) and post-process its output.
        if call.tool == "edit":
            ev = kev.record_event(
                "edit", call.command, target_files=call.target_files, tool_name="edit"
            )
            advisory = ev.advisory
            observation = "(edit applied)"
        else:
            res = kev.score_spans(
                intent=TASK,
                raw_text=call.output,
                source_type=call.source_type,  # type: ignore[arg-type]
                token_budget=token_budget,
                tool_name=call.tool,
                is_error=call.is_error,
                target_files=call.target_files,
            )
            summary["fallback_used"] |= res.fallback_used
            summary["tokens_in"] += sum(s.token_count for s in res.spans)
            summary["tokens_out"] += sum(s.token_count for s in res.spans if s.selected)
            advisory = res.advisory
            observation = selected_text(res)

        # 3) Observation for the LLM: compressed output + at most one trailing nudge line.
        observation = append_nudge(observation, advisory)
        if advisory is not None and advisory.recommended_nudge:
            summary["nudges"].append(
                {"step": step, "trigger": advisory.trigger, "nudge": advisory.recommended_nudge}
            )
            log(f"     >>> {advisory.recommended_nudge}")

    kev.end_session()
    log(
        f"--- {name}: {len(summary['nudges'])} nudge(s), {len(summary['guard_blocks'])} guard "
        f"block(s), tokens {summary['tokens_in']} -> {summary['tokens_out']}"
        + (" [server unreachable: fail-open]" if summary["fallback_used"] else "")
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base-url", default=None, help="default: $COMMANDKEV_BASE_URL or :8081")
    parser.add_argument("--scenario", choices=[*SCENARIOS, "all"], default="all")
    parser.add_argument("--pre-guard", action="store_true", help="also call /guard before tools")
    parser.add_argument("--token-budget", type=int, default=60)
    parser.add_argument("--timeout", type=float, default=None)
    parser.add_argument("--json", action="store_true", help="print a JSON summary only")
    args = parser.parse_args(argv)

    kev = KevClient(args.base_url, timeout=args.timeout)
    log = (lambda *_a, **_k: None) if args.json else print
    health = kev.health()
    log(
        f"CommandKev {kev.base_url}: status={health.status} backend={health.backend} "
        f"mode={health.mode} backbone={health.backbone_id or '-'}"
    )
    if health.mode == "shadow":
        log("(shadow mode: Soft Nudges are logged server-side, not returned)")

    names = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    if "drift" in names and not args.pre_guard and args.scenario == "all":
        names.remove("drift")  # drift only demonstrates /guard
    results = [
        run_scenario(kev, n, pre_guard=args.pre_guard, token_budget=args.token_budget, log=log)
        for n in names
    ]
    if args.json:
        print(json.dumps({"health": health.model_dump(), "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
