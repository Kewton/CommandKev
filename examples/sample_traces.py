#!/usr/bin/env python3
"""Print or save startup ``AgentTraceRecord`` samples.

The repository does not commit ``*.jsonl`` files. This script generates deterministic
Python / TypeScript / Rust samples instead, so you can try ``kev extract --traces`` or the
GUI "upload traces" screen right away.

Examples:
    uv run python examples/sample_traces.py                     # JSONL on stdout
    uv run python examples/sample_traces.py --out /tmp/sample_traces.jsonl
    uv run python examples/sample_traces.py --format json       # inspect the schema
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from commandkev.data import generate_sample_traces, traces_to_json, traces_to_jsonl
from commandkev.data.samples import DEFAULT_NUM_TASKS, DEFAULT_SEED, LANGUAGES, MAX_NUM_TASKS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sample_traces.py",
        description=(
            "Generate deterministic AgentTraceRecord samples (Python / TypeScript / Rust) "
            "for kev extract --traces and the GUI trace upload."
        ),
    )
    parser.add_argument(
        "--out",
        default=None,
        help=(
            "Write the sample file here. When omitted, the sample is written to stdout: "
            "JSONL by default, or a JSON array with --format json"
        ),
    )
    parser.add_argument(
        "--num-tasks",
        type=int,
        default=DEFAULT_NUM_TASKS,
        help=f"Number of tasks to generate (1-{MAX_NUM_TASKS}, default: %(default)s)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for deterministic output (default: %(default)s)",
    )
    parser.add_argument(
        "--format",
        choices=("jsonl", "json"),
        default="jsonl",
        help="Output format: JSONL or a pretty JSON array (default: %(default)s)",
    )
    return parser


def _silence_broken_pipe() -> None:
    """Redirect stdout to devnull so interpreter shutdown cannot print a traceback."""
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        os.close(devnull)
    except OSError:
        pass


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.num_tasks < 1 or args.num_tasks > MAX_NUM_TASKS:
        print(
            f"--num-tasks must be between 1 and {MAX_NUM_TASKS} (got {args.num_tasks})",
            file=sys.stderr,
        )
        return 2

    traces = generate_sample_traces(args.num_tasks, seed=args.seed)
    present = {trace.language for trace in traces}
    languages = [language for language in LANGUAGES if language in present]
    payload = traces_to_jsonl(traces) if args.format == "jsonl" else f"{traces_to_json(traces)}\n"

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(payload, encoding="utf-8")
        print(f"Wrote {len(traces)} sample traces ({', '.join(languages)}) to {out}")
        print(f"Next: uv run kev extract --traces {out} --out-dir artifacts/datasets/sample")
        return 0

    print(
        f"{len(traces)} sample traces ({', '.join(languages)}) -> stdout as {args.format}",
        file=sys.stderr,
    )
    print(
        "Redirect this to a file, then pass that file to "
        "`kev extract --traces <file> --out-dir <dir>`.",
        file=sys.stderr,
    )
    try:
        sys.stdout.write(payload)
        sys.stdout.flush()
    except BrokenPipeError:
        _silence_broken_pipe()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
