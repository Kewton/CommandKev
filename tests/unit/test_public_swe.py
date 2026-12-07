"""Unit tests for Step 2: Source A public SWE importer (offline synthetic parquet & row parsing)."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from commandkev.data.public_swe import import_public_swe_corpus, parse_swe_smith_row


def _make_fake_swe_row(
    instance_id: str,
    *,
    resolved: bool = True,
    target_file: str = "pkg/parser.py",
    target_symbol: str = "parse_tokens",
) -> dict[str, object]:
    messages = [
        {"role": "system", "content": "You are an assistant."},
        {
            "role": "user",
            "content": (
                "<pr_description>Fix edge case in parse_tokens inside pkg/parser.py "
                "when empty input is passed.</pr_description>"
            ),
        },
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "function": {
                        "name": "bash",
                        "arguments": json.dumps({"command": "grep -rn parse_tokens /testbed/"}),
                    }
                }
            ],
        },
        {
            "role": "tool",
            "content": (
                f"OBSERVATION:\n"
                f"/testbed/{target_file}:12:def {target_symbol}(text):\n"
                f"/testbed/{target_file}:14:    return text.split()\n"
                f"/testbed/docs/notes.md:4:See legacy helper foo_bar\n"
                f"/testbed/other/unrelated.py:99:def other_fn(): return 1\n"
            ),
        },
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "function": {
                        "name": "str_replace_editor",
                        "arguments": json.dumps(
                            {"command": "view", "path": f"/testbed/{target_file}"}
                        ),
                    }
                }
            ],
        },
        {
            "role": "tool",
            "content": (
                f"OBSERVATION:\n"
                f"Here's the result of running cat -n on /testbed/{target_file}:\n"
                f"    1\tdef {target_symbol}(text: str) -> list[str]:\n"
                f"    2\t    if not text:\n"
                f"    3\t        return []\n"
                f"    4\t    return text.split()\n"
            ),
        },
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "function": {
                        "name": "bash",
                        "arguments": json.dumps({"command": "pytest tests/test_parser.py"}),
                    }
                }
            ],
        },
        {
            "role": "tool",
            "content": (
                "OBSERVATION:\n"
                "DeprecationWarning: pkg_resources is deprecated in unrelated_dep.py:4\n"
                "tests/test_ok.py::test_pass PASSED\n"
                "Traceback (most recent call last):\n"
                f'  File "/testbed/{target_file}", line 14, in {target_symbol}\n'
                "AssertionError: expected []\n"
                f"FAILED tests/test_parser.py::test_{target_symbol}\n"
            ),
        },
        # Blind repeat without edit -> Guard repeat_failure=1.0
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "function": {
                        "name": "bash",
                        "arguments": json.dumps({"command": "pytest tests/test_parser.py"}),
                    }
                }
            ],
        },
        {
            "role": "tool",
            "content": (
                "OBSERVATION:\n"
                "AssertionError: expected []\n"
                f"FAILED tests/test_parser.py::test_{target_symbol}\n"
            ),
        },
        # Edit target file -> enables healthy re-test Guard Hard Negative
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "function": {
                        "name": "str_replace_editor",
                        "arguments": json.dumps(
                            {
                                "command": "str_replace",
                                "path": f"/testbed/{target_file}",
                                "old_str": f"def {target_symbol}(text):\n    return text.split()",
                                "new_str": f"def {target_symbol}(text):\n    return text.split() if text else []",
                            }
                        ),
                    }
                }
            ],
        },
        {"role": "tool", "content": "OBSERVATION:\nFile updated."},
        # Re-run same pytest AFTER edit -> Guard Hard Negative (label=0.0)
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "function": {
                        "name": "bash",
                        "arguments": json.dumps({"command": "pytest tests/test_parser.py"}),
                    }
                }
            ],
        },
        {"role": "tool", "content": "OBSERVATION:\n2 passed in 0.05s"},
    ]
    return {
        "instance_id": instance_id,
        "messages": json.dumps(messages),
        "resolved": resolved,
        "model": "test-model",
        "traj_id": f"{instance_id}.t0",
        "patch": "",
    }


class TestPublicSweImporter:
    def test_parse_row_extracts_quiet_positives_hard_negatives_and_retest_guard_negative(
        self,
    ) -> None:
        row = _make_fake_swe_row("org__repo.abc123.fix__1", resolved=True)
        sp, guards, meta = parse_swe_smith_row(row)
        assert sp is not None
        assert sp.language == "python"
        assert sp.source == "public_swe"
        assert any(
            lbl > 0.5 and s.metadata.get("quiet_positive")
            for s, lbl in zip(sp.spans, sp.labels, strict=True)
        )
        assert any(
            lbl < 0.5 and s.metadata.get("hard_negative")
            for s, lbl in zip(sp.spans, sp.labels, strict=True)
        )
        # Must capture BOTH blind repeat positive AND re-test-after-edit hard negative
        assert any(g.repeat_failure_label == 1.0 for g in guards)
        assert any(
            g.repeat_failure_label == 0.0 and g.metadata.get("retest_after_edit") for g in guards
        )
        assert meta["retest_after_edit"] >= 1

    def test_import_from_local_parquet_enforces_exclusion_and_balance(self, tmp_path: Path) -> None:
        rows = [
            _make_fake_swe_row("pytest-dev__pytest-10051", resolved=True),
            _make_fake_swe_row("orgA__repoA.111.fix__1", resolved=True),
            _make_fake_swe_row("orgB__repoB.222.fix__2", resolved=True),
            _make_fake_swe_row("orgC__repoC.333.fix__3", resolved=False),
        ]
        pq_path = tmp_path / "tool-00000.parquet"
        pq.write_table(pa.Table.from_pylist(rows), pq_path)

        res = import_public_swe_corpus(
            local_parquet_paths=[pq_path],
            target_resolved=2,
            target_unresolved=1,
            exclude_task_ids={"pytest-dev__pytest-10051"},
            verify_license=False,
        )
        assert res.stats.excluded_skipped == 1
        assert res.stats.resolved_sessions == 2
        assert res.stats.unresolved_sessions == 1
        assert all(ex.task_id != "pytest-dev__pytest-10051" for ex in res.span_examples)
        assert res.stats.quiet_positives >= 1
        assert res.stats.hard_negatives >= 1
        assert res.stats.guard_retest_after_edit_negatives >= 1
        assert pytest.approx(res.stats.sessions_extracted) == 3
