"""Data extraction, leak-free group splitting, and backbone feature caching."""

from __future__ import annotations

from .dataset import (
    BackboneFeatureCache,
    DataContaminationError,
    assert_no_excluded_tasks,
    build_guard_micro_batches,
    build_span_micro_batches,
    filter_excluded_examples,
    load_exclude_task_ids,
    split_by_group,
)
from .extractor import (
    extract_from_traces,
    generate_synthetic_traces,
    load_guard_examples_jsonl,
    load_span_examples_jsonl,
    load_traces_jsonl,
    parse_git_diff_targets,
    save_guard_examples_jsonl,
    save_span_examples_jsonl,
    save_traces_jsonl,
)

__all__ = [
    "BackboneFeatureCache",
    "DataContaminationError",
    "assert_no_excluded_tasks",
    "build_guard_micro_batches",
    "build_span_micro_batches",
    "extract_from_traces",
    "filter_excluded_examples",
    "generate_synthetic_traces",
    "load_exclude_task_ids",
    "load_guard_examples_jsonl",
    "load_span_examples_jsonl",
    "load_traces_jsonl",
    "parse_git_diff_targets",
    "save_guard_examples_jsonl",
    "save_span_examples_jsonl",
    "save_traces_jsonl",
    "split_by_group",
]
