"""Unit tests for trace extraction, leak-free group splitting, and BackboneFeatureCache."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from commandkev.backends.backbone import DummyBackbone
from commandkev.data import (
    BackboneFeatureCache,
    extract_from_traces,
    generate_synthetic_traces,
    parse_git_diff_targets,
    split_by_group,
)


class TestGitDiffAndExtractor:
    def test_parse_git_diff_extracts_files_and_symbols(self) -> None:
        diff = "\n".join(
            [
                "diff --git a/src/calc.py b/src/calc.py",
                "--- a/src/calc.py",
                "+++ b/src/calc.py",
                "@@ -10,3 +10,5 @@ def divide_values(a, b):",
                "+class SafeDivider:",
                "+    def compute(self, a, b):",
                "+        return a / b",
            ]
        )
        files, symbols = parse_git_diff_targets(diff)
        assert "src/calc.py" in files
        assert "calc.py" in files
        assert {"divide_values", "SafeDivider", "compute"}.issubset(symbols)

    def test_extract_from_synthetic_traces_produces_balanced_labels(self) -> None:
        traces = generate_synthetic_traces(num_tasks=12, seed=42)
        span_ex, guard_ex = extract_from_traces(traces)
        assert len(span_ex) == 12
        assert len(guard_ex) == 48  # 4 actions per task

        for ex in span_ex:
            assert any(y == 1.0 for y in ex.labels)
            assert any(y == 0.0 for y in ex.labels)

        assert any(g.repeat_failure_label == 1.0 for g in guard_ex)
        assert any(g.scope_drift_label == 1.0 for g in guard_ex)
        assert any(g.repeat_failure_label == 0.0 and g.scope_drift_label == 0.0 for g in guard_ex)


class TestLeakFreeGroupSplit:
    @pytest.mark.parametrize("group_key", ["task_id", "repo"])
    def test_zero_group_overlap_between_train_and_val(self, group_key: str) -> None:
        traces = generate_synthetic_traces(num_tasks=20, seed=123)
        span_ex, guard_ex = extract_from_traces(traces)

        sp_train, sp_val = split_by_group(
            span_ex,
            group_key=group_key,
            val_ratio=0.25,
            seed=7,  # type: ignore[arg-type]
        )
        assert sp_train and sp_val
        train_groups = {getattr(x, group_key) for x in sp_train}
        val_groups = {getattr(x, group_key) for x in sp_val}
        assert train_groups.isdisjoint(val_groups)

        # Guard examples have multiple records per task_id; all records of a task must stay together
        g_train, g_val = split_by_group(
            guard_ex,
            group_key=group_key,
            val_ratio=0.25,
            seed=7,  # type: ignore[arg-type]
        )
        assert g_train and g_val
        g_train_groups = {getattr(x, group_key) for x in g_train}
        g_val_groups = {getattr(x, group_key) for x in g_val}
        assert g_train_groups.isdisjoint(g_val_groups)
        assert len(g_train) + len(g_val) == len(guard_ex)

    def test_invalid_val_ratio_rejected(self) -> None:
        with pytest.raises(ValueError):
            split_by_group([], val_ratio=1.0)
        with pytest.raises(ValueError):
            split_by_group([], val_ratio=-0.1)


class TestBackboneFeatureCache:
    def test_in_memory_and_disk_cache_hits(self, tmp_path: Path) -> None:
        backbone = DummyBackbone(backbone_id="dummy-hash-64", hidden_size=64)
        cache_path = tmp_path / "features.npz"
        cache = BackboneFeatureCache(backbone, disk_cache_path=cache_path)

        texts = ["fix parser bug", "FAILED test_parser", "fix parser bug"]
        h1, v1 = cache.get_batch(texts, alignment=16, max_position_embeddings=64)
        assert cache.misses == 2
        assert cache.hits == 1

        # Second pass incurs zero misses
        h2, v2 = cache.get_batch(texts, alignment=16, max_position_embeddings=64)
        assert cache.misses == 2
        assert cache.hits == 4
        assert cache.hit_rate == pytest.approx(4 / 6)
        np.testing.assert_array_equal(h1, h2)
        np.testing.assert_array_equal(v1, v2)

        # Persist to disk and reload into a fresh cache
        cache.save_to_disk()
        reloaded = BackboneFeatureCache(backbone, disk_cache_path=cache_path)
        assert len(reloaded) == 2
        h3, v3 = reloaded.get_batch(texts, alignment=16, max_position_embeddings=64)
        assert reloaded.misses == 0
        assert reloaded.hits == 3
        np.testing.assert_array_equal(h1, h3)
        np.testing.assert_array_equal(v1, v3)
