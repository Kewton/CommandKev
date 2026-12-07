"""Unit tests for corpus auditing, language-stratified splitting, and unseen-repo hold-out."""

from __future__ import annotations

from pathlib import Path

from commandkev.data.corpus import (
    compute_corpus_stats,
    repo_stratified_task_split,
    save_corpus_splits,
    unseen_repo_split,
)
from commandkev.schemas import GuardTrainingExample, SpanItem, SpanTrainingExample


def _make_corpus() -> tuple[list[SpanTrainingExample], list[GuardTrainingExample]]:
    spans: list[SpanTrainingExample] = []
    guards: list[GuardTrainingExample] = []
    specs = [
        ("python", "py/repo-a", 12),
        ("python", "py/repo-b", 6),
        ("typescript", "ts/repo-a", 10),
        ("typescript", "ts/repo-b", 5),
        ("rust", "rs/repo-a", 10),
        ("rust", "rs/repo-b", 5),
    ]
    for lang, repo, count in specs:
        for i in range(count):
            tid = f"{repo.replace('/', '__')}__{i:03d}"
            spans.append(
                SpanTrainingExample(
                    task_id=tid,
                    repo=repo,
                    intent=f"Fix bug {i} in {repo}",
                    language=lang,
                    source="public_swe" if lang == "python" else "git_replay",
                    spans=[
                        SpanItem(
                            span_id="s0",
                            text=f"clean context in {repo} fn_{i}",
                            metadata={"quiet_positive": True},
                        ),
                        SpanItem(
                            span_id="s1",
                            text=f"error in {repo} fn_{i}",
                            protected=True,
                            metadata={"quiet_positive": False},
                        ),
                        SpanItem(
                            span_id="s2",
                            text=f"warning unused in {repo} other_{i}",
                            metadata={"hard_negative": True},
                        ),
                    ],
                    labels=[1.0, 1.0, 0.0],
                )
            )
            guards.append(
                GuardTrainingExample(
                    task_id=tid,
                    repo=repo,
                    language=lang,
                    source="public_swe" if lang == "python" else "git_replay",
                    failed_history=f"test failed in {repo}",
                    proposed_action=f"[after edit] rerun test {i}",
                    repeat_failure_label=0.0,
                    scope_drift_label=0.0,
                    metadata={"retest_after_edit": True},
                )
            )
            guards.append(
                GuardTrainingExample(
                    task_id=tid,
                    repo=repo,
                    language=lang,
                    source="public_swe" if lang == "python" else "git_replay",
                    failed_history=f"test failed in {repo}",
                    proposed_action=f"rerun test {i}",
                    repeat_failure_label=1.0,
                    scope_drift_label=0.0,
                )
            )
    return spans, guards


class TestCorpusAuditAndSplits:
    def test_stratified_and_unseen_repo_splits_have_zero_leakage(self, tmp_path: Path) -> None:
        spans, guards = _make_corpus()
        stats = compute_corpus_stats(spans, guards, exclude_task_ids={"pytest-dev__pytest-10051"})
        assert stats["excluded_overlap_count"] == 0
        assert stats["local_path_leak_count"] == 0
        assert stats["gates"]["all_three_languages_present"] is True
        assert stats["gates"]["quiet_positives_ge_15pct"] is True
        assert stats["gates"]["hard_negatives_ge_15pct"] is True
        assert stats["gates"]["guard_retest_after_edit_present"] is True
        assert stats["gates"]["multi_repo_per_language"] is True

        strat = repo_stratified_task_split(spans, guards, val_ratio=0.15, test_ratio=0.15, seed=42)
        tr_t = {e.task_id for e in strat["train"][0]}
        va_t = {e.task_id for e in strat["val"][0]}
        te_t = {e.task_id for e in strat["test"][0]}
        assert tr_t.isdisjoint(va_t)
        assert tr_t.isdisjoint(te_t)
        assert va_t.isdisjoint(te_t)
        assert len(tr_t) + len(va_t) + len(te_t) == len(spans)

        unseen = unseen_repo_split(spans, guards, seed=42)
        tr_repos = {e.repo for e in unseen["train"][0]} | {e.repo for e in unseen["val"][0]}
        te_repos = {e.repo for e in unseen["test"][0]}
        assert tr_repos.isdisjoint(te_repos)
        # All 3 languages must be represented in the unseen-repo hold-out set
        te_langs = {e.language for e in unseen["test"][0]}
        assert te_langs == {"python", "typescript", "rust"}

        saved = save_corpus_splits(
            tmp_path / "merged",
            span_examples=spans,
            guard_examples=guards,
            exclude_task_ids={"pytest-dev__pytest-10051"},
        )
        assert (tmp_path / "merged" / "corpus_stats.json").exists()
        assert (tmp_path / "merged" / "unseen_repo_split" / "holdout_repos.json").exists()
        assert saved["excluded_overlap_count"] == 0
