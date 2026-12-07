"""Corpus merging, quality-gate auditing, and leak-free multi-language dataset splitting."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..schemas import GuardTrainingExample, SpanTrainingExample
from .dataset import DataContaminationError, assert_no_excluded_tasks
from .extractor import (
    load_guard_examples_jsonl,
    load_span_examples_jsonl,
    save_guard_examples_jsonl,
    save_span_examples_jsonl,
)
from .sanitizer import find_local_path_leaks


def _infer_language(ex: SpanTrainingExample | GuardTrainingExample) -> str:
    if ex.language:
        return ex.language.lower()
    repo_low = ex.repo.lower()
    if any(k in repo_low for k in ("rust", "commandagent", "anvil", "commandindex")):
        return "rust"
    if any(k in repo_low for k in ("ts", "typescript", "mycodebranchdesk", "musubi")):
        return "typescript"
    return "python"


def compute_corpus_stats(
    span_examples: Sequence[SpanTrainingExample],
    guard_examples: Sequence[GuardTrainingExample],
    *,
    exclude_task_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Compute comprehensive multi-language corpus statistics and quality-gate audit."""
    excl = set(exclude_task_ids or set())

    lang_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    repos_by_lang: dict[str, Counter[str]] = defaultdict(Counter)
    task_ids: set[str] = set()
    overlap_ids: set[str] = set()

    total_pos = 0
    quiet_pos = 0
    total_neg = 0
    hard_neg = 0
    all_texts: list[str] = []

    for ex in span_examples:
        lang = _infer_language(ex)
        lang_counts[lang] += 1
        source_counts[ex.source or "unknown"] += 1
        repos_by_lang[lang][ex.repo] += 1
        task_ids.add(ex.task_id)
        if ex.task_id in excl or ex.task_id.split(".", 1)[0] in excl:
            overlap_ids.add(ex.task_id)
        all_texts.extend([ex.intent, ex.session_context])
        for sp, lbl in zip(ex.spans, ex.labels, strict=True):
            all_texts.append(sp.text)
            if lbl > 0.5:
                total_pos += 1
                if sp.metadata.get("quiet_positive"):
                    quiet_pos += 1
            else:
                total_neg += 1
                if sp.metadata.get("hard_negative"):
                    hard_neg += 1

    guard_repeat_pos = 0
    guard_drift_pos = 0
    guard_neg = 0
    guard_retest_neg = 0
    guard_by_lang: Counter[str] = Counter()

    for g in guard_examples:
        lang = _infer_language(g)
        guard_by_lang[lang] += 1
        if g.task_id in excl or g.task_id.split(".", 1)[0] in excl:
            overlap_ids.add(g.task_id)
        all_texts.extend([g.session_context, g.failed_history, g.proposed_action])
        if g.repeat_failure_label > 0.5:
            guard_repeat_pos += 1
        if g.scope_drift_label > 0.5:
            guard_drift_pos += 1
        if g.repeat_failure_label < 0.5 and g.scope_drift_label < 0.5:
            guard_neg += 1
            if g.metadata.get("retest_after_edit"):
                guard_retest_neg += 1

    leaks = find_local_path_leaks(all_texts)
    quiet_ratio = quiet_pos / float(max(total_pos, 1))
    hard_neg_ratio = hard_neg / float(max(total_neg, 1))

    gates = {
        "session_count_380_to_450": 380 <= len(span_examples) <= 450,
        "all_three_languages_present": all(
            lang_counts.get(lang, 0) > 0 for lang in ("python", "typescript", "rust")
        ),
        "quiet_positives_ge_15pct": quiet_ratio >= 0.15,
        "hard_negatives_ge_15pct": hard_neg_ratio >= 0.15,
        "guard_retest_after_edit_present": guard_retest_neg > 0,
        "excluded_overlap_zero": len(overlap_ids) == 0,
        "local_path_leaks_zero": len(leaks) == 0,
        "multi_repo_per_language": all(
            len(repos_by_lang.get(lang, {})) >= 2 for lang in ("python", "typescript", "rust")
        ),
    }

    return {
        "total_sessions": len(span_examples),
        "unique_task_ids": len(task_ids),
        "unique_repos": sum(len(c) for c in repos_by_lang.values()),
        "by_language": dict(lang_counts),
        "by_source": dict(source_counts),
        "repos_by_language": {lang: dict(cnt) for lang, cnt in repos_by_lang.items()},
        "span_stats": {
            "total_positives": total_pos,
            "quiet_positives": quiet_pos,
            "quiet_positive_ratio": round(quiet_ratio, 4),
            "total_negatives": total_neg,
            "hard_negatives": hard_neg,
            "hard_negative_ratio": round(hard_neg_ratio, 4),
        },
        "guard_stats": {
            "total_examples": len(guard_examples),
            "repeat_failure_positives": guard_repeat_pos,
            "scope_drift_positives": guard_drift_pos,
            "negatives": guard_neg,
            "retest_after_edit_negatives": guard_retest_neg,
            "by_language": dict(guard_by_lang),
        },
        "excluded_overlap_count": len(overlap_ids),
        "excluded_overlap_sample": sorted(overlap_ids)[:5],
        "local_path_leak_count": len(leaks),
        "gates": gates,
        "passes_all_gates": all(gates.values()),
    }


def repo_stratified_task_split(
    span_examples: Sequence[SpanTrainingExample],
    guard_examples: Sequence[GuardTrainingExample],
    *,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
    exclude_task_ids: set[str] | None = None,
) -> dict[str, tuple[list[SpanTrainingExample], list[GuardTrainingExample]]]:
    """Split by `task_id` into Train/Val/Test (80/10/10) stratified by language with zero leakage."""
    excl = set(exclude_task_ids or set())
    if excl:
        assert_no_excluded_tasks(span_examples, excl, split_name="stratified_input_spans")
        assert_no_excluded_tasks(guard_examples, excl, split_name="stratified_input_guards")

    tasks_by_lang: dict[str, list[str]] = defaultdict(list)
    seen_tasks: set[str] = set()
    for ex in span_examples:
        if ex.task_id not in seen_tasks:
            seen_tasks.add(ex.task_id)
            tasks_by_lang[_infer_language(ex)].append(ex.task_id)

    rng = random.Random(seed)
    train_ids: set[str] = set()
    val_ids: set[str] = set()
    test_ids: set[str] = set()

    for lang in sorted(tasks_by_lang):
        tids = sorted(tasks_by_lang[lang])
        rng.shuffle(tids)
        n = len(tids)
        n_test = max(1, int(round(n * test_ratio))) if n >= 3 else 0
        n_val = max(1, int(round(n * val_ratio))) if n - n_test >= 2 else 0
        test_ids.update(tids[:n_test])
        val_ids.update(tids[n_test : n_test + n_val])
        train_ids.update(tids[n_test + n_val :])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    def _filter(
        target_ids: set[str],
    ) -> tuple[list[SpanTrainingExample], list[GuardTrainingExample]]:
        sp = [e for e in span_examples if e.task_id in target_ids]
        gd = [e for e in guard_examples if e.task_id in target_ids]
        return sp, gd

    return {
        "train": _filter(train_ids),
        "val": _filter(val_ids),
        "test": _filter(test_ids),
    }


def unseen_repo_split(
    span_examples: Sequence[SpanTrainingExample],
    guard_examples: Sequence[GuardTrainingExample],
    *,
    holdout_repos: set[str] | None = None,
    val_ratio: float = 0.12,
    seed: int = 42,
    exclude_task_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Hold out whole independent repositories per language for true unseen-repo evaluation."""
    excl = set(exclude_task_ids or set())
    if excl:
        assert_no_excluded_tasks(span_examples, excl, split_name="unseen_repo_input_spans")
        assert_no_excluded_tasks(guard_examples, excl, split_name="unseen_repo_input_guards")

    repos_by_lang: dict[str, Counter[str]] = defaultdict(Counter)
    for ex in span_examples:
        repos_by_lang[_infer_language(ex)][ex.repo] += 1

    if holdout_repos is not None:
        selected_holdout = set(holdout_repos)
    else:
        selected_holdout = set()
        for lang, counts in sorted(repos_by_lang.items()):
            ordered = sorted(counts.items(), key=lambda kv: (kv[1], kv[0]))
            if len(ordered) < 2:
                continue
            if lang == "python":
                # Pick ~12-15% of Python sessions as whole unseen repos
                target_py = max(6, int(round(sum(counts.values()) * 0.12)))
                picked_sum = 0
                for repo_name, cnt in reversed(ordered):
                    if cnt >= 2 and picked_sum + cnt <= target_py + 4:
                        selected_holdout.add(repo_name)
                        picked_sum += cnt
                    if picked_sum >= target_py:
                        break
            else:
                # Hold out the smaller completely independent repo (so Train retains majority)
                selected_holdout.add(ordered[0][0])

    test_spans = [e for e in span_examples if e.repo in selected_holdout]
    test_guards = [e for e in guard_examples if e.repo in selected_holdout]
    rem_spans = [e for e in span_examples if e.repo not in selected_holdout]
    rem_guards = [e for e in guard_examples if e.repo not in selected_holdout]

    # Split remaining repos into train / val by task_id stratified by language
    inner = repo_stratified_task_split(
        rem_spans,
        rem_guards,
        val_ratio=val_ratio,
        test_ratio=0.0,
        seed=seed,
        exclude_task_ids=excl,
    )
    train_spans, train_guards = inner["train"]
    val_spans, val_guards = inner["val"]

    train_repos = {e.repo for e in train_spans} | {e.repo for e in val_spans}
    test_repos = {e.repo for e in test_spans}
    if not train_repos.isdisjoint(test_repos):
        raise DataContaminationError(
            f"Unseen repo split leaked repos: {sorted(train_repos & test_repos)}"
        )

    return {
        "holdout_repos": sorted(selected_holdout),
        "train": (train_spans, train_guards),
        "val": (val_spans, val_guards),
        "test": (test_spans, test_guards),
    }


def save_corpus_splits(
    out_dir: str | Path,
    *,
    span_examples: Sequence[SpanTrainingExample],
    guard_examples: Sequence[GuardTrainingExample],
    exclude_task_ids: set[str] | None = None,
    holdout_repos: set[str] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Save merged corpus, `repo_stratified_task_split`, `unseen_repo_split`, and stats report."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    excl = set(exclude_task_ids or set())

    stats = compute_corpus_stats(span_examples, guard_examples, exclude_task_ids=excl)
    if stats["excluded_overlap_count"] > 0:
        raise DataContaminationError(
            f"Corpus contains {stats['excluded_overlap_count']} excluded benchmark task(s): "
            f"{stats['excluded_overlap_sample']}"
        )
    if stats["local_path_leak_count"] > 0:
        raise ValueError(
            f"Corpus contains {stats['local_path_leak_count']} local absolute path leak(s)."
        )

    # Save full merged corpus
    save_span_examples_jsonl(span_examples, out / "all_span.jsonl")
    save_guard_examples_jsonl(guard_examples, out / "all_guard.jsonl")

    # 1. Stratified 80/10/10 split
    strat = repo_stratified_task_split(
        span_examples,
        guard_examples,
        val_ratio=0.10,
        test_ratio=0.10,
        seed=seed,
        exclude_task_ids=excl,
    )
    strat_dir = out / "repo_stratified_task_split"
    strat_dir.mkdir(parents=True, exist_ok=True)
    for split_name, (sp, gd) in strat.items():
        save_span_examples_jsonl(sp, strat_dir / f"span_{split_name}.jsonl")
        save_guard_examples_jsonl(gd, strat_dir / f"guard_{split_name}.jsonl")

    # 2. Unseen repo hold-out split
    unseen = unseen_repo_split(
        span_examples,
        guard_examples,
        holdout_repos=holdout_repos,
        val_ratio=0.12,
        seed=seed,
        exclude_task_ids=excl,
    )
    unseen_dir = out / "unseen_repo_split"
    unseen_dir.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "val", "test"):
        sp, gd = unseen[split_name]
        save_span_examples_jsonl(sp, unseen_dir / f"span_{split_name}.jsonl")
        save_guard_examples_jsonl(gd, unseen_dir / f"guard_{split_name}.jsonl")
    (unseen_dir / "holdout_repos.json").write_text(
        json.dumps(unseen["holdout_repos"], indent=2) + "\n", encoding="utf-8"
    )

    stats["splits"] = {
        "repo_stratified_task_split": {
            name: {"spans": len(pair[0]), "guards": len(pair[1])} for name, pair in strat.items()
        },
        "unseen_repo_split": {
            "holdout_repos": unseen["holdout_repos"],
            "train": {"spans": len(unseen["train"][0]), "guards": len(unseen["train"][1])},
            "val": {"spans": len(unseen["val"][0]), "guards": len(unseen["val"][1])},
            "test": {"spans": len(unseen["test"][0]), "guards": len(unseen["test"][1])},
        },
    }
    (out / "corpus_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return stats


def load_corpus_stats_from_dir(
    corpus_dir: str | Path,
    *,
    exclude_task_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Load `all_span.jsonl` and `all_guard.jsonl` from `corpus_dir` and audit quality stats."""
    d = Path(corpus_dir)
    spans = load_span_examples_jsonl(d / "all_span.jsonl")
    guards = load_guard_examples_jsonl(d / "all_guard.jsonl")
    return compute_corpus_stats(spans, guards, exclude_task_ids=exclude_task_ids)
