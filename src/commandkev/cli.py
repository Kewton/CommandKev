"""CommandKev CLI (`kev extract`, `train`, `calibrate`, `eval`, `serve`, `gui`, `bench`, `corpus`)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import tls
from .backends.backbone import build_backbone
from .backends.heuristic import HeuristicBackend
from .cli_result import CliResult
from .config import ServeConfig, TrainConfig, load_serve_config, load_train_config
from .core.engine import CommandKevEngine
from .data import (
    RepoReplaySpec,
    assert_no_excluded_tasks,
    extract_from_traces,
    generate_synthetic_traces,
    import_public_swe_corpus,
    load_corpus_stats_from_dir,
    load_exclude_task_ids,
    load_guard_examples_jsonl,
    load_span_examples_jsonl,
    load_traces_jsonl,
    replay_multiple_repositories,
    save_corpus_splits,
    save_guard_examples_jsonl,
    save_span_examples_jsonl,
    save_traces_jsonl,
    split_by_group,
)
from .deps import MissingDependencyError, convert_import_error, require_dependency
from .schemas import SpanItem
from .train import calibrate_weights, evaluate_weights, select_backend_name, train_model


def _load_train_cfg(path: str | None) -> TrainConfig:
    return load_train_config(path) if path else TrainConfig()


def _load_serve_cfg(path: str | None) -> ServeConfig:
    return load_serve_config(path) if path else ServeConfig()


def _build_serving_backend(cfg: ServeConfig) -> Any:
    if cfg.backend == "heuristic" and not cfg.weights_path:
        return HeuristicBackend(hidden_size=cfg.adapter.hidden_size)

    resolved = select_backend_name("auto" if cfg.backend == "heuristic" else cfg.backend)
    backbone = build_backbone(cfg.backbone, preferred_backend=resolved)
    if resolved == "mlx":
        try:
            from .backends.mlx_backend import MlxSignalBackend
        except ModuleNotFoundError as exc:
            missing = convert_import_error(exc, purpose="'kev serve'", extra="mlx")
            if missing is not None:
                raise missing from exc
            raise

        backend: Any = MlxSignalBackend(cfg.adapter, backbone=backbone, head_specs={})
    else:
        try:
            from .backends.torch_backend import TorchSignalBackend
        except ModuleNotFoundError as exc:
            missing = convert_import_error(exc, purpose="'kev serve'", extra="torch")
            if missing is not None:
                raise missing from exc
            raise

        backend = TorchSignalBackend(cfg.adapter, backbone=backbone, head_specs={})

    if cfg.weights_path:
        backend.load_weights(cfg.weights_path)
    for alias, head_path in cfg.extra_head_paths.items():
        backend.load_weights(head_path, mount_head_name=alias)
    return backend


def _load_eval_split(data_dir: Path, split: str) -> tuple[list[Any], list[Any]]:
    """Load `span_<split>.jsonl` / `guard_<split>.jsonl` (missing files yield empty lists)."""
    span_path = data_dir / f"span_{split}.jsonl"
    guard_path = data_dir / f"guard_{split}.jsonl"
    span = load_span_examples_jsonl(span_path) if span_path.is_file() else []
    guard = load_guard_examples_jsonl(guard_path) if guard_path.is_file() else []
    return span, guard


def _write_result_json(path: str | Path, summary: dict[str, Any]) -> None:
    """Atomically write the command summary JSON to `path`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp")
    tmp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, target)


def _cmd_extract(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exclude_ids: set[str] = set()
    if args.exclude_tasks_file:
        exclude_ids |= load_exclude_task_ids(args.exclude_tasks_file)
    if args.exclude_task_ids:
        for raw_item in args.exclude_task_ids:
            for part in raw_item.split(","):
                if part.strip():
                    exclude_ids.add(part.strip())

    if args.traces:
        traces = load_traces_jsonl(args.traces)
    else:
        traces = generate_synthetic_traces(num_tasks=args.synthetic, seed=args.seed)
        save_traces_jsonl(traces, out_dir / "synthetic_traces.jsonl")

    excluded_traces = sum(1 for t in traces if t.task_id in exclude_ids)
    span_all, guard_all = extract_from_traces(traces, exclude_task_ids=exclude_ids)
    span_train, span_val = split_by_group(
        span_all,
        group_key=args.group_key,
        val_ratio=args.val_ratio,
        seed=args.seed,
        exclude_task_ids=exclude_ids,
    )
    guard_train, guard_val = split_by_group(
        guard_all,
        group_key=args.group_key,
        val_ratio=args.val_ratio,
        seed=args.seed,
        exclude_task_ids=exclude_ids,
    )
    assert_no_excluded_tasks(span_train, exclude_ids, split_name="span_train")
    assert_no_excluded_tasks(guard_train, exclude_ids, split_name="guard_train")

    save_span_examples_jsonl(span_train, out_dir / "span_train.jsonl")
    save_span_examples_jsonl(span_val, out_dir / "span_val.jsonl")
    save_guard_examples_jsonl(guard_train, out_dir / "guard_train.jsonl")
    save_guard_examples_jsonl(guard_val, out_dir / "guard_val.jsonl")

    return {
        "command": "extract",
        "traces": len(traces),
        "excluded_traces": excluded_traces,
        "group_key": args.group_key,
        "span_train": len(span_train),
        "span_val": len(span_val),
        "guard_train": len(guard_train),
        "guard_val": len(guard_val),
        "out_dir": str(out_dir),
    }


def _cmd_train(args: argparse.Namespace) -> dict[str, Any]:
    cfg = _load_train_cfg(args.config)
    if args.epochs is not None:
        cfg = cfg.model_copy(
            update={"training": cfg.training.model_copy(update={"epochs": args.epochs})}
        )
    if args.backend is not None:
        cfg = cfg.model_copy(
            update={"training": cfg.training.model_copy(update={"backend": args.backend})}
        )

    data_dir = Path(args.data_dir)
    span_train = (
        load_span_examples_jsonl(data_dir / "span_train.jsonl")
        if (data_dir / "span_train.jsonl").is_file()
        else []
    )
    span_val = (
        load_span_examples_jsonl(data_dir / "span_val.jsonl")
        if (data_dir / "span_val.jsonl").is_file()
        else []
    )
    guard_train = (
        load_guard_examples_jsonl(data_dir / "guard_train.jsonl")
        if (data_dir / "guard_train.jsonl").is_file()
        else []
    )
    guard_val = (
        load_guard_examples_jsonl(data_dir / "guard_val.jsonl")
        if (data_dir / "guard_val.jsonl").is_file()
        else []
    )

    res = train_model(
        cfg,
        span_train=span_train,
        span_val=span_val,
        guard_train=guard_train,
        guard_val=guard_val,
        output_dir=args.out_dir,
        feature_cache_path=args.feature_cache,
    )
    summary = res.as_dict()
    summary["command"] = "train"
    return summary


def _cmd_calibrate(args: argparse.Namespace) -> dict[str, Any]:
    cfg = _load_train_cfg(args.config)
    span_val, guard_val = _load_eval_split(Path(args.data_dir), args.eval_split)
    report = calibrate_weights(
        args.weights,
        cfg,
        span_val=span_val,
        guard_val=guard_val,
        backend_name=args.backend,
        per_class_guard=not args.scalar_guard,
        feature_cache_path=args.feature_cache,
    )
    summary = report.as_dict()
    summary["command"] = "calibrate"
    summary["eval_split"] = args.eval_split
    return summary


def _cmd_eval(args: argparse.Namespace) -> dict[str, Any]:
    cfg = _load_train_cfg(args.config)
    span_val, guard_val = _load_eval_split(Path(args.data_dir), args.eval_split)
    report = evaluate_weights(
        args.weights,
        cfg,
        span_val=span_val,
        guard_val=guard_val,
        token_budget=args.budget,
        backend_name=args.backend,
        feature_cache_path=args.feature_cache,
    )
    summary = report.as_dict()
    summary["command"] = "eval"
    summary["eval_split"] = args.eval_split
    return summary


def _serving_urls(host: str, port: int) -> tuple[str, str]:
    """Return the API and docs URLs for the bound host/port (wildcard -> loopback)."""
    host_for_url = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    if ":" in host_for_url:
        host_for_url = f"[{host_for_url}]"
    base = f"http://{host_for_url}:{port}"
    return f"{base}/v1/kev", f"{base}/docs"


def _print_serve_banner(
    cfg: ServeConfig,
    backend: Any,
    preset_name: str | None,
    host: str,
    port: int,
) -> None:
    """Print the second banner stage (after the model is loaded, before binding)."""
    backend_name = getattr(backend, "backend_name", cfg.backend)
    api_url, docs_url = _serving_urls(host, port)
    heuristic = backend_name == "heuristic"
    lines = [
        f"Backend:  {backend_name}",
        f"Mode:     {cfg.mode}",
        f"Preset:   {preset_name or 'none'}",
        f"Backbone: {'none' if heuristic else cfg.backbone.backbone_id}",
        f"API:      {api_url}",
        f"Docs:     {docs_url}",
    ]
    print("\n".join(lines), file=sys.stderr, flush=True)
    if heuristic:
        print(
            "モデル未ロードのヒューリスティックモードです。公式プリセットを使うには "
            "`kev serve --preset qwen3-0.6b` を実行してください",
            file=sys.stderr,
            flush=True,
        )


def _cmd_serve(args: argparse.Namespace) -> dict[str, Any]:
    require_dependency("uvicorn", purpose="'kev serve'", extra="server")
    require_dependency("fastapi", purpose="'kev serve'", extra="server")
    import uvicorn

    from .presets import build_serve_config_for_preset, ensure_preset
    from .server import create_app

    cfg = _load_serve_cfg(args.config)
    if args.preset and args.weights:
        raise ValueError("Pass either --preset or --weights, not both")

    if args.preset:
        resolved = ensure_preset(args.preset, cache_dir=args.cache_dir)
        cfg = build_serve_config_for_preset(
            resolved,
            base_cfg=cfg,
            backend=args.backend,
            mode=args.mode,
        )
    else:
        updates: dict[str, Any] = {}
        if args.weights:
            updates["weights_path"] = args.weights
        if args.mode:
            updates["mode"] = args.mode
        if args.backend:
            updates["backend"] = args.backend
        if updates:
            cfg = cfg.model_copy(update=updates)

    if cfg.weights_path or cfg.backend != "heuristic":
        print(
            f"Loading backend / backbone (`{cfg.backbone.backbone_id}`) ...",
            file=sys.stderr,
            flush=True,
        )

    backend = _build_serving_backend(cfg)
    engine = CommandKevEngine(cfg, backend=backend)
    app = create_app(cfg, engine=engine)
    _print_serve_banner(cfg, backend, args.preset, args.host, args.port)
    uvicorn.run(app, host=args.host, port=args.port)
    return {"command": "serve", "host": args.host, "port": args.port, "preset": args.preset}


def _cmd_pull(args: argparse.Namespace) -> dict[str, Any]:
    from .presets import ensure_preset, list_presets

    if args.list or (not args.preset and not args.all):
        return {
            "command": "pull",
            "presets": [spec.as_dict() for spec in list_presets()],
        }

    targets = [spec.name for spec in list_presets()] if args.all else [args.preset]
    pulled = [
        ensure_preset(
            name,
            cache_dir=args.cache_dir,
            local_presets_dir=None if args.cache_dir is not None else "artifacts/presets",
            force=args.force,
        ).as_dict()
        for name in targets
    ]
    return {"command": "pull", "pulled": pulled}


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _default_dir(explicit: str | None, fallback: str) -> str | None:
    """Use an explicit directory, else `fallback` relative to CWD when it exists."""
    if explicit:
        return explicit
    return fallback if Path(fallback).is_dir() else None


def _dedupe_dirs(dirs: tuple[Path, ...]) -> tuple[Path, ...]:
    """Drop repeated directories, returning `~`-expanded paths in priority order."""
    seen: set[Path] = set()
    unique: list[Path] = []
    for directory in dirs:
        expanded = directory.expanduser()
        key = expanded.resolve()
        if key in seen:
            continue
        seen.add(key)
        unique.append(expanded)
    return tuple(unique)


def _bundled_configs_dir() -> Any:
    """Return the config preset directory bundled in the package (Path or Traversable)."""
    from importlib.resources import files

    try:
        resource = files("commandkev.resources.configs")
    except ImportError:
        return None
    if isinstance(resource, os.PathLike):
        return Path(resource)
    return resource


def _default_configs_dir(explicit: str | None) -> Any:
    """Resolve config presets: explicit, then `./configs`, then the bundled wheel data."""
    if explicit:
        return explicit
    if Path("configs").is_dir():
        return "configs"
    return _bundled_configs_dir()


def _build_gui_app(args: argparse.Namespace) -> tuple[Any, dict[str, Any]]:
    """Build the GUI FastAPI app from CLI args (separated from uvicorn for testability)."""
    from .gui.app import DEFAULT_ALLOWED_HOSTS, create_gui_app
    from .gui.registry import Workspace
    from .gui.serving import serve_config_for_model
    from .presets import (
        PresetNotFoundError,
        default_presets_cache_dir,
        ensure_preset,
        lookup_preset,
    )

    cfg = _load_serve_cfg(args.config)
    updates: dict[str, Any] = {"backend": "heuristic", "weights_path": None}
    if args.mode:
        updates["mode"] = args.mode
    cfg = cfg.model_copy(update=updates)

    cache_dir = default_presets_cache_dir()
    if args.presets_dir:
        # Search the explicit dir first, then the `kev pull` cache, so a Pull done
        # from the GUI shows up without a restart.
        presets_dirs: tuple[Path, ...] = _dedupe_dirs((Path(args.presets_dir), cache_dir))
    else:
        presets_dirs = _dedupe_dirs((Path("artifacts/presets"), cache_dir))
    presets_dir = _default_dir(args.presets_dir, "artifacts/presets")
    if presets_dir is not None:
        presets_dir = str(Path(presets_dir).expanduser())
    if presets_dir is None and cache_dir.is_dir():
        # Fall back to the `kev pull` / Auto-Pull cache so pulled presets show up in the GUI.
        presets_dir = str(cache_dir)
    model_id = args.model
    if model_id and model_id.startswith("preset:") and args.presets_dir is None:
        try:
            lookup_preset(model_id)
        except PresetNotFoundError:
            pass
        else:
            resolved = ensure_preset(model_id)
            presets_dir = str(resolved.preset_root)
            model_id = f"preset:{resolved.spec.full_id}"

    workspace = Workspace.create(
        args.workspace,
        configs_dir=_default_configs_dir(args.configs_dir),
        presets_dir=presets_dir,
        presets_dirs=presets_dirs,
        presets_cache_dir=cache_dir,
    )
    if model_id:
        # Fail fast on an unknown / incomplete model before binding the port.
        serve_config_for_model(workspace, model_id, cfg, backend=args.backend)

    allowed_hosts = set(DEFAULT_ALLOWED_HOSTS) | set(args.allow_host or [])
    if args.host not in ("0.0.0.0", "::"):
        allowed_hosts.add(args.host)
    app = create_gui_app(
        workspace,
        config=cfg,
        allowed_hosts=allowed_hosts,
        max_upload_bytes=int(args.max_upload_mb * 1024 * 1024),
        serving_model_id=model_id,
        serving_backend=args.backend,
    )
    host_for_url = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    if ":" in host_for_url:
        host_for_url = f"[{host_for_url}]"
    base = f"http://{host_for_url}:{args.port}"
    info = {
        "command": "gui",
        "host": args.host,
        "port": args.port,
        "workspace": str(workspace.root),
        "configs_dir": str(workspace.configs_dir) if workspace.configs_dir else None,
        "presets_dir": str(workspace.presets_dir) if workspace.presets_dir else None,
        "model": model_id,
        "gui_url": f"{base}/ui/",
        "api_base_url": f"{base}/v1/kev",
        "docs_url": f"{base}/docs",
        "allowed_hosts": sorted(allowed_hosts),
    }
    return app, info


def _cmd_gui(args: argparse.Namespace) -> dict[str, Any]:
    require_dependency("uvicorn", purpose="'kev gui'", extra="server")
    require_dependency("fastapi", purpose="'kev gui'", extra="server")
    import uvicorn

    app, info = _build_gui_app(args)
    if args.host not in _LOOPBACK_HOSTS:
        print(
            f"WARNING: binding the unauthenticated GUI to {args.host!r}. Anyone who can reach "
            "this port can start jobs and manage models. Mutating /ui/api requests are only "
            f"accepted for Host headers in {info['allowed_hosts']} (extend with --allow-host).",
            file=sys.stderr,
        )
    print(
        f"CommandKev GUI: {info['gui_url']}\n"
        f"Inference API: {info['api_base_url']}  (docs: {info['docs_url']})\n"
        f"Workspace:     {info['workspace']}",
        file=sys.stderr,
        flush=True,
    )
    uvicorn.run(app, host=args.host, port=args.port)
    return info


def _cmd_bench(args: argparse.Namespace) -> dict[str, Any]:
    cfg = _load_train_cfg(args.config)
    if args.backend == "heuristic":
        backend: Any = HeuristicBackend(hidden_size=cfg.adapter.hidden_size)
    else:
        from .train.trainer import build_trainable_backend

        backend = build_trainable_backend(cfg, backend_name=args.backend)
        if args.weights:
            backend.load_weights(args.weights)

    spans = [
        SpanItem(
            span_id=f"s-{i:03d}",
            text=(
                f"Traceback File src/calc.py line {i} ZeroDivisionError"
                if i == 0
                else f"tests/test_mod_{i}.py::test_ok PASSED in 0.01s"
            ),
            protected=(i == 0),
        )
        for i in range(args.num_spans)
    ]
    intent = "Fix ZeroDivisionError in src/calc.py divide_values"

    # Warmup
    for _ in range(3):
        backend.score_spans(intent=intent, spans=spans)

    span_latencies: list[float] = []
    for _ in range(args.num_runs):
        t0 = time.perf_counter()
        backend.score_spans(intent=intent, spans=spans)
        span_latencies.append((time.perf_counter() - t0) * 1000.0)

    guard_latencies: list[float] = []
    for _ in range(args.num_runs):
        t0 = time.perf_counter()
        backend.score_guard(
            proposed_action="pytest tests/test_calc.py",
            failed_history="action=pytest tests/test_calc.py | error_type=ZeroDivisionError",
            target_files=["src/calc.py"],
            allowed_scope=["src/calc.py", "tests/test_calc.py"],
        )
        guard_latencies.append((time.perf_counter() - t0) * 1000.0)

    return {
        "command": "bench",
        "backend": backend.backend_name,
        "num_runs": args.num_runs,
        "num_spans": args.num_spans,
        "score_spans_p50_ms": round(float(np.percentile(span_latencies, 50)), 3),
        "score_spans_p95_ms": round(float(np.percentile(span_latencies, 95)), 3),
        "guard_p50_ms": round(float(np.percentile(guard_latencies, 50)), 3),
        "guard_p95_ms": round(float(np.percentile(guard_latencies, 95)), 3),
    }


def _cmd_corpus(args: argparse.Namespace) -> dict[str, Any]:
    exclude_ids: set[str] = set()
    if getattr(args, "exclude_tasks_file", None):
        exclude_ids |= load_exclude_task_ids(args.exclude_tasks_file)

    if args.corpus_action == "stats":
        stats = load_corpus_stats_from_dir(args.corpus_dir, exclude_task_ids=exclude_ids)
        return {"command": "corpus stats", "corpus_dir": str(args.corpus_dir), **stats}

    if args.corpus_action == "build":
        all_spans = []
        all_guards = []

        # Source A: pre-extracted directory or live MIT/Apache-2.0 HF import
        if args.source_a_dir:
            sd = Path(args.source_a_dir)
            all_spans.extend(load_span_examples_jsonl(sd / "span.jsonl"))
            all_guards.extend(load_guard_examples_jsonl(sd / "guard.jsonl"))
        elif args.public_swe_resolved > 0 or args.public_swe_unresolved > 0:
            res_a = import_public_swe_corpus(
                dataset_id=args.public_swe_dataset,
                target_resolved=args.public_swe_resolved,
                target_unresolved=args.public_swe_unresolved,
                exclude_task_ids=exclude_ids,
            )
            all_spans.extend(res_a.span_examples)
            all_guards.extend(res_a.guard_examples)

        # Source B: pre-extracted directory or live non-destructive git replay
        if args.source_b_dir:
            sd = Path(args.source_b_dir)
            all_spans.extend(load_span_examples_jsonl(sd / "span.jsonl"))
            all_guards.extend(load_guard_examples_jsonl(sd / "guard.jsonl"))
        elif args.replay_repo:
            specs: list[RepoReplaySpec] = []
            for raw in args.replay_repo:
                # Format: lang:repo_name:repo_path:count
                parts = raw.split(":", 3)
                if len(parts) != 4:
                    raise ValueError(
                        f"Invalid --replay-repo {raw!r}; expected 'lang:repo_name:repo_path:count'"
                    )
                lang_str, r_name, r_path, cnt_str = parts
                specs.append(
                    RepoReplaySpec(
                        repo_path=Path(r_path),
                        repo_name=r_name,
                        language=lang_str,  # type: ignore[arg-type]
                        target_sessions=int(cnt_str),
                        enable_real_exec=not args.no_real_exec,
                    )
                )
            res_b = replay_multiple_repositories(specs, exclude_task_ids=exclude_ids)
            all_spans.extend(res_b.span_examples)
            all_guards.extend(res_b.guard_examples)

        holdout = set(args.holdout_repo) if args.holdout_repo else None
        stats = save_corpus_splits(
            args.out_dir,
            span_examples=all_spans,
            guard_examples=all_guards,
            exclude_task_ids=exclude_ids,
            holdout_repos=holdout,
            seed=args.seed,
        )
        return {"command": "corpus build", "out_dir": str(args.out_dir), **stats}

    raise ValueError(f"Unsupported corpus action: {args.corpus_action!r}")


def build_parser() -> argparse.ArgumentParser:
    """Build the `kev` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="kev",
        description="CommandKev System-1 signal engine CLI",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    # Shared option: machine-readable result file (stdout JSON output is kept unchanged).
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--result-json",
        default=None,
        help="Optional path to also write the command summary JSON (atomic write)",
    )
    common.add_argument(
        "--json",
        action="store_true",
        help="Print the machine-readable summary instead of human-readable text",
    )
    split_opt = argparse.ArgumentParser(add_help=False)
    split_opt.add_argument(
        "--eval-split",
        choices=["val", "test"],
        default="val",
        help=(
            "Which split to load from --data-dir "
            "(span_<split>.jsonl / guard_<split>.jsonl) (default: %(default)s)"
        ),
    )

    p_ext = sub.add_parser(
        "extract", parents=[common], help="Extract supervised examples from agent traces + diff"
    )
    p_ext.add_argument("--traces", default=None, help="Input AgentTraceRecord JSONL path")
    p_ext.add_argument(
        "--synthetic",
        type=int,
        default=24,
        help="Synthetic task count when --traces is omitted (default: %(default)s)",
    )
    p_ext.add_argument("--out-dir", required=True, help="Output directory for train/val JSONL")
    p_ext.add_argument(
        "--val-ratio",
        type=float,
        default=0.25,
        help=(
            "Fraction of groups assigned to the validation split in [0.0, 1.0) "
            "(default: %(default)g)"
        ),
    )
    p_ext.add_argument(
        "--group-key",
        choices=["task_id", "repo"],
        default="task_id",
        help="Grouping key for leak-free train/val splitting (default: %(default)s)",
    )
    p_ext.add_argument(
        "--exclude-tasks-file",
        default=None,
        help="File (newline-delimited or JSON) of benchmark task IDs to exclude from training",
    )
    p_ext.add_argument(
        "--exclude-task-ids",
        action="append",
        default=None,
        help="Comma-separated or repeatable task IDs to exclude from training",
    )
    p_ext.add_argument(
        "--seed",
        type=int,
        default=42,
        help=(
            "Random seed for group splitting and synthetic trace generation (default: %(default)s)"
        ),
    )

    p_tr = sub.add_parser("train", parents=[common], help="Train PHOTON adapter + signal heads")
    p_tr.add_argument("--config", default=None, help="YAML TrainConfig path")
    p_tr.add_argument("--data-dir", required=True, help="Directory with extracted train/val JSONL")
    p_tr.add_argument("--out-dir", required=True, help="Output directory for weights & logs")
    p_tr.add_argument(
        "--backend",
        choices=["auto", "mlx", "torch"],
        default=None,
        help=(
            "Training backend override; auto selects mlx on Apple Silicon Metal, "
            "else torch (default: from --config, or auto)"
        ),
    )
    p_tr.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of training epochs overriding --config (default: from --config, or 15)",
    )
    p_tr.add_argument(
        "--feature-cache",
        default=None,
        help="Optional .npz disk path to load/save Backbone Feature Cache (e.g. on Google Drive)",
    )

    p_cal = sub.add_parser(
        "calibrate",
        parents=[common, split_opt],
        help="Optimize Temperature Scaling on validation set",
    )
    p_cal.add_argument("--weights", required=True, help="Path to model.safetensors")
    p_cal.add_argument("--config", default=None, help="YAML TrainConfig path")
    p_cal.add_argument("--data-dir", required=True, help="Directory with val JSONL")
    p_cal.add_argument(
        "--backend",
        choices=["auto", "mlx", "torch"],
        default="auto",
        help=(
            "Inference backend for calibration; auto prefers mlx on Apple Silicon, "
            "else torch (default: %(default)s)"
        ),
    )
    p_cal.add_argument(
        "--scalar-guard",
        action="store_true",
        help=(
            "Fit one shared scalar temperature for both Guard classes instead of "
            "per-class temperatures (default: per-class)"
        ),
    )
    p_cal.add_argument(
        "--feature-cache",
        default=None,
        help="Optional .npz disk path to load/save Backbone Feature Cache",
    )

    p_ev = sub.add_parser(
        "eval",
        parents=[common, split_opt],
        help="Evaluate Recall@Budget, Guard FPR, ECE, and latency",
    )
    p_ev.add_argument("--weights", required=True, help="Path to model.safetensors")
    p_ev.add_argument("--config", default=None, help="YAML TrainConfig path")
    p_ev.add_argument("--data-dir", required=True, help="Directory with val JSONL")
    p_ev.add_argument(
        "--budget",
        type=int,
        default=500,
        help=(
            "Token budget in estimated tokens for Recall@Budget evaluation (default: %(default)s)"
        ),
    )
    p_ev.add_argument(
        "--backend",
        choices=["auto", "mlx", "torch"],
        default="auto",
        help=(
            "Inference backend for evaluation; auto prefers mlx on Apple Silicon, "
            "else torch (default: %(default)s)"
        ),
    )
    p_ev.add_argument(
        "--feature-cache",
        default=None,
        help="Optional .npz disk path to load/save Backbone Feature Cache",
    )

    p_srv = sub.add_parser(
        "serve", parents=[common], help="Run standalone FastAPI server exposing /v1/kev/*"
    )
    p_srv.add_argument("--config", default=None, help="YAML ServeConfig path")
    p_srv.add_argument("--weights", default=None, help="Optional model.safetensors path")
    p_srv.add_argument(
        "--preset",
        default=None,
        help="Official preset name (e.g. 'qwen3-0.6b' or 'qwen3.5-4b'); auto-pulls on first use",
    )
    p_srv.add_argument(
        "--cache-dir",
        default=None,
        help="Override preset cache directory (default ~/.cache/commandkev/presets)",
    )
    p_srv.add_argument(
        "--backend",
        choices=["heuristic", "mlx", "torch", "auto"],
        default=None,
        help=(
            "Serving backend; auto picks mlx on Apple Silicon else torch "
            "(default: auto with --preset/--weights, else from --config or heuristic)"
        ),
    )
    p_srv.add_argument(
        "--mode",
        choices=["active", "shadow"],
        default=None,
        help=(
            "active: apply span selection, guard, and soft nudges; shadow: log only "
            "without intervening (default: active, or from --config without --preset)"
        ),
    )
    p_srv.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host address for the API server (default: %(default)s)",
    )
    p_srv.add_argument(
        "--port",
        type=int,
        default=8081,
        help="TCP port to listen on (default: %(default)s)",
    )

    p_pull = sub.add_parser(
        "pull",
        parents=[common],
        help="Download and SHA-256 verify official pretrained preset weights from GitHub Releases",
    )
    p_pull.add_argument(
        "preset",
        nargs="?",
        default=None,
        help="Official preset name (e.g. 'qwen3-0.6b', 'qwen3.5-4b')",
    )
    p_pull.add_argument("--all", action="store_true", help="Pull all official presets")
    p_pull.add_argument("--list", action="store_true", help="List available official presets")
    p_pull.add_argument("--force", action="store_true", help="Re-download even if cached")
    p_pull.add_argument(
        "--cache-dir",
        default=None,
        help="Override preset cache directory (default: ~/.cache/commandkev/presets)",
    )

    p_gui = sub.add_parser(
        "gui",
        parents=[common],
        help="Run the local management GUI (/ui/) together with the /v1/kev/* API",
    )
    p_gui.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host address (default: %(default)s)",
    )
    p_gui.add_argument(
        "--port",
        type=int,
        default=8081,
        help="TCP port for the GUI (/ui/) and /v1/kev/* API (default: %(default)s)",
    )
    p_gui.add_argument(
        "--workspace",
        default="workspace",
        help="Workspace root for datasets/models/jobs (default: %(default)s)",
    )
    p_gui.add_argument(
        "--config", default=None, help="YAML ServeConfig (mode, timeout_ms, thresholds, ...)"
    )
    p_gui.add_argument(
        "--configs-dir",
        default=None,
        help=(
            "Training config presets dir (default ./configs if present, else the bundled "
            "package presets)"
        ),
    )
    p_gui.add_argument(
        "--presets-dir",
        default=None,
        help=(
            "Read-only pretrained model presets dir. When set it is searched first, then the "
            "`kev pull` cache (~/.cache/commandkev/presets); when unset, ./artifacts/presets "
            "then the cache"
        ),
    )
    p_gui.add_argument(
        "--model",
        default=None,
        help="Model id to serve at startup (workspace name or 'preset:<path>'); default: heuristic",
    )
    p_gui.add_argument(
        "--backend",
        choices=["auto", "mlx", "torch"],
        default="auto",
        help="Inference backend for --model (default: %(default)s)",
    )
    p_gui.add_argument(
        "--mode",
        choices=["active", "shadow"],
        default=None,
        help=(
            "active: apply span selection, guard, and soft nudges; shadow: log only "
            "without intervening (default: from --config, or active)"
        ),
    )
    p_gui.add_argument(
        "--allow-host",
        action="append",
        default=None,
        help="Extra Host header value accepted for mutating GUI requests (repeatable)",
    )
    p_gui.add_argument(
        "--max-upload-mb",
        type=float,
        default=64.0,
        help="Maximum upload size in MiB for GUI dataset/weight uploads (default: %(default)g)",
    )

    p_bn = sub.add_parser("bench", parents=[common], help="Benchmark p50/p95 inference latency")
    p_bn.add_argument("--config", default=None, help="YAML TrainConfig path")
    p_bn.add_argument("--weights", default=None, help="Optional model.safetensors path")
    p_bn.add_argument(
        "--backend",
        choices=["auto", "mlx", "torch", "heuristic"],
        default="auto",
        help="Backend to benchmark; heuristic ignores --weights (default: %(default)s)",
    )
    p_bn.add_argument(
        "--num-runs",
        type=int,
        default=20,
        help=(
            "Timed iterations each for score_spans and score_guard after 3 warmups "
            "(default: %(default)s)"
        ),
    )
    p_bn.add_argument(
        "--num-spans",
        type=int,
        default=16,
        help="Number of synthetic spans passed to each score_spans call (default: %(default)s)",
    )

    p_corp = sub.add_parser("corpus", help="Build and audit multi-language training corpora")
    corp_sub = p_corp.add_subparsers(dest="corpus_action", required=True)

    p_cb = corp_sub.add_parser(
        "build", parents=[common], help="Merge/collect Source A & Source B and write splits"
    )
    p_cb.add_argument(
        "--out-dir", required=True, help="Output directory for merged corpus & splits"
    )
    p_cb.add_argument(
        "--source-a-dir", default=None, help="Pre-extracted Source A dir (span.jsonl/guard.jsonl)"
    )
    p_cb.add_argument(
        "--source-b-dir", default=None, help="Pre-extracted Source B dir (span.jsonl/guard.jsonl)"
    )
    p_cb.add_argument(
        "--public-swe-dataset",
        default="SWE-bench/SWE-smith-trajectories",
        help=(
            "Hugging Face MIT/Apache-2.0 SWE dataset ID for Source A import when "
            "--source-a-dir is omitted (default: %(default)s)"
        ),
    )
    p_cb.add_argument(
        "--public-swe-resolved",
        type=int,
        default=0,
        help=(
            "Target resolved trajectories to import from --public-swe-dataset; "
            "ignored with --source-a-dir (default: %(default)s)"
        ),
    )
    p_cb.add_argument(
        "--public-swe-unresolved",
        type=int,
        default=0,
        help=(
            "Target unresolved trajectories to import from --public-swe-dataset; "
            "ignored with --source-a-dir (default: %(default)s)"
        ),
    )
    p_cb.add_argument(
        "--replay-repo",
        action="append",
        default=None,
        help="Replay spec 'lang:repo_name:repo_path:count' (repeatable)",
    )
    p_cb.add_argument(
        "--no-real-exec",
        action="store_true",
        help=(
            "Disable real tsc/cargo execution during --replay-repo and use "
            "structural replay only (default: real exec enabled)"
        ),
    )
    p_cb.add_argument(
        "--exclude-tasks-file",
        default=None,
        help=(
            "Newline-delimited or JSON file of benchmark task IDs to exclude and "
            "audit for zero leakage"
        ),
    )
    p_cb.add_argument(
        "--holdout-repo",
        action="append",
        default=None,
        help=(
            "Repository name to hold out entirely for unseen_repo_split test set "
            "(repeatable; default: auto-selected per language)"
        ),
    )
    p_cb.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for stratified and unseen-repo corpus splits (default: %(default)s)",
    )

    p_cs = corp_sub.add_parser(
        "stats", parents=[common], help="Audit quality gates & contamination of a built corpus"
    )
    p_cs.add_argument(
        "--corpus-dir", required=True, help="Directory containing all_span.jsonl/all_guard.jsonl"
    )
    p_cs.add_argument(
        "--exclude-tasks-file",
        default=None,
        help=("Newline-delimited or JSON file of benchmark task IDs to audit for contamination"),
    )

    # Wave 2 subcommands (doctor #31, daemon #32, init claude-code #33).
    from . import daemon
    from .data import samples as sample_traces
    from .doctor import cmd_doctor
    from .doctor import register_subparser as register_doctor
    from .integrations import claude_code

    register_doctor(sub, common).set_defaults(doctor_handler=cmd_doctor)
    sample_traces.register_subparser(sub, common).set_defaults(
        sample_traces_handler=sample_traces.cmd_sample_traces
    )
    daemon.register_subparsers(sub, common)
    p_init = sub.add_parser("init", help="Install and manage agent integrations")
    init_sub = p_init.add_subparsers(dest="init_target", required=True)
    claude_code.register_subparser(init_sub, common)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "extract": _cmd_extract,
        "train": _cmd_train,
        "calibrate": _cmd_calibrate,
        "eval": _cmd_eval,
        "serve": _cmd_serve,
        "pull": _cmd_pull,
        "gui": _cmd_gui,
        "bench": _cmd_bench,
        "corpus": _cmd_corpus,
    }
    try:
        handler = next(
            (
                getattr(args, attr)
                for attr in (
                    "daemon_handler",
                    "doctor_handler",
                    "init_handler",
                    "sample_traces_handler",
                )
                if getattr(args, attr, None) is not None
            ),
            None,
        )
        summary = handler(args) if handler is not None else handlers[args.subcommand](args)
    except MissingDependencyError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except tls.CertificateVerifyError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if isinstance(summary, CliResult):
        if getattr(args, "result_json", None):
            _write_result_json(args.result_json, summary.summary)
        # `kev sample-traces` writes its sample directly for the no-`--out` path and
        # returns an empty text on argument errors, so stdout must stay untouched.
        if summary.summary.get("command") == "sample-traces" and summary.text == "":
            return summary.exit_code
        if getattr(args, "json", False) or summary.text is None:
            print(json.dumps(summary.summary, indent=2, ensure_ascii=False))
        else:
            print(summary.text)
        return summary.exit_code
    if getattr(args, "result_json", None):
        _write_result_json(args.result_json, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
