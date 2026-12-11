"""GUI service layer: turns GUI actions into registry updates and `kev` CLI job chains."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import registry as reg
from .jobs import Job, JobManager, JobStep
from .registry import ConflictError, NotFoundError, RegistryError, Workspace

ModelUpdatedListener = Callable[[str, str], None]

KEV_ENDPOINTS: tuple[tuple[str, str, str], ...] = (
    ("POST", "/v1/kev/score_spans", "Score / select spans under a token budget"),
    ("POST", "/v1/kev/guard", "repeat_failure / scope_drift probabilities"),
    ("POST", "/v1/kev/sessions/{session_id}/events", "Update session coarse state & ledger"),
    ("DELETE", "/v1/kev/sessions/{session_id}", "Evict a session"),
    ("GET", "/v1/kev/health", "Backend status, mode, loaded heads, backbone_id"),
    ("GET", "/v1/kev/metrics", "Live telemetry: latency percentiles, fallbacks, guard triggers"),
)


def _exclude_file(target_dir: Path, task_ids: list[str] | None) -> list[str]:
    """Write exclude task IDs next to the dataset and return CLI args for them."""
    ids = sorted({t.strip() for t in (task_ids or []) if t and t.strip()})
    if not ids:
        return []
    path = target_dir / "exclude_tasks.txt"
    reg.atomic_write_text(path, "\n".join(ids) + "\n")
    return ["--exclude-tasks-file", str(path)]


class GuiService:
    """Coordinates the workspace registry, job manager, and serving state."""

    def __init__(self, workspace: Workspace, jobs: JobManager) -> None:
        self.ws = workspace
        self.jobs = jobs
        self._lock = threading.RLock()
        self._serving_model_id: str | None = None
        self._model_updated_listeners: list[ModelUpdatedListener] = []
        # Extra delete guard hook (e.g. the target of an in-flight serving switch).
        self.protected_model_ids: Callable[[], set[str]] = lambda: set()

    # ------------------------------------------------------------------ serving state

    @property
    def serving_model_id(self) -> str | None:
        with self._lock:
            return self._serving_model_id

    def set_serving_model_id(self, model_id: str | None) -> None:
        with self._lock:
            self._serving_model_id = model_id

    def add_model_updated_listener(self, listener: ModelUpdatedListener) -> None:
        """Register `listener(model_id, event)`; used to hot-reload a re-calibrated serving model."""
        self._model_updated_listeners.append(listener)

    def _notify_model_updated(self, model_id: str, event: str) -> None:
        for listener in list(self._model_updated_listeners):
            listener(model_id, event)

    # ------------------------------------------------------------------ datasets

    def _dataset_on_finish(self, ds_dir: Path) -> Callable[[Job], None]:
        def _hook(job: Job) -> None:
            if not ds_dir.is_dir():
                return
            status = "ready" if job.state == "succeeded" else job.state
            reg.update_manifest(ds_dir, status=status, job_id=job.id, finished_at=job.finished_at)

        return _hook

    def create_synthetic_dataset(
        self,
        name: str,
        *,
        num_tasks: int = 24,
        seed: int = 42,
        val_ratio: float = 0.25,
        group_key: str = "task_id",
        exclude_task_ids: list[str] | None = None,
    ) -> Job:
        self._check_extract_params(num_tasks=num_tasks, val_ratio=val_ratio, group_key=group_key)
        params = {
            "num_tasks": num_tasks,
            "seed": seed,
            "val_ratio": val_ratio,
            "group_key": group_key,
        }
        ds_dir = reg.create_dataset_dir(self.ws, name, source="synthetic", params=params)
        argv = [
            "extract",
            "--synthetic",
            str(num_tasks),
            "--out-dir",
            str(ds_dir),
            "--val-ratio",
            str(val_ratio),
            "--group-key",
            group_key,
            "--seed",
            str(seed),
            *_exclude_file(ds_dir, exclude_task_ids),
        ]
        return self.jobs.submit(
            kind="dataset.synthetic",
            title=f"Generate synthetic dataset '{name}'",
            steps=[JobStep("extract", argv)],
            exclusive=False,
            target={"dataset": name},
            on_finish=self._dataset_on_finish(ds_dir),
        )

    def create_dataset_from_traces(
        self,
        name: str,
        data: bytes,
        *,
        seed: int = 42,
        val_ratio: float = 0.25,
        group_key: str = "task_id",
        exclude_task_ids: list[str] | None = None,
    ) -> Job:
        self._check_extract_params(num_tasks=1, val_ratio=val_ratio, group_key=group_key)
        n_records = reg.validate_traces_jsonl(data)
        params = {
            "records": n_records,
            "seed": seed,
            "val_ratio": val_ratio,
            "group_key": group_key,
        }
        ds_dir = reg.create_dataset_dir(self.ws, name, source="traces", params=params)
        traces_path = ds_dir / "traces.jsonl"
        traces_path.write_bytes(data)
        argv = [
            "extract",
            "--traces",
            str(traces_path),
            "--out-dir",
            str(ds_dir),
            "--val-ratio",
            str(val_ratio),
            "--group-key",
            group_key,
            "--seed",
            str(seed),
            *_exclude_file(ds_dir, exclude_task_ids),
        ]
        return self.jobs.submit(
            kind="dataset.traces",
            title=f"Extract dataset '{name}' from uploaded traces",
            steps=[JobStep("extract", argv)],
            exclusive=False,
            target={"dataset": name},
            on_finish=self._dataset_on_finish(ds_dir),
        )

    def build_public_corpus(
        self,
        name: str,
        *,
        dataset_id: str = "SWE-bench/SWE-smith-trajectories",
        resolved: int = 0,
        unresolved: int = 0,
        holdout_repos: list[str] | None = None,
        seed: int = 42,
        exclude_task_ids: list[str] | None = None,
    ) -> Job:
        """`kev corpus build` from the public SWE corpus (git replay is CLI-only by design)."""
        if resolved < 0 or unresolved < 0 or resolved + unresolved == 0:
            raise RegistryError("resolved + unresolved must be a positive number of tasks")
        if not dataset_id or any(c.isspace() for c in dataset_id):
            raise RegistryError("Invalid public dataset id")
        params = {
            "dataset_id": dataset_id,
            "resolved": resolved,
            "unresolved": unresolved,
            "holdout_repos": holdout_repos or [],
            "seed": seed,
        }
        ds_dir = reg.create_dataset_dir(self.ws, name, source="public_swe", params=params)
        argv = [
            "corpus",
            "build",
            "--out-dir",
            str(ds_dir),
            "--public-swe-dataset",
            dataset_id,
            "--public-swe-resolved",
            str(resolved),
            "--public-swe-unresolved",
            str(unresolved),
            "--seed",
            str(seed),
            *_exclude_file(ds_dir, exclude_task_ids),
        ]
        for repo in holdout_repos or []:
            argv += ["--holdout-repo", repo]
        return self.jobs.submit(
            kind="dataset.corpus",
            title=f"Build public SWE corpus '{name}'",
            steps=[JobStep("corpus build", argv)],
            exclusive=False,
            target={"dataset": name},
            on_finish=self._dataset_on_finish(ds_dir),
        )

    @staticmethod
    def _check_extract_params(*, num_tasks: int, val_ratio: float, group_key: str) -> None:
        if num_tasks < 1 or num_tasks > 100_000:
            raise RegistryError("num_tasks must be between 1 and 100000")
        if not 0.0 < val_ratio < 1.0:
            raise RegistryError("val_ratio must be in (0, 1)")
        if group_key not in ("task_id", "repo"):
            raise RegistryError("group_key must be 'task_id' or 'repo'")

    def delete_dataset(self, name: str) -> None:
        for job in self.jobs.list_jobs():
            if job.get("state") in ("queued", "running") and (
                (job.get("target") or {}).get("dataset") == name
            ):
                raise ConflictError(f"Dataset '{name}' is used by active job {job['id']}")
        reg.delete_dataset(self.ws, name)

    # ------------------------------------------------------------------ official presets

    def list_official_presets(self) -> list[dict[str, Any]]:
        from .. import presets

        search_dirs = reg.preset_search_dirs(self.ws)
        out: list[dict[str, Any]] = []
        for spec in presets.list_presets():
            found = presets.find_verified_preset(spec, search_dirs)
            out.append(
                {
                    "name": spec.name,
                    "model_id": f"{reg.PRESET_PREFIX}{spec.full_id}",
                    "full_id": spec.full_id,
                    "backbone_id": spec.backbone_id,
                    "description": spec.description,
                    "downloaded": found is not None,
                    "local_path": str(found) if found is not None else None,
                }
            )
        return out

    def pull_official_preset(self, name: str) -> Job:
        from .. import presets

        try:
            spec = presets.lookup_preset(name)
        except presets.PresetNotFoundError as exc:
            raise NotFoundError(str(exc)) from exc
        if self.ws.presets_cache_dir is None:
            raise ConflictError("No preset cache directory configured; cannot pull")
        with self._lock:
            active = any(
                job.get("state") in ("queued", "running")
                and (job.get("target") or {}).get("preset") == spec.name
                for job in self.jobs.list_jobs()
            )
            if active:
                raise ConflictError(f"Preset '{spec.name}' is already being pulled")
            return self.jobs.submit(
                kind="preset.pull",
                title=f"Pull official preset '{spec.name}'",
                steps=[
                    JobStep(
                        "pull",
                        ["pull", spec.name, "--cache-dir", str(self.ws.presets_cache_dir)],
                    )
                ],
                exclusive=False,
                target={"preset": spec.name},
            )

    # ------------------------------------------------------------------ models

    def _feature_cache(self, dataset: str, split: str, cfg: Any) -> str:
        return str(
            self.ws.feature_cache_path(
                dataset,
                split,
                cfg.backbone.backbone_id,
                cfg.backbone.max_tokens,
                cfg.backbone.truncation_strategy,
            )
        )

    def _result_writer(self, model_dir: Path, filename: str, model_id: str, event: str) -> Any:
        def _hook(result: dict[str, Any]) -> None:
            reg.atomic_write_json(model_dir / filename, result)
            self._notify_model_updated(model_id, event)

        return _hook

    def _model_on_finish(self, model_dir: Path, *, set_status: bool) -> Callable[[Job], None]:
        def _hook(job: Job) -> None:
            if not model_dir.is_dir():
                return
            updates: dict[str, Any] = {"last_job_id": job.id}
            if set_status:
                updates["status"] = "ready" if job.state == "succeeded" else job.state
                updates["finished_at"] = job.finished_at
            reg.update_manifest(model_dir, **updates)

        return _hook

    def _eval_steps(
        self,
        model_id: str,
        model_dir: Path,
        *,
        cfg_path: Path,
        data_dir: Path,
        cache: str,
        calibrate: bool,
        evaluate: bool,
        eval_split: str,
        budget: int,
        backend: str,
    ) -> list[JobStep]:
        weights = str(model_dir / "model.safetensors")
        common = [
            "--weights",
            weights,
            "--config",
            str(cfg_path),
            "--data-dir",
            str(data_dir),
            "--backend",
            backend,
            "--feature-cache",
            cache,
        ]
        steps: list[JobStep] = []
        if calibrate:
            steps.append(
                JobStep(
                    "calibrate",
                    ["calibrate", *common],  # temperatures are fitted on `val`
                    on_success=self._result_writer(
                        model_dir, "calibration.json", model_id, "calibrated"
                    ),
                )
            )
        if evaluate:
            steps.append(
                JobStep(
                    "eval",
                    ["eval", *common, "--eval-split", eval_split, "--budget", str(budget)],
                    on_success=self._result_writer(model_dir, "eval.json", model_id, "evaluated"),
                )
            )
        return steps

    def _check_eval_options(self, eval_split: str, budget: int) -> None:
        if eval_split not in ("val", "test"):
            raise RegistryError("eval_split must be 'val' or 'test'")
        if budget < 1:
            raise RegistryError("budget must be positive")

    def start_training(
        self,
        model_name: str,
        *,
        dataset: str,
        split: str = reg.FLAT_SPLIT,
        preset: str,
        overrides: dict[str, Any] | None = None,
        calibrate_after: bool = True,
        eval_after: bool = True,
        eval_split: str = "val",
        budget: int = 500,
    ) -> Job:
        self._check_eval_options(eval_split, budget)
        data_dir = reg.resolve_dataset_split_dir(self.ws, dataset, split)
        cfg = reg.build_train_config(self.ws, preset, overrides)
        model_dir = reg.create_model_dir(
            self.ws,
            model_name,
            manifest={
                "name": model_name,
                "dataset": dataset,
                "split": split,
                "preset": preset,
                "overrides": overrides or {},
                "status": "training",
            },
        )
        cfg_path = model_dir / "config.yaml"
        reg.atomic_write_text(cfg_path, reg.dump_train_config(cfg))
        cache = self._feature_cache(dataset, split, cfg)
        backend = cfg.training.backend

        steps = [
            JobStep(
                "train",
                [
                    "train",
                    "--config",
                    str(cfg_path),
                    "--data-dir",
                    str(data_dir),
                    "--out-dir",
                    str(model_dir),
                    "--feature-cache",
                    cache,
                ],
                on_success=self._result_writer(
                    model_dir, "train_result.json", model_name, "trained"
                ),
            ),
            *self._eval_steps(
                model_name,
                model_dir,
                cfg_path=cfg_path,
                data_dir=data_dir,
                cache=cache,
                calibrate=calibrate_after,
                evaluate=eval_after,
                eval_split=eval_split,
                budget=budget,
                backend=backend,
            ),
        ]
        return self.jobs.submit(
            kind="train",
            title=f"Train model '{model_name}' on {dataset}/{split}",
            steps=steps,
            exclusive=True,
            target={"model": model_name, "dataset": dataset, "split": split},
            on_finish=self._model_on_finish(model_dir, set_status=True),
        )

    def _editable_model(self, model_id: str) -> tuple[Path, Path, Any]:
        model_dir, read_only = reg.resolve_model_dir(self.ws, model_id)
        if read_only:
            raise ConflictError(f"Preset model is read-only: {model_id}")
        cfg_path = model_dir / "config.yaml"
        if not (model_dir / "model.safetensors").is_file():
            raise ConflictError(f"Model '{model_id}' has no trained weights yet")
        if not cfg_path.is_file():
            raise ConflictError(
                f"Model '{model_id}' has no training config; assign a matching preset first "
                "(POST /ui/api/models/<id>/config)"
            )
        if self._model_busy(model_id):
            raise ConflictError(f"Model '{model_id}' is used by an active job")
        from ..config import load_train_config

        return model_dir, cfg_path, load_train_config(cfg_path)

    def _model_busy(self, model_id: str) -> bool:
        return any(
            job.get("state") in ("queued", "running")
            and (job.get("target") or {}).get("model") == model_id
            for job in self.jobs.list_jobs()
        )

    def start_model_eval(
        self,
        model_id: str,
        *,
        dataset: str,
        split: str = reg.FLAT_SPLIT,
        calibrate: bool = False,
        evaluate: bool = True,
        eval_split: str = "val",
        budget: int = 500,
    ) -> Job:
        if not (calibrate or evaluate):
            raise RegistryError("Nothing to do: enable calibrate and/or evaluate")
        self._check_eval_options(eval_split, budget)
        model_dir, cfg_path, cfg = self._editable_model(model_id)
        data_dir = reg.resolve_dataset_split_dir(self.ws, dataset, split)
        steps = self._eval_steps(
            model_id,
            model_dir,
            cfg_path=cfg_path,
            data_dir=data_dir,
            cache=self._feature_cache(dataset, split, cfg),
            calibrate=calibrate,
            evaluate=evaluate,
            eval_split=eval_split,
            budget=budget,
            backend=cfg.training.backend,
        )
        label = " + ".join(s.name for s in steps)
        return self.jobs.submit(
            kind="model.eval",
            title=f"{label} '{model_id}' on {dataset}/{split}",
            steps=steps,
            exclusive=True,
            target={"model": model_id, "dataset": dataset, "split": split},
            on_finish=self._model_on_finish(model_dir, set_status=False),
        )

    def start_model_bench(self, model_id: str, *, num_runs: int = 20, num_spans: int = 16) -> Job:
        if not (1 <= num_runs <= 10_000 and 1 <= num_spans <= 1024):
            raise RegistryError("num_runs must be 1-10000 and num_spans 1-1024")
        model_dir, cfg_path, cfg = self._editable_model(model_id)
        argv = [
            "bench",
            "--config",
            str(cfg_path),
            "--weights",
            str(model_dir / "model.safetensors"),
            "--backend",
            cfg.training.backend,
            "--num-runs",
            str(num_runs),
            "--num-spans",
            str(num_spans),
        ]
        return self.jobs.submit(
            kind="model.bench",
            title=f"Benchmark '{model_id}'",
            steps=[
                JobStep(
                    "bench",
                    argv,
                    on_success=self._result_writer(model_dir, "bench.json", model_id, "benched"),
                )
            ],
            exclusive=True,
            target={"model": model_id},
            on_finish=self._model_on_finish(model_dir, set_status=False),
        )

    def delete_model(self, model_id: str) -> None:
        if model_id == self.serving_model_id or model_id in self.protected_model_ids():
            raise ConflictError(
                f"Model '{model_id}' is currently serving; switch to another model first"
            )
        if self._model_busy(model_id):
            raise ConflictError(f"Model '{model_id}' is used by an active job")
        reg.delete_model(self.ws, model_id)

    # ------------------------------------------------------------------ endpoints

    @staticmethod
    def endpoints(base_url: str) -> list[dict[str, str]]:
        base = base_url.rstrip("/")
        return [
            {"method": m, "path": p, "url": f"{base}{p}", "description": d}
            for m, p, d in KEV_ENDPOINTS
        ]
