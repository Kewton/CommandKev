"""Unit tests for the GUI workspace registry (datasets, models, presets, path safety)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from commandkev.gui import registry as reg
from commandkev.gui.registry import ConflictError, NotFoundError, RegistryError, Workspace

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_jsonl(path: Path, n: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"i": i}) + "\n" for i in range(n)), encoding="utf-8")


@pytest.fixture
def ws(tmp_path: Path) -> Workspace:
    return Workspace.create(
        tmp_path / "workspace",
        configs_dir=REPO_ROOT / "configs",
        presets_dir=tmp_path / "presets",
    )


class TestNamesAndPaths:
    @pytest.mark.parametrize("name", ["ds1", "my-data_v0.1", "A"])
    def test_valid_names(self, name: str) -> None:
        assert reg.validate_name(name) == name

    @pytest.mark.parametrize("name", ["", "../x", "a/b", ".hidden", "a b", "x" * 65, "-x"])
    def test_invalid_names(self, name: str) -> None:
        with pytest.raises(RegistryError):
            reg.validate_name(name)

    def test_ensure_within_rejects_escape(self, tmp_path: Path) -> None:
        base = tmp_path / "base"
        base.mkdir()
        assert reg.ensure_within(base, base / "a") == (base / "a").resolve()
        with pytest.raises(RegistryError):
            reg.ensure_within(base, base / ".." / "other")

    def test_ensure_within_rejects_symlink_escape(self, tmp_path: Path) -> None:
        base = tmp_path / "base"
        base.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        (base / "link").symlink_to(outside)
        with pytest.raises(RegistryError):
            reg.ensure_within(base, base / "link")

    def test_feature_cache_path_is_keyed_and_contained(self, ws: Workspace) -> None:
        p1 = ws.feature_cache_path("ds", ".", "Qwen/Qwen3-0.6B-Base", 256, "head_tail")
        p2 = ws.feature_cache_path("ds", ".", "Qwen/Qwen3-0.6B-Base", 512, "head_tail")
        assert p1 != p2
        assert p1.parent == ws.cache_dir.resolve()
        assert "/" not in p1.name and p1.suffix == ".npz"


class TestDatasets:
    def test_flat_layout(self, ws: Workspace) -> None:
        d = ws.datasets_dir / "flat1"
        for f, n in [("span_train", 3), ("span_val", 1), ("guard_train", 2), ("guard_val", 1)]:
            _write_jsonl(d / f"{f}.jsonl", n)
        info = reg.describe_dataset(ws, "flat1")
        assert info["layout"] == "flat"
        assert info["splits"] == [
            {
                "split": ".",
                "counts": {"span_train": 3, "span_val": 1, "guard_train": 2, "guard_val": 1},
            }
        ]
        assert reg.resolve_dataset_split_dir(ws, "flat1", ".") == d.resolve()
        rows = reg.preview_dataset(ws, "flat1", file="span_train", limit=2)
        assert rows == [{"i": 0}, {"i": 1}]

    def test_corpus_layout(self, ws: Workspace) -> None:
        d = ws.datasets_dir / "corp"
        _write_jsonl(d / "all_span.jsonl", 10)
        _write_jsonl(d / "all_guard.jsonl", 4)
        for split_dir in reg.CORPUS_SPLITS:
            for kind in ("train", "val", "test"):
                _write_jsonl(d / split_dir / f"span_{kind}.jsonl", 2)
                _write_jsonl(d / split_dir / f"guard_{kind}.jsonl", 1)
        (d / "unseen_repo_split" / "holdout_repos.json").write_text('["r1"]', encoding="utf-8")

        info = reg.describe_dataset(ws, "corp")
        assert info["layout"] == "corpus"
        assert [s["split"] for s in info["splits"]] == list(reg.CORPUS_SPLITS)
        assert info["splits"][0]["counts"]["span_test"] == 2
        assert info["all_counts"] == {"all_span": 10, "all_guard": 4}
        assert info["holdout_repos"] == ["r1"]

        assert reg.resolve_dataset_split_dir(ws, "corp", "unseen_repo_split").name == (
            "unseen_repo_split"
        )
        with pytest.raises(RegistryError):
            reg.resolve_dataset_split_dir(ws, "corp", ".")
        with pytest.raises(RegistryError):
            reg.resolve_dataset_split_dir(ws, "corp", "../corp")
        assert len(reg.preview_dataset(ws, "corp", file="all_span", limit=3)) == 3

    def test_preview_rejects_unknown_file(self, ws: Workspace) -> None:
        _write_jsonl(ws.datasets_dir / "d" / "span_train.jsonl", 1)
        with pytest.raises(RegistryError):
            reg.preview_dataset(ws, "d", file="../../etc/passwd")

    def test_create_and_delete(self, ws: Workspace) -> None:
        d = reg.create_dataset_dir(ws, "new", source="synthetic", params={"n": 1})
        assert reg.read_json(d / "manifest.json")["status"] == "pending"
        with pytest.raises(ConflictError):
            reg.create_dataset_dir(ws, "new", source="synthetic", params={})
        assert [x["name"] for x in reg.list_datasets(ws)] == ["new"]
        reg.delete_dataset(ws, "new")
        with pytest.raises(NotFoundError):
            reg.describe_dataset(ws, "new")

    def test_validate_traces_jsonl(self) -> None:
        assert reg.validate_traces_jsonl(b'{"a":1}\n\n{"b":2}\n') == 2
        with pytest.raises(RegistryError):
            reg.validate_traces_jsonl(b"not json\n")
        with pytest.raises(RegistryError):
            reg.validate_traces_jsonl(b"[1,2]\n")
        with pytest.raises(RegistryError):
            reg.validate_traces_jsonl(b"\n")


class TestModels:
    def _make_model(self, d: Path, temperature: float = 1.0) -> None:
        d.mkdir(parents=True, exist_ok=True)
        (d / "model.safetensors").write_bytes(b"x")
        meta = {
            "backbone_id": "dummy-hash-64",
            "backbone_hidden_size": 64,
            "hidden_size": 64,
            "heads": {"guard": {"temperature": [temperature, 1.0]}, "span_scorer": {}},
        }
        (d / "model.head_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    def test_workspace_and_preset_models(self, ws: Workspace) -> None:
        self._make_model(ws.models_dir / "m1")
        (ws.models_dir / "m1" / "eval.json").write_text(
            json.dumps({"span": {"recall_at_budget": 0.9}, "guard": {"f1": 0.8}, "n": 3}),
            encoding="utf-8",
        )
        assert ws.presets_dir is not None
        self._make_model(ws.presets_dir / "pack" / "qwen3-0.6b", temperature=0.5)

        models = {m["id"]: m for m in reg.list_models(ws)}
        assert set(models) == {"m1", "preset:pack/qwen3-0.6b"}
        m1 = models["m1"]
        assert m1["read_only"] is False and m1["calibrated"] is False
        assert m1["heads"] == ["guard", "span_scorer"]
        assert m1["metrics"] == {"span.recall_at_budget": 0.9, "guard.f1": 0.8}
        preset = models["preset:pack/qwen3-0.6b"]
        assert preset["read_only"] is True and preset["calibrated"] is True

        detail = reg.describe_model(ws, "preset:pack/qwen3-0.6b")
        assert detail["head_meta"]["backbone_id"] == "dummy-hash-64"

        with pytest.raises(ConflictError):
            reg.delete_model(ws, "preset:pack/qwen3-0.6b")
        reg.delete_model(ws, "m1")
        assert [m["id"] for m in reg.list_models(ws)] == ["preset:pack/qwen3-0.6b"]

    @pytest.mark.parametrize("model_id", ["preset:../x", "preset:", "preset:a/../../b", "../m"])
    def test_invalid_model_ids(self, ws: Workspace, model_id: str) -> None:
        with pytest.raises(RegistryError):
            reg.resolve_model_dir(ws, model_id)


class TestConfigPresets:
    def test_list_presets_classifies(self, ws: Workspace) -> None:
        presets = {p["name"]: p for p in reg.list_config_presets(ws)}
        assert presets["train_default.yaml"]["kind"] == "train"
        assert presets["serve_default.yaml"]["kind"] == "serve"

    def test_build_train_config_applies_overrides(self, ws: Workspace) -> None:
        cfg = reg.build_train_config(
            ws, "train_default.yaml", {"epochs": 2, "learning_rate": 1e-3, "backend": "torch"}
        )
        assert cfg.training.epochs == 2
        assert cfg.training.learning_rate == pytest.approx(1e-3)
        text = reg.dump_train_config(cfg)
        assert "epochs: 2" in text

    def test_build_train_config_rejects_bad_input(self, ws: Workspace) -> None:
        with pytest.raises(RegistryError):
            reg.build_train_config(ws, "train_default.yaml", {"backbone": "x"})
        with pytest.raises(RegistryError):
            reg.build_train_config(ws, "train_default.yaml", {"epochs": 0})
        with pytest.raises(RegistryError):
            reg.build_train_config(ws, "serve_default.yaml", {})
        with pytest.raises(RegistryError):
            reg.resolve_config_preset(ws, "../pyproject.toml")
        with pytest.raises(NotFoundError):
            reg.resolve_config_preset(ws, "missing.yaml")
