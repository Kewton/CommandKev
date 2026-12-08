# Official Presets & Dataset Card (`commandkev-multilang-v0.1`)

Pretrained adapter & head weights (`schema_version: "0.1.1"`) are distributed as GitHub Release assets under [`v0.1.2`](https://github.com/Kewton/CommandKev/releases/tag/v0.1.2) and automatically downloaded with SHA-256 verification on first use (`kev serve --preset qwen3-0.6b` or `kev pull qwen3-0.6b`).

No raw training logs, proprietary source code, or pretrained backbone weights are redistributed in these packages.

---

## 1. Official Release Assets & SHA-256 Checksums

| Preset | Backbone (Apache-2.0) | Asset | Size | SHA-256 |
| :--- | :--- | :--- | :---: | :--- |
| **`qwen3-0.6b`** *(default)* | `Qwen/Qwen3-0.6B-Base` (`d=1024`) | `commandkev-multilang-v0.1-qwen3-0.6b.safetensors` | 896 KB | `68353c1e5bd013a9a23ec0c97f4da505cc469b85bffa5b454cc95fb087490276` |
| | | `commandkev-multilang-v0.1-qwen3-0.6b.head_meta.json` | 1.3 KB | `49c4bd11a0d06e095bce58eb57c14f3d7dbd4c6e2199363fcc3677069402e8c0` |
| **`qwen3.5-4b`** | `Qwen/Qwen3.5-4B-Base` (`d=2560`) | `commandkev-multilang-v0.1-qwen3.5-4b.safetensors` | 1.3 MB | `4ad9837aa39c2542cc40d26976e1d5ae10a0379f0849ad04e38eed317b4e6edb` |
| | | `commandkev-multilang-v0.1-qwen3.5-4b.head_meta.json` | 1.3 KB | `76bf2da0bf42d084f1d06d4d2d4b5e0694bcb78c05c564d2ed112cc4f28e7cf9` |

---

## 2. Training Corpus Summary (424 Sessions, 3 Languages, 112 Repositories)

| Source | License | Language | Sessions | Repositories | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Source A**: `SWE-bench/SWE-smith-trajectories` (`tool` split, Parquet) | **MIT** | Python | 300 (200 resolved / 100 unresolved) | 105 | Multi-turn agent trajectories (`bash`, `pytest`, `grep`, `str_replace_editor`), preferring `test_log` traces |
| **Source B**: Non-destructive Ephemeral Git Commit Replay (`git_replay.py`) | Project-owned / Clean-room | TypeScript | 58 | 2 | Independent TS repos (1 whole repo held out for unseen-repo evaluation) |
| **Source B**: Non-destructive Ephemeral Git Commit Replay (`git_replay.py`) | Project-owned / Clean-room | Rust | 46 | 3 | Independent Rust repos (1 whole repo held out for unseen-repo evaluation) |
| **Source B**: Non-destructive Ephemeral Git Commit Replay (`git_replay.py`) | Project-owned / Clean-room | Python | 20 | 2 | Independent Python repos |
| **Total** | **MIT / Clean-room** | **Py / TS / Rust** | **424** | **112** | **Span: 2,332 pos (71.05% Quiet Positives), 3,951 neg (75.45% Hard Negatives); Guard: 1,955 examples (323 repeat, 331 drift, 1,301 neg incl. 445 retest-after-edit)** |

---

## 3. Contamination & Hygiene Certification

- **SWE-bench Verified Exclusion (`excluded_overlap_count == 0`)**: All 500 `instance_id`s from `princeton-nlp/SWE-bench_Verified` were excluded prior to extraction and verified mechanically with `assert_no_excluded_tasks` across every split (`train`, `val`, `test`).
- **Path Anonymization (`local_path_leak_count == 0`)**: All local absolute home paths and ephemeral `/tmp/kev_replay_*` prefixes were stripped to `<repo_root>/...` and verified with `assert_no_local_paths`.
- **Non-Destructive Source Isolation**: All git replays ran inside ephemeral `/tmp/kev_replay_<uuid>` clones and were cleaned up immediately. Raw training datasets (`workspace/datasets/`) remain git-ignored and are not redistributed.

---

## 4. Hold-Out Offline Benchmarks

| Suite | Model | `Recall@1000` (`score_only`) | `Quiet Positives@1000` | `Span ECE` | `Guard F1` | `Guard FPR` | `Retest-After-Edit FPR` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Multi-Language Test (Py/TS/Rust)** | `HeuristicBackend` | `0.8667` | `0.7756` | `0.0551` | `0.0488` | `0.0000` | `0.0000` |
| **Multi-Language Test (Py/TS/Rust)** | `qwen3-0.6b` | **`0.8860`** | **`0.8547`** | `0.0615` | **`0.6387`** | **`0.0075`** | **`0.0000`** |
| **Multi-Language Test (Py/TS/Rust)** | `qwen3.5-4b` | **`0.8969`** | **`0.8570`** | `0.0705` | **`0.7660`** | `0.0522` | `0.0222` |
| **Unseen-Repo Hold-Out (3 Languages)** | `HeuristicBackend` | `0.9403` | `0.9227` | `0.0807` | `0.1835` | `0.0000` | `0.0000` |
| **Unseen-Repo Hold-Out (3 Languages)** | `qwen3-0.6b` | **`0.9726`** | **`0.9646`** | `0.1082` | **`0.8865`** | **`0.0235`** | **`0.0143`** |
| **Unseen-Repo Hold-Out (3 Languages)** | `qwen3.5-4b` | **`0.9677`** | **`0.9539`** | `0.1447` | **`0.7039`** | `0.1000` | `0.1143` |

---

## 5. License

Preset weights and metadata are released under the **Apache License, Version 2.0**. Users obtain the base pretrained backbones (`Qwen/Qwen3-0.6B-Base` or `Qwen/Qwen3.5-4B-Base`) directly from Hugging Face under their respective upstream licenses.
