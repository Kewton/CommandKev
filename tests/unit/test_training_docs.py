"""Keep the training docs, Colab docs and README consistent (Issue #62).

The sources of truth are the files themselves: the JA/EN pairs must exist, link
each other and share a heading skeleton; the README must point 3 environments x
GUI / CLI at absolute URLs that resolve; every documented command must parse
with ``build_parser()`` (including backslash continuations and
``python -m commandkev.cli``); and trained weights must use a generated
``serve_config.yaml`` rather than an official-preset / heuristic YAML.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import pytest

from commandkev.cli import build_parser

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = REPO_ROOT / "docs"
README = REPO_ROOT / "README.md"
COLAB_INDEX = DOCS_DIR / "colab_training.md"
COLAB_URL = (
    "https://colab.research.google.com/github/Kewton/CommandKev/blob/main/"
    "notebooks/colab_quickstart.ipynb"
)
BLOB_BASE = "https://github.com/Kewton/CommandKev/blob/main/"

TRAINING = {lang: DOCS_DIR / f"training.{lang}.md" for lang in ("ja", "en")}
COLAB = {lang: DOCS_DIR / f"colab_training.{lang}.md" for lang in ("ja", "en")}

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
FENCE_RE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
LINK_RE = re.compile(r"\]\(\s*<?([^)\s>]+)>?")
COMMAND_RE = re.compile(
    r"(?<![\w/.-])(?P<prefix>python\s+-m\s+commandkev\.cli|kev)\s+"
    r"(?P<sub>[A-Za-z][\w-]*)(?P<rest>.*)"
)
SEPARATOR_RE = re.compile(r"&&|\|\||;|\|")
TRAILING_COMMENT_RE = re.compile(r"\s+#.*$")
PLACEHOLDER_RE = re.compile(r"<[^>\s]+>|\.\.\.")
WEIGHT_COMMAND_RE = re.compile(
    r"^\s*(?:kev|python\s+-m\s+commandkev\.cli)\s+(?:serve|up)\b.*--weights\b.*$"
)
PROHIBITED_SERVE_CONFIGS = ("serve_default.yaml", "serve_qwen3_0.6b.yaml")


def _headings(text: str) -> list[tuple[int, str]]:
    headings: list[tuple[int, str]] = []
    in_fence = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        match = HEADING_RE.match(line)
        if match is not None:
            headings.append((len(match.group(1)), match.group(2).strip()))
    return headings


def _code_blocks(text: str) -> list[str]:
    return FENCE_RE.findall(text)


def _section(text: str, prefix: str) -> str:
    lines = text.splitlines()
    start: int | None = None
    in_fence = False
    for index, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        match = HEADING_RE.match(line)
        if match is None:
            continue
        level = len(match.group(1))
        title = match.group(2).strip()
        if start is None:
            if level == 2 and title.startswith(prefix):
                start = index
            continue
        if level <= 2:
            return "\n".join(lines[start:index])
    assert start is not None, f"missing level-2 section starting with {prefix!r}"
    return "\n".join(lines[start:])


def _repository_targets(text: str) -> list[str]:
    return [target for target in LINK_RE.findall(text) if target.startswith(BLOB_BASE)]


def _logical_lines(block: str) -> list[str]:
    return re.sub(r"\\\n\s*", " ", block).splitlines()


def _commands_in_text(text: str) -> list[list[str]]:
    """Return argv (without ``kev`` / ``python -m commandkev.cli``) for each command."""
    commands: list[list[str]] = []
    for block in _code_blocks(text):
        for line in _logical_lines(block):
            for segment in SEPARATOR_RE.split(line):
                statement = TRAILING_COMMENT_RE.sub("", segment).strip()
                if not statement or statement.startswith("#") or statement.startswith("%%"):
                    continue
                match = COMMAND_RE.search(statement)
                if match is None:
                    continue
                try:
                    rest = shlex.split(match.group("rest"))
                except ValueError:
                    rest = match.group("rest").split()
                tokens = [match.group("sub"), *rest]
                if any(PLACEHOLDER_RE.search(token) for token in tokens):
                    continue
                commands.append(tokens)
    return commands


def _command_offenders(paths: list[Path]) -> tuple[list[str], int]:
    parser = build_parser()
    offenders: list[str] = []
    checked = 0
    for path in paths:
        for tokens in _commands_in_text(path.read_text(encoding="utf-8")):
            if tokens[0] in {"--help", "-h"}:
                continue
            checked += 1
            try:
                parser.parse_args(tokens)
            except SystemExit as exc:
                offenders.append(f"{path.name}: {' '.join(tokens)} (exit {exc.code})")
    return offenders, checked


@pytest.mark.parametrize("pair", [TRAINING, COLAB], ids=["training", "colab"])
def test_doc_pair_exists_and_links_each_other(pair: dict[str, Path]) -> None:
    for path in pair.values():
        assert path.is_file(), path
    ja = pair["ja"].read_text(encoding="utf-8")
    en = pair["en"].read_text(encoding="utf-8")
    assert pair["en"].name in ja
    assert pair["ja"].name in en


def test_colab_index_links_both_languages() -> None:
    text = COLAB_INDEX.read_text(encoding="utf-8")
    assert "colab_training.ja.md" in text
    assert "colab_training.en.md" in text
    assert COLAB_URL in text
    assert "## 日本語" in text
    assert "## English" in text


@pytest.mark.parametrize("pair", [TRAINING, COLAB], ids=["training", "colab"])
def test_pair_heading_skeletons_match(pair: dict[str, Path]) -> None:
    ja = _headings(pair["ja"].read_text(encoding="utf-8"))
    en = _headings(pair["en"].read_text(encoding="utf-8"))
    assert len(ja) == len(en), f"{pair['ja'].name} / {pair['en'].name} heading counts differ"
    assert [level for level, _ in ja] == [level for level, _ in en]


def test_readme_training_section_covers_three_environments_and_both_operations() -> None:
    section = _section(README.read_text(encoding="utf-8"), "Training & Advanced CLI")

    assert "| Environment | GUI | CLI |" in section
    for environment in ("Mac (Apple Silicon, MLX)", "NVIDIA GPU", "Google Colab"):
        assert environment in section, environment
    assert "--synthetic" in section
    assert "commandkev[train]" in section
    assert "<version>" in section
    assert "Google Drive" in section
    assert "repo_stratified_task_split" in section
    assert "Import weights" in section

    expected = {
        BLOB_BASE + "docs/training.ja.md",
        BLOB_BASE + "docs/training.en.md",
        BLOB_BASE + "docs/colab_training.md",
        BLOB_BASE + "docs/colab_training.ja.md",
        BLOB_BASE + "docs/colab_training.en.md",
    }
    targets = set(_repository_targets(section))
    assert expected <= targets
    for target in expected:
        assert (REPO_ROOT / target[len(BLOB_BASE) :]).is_file(), target


def test_readme_minimal_example_uses_the_auto_backend() -> None:
    section = _section(README.read_text(encoding="utf-8"), "Training & Advanced CLI")
    commands = _commands_in_text(section)
    assert commands
    backend_commands = [tokens for tokens in commands if "--backend" in tokens]
    assert backend_commands
    for tokens in backend_commands:
        assert tokens[tokens.index("--backend") + 1] == "auto", tokens


def test_documented_commands_parse_across_all_docs() -> None:
    paths = [README, *TRAINING.values(), *COLAB.values(), COLAB_INDEX]
    offenders, checked = _command_offenders(paths)
    assert checked > 20, f"only {checked} commands found"
    assert offenders == [], offenders


def test_command_validator_handles_continuations_and_python_module() -> None:
    sample = (
        "```bash\n"
        "kev train \\\n"
        "  --data-dir data \\\n"
        "  --out-dir run\n"
        "python -m commandkev.cli eval --weights w --data-dir data\n"
        "```\n"
    )
    commands = _commands_in_text(sample)
    assert commands == [
        ["train", "--data-dir", "data", "--out-dir", "run"],
        ["eval", "--weights", "w", "--data-dir", "data"],
    ]


@pytest.mark.parametrize(
    "path", [README, *TRAINING.values(), *COLAB.values()], ids=lambda item: item.name
)
def test_trained_weight_commands_use_a_generated_serve_config(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    commands = [
        line.strip()
        for block in _code_blocks(text)
        for line in _logical_lines(block)
        if WEIGHT_COMMAND_RE.match(line)
    ]
    if path != README:
        assert commands, f"{path.name} documents no kev serve / kev up --weights command"
    for line in commands:
        for prohibited in PROHIBITED_SERVE_CONFIGS:
            assert prohibited not in line, f"{path.name}: {line}"
        assert "serve_config.yaml" in line, f"{path.name}: {line}"


@pytest.mark.parametrize("path", list(TRAINING.values()), ids=lambda item: item.name)
def test_training_docs_show_sample_traces(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert "kev sample-traces --out" in text, path.name
    assert "kev extract --traces" in text, path.name


def test_commandinfer_guide_uses_a_generated_serve_config() -> None:
    text = (DOCS_DIR / "commandinfer_integration.md").read_text(encoding="utf-8")
    assert "${KEV_CONFIG:-/workspace/kev/serve_config.yaml}" in text
    assert "training.ja.md" in text


@pytest.mark.parametrize("path", [*TRAINING.values(), *COLAB.values()], ids=lambda item: item.name)
def test_serve_config_distinction_is_documented(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert "serve_default.yaml" in text
    assert "serve_qwen3_0.6b.yaml" in text
    assert "max_tokens" in text
    assert re.search(r"max_tokens[^\n]*128[^\n]*256", text), path.name
    lowered = text.lower()
    assert "load" in lowered or "読み込み" in text
    assert "silently" in lowered or "黙って" in text


@pytest.mark.parametrize("path", [*TRAINING.values(), *COLAB.values()], ids=lambda item: item.name)
def test_docs_guide_corpus_split_directories(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert "repo_stratified_task_split" in text
    assert "unseen_repo_split" in text
    assert re.search(r"--data-dir[^\n`]*repo_stratified_task_split", text), path.name
    assert "0 件" in text or "zero examples" in text


@pytest.mark.parametrize("path", list(TRAINING.values()), ids=lambda item: item.name)
def test_comparison_uses_training_yaml_and_a_preset_yaml(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    commands = [
        line.strip()
        for block in _code_blocks(text)
        for line in _logical_lines(block)
        if re.match(r"^\s*kev eval\b", line)
    ]
    assert any(
        "trained_eval.json" in line and "preset_qwen3_0.6b.yaml" in line for line in commands
    )
    assert any("preset_eval.json" in line and "eval_preset.yaml" in line for line in commands)
    assert "--eval-split test" in text
    for field in ("max_tokens", "truncation_strategy", "micro_batch_size"):
        assert field in text


@pytest.mark.parametrize("path", list(COLAB.values()), ids=lambda item: item.name)
def test_colab_environment_variables_are_set_in_python(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    code = "\n".join(_code_blocks(text))
    assert "os.environ[" in text
    assert 'os.environ["RUN_DIR"]' in text
    assert 'os.environ["KEV_DRIVE_ROOT"]' in text
    assert "export KEV_DRIVE_ROOT" not in code
    assert "export RUN_DIR" not in code
    assert "%%bash" in text
    assert "serve_config.yaml" in text


@pytest.mark.parametrize("pair", [TRAINING, COLAB], ids=["training", "colab"])
def test_every_scenario_documents_synthetic_data(pair: dict[str, Path]) -> None:
    for path in pair.values():
        assert "kev extract --synthetic" in path.read_text(encoding="utf-8"), path.name
