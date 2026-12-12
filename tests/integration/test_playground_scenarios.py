"""Integration tests for the bundled Playground sample scenarios (#60)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from commandkev.gui.app import create_gui_app
from commandkev.gui.registry import Workspace

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = REPO_ROOT / "src" / "commandkev" / "gui" / "static"
SCENARIOS_JS = STATIC_DIR / "scenarios.js"
VIEWS_JS = STATIC_DIR / "views_ops.js"
I18N_JS = STATIC_DIR / "i18n.js"

SCENARIOS_JSON_RE = re.compile(
    r"/\*SCENARIOS_JSON_START\*/(.*?)/\*SCENARIOS_JSON_END\*/", re.DOTALL
)
LABEL_RE = re.compile(r'case "([a-z0-9_]+)": return t\("((?:[^"\\]|\\.)*)"\);')
EN_ENTRY_RE = re.compile(r'^\s+"((?:[^"\\]|\\.)*)":\s*"((?:[^"\\]|\\.)*)",', re.MULTILINE)
LOCAL_ABS_PATH_RE = re.compile(r"(?:/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/)")
SECRET_RE = re.compile(
    r"(?:sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}"
    r"|BEGIN [A-Z ]*PRIVATE KEY)"
)

EXPECTED_KEYS = {
    "pytest",
    "grep",
    "nudge",
    "python_assert",
    "ts_tsc",
    "ts_jest",
    "rust_build",
    "rust_test",
    "pytest_pass",
}

ERROR_SAMPLES = {
    "pytest": ["Traceback (most recent call last):", "ZeroDivisionError: division by zero"],
    "nudge": ["Traceback (most recent call last):", "ImportError: cannot import name 'execute'"],
    "python_assert": [
        "FAILED tests/unit/test_cart.py::test_apply_discount",
        "AssertionError: assert 20.7 == 20.0",
    ],
    "ts_tsc": ["error TS2322", "error TS2554"],
    "ts_jest": ["FAIL src/services/sum.test.ts", "Expected: 5", "Received: 4"],
    "rust_build": [
        "error[E0308]: mismatched types",
        "--> src/main.rs",
        "error: could not compile",
    ],
    "rust_test": ["panicked at src/lib.rs:31:9:", "attempt to multiply with overflow"],
}

LONG_SAMPLES = ["ts_tsc", "ts_jest", "rust_build", "rust_test"]


def _scenario_list() -> list[dict]:
    match = SCENARIOS_JSON_RE.search(SCENARIOS_JS.read_text(encoding="utf-8"))
    assert match is not None, "scenarios.js must keep its JSON markers"
    return json.loads(match.group(1))


def _scenarios() -> dict[str, dict]:
    return {item["key"]: item for item in _scenario_list()}


def _payload(scenario: dict, *, token_budget: int | None = None) -> dict:
    return {
        "intent": scenario["intent"],
        "raw_text": scenario["raw_text"],
        "source_type": scenario["source_type"],
        "token_budget": scenario["token_budget"] if token_budget is None else token_budget,
        "tool_name": scenario["tool_name"],
        "is_error": scenario["is_error"],
    }


def _score(client: TestClient, scenario: dict, *, token_budget: int | None = None) -> dict:
    response = client.post(
        "/v1/kev/score_spans", json=_payload(scenario, token_budget=token_budget)
    )
    assert response.status_code == 200, response.text
    return response.json()


def _selected_protected_text(result: dict) -> list[str]:
    return [span["text"] for span in result["spans"] if span["protected"] and span["selected"]]


def _token_totals(result: dict) -> tuple[int, int]:
    tokens_in = sum(span["token_count"] for span in result["spans"])
    tokens_out = sum(span["token_count"] for span in result["spans"] if span["selected"])
    return tokens_in, tokens_out


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    workspace = Workspace.create(
        tmp_path / "workspace",
        configs_dir=REPO_ROOT / "configs",
        presets_dir=tmp_path / "presets",
    )
    app = create_gui_app(workspace, allowed_hosts={"testserver"})
    with TestClient(app) as test_client:
        yield test_client


def test_scenarios_have_unique_keys_and_complete_fields() -> None:
    items = _scenario_list()
    keys = [item["key"] for item in items]
    assert len(keys) == len(set(keys)), f"duplicate scenario keys: {keys}"
    assert set(keys) == EXPECTED_KEYS
    for key, scenario in _scenarios().items():
        for field in ("intent", "source_type", "token_budget", "tool_name", "is_error", "raw_text"):
            assert field in scenario, (key, field)
        assert scenario["source_type"] in {"test_log", "grep_output", "generic"}, key
        assert scenario["raw_text"].strip(), key
        assert scenario["token_budget"] >= 1, key


def test_every_sample_has_a_japanese_label_and_english_translation() -> None:
    scenarios = _scenarios()
    labels = dict(LABEL_RE.findall(VIEWS_JS.read_text(encoding="utf-8")))
    english = dict(EN_ENTRY_RE.findall(I18N_JS.read_text(encoding="utf-8")))
    for key in scenarios:
        assert key in labels, f"views_ops.js has no label for scenario {key}"
        label = labels[key]
        assert label in english, f"i18n.js has no English translation for {label!r}"
        assert english[label].strip(), label


@pytest.mark.parametrize("key", [key for key in ERROR_SAMPLES if key != "nudge"])
def test_error_samples_keep_protected_lines_and_shorten(client: TestClient, key: str) -> None:
    scenario = _scenarios()[key]
    result = _score(client, scenario)
    tokens_in, tokens_out = _token_totals(result)
    protected = _selected_protected_text(result)
    for needle in ERROR_SAMPLES[key]:
        assert any(needle in text for text in protected), (key, needle)
    assert tokens_out < tokens_in, key


def test_nudge_sample_keeps_protected_lines(client: TestClient) -> None:
    # The legacy nudge demo is a short log whose job is to reproduce the Soft Nudge.
    result = _score(client, _scenarios()["nudge"])
    protected = _selected_protected_text(result)
    for needle in ERROR_SAMPLES["nudge"]:
        assert any(needle in text for text in protected), needle


def test_grep_and_passing_log_have_no_protected_spans_and_shorten(client: TestClient) -> None:
    scenarios = _scenarios()
    for key in ("grep", "pytest_pass"):
        result = _score(client, scenarios[key])
        assert [span for span in result["spans"] if span["protected"]] == [], key
        tokens_in, tokens_out = _token_totals(result)
        assert tokens_out < tokens_in, key


@pytest.mark.parametrize("key", LONG_SAMPLES)
def test_long_logs_keep_error_lines_under_a_small_budget(client: TestClient, key: str) -> None:
    scenario = _scenarios()[key]
    assert len(scenario["raw_text"].splitlines()) >= 60, key
    result = _score(client, scenario, token_budget=1)
    tokens_in, tokens_out = _token_totals(result)
    protected = _selected_protected_text(result)
    for needle in ERROR_SAMPLES[key]:
        assert any(needle in text for text in protected), (key, needle)
    assert tokens_out < tokens_in, key


def test_warnings_and_successes_are_not_protected(client: TestClient) -> None:
    scenarios = _scenarios()
    assertions = {
        "rust_build": "warning: unused variable",
        "rust_test": "test tests::case_01 ... ok",
        "ts_jest": "PASS src/features/feature_01.test.ts",
    }
    for key, marker in assertions.items():
        result = _score(client, scenarios[key])
        matched = [span for span in result["spans"] if marker in span["text"]]
        assert matched, (key, marker)
        for span in matched:
            assert not span["protected"], (key, marker)


def test_samples_contain_no_secrets_or_local_absolute_paths() -> None:
    for key, scenario in _scenarios().items():
        text = scenario["intent"] + "\n" + scenario["raw_text"]
        assert not LOCAL_ABS_PATH_RE.search(text), key
        assert not SECRET_RE.search(text), key
