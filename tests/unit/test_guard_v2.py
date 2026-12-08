"""Unit and API tests for Post-Tool Stateful Guard v2 (Zero-Retraining)."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from commandkev.config import ServeConfig
from commandkev.core.engine import CommandKevEngine
from commandkev.core.session import (
    SessionRecord,
    build_error_signature,
    compute_error_similarity,
    extract_error_type,
    is_scratch_repro_path,
)
from commandkev.schemas import ScoreSpansRequest, SessionEventRequest, SpanItem
from commandkev.server.app import create_app


def _make_record() -> SessionRecord:
    return SessionRecord(session_id="s-guard-v2", created_at=0.0, last_accessed=0.0)


def test_scratch_repro_path_detection() -> None:
    assert is_scratch_repro_path("/tmp/repro.py")
    assert is_scratch_repro_path("repro.py")
    assert is_scratch_repro_path("tests/queries/test_repro_10554.py")
    assert is_scratch_repro_path("debug_issue.py")
    assert not is_scratch_repro_path("django/db/models/sql/compiler.py")
    assert not is_scratch_repro_path("src/minimal_loop/kev_client.rs")


def test_error_type_extraction_multilang() -> None:
    assert extract_error_type("Traceback...\nAssertionError: expected 1 != 2") == "assertionerror"
    assert (
        extract_error_type("error[E0308]: mismatched types\n  --> src/lib.rs:42:5")
        == "error[e0308]"
    )
    assert extract_error_type("src/app.ts(10,3): error TS2345: Argument type") == "ts2345"
    assert extract_error_type("thread 'main' panicked at src/main.rs:12:5") == "panicked_at"
    assert extract_error_type("plain output without error class") == ""


def test_hybrid_similarity_blocks_different_error_types_even_with_cone_collapse() -> None:
    # Simulate cone-collapsed 64d vectors (cosine ~ 0.99) with different error types.
    v = np.ones(64, dtype=np.float32)
    v /= np.linalg.norm(v)
    a = build_error_signature(
        "Traceback\nFile 'compiler.py', line 42\nAssertionError: ordering mismatch",
        repr_vec=v,
    )
    b = build_error_signature(
        "Traceback\nFile 'compiler.py', line 42\nTypeError: ordering mismatch",
        repr_vec=v,
    )
    cos64, hyb = compute_error_similarity(a, b, min_cos64=0.90)
    assert cos64 >= 0.99
    assert hyb == 0.0


def test_semantic_error_repeat_fires_at_3_even_with_intermediate_edits() -> None:
    rec = _make_record()
    v1 = np.ones(64, dtype=np.float32)
    v2 = v1.copy()
    v2[0] = 0.95

    err1 = "File 'django/db/models/sql/compiler.py', line 112\nAssertionError: Queries do not match at 0x7f1a20"
    err2 = "File 'django/db/models/sql/compiler.py', line 118\nAssertionError: Queries do not match at 0x7f9c44"
    err3 = "File 'django/db/models/sql/compiler.py', line 125\nAssertionError: Queries do not match at 0x7f0011"

    rec.record_error_observation(err1, repr_vec=v1)
    adv1 = rec.evaluate_advisory(check_semantic_error=True, check_stagnation=True)
    assert adv1.trigger == "none"
    assert rec.consecutive_same_error == 1

    # Intermediate source edit MUST NOT reset consecutive_same_error.
    assert rec.record_source_edit(["django/db/models/sql/compiler.py"]) is True
    assert rec.consecutive_same_error == 1

    rec.record_error_observation(err2, repr_vec=v2)
    adv2 = rec.evaluate_advisory(check_semantic_error=True, check_stagnation=True)
    assert adv2.trigger == "none"
    assert rec.consecutive_same_error == 2

    rec.record_source_edit(["django/db/models/sql/compiler.py"])
    rec.record_error_observation(err3, repr_vec=v1)
    adv3 = rec.evaluate_advisory(check_semantic_error=True, check_stagnation=True)
    assert adv3.trigger == "semantic_error_repeat"
    assert adv3.consecutive_same_error == 3
    assert adv3.recommended_nudge is not None
    assert "[Kev Advisory]" in adv3.recommended_nudge


def test_different_error_and_passing_test_reset_streak() -> None:
    rec = _make_record()
    v = np.ones(64, dtype=np.float32)

    rec.record_error_observation("AssertionError: expected 1 got 2", repr_vec=v)
    rec.record_error_observation("AssertionError: expected 1 got 2", repr_vec=v)
    assert rec.consecutive_same_error == 2

    # Different error resets streak to 1.
    rec.record_error_observation("KeyError: missing_column_alias", repr_vec=v)
    assert rec.consecutive_same_error == 1

    # Passing test clears error history & streak.
    rec.record_bash_success()
    assert rec.consecutive_same_error == 0
    assert len(rec.error_history) == 0


def test_advisory_cooldown_suppresses_for_4_turns() -> None:
    rec = _make_record()
    v = np.ones(64, dtype=np.float32)
    err = "AssertionError: union ordering broke in sql compiler"

    for _ in range(3):
        rec.record_error_observation(err, repr_vec=v)
    adv_fire = rec.evaluate_advisory(
        check_semantic_error=True,
        check_stagnation=False,
        cooldown_turns=4,
    )
    assert adv_fire.trigger == "semantic_error_repeat"

    # Next 4 turns must be suppressed by cooldown.
    for _ in range(4):
        rec.record_error_observation(err, repr_vec=v)
        adv_suppressed = rec.evaluate_advisory(
            check_semantic_error=True,
            check_stagnation=False,
            cooldown_turns=4,
        )
        assert adv_suppressed.trigger == "none"

    # 5th turn after firing may fire again if still stuck.
    rec.record_error_observation(err, repr_vec=v)
    adv_again = rec.evaluate_advisory(
        check_semantic_error=True,
        check_stagnation=False,
        cooldown_turns=4,
    )
    assert adv_again.trigger == "semantic_error_repeat"


def test_stagnation_read_only_streak_and_scratch_write_exclusion() -> None:
    rec = _make_record()

    # Scratch repro writes do NOT count as real source edits.
    assert rec.record_source_edit(["/tmp/repro.py"], is_explicit_edit=False) is False
    assert rec.source_edit_count == 0

    for i in range(13):
        rec.record_read_observation(max_span_score=0.75)
        adv = rec.evaluate_advisory(
            check_semantic_error=False,
            check_stagnation=True,
            read_only_streak_threshold=14,
        )
        assert adv.trigger == "none", f"unexpected trigger at step {i + 1}"

    rec.record_read_observation(max_span_score=0.75)
    adv14 = rec.evaluate_advisory(
        check_semantic_error=False,
        check_stagnation=True,
        read_only_streak_threshold=14,
    )
    assert adv14.trigger == "exploration_stagnation"
    assert adv14.read_only_streak == 14
    assert adv14.recommended_nudge is not None

    # A real source edit resets streaks and disables stagnation triggers.
    assert rec.record_source_edit(["django/db/models/sql/compiler.py"]) is True
    assert rec.source_edit_count == 1
    assert rec.read_only_streak == 0
    for _ in range(20):
        rec.record_read_observation(max_span_score=0.2)
    adv_after_edit = rec.evaluate_advisory(
        check_semantic_error=False,
        check_stagnation=True,
        read_only_streak_threshold=14,
        cold_read_streak_threshold=6,
    )
    assert adv_after_edit.trigger == "none"


def test_stagnation_cold_read_and_no_edit_turn_cap() -> None:
    rec = _make_record()
    for _ in range(6):
        rec.record_read_observation(max_span_score=0.30, cold_threshold=0.45)
    adv_cold = rec.evaluate_advisory(
        check_semantic_error=False,
        check_stagnation=True,
        cold_read_streak_threshold=6,
    )
    assert adv_cold.trigger == "exploration_stagnation"
    assert adv_cold.reason == "cold_read_streak=6"

    # Separate session: alternating reads + bash without source edits hits turn cap at 26.
    rec2 = _make_record()
    fired_turns: list[int] = []
    for t in range(1, 35):
        if t % 5 == 0:
            rec2.record_bash_success()
        else:
            rec2.record_read_observation(max_span_score=0.80)
        adv = rec2.evaluate_advisory(
            check_semantic_error=False,
            check_stagnation=True,
            read_only_streak_threshold=14,
            no_edit_turn_cap=26,
        )
        if adv.trigger != "none":
            fired_turns.append(t)
    assert fired_turns == [26]


@pytest.mark.asyncio
async def test_engine_score_spans_and_events_advisory_flow() -> None:
    engine = CommandKevEngine(
        ServeConfig(
            backend="heuristic",
            mode="active",
            semantic_error_min_cos64=0.75,
            semantic_error_hybrid_threshold=0.70,
            semantic_error_streak_threshold=3,
            stagnation_read_only_streak=4,
            advisory_cooldown_turns=4,
        )
    )
    try:
        sid = "eng-guard-v2"
        # 1) Legacy score_spans without tool_name/is_error stays completely silent (backward compat).
        res_legacy = await engine.score_spans(
            ScoreSpansRequest(
                session_id=sid,
                intent="fix compiler ordering",
                spans=[SpanItem(span_id="s0", text="def get_order_by(): pass")],
                token_budget=200,
                update_session=True,
            )
        )
        assert res_legacy.advisory is None

        # 2) 4 consecutive Read calls trigger exploration_stagnation.
        last_res = None
        for i in range(4):
            last_res = await engine.score_spans(
                ScoreSpansRequest(
                    session_id=sid,
                    intent="fix compiler ordering",
                    spans=[SpanItem(span_id=f"r{i}", text=f"class Foo{i}: pass")],
                    token_budget=200,
                    update_session=True,
                    tool_name="Read",
                )
            )
        assert last_res is not None
        assert last_res.advisory is not None
        assert last_res.advisory.trigger == "exploration_stagnation"

        # 3) Source edit event resets stagnation without invoking heavy encoding.
        ev_edit = await engine.record_session_event(
            sid,
            SessionEventRequest(
                event_type="edit",
                target_files=["django/db/models/sql/compiler.py"],
                tool_name="Edit",
            ),
        )
        assert ev_edit.advisory is not None
        assert ev_edit.advisory.edit_count == 1

        # 4) Advance past cooldown with 3 identical failure events -> triggers semantic_error_repeat.
        err_msg = "Traceback:\nFile 'compiler.py', line 90\nAssertionError: union ordering mismatch"
        triggers: list[str] = []
        for _ in range(4):
            ev_fail = await engine.record_session_event(
                sid,
                SessionEventRequest(
                    event_type="failure",
                    text=err_msg,
                    tool_name="Bash",
                    is_error=True,
                ),
            )
            assert ev_fail.advisory is not None
            triggers.append(ev_fail.advisory.trigger)
        assert "semantic_error_repeat" in triggers

        metrics = engine.metrics()
        assert metrics["advisory_stagnation"] >= 1
        assert metrics["advisory_semantic_repeat"] >= 1
    finally:
        engine.close()


def test_fastapi_endpoints_return_optional_advisory_and_stay_backward_compatible() -> None:
    app = create_app(
        ServeConfig(
            backend="heuristic",
            mode="active",
            stagnation_read_only_streak=3,
        )
    )
    with TestClient(app) as client:
        # Backward-compatible minimal payload (no new fields)
        r_old = client.post(
            "/v1/kev/score_spans",
            json={
                "session_id": "api-s1",
                "intent": "fix bug",
                "spans": [{"span_id": "s0", "text": "hello world"}],
                "token_budget": 100,
            },
        )
        assert r_old.status_code == 200
        assert r_old.json()["advisory"] is None

        # Guard v2 read_only events trigger stagnation on 3rd turn
        for i in range(3):
            r_ev = client.post(
                "/v1/kev/sessions/api-s2/events",
                json={"event_type": "read_only", "tool_name": "Read"},
            )
            assert r_ev.status_code == 200
            body = r_ev.json()
            if i < 2:
                assert body["advisory"]["trigger"] == "none"
            else:
                assert body["advisory"]["trigger"] == "exploration_stagnation"
                assert "[Kev Advisory]" in body["advisory"]["recommended_nudge"]
