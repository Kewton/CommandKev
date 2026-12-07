"""Unit tests for DummyBackbone length normalization and HeuristicBackend edge cases."""

from __future__ import annotations

import numpy as np
import pytest

from commandkev.backends.backbone import DummyBackbone, build_backbone, pad_hidden_batch
from commandkev.backends.heuristic import HeuristicBackend
from commandkev.config import BackboneConfig
from commandkev.schemas import FailedAttempt, SpanItem


class TestDummyBackbone:
    def test_deterministic_encoding_and_tail_truncation(self) -> None:
        b1 = DummyBackbone(backbone_id="dummy-hash-32", hidden_size=32, max_tokens=128)
        b2 = DummyBackbone(backbone_id="dummy-hash-32", hidden_size=32, max_tokens=128)

        text = " ".join(f"word_{i}" for i in range(40))
        seq1 = b1.encode_sequence(text)
        seq2 = b2.encode_sequence(text)
        np.testing.assert_array_equal(seq1, seq2)
        assert seq1.shape == (40, 32)

        h_head, v_head = b1.encode_batch(
            [text], alignment=16, max_position_embeddings=32, tail_priority=False
        )
        h_tail, v_tail = b1.encode_batch(
            [text], alignment=16, max_position_embeddings=32, tail_priority=True
        )
        assert h_head.shape == (1, 32, 32)
        assert v_head.tolist() == [32]
        assert v_tail.tolist() == [32]
        np.testing.assert_array_equal(h_head[0], seq1[:32])
        np.testing.assert_array_equal(h_tail[0], seq1[-32:])

    def test_pad_hidden_batch_validations(self) -> None:
        empty_h, empty_v = pad_hidden_batch(
            [], hidden_size=8, alignment=4, max_position_embeddings=16
        )
        assert empty_h.shape == (0, 4, 8)
        assert empty_v.shape == (0,)

        with pytest.raises(ValueError, match="alignment"):
            pad_hidden_batch([], hidden_size=8, alignment=0, max_position_embeddings=16)

        with pytest.raises(ValueError, match="max_position_embeddings"):
            pad_hidden_batch([], hidden_size=8, alignment=16, max_position_embeddings=8)

        with pytest.raises(ValueError, match="Expected hidden sequence shape"):
            pad_hidden_batch(
                [np.zeros((4, 12), dtype=np.float32)],
                hidden_size=8,
                alignment=4,
                max_position_embeddings=16,
            )

    def test_build_backbone_factory(self) -> None:
        bb = build_backbone(BackboneConfig(kind="dummy", backbone_id="d-16", hidden_size=16))
        assert bb.backbone_id == "d-16"
        assert bb.hidden_size == 16


class TestHeuristicBackendEdgeCases:
    def test_empty_inputs_and_ranking_signals(self) -> None:
        be = HeuristicBackend(hidden_size=32)
        assert be.loaded_heads == ["span_scorer", "guard"]

        enc_empty = be.encode_texts([])
        assert enc_empty.repr_vecs.shape == (0, 32)

        sp_empty = be.score_spans(intent="fix bug", spans=[])
        assert sp_empty.calibrated_probs == []

        spans = [
            SpanItem(span_id="noise", text="unrelated banner output", retrieval_score=0.0),
            SpanItem(
                span_id="hit",
                text="Traceback File src/parser.py AssertionError parse_tokens",
                retrieval_score=0.9,
                protected=True,
            ),
        ]
        res = be.score_spans(
            intent="Fix AssertionError in src/parser.py parse_tokens",
            spans=spans,
            session_state=be.encode_texts(["src/parser.py"]).coarse_vecs[0],
            head_names=["test_log", "code_search"],
        )
        assert res.calibrated_probs[1] > res.calibrated_probs[0]
        assert set(res.head_probs.keys()) == {"test_log", "code_search"}

    def test_guard_fallback_string_history_and_training_not_implemented(self) -> None:
        be = HeuristicBackend(hidden_size=32)

        # String-only failed_history fallback (no structured FailedAttempt objects)
        res_repeat = be.score_guard(
            proposed_action="pytest tests/test_calc.py",
            failed_history="pytest tests/test_calc.py failed ZeroDivisionError",
        )
        res_clean = be.score_guard(
            proposed_action="edit src/calc.py",
            failed_history="",
            target_files=["src/calc.py"],
            allowed_scope=["src/calc.py"],
        )
        assert res_repeat.repeat_failure_prob > res_clean.repeat_failure_prob
        assert res_clean.scope_drift_prob < 0.2

        # Structured attempts with out-of-scope path in action string (no target_files)
        res_drift = be.score_guard(
            proposed_action="edit docs/unrelated.py",
            failed_history="",
            allowed_scope=["src/calc.py"],
            failed_attempts=[FailedAttempt(action="other_cmd")],
        )
        assert res_drift.scope_drift_prob > 0.7

        with pytest.raises(NotImplementedError):
            be.train_step_spans([])
        with pytest.raises(NotImplementedError):
            be.train_step_guard([])
        with pytest.raises(NotImplementedError):
            be.save_weights("unused.safetensors")
        with pytest.raises(NotImplementedError):
            be.load_weights("unused.safetensors")
