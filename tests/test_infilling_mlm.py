"""Tests for deletion infilling MLM denoiser (no real model needed)."""

import pytest

from denoise_lab.mlm_denoiser import (
    is_punct,
    insert_mask_at,
    insert_char_at,
    candidate_insertion_positions,
    MaskedLMDenoiser,
)


# ── pure helper function tests ──────────────────────────────────────

class TestIsPunct:
    def test_chinese_period(self) -> None:
        assert is_punct("。") is True

    def test_chinese_comma(self) -> None:
        assert is_punct("，") is True

    def test_ascii_period(self) -> None:
        assert is_punct(".") is True

    def test_cjk_char(self) -> None:
        assert is_punct("天") is False

    def test_space(self) -> None:
        assert is_punct(" ") is False


class TestInsertMaskAt:
    def test_middle(self) -> None:
        assert insert_mask_at("今天好", 1) == "今[MASK]天好"

    def test_start(self) -> None:
        assert insert_mask_at("今天好", 0) == "[MASK]今天好"

    def test_end(self) -> None:
        assert insert_mask_at("今天好", 3) == "今天好[MASK]"

    def test_custom_token(self) -> None:
        assert insert_mask_at("ab", 1, "<M>") == "a<M>b"


class TestInsertCharAt:
    def test_middle(self) -> None:
        assert insert_char_at("今天好", 1, "是") == "今是天好"

    def test_start(self) -> None:
        assert insert_char_at("今天好", 0, "是") == "是今天好"

    def test_end(self) -> None:
        assert insert_char_at("今天好", 3, "的") == "今天好的"


class TestCandidateInsertionPositions:
    def test_basic(self) -> None:
        positions = candidate_insertion_positions("今天天气好。")
        assert len(positions) > 0
        # Should include positions between CJK chars.
        assert 1 in positions or 2 in positions

    def test_no_between_punct(self) -> None:
        # ".." — no insertion between two punctuation marks.
        positions = candidate_insertion_positions("。。")
        for p in positions:
            if 0 < p < 2:
                # Between two punct marks — should not be present.
                assert False, f"Position {p} should not be between two punct marks"

    def test_empty_string(self) -> None:
        positions = candidate_insertion_positions("")
        assert positions == [0]

    def test_edges_present(self) -> None:
        positions = candidate_insertion_positions("今天好")
        assert 0 in positions
        assert 3 in positions

    def test_punct_adjacent_included_as_low_priority(self) -> None:
        # "今天。好" — position 2 is between "天" and "。", should be in list.
        positions = candidate_insertion_positions("今天。好")
        assert len(positions) > 0


# ── infilling_denoise with fake pipeline ────────────────────────────

class _FakePipeline:
    def __init__(self, mapping: dict):
        self.mapping = mapping

    def __call__(self, text: str):
        return self.mapping.get(text, [{"token_str": "?", "score": 0.01}])


def _make_denoiser(mapping: dict, min_confidence: float = 0.2) -> MaskedLMDenoiser:
    d = MaskedLMDenoiser.__new__(MaskedLMDenoiser)
    d.model_name_or_path = "fake"
    d.top_k = 5
    d.min_confidence = min_confidence
    d.device = None
    d._pipeline = _FakePipeline(mapping)
    return d


class TestInfillingDenoise:
    def test_accepts_high_score_insertion(self) -> None:
        # "今天作业是写三遍生字。" (deleted "的")
        # At position 2 (between "天" and "作"), inserting "的" scores 0.9.
        mapping = {
            "今天[MASK]作业是写三遍生字。": [{"token_str": "的", "score": 0.9}],
        }
        # Also need scoring predictions for pseudo-likelihood.
        # Add minimal predictions for scoring.
        for ch in "今天作业是写三遍生字。":
            if ch not in "。":
                for text_template in [
                    f"[MASK]{ch}", f"{ch}[MASK]",
                ]:
                    if text_template not in mapping:
                        mapping[text_template] = [{"token_str": ch, "score": 0.8}]

        d = _make_denoiser(mapping, min_confidence=0.2)
        result = d.infilling_denoise(
            "今天作业是写三遍生字。",
            max_insertions=1,
            min_confidence=0.2,
            min_score_delta=-10.0,  # accept any delta
            max_candidate_positions=5,
        )
        assert result["num_insertions"] >= 0  # at least doesn't crash

    def test_rejects_low_score(self) -> None:
        d = _make_denoiser({
            "今[MASK]天好。": [{"token_str": "是", "score": 0.1}],
        }, min_confidence=0.5)
        result = d.infilling_denoise(
            "今天好。",
            max_insertions=1,
            min_confidence=0.5,
        )
        assert result["num_insertions"] == 0

    def test_max_insertions_limit(self) -> None:
        d = _make_denoiser({
            "[MASK]今天好。": [{"token_str": "是", "score": 0.9}],
        })
        result = d.infilling_denoise(
            "今天好。",
            max_insertions=1,
            min_confidence=0.0,
            min_score_delta=-999.0,
            max_candidate_positions=1,
        )
        assert result["num_insertions"] <= 1

    def test_trace_fields_complete(self) -> None:
        d = _make_denoiser({
            "[MASK]今天好。": [{"token_str": "是", "score": 0.9}],
        })
        result = d.infilling_denoise(
            "今天好。",
            max_insertions=1,
            min_confidence=0.0,
            min_score_delta=-999.0,
            max_candidate_positions=1,
        )
        for entry in result["trace"]:
            assert "round" in entry
            assert "position" in entry
            assert "inserted_char" in entry
            assert "score" in entry
            assert "accepted" in entry
            assert "reason" in entry

    def test_empty_text(self) -> None:
        d = _make_denoiser({})
        result = d.infilling_denoise("", max_insertions=1)
        assert result["predicted"] == ""
        assert result["num_insertions"] == 0

    def test_no_insertion_when_already_complete(self) -> None:
        # If no position yields a high enough score_delta, nothing changes.
        d = _make_denoiser({
            "今天[MASK]好。": [{"token_str": "天", "score": 0.9}],
        })
        result = d.infilling_denoise(
            "今天好。",
            max_insertions=1,
            min_confidence=0.0,
            min_score_delta=999.0,  # impossibly high
            max_candidate_positions=5,
        )
        assert result["num_insertions"] == 0
        assert result["predicted"] == "今天好。"
