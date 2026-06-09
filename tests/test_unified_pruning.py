"""Tests for candidate pruning and unified sweep (no real model needed)."""

import pytest

from denoise_lab.mlm_denoiser import (
    rank_insertion_positions,
    candidate_insertion_positions,
    MaskedLMDenoiser,
)


class TestRankInsertionPositions:
    def test_returns_at_most_max(self) -> None:
        positions = rank_insertion_positions("今天天气非常好。", max_positions=3)
        assert len(positions) <= 3

    def test_empty_text(self) -> None:
        positions = rank_insertion_positions("", max_positions=5)
        assert positions == [0]

    def test_prefers_cjk_between_cjk(self) -> None:
        # "今天好" — position 1 (between 今 and 天) and 2 (between 天 and 好) should rank higher than 0 or 3.
        positions = rank_insertion_positions("今天好", max_positions=3)
        # At least one interior position should appear.
        interior = [p for p in positions if 0 < p < 3]
        assert len(interior) > 0

    def test_deterministic(self) -> None:
        a = rank_insertion_positions("今天天气好。", max_positions=5)
        b = rank_insertion_positions("今天天气好。", max_positions=5)
        assert a == b

    def test_no_punct_between(self) -> None:
        # "。。" — should not have position 1.
        positions = rank_insertion_positions("。。", max_positions=5)
        assert 1 not in positions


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


class TestGenerateInsertCandidatesRanked:
    def test_ranked_limits_candidates(self) -> None:
        d = _make_denoiser({
            "今[MASK]天好。": [{"token_str": "是", "score": 0.9}],
            "今天[MASK]好。": [{"token_str": "非", "score": 0.9}],
            "[MASK]今天好。": [{"token_str": "是", "score": 0.9}],
            "今天好[MASK]。": [{"token_str": "非", "score": 0.9}],
        })
        candidates = d.generate_insert_candidates(
            "今天好。", max_candidate_positions=2, use_ranked_positions=True,
        )
        assert len(candidates) <= 2


class TestUnifiedEditDenoiseMetadata:
    def test_returns_performance_metadata(self) -> None:
        d = _make_denoiser({})
        result = d.unified_edit_denoise(
            "测试句子。", noise_type=None, max_rounds=1,
            allow_insert=False, allow_replace=False,
        )
        assert "num_replace_candidates_considered" in result
        assert "num_insert_candidates_considered" in result
        assert "num_scoring_calls_estimate" in result

    def test_trace_has_candidate_counts(self) -> None:
        d = _make_denoiser({})
        result = d.unified_edit_denoise(
            "测试句子。", noise_type=None, max_rounds=1,
            allow_insert=False, allow_replace=False,
        )
        for entry in result["trace"]:
            if entry.get("operation") == "stop":
                assert "num_replace_candidates" in entry
                assert "num_insert_candidates" in entry
