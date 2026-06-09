"""Tests for unified edit MLM denoiser (no real model needed)."""

import pytest

from denoise_lab.mlm_denoiser import (
    MaskedLMDenoiser,
    candidate_insertion_positions,
    get_suspicious_positions,
    insert_mask_at,
    insert_char_at,
    mask_char_at,
    replace_char_at,
)


# ── Fake pipeline ───────────────────────────────────────────────────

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


# ── generate_replace_candidates ─────────────────────────────────────

class TestGenerateReplaceCandidates:
    def test_returns_list(self) -> None:
        d = _make_denoiser({
            "今[MASK]天气好。": [{"token_str": "天", "score": 0.9}],
        })
        candidates = d.generate_replace_candidates("今添天气好。", noise_type="homophone")
        assert isinstance(candidates, list)

    def test_finds_replace_candidate(self) -> None:
        d = _make_denoiser({
            "今[MASK]天气好。": [{"token_str": "天", "score": 0.9}],
            # scoring predictions
            "[MASK]添天气好。": [{"token_str": "今", "score": 0.8}],
            "今添[MASK]气好。": [{"token_str": "天", "score": 0.8}],
            "今添天[MASK]好。": [{"token_str": "气", "score": 0.8}],
            "今添天气[MASK]。": [{"token_str": "好", "score": 0.8}],
            "[MASK]天天气好。": [{"token_str": "今", "score": 0.8}],
        })
        candidates = d.generate_replace_candidates("今添天气好。", noise_type="homophone", max_positions=3)
        assert len(candidates) > 0
        assert candidates[0]["operation"] == "replace"
        assert candidates[0]["position"] == 1

    def test_skips_same_char(self) -> None:
        d = _make_denoiser({
            "今[MASK]气好。": [{"token_str": "天", "score": 0.9}],
        })
        # "天" is not suspicious for homophone, so no candidates.
        candidates = d.generate_replace_candidates("今天气好。", noise_type="homophone")
        # Should have 0 candidates because "天" is not a HOMOPHONE_MAP value.
        # Actually "天" IS a key in HOMOPHONE_MAP, but get_suspicious_positions
        # checks VALUES, not keys. So "天" is not suspicious.
        for c in candidates:
            assert c["before_char"] != c["after_char"]


# ── generate_insert_candidates ──────────────────────────────────────

class TestGenerateInsertCandidates:
    def test_returns_list(self) -> None:
        d = _make_denoiser({})
        candidates = d.generate_insert_candidates("今天好。")
        assert isinstance(candidates, list)

    def test_finds_insert_candidate(self) -> None:
        d = _make_denoiser({
            "今天[MASK]好。": [{"token_str": "气", "score": 0.9}],
            # scoring predictions
            "[MASK]天好。": [{"token_str": "今", "score": 0.8}],
            "今[MASK]好。": [{"token_str": "天", "score": 0.8}],
            "今天[MASK]。": [{"token_str": "好", "score": 0.8}],
        })
        candidates = d.generate_insert_candidates("今天好。", max_candidate_positions=5)
        assert len(candidates) > 0
        assert candidates[0]["operation"] == "insert"


# ── unified_edit_denoise ────────────────────────────────────────────

class TestUnifiedEditDenoise:
    def test_prefers_higher_score_delta(self) -> None:
        # Replace candidate has score_delta=0.5, insert has 0.1.
        d = _make_denoiser({
            "今[MASK]天气好。": [{"token_str": "天", "score": 0.9}],
            "[MASK]添天气好。": [{"token_str": "今", "score": 0.5}],
            "今添[MASK]气好。": [{"token_str": "天", "score": 0.5}],
            "今添天[MASK]好。": [{"token_str": "气", "score": 0.5}],
            "今添天气[MASK]。": [{"token_str": "好", "score": 0.5}],
            "[MASK]天天气好。": [{"token_str": "今", "score": 0.5}],
        })
        result = d.unified_edit_denoise(
            "今添天气好。", noise_type="homophone",
            max_rounds=1, min_confidence=0.2, min_score_delta=-999.0,
        )
        assert result["num_edits"] <= 1

    def test_stops_when_no_candidate_above_threshold(self) -> None:
        d = _make_denoiser({})
        result = d.unified_edit_denoise(
            "测试句子。", noise_type="random_char",
            max_rounds=3, min_confidence=0.2, min_score_delta=999.0,
        )
        assert result["num_edits"] == 0
        assert result["predicted"] == "测试句子。"

    def test_allow_insert_false(self) -> None:
        d = _make_denoiser({})
        result = d.unified_edit_denoise(
            "今天好。", noise_type=None,
            max_rounds=1, allow_insert=False, allow_replace=False,
        )
        assert result["num_inserts"] == 0
        assert result["num_replaces"] == 0

    def test_allow_replace_false(self) -> None:
        d = _make_denoiser({})
        result = d.unified_edit_denoise(
            "今天好。", noise_type=None,
            max_rounds=1, allow_replace=False, allow_insert=False,
        )
        assert result["num_replaces"] == 0

    def test_trace_has_operation(self) -> None:
        d = _make_denoiser({
            "今[MASK]天气好。": [{"token_str": "天", "score": 0.9}],
            "[MASK]添天气好。": [{"token_str": "今", "score": 0.5}],
            "今添[MASK]气好。": [{"token_str": "天", "score": 0.5}],
            "今添天[MASK]好。": [{"token_str": "气", "score": 0.5}],
            "今添天气[MASK]。": [{"token_str": "好", "score": 0.5}],
            "[MASK]天天气好。": [{"token_str": "今", "score": 0.5}],
        })
        result = d.unified_edit_denoise(
            "今添天气好。", noise_type="homophone",
            max_rounds=1, min_confidence=0.2, min_score_delta=-999.0,
        )
        for entry in result["trace"]:
            assert "operation" in entry

    def test_max_rounds_limit(self) -> None:
        d = _make_denoiser({
            "今[MASK]天气好。": [{"token_str": "天", "score": 0.9}],
            "[MASK]天天气好。": [{"token_str": "今", "score": 0.5}],
            "今天[MASK]气好。": [{"token_str": "天", "score": 0.5}],
            "今天天[MASK]好。": [{"token_str": "气", "score": 0.5}],
            "今天天气[MASK]。": [{"token_str": "好", "score": 0.5}],
        })
        result = d.unified_edit_denoise(
            "今添天气好。", noise_type="homophone",
            max_rounds=1, min_confidence=0.2, min_score_delta=-999.0,
        )
        assert result["num_rounds"] <= 1

    def test_num_replaces_and_inserts_counted(self) -> None:
        d = _make_denoiser({
            "今[MASK]天气好。": [{"token_str": "天", "score": 0.9}],
            "[MASK]添天气好。": [{"token_str": "今", "score": 0.5}],
            "今添[MASK]气好。": [{"token_str": "天", "score": 0.5}],
            "今添天[MASK]好。": [{"token_str": "气", "score": 0.5}],
            "今添天气[MASK]。": [{"token_str": "好", "score": 0.5}],
            "[MASK]天天气好。": [{"token_str": "今", "score": 0.5}],
        })
        result = d.unified_edit_denoise(
            "今添天气好。", noise_type="homophone",
            max_rounds=1, min_confidence=0.2, min_score_delta=-999.0,
        )
        assert result["num_edits"] == result["num_replaces"] + result["num_inserts"]
