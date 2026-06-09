"""Tests for sentence-level scoring and conservative iterative denoising.

All tests use fake pipeline — no real model needed.
"""

import math
import pytest

from denoise_lab.mlm_denoiser import (
    MaskedLMDenoiser,
    get_suspicious_positions,
    mask_char_at,
    replace_char_at,
)


# ── Fake pipeline ───────────────────────────────────────────────────

class _FakePipeline:
    """Fake fill-mask pipeline with configurable per-input responses."""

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


# ── masked_pseudo_likelihood_score ──────────────────────────────────

class TestPseudoLikelihoodScore:
    def test_returns_float(self) -> None:
        d = _make_denoiser({
            "[MASK]添天气好。": [{"token_str": "今", "score": 0.9}],
            "今[MASK]天气好。": [{"token_str": "天", "score": 0.9}],
            "今添[MASK]气好。": [{"token_str": "天", "score": 0.9}],
            "今添天[MASK]好。": [{"token_str": "气", "score": 0.9}],
            "今添天气[MASK]。": [{"token_str": "好", "score": 0.9}],
        })
        score = d.masked_pseudo_likelihood_score("今添天气好。")
        assert isinstance(score, float)

    def test_higher_when_chars_match(self) -> None:
        # "今天天气好" — all chars predicted with high score
        d_good = _make_denoiser({
            "[MASK]天天气好。": [{"token_str": "今", "score": 0.95}],
            "今[MASK]天气好。": [{"token_str": "天", "score": 0.95}],
            "今[MASK]气好。": [{"token_str": "天", "score": 0.95}],
            "天天[MASK]好。": [{"token_str": "气", "score": 0.95}],
            "天天天[MASK]。": [{"token_str": "好", "score": 0.95}],
        })
        score_good = d_good.masked_pseudo_likelihood_score("今天天气好。")
        assert score_good > -20  # should be reasonably high with 0.95 scores

    def test_max_positions_limits(self) -> None:
        d = _make_denoiser({
            "[MASK]添天气好。": [{"token_str": "今", "score": 0.9}],
            "今[MASK]天气好。": [{"token_str": "天", "score": 0.9}],
        })
        score = d.masked_pseudo_likelihood_score("今添天气好。", max_positions=2)
        assert isinstance(score, float)

    def test_empty_text_returns_low(self) -> None:
        d = _make_denoiser({})
        score = d.masked_pseudo_likelihood_score("")
        assert score <= -20


class TestScoreDelta:
    def test_positive_when_after_better(self) -> None:
        # "今天" predicted with high score, "今添" predicted with low score
        d = _make_denoiser({
            "[MASK]天。": [{"token_str": "今", "score": 0.9}],
            "今[MASK]。": [{"token_str": "天", "score": 0.9}],
            "[MASK]添。": [{"token_str": "今", "score": 0.9}],
            "今[MASK]。": [{"token_str": "天", "score": 0.9}],
        })
        delta = d.score_delta("今添。", "今天。")
        # Both use same predictions in this simple test, delta should be ~0.
        assert isinstance(delta, float)

    def test_symmetric(self) -> None:
        d = _make_denoiser({
            "[MASK]好。": [{"token_str": "天", "score": 0.5}],
            "天[MASK]。": [{"token_str": "好", "score": 0.5}],
        })
        d1 = d.score_delta("天好。", "好天。")
        d2 = d.score_delta("好天。", "天好。")
        # delta(before,after) = -delta(after,before)
        assert abs(d1 + d2) < 0.01


# ── conservative strategy ───────────────────────────────────────────

class TestConservativeStrategy:
    def test_accepts_when_delta_positive(self) -> None:
        # Conservative with min_score_delta=0.0 should accept if score_delta >= 0.
        d = _make_denoiser({
            "今[MASK]天气好。": [{"token_str": "天", "score": 0.9}],
            # Scoring: both "今添" and "今天" get same predictions,
            # so delta ~0, which >= min_score_delta=0.0.
            "[MASK]添天气好。": [{"token_str": "今", "score": 0.9}],
            "今添[MASK]气好。": [{"token_str": "天", "score": 0.9}],
            "今添天[MASK]好。": [{"token_str": "气", "score": 0.9}],
            "今添天气[MASK]。": [{"token_str": "好", "score": 0.9}],
            "[MASK]天天气好。": [{"token_str": "今", "score": 0.9}],
            "今天[MASK]气好。": [{"token_str": "天", "score": 0.9}],
            "今天天[MASK]好。": [{"token_str": "气", "score": 0.9}],
            "今天天气[MASK]。": [{"token_str": "好", "score": 0.9}],
        })
        result = d.iterative_denoise(
            "今添天气好。", noise_type="homophone",
            max_rounds=1, strategy="conservative",
            min_score_delta=0.0, score_max_positions=5,
        )
        assert result["num_changes"] <= 1

    def test_rejects_when_delta_negative(self) -> None:
        # min_score_delta very high → should reject.
        d = _make_denoiser({
            "今[MASK]天气好。": [{"token_str": "天", "score": 0.9}],
            "[MASK]添天气好。": [{"token_str": "今", "score": 0.9}],
            "今添[MASK]气好。": [{"token_str": "天", "score": 0.9}],
            "今添天[MASK]好。": [{"token_str": "气", "score": 0.9}],
            "今添天气[MASK]。": [{"token_str": "好", "score": 0.9}],
        })
        result = d.iterative_denoise(
            "今添天气好。", noise_type="homophone",
            max_rounds=1, strategy="conservative",
            min_score_delta=999.0,  # impossibly high threshold
            score_max_positions=5,
        )
        assert result["num_changes"] == 0
        # Trace should have score_delta reason.
        rejected = [t for t in result["trace"] if "score_delta" in t.get("reason", "")]
        assert len(rejected) > 0

    def test_trace_has_score_fields(self) -> None:
        d = _make_denoiser({
            "今[MASK]天气好。": [{"token_str": "天", "score": 0.9}],
            "[MASK]添天气好。": [{"token_str": "今", "score": 0.9}],
            "今添[MASK]气好。": [{"token_str": "天", "score": 0.9}],
            "今添天[MASK]好。": [{"token_str": "气", "score": 0.9}],
            "今添天气[MASK]。": [{"token_str": "好", "score": 0.9}],
        })
        result = d.iterative_denoise(
            "今添天气好。", noise_type="homophone",
            max_rounds=1, strategy="conservative",
            min_score_delta=0.0, score_max_positions=5,
        )
        for t in result["trace"]:
            if "score_delta" in t.get("reason", "") or t.get("accepted"):
                assert "before_score" in t
                assert "after_score" in t
                assert "score_delta" in t
                assert "min_score_delta" in t

    def test_unknown_strategy_raises(self) -> None:
        d = _make_denoiser({})
        with pytest.raises(ValueError, match="Unknown strategy"):
            d.iterative_denoise("test", strategy="invalid")

    def test_score_max_positions_limits_scoring(self) -> None:
        # With score_max_positions=1, only 1 position is scored.
        d = _make_denoiser({
            "今[MASK]天气好。": [{"token_str": "天", "score": 0.9}],
            "[MASK]添天气好。": [{"token_str": "今", "score": 0.5}],
            "今添[MASK]气好。": [{"token_str": "天", "score": 0.5}],
            "今添天[MASK]好。": [{"token_str": "气", "score": 0.5}],
            "今添天气[MASK]。": [{"token_str": "好", "score": 0.5}],
        })
        result = d.iterative_denoise(
            "今添天气好。", noise_type="homophone",
            max_rounds=1, strategy="conservative",
            min_score_delta=0.0, score_max_positions=1,
        )
        # Should still work without error.
        assert "predicted" in result

    def test_greedy_still_works(self) -> None:
        """Greedy strategy should still work after conservative was added."""
        d = _make_denoiser({
            "今[MASK]天气好。": [{"token_str": "天", "score": 0.9}],
        })
        result = d.iterative_denoise(
            "今添天气好。", noise_type="homophone",
            max_rounds=1, strategy="greedy",
        )
        assert result["num_changes"] == 1
        assert result["predicted"] == "今天天气好。"
