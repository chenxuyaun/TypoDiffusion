"""Tests for iterative MLM denoiser (no real model needed)."""

import pytest

from denoise_lab.mlm_denoiser import (
    get_suspicious_positions,
    mask_char_at,
    replace_char_at,
    is_single_chinese_char,
    filter_chinese_char_candidates,
    MaskedLMDenoiser,
)


# ── pure helper function tests ──────────────────────────────────────

class TestIsSingleChineseChar:
    def test_cjk(self) -> None:
        assert is_single_chinese_char("天") is True

    def test_ascii(self) -> None:
        assert is_single_chinese_char("a") is False

    def test_multi(self) -> None:
        assert is_single_chinese_char("天气") is False

    def test_empty(self) -> None:
        assert is_single_chinese_char("") is False

    def test_strips(self) -> None:
        assert is_single_chinese_char(" 天 ") is True


class TestMaskCharAt:
    def test_basic(self) -> None:
        assert mask_char_at("今天好", 1) == "今[MASK]好"

    def test_start(self) -> None:
        assert mask_char_at("abc", 0) == "[MASK]bc"

    def test_end(self) -> None:
        assert mask_char_at("abc", 2) == "ab[MASK]"

    def test_custom_token(self) -> None:
        assert mask_char_at("abc", 1, "<M>") == "a<M>c"


class TestReplaceCharAt:
    def test_basic(self) -> None:
        assert replace_char_at("今天好", 1, "明") == "今明好"

    def test_start(self) -> None:
        assert replace_char_at("abc", 0, "X") == "Xbc"


class TestGetSuspiciousPositions:
    def test_homophone(self) -> None:
        # "添" is a HOMOPHONE_MAP value ("天"->"添")
        positions = get_suspicious_positions("今添天气好。", "homophone")
        assert 1 in positions

    def test_visual(self) -> None:
        # "帅" is a VISUAL_MAP value ("师"->"帅")
        positions = get_suspicious_positions("帅教我们画画。", "visual")
        assert 0 in positions

    def test_mixed(self) -> None:
        positions = get_suspicious_positions("今添帅教。", "mixed")
        assert 1 in positions  # 添
        assert 2 in positions  # 帅

    def test_random_char_returns_empty(self) -> None:
        assert get_suspicious_positions("测试句子。", "random_char") == []

    def test_deletion_returns_empty(self) -> None:
        assert get_suspicious_positions("测试句子。", "deletion") == []

    def test_none_returns_empty(self) -> None:
        assert get_suspicious_positions("测试句子。", None) == []

    def test_max_positions(self) -> None:
        # "地地地地地" - all are homophone values
        positions = get_suspicious_positions("地地地地地", "homophone", max_positions=2)
        assert len(positions) == 2

    def test_no_suspicious(self) -> None:
        # "测试" - neither is a homophone value
        positions = get_suspicious_positions("测试", "homophone")
        assert positions == []


# ── iterative_denoise with fake pipeline ─────────────────────────────

class _FakePipeline:
    """Fake fill-mask pipeline that returns configurable predictions."""

    def __init__(self, mapping: dict):
        # mapping: masked_text -> list of {token_str, score}
        self.mapping = mapping

    def __call__(self, text: str):
        return self.mapping.get(text, [{"token_str": "?", "score": 0.01}])


def _make_fake_denoiser(mapping: dict, min_confidence: float = 0.2) -> MaskedLMDenoiser:
    denoiser = MaskedLMDenoiser.__new__(MaskedLMDenoiser)
    denoiser.model_name_or_path = "fake"
    denoiser.top_k = 5
    denoiser.min_confidence = min_confidence
    denoiser.device = None
    denoiser._pipeline = _FakePipeline(mapping)
    return denoiser


class TestIterativeDenoise:
    def test_accepts_high_score_change(self) -> None:
        # "添" at pos 1 is suspicious (homophone value).
        # MASK at pos 1 predicts "天" with 0.9 score.
        denoiser = _make_fake_denoiser({
            "今[MASK]天气好。": [{"token_str": "天", "score": 0.9}],
        })
        result = denoiser.iterative_denoise("今添天气好。", noise_type="homophone", max_rounds=1)
        assert result["predicted"] == "今天天气好。"
        assert result["num_changes"] == 1
        assert len(result["trace"]) >= 1
        assert result["trace"][0]["accepted"] is True

    def test_rejects_low_score(self) -> None:
        denoiser = _make_fake_denoiser({
            "今[MASK]天气好。": [{"token_str": "明", "score": 0.1}],
        }, min_confidence=0.5)
        result = denoiser.iterative_denoise("今添天气好。", noise_type="homophone", max_rounds=1)
        assert result["predicted"] == "今添天气好。"  # unchanged
        assert result["num_changes"] == 0

    def test_skips_same_char(self) -> None:
        # Candidate is same as current char.
        denoiser = _make_fake_denoiser({
            "今[MASK]天气好。": [{"token_str": "添", "score": 0.9}],
        })
        result = denoiser.iterative_denoise("今添天气好。", noise_type="homophone", max_rounds=1)
        assert result["num_changes"] == 0

    def test_unknown_noise_type_no_changes(self) -> None:
        denoiser = _make_fake_denoiser({})
        result = denoiser.iterative_denoise("测试句子。", noise_type="random_char", max_rounds=3)
        assert result["num_changes"] == 0
        assert result["predicted"] == "测试句子。"

    def test_none_noise_type_no_changes(self) -> None:
        denoiser = _make_fake_denoiser({})
        result = denoiser.iterative_denoise("测试句子。", noise_type=None, max_rounds=3)
        assert result["num_changes"] == 0

    def test_max_rounds_limit(self) -> None:
        # Multiple suspicious chars, but max_rounds=1.
        denoiser = _make_fake_denoiser({
            "今[MASK]天气好。": [{"token_str": "天", "score": 0.9}],
        })
        result = denoiser.iterative_denoise("今添天气好。", noise_type="homophone", max_rounds=1)
        assert result["num_rounds"] <= 1

    def test_trace_fields_complete(self) -> None:
        denoiser = _make_fake_denoiser({
            "今[MASK]天气好。": [{"token_str": "天", "score": 0.9}],
        })
        result = denoiser.iterative_denoise("今添天气好。", noise_type="homophone", max_rounds=1)
        for entry in result["trace"]:
            assert "round" in entry
            assert "index" in entry
            assert "before_char" in entry
            assert "after_char" in entry
            assert "score" in entry
            assert "accepted" in entry
            assert "reason" in entry

    def test_one_change_per_round(self) -> None:
        # Two suspicious positions, both with high scores.
        # Only one should be accepted per round.
        denoiser = _make_fake_denoiser({
            "今[MASK]天狮好。": [{"token_str": "天", "score": 0.9}],
            "今添天[MASK]好。": [{"token_str": "气", "score": 0.9}],
        })
        result = denoiser.iterative_denoise("今添天狮好。", noise_type="homophone", max_rounds=2)
        # Should accept one per round.
        accepted = [t for t in result["trace"] if t["accepted"]]
        assert len(accepted) <= 2  # at most max_rounds

    def test_greedy_strategy_required(self) -> None:
        denoiser = _make_fake_denoiser({})
        with pytest.raises(ValueError, match="Unknown strategy"):
            denoiser.iterative_denoise("test", strategy="unknown")
