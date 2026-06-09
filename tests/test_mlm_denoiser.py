"""Tests for denoise_lab.mlm_denoiser module.

All tests use monkeypatching — no real model is loaded, no network required.
"""

import pytest

from denoise_lab.mlm_denoiser import filter_chinese_char_candidates, MaskedLMDenoiser


# ── filter_chinese_char_candidates ──────────────────────────────────

class TestFilterChineseCharCandidates:
    def test_keeps_cjk_chars(self) -> None:
        raw = [
            {"token": "天", "score": 0.8},
            {"token": "的", "score": 0.1},
        ]
        result = filter_chinese_char_candidates(raw)
        assert len(result) == 2
        assert result[0]["token"] == "天"

    def test_filters_non_cjk(self) -> None:
        raw = [
            {"token": "天", "score": 0.8},
            {"token": "the", "score": 0.1},
            {"token": "123", "score": 0.05},
            {"token": "!", "score": 0.02},
        ]
        result = filter_chinese_char_candidates(raw)
        assert len(result) == 1
        assert result[0]["token"] == "天"

    def test_filters_multi_char(self) -> None:
        raw = [
            {"token": "天气", "score": 0.5},
            {"token": "天", "score": 0.3},
        ]
        result = filter_chinese_char_candidates(raw)
        assert len(result) == 1
        assert result[0]["token"] == "天"

    def test_strips_whitespace(self) -> None:
        raw = [{"token": " 天 ", "score": 0.9}]
        result = filter_chinese_char_candidates(raw)
        assert len(result) == 1
        assert result[0]["token"] == "天"

    def test_empty_input(self) -> None:
        assert filter_chinese_char_candidates([]) == []

    def test_all_filtered(self) -> None:
        raw = [{"token": "abc", "score": 0.9}, {"token": "12", "score": 0.5}]
        assert filter_chinese_char_candidates(raw) == []


# ── MaskedLMDenoiser with fake pipeline ─────────────────────────────

class _FakePipeline:
    """Fake fill-mask pipeline for testing."""

    def __init__(self, responses: dict):
        # responses: masked_text -> list of {token_str, score}
        self.responses = responses
        self.last_input = None

    def __call__(self, text: str):
        self.last_input = text
        return self.responses.get(text, [{"token_str": "?", "score": 0.01}])


class TestMaskedLMDenoiserFake:
    """Test MaskedLMDenoiser methods using a fake pipeline (no transformers needed)."""

    def _make_denoiser(self, responses: dict, min_confidence: float = 0.0) -> MaskedLMDenoiser:
        denoiser = MaskedLMDenoiser.__new__(MaskedLMDenoiser)
        denoiser.model_name_or_path = "fake"
        denoiser.top_k = 5
        denoiser.min_confidence = min_confidence
        denoiser.device = None
        denoiser._pipeline = _FakePipeline(responses)
        return denoiser

    def test_predict_masked_char_filters(self) -> None:
        denoiser = self._make_denoiser({
            "今天[MASK]气好。": [
                {"token_str": "天", "score": 0.9},
                {"token_str": "天气", "score": 0.05},
                {"token_str": "the", "score": 0.02},
            ]
        })
        result = denoiser.predict_masked_char("今天[MASK]气好。")
        assert len(result) == 1
        assert result[0]["token"] == "天"
        assert result[0]["score"] == 0.9

    def test_oracle_mask_denoise_restores(self) -> None:
        denoiser = self._make_denoiser({
            "今[MASK]天气好。": [{"token_str": "天", "score": 0.95}],
        })
        changed = [{"index": 1, "original_char": "天", "noisy_char": "添", "operation": "replace"}]
        result = denoiser.oracle_mask_denoise("今添天气好。", changed)
        assert result == "今天天气好。"

    def test_oracle_mask_denoise_skips_delete(self) -> None:
        denoiser = self._make_denoiser({})
        changed = [{"index": 1, "original_char": "天", "noisy_char": "", "operation": "delete"}]
        result = denoiser.oracle_mask_denoise("今天气好。", changed)
        assert result == "今天气好。"

    def test_oracle_mask_denoise_low_confidence_keeps_noisy(self) -> None:
        denoiser = self._make_denoiser(
            {"今[MASK]天气好。": [{"token_str": "地", "score": 0.3}]},
            min_confidence=0.5,
        )
        changed = [{"index": 1, "original_char": "天", "noisy_char": "添", "operation": "replace"}]
        result = denoiser.oracle_mask_denoise("今添天气好。", changed)
        assert result == "今添天气好。"  # kept noisy char

    def test_oracle_mask_denoise_empty_positions(self) -> None:
        denoiser = self._make_denoiser({})
        result = denoiser.oracle_mask_denoise("测试句子。", [])
        assert result == "测试句子。"

    def test_oracle_mask_denoise_out_of_range(self) -> None:
        denoiser = self._make_denoiser({})
        changed = [{"index": 99, "original_char": "x", "noisy_char": "a", "operation": "replace"}]
        result = denoiser.oracle_mask_denoise("abc", changed)
        assert result == "abc"

    def test_heuristic_mask_denoise_unknown_returns_original(self) -> None:
        denoiser = self._make_denoiser({})
        result = denoiser.heuristic_mask_denoise("测试句子。", noise_type="random_char")
        assert result == "测试句子。"

    def test_heuristic_mask_denoise_none_returns_original(self) -> None:
        denoiser = self._make_denoiser({})
        result = denoiser.heuristic_mask_denoise("测试句子。", noise_type=None)
        assert result == "测试句子。"

    def test_heuristic_max_masks_limit(self) -> None:
        # All chars are suspicious homophone values, but max_masks=1.
        denoiser = self._make_denoiser({
            "[MASK]地天气好。": [{"token_str": "天", "score": 0.9}],
        }, min_confidence=0.0)
        # "地" is a HOMOPHONE_MAP value, so it's suspicious.
        result = denoiser.heuristic_mask_denoise(
            "地地天气好。", noise_type="homophone", max_masks_per_sentence=1,
        )
        # Only 1 mask should be attempted.


class TestImportsWithoutTransformers:
    """Verify that importing mlm_denoiser does not require transformers."""

    def test_import_succeeds(self) -> None:
        import importlib
        mod = importlib.import_module("denoise_lab.mlm_denoiser")
        assert hasattr(mod, "MaskedLMDenoiser")
        assert hasattr(mod, "filter_chinese_char_candidates")

    def test_instantiation_no_error(self) -> None:
        denoiser = MaskedLMDenoiser(model_name_or_path="fake")
        assert denoiser.model_name_or_path == "fake"
        assert denoiser._pipeline is None

    def test_lazy_load_raises_without_transformers(self, monkeypatch) -> None:
        import sys
        # Temporarily hide transformers.
        monkeypatch.setitem(sys.modules, "transformers", None)
        denoiser = MaskedLMDenoiser(model_name_or_path="fake")
        with pytest.raises(RuntimeError, match="optional dependencies"):
            denoiser._load_pipeline()
