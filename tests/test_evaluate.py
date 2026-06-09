"""Tests for denoise_lab.evaluate module (phase 2 metrics)."""

import pytest
from denoise_lab.evaluate import (
    exact_match,
    char_precision_recall_f1,
    changed_positions,
    corruption_rate,
    normalized_edit_distance,
)


SAMPLE = "今天我们在音乐课上学习了节奏。"


class TestExactMatch:
    """exact_match returns True only when strings are identical."""

    def test_identical(self) -> None:
        assert exact_match(SAMPLE, SAMPLE) is True

    def test_one_char_diff(self) -> None:
        assert exact_match(SAMPLE, "今天我们在音乐棵上学习了节奏。") is False

    def test_empty(self) -> None:
        assert exact_match("", "") is True

    def test_one_empty(self) -> None:
        assert exact_match("abc", "") is False


class TestCharPrecisionRecallF1:
    """char_precision_recall_f1 computes multiset overlap metrics."""

    def test_identical_returns_ones(self) -> None:
        result = char_precision_recall_f1(SAMPLE, SAMPLE)
        assert result["precision"] == pytest.approx(1.0)
        assert result["recall"] == pytest.approx(1.0)
        assert result["f1"] == pytest.approx(1.0)

    def test_both_empty(self) -> None:
        result = char_precision_recall_f1("", "")
        assert result == {"precision": 1.0, "recall": 1.0, "f1": 1.0}

    def test_one_empty(self) -> None:
        result = char_precision_recall_f1("abc", "")
        assert result["precision"] == 0.0
        assert result["recall"] == 0.0
        assert result["f1"] == 0.0

    def test_partial_overlap(self) -> None:
        # "ABC" vs "ABD" → overlap=2, pred_len=3, orig_len=3
        result = char_precision_recall_f1("ABC", "ABD")
        assert result["precision"] == pytest.approx(2 / 3)
        assert result["recall"] == pytest.approx(2 / 3)
        assert result["f1"] == pytest.approx(2 / 3)

    def test_ignores_spaces(self) -> None:
        result = char_precision_recall_f1("A B C", "ABC")
        assert result["precision"] == pytest.approx(1.0)
        assert result["recall"] == pytest.approx(1.0)


class TestChangedPositions:
    """changed_positions returns correct diff structure."""

    def test_equal_length_changes(self) -> None:
        result = changed_positions("ABCDE", "ABCXE")
        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0] == {"index": 3, "original_char": "D", "corrupted_char": "X"}

    def test_equal_length_no_changes(self) -> None:
        result = changed_positions("ABC", "ABC")
        assert isinstance(result, list)
        assert len(result) == 0

    def test_unequal_length(self) -> None:
        result = changed_positions("ABC", "AB")
        assert isinstance(result, dict)
        assert result["length_aligned"] is False
        assert result["original_length"] == 3
        assert result["corrupted_length"] == 2

    def test_multiple_changes(self) -> None:
        result = changed_positions("ABCDE", "XBXDE")
        assert len(result) == 2
        indices = [r["index"] for r in result]
        assert 0 in indices
        assert 2 in indices


class TestCorruptionRate:
    """corruption_rate returns correct fraction."""

    def test_identical_returns_zero(self) -> None:
        assert corruption_rate(SAMPLE, SAMPLE) == 0.0

    def test_rate_zero(self) -> None:
        # No corruption → 0
        assert corruption_rate("今天天气好。", "今天天气好。") == 0.0

    def test_equal_length_one_change(self) -> None:
        # 1 change out of ~10 non-punct chars
        orig = "今天天气好。"
        corr = "今天添气好。"
        rate = corruption_rate(orig, corr)
        non_punct = sum(1 for ch in orig if ch not in "。")
        assert rate == pytest.approx(1 / non_punct)

    def test_unequal_length_falls_back(self) -> None:
        # Unequal length → uses normalized_edit_distance
        orig = "ABC"
        corr = "AB"
        expected = normalized_edit_distance(orig, corr)
        assert corruption_rate(orig, corr) == pytest.approx(expected)

    def test_all_punct_returns_zero(self) -> None:
        assert corruption_rate("。！？", "。！？") == 0.0
