"""Tests for denoise_lab.denoisers module."""

import pytest

from denoise_lab.denoisers import (
    copy_denoise,
    get_reverse_map,
    rule_based_denoise,
    oracle_map_denoise,
    _REVERSE_HOMOPHONE,
    _REVERSE_VISUAL,
)
from denoise_lab.noise import HOMOPHONE_MAP, VISUAL_MAP


class TestCopyDenoise:
    def test_returns_input(self) -> None:
        assert copy_denoise("abc") == "abc"
        assert copy_denoise("") == ""
        assert copy_denoise("今天天气好。") == "今天天气好。"


class TestGetReverseMap:
    def test_basic_reversal(self) -> None:
        m = {"a": "x", "b": "y"}
        r = get_reverse_map(m)
        assert r == {"x": "a", "y": "b"}

    def test_first_key_wins_on_collision(self) -> None:
        m = {"a": "x", "b": "x"}
        r = get_reverse_map(m)
        assert r["x"] == "a"

    def test_reverse_homophone_not_empty(self) -> None:
        assert len(_REVERSE_HOMOPHONE) > 0

    def test_reverse_visual_not_empty(self) -> None:
        assert len(_REVERSE_VISUAL) > 0


class TestRuleBasedDenoise:
    def test_recovers_homophone_char(self) -> None:
        # HOMOPHONE_MAP has "天" -> "添", so reverse has "添" -> "天"
        assert "添" in _REVERSE_HOMOPHONE
        noisy = "今添天气好。"
        result = rule_based_denoise(noisy, noise_type="homophone")
        assert "天" in result

    def test_recovers_visual_char(self) -> None:
        # VISUAL_MAP has "师" -> "帅", so reverse has "帅" -> "师"
        assert "帅" in _REVERSE_VISUAL
        noisy = "帅教我们画画。"
        result = rule_based_denoise(noisy, noise_type="visual")
        assert "师" in result

    def test_mixed_uses_both_maps(self) -> None:
        # Both homophone and visual reverse maps should apply.
        noisy = "今添天气帅教我们。"
        result = rule_based_denoise(noisy, noise_type="mixed")
        assert "天" in result
        assert "师" in result

    def test_unknown_returns_original(self) -> None:
        noisy = "测试句子。"
        assert rule_based_denoise(noisy, noise_type="random_char") == noisy
        assert rule_based_denoise(noisy, noise_type="deletion") == noisy

    def test_none_noise_type_returns_original(self) -> None:
        noisy = "测试句子。"
        assert rule_based_denoise(noisy, noise_type=None) == noisy

    def test_alias_resolution(self) -> None:
        noisy = "今添天气好。"
        result = rule_based_denoise(noisy, noise_type="homophone_like")
        assert "天" in result


class TestOracleMapDenoise:
    def test_restores_replace_operations(self) -> None:
        noisy = "今添天气好。"
        changed = [{"index": 1, "original_char": "天", "noisy_char": "添", "operation": "replace"}]
        result = oracle_map_denoise(noisy, changed)
        assert result == "今天天气好。"

    def test_ignores_delete_operations(self) -> None:
        noisy = "今天好。"
        changed = [{"index": 1, "original_char": "气", "noisy_char": "", "operation": "delete"}]
        result = oracle_map_denoise(noisy, changed)
        assert result == noisy  # deletion not restored

    def test_empty_positions_returns_noisy(self) -> None:
        noisy = "测试句子。"
        assert oracle_map_denoise(noisy, []) == noisy

    def test_multiple_replacements(self) -> None:
        noisy = "今添天狮好。"
        changed = [
            {"index": 1, "original_char": "天", "noisy_char": "添", "operation": "replace"},
            {"index": 3, "original_char": "气", "noisy_char": "狮", "operation": "replace"},
        ]
        result = oracle_map_denoise(noisy, changed)
        assert result == "今天天气好。"

    def test_out_of_range_index_ignored(self) -> None:
        noisy = "abc"
        changed = [{"index": 99, "original_char": "x", "noisy_char": "a", "operation": "replace"}]
        result = oracle_map_denoise(noisy, changed)
        assert result == "abc"
