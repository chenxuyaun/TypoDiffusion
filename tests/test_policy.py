"""Tests for policy module."""

import pytest

from denoise_lab.policy import choose_policy, policy_config


class TestChoosePolicy:
    def test_homophone(self) -> None:
        assert choose_policy("homophone") == "mlm_conservative"

    def test_homophone_alias(self) -> None:
        assert choose_policy("homophone_like") == "mlm_conservative"

    def test_visual(self) -> None:
        assert choose_policy("visual") == "mlm_conservative"

    def test_mixed(self) -> None:
        assert choose_policy("mixed") == "mlm_conservative"

    def test_deletion(self) -> None:
        assert choose_policy("deletion") == "mlm_unified_limited"

    def test_random_char(self) -> None:
        assert choose_policy("random_char") == "copy"

    def test_unknown(self) -> None:
        assert choose_policy("unknown_noise") == "copy"

    def test_none(self) -> None:
        assert choose_policy(None) == "copy"


class TestPolicyConfig:
    def test_conservative_has_strategy(self) -> None:
        cfg = policy_config("mlm_conservative")
        assert cfg["strategy"] == "conservative"
        assert "min_confidence" in cfg
        assert "max_rounds" in cfg

    def test_unified_limited_has_fields(self) -> None:
        cfg = policy_config("mlm_unified_limited")
        assert "min_confidence" in cfg
        assert "insert_max_positions" in cfg
        assert "score_max_positions" in cfg

    def test_copy_returns_empty(self) -> None:
        cfg = policy_config("copy")
        assert cfg == {}

    def test_unknown_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown policy"):
            policy_config("nonexistent")
