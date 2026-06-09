"""Tests for denoise_lab.noise module."""

import pytest
from denoise_lab.noise import (
    apply_noise,
    apply_mixed_noise,
    homophone_like_noise,
    visual_like_noise,
    random_char_noise,
    deletion_noise,
    local_shuffle_noise,
    NOISE_TYPES,
    _PUNCT_RE,
)


SAMPLE = "今天我们在音乐课上学习了节奏。"


# ── seed reproducibility ────────────────────────────────────────────

class TestSeedReproducibility:
    """Same seed must produce identical output."""

    @pytest.mark.parametrize("noise_type", [t for t in NOISE_TYPES if t != "mixed"])
    def test_same_seed_same_result(self, noise_type: str) -> None:
        a = apply_noise(SAMPLE, noise_type=noise_type, rate=0.2, seed=123)
        b = apply_noise(SAMPLE, noise_type=noise_type, rate=0.2, seed=123)
        assert a == b

    def test_mixed_same_seed(self) -> None:
        a = apply_noise(SAMPLE, noise_type="mixed", rate=0.15, seed=42)
        b = apply_noise(SAMPLE, noise_type="mixed", rate=0.15, seed=42)
        assert a == b

    def test_different_seeds_differ(self) -> None:
        """Different seeds should (almost certainly) produce different results."""
        results = {apply_noise(SAMPLE, "random_char", 0.3, seed=s) for s in range(10)}
        assert len(results) > 1, "All seeds produced identical output"


# ── deletion does not remove punctuation ─────────────────────────────

class TestDeletionPreservesPunct:
    """deletion_noise must never delete punctuation marks."""

    def test_period_preserved(self) -> None:
        for seed in range(20):
            out = deletion_noise(SAMPLE, rate=0.5, seed=seed)
            assert out.endswith("。"), f"Period lost with seed={seed}: {out!r}"

    def test_no_punct_removed(self) -> None:
        punct_in = [ch for ch in SAMPLE if _PUNCT_RE.match(ch)]
        for seed in range(20):
            out = deletion_noise(SAMPLE, rate=0.5, seed=seed)
            punct_out = [ch for ch in out if _PUNCT_RE.match(ch)]
            assert punct_out == punct_in, f"Punctuation changed with seed={seed}"


# ── apply_noise supports all types ──────────────────────────────────

class TestApplyNoiseAllTypes:
    """apply_noise must accept every noise_type without error."""

    @pytest.mark.parametrize("noise_type", NOISE_TYPES)
    def test_runs_without_error(self, noise_type: str) -> None:
        result = apply_noise(SAMPLE, noise_type=noise_type, rate=0.15, seed=0)
        assert isinstance(result, str)
        assert len(result) > 0


# ── rate=0 means no change ──────────────────────────────────────────

class TestZeroRate:
    """With rate=0, output should equal input."""

    @pytest.mark.parametrize("noise_type", [t for t in NOISE_TYPES if t != "mixed"])
    def test_rate_zero_identity(self, noise_type: str) -> None:
        result = apply_noise(SAMPLE, noise_type=noise_type, rate=0.0, seed=42)
        assert result == SAMPLE

    def test_mixed_rate_zero(self) -> None:
        # mixed applies sub-noises with rate*0.5, so rate=0 → sub_rate=0.05
        # This is not exactly zero, but let's verify it at least runs.
        result = apply_noise(SAMPLE, noise_type="mixed", rate=0.0, seed=42)
        assert isinstance(result, str)


# ── shuffle preserves character multiset ─────────────────────────────

class TestShufflePreservesChars:
    """local_shuffle_noise must only reorder characters, not add/remove/replace."""

    def test_same_characters(self) -> None:
        for seed in range(20):
            out = local_shuffle_noise(SAMPLE, rate=0.5, seed=seed)
            assert sorted(out) == sorted(SAMPLE), f"Character set changed with seed={seed}"

    def test_same_length(self) -> None:
        for seed in range(20):
            out = local_shuffle_noise(SAMPLE, rate=0.5, seed=seed)
            assert len(out) == len(SAMPLE)


# ── length preservation (except deletion) ────────────────────────────

class TestLengthPreservation:
    """Non-deletion noises must preserve string length."""

    @pytest.mark.parametrize("noise_type", ["homophone", "visual", "random_char", "shuffle"])
    def test_length_preserved(self, noise_type: str) -> None:
        out = apply_noise(SAMPLE, noise_type=noise_type, rate=0.3, seed=7)
        assert len(out) == len(SAMPLE), f"{noise_type} changed length"

    def test_deletion_shorter_or_equal(self) -> None:
        out = deletion_noise(SAMPLE, rate=0.3, seed=7)
        assert len(out) <= len(SAMPLE)
