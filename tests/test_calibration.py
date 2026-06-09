"""Tests for denoise_lab.calibration and apply_noise_with_metadata."""

import json

import pytest

from denoise_lab.calibration import analyze_noise_coverage, run_calibration_report
from denoise_lab.dataset import write_jsonl
from denoise_lab.noise import apply_noise_with_metadata, resolve_noise_type


SEED_ROW = {
    "id": "s001",
    "text": "今天我们在音乐课上学习了节奏。",
    "domain": "music_class",
    "grade_band": "K-5",
}


# ── analyze_noise_coverage ──────────────────────────────────────────

class TestAnalyzeNoiseCoverage:
    """analyze_noise_coverage returns correct structure."""

    def test_returns_coverage(self) -> None:
        sentences = [SEED_ROW["text"]]
        result = analyze_noise_coverage(sentences, "homophone")
        assert "coverage" in result
        assert 0.0 <= result["coverage"] <= 1.0
        assert result["num_sentences"] == 1
        assert result["total_chars"] > 0

    def test_visual_coverage_positive(self) -> None:
        """After expanding VISUAL_MAP, coverage on seed sentences should be > 0."""
        from denoise_lab.dataset import load_jsonl
        rows = load_jsonl("data/raw/seed_sentences.jsonl")
        sentences = [r["text"] for r in rows]
        result = analyze_noise_coverage(sentences, "visual")
        assert result["coverage"] > 0, (
            f"visual coverage is {result['coverage']}, "
            f"eligible={result['eligible_chars']}, total={result['total_chars']}"
        )

    def test_random_char_full_coverage(self) -> None:
        """random_char should have ~100% coverage (all CJK chars eligible)."""
        sentences = ["今天天气好。"]
        result = analyze_noise_coverage(sentences, "random_char")
        assert result["coverage"] == 1.0

    def test_deletion_full_coverage(self) -> None:
        """deletion should have ~100% coverage (all CJK chars eligible)."""
        sentences = ["今天天气好。"]
        result = analyze_noise_coverage(sentences, "deletion")
        assert result["coverage"] == 1.0

    def test_top_eligible_chars_present(self) -> None:
        sentences = [SEED_ROW["text"]]
        result = analyze_noise_coverage(sentences, "homophone")
        assert isinstance(result["top_eligible_chars"], list)

    def test_missing_common_chars_present(self) -> None:
        sentences = [SEED_ROW["text"]]
        result = analyze_noise_coverage(sentences, "homophone")
        assert isinstance(result["missing_common_chars"], list)

    def test_alias_resolution(self) -> None:
        sentences = [SEED_ROW["text"]]
        result = analyze_noise_coverage(sentences, "homophone_like")
        assert result["noise_type"] == "homophone"


# ── run_calibration_report ──────────────────────────────────────────

class TestRunCalibrationReport:
    """run_calibration_report writes a JSON file."""

    def test_writes_json(self, tmp_path) -> None:
        input_path = tmp_path / "seeds.jsonl"
        output_path = tmp_path / "calibration.json"
        write_jsonl(input_path, [SEED_ROW])

        report = run_calibration_report(
            input_path=input_path,
            output_path=output_path,
            noise_types=["homophone", "visual", "random_char"],
        )

        assert output_path.exists()
        assert "noise_types" in report
        assert len(report["noise_types"]) == 3

        with open(output_path, encoding="utf-8") as f:
            loaded = json.load(f)
        assert loaded["num_sentences"] == 1


# ── apply_noise_with_metadata ───────────────────────────────────────

class TestApplyNoiseWithMetadata:
    """apply_noise_with_metadata returns complete metadata."""

    REQUIRED_FIELDS = {
        "original", "noisy", "noise_type", "requested_rate",
        "actual_corruption_rate", "num_eligible_chars",
        "num_changed_chars", "num_attempted_changes",
        "changed_positions", "unmatched_chars", "notes",
    }

    def test_has_all_required_fields(self) -> None:
        result = apply_noise_with_metadata(
            SEED_ROW["text"], noise_type="homophone", rate=0.3, seed=42,
        )
        assert self.REQUIRED_FIELDS.issubset(set(result.keys()))

    def test_zero_rate_identity(self) -> None:
        result = apply_noise_with_metadata(
            SEED_ROW["text"], noise_type="homophone", rate=0.0, seed=42,
        )
        assert result["noisy"] == SEED_ROW["text"]
        assert result["actual_corruption_rate"] == 0.0
        assert result["num_changed_chars"] == 0
        assert result["changed_positions"] == []

    def test_changed_positions_structure(self) -> None:
        # Use random_char at high rate to guarantee some changes.
        result = apply_noise_with_metadata(
            SEED_ROW["text"], noise_type="random_char", rate=0.5, seed=42,
        )
        for cp in result["changed_positions"]:
            assert "index" in cp
            assert "original_char" in cp
            assert "noisy_char" in cp
            assert "operation" in cp

    def test_eligible_chars_positive(self) -> None:
        result = apply_noise_with_metadata(
            SEED_ROW["text"], noise_type="homophone", rate=0.1, seed=42,
        )
        # The seed sentence has chars in HOMOPHONE_MAP.
        assert result["num_eligible_chars"] > 0

    def test_alias_works(self) -> None:
        result = apply_noise_with_metadata(
            SEED_ROW["text"], noise_type="visual_like", rate=0.3, seed=42,
        )
        assert result["noise_type"] == "visual"

    def test_deletion_metadata(self) -> None:
        result = apply_noise_with_metadata(
            SEED_ROW["text"], noise_type="deletion", rate=0.3, seed=42,
        )
        assert result["noise_type"] == "deletion"
        # Deletion changes length, so actual_corruption_rate uses ned fallback.
        assert result["actual_corruption_rate"] >= 0.0
