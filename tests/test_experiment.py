"""Tests for denoise_lab.experiment and denoise_lab.annotation modules."""

import csv
import json
import os
import tempfile

import pytest

from denoise_lab.annotation import make_annotation_item, build_annotation_template
from denoise_lab.experiment import run_noise_sweep
from denoise_lab.dataset import write_jsonl


# ── annotation tests ────────────────────────────────────────────────

SAMPLE_ROW = {
    "id": "s001",
    "original": "今天我们在音乐课上学习了节奏。",
    "noisy": "今天我们在音乐棵上学习了节奏。",
    "noise_type": "homophone",
    "noise_rate": 0.1,
    "domain": "music_class",
    "grade_band": "K-5",
}


class TestMakeAnnotationItem:
    """make_annotation_item produces complete annotation template."""

    def test_has_all_fields(self) -> None:
        item = make_annotation_item(SAMPLE_ROW)
        required = {
            "id", "original", "noisy", "noise_type", "noise_rate",
            "domain", "grade_band",
            "human_readability", "human_recoverability", "semantic_ambiguity",
            "human_recovered_text", "notes",
        }
        assert required.issubset(set(item.keys()))

    def test_annotation_fields_are_null(self) -> None:
        item = make_annotation_item(SAMPLE_ROW)
        assert item["human_readability"] is None
        assert item["human_recoverability"] is None
        assert item["semantic_ambiguity"] is None
        assert item["human_recovered_text"] == ""
        assert item["notes"] == ""

    def test_preserves_original_data(self) -> None:
        item = make_annotation_item(SAMPLE_ROW)
        assert item["id"] == "s001"
        assert item["original"] == SAMPLE_ROW["original"]
        assert item["noisy"] == SAMPLE_ROW["noisy"]


class TestBuildAnnotationTemplate:
    """build_annotation_template writes a JSONL file."""

    def test_writes_file(self, tmp_path) -> None:
        input_path = tmp_path / "input.jsonl"
        output_path = tmp_path / "output.jsonl"
        write_jsonl(input_path, [SAMPLE_ROW, SAMPLE_ROW])

        items = build_annotation_template(input_path, output_path)
        assert len(items) == 2
        assert output_path.exists()

    def test_limit(self, tmp_path) -> None:
        input_path = tmp_path / "input.jsonl"
        output_path = tmp_path / "output.jsonl"
        write_jsonl(input_path, [SAMPLE_ROW] * 10)

        items = build_annotation_template(input_path, output_path, limit=3)
        assert len(items) == 3


# ── experiment tests ────────────────────────────────────────────────

SEED_ROW = {"id": "s001", "text": "今天我们在音乐课上学习了节奏。", "domain": "music_class", "grade_band": "K-5"}


class TestRunNoiseSweep:
    """run_noise_sweep generates both output files."""

    def test_generates_files(self, tmp_path) -> None:
        input_path = tmp_path / "seeds.jsonl"
        output_dir = tmp_path / "sweep"
        write_jsonl(input_path, [SEED_ROW])

        result = run_noise_sweep(
            input_path=input_path,
            output_dir=output_dir,
            noise_types=["homophone", "visual"],
            rates=[0.1, 0.2],
            seed=42,
        )

        # Check files exist.
        assert os.path.exists(result["items_path"])
        assert os.path.exists(result["summary_path"])

        # Check summary has 2 noise_types × 2 rates = 4 rows.
        assert len(result["summary"]) == 4

    def test_summary_csv_fields(self, tmp_path) -> None:
        input_path = tmp_path / "seeds.jsonl"
        output_dir = tmp_path / "sweep"
        write_jsonl(input_path, [SEED_ROW])

        result = run_noise_sweep(
            input_path=input_path,
            output_dir=output_dir,
            noise_types=["homophone"],
            rates=[0.1],
            seed=42,
        )

        with open(result["summary_path"], encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        assert len(rows) == 1
        row = rows[0]
        assert row["noise_type"] == "homophone"
        assert float(row["rate"]) == pytest.approx(0.1)
        assert int(row["num_items"]) == 1
        assert "avg_normalized_edit_distance" in row
        assert "avg_corruption_rate" in row
        assert "exact_match_rate" in row

    def test_items_jsonl_content(self, tmp_path) -> None:
        input_path = tmp_path / "seeds.jsonl"
        output_dir = tmp_path / "sweep"
        write_jsonl(input_path, [SEED_ROW])

        result = run_noise_sweep(
            input_path=input_path,
            output_dir=output_dir,
            noise_types=["homophone"],
            rates=[0.05],
            seed=42,
        )

        with open(result["items_path"], encoding="utf-8") as f:
            items = [json.loads(line) for line in f if line.strip()]

        assert len(items) == 1
        item = items[0]
        assert "exact_match" in item
        assert "normalized_edit_distance" in item
        assert "corruption_rate" in item

    def test_alias_noise_types(self, tmp_path) -> None:
        """Aliases like 'homophone_like' should work."""
        input_path = tmp_path / "seeds.jsonl"
        output_dir = tmp_path / "sweep"
        write_jsonl(input_path, [SEED_ROW])

        result = run_noise_sweep(
            input_path=input_path,
            output_dir=output_dir,
            noise_types=["homophone_like", "visual_like"],
            rates=[0.1],
            seed=42,
        )
        assert len(result["summary"]) == 2
        # Should resolve to short names.
        assert result["summary"][0]["noise_type"] == "homophone"
        assert result["summary"][1]["noise_type"] == "visual"
