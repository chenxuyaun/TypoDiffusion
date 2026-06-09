"""Tests for denoise_lab.sampling module."""

import json

import pytest

from denoise_lab.dataset import write_jsonl
from denoise_lab.sampling import select_annotation_samples


# Build synthetic sweep_items for testing.
def _make_sweep_items():
    """Create synthetic sweep_items data."""
    items = []
    for nt in ["homophone", "visual", "random_char", "deletion", "mixed"]:
        for i in range(5):
            acr = 0.02 + i * 0.05  # 0.02, 0.07, 0.12, 0.17, 0.22
            items.append({
                "id": f"s{i+1:03d}",
                "original": f"测试句子{i+1}。",
                "noisy": f"测式句子{i+1}。",
                "noise_type": nt,
                "noise_rate": 0.15,
                "exact_match": acr < 0.05,
                "normalized_edit_distance": acr,
                "corruption_rate": acr,
                "actual_corruption_rate": acr,
                "num_eligible_chars": 10,
                "num_changed_chars": i,
                "num_attempted_changes": i,
                "domain": "test",
                "grade_band": "K-5",
            })
    return items


class TestSelectAnnotationSamples:
    """select_annotation_samples filters and samples correctly."""

    def test_filters_by_actual_cr(self, tmp_path) -> None:
        items = _make_sweep_items()
        inp = tmp_path / "sweep.jsonl"
        out = tmp_path / "ann.jsonl"
        write_jsonl(inp, items)

        result = select_annotation_samples(
            sweep_items_path=inp,
            output_path=out,
            target_noise_types=["homophone"],
            min_actual_cr=0.05,
            max_actual_cr=0.15,
            max_per_noise_type=10,
        )

        # Should only include items with acr in [0.05, 0.15]: items 2,3,4 (acr=0.07,0.12,0.17)
        # 0.17 > 0.15, so only 0.07 and 0.12 → 2 items
        assert result["total_selected"] == 2
        assert result["per_noise_type"]["homophone"] == 2

    def test_max_per_noise_type(self, tmp_path) -> None:
        items = _make_sweep_items()
        inp = tmp_path / "sweep.jsonl"
        out = tmp_path / "ann.jsonl"
        write_jsonl(inp, items)

        result = select_annotation_samples(
            sweep_items_path=inp,
            output_path=out,
            target_noise_types=["homophone"],
            min_actual_cr=0.0,
            max_actual_cr=1.0,
            max_per_noise_type=2,
        )

        assert result["total_selected"] == 2

    def test_output_fields_complete(self, tmp_path) -> None:
        items = _make_sweep_items()
        inp = tmp_path / "sweep.jsonl"
        out = tmp_path / "ann.jsonl"
        write_jsonl(inp, items)

        select_annotation_samples(
            sweep_items_path=inp,
            output_path=out,
            target_noise_types=["homophone"],
            min_actual_cr=0.0,
            max_actual_cr=1.0,
            max_per_noise_type=3,
        )

        with open(out, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]

        assert len(rows) > 0
        required = {
            "id", "original", "noisy", "noise_type", "requested_rate",
            "actual_corruption_rate", "domain", "grade_band",
            "changed_positions", "human_readability", "human_recoverability",
            "semantic_ambiguity", "human_recovered_text", "notes",
        }
        for row in rows:
            assert required.issubset(set(row.keys()))
            assert row["human_readability"] is None
            assert row["human_recovered_text"] == ""

    def test_multiple_noise_types(self, tmp_path) -> None:
        items = _make_sweep_items()
        inp = tmp_path / "sweep.jsonl"
        out = tmp_path / "ann.jsonl"
        write_jsonl(inp, items)

        result = select_annotation_samples(
            sweep_items_path=inp,
            output_path=out,
            target_noise_types=["homophone", "random_char"],
            min_actual_cr=0.0,
            max_actual_cr=1.0,
            max_per_noise_type=3,
        )

        assert "homophone" in result["per_noise_type"]
        assert "random_char" in result["per_noise_type"]

    def test_empty_when_no_match(self, tmp_path) -> None:
        items = _make_sweep_items()
        inp = tmp_path / "sweep.jsonl"
        out = tmp_path / "ann.jsonl"
        write_jsonl(inp, items)

        result = select_annotation_samples(
            sweep_items_path=inp,
            output_path=out,
            target_noise_types=["homophone"],
            min_actual_cr=0.99,
            max_actual_cr=1.0,
        )

        assert result["total_selected"] == 0

    def test_alias_resolution(self, tmp_path) -> None:
        items = _make_sweep_items()
        inp = tmp_path / "sweep.jsonl"
        out = tmp_path / "ann.jsonl"
        write_jsonl(inp, items)

        result = select_annotation_samples(
            sweep_items_path=inp,
            output_path=out,
            target_noise_types=["homophone_like"],
            min_actual_cr=0.0,
            max_actual_cr=1.0,
            max_per_noise_type=5,
        )

        assert result["total_selected"] > 0
