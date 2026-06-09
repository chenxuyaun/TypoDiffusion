"""Tests for quality_gate module."""

import json
import pytest

from denoise_lab.dataset import write_jsonl
from denoise_lab.quality_gate import (
    analyze_sweep_quality,
    write_sweep_quality_markdown,
    analyze_annotation_sample_quality,
    write_annotation_quality_markdown,
)


def _make_sweep_items(path, noise_types=None, n_per_type=10):
    """Create synthetic sweep items."""
    if noise_types is None:
        noise_types = ["homophone", "visual"]
    items = []
    for nt in noise_types:
        for i in range(n_per_type):
            acr = 0.05 + (i % 5) * 0.04  # 0.05, 0.09, 0.13, 0.17, 0.21
            items.append({
                "id": f"s{i+1:03d}", "original": f"句子{i+1}。", "noisy": f"噪句{i+1}。",
                "noise_type": nt, "noise_rate": 0.15,
                "actual_corruption_rate": acr,
                "exact_match": acr < 0.10,
                "num_changed_chars": max(1, int(acr * 10)),
                "num_eligible_chars": 10,
                "domain": "music_class", "grade_band": "K-5",
            })
    write_jsonl(path, items)


def _make_annotation_items(path, labeled=True, n=10):
    """Create synthetic annotation items."""
    items = []
    domains = ["music_class", "art_class", "school_life"]
    for i in range(n):
        item = {
            "id": f"s{i+1:03d}", "original": f"句子{i+1}。", "noisy": f"噪句{i+1}。",
            "noise_type": "homophone", "actual_corruption_rate": 0.1,
            "domain": domains[i % len(domains)], "grade_band": "K-5",
            "human_readability": 4 if labeled else None,
            "human_recoverability": 5 if labeled else None,
            "semantic_ambiguity": 1 if labeled else None,
        }
        items.append(item)
    write_jsonl(path, items)


class TestAnalyzeSweepQuality:
    def test_by_noise_type(self, tmp_path) -> None:
        inp = tmp_path / "sweep.jsonl"
        out = tmp_path / "quality.json"
        _make_sweep_items(inp, ["homophone", "visual"], 10)

        report = analyze_sweep_quality(inp, out, min_actual_cr=0.05, max_actual_cr=0.20)
        assert "homophone" in report["by_noise_type"]
        assert "visual" in report["by_noise_type"]
        assert report["overall"]["num_items"] == 20

    def test_eligible_in_range(self, tmp_path) -> None:
        inp = tmp_path / "sweep.jsonl"
        out = tmp_path / "quality.json"
        _make_sweep_items(inp, ["homophone"], 10)

        report = analyze_sweep_quality(inp, out, min_actual_cr=0.05, max_actual_cr=0.20)
        nt_data = report["by_noise_type"]["homophone"]
        assert nt_data["eligible_items_in_cr_range"] > 0

    def test_recommendation_ok(self, tmp_path) -> None:
        inp = tmp_path / "sweep.jsonl"
        out = tmp_path / "quality.json"
        # Create 50 items, many in range.
        _make_sweep_items(inp, ["homophone"], 50)
        report = analyze_sweep_quality(inp, out, min_actual_cr=0.03, max_actual_cr=0.25)
        assert report["by_noise_type"]["homophone"]["recommendation"] == "OK"

    def test_recommendation_low(self, tmp_path) -> None:
        inp = tmp_path / "sweep.jsonl"
        out = tmp_path / "quality.json"
        # Only 2 items.
        _make_sweep_items(inp, ["homophone"], 2)
        report = analyze_sweep_quality(inp, out, min_actual_cr=0.05, max_actual_cr=0.10)
        rec = report["by_noise_type"]["homophone"]["recommendation"]
        assert "Low" in rec or "No eligible" in rec

    def test_writes_json(self, tmp_path) -> None:
        inp = tmp_path / "sweep.jsonl"
        out = tmp_path / "quality.json"
        _make_sweep_items(inp)
        analyze_sweep_quality(inp, out)
        assert out.exists()


class TestWriteSweepQualityMarkdown:
    def test_generates_md(self, tmp_path) -> None:
        inp = tmp_path / "sweep.jsonl"
        json_path = tmp_path / "quality.json"
        md_path = tmp_path / "quality.md"
        _make_sweep_items(inp)
        analyze_sweep_quality(inp, json_path)
        write_sweep_quality_markdown(json_path, md_path)
        assert md_path.exists()
        content = md_path.read_text(encoding="utf-8")
        assert "Sweep Quality Report" in content


class TestAnalyzeAnnotationSampleQuality:
    def test_by_noise_type(self, tmp_path) -> None:
        inp = tmp_path / "ann.jsonl"
        out = tmp_path / "quality.json"
        _make_annotation_items(inp, labeled=True)
        report = analyze_annotation_sample_quality(inp, out)
        assert report["total_samples"] == 10
        assert report["by_noise_type"]["homophone"] == 10

    def test_missing_fields_unlabeled(self, tmp_path) -> None:
        inp = tmp_path / "ann.jsonl"
        out = tmp_path / "quality.json"
        _make_annotation_items(inp, labeled=False)
        report = analyze_annotation_sample_quality(inp, out)
        assert report["missing_human_fields"] == 10

    def test_duplicate_detection(self, tmp_path) -> None:
        """Duplicate noisy texts should be detected."""
        items = [
            {"id": "s001", "original": "a。", "noisy": "x。", "noise_type": "h", "domain": "d", "human_readability": 4},
            {"id": "s002", "original": "b。", "noisy": "x。", "noise_type": "h", "domain": "d", "human_readability": 3},
        ]
        inp = tmp_path / "ann.jsonl"
        out = tmp_path / "quality.json"
        write_jsonl(inp, items)
        report = analyze_annotation_sample_quality(inp, out)
        assert report["duplicate_noisy_count"] == 1

    def test_recommendations(self, tmp_path) -> None:
        inp = tmp_path / "ann.jsonl"
        out = tmp_path / "quality.json"
        _make_annotation_items(inp, labeled=False)
        report = analyze_annotation_sample_quality(inp, out)
        recs = report["recommendations"]
        assert any("not started" in r.lower() for r in recs)


class TestWriteAnnotationQualityMarkdown:
    def test_generates_md(self, tmp_path) -> None:
        inp = tmp_path / "ann.jsonl"
        json_path = tmp_path / "quality.json"
        md_path = tmp_path / "quality.md"
        _make_annotation_items(inp)
        analyze_annotation_sample_quality(inp, json_path)
        write_annotation_quality_markdown(json_path, md_path)
        assert md_path.exists()
        content = md_path.read_text(encoding="utf-8")
        assert "Annotation Sample Quality" in content
