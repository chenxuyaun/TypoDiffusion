"""Tests for report generation with quality gate data."""

import json
import pytest

from denoise_lab.report import generate_research_report


class TestReportQualityGate:
    def test_with_sweep_quality(self, tmp_path) -> None:
        ann_csv = tmp_path / "ann.csv"
        ann_csv.write_text("noise_type,num_items\nhomophone,10\n", encoding="utf-8")

        quality_json = tmp_path / "sweep_quality.json"
        quality_json.write_text(json.dumps({
            "overall": {"num_items": 100, "num_noise_types": 5, "target_range": [0.05, 0.20]},
            "by_noise_type": {"homophone": {"total_items": 20, "eligible_items_in_cr_range": 15, "avg_actual_cr": 0.12, "recommendation": "OK"}},
        }), encoding="utf-8")

        report = generate_research_report(
            annotation_summary_path=str(ann_csv),
            baseline_summary_paths={},
            output_md_path=str(tmp_path / "report.md"),
            round2_sweep_quality_path=str(quality_json),
        )
        assert "Round 2 Quality Gate" in report
        assert "homophone" in report

    def test_with_annotation_quality(self, tmp_path) -> None:
        ann_csv = tmp_path / "ann.csv"
        ann_csv.write_text("noise_type,num_items\n", encoding="utf-8")

        ann_quality = tmp_path / "ann_quality.json"
        ann_quality.write_text(json.dumps({
            "total_samples": 50, "by_noise_type": {"homophone": 10},
            "recommendations": ["Annotation not started yet."],
        }), encoding="utf-8")

        report = generate_research_report(
            annotation_summary_path=str(ann_csv),
            baseline_summary_paths={},
            output_md_path=str(tmp_path / "report.md"),
            round2_annotation_quality_path=str(ann_quality),
        )
        assert "Annotation not started" in report

    def test_without_quality_files(self, tmp_path) -> None:
        ann_csv = tmp_path / "ann.csv"
        ann_csv.write_text("noise_type,num_items\n", encoding="utf-8")

        report = generate_research_report(
            annotation_summary_path=str(ann_csv),
            baseline_summary_paths={},
            output_md_path=str(tmp_path / "report.md"),
        )
        assert "Round 2 Quality Gate" in report
        assert "Not available" in report
