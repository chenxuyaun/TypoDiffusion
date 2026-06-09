"""Tests for report generation with round 2 data."""

import csv
import pytest

from denoise_lab.report import generate_research_report


class TestReportRound2:
    def test_with_seed_summary_path(self, tmp_path) -> None:
        """Report should include Dataset Expansion when seed_summary_path provided."""
        ann_csv = tmp_path / "ann.csv"
        with open(ann_csv, "w") as f:
            f.write("noise_type,num_items\nhomophone,10\n")

        seed_md = tmp_path / "seed_summary.md"
        seed_md.write_text("# Seed Summary\n\nTotal: 200 sentences\n", encoding="utf-8")

        report = generate_research_report(
            annotation_summary_path=str(ann_csv),
            baseline_summary_paths={},
            output_md_path=str(tmp_path / "report.md"),
            seed_summary_path=str(seed_md),
        )
        assert "Dataset Expansion" in report

    def test_with_agreement_path(self, tmp_path) -> None:
        """Report should include Annotation Reliability when agreement path provided."""
        ann_csv = tmp_path / "ann.csv"
        with open(ann_csv, "w") as f:
            f.write("noise_type,num_items\nhomophone,10\n")

        agreement_csv = tmp_path / "agreement.csv"
        with open(agreement_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["metric", "annotator_a", "annotator_b",
                                                    "num_overlap", "exact_agreement"])
            writer.writeheader()
            writer.writerow({"metric": "human_readability", "annotator_a": "a1",
                             "annotator_b": "a2", "num_overlap": "10", "exact_agreement": "0.8"})

        report = generate_research_report(
            annotation_summary_path=str(ann_csv),
            baseline_summary_paths={},
            output_md_path=str(tmp_path / "report.md"),
            agreement_summary_path=str(agreement_csv),
        )
        assert "Annotation Reliability" in report
        assert "0.8" in report

    def test_without_round2_files(self, tmp_path) -> None:
        """Report should still generate without round 2 files."""
        ann_csv = tmp_path / "ann.csv"
        with open(ann_csv, "w") as f:
            f.write("noise_type,num_items\n")

        report = generate_research_report(
            annotation_summary_path=str(ann_csv),
            baseline_summary_paths={},
            output_md_path=str(tmp_path / "report.md"),
        )
        assert "Dataset Expansion" in report
        assert "Not available" in report or "missing" in report.lower()
