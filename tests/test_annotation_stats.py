"""Tests for denoise_lab.annotation_stats module."""

import csv
import json

import pytest

from denoise_lab.annotation_stats import summarize_annotation_file
from denoise_lab.dataset import write_jsonl


def _make_annotation_items(labeled: bool = False):
    """Create synthetic annotation items."""
    items = []
    for nt in ["homophone", "random_char"]:
        for i in range(3):
            item = {
                "id": f"s{i+1:03d}",
                "original": f"测试句子{i+1}。",
                "noisy": f"测式句子{i+1}。",
                "noise_type": nt,
                "requested_rate": 0.15,
                "actual_corruption_rate": 0.05 + i * 0.05,
                "domain": "test",
                "grade_band": "K-5",
                "changed_positions": [],
                "human_readability": None,
                "human_recoverability": None,
                "semantic_ambiguity": None,
                "human_recovered_text": "",
                "notes": "",
            }
            if labeled:
                item["human_readability"] = 3 + i % 3
                item["human_recoverability"] = 4
                item["semantic_ambiguity"] = 2
            items.append(item)
    return items


class TestSummarizeAnnotationFile:
    """summarize_annotation_file generates CSV and MD output."""

    def test_unlabeled_generates_files(self, tmp_path) -> None:
        inp = tmp_path / "ann.jsonl"
        csv_path = tmp_path / "summary.csv"
        md_path = tmp_path / "summary.md"
        write_jsonl(inp, _make_annotation_items(labeled=False))

        result = summarize_annotation_file(inp, csv_path, md_path)

        assert csv_path.exists()
        assert md_path.exists()
        assert result["total_items"] == 6
        assert result["total_unlabeled"] == 6

        # CSV should have 2 rows (2 noise types).
        with open(csv_path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert len(rows) == 2

        # Avg fields should be empty strings.
        for row in rows:
            assert row["avg_human_readability"] == ""
            assert row["num_unlabeled"] == "3"

    def test_labeled_computes_averages(self, tmp_path) -> None:
        inp = tmp_path / "ann.jsonl"
        csv_path = tmp_path / "summary.csv"
        md_path = tmp_path / "summary.md"
        write_jsonl(inp, _make_annotation_items(labeled=True))

        result = summarize_annotation_file(inp, csv_path, md_path)

        assert result["total_unlabeled"] == 0

        with open(csv_path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        for row in rows:
            assert row["avg_human_readability"] != ""
            assert row["num_unlabeled"] == "0"
            # Verify average is a valid float.
            assert float(row["avg_human_readability"]) > 0

    def test_partial_labeled(self, tmp_path) -> None:
        """Some items labeled, some not."""
        items = _make_annotation_items(labeled=False)
        # Label first 2 items.
        items[0]["human_readability"] = 4
        items[0]["human_recoverability"] = 5
        items[0]["semantic_ambiguity"] = 1
        items[1]["human_readability"] = 3
        items[1]["human_recoverability"] = 3
        items[1]["semantic_ambiguity"] = 2

        inp = tmp_path / "ann.jsonl"
        csv_path = tmp_path / "summary.csv"
        md_path = tmp_path / "summary.md"
        write_jsonl(inp, items)

        result = summarize_annotation_file(inp, csv_path, md_path)

        assert result["total_unlabeled"] == 4

        with open(csv_path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        # homophone group: 3 items, 2 labeled → avg_readability = (4+3)/2 = 3.5
        homo_row = [r for r in rows if r["noise_type"] == "homophone"][0]
        assert homo_row["avg_human_readability"] == "3.5"
        assert homo_row["num_unlabeled"] == "1"

    def test_md_contains_warning_when_unlabeled(self, tmp_path) -> None:
        inp = tmp_path / "ann.jsonl"
        csv_path = tmp_path / "summary.csv"
        md_path = tmp_path / "summary.md"
        write_jsonl(inp, _make_annotation_items(labeled=False))

        summarize_annotation_file(inp, csv_path, md_path)

        md_content = md_path.read_text(encoding="utf-8")
        assert "unlabeled" in md_content.lower()
