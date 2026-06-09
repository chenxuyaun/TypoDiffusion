"""Tests for confusion_report module."""

import json
import pytest

from denoise_lab.confusion_report import (
    get_confusion_map_stats,
    analyze_confusion_coverage_on_seed,
    write_confusion_coverage_markdown,
)
from denoise_lab.dataset import write_jsonl


class TestGetConfusionMapStats:
    def test_returns_key_counts(self) -> None:
        stats = get_confusion_map_stats()
        assert stats["homophone_num_keys"] > 0
        assert stats["visual_num_keys"] > 0

    def test_homophone_at_least_180(self) -> None:
        stats = get_confusion_map_stats()
        assert stats["homophone_num_keys"] >= 180, (
            f"HOMOPHONE_MAP has {stats['homophone_num_keys']} keys, need >= 180"
        )

    def test_visual_at_least_180(self) -> None:
        stats = get_confusion_map_stats()
        assert stats["visual_num_keys"] >= 180, (
            f"VISUAL_MAP has {stats['visual_num_keys']} keys, need >= 180"
        )

    def test_sample_format(self) -> None:
        stats = get_confusion_map_stats()
        assert len(stats["homophone_sample"]) > 0
        key, val = stats["homophone_sample"][0]
        assert isinstance(key, str) and len(key) == 1
        assert isinstance(val, str) and len(val) == 1


class TestAnalyzeConfusionCoverageOnSeed:
    def test_returns_coverage(self, tmp_path) -> None:
        rows = [
            {"id": "t1", "text": "今天我们在音乐课上学习了节奏。", "domain": "music_class", "grade_band": "K-5"},
            {"id": "t2", "text": "老师教我们画太阳和小花。", "domain": "art_class", "grade_band": "K-5"},
        ]
        p = tmp_path / "seeds.jsonl"
        write_jsonl(p, rows)

        report = analyze_confusion_coverage_on_seed(p, tmp_path / "coverage.json")

        assert report["num_sentences"] == 2
        assert "homophone" in report
        assert "visual" in report
        assert report["homophone"]["coverage"] > 0
        assert report["visual"]["coverage"] > 0

    def test_writes_json(self, tmp_path) -> None:
        rows = [{"id": "t1", "text": "今天好。", "domain": "test", "grade_band": "K-5"}]
        p = tmp_path / "seeds.jsonl"
        out = tmp_path / "coverage.json"
        write_jsonl(p, rows)

        analyze_confusion_coverage_on_seed(p, out)
        assert out.exists()


class TestWriteConfusionCoverageMarkdown:
    def test_generates_md(self, tmp_path) -> None:
        rows = [{"id": "t1", "text": "今天我们在音乐课上学习了节奏。", "domain": "music_class", "grade_band": "K-5"}]
        p = tmp_path / "seeds.jsonl"
        json_path = tmp_path / "coverage.json"
        md_path = tmp_path / "coverage.md"
        write_jsonl(p, rows)
        analyze_confusion_coverage_on_seed(p, json_path)

        write_confusion_coverage_markdown(json_path, md_path)
        assert md_path.exists()
        content = md_path.read_text(encoding="utf-8")
        assert "Confusion Map Coverage" in content
        assert "homophone" in content.lower() or "Homophone" in content
