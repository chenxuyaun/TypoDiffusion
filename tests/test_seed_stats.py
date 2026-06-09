"""Tests for seed_stats module."""

import json
import pytest

from denoise_lab.dataset import write_jsonl
from denoise_lab.seed_stats import summarize_seed_sentences, write_seed_summary_markdown


def _make_seed_file(path, n=10):
    rows = []
    domains = ["music_class", "art_class", "school_life"]
    for i in range(n):
        rows.append({
            "id": f"t{i+1:03d}",
            "text": f"今天我们在教室里学习了第{i+1}课的内容。",
            "domain": domains[i % len(domains)],
            "grade_band": "K-5",
        })
    write_jsonl(path, rows)


class TestSummarizeSeedSentences:
    def test_domain_counts(self, tmp_path) -> None:
        p = tmp_path / "seeds.jsonl"
        _make_seed_file(p, n=9)
        summary = summarize_seed_sentences(p)
        assert summary["num_sentences"] == 9
        assert summary["domain_counts"]["music_class"] == 3

    def test_avg_length(self, tmp_path) -> None:
        p = tmp_path / "seeds.jsonl"
        _make_seed_file(p, n=5)
        summary = summarize_seed_sentences(p)
        assert summary["avg_length"] > 0
        assert summary["min_length"] > 0
        assert summary["max_length"] >= summary["min_length"]

    def test_top_chars(self, tmp_path) -> None:
        p = tmp_path / "seeds.jsonl"
        _make_seed_file(p, n=5)
        summary = summarize_seed_sentences(p)
        assert len(summary["top_chars"]) > 0
        assert "char" in summary["top_chars"][0]
        assert "count" in summary["top_chars"][0]

    def test_empty_file(self, tmp_path) -> None:
        p = tmp_path / "empty.jsonl"
        p.write_text("")
        summary = summarize_seed_sentences(p)
        assert summary["num_sentences"] == 0


class TestWriteSeedSummaryMarkdown:
    def test_generates_md(self, tmp_path) -> None:
        p = tmp_path / "seeds.jsonl"
        out = tmp_path / "summary.md"
        _make_seed_file(p, n=5)
        summary = summarize_seed_sentences(p)
        write_seed_summary_markdown(summary, out)
        assert out.exists()
        content = out.read_text(encoding="utf-8")
        assert "Seed Sentence Summary" in content
        assert "music_class" in content

    def test_low_domain_warning(self, tmp_path) -> None:
        summary = {
            "num_sentences": 5,
            "domain_counts": {"music_class": 3, "art_class": 2},
            "grade_band_counts": {"K-5": 5},
            "avg_length": 10.0, "min_length": 8, "max_length": 12,
            "top_chars": [],
        }
        out = tmp_path / "summary.md"
        write_seed_summary_markdown(summary, out)
        content = out.read_text(encoding="utf-8")
        assert "WARNING" in content or "below" in content.lower()
