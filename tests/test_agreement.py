"""Tests for agreement module."""

import csv
import json
import pytest

from denoise_lab.dataset import write_jsonl
from denoise_lab.agreement import (
    normalize_annotator_file,
    merge_annotator_files,
    compute_pairwise_agreement,
    compute_score_variance,
)


def _make_annotated_file(path, annotator_id=None, scores=None):
    """Create a minimal annotation file."""
    items = []
    default_scores = {"human_readability": 4, "human_recoverability": 5, "semantic_ambiguity": 1}
    s = scores or default_scores
    for i in range(3):
        item = {
            "id": f"s{i+1:03d}", "original": f"句子{i+1}。", "noisy": f"噪句{i+1}。",
            "noise_type": "homophone", "actual_corruption_rate": 0.1,
            "human_readability": s["human_readability"],
            "human_recoverability": s["human_recoverability"],
            "semantic_ambiguity": s["semantic_ambiguity"],
        }
        if annotator_id:
            item["annotator_id"] = annotator_id
        items.append(item)
    write_jsonl(path, items)


class TestNormalizeAnnotatorFile:
    def test_adds_annotator_id(self, tmp_path) -> None:
        inp = tmp_path / "ann.jsonl"
        out = tmp_path / "norm.jsonl"
        _make_annotated_file(inp)

        items = normalize_annotator_file(inp, "a1", out)
        assert all(it["annotator_id"] == "a1" for it in items)


class TestMergeAnnotatorFiles:
    def test_merges_long_format(self, tmp_path) -> None:
        f1 = tmp_path / "a1.jsonl"
        f2 = tmp_path / "a2.jsonl"
        _make_annotated_file(f1, "a1")
        _make_annotated_file(f2, "a2")

        merged = merge_annotator_files([f1, f2], tmp_path / "merged.jsonl")
        assert len(merged) == 6
        annotators = {it["annotator_id"] for it in merged}
        assert annotators == {"a1", "a2"}


class TestComputePairwiseAgreement:
    def test_perfect_agreement(self, tmp_path) -> None:
        f1 = tmp_path / "a1.jsonl"
        f2 = tmp_path / "a2.jsonl"
        _make_annotated_file(f1, "a1", {"human_readability": 4, "human_recoverability": 5, "semantic_ambiguity": 1})
        _make_annotated_file(f2, "a2", {"human_readability": 4, "human_recoverability": 5, "semantic_ambiguity": 1})

        merged_path = tmp_path / "merged.jsonl"
        merge_annotator_files([f1, f2], merged_path)

        results = compute_pairwise_agreement(merged_path, tmp_path / "agreement.csv")
        assert len(results) == 3  # 3 metrics
        for r in results:
            assert r["exact_agreement"] == 1.0
            assert r["num_overlap"] == 3

    def test_no_agreement(self, tmp_path) -> None:
        f1 = tmp_path / "a1.jsonl"
        f2 = tmp_path / "a2.jsonl"
        _make_annotated_file(f1, "a1", {"human_readability": 4, "human_recoverability": 5, "semantic_ambiguity": 1})
        _make_annotated_file(f2, "a2", {"human_readability": 2, "human_recoverability": 3, "semantic_ambiguity": 5})

        merged_path = tmp_path / "merged.jsonl"
        merge_annotator_files([f1, f2], merged_path)

        results = compute_pairwise_agreement(merged_path, tmp_path / "agreement.csv")
        for r in results:
            assert r["exact_agreement"] == 0.0


class TestComputeScoreVariance:
    def test_variance_output(self, tmp_path) -> None:
        f1 = tmp_path / "a1.jsonl"
        f2 = tmp_path / "a2.jsonl"
        _make_annotated_file(f1, "a1", {"human_readability": 4, "human_recoverability": 5, "semantic_ambiguity": 1})
        _make_annotated_file(f2, "a2", {"human_readability": 2, "human_recoverability": 5, "semantic_ambiguity": 3})

        merged_path = tmp_path / "merged.jsonl"
        merge_annotator_files([f1, f2], merged_path)

        results = compute_score_variance(merged_path, tmp_path / "variance.csv")
        assert len(results) > 0
        # Find readability variance for s001.
        readability_rows = [r for r in results if r["metric"] == "human_readability" and r["id"] == "s001"]
        assert len(readability_rows) == 1
        assert readability_rows[0]["score_range"] == 2  # 4 - 2
        assert readability_rows[0]["mean_score"] == 3.0

    def test_missing_scores_handled(self, tmp_path) -> None:
        """Items with null scores should not crash."""
        items = [{
            "id": "s001", "noise_type": "homophone",
            "human_readability": None, "human_recoverability": None, "semantic_ambiguity": None,
            "annotator_id": "a1",
        }]
        path = tmp_path / "merged.jsonl"
        write_jsonl(path, items)

        results = compute_score_variance(path, tmp_path / "variance.csv")
        # Should not crash, results should have empty scores.
        assert len(results) == 3
        for r in results:
            assert r["mean_score"] == ""
