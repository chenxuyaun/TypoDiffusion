"""Tests for denoise_lab.baseline_eval module."""

import csv
import json

import pytest

from denoise_lab.baseline_eval import evaluate_denoiser_on_annotations, summarize_denoiser_results
from denoise_lab.dataset import write_jsonl


# Synthetic annotation items for testing.
_SAMPLE_ITEMS = [
    {
        "id": "test01",
        "original": "今天天气好。",
        "noisy": "今添天气好。",
        "noise_type": "homophone",
        "requested_rate": 0.1,
        "actual_corruption_rate": 0.1,
        "domain": "test",
        "grade_band": "K-5",
        "changed_positions": [
            {"index": 1, "original_char": "天", "noisy_char": "添", "operation": "replace"},
        ],
        "human_readability": 4,
        "human_recoverability": 5,
        "semantic_ambiguity": 1,
        "human_recovered_text": "",
        "notes": "",
    },
    {
        "id": "test02",
        "original": "老师好。",
        "noisy": "帅好。",
        "noise_type": "visual",
        "requested_rate": 0.3,
        "actual_corruption_rate": 0.33,
        "domain": "test",
        "grade_band": "K-5",
        "changed_positions": [
            {"index": 0, "original_char": "老", "noisy_char": "帅", "operation": "replace"},
            {"index": 1, "original_char": "师", "noisy_char": "", "operation": "delete"},
        ],
        "human_readability": 3,
        "human_recoverability": 3,
        "semantic_ambiguity": 2,
        "human_recovered_text": "",
        "notes": "",
    },
]


class TestEvaluateDenoiserOnAnnotations:
    def test_writes_jsonl(self, tmp_path) -> None:
        inp = tmp_path / "ann.jsonl"
        out = tmp_path / "results.jsonl"
        write_jsonl(inp, _SAMPLE_ITEMS)

        results = evaluate_denoiser_on_annotations(inp, out, "copy")
        assert out.exists()
        assert len(results) == 2

    def test_copy_predicted_equals_noisy(self, tmp_path) -> None:
        inp = tmp_path / "ann.jsonl"
        out = tmp_path / "results.jsonl"
        write_jsonl(inp, _SAMPLE_ITEMS)

        results = evaluate_denoiser_on_annotations(inp, out, "copy")
        for r in results:
            assert r["predicted"] == r["noisy"]

    def test_output_has_required_fields(self, tmp_path) -> None:
        inp = tmp_path / "ann.jsonl"
        out = tmp_path / "results.jsonl"
        write_jsonl(inp, _SAMPLE_ITEMS)

        results = evaluate_denoiser_on_annotations(inp, out, "copy")
        required = {
            "id", "noise_type", "original", "noisy", "predicted",
            "denoiser", "exact_match", "char_accuracy",
            "normalized_edit_distance",
        }
        for r in results:
            assert required.issubset(set(r.keys()))

    def test_oracle_better_than_copy_for_replace(self, tmp_path) -> None:
        inp = tmp_path / "ann.jsonl"
        copy_out = tmp_path / "copy.jsonl"
        oracle_out = tmp_path / "oracle.jsonl"
        write_jsonl(inp, _SAMPLE_ITEMS)

        copy_res = evaluate_denoiser_on_annotations(inp, copy_out, "copy")
        oracle_res = evaluate_denoiser_on_annotations(inp, oracle_out, "oracle_map")

        # Oracle should have better or equal char_accuracy for the homophone item.
        for c, o in zip(copy_res, oracle_res):
            assert o["char_accuracy"] >= c["char_accuracy"]


class TestSummarizeDenoiserResults:
    def test_writes_csv(self, tmp_path) -> None:
        inp = tmp_path / "ann.jsonl"
        results_path = tmp_path / "results.jsonl"
        csv_path = tmp_path / "summary.csv"
        write_jsonl(inp, _SAMPLE_ITEMS)

        evaluate_denoiser_on_annotations(inp, results_path, "copy")
        summary = summarize_denoiser_results(results_path, csv_path)

        assert csv_path.exists()
        assert len(summary) > 0

        with open(csv_path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert len(rows) == len(summary)

    def test_summary_has_human_scores(self, tmp_path) -> None:
        inp = tmp_path / "ann.jsonl"
        results_path = tmp_path / "results.jsonl"
        csv_path = tmp_path / "summary.csv"
        write_jsonl(inp, _SAMPLE_ITEMS)

        evaluate_denoiser_on_annotations(inp, results_path, "copy")
        summary = summarize_denoiser_results(results_path, csv_path)

        for row in summary:
            assert "avg_human_readability" in row
            assert "exact_match_rate" in row
