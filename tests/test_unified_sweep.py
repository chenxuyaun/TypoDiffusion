"""Tests for unified threshold sweep (no real model needed)."""

import csv
import json
import os

import pytest

from denoise_lab.sweep_unified import run_unified_threshold_sweep, DEFAULT_CONFIGS


class TestRunUnifiedThresholdSweep:
    """Test sweep using monkeypatched evaluate function."""

    def test_creates_output_dir(self, tmp_path, monkeypatch) -> None:
        """Sweep should create the output directory."""
        output_dir = tmp_path / "sweep_output"

        # Monkeypatch the evaluate function to return fake results.
        def fake_evaluate(input_path, output_path, model_name_or_path="fake",
                          top_k=5, min_confidence=0.2, min_score_delta=0.0,
                          max_rounds=3, replace_max_positions=5,
                          insert_max_positions=20, score_max_positions=20,
                          max_items=None):
            fake_results = [
                {
                    "id": "test01", "noise_type": "homophone", "original": "今天好。",
                    "noisy": "今添好。", "predicted": "今天好。",
                    "denoiser": "mlm_unified_edit", "exact_match": True,
                    "char_accuracy": 1.0, "normalized_edit_distance": 0.0,
                    "num_rounds": 1, "num_edits": 1, "num_replaces": 1, "num_inserts": 0,
                    "num_replace_candidates_considered": 2, "num_insert_candidates_considered": 0,
                    "num_scoring_calls_estimate": 2, "trace": [],
                    "human_readability": 4, "human_recoverability": 5, "semantic_ambiguity": 1,
                },
            ]
            from denoise_lab.dataset import write_jsonl
            write_jsonl(output_path, fake_results)
            return fake_results

        monkeypatch.setattr(
            "denoise_lab.sweep_unified.evaluate_unified_edit_mlm_on_annotations",
            fake_evaluate,
        )

        # Create a minimal input file.
        input_path = tmp_path / "input.jsonl"
        with open(input_path, "w", encoding="utf-8") as f:
            f.write('{"id":"test01","original":"今天好。","noisy":"今添好。","noise_type":"homophone","requested_rate":0.1,"actual_corruption_rate":0.1,"domain":"test","grade_band":"K-5","changed_positions":[],"human_readability":4,"human_recoverability":5,"semantic_ambiguity":1,"human_recovered_text":"","notes":""}\n')

        configs = [
            {"min_confidence": 0.2, "min_score_delta": 0.0, "max_rounds": 1,
             "replace_max_positions": 3, "insert_max_positions": 3, "score_max_positions": 5},
        ]

        result = run_unified_threshold_sweep(
            input_path=input_path,
            output_dir=output_dir,
            model_name_or_path="fake",
            configs=configs,
        )

        assert output_dir.exists()
        assert os.path.exists(result["summary_path"])

    def test_per_config_output_files(self, tmp_path, monkeypatch) -> None:
        """Each config should have its own subdirectory with results."""
        output_dir = tmp_path / "sweep"

        def fake_evaluate(input_path, output_path, **kwargs):
            from denoise_lab.dataset import write_jsonl
            write_jsonl(output_path, [])
            return []

        monkeypatch.setattr(
            "denoise_lab.sweep_unified.evaluate_unified_edit_mlm_on_annotations",
            fake_evaluate,
        )

        input_path = tmp_path / "input.jsonl"
        with open(input_path, "w", encoding="utf-8") as f:
            f.write('{"id":"t","original":"a","noisy":"b","noise_type":"x","requested_rate":0,"actual_corruption_rate":0,"domain":"","grade_band":"","changed_positions":[],"human_readability":null,"human_recoverability":null,"semantic_ambiguity":null,"human_recovered_text":"","notes":""}\n')

        configs = [
            {"min_confidence": 0.2, "min_score_delta": 0.0, "max_rounds": 1,
             "replace_max_positions": 3, "insert_max_positions": 3, "score_max_positions": 5},
            {"min_confidence": 0.35, "min_score_delta": 0.0, "max_rounds": 1,
             "replace_max_positions": 3, "insert_max_positions": 3, "score_max_positions": 5},
        ]

        run_unified_threshold_sweep(
            input_path=input_path, output_dir=output_dir,
            model_name_or_path="fake", configs=configs,
        )

        assert (output_dir / "cfg_00").exists()
        assert (output_dir / "cfg_01").exists()
        assert (output_dir / "cfg_00" / "results.jsonl").exists()

    def test_summary_has_config_id(self, tmp_path, monkeypatch) -> None:
        """Summary CSV should include config_id and avg_char_accuracy."""
        output_dir = tmp_path / "sweep"

        def fake_evaluate(input_path, output_path, **kwargs):
            from denoise_lab.dataset import write_jsonl
            fake = [{
                "id": "t", "noise_type": "homophone", "original": "今天好。",
                "noisy": "今添好。", "predicted": "今天好。",
                "denoiser": "mlm_unified_edit", "exact_match": True,
                "char_accuracy": 1.0, "normalized_edit_distance": 0.0,
                "num_rounds": 1, "num_edits": 1, "num_replaces": 1, "num_inserts": 0,
                "num_replace_candidates_considered": 1, "num_insert_candidates_considered": 0,
                "num_scoring_calls_estimate": 1, "trace": [],
                "human_readability": 4, "human_recoverability": 5, "semantic_ambiguity": 1,
            }]
            write_jsonl(output_path, fake)
            return fake

        monkeypatch.setattr(
            "denoise_lab.sweep_unified.evaluate_unified_edit_mlm_on_annotations",
            fake_evaluate,
        )

        input_path = tmp_path / "input.jsonl"
        with open(input_path, "w", encoding="utf-8") as f:
            f.write('{"id":"t","original":"今天好。","noisy":"今添好。","noise_type":"homophone","requested_rate":0.1,"actual_corruption_rate":0.1,"domain":"","grade_band":"","changed_positions":[],"human_readability":4,"human_recoverability":5,"semantic_ambiguity":1,"human_recovered_text":"","notes":""}\n')

        result = run_unified_threshold_sweep(
            input_path=input_path, output_dir=output_dir,
            model_name_or_path="fake", configs=DEFAULT_CONFIGS[:1],
        )

        with open(result["summary_path"], encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        assert len(rows) >= 1
        assert "config_id" in rows[0]
        assert "avg_char_accuracy" in rows[0]
