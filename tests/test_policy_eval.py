"""Tests for policy-gated evaluation and report generation (no real model needed)."""

import csv
import json
import os

import pytest

from denoise_lab.dataset import write_jsonl
from denoise_lab.report import generate_research_report


# ── policy-gated eval (monkeypatched) ───────────────────────────────

class TestPolicyGatedEval:
    """Test evaluate_policy_gated using monkeypatched denoiser."""

    def test_writes_jsonl_with_selected_policy(self, tmp_path, monkeypatch) -> None:
        """Output should contain selected_policy field."""
        from denoise_lab.baseline_eval import evaluate_policy_gated_mlm_on_annotations

        items = [
            {"id": "t1", "original": "今天好。", "noisy": "今添好。", "noise_type": "homophone",
             "requested_rate": 0.1, "actual_corruption_rate": 0.1, "domain": "", "grade_band": "",
             "changed_positions": [], "human_readability": 4, "human_recoverability": 5,
             "semantic_ambiguity": 1, "human_recovered_text": "", "notes": ""},
            {"id": "t2", "original": "今天好。", "noisy": "天好。", "noise_type": "deletion",
             "requested_rate": 0.1, "actual_corruption_rate": 0.1, "domain": "", "grade_band": "",
             "changed_positions": [], "human_readability": 3, "human_recoverability": 4,
             "semantic_ambiguity": 1, "human_recovered_text": "", "notes": ""},
            {"id": "t3", "original": "今天好。", "noisy": "今添好。", "noise_type": "random_char",
             "requested_rate": 0.1, "actual_corruption_rate": 0.1, "domain": "", "grade_band": "",
             "changed_positions": [], "human_readability": 3, "human_recoverability": 3,
             "semantic_ambiguity": 2, "human_recovered_text": "", "notes": ""},
        ]
        inp = tmp_path / "ann.jsonl"
        out = tmp_path / "results.jsonl"
        write_jsonl(inp, items)

        # Monkeypatch MaskedLMDenoiser to avoid real model.
        class FakeDenoiser:
            model_name_or_path = "fake"
            top_k = 5
            min_confidence = 0.2
            def iterative_denoise(self, **kw):
                return {"original_noisy": kw["noisy"], "predicted": kw["noisy"],
                        "num_rounds": 0, "num_changes": 0, "trace": []}
            def unified_edit_denoise(self, **kw):
                return {"original_noisy": kw["noisy"], "predicted": kw["noisy"],
                        "num_rounds": 0, "num_edits": 0, "num_replaces": 0, "num_inserts": 0,
                        "num_replace_candidates_considered": 0,
                        "num_insert_candidates_considered": 0,
                        "num_scoring_calls_estimate": 0, "trace": []}

        monkeypatch.setattr(
            "denoise_lab.mlm_denoiser.MaskedLMDenoiser",
            lambda **kw: FakeDenoiser(),
        )

        results = evaluate_policy_gated_mlm_on_annotations(
            inp, out, "fake", max_items=3,
        )

        assert len(results) == 3
        policies = {r["selected_policy"] for r in results}
        assert "mlm_conservative" in policies  # homophone
        assert "mlm_unified_limited" in policies  # deletion
        assert "copy" in policies  # random_char


# ── report generation ───────────────────────────────────────────────

class TestGenerateResearchReport:
    def test_generates_markdown(self, tmp_path) -> None:
        # Create a minimal annotation summary CSV.
        ann_csv = tmp_path / "ann_summary.csv"
        with open(ann_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "noise_type", "num_items", "avg_human_readability",
                "avg_human_recoverability", "avg_semantic_ambiguity",
            ])
            writer.writeheader()
            writer.writerow({"noise_type": "homophone", "num_items": "10",
                             "avg_human_readability": "3.8", "avg_human_recoverability": "4.9",
                             "avg_semantic_ambiguity": "1.0"})

        output_md = tmp_path / "report.md"
        report = generate_research_report(
            annotation_summary_path=str(ann_csv),
            baseline_summary_paths={"copy": str(tmp_path / "missing.csv")},
            output_md_path=str(output_md),
        )

        assert output_md.exists()
        assert "Research Question" in report
        assert "Key Findings" in report
        assert "Limitations" in report
        assert "homophone" in report

    def test_missing_baseline_handled(self, tmp_path) -> None:
        ann_csv = tmp_path / "ann.csv"
        with open(ann_csv, "w") as f:
            f.write("noise_type,num_items\n")

        output_md = tmp_path / "report.md"
        report = generate_research_report(
            annotation_summary_path=str(ann_csv),
            baseline_summary_paths={"copy": "/nonexistent/path.csv"},
            output_md_path=str(output_md),
        )

        assert "missing" in report.lower() or "(missing)" in report
        assert output_md.exists()

    def test_multiple_baselines(self, tmp_path) -> None:
        ann_csv = tmp_path / "ann.csv"
        with open(ann_csv, "w") as f:
            f.write("noise_type,num_items\nhomophone,10\n")

        # Create two baseline CSVs.
        for name in ["copy", "conservative"]:
            p = tmp_path / f"{name}.csv"
            with open(p, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["noise_type", "avg_char_accuracy"])
                writer.writeheader()
                writer.writerow({"noise_type": "homophone", "avg_char_accuracy": "0.91"})

        report = generate_research_report(
            annotation_summary_path=str(ann_csv),
            baseline_summary_paths={
                "copy": str(tmp_path / "copy.csv"),
                "conservative": str(tmp_path / "conservative.csv"),
            },
            output_md_path=str(tmp_path / "report.md"),
        )

        assert "copy ca" in report
        assert "conservative ca" in report
