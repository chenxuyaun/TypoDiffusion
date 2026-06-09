"""Unified threshold sweep: run multiple configurations and compare."""

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .baseline_eval import evaluate_unified_edit_mlm_on_annotations, summarize_denoiser_results


DEFAULT_CONFIGS = [
    {"min_confidence": 0.2, "min_score_delta": 0.0, "max_rounds": 2,
     "replace_max_positions": 5, "insert_max_positions": 5, "score_max_positions": 8},
    {"min_confidence": 0.35, "min_score_delta": 0.0, "max_rounds": 2,
     "replace_max_positions": 5, "insert_max_positions": 5, "score_max_positions": 8},
    {"min_confidence": 0.2, "min_score_delta": 0.05, "max_rounds": 2,
     "replace_max_positions": 5, "insert_max_positions": 5, "score_max_positions": 8},
    {"min_confidence": 0.35, "min_score_delta": 0.05, "max_rounds": 2,
     "replace_max_positions": 5, "insert_max_positions": 5, "score_max_positions": 8},
]


def run_unified_threshold_sweep(
    input_path: Union[str, Path],
    output_dir: Union[str, Path],
    model_name_or_path: str,
    configs: Optional[List[Dict[str, Any]]] = None,
    max_items: Optional[int] = None,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Run unified edit denoiser across multiple configurations.

    Args:
        input_path: Path to annotation JSONL.
        output_dir: Directory for output files.
        model_name_or_path: HuggingFace model name or local path.
        configs: List of config dicts. Uses DEFAULT_CONFIGS if None.
        max_items: If set, only process first N items.
        top_k: MLM top-k candidates.

    Returns:
        Dict with summary_path and summary_rows.
    """
    if configs is None:
        configs = DEFAULT_CONFIGS

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_summary_rows: List[Dict[str, Any]] = []

    for cfg_idx, cfg in enumerate(configs):
        config_id = f"cfg_{cfg_idx:02d}"
        config_dir = output_dir / config_id
        config_dir.mkdir(exist_ok=True)

        results_path = config_dir / "results.jsonl"
        summary_path = config_dir / "summary.csv"

        results = evaluate_unified_edit_mlm_on_annotations(
            input_path=input_path,
            output_path=results_path,
            model_name_or_path=model_name_or_path,
            top_k=top_k,
            min_confidence=cfg["min_confidence"],
            min_score_delta=cfg["min_score_delta"],
            max_rounds=cfg["max_rounds"],
            replace_max_positions=cfg["replace_max_positions"],
            insert_max_positions=cfg["insert_max_positions"],
            score_max_positions=cfg["score_max_positions"],
            max_items=max_items,
        )

        summary = summarize_denoiser_results(results_path, summary_path)

        # Enrich summary with config info.
        for row in summary:
            row["config_id"] = config_id
            row["min_confidence"] = cfg["min_confidence"]
            row["min_score_delta"] = cfg["min_score_delta"]
            row["max_rounds"] = cfg["max_rounds"]
            row["replace_max_positions"] = cfg["replace_max_positions"]
            row["insert_max_positions"] = cfg["insert_max_positions"]
            row["score_max_positions"] = cfg["score_max_positions"]

            # Compute avg performance metadata from results.
            nt = row["noise_type"]
            nt_results = [r for r in results if r.get("noise_type") == nt]
            if nt_results:
                row["avg_num_edits"] = round(
                    sum(r.get("num_edits", 0) for r in nt_results) / len(nt_results), 2)
                row["avg_num_replaces"] = round(
                    sum(r.get("num_replaces", 0) for r in nt_results) / len(nt_results), 2)
                row["avg_num_inserts"] = round(
                    sum(r.get("num_inserts", 0) for r in nt_results) / len(nt_results), 2)
                row["avg_num_scoring_calls_estimate"] = round(
                    sum(r.get("num_scoring_calls_estimate", 0) for r in nt_results) / len(nt_results), 1)

            all_summary_rows.append(row)

    # Write unified sweep summary.
    summary_csv_path = output_dir / "unified_sweep_summary.csv"
    fields = [
        "config_id", "min_confidence", "min_score_delta", "max_rounds",
        "replace_max_positions", "insert_max_positions", "score_max_positions",
        "noise_type", "num_items", "exact_match_rate", "avg_char_accuracy",
        "avg_normalized_edit_distance", "avg_num_edits", "avg_num_replaces",
        "avg_num_inserts", "avg_num_scoring_calls_estimate",
    ]
    with open(summary_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_summary_rows)

    return {
        "summary_path": str(summary_csv_path),
        "summary_rows": all_summary_rows,
        "num_configs": len(configs),
    }
