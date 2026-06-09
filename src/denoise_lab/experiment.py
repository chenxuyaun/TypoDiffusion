"""Experiment pipeline for noise sweep analysis.

Generates noisy datasets at multiple noise-type × rate combinations,
computes metrics, and outputs per-item results + summary CSV.
"""

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .dataset import load_jsonl, write_jsonl
from .evaluate import corruption_rate, exact_match, normalized_edit_distance
from .noise import apply_noise, apply_noise_with_metadata, resolve_noise_type


def run_noise_sweep(
    input_path: Union[str, Path],
    output_dir: Union[str, Path],
    noise_types: List[str],
    rates: List[float],
    seed: int = 42,
) -> Dict[str, Any]:
    """Run a noise sweep across all noise-type × rate combinations.

    For each combination:
      - Generates noisy text for every seed sentence (with metadata).
      - Computes exact_match, normalized_edit_distance, corruption_rate.
      - Writes per-item results to sweep_items.jsonl.
      - Writes aggregated summary to sweep_summary.csv.

    Args:
        input_path: Path to seed sentences JSONL.
        output_dir: Directory for output files.
        noise_types: List of noise type names (short or alias).
        rates: List of noise rates.
        seed: Base random seed.

    Returns:
        Dict with 'items_path', 'summary_path', and 'summary' list.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    seeds = load_jsonl(input_path)

    # Resolve all noise type names upfront.
    resolved_types = [resolve_noise_type(nt) for nt in noise_types]

    all_items: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for nt_raw, nt_canon in zip(noise_types, resolved_types):
        for rate in rates:
            group_items: List[Dict[str, Any]] = []
            for i, entry in enumerate(seeds):
                text = entry["text"]
                row_seed = seed + i * 1000 + int(hashlib.md5(nt_canon.encode()).hexdigest()[:4], 16) % 10000

                # Use metadata-aware function for richer output.
                meta = apply_noise_with_metadata(
                    text, noise_type=nt_canon, rate=rate, seed=row_seed,
                )
                noisy = meta["noisy"]

                em = exact_match(text, noisy)
                ned = normalized_edit_distance(text, noisy)
                cr = corruption_rate(text, noisy)

                item = {
                    "id": entry["id"],
                    "original": text,
                    "noisy": noisy,
                    "noise_type": nt_canon,
                    "noise_rate": rate,
                    "exact_match": em,
                    "normalized_edit_distance": ned,
                    "corruption_rate": cr,
                    "actual_corruption_rate": meta["actual_corruption_rate"],
                    "num_eligible_chars": meta["num_eligible_chars"],
                    "num_changed_chars": meta["num_changed_chars"],
                    "num_attempted_changes": meta["num_attempted_changes"],
                    "changed_positions": meta["changed_positions"],
                    "domain": entry.get("domain", ""),
                    "grade_band": entry.get("grade_band", ""),
                }
                group_items.append(item)

            all_items.extend(group_items)

            n = len(group_items)
            avg_ned = sum(it["normalized_edit_distance"] for it in group_items) / n
            avg_cr = sum(it["corruption_rate"] for it in group_items) / n
            avg_actual = sum(it["actual_corruption_rate"] for it in group_items) / n
            avg_eligible = sum(it["num_eligible_chars"] for it in group_items) / n
            avg_changed = sum(it["num_changed_chars"] for it in group_items) / n
            em_rate = sum(1 for it in group_items if it["exact_match"]) / n
            eff_ratio = avg_actual / rate if rate > 0 else 0.0

            summary_rows.append({
                "noise_type": nt_canon,
                "rate": rate,
                "num_items": n,
                "avg_normalized_edit_distance": round(avg_ned, 4),
                "avg_corruption_rate": round(avg_cr, 4),
                "avg_actual_corruption_rate": round(avg_actual, 4),
                "avg_eligible_chars": round(avg_eligible, 2),
                "avg_changed_chars": round(avg_changed, 2),
                "exact_match_rate": round(em_rate, 4),
                "effective_noise_ratio": round(eff_ratio, 4),
            })

    # Write outputs.
    items_path = output_dir / "sweep_items.jsonl"
    summary_path = output_dir / "sweep_summary.csv"

    write_jsonl(items_path, all_items)

    fieldnames = [
        "noise_type", "rate", "num_items",
        "avg_normalized_edit_distance", "avg_corruption_rate",
        "avg_actual_corruption_rate", "avg_eligible_chars",
        "avg_changed_chars", "exact_match_rate", "effective_noise_ratio",
    ]
    with open(summary_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    return {
        "items_path": str(items_path),
        "summary_path": str(summary_path),
        "summary": summary_rows,
    }
