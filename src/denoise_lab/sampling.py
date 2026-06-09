"""Sampling utilities for selecting annotation subsets from sweep results."""

import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .dataset import load_jsonl, write_jsonl
from .noise import resolve_noise_type


def select_annotation_samples(
    sweep_items_path: Union[str, Path],
    output_path: Union[str, Path],
    target_noise_types: List[str],
    min_actual_cr: float,
    max_actual_cr: float,
    max_per_noise_type: int = 10,
    seed: int = 42,
) -> Dict[str, Any]:
    """Select annotation samples from sweep_items.jsonl within a corruption-rate window.

    Args:
        sweep_items_path: Path to sweep_items.jsonl.
        output_path: Path to write the annotation JSONL.
        target_noise_types: Noise types to include (short or alias).
        min_actual_cr: Minimum actual_corruption_rate (inclusive).
        max_actual_cr: Maximum actual_corruption_rate (inclusive).
        max_per_noise_type: Max samples per noise type.
        seed: Random seed for reproducible sampling.

    Returns:
        Dict with 'output_path', 'total_selected', and per-type counts.
    """
    rng = random.Random(seed)
    all_items = load_jsonl(sweep_items_path)

    # Resolve target types.
    resolved_targets = {resolve_noise_type(nt) for nt in target_noise_types}

    # Filter by noise type and corruption rate window.
    eligible: Dict[str, List[Dict[str, Any]]] = {}
    for item in all_items:
        nt = item.get("noise_type", "")
        if nt not in resolved_targets:
            continue
        acr = item.get("actual_corruption_rate", 0.0)
        if acr < min_actual_cr or acr > max_actual_cr:
            continue
        eligible.setdefault(nt, []).append(item)

    # Sample up to max_per_noise_type per type.
    selected: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    for nt in sorted(resolved_targets):
        pool = eligible.get(nt, [])
        rng.shuffle(pool)
        picked = pool[:max_per_noise_type]
        counts[nt] = len(picked)

        for item in picked:
            selected.append({
                "id": item["id"],
                "original": item["original"],
                "noisy": item["noisy"],
                "noise_type": item["noise_type"],
                "requested_rate": item.get("noise_rate", item.get("requested_rate", 0)),
                "actual_corruption_rate": item["actual_corruption_rate"],
                "domain": item.get("domain", ""),
                "grade_band": item.get("grade_band", ""),
                "changed_positions": item.get("changed_positions", []),
                "human_readability": None,
                "human_recoverability": None,
                "semantic_ambiguity": None,
                "human_recovered_text": "",
                "notes": "",
            })

    write_jsonl(output_path, selected)

    return {
        "output_path": str(output_path),
        "total_selected": len(selected),
        "per_noise_type": counts,
        "filter": {
            "min_actual_cr": min_actual_cr,
            "max_actual_cr": max_actual_cr,
            "max_per_noise_type": max_per_noise_type,
        },
    }
