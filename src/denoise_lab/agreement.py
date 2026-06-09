"""Annotation agreement and multi-annotator support."""

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Union

from .dataset import load_jsonl, write_jsonl

_SCORE_FIELDS = ["human_readability", "human_recoverability", "semantic_ambiguity"]


def normalize_annotator_file(
    input_path: Union[str, Path],
    annotator_id: str,
    output_path: Union[str, Path],
) -> List[Dict[str, Any]]:
    """Add annotator_id field to each record in an annotation file."""
    items = load_jsonl(input_path)
    for item in items:
        item["annotator_id"] = annotator_id
    write_jsonl(output_path, items)
    return items


def merge_annotator_files(
    input_paths: List[Union[str, Path]],
    output_path: Union[str, Path],
) -> List[Dict[str, Any]]:
    """Merge multiple annotator files into long format."""
    all_items: List[Dict[str, Any]] = []
    for path in input_paths:
        items = load_jsonl(path)
        all_items.extend(items)
    write_jsonl(output_path, all_items)
    return all_items


def compute_pairwise_agreement(
    merged_path: Union[str, Path],
    output_csv_path: Union[str, Path],
) -> List[Dict[str, Any]]:
    """Compute pairwise exact agreement between annotators for each score field.

    Returns list of rows with: metric, annotator_a, annotator_b, num_overlap, exact_agreement.
    """
    items = load_jsonl(merged_path)

    # Group by (id, annotator_id).
    by_id_annotator: Dict[tuple, Dict[str, Any]] = {}
    for item in items:
        key = (item.get("id", ""), item.get("annotator_id", ""))
        by_id_annotator[key] = item

    # Find all annotators.
    annotators = sorted(set(item.get("annotator_id", "") for item in items))

    results: List[Dict[str, Any]] = []
    for metric in _SCORE_FIELDS:
        for i, a in enumerate(annotators):
            for b in annotators[i + 1:]:
                # Find items both annotated.
                ids_a = {k[0] for k in by_id_annotator if k[1] == a}
                ids_b = {k[0] for k in by_id_annotator if k[1] == b}
                common_ids = ids_a & ids_b

                if not common_ids:
                    continue

                num_overlap = len(common_ids)
                exact = 0
                for cid in common_ids:
                    val_a = by_id_annotator.get((cid, a), {}).get(metric)
                    val_b = by_id_annotator.get((cid, b), {}).get(metric)
                    if val_a is not None and val_b is not None and val_a == val_b:
                        exact += 1

                results.append({
                    "metric": metric,
                    "annotator_a": a,
                    "annotator_b": b,
                    "num_overlap": num_overlap,
                    "exact_agreement": round(exact / num_overlap, 4) if num_overlap else 0.0,
                })

    # Write CSV.
    output_csv_path = Path(output_csv_path)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["metric", "annotator_a", "annotator_b", "num_overlap", "exact_agreement"]
    with open(output_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    return results


def compute_score_variance(
    merged_path: Union[str, Path],
    output_csv_path: Union[str, Path],
) -> List[Dict[str, Any]]:
    """Compute per-item score variance across annotators.

    Returns list of rows with: id, noise_type, metric, mean_score, min_score,
    max_score, score_range, num_annotators.
    """
    items = load_jsonl(merged_path)

    # Group by id.
    by_id: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in items:
        by_id[item.get("id", "")].append(item)

    results: List[Dict[str, Any]] = []
    for item_id, group in sorted(by_id.items()):
        noise_type = group[0].get("noise_type", "")
        for metric in _SCORE_FIELDS:
            vals = [g[metric] for g in group if g.get(metric) is not None]
            if not vals:
                results.append({
                    "id": item_id, "noise_type": noise_type, "metric": metric,
                    "mean_score": "", "min_score": "", "max_score": "",
                    "score_range": "", "num_annotators": len(group),
                })
                continue

            results.append({
                "id": item_id,
                "noise_type": noise_type,
                "metric": metric,
                "mean_score": round(sum(vals) / len(vals), 2),
                "min_score": min(vals),
                "max_score": max(vals),
                "score_range": max(vals) - min(vals),
                "num_annotators": len(vals),
            })

    # Write CSV.
    output_csv_path = Path(output_csv_path)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["id", "noise_type", "metric", "mean_score", "min_score",
              "max_score", "score_range", "num_annotators"]
    with open(output_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    return results
