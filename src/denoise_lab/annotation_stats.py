"""Annotation statistics: summarize human annotation files."""

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .dataset import load_jsonl

_HUMAN_FIELDS = ["human_readability", "human_recoverability", "semantic_ambiguity"]


def _is_labeled(item: Dict[str, Any]) -> bool:
    """Return True if all three human score fields are filled (non-null)."""
    return all(item.get(f) is not None for f in _HUMAN_FIELDS)


def summarize_annotation_file(
    input_path: Union[str, Path],
    output_csv_path: Union[str, Path],
    output_md_path: Union[str, Path],
) -> Dict[str, Any]:
    """Summarize an annotation file by noise_type.

    Args:
        input_path: Path to annotation JSONL.
        output_csv_path: Path for summary CSV.
        output_md_path: Path for summary Markdown.

    Returns:
        Summary dict.
    """
    items = load_jsonl(input_path)

    # Group by noise_type.
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in items:
        groups[item.get("noise_type", "unknown")].append(item)

    summary_rows: List[Dict[str, Any]] = []
    total = len(items)
    total_unlabeled = sum(1 for it in items if not _is_labeled(it))

    for nt in sorted(groups.keys()):
        group = groups[nt]
        n = len(group)
        labeled = [it for it in group if _is_labeled(it)]
        unlabeled = n - len(labeled)

        avg_acr = sum(it.get("actual_corruption_rate", 0) for it in group) / n if n else 0

        row: Dict[str, Any] = {
            "noise_type": nt,
            "num_items": n,
            "avg_actual_corruption_rate": round(avg_acr, 4),
            "avg_human_readability": "",
            "avg_human_recoverability": "",
            "avg_semantic_ambiguity": "",
            "num_unlabeled": unlabeled,
        }

        if labeled:
            for field in _HUMAN_FIELDS:
                vals = [it[field] for it in labeled if it.get(field) is not None]
                if vals:
                    row[f"avg_{field}"] = round(sum(vals) / len(vals), 2)

        summary_rows.append(row)

    # Write CSV.
    output_csv_path = Path(output_csv_path)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_fields = [
        "noise_type", "num_items", "avg_actual_corruption_rate",
        "avg_human_readability", "avg_human_recoverability",
        "avg_semantic_ambiguity", "num_unlabeled",
    ]
    with open(output_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    # Write Markdown.
    md_lines = [
        "# Annotation Summary\n",
        f"\n**Total items:** {total}",
        f"**Total unlabeled:** {total_unlabeled}\n",
        "\n## Per Noise Type\n",
        f"| {'Noise Type':<15} | {'# Items':>8} | {'Avg CR':>8} | "
        f"{'Avg Read.':>10} | {'Avg Recov.':>11} | {'Avg Ambig.':>11} | {'Unlabeled':>9} |",
        f"|{'-'*17}|{'-'*10}|{'-'*10}|{'-'*12}|{'-'*13}|{'-'*13}|{'-'*11}|",
    ]
    for row in summary_rows:
        r = row.get("avg_human_readability", "")
        rec = row.get("avg_human_recoverability", "")
        a = row.get("avg_semantic_ambiguity", "")
        r_str = f"{r:.2f}" if isinstance(r, (int, float)) and r != "" else "—"
        rec_str = f"{rec:.2f}" if isinstance(rec, (int, float)) and rec != "" else "—"
        a_str = f"{a:.2f}" if isinstance(a, (int, float)) and a != "" else "—"
        md_lines.append(
            f"| {row['noise_type']:<15} | {row['num_items']:>8} | "
            f"{row['avg_actual_corruption_rate']:>8.4f} | "
            f"{r_str:>10} | {rec_str:>11} | {a_str:>11} | "
            f"{row['num_unlabeled']:>9} |"
        )

    if total_unlabeled == total:
        md_lines.append("\n> ⚠️ **All items are unlabeled.** Please fill in human_readability, human_recoverability, and semantic_ambiguity scores before running annotation-summary again.\n")
    elif total_unlabeled > 0:
        md_lines.append(f"\n> ⚠️ {total_unlabeled}/{total} items still need labeling.\n")
    else:
        md_lines.append("\n> ✅ All items have been labeled.\n")

    output_md_path = Path(output_md_path)
    output_md_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    return {
        "total_items": total,
        "total_unlabeled": total_unlabeled,
        "per_noise_type": summary_rows,
    }
