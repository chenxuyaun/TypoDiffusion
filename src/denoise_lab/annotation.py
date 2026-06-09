"""Human annotation support for noisy text evaluation.

Generates annotation templates with placeholder scores for human annotators.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .dataset import load_jsonl, write_jsonl


def make_annotation_item(row: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a noisy-dataset row into an annotation template item.

    Args:
        row: A dict from noisy_dataset.jsonl with keys:
             id, original, noisy, noise_type, noise_rate, domain, grade_band.

    Returns:
        A dict with the same data plus placeholder annotation fields:
        human_readability, human_recoverability, semantic_ambiguity,
        human_recovered_text, notes.
    """
    return {
        "id": row["id"],
        "original": row["original"],
        "noisy": row["noisy"],
        "noise_type": row["noise_type"],
        "noise_rate": row["noise_rate"],
        "domain": row.get("domain", ""),
        "grade_band": row.get("grade_band", ""),
        "human_readability": None,
        "human_recoverability": None,
        "semantic_ambiguity": None,
        "human_recovered_text": "",
        "notes": "",
    }


def build_annotation_template(
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Build an annotation template from a noisy dataset.

    Args:
        input_path: Path to noisy_dataset.jsonl.
        output_path: Path to write annotation_template.jsonl.
        limit: Maximum number of items to include (None = all).

    Returns:
        The list of annotation items (also written to *output_path*).
    """
    rows = load_jsonl(input_path)
    if limit is not None:
        rows = rows[:limit]

    items = [make_annotation_item(row) for row in rows]
    write_jsonl(output_path, items)
    return items
