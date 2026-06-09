"""Noise calibration: analyze confusion-table coverage and noise effectiveness.

Helps answer: "How much of the text is actually reachable by each noise type?"
"""

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .dataset import load_jsonl
from .noise import (
    HOMOPHONE_MAP,
    VISUAL_MAP,
    _cjk_positions,
    _is_punct,
    resolve_noise_type,
    _CONFUSION_MAPS,
)


def analyze_noise_coverage(
    sentences: List[str],
    noise_type: str,
) -> Dict[str, Any]:
    """Analyze how much of the text is reachable by a given noise type.

    Args:
        sentences: List of original Chinese sentences.
        noise_type: Noise type name (short or alias).

    Returns:
        Dict with coverage stats.
    """
    canonical = resolve_noise_type(noise_type)
    cmap = _CONFUSION_MAPS.get(canonical)

    # Count all non-punct CJK chars across all sentences.
    all_chars: List[str] = []
    for s in sentences:
        for ch in s:
            if not _is_punct(ch):
                all_chars.append(ch)

    total_chars = len(all_chars)
    if total_chars == 0:
        return {
            "noise_type": canonical,
            "num_sentences": len(sentences),
            "total_chars": 0,
            "eligible_chars": 0,
            "coverage": 0.0,
            "top_eligible_chars": [],
            "missing_common_chars": [],
        }

    char_freq = Counter(all_chars)

    # Determine eligible chars based on noise type.
    if cmap is not None:
        # Homophone / visual: eligible = chars that are keys in the map.
        eligible_set = set(cmap.keys())
    else:
        # random_char, deletion, shuffle: all non-punct CJK chars are eligible.
        eligible_set = set(char_freq.keys())

    eligible_chars = sum(count for ch, count in char_freq.items() if ch in eligible_set)
    coverage = eligible_chars / total_chars if total_chars > 0 else 0.0

    # Top eligible chars (most frequent in text AND in the map).
    eligible_freq = [
        {"char": ch, "count": count}
        for ch, count in char_freq.most_common()
        if ch in eligible_set
    ][:15]

    # Missing common chars: high-frequency in text but NOT in the map.
    missing_freq = [
        {"char": ch, "count": count}
        for ch, count in char_freq.most_common()
        if ch not in eligible_set
    ][:15]

    return {
        "noise_type": canonical,
        "num_sentences": len(sentences),
        "total_chars": total_chars,
        "eligible_chars": eligible_chars,
        "coverage": round(coverage, 4),
        "top_eligible_chars": eligible_freq,
        "missing_common_chars": missing_freq,
    }


def run_calibration_report(
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    noise_types: List[str],
) -> Dict[str, Any]:
    """Run calibration analysis for multiple noise types and write a JSON report.

    Args:
        input_path: Path to seed sentences JSONL.
        output_path: Path for the output JSON report.
        noise_types: List of noise type names to analyze.

    Returns:
        The full report dict.
    """
    rows = load_jsonl(input_path)
    sentences = [row["text"] for row in rows]

    report: Dict[str, Any] = {
        "num_sentences": len(sentences),
        "noise_types": {},
    }

    for nt in noise_types:
        analysis = analyze_noise_coverage(sentences, nt)
        report["noise_types"][nt] = analysis

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return report
