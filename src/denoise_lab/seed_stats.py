"""Seed sentence statistics and summary generation."""

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Union

from .dataset import load_jsonl


def load_seed_sentences(path: Union[str, Path]) -> List[dict]:
    """Load seed sentences from a JSONL file."""
    return load_jsonl(path)


def summarize_seed_sentences(path: Union[str, Path]) -> Dict[str, Any]:
    """Compute summary statistics for a seed sentence file.

    Returns dict with num_sentences, domain_counts, grade_band_counts,
    avg/min/max_length, top_chars.
    """
    rows = load_seed_sentences(path)
    if not rows:
        return {"num_sentences": 0, "domain_counts": {}, "grade_band_counts": {},
                "avg_length": 0, "min_length": 0, "max_length": 0, "top_chars": []}

    domain_counts: Dict[str, int] = Counter()
    grade_counts: Dict[str, int] = Counter()
    all_chars: List[str] = []
    lengths: List[int] = []

    for row in rows:
        text = row.get("text", "")
        # Count only CJK characters (exclude punctuation).
        cjk_chars = [ch for ch in text if "一" <= ch <= "鿿"]
        lengths.append(len(cjk_chars))
        all_chars.extend(cjk_chars)
        domain_counts[row.get("domain", "unknown")] += 1
        grade_counts[row.get("grade_band", "unknown")] += 1

    char_freq = Counter(all_chars).most_common(30)

    return {
        "num_sentences": len(rows),
        "domain_counts": dict(sorted(domain_counts.items())),
        "grade_band_counts": dict(sorted(grade_counts.items())),
        "avg_length": round(sum(lengths) / len(lengths), 1) if lengths else 0,
        "min_length": min(lengths) if lengths else 0,
        "max_length": max(lengths) if lengths else 0,
        "top_chars": [{"char": ch, "count": cnt} for ch, cnt in char_freq],
    }


def write_seed_summary_markdown(summary: Dict[str, Any], output_path: Union[str, Path]) -> None:
    """Write a markdown summary of seed sentence statistics."""
    lines = [
        "# Seed Sentence Summary\n",
        f"\n**Total sentences:** {summary['num_sentences']}\n",
    ]

    # Domain distribution.
    lines.append("\n## Domain Distribution\n")
    lines.append("| Domain | Count |")
    lines.append("|--------|-------|")
    min_required = 25
    for domain, count in summary.get("domain_counts", {}).items():
        status = "[OK]" if count >= min_required else "[LOW]"
        lines.append(f"| {domain} | {count} {status} |")

    # Grade band.
    lines.append("\n## Grade Band\n")
    lines.append("| Grade Band | Count |")
    lines.append("|------------|-------|")
    for gb, count in summary.get("grade_band_counts", {}).items():
        lines.append(f"| {gb} | {count} |")

    # Length stats.
    lines.append("\n## Sentence Length (CJK characters)\n")
    lines.append(f"- Average: {summary['avg_length']}")
    lines.append(f"- Min: {summary['min_length']}")
    lines.append(f"- Max: {summary['max_length']}")

    # Top chars.
    lines.append("\n## Top 30 Characters\n")
    lines.append("| Rank | Char | Count |")
    lines.append("|------|------|-------|")
    for i, entry in enumerate(summary.get("top_chars", []), 1):
        lines.append(f"| {i} | {entry['char']} | {entry['count']} |")

    # Check if all domains meet minimum.
    all_ok = all(
        count >= min_required
        for count in summary.get("domain_counts", {}).values()
    )
    lines.append("")
    if all_ok:
        lines.append(f"> All domains meet minimum requirement of {min_required} sentences.")
    else:
        below = [d for d, c in summary.get("domain_counts", {}).items() if c < min_required]
        lines.append(f"> WARNING: Domains below {min_required}: {', '.join(below)}")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
