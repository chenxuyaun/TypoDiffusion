"""Confusion map diagnostics: coverage analysis and statistics."""

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Union

from .dataset import load_jsonl
from .noise import HOMOPHONE_MAP, VISUAL_MAP, _is_punct, _CJK_RE


def get_confusion_map_stats() -> Dict[str, Any]:
    """Return summary statistics about the confusion maps."""
    return {
        "homophone_num_keys": len(HOMOPHONE_MAP),
        "visual_num_keys": len(VISUAL_MAP),
        "homophone_sample": list(HOMOPHONE_MAP.items())[:10],
        "visual_sample": list(VISUAL_MAP.items())[:10],
    }


def _analyze_map_coverage(
    sentences: List[str],
    char_map: Dict[str, str],
) -> Dict[str, Any]:
    """Compute coverage of a confusion map over a list of sentences."""
    all_chars: List[str] = []
    for s in sentences:
        for ch in s:
            if _CJK_RE.match(ch) and not _is_punct(ch):
                all_chars.append(ch)

    total = len(all_chars)
    if total == 0:
        return {
            "total_non_punct_chars": 0,
            "covered_chars_count": 0,
            "coverage": 0.0,
            "top_covered_chars": [],
            "top_uncovered_chars": [],
            "num_map_keys": len(char_map),
        }

    char_freq = Counter(all_chars)
    map_keys = set(char_map.keys())

    covered = {ch for ch in char_freq if ch in map_keys}
    uncovered = {ch for ch in char_freq if ch not in map_keys}

    covered_count = sum(char_freq[ch] for ch in covered)
    coverage = covered_count / total

    top_covered = [
        {"char": ch, "count": char_freq[ch]}
        for ch in sorted(covered, key=lambda c: char_freq[c], reverse=True)
    ][:15]

    top_uncovered = [
        {"char": ch, "count": char_freq[ch]}
        for ch in sorted(uncovered, key=lambda c: char_freq[c], reverse=True)
    ][:15]

    return {
        "total_non_punct_chars": total,
        "covered_chars_count": covered_count,
        "coverage": round(coverage, 4),
        "top_covered_chars": top_covered,
        "top_uncovered_chars": top_uncovered,
        "num_map_keys": len(char_map),
    }


def analyze_confusion_coverage_on_seed(
    seed_path: Union[str, Path],
    output_json_path: Union[str, Path],
) -> Dict[str, Any]:
    """Analyze confusion map coverage on seed sentences.

    Returns dict with homophone and visual coverage stats.
    """
    rows = load_jsonl(seed_path)
    sentences = [row.get("text", "") for row in rows]

    report = {
        "num_sentences": len(sentences),
        "homophone": _analyze_map_coverage(sentences, HOMOPHONE_MAP),
        "visual": _analyze_map_coverage(sentences, VISUAL_MAP),
    }

    output_json_path = Path(output_json_path)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return report


def write_confusion_coverage_markdown(
    input_json_path: Union[str, Path],
    output_md_path: Union[str, Path],
) -> None:
    """Write a markdown report from confusion coverage JSON."""
    with open(input_json_path, encoding="utf-8") as f:
        report = json.load(f)

    lines = [
        "# Confusion Map Coverage Report\n",
        f"\n**Sentences analyzed:** {report.get('num_sentences', 0)}\n",
    ]

    for map_name in ["homophone", "visual"]:
        data = report.get(map_name, {})
        lines.append(f"\n## {map_name.capitalize()} Map\n")
        lines.append(f"- **Map keys:** {data.get('num_map_keys', 0)}")
        lines.append(f"- **Total non-punct chars:** {data.get('total_non_punct_chars', 0)}")
        lines.append(f"- **Covered chars:** {data.get('covered_chars_count', 0)}")
        lines.append(f"- **Coverage:** {data.get('coverage', 0):.4f} ({data.get('coverage', 0)*100:.1f}%)\n")

        top_covered = data.get("top_covered_chars", [])
        if top_covered:
            lines.append("### Top Covered Characters")
            lines.append("| Char | Count |")
            lines.append("|------|-------|")
            for entry in top_covered[:10]:
                lines.append(f"| {entry['char']} | {entry['count']} |")

        top_uncovered = data.get("top_uncovered_chars", [])
        if top_uncovered:
            lines.append("\n### Top Uncovered Characters (high frequency, not in map)")
            lines.append("| Char | Count |")
            lines.append("|------|-------|")
            for entry in top_uncovered[:10]:
                lines.append(f"| {entry['char']} | {entry['count']} |")

    # Recommendations.
    h_cov = report.get("homophone", {}).get("coverage", 0)
    v_cov = report.get("visual", {}).get("coverage", 0)
    lines.append("\n## Recommendations\n")
    if h_cov < 0.5:
        lines.append(f"- Homophone coverage is low ({h_cov:.1%}). Consider expanding HOMOPHONE_MAP.")
    if v_cov < 0.3:
        lines.append(f"- Visual coverage is low ({v_cov:.1%}). Consider expanding VISUAL_MAP.")
    if h_cov >= 0.5 and v_cov >= 0.3:
        lines.append("- Coverage is adequate for annotation sampling.")

    output_md_path = Path(output_md_path)
    output_md_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
