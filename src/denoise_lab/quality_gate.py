"""Quality gate: analyze sweep results and annotation samples for readiness."""

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .dataset import load_jsonl


def analyze_sweep_quality(
    sweep_items_path: Union[str, Path],
    output_json_path: Union[str, Path],
    target_noise_types: Optional[List[str]] = None,
    min_actual_cr: float = 0.05,
    max_actual_cr: float = 0.20,
) -> Dict[str, Any]:
    """Analyze sweep items for annotation readiness.

    Returns per-noise-type quality metrics and recommendations.
    """
    items = load_jsonl(sweep_items_path)

    # Group by noise_type.
    by_nt: Dict[str, List[Dict[str, Any]]] = {}
    for item in items:
        nt = item.get("noise_type", "unknown")
        if target_noise_types and nt not in target_noise_types:
            continue
        by_nt.setdefault(nt, []).append(item)

    by_noise_type: Dict[str, Any] = {}
    for nt, group in sorted(by_nt.items()):
        acr_vals = [it.get("actual_corruption_rate", 0) for it in group]
        eligible = [it for it in group if min_actual_cr <= it.get("actual_corruption_rate", 0) <= max_actual_cr]
        em_count = sum(1 for it in group if it.get("exact_match", False))

        avg_acr = sum(acr_vals) / len(acr_vals) if acr_vals else 0
        avg_changed = sum(it.get("num_changed_chars", 0) for it in group) / len(group) if group else 0
        avg_eligible = sum(it.get("num_eligible_chars", 0) for it in group) / len(group) if group else 0

        # Generate recommendation.
        n_eligible = len(eligible)
        if n_eligible == 0:
            rec = "No eligible samples. Expand confusion map or adjust noise rates. Run confusion-report to inspect map coverage."
        elif n_eligible < 30:
            rec = "Low eligible sample count. Consider expanding confusion map, adding seed sentences, or relaxing CR range. Run confusion-report to inspect map coverage."
        elif avg_acr < min_actual_cr:
            rec = "Actual CR too low. Increase requested rate or expand confusion map."
        elif avg_acr > max_actual_cr:
            rec = "Actual CR too high. Lower requested rate or sample narrower range."
        else:
            rec = "OK"

        by_noise_type[nt] = {
            "total_items": len(group),
            "eligible_items_in_cr_range": n_eligible,
            "avg_actual_cr": round(avg_acr, 4),
            "min_actual_cr": round(min(acr_vals), 4) if acr_vals else 0,
            "max_actual_cr": round(max(acr_vals), 4) if acr_vals else 0,
            "exact_match_rate": round(em_count / len(group), 4) if group else 0,
            "avg_changed_chars": round(avg_changed, 2),
            "avg_eligible_chars": round(avg_eligible, 2),
            "recommendation": rec,
        }

    report = {
        "overall": {
            "num_items": len(items),
            "num_noise_types": len(by_noise_type),
            "target_range": [min_actual_cr, max_actual_cr],
        },
        "by_noise_type": by_noise_type,
    }

    output_json_path = Path(output_json_path)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return report


def write_sweep_quality_markdown(quality_json_path: Union[str, Path], output_md_path: Union[str, Path]) -> None:
    """Write a markdown quality report from sweep quality JSON."""
    with open(quality_json_path, encoding="utf-8") as f:
        report = json.load(f)

    overall = report.get("overall", {})
    by_nt = report.get("by_noise_type", {})

    lines = [
        "# Sweep Quality Report\n",
        f"\n**Total items:** {overall.get('num_items', 0)}",
        f"**Noise types:** {overall.get('num_noise_types', 0)}",
        f"**Target CR range:** {overall.get('target_range', [])}\n",
        "\n## Per Noise Type\n",
        "| Noise Type | Total | Eligible | Avg CR | Min CR | Max CR | EM Rate | Avg Changed | Recommendation |",
        "|------------|-------|----------|--------|--------|--------|---------|-------------|----------------|",
    ]

    ok_count = 0
    problem_count = 0
    for nt, data in sorted(by_nt.items()):
        rec = data.get("recommendation", "")
        marker = "[OK]" if rec == "OK" else "[!]"
        if rec == "OK":
            ok_count += 1
        else:
            problem_count += 1
        lines.append(
            f"| {nt} | {data['total_items']} | {data['eligible_items_in_cr_range']} | "
            f"{data['avg_actual_cr']:.4f} | {data['min_actual_cr']:.4f} | {data['max_actual_cr']:.4f} | "
            f"{data['exact_match_rate']:.4f} | {data['avg_changed_chars']:.2f} | {marker} {rec} |"
        )

    lines.append("")
    if problem_count == 0:
        lines.append(f"> All {ok_count} noise types passed quality gate. Ready for annotation sampling.")
    else:
        lines.append(f"> {problem_count} noise type(s) need attention before annotation sampling.")
        for nt, data in sorted(by_nt.items()):
            if data["recommendation"] != "OK":
                lines.append(f"> - **{nt}**: {data['recommendation']}")

    output_md_path = Path(output_md_path)
    output_md_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def analyze_annotation_sample_quality(
    annotation_path: Union[str, Path],
    output_json_path: Union[str, Path],
) -> Dict[str, Any]:
    """Analyze annotation samples for quality issues."""
    items = load_jsonl(annotation_path)
    total = len(items)

    by_nt: Dict[str, int] = Counter()
    by_domain: Dict[str, int] = Counter()
    acr_by_nt: Dict[str, List[float]] = {}
    missing_fields = 0
    duplicate_noisy: Dict[str, int] = Counter()
    duplicate_original: Dict[str, int] = Counter()

    for item in items:
        nt = item.get("noise_type", "unknown")
        domain = item.get("domain", "unknown")
        by_nt[nt] += 1
        by_domain[domain] += 1
        acr_by_nt.setdefault(nt, []).append(item.get("actual_corruption_rate", 0))

        if item.get("human_readability") is None:
            missing_fields += 1

        duplicate_noisy[item.get("noisy", "")] += 1
        duplicate_original[item.get("original", "")] += 1

    dup_noisy_count = sum(1 for k, v in duplicate_noisy.items() if v > 1 and k)
    dup_orig_count = sum(1 for k, v in duplicate_original.items() if v > 1 and k)

    # Per-noise-type stats.
    nt_stats: Dict[str, Any] = {}
    for nt in sorted(by_nt.keys()):
        acr_vals = acr_by_nt.get(nt, [])
        nt_stats[nt] = {
            "count": by_nt[nt],
            "avg_actual_cr": round(sum(acr_vals) / len(acr_vals), 4) if acr_vals else 0,
            "min_actual_cr": round(min(acr_vals), 4) if acr_vals else 0,
            "max_actual_cr": round(max(acr_vals), 4) if acr_vals else 0,
        }

    # Generate recommendations.
    recommendations: List[str] = []
    for nt, count in by_nt.items():
        if count < 20:
            recommendations.append(f"Low sample count for {nt}: {count} (need >= 20).")
    for domain, count in by_domain.items():
        if count < 10:
            recommendations.append(f"Low domain coverage for {domain}: {count} (need >= 10).")
    if dup_noisy_count > 0:
        recommendations.append(f"Duplicate noisy samples detected: {dup_noisy_count} groups.")
    if missing_fields == total:
        recommendations.append("Annotation not started yet.")
    elif 0 < missing_fields < total:
        recommendations.append(f"Partial annotation in progress ({total - missing_fields}/{total} labeled).")
    elif missing_fields == 0:
        recommendations.append("Annotation complete.")

    report = {
        "total_samples": total,
        "by_noise_type": dict(sorted(by_nt.items())),
        "by_domain": dict(sorted(by_domain.items())),
        "per_noise_type_stats": nt_stats,
        "missing_human_fields": missing_fields,
        "duplicate_noisy_count": dup_noisy_count,
        "duplicate_original_count": dup_orig_count,
        "recommendations": recommendations,
    }

    output_json_path = Path(output_json_path)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return report


def write_annotation_quality_markdown(
    annotation_quality_json_path: Union[str, Path],
    output_md_path: Union[str, Path],
) -> None:
    """Write annotation quality markdown report."""
    with open(annotation_quality_json_path, encoding="utf-8") as f:
        report = json.load(f)

    lines = [
        "# Annotation Sample Quality Report\n",
        f"\n**Total samples:** {report.get('total_samples', 0)}",
        f"**Missing human fields:** {report.get('missing_human_fields', 0)}",
        f"**Duplicate noisy groups:** {report.get('duplicate_noisy_count', 0)}",
    ]

    lines.append("\n## By Noise Type\n")
    lines.append("| Noise Type | Count | Avg CR | Min CR | Max CR |")
    lines.append("|------------|-------|--------|--------|--------|")
    for nt, stats in report.get("per_noise_type_stats", {}).items():
        lines.append(
            f"| {nt} | {stats['count']} | {stats['avg_actual_cr']:.4f} | "
            f"{stats['min_actual_cr']:.4f} | {stats['max_actual_cr']:.4f} |"
        )

    lines.append("\n## By Domain\n")
    lines.append("| Domain | Count |")
    lines.append("|--------|-------|")
    for domain, count in report.get("by_domain", {}).items():
        marker = "[OK]" if count >= 10 else "[LOW]"
        lines.append(f"| {domain} | {count} {marker} |")

    lines.append("\n## Recommendations\n")
    for rec in report.get("recommendations", []):
        lines.append(f"- {rec}")

    output_md_path = Path(output_md_path)
    output_md_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
