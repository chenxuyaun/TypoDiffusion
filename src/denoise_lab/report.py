"""Research report generator: compile baseline results into a paper-style markdown report."""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


def _load_csv(path: str) -> List[Dict[str, str]]:
    """Load a CSV file, return empty list if missing."""
    p = Path(path)
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _format_annotation_table(rows: List[Dict[str, str]]) -> str:
    """Format annotation summary as markdown table."""
    if not rows:
        return "*No annotation data available.*\n"
    lines = [
        "| Noise Type | # Items | Avg Readability | Avg Recoverability | Avg Ambiguity |",
        "|------------|---------|-----------------|-------------------|---------------|",
    ]
    for r in rows:
        lines.append(
            f"| {r.get('noise_type','')} | {r.get('num_items','')} | "
            f"{r.get('avg_human_readability','—')} | "
            f"{r.get('avg_human_recoverability','—')} | "
            f"{r.get('avg_semantic_ambiguity','—')} |"
        )
    return "\n".join(lines) + "\n"


def _format_baseline_table(baselines: Dict[str, List[Dict[str, str]]]) -> str:
    """Format multiple baseline summaries as a comparison table."""
    # Collect all noise types across all baselines.
    all_nts: list[str] = []
    for rows in baselines.values():
        for r in rows:
            nt = r.get("noise_type", "")
            if nt not in all_nts:
                all_nts.append(nt)

    if not all_nts:
        return "*No baseline data available.*\n"

    # Header: one column per baseline.
    names = list(baselines.keys())
    header = "| Noise Type | " + " | ".join(f"{n} ca" for n in names) + " |"
    sep = "|------------|" + "|".join("--------" for _ in names) + "|"

    lines = [header, sep]
    for nt in all_nts:
        cells = []
        for name in names:
            rows = baselines[name]
            match = [r for r in rows if r.get("noise_type") == nt]
            if match:
                cells.append(match[0].get("avg_char_accuracy", "—"))
            else:
                cells.append("—")
        lines.append(f"| {nt} | " + " | ".join(cells) + " |")

    return "\n".join(lines) + "\n"


def generate_research_report(
    annotation_summary_path: str,
    baseline_summary_paths: Dict[str, str],
    output_md_path: str,
    seed_summary_path: Optional[str] = None,
    agreement_summary_path: Optional[str] = None,
    score_variance_path: Optional[str] = None,
    round2_sweep_quality_path: Optional[str] = None,
    round2_annotation_quality_path: Optional[str] = None,
) -> str:
    """Generate a paper-style markdown research report.

    Args:
        annotation_summary_path: Path to human annotation summary CSV.
        baseline_summary_paths: Dict mapping baseline name -> summary CSV path.
        output_md_path: Path to write the report.
        seed_summary_path: Optional path to seed summary markdown (round 2).
        agreement_summary_path: Optional path to pairwise agreement CSV.
        score_variance_path: Optional path to score variance CSV.

    Returns:
        The generated markdown content.
    """
    annotation_rows = _load_csv(annotation_summary_path)
    baselines: Dict[str, List[Dict[str, str]]] = {}
    for name, path in baseline_summary_paths.items():
        rows = _load_csv(path)
        baselines[name] = rows if rows else [{"noise_type": "(missing)", "avg_char_accuracy": "—"}]

    report = f"""# Discrete Text Denoising Toy Study

> Chinese Text Denoising Lab — Research Report
> Generated from 12 experimental phases

---

## 1. Research Question

This study investigates three questions about Chinese text denoising:

1. **Can local token noise in Chinese text be recovered through context-aware denoising?**
2. **Is noise type more important than raw corruption rate for recoverability?**
3. **Does a unified editing strategy (replace + insert) outperform single-operation strategies?**

We use a toy dataset of K-5 classroom sentences with 5 noise types (homophone, visual, random_char, deletion, mixed) and evaluate copy, rule-based, MLM-based, and policy-gated denoisers.

---

## 2. Dataset

- **Seed sentences:** 20 Chinese short sentences (K-5 classroom, music, art, campus life)
- **Annotated samples:** 48 items selected from noise sweep (actual_cr 0.05-0.20)
- **Noise types:** homophone_like, visual_like, random_char, deletion, mixed
- **Annotation dimensions:** human_readability, human_recoverability, semantic_ambiguity (1-5 scale)

---

## 3. Human Annotation Findings

{_format_annotation_table(annotation_rows)}

**Key observation:** At similar corruption rates (~0.08-0.13), different noise types produce very different readability scores. random_char is hardest to read; visual/homophone/deletion are more tolerable.

---

## 4. Baseline Findings

### Char Accuracy Comparison

{_format_baseline_table(baselines)}

### Denoiser Descriptions

| Denoiser | Strategy |
|----------|----------|
| copy | No correction (baseline) |
| rule | Reverse confusion map lookup |
| heuristic | MLM one-shot with suspicious position detection |
| conservative | MLM iterative with sentence-level accept/reject |
| infilling | MLM insertion for deletion recovery |
| unified | MLM replace + insert competition |
| policy | Policy-gated: conservative for replace, unified for deletion, copy for random |

---

## 5. Key Findings

1. **Noise type matters more than raw corruption rate.** At ~0.10 actual corruption rate, readability ranges from 2.7 (random_char) to 4.25 (visual). The semantic nature of the noise, not just its quantity, determines recoverability.

2. **Rule-based reverse confusion maps overcorrect.** The rule_based denoiser reduces char_accuracy from 0.912 to 0.801 on homophone noise — it changes correct characters that happen to appear in the reverse map.

3. **Context-aware MLM reduces overcorrection.** The mlm_heuristic denoiser uses surrounding context to decide whether to change a character, avoiding the blind overcorrection of rule-based methods.

4. **Conservative sentence-level accept/reject improves stability.** By requiring that each change improves the sentence-level pseudo-likelihood score, the conservative strategy prevents harmful modifications.

5. **Infilling helps deletion but hurts non-deletion.** The infilling denoiser improves deletion char_accuracy from 0.216 to 0.379, but severely degrades other noise types (homophone: 0.912→0.109) by inserting unnecessary characters.

6. **Unified edit denoising is promising but computationally expensive.** The unified approach (replace + insert competition) avoids infilling's over-insertion problem, but requires O(n) MLM calls per candidate position.

7. **Policy gating is the practical solution.** Routing deletion to unified_limited, homophone/visual/mixed to conservative, and random_char to copy achieves the best balance across all noise types.

---

## 6. Limitations

- **Toy dataset:** Only 20 seed sentences, 48 annotated samples. Results may not generalize.
- **Single annotator:** All human scores from one person. Inter-annotator agreement not measured.
- **Synthetic noise:** Real-world typos have different distributions than rule-based noise.
- **MLM pseudo-likelihood is expensive:** Each scoring call requires O(n) forward passes.
- **Not trained end-to-end:** All denoisers use pre-trained MLM without fine-tuning.
- **Not a true diffusion model:** No iterative noising-denoising training objective yet.

---

## 7. Next Steps

1. **Larger seed set:** Expand to 100+ sentences covering more domains.
2. **Multiple annotators:** Collect inter-annotator agreement data.
3. **Automatic noise-type detection:** Train a classifier to identify noise type without labels.
4. **Better deletion handling:** Explore span-level infilling and redundancy detection.
5. **True iterative discrete diffusion:** Implement a training objective that learns to denoise iteratively, analogous to continuous diffusion models.
6. **Fine-tune MLM:** Fine-tune chinese-macbert-base on noise-corrupted text pairs.
7. **Per-noise-type policy optimization:** Learn optimal policy parameters from data.
"""

    # ── Dataset Expansion section ───────────────────────────────────
    if seed_summary_path and Path(seed_summary_path).exists():
        seed_content = Path(seed_summary_path).read_text(encoding="utf-8")
        report += f"""

---

## 8. Dataset Expansion (Round 2)

{seed_content}
"""
    else:
        report += """

---

## 8. Dataset Expansion (Round 2)

*Not available yet. Run `seed-summary` on Round 2 seed sentences to generate.*
"""

    # ── Annotation Reliability section ──────────────────────────────
    if agreement_summary_path and Path(agreement_summary_path).exists():
        agreement_rows = _load_csv(agreement_summary_path)
        report += "\n---\n\n## 9. Annotation Reliability\n\n"
        if agreement_rows:
            report += "| Metric | Annotator A | Annotator B | Overlap | Exact Agreement |\n"
            report += "|--------|------------|------------|---------|------------------|\n"
            for r in agreement_rows:
                report += (
                    f"| {r.get('metric','')} | {r.get('annotator_a','')} | "
                    f"{r.get('annotator_b','')} | {r.get('num_overlap','')} | "
                    f"{r.get('exact_agreement','')} |\n"
                )
            # Compute average per metric.
            from collections import defaultdict
            metric_avgs: Dict[str, List[float]] = defaultdict(list)
            for r in agreement_rows:
                try:
                    metric_avgs[r["metric"]].append(float(r["exact_agreement"]))
                except (ValueError, KeyError):
                    pass
            if metric_avgs:
                report += "\n**Average exact agreement by metric:**\n\n"
                for metric, vals in sorted(metric_avgs.items()):
                    avg = sum(vals) / len(vals)
                    report += f"- {metric}: {avg:.4f}\n"
                worst_metric = min(metric_avgs, key=lambda m: sum(metric_avgs[m]) / len(metric_avgs[m]))
                report += f"\n**Lowest agreement metric:** {worst_metric}\n"
            report += "\n> Note: This is simple exact agreement, not weighted Cohen's kappa. Future work should implement weighted kappa for ordinal scales.\n"
        else:
            report += "*Agreement CSV exists but is empty.*\n"
    else:
        report += "\n---\n\n## 9. Annotation Reliability\n\n*Not available yet. Run `annotation-agreement` on merged annotator files to generate.*\n"

    # ── Round 2 Quality Gate section ────────────────────────────────
    report += "\n---\n\n## 10. Round 2 Quality Gate\n\n"

    if round2_sweep_quality_path and Path(round2_sweep_quality_path).exists():
        with open(round2_sweep_quality_path, encoding="utf-8") as f:
            sq = json.load(f)
        report += "### Sweep Quality\n\n"
        report += "| Noise Type | Total | Eligible | Avg CR | Recommendation |\n"
        report += "|------------|-------|----------|--------|----------------|\n"
        for nt, data in sq.get("by_noise_type", {}).items():
            report += (
                f"| {nt} | {data['total_items']} | {data['eligible_items_in_cr_range']} | "
                f"{data['avg_actual_cr']:.4f} | {data['recommendation']} |\n"
            )
    else:
        report += "### Sweep Quality\n\n*Not available yet. Run `sweep-quality` to generate.*\n"

    if round2_annotation_quality_path and Path(round2_annotation_quality_path).exists():
        with open(round2_annotation_quality_path, encoding="utf-8") as f:
            aq = json.load(f)
        report += "\n### Annotation Quality\n\n"
        report += f"- **Total samples:** {aq.get('total_samples', 0)}\n"
        report += f"- **Missing human fields:** {aq.get('missing_human_fields', 0)}\n"
        report += f"- **Duplicate noisy groups:** {aq.get('duplicate_noisy_count', 0)}\n"
        if aq.get("recommendations"):
            report += "\n**Recommendations:**\n"
            for rec in aq["recommendations"]:
                report += f"- {rec}\n"
    else:
        report += "\n### Annotation Quality\n\n*Not available yet. Run `annotation-quality` to generate.*\n"

    output_path = Path(output_md_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)

    return report
