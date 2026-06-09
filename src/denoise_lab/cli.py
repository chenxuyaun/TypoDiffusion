"""Command-line interface for the Chinese Text Denoising Lab.

Usage:
    python -m denoise_lab.cli build --input ... --output ... --noise mixed --rate 0.15 --seed 42
    python -m denoise_lab.cli preview --input ... --limit 10
    python -m denoise_lab.cli make-annotation --input ... --output ... --limit 50
    python -m denoise_lab.cli sweep --input ... --output-dir ... --noise-types ... --rates ... --seed 42
    python -m denoise_lab.cli calibrate --input ... --output ... --noise-types ...
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .annotation import build_annotation_template
from .annotation_stats import summarize_annotation_file
from .baseline_eval import evaluate_denoiser_on_annotations, evaluate_infilling_mlm_on_annotations, evaluate_iterative_mlm_on_annotations, evaluate_mlm_denoiser_on_annotations, evaluate_policy_gated_mlm_on_annotations, evaluate_unified_edit_mlm_on_annotations, summarize_denoiser_results
from .calibration import run_calibration_report
from .dataset import build_noisy_dataset, load_jsonl
from .denoisers import DENOISER_NAMES
from .evaluate import char_accuracy, edit_distance, normalized_edit_distance
from .experiment import run_noise_sweep
from .noise import NOISE_TYPES, _NOISE_ALIASES
from .sampling import select_annotation_samples


def cmd_build(args: argparse.Namespace) -> None:
    """Build a noisy dataset from seed sentences."""
    noise_types = args.noise.split(",") if "," in args.noise else args.noise
    rates = [float(r) for r in args.rate.split(",")] if "," in str(args.rate) else float(args.rate)

    rows = build_noisy_dataset(
        input_path=args.input,
        output_path=args.output,
        noise_types=noise_types,
        rates=rates,
        seed=args.seed,
    )
    print(f"Wrote {len(rows)} rows to {args.output}")


def cmd_preview(args: argparse.Namespace) -> None:
    """Preview noisy dataset entries with evaluation metrics."""
    rows = load_jsonl(args.input)
    limit = min(args.limit, len(rows))
    print(f"Showing {limit}/{len(rows)} entries:\n")
    for row in rows[:limit]:
        orig = row["original"]
        noisy = row["noisy"]
        acc = char_accuracy(orig, noisy)
        ned = normalized_edit_distance(orig, noisy)
        print(f"  [{row['id']}] noise_type={row['noise_type']}  rate={row['noise_rate']}")
        print(f"    original : {orig}")
        print(f"    noisy    : {noisy}")
        print(f"    char_acc : {acc:.3f}    norm_edit_dist: {ned:.3f}")
        print()


def cmd_make_annotation(args: argparse.Namespace) -> None:
    """Generate an annotation template from a noisy dataset."""
    items = build_annotation_template(
        input_path=args.input,
        output_path=args.output,
        limit=args.limit,
    )
    print(f"Wrote {len(items)} annotation items to {args.output}")


def cmd_sweep(args: argparse.Namespace) -> None:
    """Run a noise-type × rate sweep and output metrics."""
    noise_types = [nt.strip() for nt in args.noise_types.split(",")]
    rates = [float(r.strip()) for r in args.rates.split(",")]

    result = run_noise_sweep(
        input_path=args.input,
        output_dir=args.output_dir,
        noise_types=noise_types,
        rates=rates,
        seed=args.seed,
    )

    print(f"Sweep complete: {len(result['summary'])} configurations")
    print(f"  Items : {result['items_path']}")
    print(f"  Summary: {result['summary_path']}\n")

    # Print summary table.
    hdr = (
        f"{'noise_type':<12} {'rate':>6} {'n':>4} "
        f"{'avg_ned':>8} {'avg_cr':>8} {'avg_act':>8} "
        f"{'eff_ratio':>10} {'em_rate':>8}"
    )
    print(hdr)
    print("-" * len(hdr))
    for row in result["summary"]:
        print(
            f"{row['noise_type']:<12} {row['rate']:>6.2f} {row['num_items']:>4} "
            f"{row['avg_normalized_edit_distance']:>8.4f} "
            f"{row['avg_corruption_rate']:>8.4f} "
            f"{row['avg_actual_corruption_rate']:>8.4f} "
            f"{row['effective_noise_ratio']:>10.4f} "
            f"{row['exact_match_rate']:>8.4f}"
        )


def cmd_calibrate(args: argparse.Namespace) -> None:
    """Run noise coverage calibration analysis."""
    noise_types = [nt.strip() for nt in args.noise_types.split(",")]

    report = run_calibration_report(
        input_path=args.input,
        output_path=args.output,
        noise_types=noise_types,
    )

    print(f"Calibration report written to {args.output}\n")
    for nt, analysis in report["noise_types"].items():
        print(f"  {nt}:")
        print(f"    coverage       = {analysis['coverage']:.4f} "
              f"({analysis['eligible_chars']}/{analysis['total_chars']} chars)")
        top3 = analysis["top_eligible_chars"][:3]
        if top3:
            chars = ", ".join(f"{e['char']}({e['count']})" for e in top3)
            print(f"    top eligible   : {chars}")
        miss3 = analysis["missing_common_chars"][:3]
        if miss3:
            chars = ", ".join(f"{e['char']}({e['count']})" for e in miss3)
            print(f"    top missing    : {chars}")
        print()


def cmd_sample_annotation(args: argparse.Namespace) -> None:
    """Select annotation samples from sweep results."""
    noise_types = [nt.strip() for nt in args.noise_types.split(",")]

    result = select_annotation_samples(
        sweep_items_path=args.input,
        output_path=args.output,
        target_noise_types=noise_types,
        min_actual_cr=args.min_actual_cr,
        max_actual_cr=args.max_actual_cr,
        max_per_noise_type=args.max_per_noise_type,
        seed=args.seed,
    )

    print(f"Selected {result['total_selected']} samples -> {result['output_path']}")
    print(f"  Filter: actual_cr in [{args.min_actual_cr}, {args.max_actual_cr}], "
          f"max {args.max_per_noise_type} per type\n")
    for nt, count in result["per_noise_type"].items():
        status = "[OK]" if count >= args.max_per_noise_type else f"(only {count} available)"
        print(f"  {nt:<15} {count:>3} items  {status}")


def cmd_annotation_summary(args: argparse.Namespace) -> None:
    """Summarize a human annotation file."""
    result = summarize_annotation_file(
        input_path=args.input,
        output_csv_path=args.output_csv,
        output_md_path=args.output_md,
    )

    print(f"Annotation summary:")
    print(f"  Total items: {result['total_items']}")
    print(f"  Unlabeled:   {result['total_unlabeled']}")
    print(f"  CSV: {args.output_csv}")
    print(f"  MD:  {args.output_md}")
    for row in result["per_noise_type"]:
        print(f"  {row['noise_type']}: {row['num_items']} items, "
              f"{row['num_unlabeled']} unlabeled")


def cmd_eval_baseline(args: argparse.Namespace) -> None:
    """Evaluate a baseline denoiser on the annotation set."""
    results = evaluate_denoiser_on_annotations(
        input_path=args.input,
        output_path=args.output,
        denoiser_name=args.denoiser,
    )

    summary = summarize_denoiser_results(
        input_path=args.output,
        output_csv_path=args.summary,
    )

    print(f"Denoiser: {args.denoiser}")
    print(f"  Results: {len(results)} items -> {args.output}")
    print(f"  Summary: {args.summary}\n")

    print(f"{'noise_type':<15} {'n':>4} {'em_rate':>8} {'avg_ca':>8} {'avg_ned':>8} {'read.':>6} {'recov.':>7} {'ambig.':>7}")
    print("-" * 70)
    for row in summary:
        r = row.get("avg_human_readability", "")
        rec = row.get("avg_human_recoverability", "")
        a = row.get("avg_semantic_ambiguity", "")
        r_s = f"{r:>6.2f}" if isinstance(r, (int, float)) else f"{'--':>6}"
        rec_s = f"{rec:>7.2f}" if isinstance(rec, (int, float)) else f"{'--':>7}"
        a_s = f"{a:>7.2f}" if isinstance(a, (int, float)) else f"{'--':>7}"
        print(
            f"{row['noise_type']:<15} {row['num_items']:>4} "
            f"{row['exact_match_rate']:>8.4f} "
            f"{row['avg_char_accuracy']:>8.4f} "
            f"{row['avg_normalized_edit_distance']:>8.4f} "
            f"{r_s} {rec_s} {a_s}"
        )


def cmd_eval_mlm(args: argparse.Namespace) -> None:
    """Evaluate an MLM-based denoiser."""
    try:
        results = evaluate_mlm_denoiser_on_annotations(
            input_path=args.input,
            output_path=args.output,
            denoiser_name=args.denoiser,
            model_name_or_path=args.model,
            top_k=args.top_k,
            min_confidence=args.min_confidence,
            max_items=args.max_items,
        )
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    summary = summarize_denoiser_results(
        input_path=args.output,
        output_csv_path=args.summary,
    )

    n_items = len(results)
    em = sum(1 for r in results if r["exact_match"])
    print(f"MLM Denoiser: {args.denoiser}")
    print(f"  Model:   {args.model}")
    print(f"  Results: {n_items} items, {em} exact matches")
    print(f"  Output:  {args.output}")
    print(f"  Summary: {args.summary}\n")

    print(f"{'noise_type':<15} {'n':>4} {'em_rate':>8} {'avg_ca':>8} {'avg_ned':>8}")
    print("-" * 45)
    for row in summary:
        print(
            f"{row['noise_type']:<15} {row['num_items']:>4} "
            f"{row['exact_match_rate']:>8.4f} "
            f"{row['avg_char_accuracy']:>8.4f} "
            f"{row['avg_normalized_edit_distance']:>8.4f}"
        )


def cmd_eval_iterative_mlm(args: argparse.Namespace) -> None:
    """Evaluate iterative MLM denoiser (greedy or conservative)."""
    try:
        results = evaluate_iterative_mlm_on_annotations(
            input_path=args.input,
            output_path=args.output,
            model_name_or_path=args.model,
            top_k=args.top_k,
            min_confidence=args.min_confidence,
            max_rounds=args.max_rounds,
            max_positions=args.max_positions,
            max_items=args.max_items,
            strategy=args.strategy,
            min_score_delta=args.min_score_delta,
            score_max_positions=args.score_max_positions,
        )
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    summary = summarize_denoiser_results(
        input_path=args.output,
        output_csv_path=args.summary,
    )

    n_items = len(results)
    em = sum(1 for r in results if r["exact_match"])
    avg_changes = sum(r["num_changes"] for r in results) / n_items if n_items else 0
    print(f"MLM Iterative ({args.strategy}) Denoiser")
    print(f"  Model:      {args.model}")
    print(f"  Results:    {n_items} items, {em} exact matches")
    print(f"  Avg changes: {avg_changes:.2f} per sentence")
    print(f"  Output:     {args.output}")
    print(f"  Summary:    {args.summary}\n")

    print(f"{'noise_type':<15} {'n':>4} {'em_rate':>8} {'avg_ca':>8} {'avg_ned':>8}")
    print("-" * 45)
    for row in summary:
        print(
            f"{row['noise_type']:<15} {row['num_items']:>4} "
            f"{row['exact_match_rate']:>8.4f} "
            f"{row['avg_char_accuracy']:>8.4f} "
            f"{row['avg_normalized_edit_distance']:>8.4f}"
        )


def cmd_eval_infilling_mlm(args: argparse.Namespace) -> None:
    """Evaluate infilling MLM denoiser."""
    try:
        results = evaluate_infilling_mlm_on_annotations(
            input_path=args.input,
            output_path=args.output,
            model_name_or_path=args.model,
            top_k=args.top_k,
            min_confidence=args.min_confidence,
            min_score_delta=args.min_score_delta,
            max_insertions=args.max_insertions,
            score_max_positions=args.score_max_positions,
            max_candidate_positions=args.max_candidate_positions,
            max_items=args.max_items,
        )
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    summary = summarize_denoiser_results(
        input_path=args.output,
        output_csv_path=args.summary,
    )

    n_items = len(results)
    em = sum(1 for r in results if r["exact_match"])
    avg_ins = sum(r["num_insertions"] for r in results) / n_items if n_items else 0
    print(f"MLM Infilling Denoiser")
    print(f"  Model:         {args.model}")
    print(f"  Results:       {n_items} items, {em} exact matches")
    print(f"  Avg insertions: {avg_ins:.2f} per sentence")
    print(f"  Output:        {args.output}")
    print(f"  Summary:       {args.summary}\n")

    print(f"{'noise_type':<15} {'n':>4} {'em_rate':>8} {'avg_ca':>8} {'avg_ned':>8}")
    print("-" * 45)
    for row in summary:
        print(
            f"{row['noise_type']:<15} {row['num_items']:>4} "
            f"{row['exact_match_rate']:>8.4f} "
            f"{row['avg_char_accuracy']:>8.4f} "
            f"{row['avg_normalized_edit_distance']:>8.4f}"
        )


def cmd_eval_unified_mlm(args: argparse.Namespace) -> None:
    """Evaluate unified edit MLM denoiser."""
    try:
        results = evaluate_unified_edit_mlm_on_annotations(
            input_path=args.input,
            output_path=args.output,
            model_name_or_path=args.model,
            top_k=args.top_k,
            min_confidence=args.min_confidence,
            min_score_delta=args.min_score_delta,
            max_rounds=args.max_rounds,
            replace_max_positions=args.replace_max_positions,
            insert_max_positions=args.insert_max_positions,
            score_max_positions=args.score_max_positions,
            max_items=args.max_items,
        )
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    summary = summarize_denoiser_results(
        input_path=args.output,
        output_csv_path=args.summary,
    )

    n_items = len(results)
    em = sum(1 for r in results if r["exact_match"])
    avg_edits = sum(r["num_edits"] for r in results) / n_items if n_items else 0
    avg_rep = sum(r["num_replaces"] for r in results) / n_items if n_items else 0
    avg_ins = sum(r["num_inserts"] for r in results) / n_items if n_items else 0
    print(f"MLM Unified Edit Denoiser")
    print(f"  Model:       {args.model}")
    print(f"  Results:     {n_items} items, {em} exact matches")
    print(f"  Avg edits:   {avg_edits:.2f}/sentence (replace={avg_rep:.2f}, insert={avg_ins:.2f})")
    print(f"  Output:      {args.output}")
    print(f"  Summary:     {args.summary}\n")

    print(f"{'noise_type':<15} {'n':>4} {'em_rate':>8} {'avg_ca':>8} {'avg_ned':>8}")
    print("-" * 45)
    for row in summary:
        print(
            f"{row['noise_type']:<15} {row['num_items']:>4} "
            f"{row['exact_match_rate']:>8.4f} "
            f"{row['avg_char_accuracy']:>8.4f} "
            f"{row['avg_normalized_edit_distance']:>8.4f}"
        )


def cmd_sweep_unified_mlm(args: argparse.Namespace) -> None:
    """Run unified edit threshold sweep."""
    from .sweep_unified import run_unified_threshold_sweep, DEFAULT_CONFIGS

    configs = DEFAULT_CONFIGS
    # Override defaults with CLI args if provided.
    if args.max_rounds is not None:
        for c in configs:
            c["max_rounds"] = args.max_rounds
    if args.insert_max_positions is not None:
        for c in configs:
            c["insert_max_positions"] = args.insert_max_positions
    if args.score_max_positions is not None:
        for c in configs:
            c["score_max_positions"] = args.score_max_positions

    try:
        result = run_unified_threshold_sweep(
            input_path=args.input,
            output_dir=args.output_dir,
            model_name_or_path=args.model,
            configs=configs,
            max_items=args.max_items,
        )
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Unified sweep complete: {result['num_configs']} configs")
    print(f"  Summary: {result['summary_path']}\n")

    # Print condensed summary.
    rows = result["summary_rows"]
    print(f"{'config':<8} {'noise':<12} {'em_rate':>8} {'avg_ca':>8} {'edits':>6} {'reps':>5} {'ins':>5} {'calls':>6}")
    print("-" * 65)
    for row in rows:
        print(
            f"{row.get('config_id',''):<8} {row.get('noise_type',''):<12} "
            f"{row.get('exact_match_rate',0):>8.4f} "
            f"{row.get('avg_char_accuracy',0):>8.4f} "
            f"{row.get('avg_num_edits',''):>6} "
            f"{row.get('avg_num_replaces',''):>5} "
            f"{row.get('avg_num_inserts',''):>5} "
            f"{row.get('avg_num_scoring_calls_estimate',''):>6}"
        )


def cmd_eval_policy_gated(args: argparse.Namespace) -> None:
    """Evaluate policy-gated denoiser."""
    try:
        results = evaluate_policy_gated_mlm_on_annotations(
            input_path=args.input,
            output_path=args.output,
            model_name_or_path=args.model,
            top_k=args.top_k,
            max_items=args.max_items,
        )
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    summary = summarize_denoiser_results(
        input_path=args.output,
        output_csv_path=args.summary,
    )

    n_items = len(results)
    em = sum(1 for r in results if r["exact_match"])
    policy_counts: dict = {}
    for r in results:
        p = r.get("selected_policy", "unknown")
        policy_counts[p] = policy_counts.get(p, 0) + 1

    print(f"Policy-Gated Denoiser")
    print(f"  Model:    {args.model}")
    print(f"  Results:  {n_items} items, {em} exact matches")
    print(f"  Policies: {policy_counts}")
    print(f"  Output:   {args.output}")
    print(f"  Summary:  {args.summary}\n")

    print(f"{'noise_type':<15} {'n':>4} {'em_rate':>8} {'avg_ca':>8} {'avg_ned':>8}")
    print("-" * 45)
    for row in summary:
        print(
            f"{row['noise_type']:<15} {row['num_items']:>4} "
            f"{row['exact_match_rate']:>8.4f} "
            f"{row['avg_char_accuracy']:>8.4f} "
            f"{row['avg_normalized_edit_distance']:>8.4f}"
        )


def cmd_generate_report(args: argparse.Namespace) -> None:
    """Generate a paper-style research report."""
    from .report import generate_research_report

    # Parse baseline-summaries: key=path pairs.
    baseline_paths: dict = {}
    if args.baseline_summaries:
        for item in args.baseline_summaries:
            if "=" in item:
                key, path = item.split("=", 1)
                baseline_paths[key.strip()] = path.strip()

    report = generate_research_report(
        annotation_summary_path=args.annotation_summary,
        baseline_summary_paths=baseline_paths,
        output_md_path=args.output,
        seed_summary_path=getattr(args, "seed_summary", None),
        agreement_summary_path=getattr(args, "agreement_summary", None),
        score_variance_path=getattr(args, "score_variance", None),
        round2_sweep_quality_path=getattr(args, "round2_sweep_quality", None),
        round2_annotation_quality_path=getattr(args, "round2_annotation_quality", None),
    )

    print(f"Report generated: {args.output}")
    print(f"  {len(report)} characters")
    print(f"  Baselines: {list(baseline_paths.keys())}")


def cmd_seed_summary(args: argparse.Namespace) -> None:
    """Generate seed sentence summary."""
    from .seed_stats import summarize_seed_sentences, write_seed_summary_markdown

    summary = summarize_seed_sentences(args.input)
    write_seed_summary_markdown(summary, args.output)

    print(f"Seed summary: {summary['num_sentences']} sentences")
    print(f"  Domains: {summary['domain_counts']}")
    print(f"  Avg length: {summary['avg_length']} chars")
    print(f"  Output: {args.output}")


def cmd_normalize_annotations(args: argparse.Namespace) -> None:
    """Add annotator_id to an annotation file."""
    from .agreement import normalize_annotator_file

    items = normalize_annotator_file(args.input, args.annotator_id, args.output)
    print(f"Normalized {len(items)} items with annotator_id={args.annotator_id} -> {args.output}")


def cmd_merge_annotations(args: argparse.Namespace) -> None:
    """Merge multiple annotator files."""
    from .agreement import merge_annotator_files

    items = merge_annotator_files(args.inputs, args.output)
    annotators = {it.get("annotator_id", "") for it in items}
    print(f"Merged {len(items)} items from {len(annotators)} annotators -> {args.output}")


def cmd_annotation_agreement(args: argparse.Namespace) -> None:
    """Compute annotation agreement and score variance."""
    from .agreement import compute_pairwise_agreement, compute_score_variance

    agreement = compute_pairwise_agreement(args.input, args.agreement_output)
    variance = compute_score_variance(args.input, args.variance_output)

    print(f"Agreement: {len(agreement)} rows -> {args.agreement_output}")
    print(f"Variance:  {len(variance)} rows -> {args.variance_output}")
    for r in agreement:
        print(f"  {r['metric']}: {r['annotator_a']} vs {r['annotator_b']} = {r['exact_agreement']:.4f}")


def cmd_sweep_quality(args: argparse.Namespace) -> None:
    """Analyze sweep quality for annotation readiness."""
    from .quality_gate import analyze_sweep_quality, write_sweep_quality_markdown

    report = analyze_sweep_quality(
        sweep_items_path=args.input,
        output_json_path=args.output_json,
        min_actual_cr=args.min_actual_cr,
        max_actual_cr=args.max_actual_cr,
    )

    write_sweep_quality_markdown(args.output_json, args.output_md)

    print(f"Sweep quality report:")
    print(f"  Items: {report['overall']['num_items']}")
    print(f"  Noise types: {report['overall']['num_noise_types']}")
    print(f"  JSON: {args.output_json}")
    print(f"  MD:   {args.output_md}\n")
    for nt, data in sorted(report["by_noise_type"].items()):
        print(f"  {nt}: {data['eligible_items_in_cr_range']} eligible, rec={data['recommendation']}")


def cmd_annotation_quality(args: argparse.Namespace) -> None:
    """Analyze annotation sample quality."""
    from .quality_gate import analyze_annotation_sample_quality, write_annotation_quality_markdown

    report = analyze_annotation_sample_quality(args.input, args.output_json)
    write_annotation_quality_markdown(args.output_json, args.output_md)

    print(f"Annotation quality report:")
    print(f"  Samples: {report['total_samples']}")
    print(f"  Missing fields: {report['missing_human_fields']}")
    print(f"  Duplicate noisy: {report['duplicate_noisy_count']}")
    print(f"  JSON: {args.output_json}")
    print(f"  MD:   {args.output_md}\n")
    for rec in report["recommendations"]:
        print(f"  - {rec}")


def cmd_confusion_report(args: argparse.Namespace) -> None:
    """Analyze confusion map coverage on seed sentences."""
    from .confusion_report import analyze_confusion_coverage_on_seed, write_confusion_coverage_markdown

    report = analyze_confusion_coverage_on_seed(args.seed, args.output_json)
    write_confusion_coverage_markdown(args.output_json, args.output_md)

    h = report["homophone"]
    v = report["visual"]
    print(f"Confusion map coverage report:")
    print(f"  Homophone: {h['num_map_keys']} keys, coverage={h['coverage']:.4f}")
    print(f"  Visual:    {v['num_map_keys']} keys, coverage={v['coverage']:.4f}")
    print(f"  JSON: {args.output_json}")
    print(f"  MD:   {args.output_md}")


def main(argv: Optional[List[str]] = None) -> None:
    all_noise = NOISE_TYPES + list(_NOISE_ALIASES.keys())

    parser = argparse.ArgumentParser(
        prog="denoise_lab",
        description="Chinese Text Denoising Lab – rule-based noise injection",
    )
    sub = parser.add_subparsers(dest="command")

    # build
    p_build = sub.add_parser("build", help="Build a noisy dataset")
    p_build.add_argument("--input", required=True, help="Path to seed JSONL")
    p_build.add_argument("--output", required=True, help="Path for output JSONL")
    p_build.add_argument(
        "--noise", default="mixed",
        help=f"Noise type(s), comma-separated. Choices: {all_noise}",
    )
    p_build.add_argument("--rate", default="0.15", help="Noise rate(s), comma-separated")
    p_build.add_argument("--seed", type=int, default=42, help="Random seed")

    # preview
    p_preview = sub.add_parser("preview", help="Preview noisy dataset entries")
    p_preview.add_argument("--input", required=True, help="Path to noisy JSONL")
    p_preview.add_argument("--limit", type=int, default=10, help="Max entries to show")

    # make-annotation
    p_ann = sub.add_parser("make-annotation", help="Generate annotation template")
    p_ann.add_argument("--input", required=True, help="Path to noisy dataset JSONL")
    p_ann.add_argument("--output", required=True, help="Path for annotation template JSONL")
    p_ann.add_argument("--limit", type=int, default=None, help="Max items to include")

    # sweep
    p_sweep = sub.add_parser("sweep", help="Run noise-type × rate sweep")
    p_sweep.add_argument("--input", required=True, help="Path to seed sentences JSONL")
    p_sweep.add_argument("--output-dir", required=True, help="Directory for sweep outputs")
    p_sweep.add_argument(
        "--noise-types", required=True,
        help=f"Comma-separated noise types. Choices: {all_noise}",
    )
    p_sweep.add_argument(
        "--rates", required=True,
        help="Comma-separated noise rates (e.g. '0.05,0.10,0.20,0.30')",
    )
    p_sweep.add_argument("--seed", type=int, default=42, help="Random seed")

    # calibrate
    p_cal = sub.add_parser("calibrate", help="Run noise coverage calibration")
    p_cal.add_argument("--input", required=True, help="Path to seed sentences JSONL")
    p_cal.add_argument("--output", required=True, help="Path for calibration JSON report")
    p_cal.add_argument(
        "--noise-types", required=True,
        help=f"Comma-separated noise types. Choices: {all_noise}",
    )

    # sample-annotation
    p_sample = sub.add_parser("sample-annotation", help="Select annotation samples from sweep")
    p_sample.add_argument("--input", required=True, help="Path to sweep_items.jsonl")
    p_sample.add_argument("--output", required=True, help="Path for annotation JSONL")
    p_sample.add_argument(
        "--noise-types", required=True,
        help="Comma-separated noise types to include",
    )
    p_sample.add_argument("--min-actual-cr", type=float, default=0.05,
                          help="Min actual_corruption_rate (inclusive)")
    p_sample.add_argument("--max-actual-cr", type=float, default=0.20,
                          help="Max actual_corruption_rate (inclusive)")
    p_sample.add_argument("--max-per-noise-type", type=int, default=10,
                          help="Max samples per noise type")
    p_sample.add_argument("--seed", type=int, default=42, help="Random seed")

    # annotation-summary
    p_asum = sub.add_parser("annotation-summary", help="Summarize annotation file")
    p_asum.add_argument("--input", required=True, help="Path to annotation JSONL")
    p_asum.add_argument("--output-csv", required=True, help="Path for summary CSV")
    p_asum.add_argument("--output-md", required=True, help="Path for summary Markdown")

    # eval-baseline
    p_eval = sub.add_parser("eval-baseline", help="Evaluate a baseline denoiser")
    p_eval.add_argument("--input", required=True, help="Path to annotation JSONL")
    p_eval.add_argument("--output", required=True, help="Path for results JSONL")
    p_eval.add_argument("--summary", required=True, help="Path for summary CSV")
    p_eval.add_argument(
        "--denoiser", required=True,
        choices=DENOISER_NAMES,
        help=f"Denoiser to evaluate. Choices: {DENOISER_NAMES}",
    )

    # eval-mlm
    p_mlm = sub.add_parser("eval-mlm", help="Evaluate an MLM-based denoiser")
    p_mlm.add_argument("--input", required=True, help="Path to annotation JSONL")
    p_mlm.add_argument("--output", required=True, help="Path for results JSONL")
    p_mlm.add_argument("--summary", required=True, help="Path for summary CSV")
    p_mlm.add_argument(
        "--denoiser", required=True,
        choices=["mlm_oracle_mask", "mlm_heuristic_mask"],
        help="MLM denoiser variant",
    )
    p_mlm.add_argument("--model", default="hfl/chinese-macbert-base",
                        help="HuggingFace model name or local path")
    p_mlm.add_argument("--top-k", type=int, default=5, help="MLM top-k candidates")
    p_mlm.add_argument("--min-confidence", type=float, default=0.0,
                        help="Min confidence threshold for replacement")
    p_mlm.add_argument("--max-items", type=int, default=None,
                        help="Max items to process (for speed)")

    # eval-iterative-mlm
    p_iter = sub.add_parser("eval-iterative-mlm", help="Evaluate iterative greedy MLM denoiser")
    p_iter.add_argument("--input", required=True, help="Path to annotation JSONL")
    p_iter.add_argument("--output", required=True, help="Path for results JSONL")
    p_iter.add_argument("--summary", required=True, help="Path for summary CSV")
    p_iter.add_argument("--model", default="hfl/chinese-macbert-base",
                        help="HuggingFace model name or local path")
    p_iter.add_argument("--top-k", type=int, default=5, help="MLM top-k candidates")
    p_iter.add_argument("--min-confidence", type=float, default=0.2,
                        help="Min confidence threshold")
    p_iter.add_argument("--max-rounds", type=int, default=3, help="Max iterative rounds")
    p_iter.add_argument("--max-positions", type=int, default=5,
                        help="Max suspicious positions per round")
    p_iter.add_argument("--max-items", type=int, default=None, help="Max items to process")
    p_iter.add_argument("--strategy", choices=["greedy", "conservative"], default="greedy",
                        help="Denoising strategy")
    p_iter.add_argument("--min-score-delta", type=float, default=0.0,
                        help="Min sentence-level score improvement (conservative)")
    p_iter.add_argument("--score-max-positions", type=int, default=20,
                        help="Max positions for pseudo-likelihood scoring (conservative)")

    # eval-infilling-mlm
    p_infill = sub.add_parser("eval-infilling-mlm", help="Evaluate infilling MLM denoiser")
    p_infill.add_argument("--input", required=True, help="Path to annotation JSONL")
    p_infill.add_argument("--output", required=True, help="Path for results JSONL")
    p_infill.add_argument("--summary", required=True, help="Path for summary CSV")
    p_infill.add_argument("--model", default="hfl/chinese-macbert-base",
                           help="HuggingFace model name or local path")
    p_infill.add_argument("--top-k", type=int, default=5, help="MLM top-k candidates")
    p_infill.add_argument("--min-confidence", type=float, default=0.2,
                           help="Min confidence threshold")
    p_infill.add_argument("--min-score-delta", type=float, default=0.0,
                           help="Min sentence-level score improvement")
    p_infill.add_argument("--max-insertions", type=int, default=2,
                           help="Max characters to insert per sentence")
    p_infill.add_argument("--score-max-positions", type=int, default=20,
                           help="Max positions for pseudo-likelihood scoring")
    p_infill.add_argument("--max-candidate-positions", type=int, default=20,
                           help="Max insertion positions to try per round")
    p_infill.add_argument("--max-items", type=int, default=None, help="Max items to process")

    # eval-unified-mlm
    p_unified = sub.add_parser("eval-unified-mlm", help="Evaluate unified edit MLM denoiser")
    p_unified.add_argument("--input", required=True, help="Path to annotation JSONL")
    p_unified.add_argument("--output", required=True, help="Path for results JSONL")
    p_unified.add_argument("--summary", required=True, help="Path for summary CSV")
    p_unified.add_argument("--model", default="hfl/chinese-macbert-base",
                            help="HuggingFace model name or local path")
    p_unified.add_argument("--top-k", type=int, default=5, help="MLM top-k candidates")
    p_unified.add_argument("--min-confidence", type=float, default=0.2,
                            help="Min confidence threshold")
    p_unified.add_argument("--min-score-delta", type=float, default=0.0,
                            help="Min sentence-level score improvement")
    p_unified.add_argument("--max-rounds", type=int, default=3, help="Max edit rounds")
    p_unified.add_argument("--replace-max-positions", type=int, default=5,
                            help="Max suspicious positions for replace")
    p_unified.add_argument("--insert-max-positions", type=int, default=20,
                            help="Max candidate positions for insert")
    p_unified.add_argument("--score-max-positions", type=int, default=20,
                            help="Max positions for pseudo-likelihood scoring")
    p_unified.add_argument("--max-items", type=int, default=None, help="Max items to process")

    # sweep-unified-mlm
    p_swu = sub.add_parser("sweep-unified-mlm", help="Run unified edit threshold sweep")
    p_swu.add_argument("--input", required=True, help="Path to annotation JSONL")
    p_swu.add_argument("--output-dir", required=True, help="Directory for sweep outputs")
    p_swu.add_argument("--model", default="hfl/chinese-macbert-base",
                        help="HuggingFace model name or local path")
    p_swu.add_argument("--max-items", type=int, default=None, help="Max items to process")
    p_swu.add_argument("--max-rounds", type=int, default=None,
                        help="Override max_rounds in all configs")
    p_swu.add_argument("--insert-max-positions", type=int, default=None,
                        help="Override insert_max_positions in all configs")
    p_swu.add_argument("--score-max-positions", type=int, default=None,
                        help="Override score_max_positions in all configs")

    # eval-policy-gated
    p_pg = sub.add_parser("eval-policy-gated", help="Evaluate policy-gated denoiser")
    p_pg.add_argument("--input", required=True, help="Path to annotation JSONL")
    p_pg.add_argument("--output", required=True, help="Path for results JSONL")
    p_pg.add_argument("--summary", required=True, help="Path for summary CSV")
    p_pg.add_argument("--model", default="hfl/chinese-macbert-base",
                       help="HuggingFace model name or local path")
    p_pg.add_argument("--top-k", type=int, default=5, help="MLM top-k candidates")
    p_pg.add_argument("--max-items", type=int, default=None, help="Max items to process")

    # generate-report
    p_rpt = sub.add_parser("generate-report", help="Generate paper-style research report")
    p_rpt.add_argument("--annotation-summary", required=True,
                        help="Path to annotation summary CSV")
    p_rpt.add_argument("--baseline-summaries", nargs="*", default=[],
                        help="Baseline summary CSVs as key=path pairs")
    p_rpt.add_argument("--output", required=True, help="Path for report markdown")
    p_rpt.add_argument("--seed-summary", default=None,
                        help="Optional path to seed summary markdown")
    p_rpt.add_argument("--agreement-summary", default=None,
                        help="Optional path to pairwise agreement CSV")
    p_rpt.add_argument("--score-variance", default=None,
                        help="Optional path to score variance CSV")

    p_rpt.add_argument("--round2-sweep-quality", default=None,
                        help="Optional path to round2 sweep quality JSON")
    p_rpt.add_argument("--round2-annotation-quality", default=None,
                        help="Optional path to round2 annotation quality JSON")

    # seed-summary
    p_ss = sub.add_parser("seed-summary", help="Summarize seed sentence statistics")
    p_ss.add_argument("--input", required=True, help="Path to seed JSONL")
    p_ss.add_argument("--output", required=True, help="Path for summary markdown")

    # normalize-annotations
    p_na = sub.add_parser("normalize-annotations", help="Add annotator_id to annotation file")
    p_na.add_argument("--input", required=True, help="Path to annotation JSONL")
    p_na.add_argument("--annotator-id", required=True, help="Annotator ID to add")
    p_na.add_argument("--output", required=True, help="Path for normalized output")

    # merge-annotations
    p_ma = sub.add_parser("merge-annotations", help="Merge multiple annotator files")
    p_ma.add_argument("--inputs", nargs="+", required=True, help="Paths to annotator JSONL files")
    p_ma.add_argument("--output", required=True, help="Path for merged output")

    # annotation-agreement
    p_aa = sub.add_parser("annotation-agreement", help="Compute annotation agreement")
    p_aa.add_argument("--input", required=True, help="Path to merged annotation JSONL")
    p_aa.add_argument("--agreement-output", required=True, help="Path for agreement CSV")
    p_aa.add_argument("--variance-output", required=True, help="Path for score variance CSV")

    # sweep-quality
    p_sq = sub.add_parser("sweep-quality", help="Analyze sweep quality for annotation readiness")
    p_sq.add_argument("--input", required=True, help="Path to sweep_items.jsonl")
    p_sq.add_argument("--output-json", required=True, help="Path for quality JSON")
    p_sq.add_argument("--output-md", required=True, help="Path for quality markdown")
    p_sq.add_argument("--min-actual-cr", type=float, default=0.05, help="Min target CR")
    p_sq.add_argument("--max-actual-cr", type=float, default=0.20, help="Max target CR")

    # annotation-quality
    p_aq = sub.add_parser("annotation-quality", help="Analyze annotation sample quality")
    p_aq.add_argument("--input", required=True, help="Path to annotation JSONL")
    p_aq.add_argument("--output-json", required=True, help="Path for quality JSON")
    p_aq.add_argument("--output-md", required=True, help="Path for quality markdown")

    # confusion-report
    p_cr = sub.add_parser("confusion-report", help="Analyze confusion map coverage")
    p_cr.add_argument("--seed", required=True, help="Path to seed sentences JSONL")
    p_cr.add_argument("--output-json", required=True, help="Path for coverage JSON")
    p_cr.add_argument("--output-md", required=True, help="Path for coverage markdown")

    args = parser.parse_args(argv)
    if args.command == "build":
        cmd_build(args)
    elif args.command == "preview":
        cmd_preview(args)
    elif args.command == "make-annotation":
        cmd_make_annotation(args)
    elif args.command == "sweep":
        cmd_sweep(args)
    elif args.command == "calibrate":
        cmd_calibrate(args)
    elif args.command == "sample-annotation":
        cmd_sample_annotation(args)
    elif args.command == "annotation-summary":
        cmd_annotation_summary(args)
    elif args.command == "eval-baseline":
        cmd_eval_baseline(args)
    elif args.command == "eval-mlm":
        cmd_eval_mlm(args)
    elif args.command == "eval-iterative-mlm":
        cmd_eval_iterative_mlm(args)
    elif args.command == "eval-infilling-mlm":
        cmd_eval_infilling_mlm(args)
    elif args.command == "eval-unified-mlm":
        cmd_eval_unified_mlm(args)
    elif args.command == "sweep-unified-mlm":
        cmd_sweep_unified_mlm(args)
    elif args.command == "eval-policy-gated":
        cmd_eval_policy_gated(args)
    elif args.command == "generate-report":
        cmd_generate_report(args)
    elif args.command == "seed-summary":
        cmd_seed_summary(args)
    elif args.command == "normalize-annotations":
        cmd_normalize_annotations(args)
    elif args.command == "merge-annotations":
        cmd_merge_annotations(args)
    elif args.command == "annotation-agreement":
        cmd_annotation_agreement(args)
    elif args.command == "sweep-quality":
        cmd_sweep_quality(args)
    elif args.command == "annotation-quality":
        cmd_annotation_quality(args)
    elif args.command == "confusion-report":
        cmd_confusion_report(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
