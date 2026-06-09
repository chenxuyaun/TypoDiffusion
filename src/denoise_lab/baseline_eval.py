"""Baseline evaluation pipeline.

Run a denoiser on the human annotation set and compute metrics.
"""

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .dataset import load_jsonl, write_jsonl
from .denoisers import copy_denoise, oracle_map_denoise, rule_based_denoise
from .evaluate import char_accuracy, exact_match, normalized_edit_distance
from .noise import resolve_noise_type


def _apply_denoiser(
    item: Dict[str, Any],
    denoiser_name: str,
) -> str:
    """Apply the named denoiser to an annotation item and return predicted text."""
    noisy = item["noisy"]
    if denoiser_name == "copy":
        return copy_denoise(noisy)
    elif denoiser_name == "rule_based":
        nt = item.get("noise_type")
        return rule_based_denoise(noisy, noise_type=nt)
    elif denoiser_name == "oracle_map":
        cp = item.get("changed_positions", [])
        return oracle_map_denoise(noisy, cp)
    else:
        raise ValueError(f"Unknown denoiser: {denoiser_name!r}")


def evaluate_denoiser_on_annotations(
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    denoiser_name: str,
) -> List[Dict[str, Any]]:
    """Evaluate a denoiser on the human annotation file.

    Args:
        input_path: Path to human_annotation_round1.jsonl.
        output_path: Path for results JSONL.
        denoiser_name: One of 'copy', 'rule_based', 'oracle_map'.

    Returns:
        List of result dicts.
    """
    items = load_jsonl(input_path)
    results: List[Dict[str, Any]] = []

    for item in items:
        original = item["original"]
        noisy = item["noisy"]
        predicted = _apply_denoiser(item, denoiser_name)

        results.append({
            "id": item["id"],
            "noise_type": item.get("noise_type", ""),
            "original": original,
            "noisy": noisy,
            "predicted": predicted,
            "denoiser": denoiser_name,
            "exact_match": exact_match(original, predicted),
            "char_accuracy": round(char_accuracy(original, predicted), 6),
            "normalized_edit_distance": round(normalized_edit_distance(original, predicted), 6),
            "human_readability": item.get("human_readability"),
            "human_recoverability": item.get("human_recoverability"),
            "semantic_ambiguity": item.get("semantic_ambiguity"),
        })

    write_jsonl(output_path, results)
    return results


def evaluate_infilling_mlm_on_annotations(
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    model_name_or_path: str = "hfl/chinese-macbert-base",
    top_k: int = 5,
    min_confidence: float = 0.2,
    min_score_delta: float = 0.0,
    max_insertions: int = 2,
    score_max_positions: Optional[int] = 20,
    max_candidate_positions: int = 20,
    max_items: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Evaluate infilling MLM denoiser on the annotation file.

    Args:
        input_path: Path to annotation JSONL.
        output_path: Path for results JSONL.
        model_name_or_path: HuggingFace model name or local path.
        top_k: MLM top-k candidates.
        min_confidence: Score threshold for accepting an insertion.
        min_score_delta: Min sentence-level score improvement.
        max_insertions: Max number of characters to insert per sentence.
        score_max_positions: Max positions for pseudo-likelihood scoring.
        max_candidate_positions: Max insertion positions to try per round.
        max_items: If set, only process the first N items.

    Returns:
        List of result dicts.
    """
    from .mlm_denoiser import MaskedLMDenoiser

    denoiser = MaskedLMDenoiser(
        model_name_or_path=model_name_or_path,
        top_k=top_k,
        min_confidence=min_confidence,
    )

    items = load_jsonl(input_path)
    if max_items is not None:
        items = items[:max_items]

    results: List[Dict[str, Any]] = []
    for item in items:
        noisy = item["noisy"]

        infill_result = denoiser.infilling_denoise(
            noisy=noisy,
            max_insertions=max_insertions,
            min_confidence=min_confidence,
            min_score_delta=min_score_delta,
            score_max_positions=score_max_positions,
            max_candidate_positions=max_candidate_positions,
        )

        predicted = infill_result["predicted"]
        original = item["original"]

        results.append({
            "id": item["id"],
            "noise_type": item.get("noise_type", ""),
            "original": original,
            "noisy": noisy,
            "predicted": predicted,
            "denoiser": "mlm_infilling",
            "exact_match": exact_match(original, predicted),
            "char_accuracy": round(char_accuracy(original, predicted), 6),
            "normalized_edit_distance": round(normalized_edit_distance(original, predicted), 6),
            "num_insertions": infill_result["num_insertions"],
            "trace": infill_result["trace"],
            "human_readability": item.get("human_readability"),
            "human_recoverability": item.get("human_recoverability"),
            "semantic_ambiguity": item.get("semantic_ambiguity"),
        })

    write_jsonl(output_path, results)
    return results
def evaluate_iterative_mlm_on_annotations(
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    model_name_or_path: str = "hfl/chinese-macbert-base",
    top_k: int = 5,
    min_confidence: float = 0.2,
    max_rounds: int = 3,
    max_positions: int = 5,
    max_items: Optional[int] = None,
    strategy: str = "greedy",
    min_score_delta: float = 0.0,
    score_max_positions: Optional[int] = 20,
) -> List[Dict[str, Any]]:
    """Evaluate iterative MLM denoiser (greedy or conservative) on annotations.

    Args:
        input_path: Path to annotation JSONL.
        output_path: Path for results JSONL.
        model_name_or_path: HuggingFace model name or local path.
        top_k: MLM top-k candidates.
        min_confidence: Score threshold for accepting a change.
        max_rounds: Max iterative rounds per sentence.
        max_positions: Max suspicious positions per round.
        max_items: If set, only process the first N items.
        strategy: "greedy" or "conservative".
        min_score_delta: Min sentence-level score improvement (conservative).
        score_max_positions: Max positions for pseudo-likelihood scoring (conservative).

    Returns:
        List of result dicts.
    """
    from .mlm_denoiser import MaskedLMDenoiser

    denoiser = MaskedLMDenoiser(
        model_name_or_path=model_name_or_path,
        top_k=top_k,
        min_confidence=min_confidence,
    )

    denoiser_label = f"mlm_iterative_{strategy}"

    items = load_jsonl(input_path)
    if max_items is not None:
        items = items[:max_items]

    results: List[Dict[str, Any]] = []
    for item in items:
        noisy = item["noisy"]
        nt = item.get("noise_type")

        iter_result = denoiser.iterative_denoise(
            noisy=noisy,
            noise_type=nt,
            max_rounds=max_rounds,
            max_positions=max_positions,
            min_confidence=min_confidence,
            strategy=strategy,
            min_score_delta=min_score_delta,
            score_max_positions=score_max_positions,
        )

        predicted = iter_result["predicted"]
        original = item["original"]

        entry: Dict[str, Any] = {
            "id": item["id"],
            "noise_type": item.get("noise_type", ""),
            "original": original,
            "noisy": noisy,
            "predicted": predicted,
            "denoiser": denoiser_label,
            "strategy": strategy,
            "exact_match": exact_match(original, predicted),
            "char_accuracy": round(char_accuracy(original, predicted), 6),
            "normalized_edit_distance": round(normalized_edit_distance(original, predicted), 6),
            "num_rounds": iter_result["num_rounds"],
            "num_changes": iter_result["num_changes"],
            "trace": iter_result["trace"],
            "human_readability": item.get("human_readability"),
            "human_recoverability": item.get("human_recoverability"),
            "semantic_ambiguity": item.get("semantic_ambiguity"),
        }
        results.append(entry)

    write_jsonl(output_path, results)
    return results
def summarize_denoiser_results(
    input_path: Union[str, Path],
    output_csv_path: Union[str, Path],
) -> List[Dict[str, Any]]:
    """Summarize denoiser results by noise_type.

    Args:
        input_path: Path to baseline results JSONL.
        output_csv_path: Path for summary CSV.

    Returns:
        List of summary rows.
    """
    results = load_jsonl(input_path)
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in results:
        groups[r.get("noise_type", "unknown")].append(r)

    summary: List[Dict[str, Any]] = []
    for nt in sorted(groups.keys()):
        group = groups[nt]
        n = len(group)
        em_rate = sum(1 for r in group if r["exact_match"]) / n
        avg_ca = sum(r["char_accuracy"] for r in group) / n
        avg_ned = sum(r["normalized_edit_distance"] for r in group) / n

        # Human scores (may be None).
        hr_vals = [r["human_readability"] for r in group if r.get("human_readability") is not None]
        hrec_vals = [r["human_recoverability"] for r in group if r.get("human_recoverability") is not None]
        amb_vals = [r["semantic_ambiguity"] for r in group if r.get("semantic_ambiguity") is not None]

        summary.append({
            "noise_type": nt,
            "num_items": n,
            "exact_match_rate": round(em_rate, 4),
            "avg_char_accuracy": round(avg_ca, 4),
            "avg_normalized_edit_distance": round(avg_ned, 4),
            "avg_human_readability": round(sum(hr_vals) / len(hr_vals), 2) if hr_vals else "",
            "avg_human_recoverability": round(sum(hrec_vals) / len(hrec_vals), 2) if hrec_vals else "",
            "avg_semantic_ambiguity": round(sum(amb_vals) / len(amb_vals), 2) if amb_vals else "",
        })

    # Write CSV.
    output_csv_path = Path(output_csv_path)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "noise_type", "num_items", "exact_match_rate",
        "avg_char_accuracy", "avg_normalized_edit_distance",
        "avg_human_readability", "avg_human_recoverability",
        "avg_semantic_ambiguity",
    ]
    with open(output_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)

    return summary


def evaluate_mlm_denoiser_on_annotations(
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    denoiser_name: str,
    model_name_or_path: str = "hfl/chinese-macbert-base",
    top_k: int = 5,
    min_confidence: float = 0.0,
    max_items: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Evaluate an MLM-based denoiser on the annotation file.

    Args:
        input_path: Path to annotation JSONL.
        output_path: Path for results JSONL.
        denoiser_name: 'mlm_oracle_mask' or 'mlm_heuristic_mask'.
        model_name_or_path: HuggingFace model name or local path.
        top_k: Number of MLM candidates to consider.
        min_confidence: Minimum score threshold for replacement.
        max_items: If set, only process the first N items.

    Returns:
        List of result dicts.
    """
    from .mlm_denoiser import MaskedLMDenoiser

    denoiser = MaskedLMDenoiser(
        model_name_or_path=model_name_or_path,
        top_k=top_k,
        min_confidence=min_confidence,
    )

    items = load_jsonl(input_path)
    if max_items is not None:
        items = items[:max_items]

    results: List[Dict[str, Any]] = []
    for item in items:
        noisy = item["noisy"]

        if denoiser_name == "mlm_oracle_mask":
            cp = item.get("changed_positions", [])
            predicted = denoiser.oracle_mask_denoise(noisy, cp)
        elif denoiser_name == "mlm_heuristic_mask":
            nt = item.get("noise_type")
            predicted = denoiser.heuristic_mask_denoise(noisy, noise_type=nt)
        else:
            raise ValueError(f"Unknown MLM denoiser: {denoiser_name!r}")

        original = item["original"]
        results.append({
            "id": item["id"],
            "noise_type": item.get("noise_type", ""),
            "original": original,
            "noisy": noisy,
            "predicted": predicted,
            "denoiser": denoiser_name,
            "exact_match": exact_match(original, predicted),
            "char_accuracy": round(char_accuracy(original, predicted), 6),
            "normalized_edit_distance": round(normalized_edit_distance(original, predicted), 6),
            "human_readability": item.get("human_readability"),
            "human_recoverability": item.get("human_recoverability"),
            "semantic_ambiguity": item.get("semantic_ambiguity"),
        })

    write_jsonl(output_path, results)
    return results


def evaluate_unified_edit_mlm_on_annotations(
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    model_name_or_path: str = "hfl/chinese-macbert-base",
    top_k: int = 5,
    min_confidence: float = 0.2,
    min_score_delta: float = 0.0,
    max_rounds: int = 3,
    replace_max_positions: int = 5,
    insert_max_positions: int = 20,
    score_max_positions: Optional[int] = 20,
    max_items: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Evaluate unified edit MLM denoiser on the annotation file."""
    from .mlm_denoiser import MaskedLMDenoiser

    denoiser = MaskedLMDenoiser(
        model_name_or_path=model_name_or_path,
        top_k=top_k,
        min_confidence=min_confidence,
    )

    items = load_jsonl(input_path)
    if max_items is not None:
        items = items[:max_items]

    results: List[Dict[str, Any]] = []
    for item in items:
        noisy = item["noisy"]
        nt = item.get("noise_type")

        unified_result = denoiser.unified_edit_denoise(
            noisy=noisy,
            noise_type=nt,
            max_rounds=max_rounds,
            min_confidence=min_confidence,
            min_score_delta=min_score_delta,
            replace_max_positions=replace_max_positions,
            insert_max_positions=insert_max_positions,
            score_max_positions=score_max_positions,
        )

        predicted = unified_result["predicted"]
        original = item["original"]

        results.append({
            "id": item["id"],
            "noise_type": item.get("noise_type", ""),
            "original": original,
            "noisy": noisy,
            "predicted": predicted,
            "denoiser": "mlm_unified_edit",
            "exact_match": exact_match(original, predicted),
            "char_accuracy": round(char_accuracy(original, predicted), 6),
            "normalized_edit_distance": round(normalized_edit_distance(original, predicted), 6),
            "num_rounds": unified_result["num_rounds"],
            "num_edits": unified_result["num_edits"],
            "num_replaces": unified_result["num_replaces"],
            "num_inserts": unified_result["num_inserts"],
            "num_replace_candidates_considered": unified_result.get("num_replace_candidates_considered", 0),
            "num_insert_candidates_considered": unified_result.get("num_insert_candidates_considered", 0),
            "num_scoring_calls_estimate": unified_result.get("num_scoring_calls_estimate", 0),
            "trace": unified_result["trace"],
            "human_readability": item.get("human_readability"),
            "human_recoverability": item.get("human_recoverability"),
            "semantic_ambiguity": item.get("semantic_ambiguity"),
        })

    write_jsonl(output_path, results)
    return results


def evaluate_policy_gated_mlm_on_annotations(
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    model_name_or_path: str = "hfl/chinese-macbert-base",
    top_k: int = 5,
    max_items: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Evaluate policy-gated denoiser on the annotation file.

    Routes each sample to the best policy based on noise_type:
    - homophone/visual/mixed -> mlm_conservative (iterative with sentence-level accept)
    - deletion -> mlm_unified_limited (replace + insert competition)
    - random_char -> copy (no correction)
    """
    from .policy import choose_policy, policy_config
    from .mlm_denoiser import MaskedLMDenoiser

    denoiser = MaskedLMDenoiser(
        model_name_or_path=model_name_or_path,
        top_k=top_k,
        min_confidence=0.2,
    )

    items = load_jsonl(input_path)
    if max_items is not None:
        items = items[:max_items]

    results: List[Dict[str, Any]] = []
    for item in items:
        noisy = item["noisy"]
        nt = item.get("noise_type")
        policy = choose_policy(nt)
        cfg = policy_config(policy)

        if policy == "copy":
            predicted = noisy
            num_edits = 0
            num_replaces = 0
            num_inserts = 0
            trace: List[Dict[str, Any]] = []
        elif policy == "mlm_conservative":
            iter_result = denoiser.iterative_denoise(
                noisy=noisy, noise_type=nt,
                max_rounds=cfg.get("max_rounds", 3),
                max_positions=cfg.get("max_positions", 5),
                min_confidence=cfg.get("min_confidence", 0.2),
                strategy=cfg.get("strategy", "conservative"),
                min_score_delta=cfg.get("min_score_delta", 0.0),
                score_max_positions=cfg.get("score_max_positions", 20),
            )
            predicted = iter_result["predicted"]
            num_edits = iter_result["num_changes"]
            num_replaces = iter_result["num_changes"]
            num_inserts = 0
            trace = iter_result["trace"]
        elif policy == "mlm_unified_limited":
            uni_result = denoiser.unified_edit_denoise(
                noisy=noisy, noise_type=nt,
                max_rounds=cfg.get("max_rounds", 2),
                min_confidence=cfg.get("min_confidence", 0.2),
                min_score_delta=cfg.get("min_score_delta", 0.0),
                replace_max_positions=cfg.get("replace_max_positions", 5),
                insert_max_positions=cfg.get("insert_max_positions", 5),
                score_max_positions=cfg.get("score_max_positions", 8),
            )
            predicted = uni_result["predicted"]
            num_edits = uni_result["num_edits"]
            num_replaces = uni_result["num_replaces"]
            num_inserts = uni_result["num_inserts"]
            trace = uni_result["trace"]
        else:
            predicted = noisy
            num_edits = 0
            num_replaces = 0
            num_inserts = 0
            trace = []

        original = item["original"]
        results.append({
            "id": item["id"],
            "noise_type": item.get("noise_type", ""),
            "selected_policy": policy,
            "original": original,
            "noisy": noisy,
            "predicted": predicted,
            "denoiser": "mlm_policy_gated",
            "exact_match": exact_match(original, predicted),
            "char_accuracy": round(char_accuracy(original, predicted), 6),
            "normalized_edit_distance": round(normalized_edit_distance(original, predicted), 6),
            "num_edits": num_edits,
            "num_replaces": num_replaces,
            "num_inserts": num_inserts,
            "trace": trace,
            "human_readability": item.get("human_readability"),
            "human_recoverability": item.get("human_recoverability"),
            "semantic_ambiguity": item.get("semantic_ambiguity"),
        })

    write_jsonl(output_path, results)
    return results
