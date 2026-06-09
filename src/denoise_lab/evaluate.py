"""Extended evaluation metrics for text denoising.

Phase 1 metrics: char_accuracy, edit_distance, normalized_edit_distance
Phase 2 metrics: exact_match, char_precision_recall_f1,
                 changed_positions, corruption_rate
"""

from collections import Counter
from typing import Any, Dict, List, Union

from .noise import _is_punct


# ── phase 1 metrics (unchanged) ─────────────────────────────────────

def char_accuracy(original: str, predicted: str) -> float:
    """Character-level accuracy: fraction of positions that match.

    Compares up to the length of the shorter string.
    Returns 0.0 for empty strings.
    """
    if not original:
        return 0.0
    n = min(len(original), len(predicted))
    if n == 0:
        return 0.0
    matches = sum(1 for a, b in zip(original[:n], predicted[:n]) if a == b)
    return matches / len(original)


def edit_distance(a: str, b: str) -> int:
    """Levenshtein edit distance between two strings (insert/delete/replace)."""
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            temp = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = temp
    return dp[n]


def normalized_edit_distance(a: str, b: str) -> float:
    """Edit distance normalized by the length of the longer string.

    Returns 0.0 if both strings are empty.
    """
    max_len = max(len(a), len(b))
    if max_len == 0:
        return 0.0
    return edit_distance(a, b) / max_len


# ── phase 2 metrics ─────────────────────────────────────────────────

def exact_match(original: str, predicted: str) -> bool:
    """Return True if *predicted* is identical to *original*."""
    return original == predicted


def char_precision_recall_f1(original: str, predicted: str) -> Dict[str, float]:
    """Character-level precision, recall, F1 using multiset overlap.

    Uses ``collections.Counter`` to count character frequencies.
    Spaces are excluded from the count.
    """
    orig_chars = original.replace(" ", "")
    pred_chars = predicted.replace(" ", "")

    if not orig_chars and not pred_chars:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not pred_chars:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    if not orig_chars:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    c_orig = Counter(orig_chars)
    c_pred = Counter(pred_chars)
    overlap = sum((c_orig & c_pred).values())

    precision = overlap / len(pred_chars)
    recall = overlap / len(orig_chars)
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return {"precision": precision, "recall": recall, "f1": f1}


def changed_positions(original: str, corrupted: str) -> Union[List[Dict[str, Any]], Dict[str, Any]]:
    """Return positions where characters differ.

    For equal-length strings, returns a list of dicts:
        ``{"index": int, "original_char": str, "corrupted_char": str}``

    For unequal-length strings, returns:
        ``{"length_aligned": False, "original_length": ..., "corrupted_length": ...}``
    """
    if len(original) != len(corrupted):
        return {
            "length_aligned": False,
            "original_length": len(original),
            "corrupted_length": len(corrupted),
        }

    changes: List[Dict[str, Any]] = []
    for i, (a, b) in enumerate(zip(original, corrupted)):
        if a != b:
            changes.append({
                "index": i,
                "original_char": a,
                "corrupted_char": b,
            })
    return changes


def corruption_rate(original: str, corrupted: str) -> float:
    """Estimate the fraction of characters that were corrupted.

    For equal-length strings: ``changed_count / len(non_punct_chars)``.
    For unequal-length strings: falls back to ``normalized_edit_distance``.
    """
    if len(original) == len(corrupted):
        non_punct_count = sum(1 for ch in original if not _is_punct(ch))
        if non_punct_count == 0:
            return 0.0
        changed = sum(1 for a, b in zip(original, corrupted) if a != b)
        return changed / non_punct_count
    return normalized_edit_distance(original, corrupted)
