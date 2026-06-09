"""Baseline denoisers for Chinese text correction.

Three baselines (no training required):
- copy_denoise: identity (returns noisy as-is)
- rule_based_denoise: reverse confusion-map lookup
- oracle_map_denoise: uses ground-truth changed_positions to restore
"""

from typing import Any, Dict, List, Optional

from .noise import HOMOPHONE_MAP, VISUAL_MAP, resolve_noise_type


def get_reverse_map(mapping: Dict[str, str]) -> Dict[str, str]:
    """Build a reverse lookup: value -> first key that maps to it.

    If multiple keys map to the same value, the first one encountered
    (in insertion order) wins.
    """
    reverse: Dict[str, str] = {}
    for k, v in mapping.items():
        if v not in reverse:
            reverse[v] = k
    return reverse


# Pre-computed reverse maps.
_REVERSE_HOMOPHONE = get_reverse_map(HOMOPHONE_MAP)
_REVERSE_VISUAL = get_reverse_map(VISUAL_MAP)
_REVERSE_COMBINED: Dict[str, str] = {}
_REVERSE_COMBINED.update(_REVERSE_HOMOPHONE)
_REVERSE_COMBINED.update(_REVERSE_VISUAL)


def copy_denoise(noisy: str) -> str:
    """Identity baseline: return noisy unchanged."""
    return noisy


def rule_based_denoise(noisy: str, noise_type: Optional[str] = None) -> str:
    """Rule-based baseline: reverse confusion-map lookup.

    For homophone_like noise, uses the reverse of HOMOPHONE_MAP.
    For visual_like noise, uses the reverse of VISUAL_MAP.
    For mixed, uses both reverse maps combined.
    For random_char / deletion / unknown, returns noisy unchanged.

    This baseline is intentionally crude and may over-correct.
    """
    if noise_type is None:
        return noisy

    canonical = resolve_noise_type(noise_type)

    if canonical == "homophone":
        rmap = _REVERSE_HOMOPHONE
    elif canonical == "visual":
        rmap = _REVERSE_VISUAL
    elif canonical == "mixed":
        rmap = _REVERSE_COMBINED
    else:
        # random_char, deletion, shuffle: no rule-based correction.
        return noisy

    return "".join(rmap.get(ch, ch) for ch in noisy)


def oracle_map_denoise(noisy: str, changed_positions: List[Dict[str, Any]]) -> str:
    """Oracle baseline: restore original chars at known positions.

    Uses changed_positions (from apply_noise_with_metadata) to undo
    replace-type changes. Only handles operation == "replace" with
    length-aligned positions.

    For deletion / shuffle / empty changed_positions, returns noisy unchanged.
    """
    if not changed_positions:
        return noisy

    chars = list(noisy)
    for cp in changed_positions:
        if cp.get("operation") != "replace":
            continue
        idx = cp.get("index")
        orig = cp.get("original_char")
        if idx is not None and orig is not None and 0 <= idx < len(chars):
            chars[idx] = orig

    return "".join(chars)


# Registry for CLI lookup.
_DENOISERS = {
    "copy": copy_denoise,
    "rule_based": rule_based_denoise,
    "oracle_map": oracle_map_denoise,
}

DENOISER_NAMES = list(_DENOISERS.keys())
