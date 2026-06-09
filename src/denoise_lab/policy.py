"""Policy gate: route each sample to the best denoising strategy based on noise type."""

from .noise import resolve_noise_type


_POLICY_MAP = {
    "homophone": "mlm_conservative",
    "visual": "mlm_conservative",
    "mixed": "mlm_conservative",
    "deletion": "mlm_unified_limited",
    "random_char": "copy",
    "shuffle": "copy",
}

_POLICY_CONFIGS = {
    "mlm_conservative": {
        "strategy": "conservative",
        "min_confidence": 0.2,
        "min_score_delta": 0.0,
        "max_rounds": 3,
        "max_positions": 5,
        "score_max_positions": 20,
    },
    "mlm_unified_limited": {
        "min_confidence": 0.2,
        "min_score_delta": 0.0,
        "max_rounds": 2,
        "replace_max_positions": 5,
        "insert_max_positions": 5,
        "score_max_positions": 8,
    },
    "copy": {},
}


def choose_policy(noise_type: str | None) -> str:
    """Choose the denoising policy for a given noise type.

    Returns one of: 'mlm_conservative', 'mlm_unified_limited', 'copy'.
    """
    if noise_type is None:
        return "copy"
    try:
        canonical = resolve_noise_type(noise_type)
    except ValueError:
        return "copy"
    return _POLICY_MAP.get(canonical, "copy")


def policy_config(policy_name: str) -> dict:
    """Return the default configuration for a policy."""
    if policy_name not in _POLICY_CONFIGS:
        raise ValueError(f"Unknown policy: {policy_name!r}. Choose from {list(_POLICY_CONFIGS.keys())}")
    return dict(_POLICY_CONFIGS[policy_name])
