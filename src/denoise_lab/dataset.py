"""Dataset utilities: JSONL I/O and noisy dataset construction."""

import hashlib
import json
from pathlib import Path
from typing import Any, List, Optional, Union

from .noise import apply_noise, NOISE_TYPES


def load_jsonl(path: Union[str, Path]) -> List[dict[str, Any]]:
    """Load a JSONL file and return a list of dicts."""
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Union[str, Path], rows: List[dict[str, Any]]) -> None:
    """Write a list of dicts to a JSONL file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_noisy_dataset(
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    noise_types: Union[List[str], str] = "mixed",
    rates: Union[List[float], float] = 0.15,
    seed: int = 42,
) -> List[dict[str, Any]]:
    """Build a noisy dataset from seed sentences.

    Args:
        input_path: Path to seed JSONL file.
        output_path: Path to write the noisy dataset JSONL.
        noise_types: A single noise type string or a list of types.
        rates: A single rate or a list of rates (matched to noise_types).
        seed: Base random seed for reproducibility.

    Returns:
        The list of output rows (also written to *output_path*).
    """
    seeds = load_jsonl(input_path)

    if isinstance(noise_types, str):
        noise_types = [noise_types]
    if isinstance(rates, (int, float)):
        rates = [rates] * len(noise_types)
    if len(rates) != len(noise_types):
        raise ValueError("rates list must match noise_types list length")

    output: list[dict[str, Any]] = []
    for i, entry in enumerate(seeds):
        text = entry["text"]
        for nt, rate in zip(noise_types, rates):
            row_seed = seed + i * 1000 + int(hashlib.md5(nt.encode()).hexdigest()[:4], 16) % 10000
            noisy = apply_noise(text, noise_type=nt, rate=rate, seed=row_seed)
            output.append({
                "id": entry["id"],
                "original": text,
                "noisy": noisy,
                "noise_type": nt,
                "noise_rate": rate,
                "domain": entry.get("domain", ""),
                "grade_band": entry.get("grade_band", ""),
            })

    write_jsonl(output_path, output)
    return output
