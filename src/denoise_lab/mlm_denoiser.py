"""Masked Language Model denoiser for Chinese text correction.

Uses a pre-trained MLM (e.g. chinese-macbert-base) to predict the correct
character at a masked position, leveraging surrounding context.

This is an optional module: transformers and torch are required at runtime
but not imported at module level.
"""

import re
from typing import Any, Dict, List, Optional

_CJK_RE = re.compile(r"[一-鿿]")


def filter_chinese_char_candidates(raw_predictions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Filter raw MLM predictions to keep only single CJK characters.

    Args:
        raw_predictions: List of {"token": str, "score": float} dicts.

    Returns:
        Filtered list containing only single CJK character tokens.
    """
    result = []
    for pred in raw_predictions:
        token = pred["token"].strip()
        if len(token) == 1 and _CJK_RE.match(token):
            result.append({"token": token, "score": pred["score"]})
    return result


def is_single_chinese_char(token: str) -> bool:
    """Return True if token is a single CJK character."""
    token = token.strip()
    return len(token) == 1 and bool(_CJK_RE.match(token))


def mask_char_at(text: str, index: int, mask_token: str = "[MASK]") -> str:
    """Replace the character at *index* with mask_token."""
    return text[:index] + mask_token + text[index + 1:]


def replace_char_at(text: str, index: int, char: str) -> str:
    """Replace the character at *index* with *char*."""
    return text[:index] + char + text[index + 1:]


def get_suspicious_positions(
    noisy: str,
    noise_type: Optional[str] = None,
    max_positions: int = 5,
) -> List[int]:
    """Identify character positions that are suspicious for the given noise type.

    For homophone_like: positions whose chars appear in HOMOPHONE_MAP values.
    For visual_like: positions whose chars appear in VISUAL_MAP values.
    For mixed: union of both.
    For random_char / deletion / unknown: returns empty list.

    Returns indices in left-to-right order, capped at max_positions.
    """
    from .noise import HOMOPHONE_MAP, VISUAL_MAP, resolve_noise_type

    if noise_type is None:
        return []

    canonical = resolve_noise_type(noise_type)

    if canonical == "homophone":
        suspicious_set = set(HOMOPHONE_MAP.values())
    elif canonical == "visual":
        suspicious_set = set(VISUAL_MAP.values())
    elif canonical == "mixed":
        suspicious_set = set(HOMOPHONE_MAP.values()) | set(VISUAL_MAP.values())
    else:
        return []

    positions: List[int] = []
    for i, ch in enumerate(noisy):
        if ch in suspicious_set:
            positions.append(i)
            if len(positions) >= max_positions:
                break
    return positions


# ── infilling helpers ───────────────────────────────────────────────

_PUNCT_RE = re.compile(r"[　-〿＀-￯，。！？、；：""''（）《》【】…·～「」『』〈〉〔〕\-.,!?;:()\[\]{}\"]")


def is_punct(char: str) -> bool:
    """Return True if char is a CJK or ASCII punctuation mark."""
    return bool(_PUNCT_RE.match(char))


def insert_mask_at(text: str, position: int, mask_token: str = "[MASK]") -> str:
    """Insert mask_token at the given position (between text[position-1] and text[position])."""
    return text[:position] + mask_token + text[position:]


def insert_char_at(text: str, position: int, char: str) -> str:
    """Insert a single character at the given position."""
    return text[:position] + char + text[position:]


def candidate_insertion_positions(text: str) -> List[int]:
    """Return candidate positions for character insertion.

    Position i means "insert between text[i-1] and text[i]".
    Skips insertion between two punctuation marks.
    Prioritizes between-CJK positions over edges and punct-adjacent.
    Returns positions in priority order (best first).
    """
    if not text:
        return [0]

    high_priority: List[int] = []
    low_priority: List[int] = []

    for i in range(len(text) + 1):
        # Skip between two punctuation marks.
        if i > 0 and i < len(text) and is_punct(text[i - 1]) and is_punct(text[i]):
            continue

        # Classify priority.
        left_is_punct = i > 0 and is_punct(text[i - 1])
        right_is_punct = i < len(text) and is_punct(text[i])
        is_edge = (i == 0 or i == len(text))

        if is_edge or left_is_punct or right_is_punct:
            low_priority.append(i)
        else:
            high_priority.append(i)

    return high_priority + low_priority


def rank_insertion_positions(
    text: str,
    max_positions: int = 5,
    prefer_middle: bool = True,
) -> List[int]:
    """Lightweight pruning: return the best insertion positions, preferring middle.

    Filters candidate_insertion_positions to keep only high-quality positions:
    - CJK-between-CJK positions (no punct adjacent)
    - Prefer middle of sentence if prefer_middle=True
    - Cap at max_positions
    """
    if not text:
        return [0]

    mid = len(text) / 2.0
    scored: List[tuple] = []

    for i in range(len(text) + 1):
        # Skip between two punct marks.
        if 0 < i < len(text) and is_punct(text[i - 1]) and is_punct(text[i]):
            continue

        left_cjk = i > 0 and not is_punct(text[i - 1]) and len(text[i - 1].strip()) > 0
        right_cjk = i < len(text) and not is_punct(text[i]) and len(text[i].strip()) > 0

        # Only keep CJK-between-CJK as primary candidates.
        if not (left_cjk or right_cjk):
            continue

        # Penalize edges and punct-adjacent.
        is_edge = (i == 0 or i == len(text))
        left_punct = i > 0 and is_punct(text[i - 1])
        right_punct = i < len(text) and is_punct(text[i])

        penalty = 0
        if is_edge:
            penalty += 2
        if left_punct or right_punct:
            penalty += 1

        # Prefer middle.
        middle_bonus = 0
        if prefer_middle:
            middle_bonus = -abs(i - mid) / max(len(text), 1)

        score = (1 if left_cjk and right_cjk else 0) + middle_bonus - penalty
        scored.append((score, i))

    scored.sort(key=lambda x: (-x[0], x[1]))
    return [pos for _, pos in scored[:max_positions]]


class MaskedLMDenoiser:
    """Context-aware denoiser using a masked language model.

    Lazy-loads transformers/torch on first use. If dependencies are missing,
    raises RuntimeError with installation instructions.
    """

    def __init__(
        self,
        model_name_or_path: str = "hfl/chinese-macbert-base",
        top_k: int = 5,
        min_confidence: float = 0.0,
        device: Optional[str] = None,
    ):
        self.model_name_or_path = model_name_or_path
        self.top_k = top_k
        self.min_confidence = min_confidence
        self.device = device
        self._pipeline = None  # lazy-loaded

    def _load_pipeline(self) -> Any:
        """Lazy-load the transformers fill-mask pipeline."""
        if self._pipeline is not None:
            return self._pipeline

        try:
            from transformers import pipeline as hf_pipeline
        except ImportError:
            raise RuntimeError(
                "MaskedLMDenoiser requires optional dependencies. "
                "Install them with: pip install transformers torch"
            )

        try:
            self._pipeline = hf_pipeline(
                "fill-mask",
                model=self.model_name_or_path,
                tokenizer=self.model_name_or_path,
                device=self.device,
                top_k=self.top_k,
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to load model '{self.model_name_or_path}': {e}\n"
                "Make sure the model path is correct and accessible. "
                "For offline use, download the model locally and pass the local path."
            )

        return self._pipeline

    def predict_masked_char(self, masked_text: str) -> List[Dict[str, Any]]:
        """Predict the masked character(s) in the given text.

        The text should contain exactly one [MASK] token.

        Returns:
            List of {"token": str, "score": float} dicts for single CJK
            character candidates, sorted by score descending.
        """
        pipe = self._load_pipeline()
        try:
            raw_results = pipe(masked_text)
        except Exception:
            return []

        # pipeline returns list of dicts or list of list of dicts.
        if raw_results and isinstance(raw_results[0], list):
            raw_results = raw_results[0]

        predictions = [
            {"token": r["token_str"], "score": r["score"]}
            for r in raw_results
        ]
        return filter_chinese_char_candidates(predictions)

    def oracle_mask_denoise(self, noisy: str, changed_positions: List[Dict[str, Any]]) -> str:
        """Oracle MLM denoiser: mask each known error position and predict.

        Only processes positions with operation == "replace".
        If top candidate confidence >= min_confidence, replaces the character.
        Otherwise keeps the noisy character.

        Args:
            noisy: The corrupted text.
            changed_positions: List of position dicts from apply_noise_with_metadata.

        Returns:
            The corrected text.
        """
        chars = list(noisy)

        for cp in changed_positions:
            if cp.get("operation") != "replace":
                continue
            idx = cp.get("index")
            if idx is None or idx < 0 or idx >= len(chars):
                continue

            # Create masked version.
            masked_chars = list(chars)
            masked_chars[idx] = "[MASK]"
            masked_text = "".join(masked_chars)

            candidates = self.predict_masked_char(masked_text)
            if candidates and candidates[0]["score"] >= self.min_confidence:
                chars[idx] = candidates[0]["token"]

        return "".join(chars)

    def heuristic_mask_denoise(
        self,
        noisy: str,
        noise_type: Optional[str] = None,
        max_masks_per_sentence: int = 3,
    ) -> str:
        """Heuristic MLM denoiser: identify suspicious characters and predict.

        For homophone_like noise, suspicious chars are values in HOMOPHONE_MAP.
        For visual_like noise, suspicious chars are values in VISUAL_MAP.
        For mixed, both.

        For random_char / deletion / unknown, returns noisy unchanged.
        """
        from .noise import HOMOPHONE_MAP, VISUAL_MAP, resolve_noise_type

        if noise_type is None:
            return noisy

        canonical = resolve_noise_type(noise_type)

        if canonical == "homophone":
            suspicious_set = set(HOMOPHONE_MAP.values())
        elif canonical == "visual":
            suspicious_set = set(VISUAL_MAP.values())
        elif canonical == "mixed":
            suspicious_set = set(HOMOPHONE_MAP.values()) | set(VISUAL_MAP.values())
        else:
            return noisy

        chars = list(noisy)
        masked_count = 0

        for i, ch in enumerate(chars):
            if masked_count >= max_masks_per_sentence:
                break
            if ch not in suspicious_set:
                continue

            # Create masked version.
            masked_chars = list(chars)
            masked_chars[i] = "[MASK]"
            masked_text = "".join(masked_chars)

            candidates = self.predict_masked_char(masked_text)
            if candidates and candidates[0]["score"] >= self.min_confidence:
                best = candidates[0]["token"]
                if best != ch:
                    chars[i] = best
                    masked_count += 1

        return "".join(chars)

    def masked_pseudo_likelihood_score(
        self, text: str, max_positions: Optional[int] = None,
    ) -> float:
        """Compute masked pseudo-likelihood score for a sentence.

        For each CJK character position, masks it, predicts, and records
        the probability assigned to the original character. Returns the
        average log-probability.

        Args:
            text: The sentence to score.
            max_positions: If set, only score the first N CJK positions.

        Returns:
            Average log-probability (higher = more natural).
        """
        import math

        epsilon = 1e-8
        cjk_positions = get_suspicious_positions(text, None, max_positions=9999)
        # get_suspicious_positions returns [] for None noise_type, so use
        # the pure CJK position finder instead.
        cjk_positions = [
            i for i, ch in enumerate(text)
            if is_single_chinese_char(ch)
        ]
        if max_positions is not None:
            cjk_positions = cjk_positions[:max_positions]

        if not cjk_positions:
            return -30.0  # very low score for empty/non-CJK text

        log_scores: List[float] = []
        for pos in cjk_positions:
            masked_text = mask_char_at(text, pos)
            candidates = self.predict_masked_char(masked_text)
            orig_char = text[pos]

            # Find the score for the original character.
            char_score = epsilon
            for c in candidates:
                if c["token"] == orig_char:
                    char_score = c["score"]
                    break

            log_scores.append(math.log(char_score + epsilon))

        return sum(log_scores) / len(log_scores)

    def score_delta(
        self, before: str, after: str, max_positions: Optional[int] = None,
    ) -> float:
        """Compute the change in pseudo-likelihood score from before to after.

        Positive delta means 'after' is more natural according to the MLM.
        """
        return (
            self.masked_pseudo_likelihood_score(after, max_positions)
            - self.masked_pseudo_likelihood_score(before, max_positions)
        )

    def iterative_denoise(
        self,
        noisy: str,
        noise_type: Optional[str] = None,
        max_rounds: int = 3,
        max_positions: int = 5,
        min_confidence: Optional[float] = None,
        strategy: str = "greedy",
        min_score_delta: float = 0.0,
        score_max_positions: Optional[int] = 20,
    ) -> Dict[str, Any]:
        """Iterative denoising with greedy or conservative strategy.

        Strategies:
        - "greedy": accept any candidate with score >= min_confidence.
        - "conservative": additionally require that the sentence-level
          pseudo-likelihood score improves by >= min_score_delta.

        Each round accepts at most one change.

        Args:
            noisy: The corrupted text.
            noise_type: Noise type for suspicious position detection.
            max_rounds: Maximum number of rounds.
            max_positions: Max suspicious positions per round.
            min_confidence: Score threshold (uses self.min_confidence if None).
            strategy: "greedy" or "conservative".
            min_score_delta: Min sentence-level score improvement (conservative only).
            score_max_positions: Max positions for pseudo-likelihood scoring.

        Returns:
            Dict with original_noisy, predicted, num_rounds, num_changes, trace.
        """
        if strategy not in ("greedy", "conservative"):
            raise ValueError(
                f"Unknown strategy: {strategy!r}. Choose 'greedy' or 'conservative'."
            )

        threshold = min_confidence if min_confidence is not None else self.min_confidence
        current = noisy
        trace: List[Dict[str, Any]] = []
        total_rounds = 0

        for round_num in range(1, max_rounds + 1):
            positions = get_suspicious_positions(current, noise_type, max_positions)
            if not positions:
                break

            total_rounds = round_num
            changed_this_round = False

            for pos in positions:
                if pos < 0 or pos >= len(current):
                    continue

                before_char = current[pos]
                masked_text = mask_char_at(current, pos)
                candidates = self.predict_masked_char(masked_text)

                if not candidates:
                    trace.append({
                        "round": round_num, "index": pos,
                        "before_char": before_char, "after_char": before_char,
                        "score": 0.0, "accepted": False, "reason": "no_candidates",
                    })
                    continue

                best = candidates[0]
                if best["token"] == before_char:
                    trace.append({
                        "round": round_num, "index": pos,
                        "before_char": before_char, "after_char": before_char,
                        "score": best["score"], "accepted": False, "reason": "candidate_same",
                    })
                    continue

                if best["score"] < threshold:
                    trace.append({
                        "round": round_num, "index": pos,
                        "before_char": before_char, "after_char": best["token"],
                        "score": best["score"], "accepted": False, "reason": "score<threshold",
                    })
                    continue

                # Greedy: accept immediately.
                if strategy == "greedy":
                    current = replace_char_at(current, pos, best["token"])
                    trace.append({
                        "round": round_num, "index": pos,
                        "before_char": before_char, "after_char": best["token"],
                        "score": best["score"], "accepted": True, "reason": "score>=threshold",
                    })
                    changed_this_round = True
                    break

                # Conservative: check sentence-level score improvement.
                candidate_text = replace_char_at(current, pos, best["token"])
                before_score = self.masked_pseudo_likelihood_score(current, score_max_positions)
                after_score = self.masked_pseudo_likelihood_score(candidate_text, score_max_positions)
                delta = after_score - before_score

                if delta >= min_score_delta:
                    current = candidate_text
                    trace.append({
                        "round": round_num, "index": pos,
                        "before_char": before_char, "after_char": best["token"],
                        "score": best["score"], "accepted": True,
                        "reason": "score>=threshold & score_delta>=min_score_delta",
                        "before_score": round(before_score, 6),
                        "after_score": round(after_score, 6),
                        "score_delta": round(delta, 6),
                        "min_score_delta": min_score_delta,
                    })
                    changed_this_round = True
                    break
                else:
                    trace.append({
                        "round": round_num, "index": pos,
                        "before_char": before_char, "after_char": best["token"],
                        "score": best["score"], "accepted": False,
                        "reason": "score_delta<threshold",
                        "before_score": round(before_score, 6),
                        "after_score": round(after_score, 6),
                        "score_delta": round(delta, 6),
                        "min_score_delta": min_score_delta,
                    })

            if not changed_this_round:
                break

        num_changes = sum(1 for t in trace if t["accepted"])
        return {
            "original_noisy": noisy,
            "predicted": current,
            "num_rounds": total_rounds,
            "num_changes": num_changes,
            "trace": trace,
        }

    def infilling_denoise(
        self,
        noisy: str,
        max_insertions: int = 2,
        min_confidence: Optional[float] = None,
        min_score_delta: float = 0.0,
        score_max_positions: Optional[int] = 20,
        max_candidate_positions: int = 20,
    ) -> Dict[str, Any]:
        """Deletion infilling: insert missing characters using MLM predictions.

        Each round tries candidate insertion positions, predicts what character
        should be inserted, and accepts if score and sentence-level delta are
        sufficient. At most one insertion per round.

        Args:
            noisy: The corrupted text (with deletions).
            max_insertions: Max number of characters to insert.
            min_confidence: MLM score threshold.
            min_score_delta: Min sentence-level score improvement.
            score_max_positions: Max positions for pseudo-likelihood scoring.
            max_candidate_positions: Max insertion positions to try per round.

        Returns:
            Dict with original_noisy, predicted, num_insertions, trace.
        """
        threshold = min_confidence if min_confidence is not None else self.min_confidence
        current = noisy
        trace: List[Dict[str, Any]] = []
        total_insertions = 0

        for round_num in range(1, max_insertions + 1):
            positions = candidate_insertion_positions(current)[:max_candidate_positions]
            if not positions:
                break

            accepted_this_round = False

            for pos in positions:
                masked_text = insert_mask_at(current, pos)
                candidates = self.predict_masked_char(masked_text)

                if not candidates:
                    continue

                best = candidates[0]
                if best["score"] < threshold:
                    continue

                candidate_text = insert_char_at(current, pos, best["token"])
                before_score = self.masked_pseudo_likelihood_score(current, score_max_positions)
                after_score = self.masked_pseudo_likelihood_score(candidate_text, score_max_positions)
                delta = after_score - before_score

                if delta >= min_score_delta:
                    current = candidate_text
                    total_insertions += 1
                    trace.append({
                        "round": round_num,
                        "position": pos,
                        "inserted_char": best["token"],
                        "score": round(best["score"], 6),
                        "before_score": round(before_score, 6),
                        "after_score": round(after_score, 6),
                        "score_delta": round(delta, 6),
                        "accepted": True,
                        "reason": "score>=threshold and score_delta>=threshold",
                    })
                    accepted_this_round = True
                    break
                else:
                    trace.append({
                        "round": round_num,
                        "position": pos,
                        "inserted_char": best["token"],
                        "score": round(best["score"], 6),
                        "before_score": round(before_score, 6),
                        "after_score": round(after_score, 6),
                        "score_delta": round(delta, 6),
                        "accepted": False,
                        "reason": "score_delta<threshold",
                    })

            if not accepted_this_round:
                break

        return {
            "original_noisy": noisy,
            "predicted": current,
            "num_insertions": total_insertions,
            "trace": trace,
        }

    # ── unified edit denoiser (phase 10) ────────────────────────────

    def generate_replace_candidates(
        self,
        text: str,
        noise_type: Optional[str] = None,
        max_positions: int = 5,
        min_confidence: Optional[float] = None,
        score_max_positions: Optional[int] = 20,
    ) -> List[Dict[str, Any]]:
        """Generate replace candidates for suspicious positions.

        Returns list of EditCandidate dicts with operation="replace".
        Only includes candidates where the top prediction differs from
        the current character and meets the confidence threshold.
        """
        threshold = min_confidence if min_confidence is not None else self.min_confidence
        positions = get_suspicious_positions(text, noise_type, max_positions)
        candidates: List[Dict[str, Any]] = []

        for pos in positions:
            if pos < 0 or pos >= len(text):
                continue

            before_char = text[pos]
            masked_text = mask_char_at(text, pos)
            preds = self.predict_masked_char(masked_text)

            if not preds:
                continue

            best = preds[0]
            if best["token"] == before_char:
                continue
            if best["score"] < threshold:
                continue

            candidate_text = replace_char_at(text, pos, best["token"])
            before_score = self.masked_pseudo_likelihood_score(text, score_max_positions)
            after_score = self.masked_pseudo_likelihood_score(candidate_text, score_max_positions)
            delta = after_score - before_score

            candidates.append({
                "operation": "replace",
                "position": pos,
                "before_char": before_char,
                "after_char": best["token"],
                "candidate_text": candidate_text,
                "mlm_score": round(best["score"], 6),
                "before_score": round(before_score, 6),
                "after_score": round(after_score, 6),
                "score_delta": round(delta, 6),
                "reason": "replace_candidate",
            })

        return candidates

    def generate_insert_candidates(
        self,
        text: str,
        max_candidate_positions: int = 20,
        min_confidence: Optional[float] = None,
        score_max_positions: Optional[int] = 20,
        use_ranked_positions: bool = True,
    ) -> List[Dict[str, Any]]:
        """Generate insert candidates at plausible positions.

        Returns list of EditCandidate dicts with operation="insert".
        If use_ranked_positions=True, uses rank_insertion_positions for pruning.
        """
        threshold = min_confidence if min_confidence is not None else self.min_confidence
        if use_ranked_positions:
            positions = rank_insertion_positions(text, max_candidate_positions)
        else:
            positions = candidate_insertion_positions(text)[:max_candidate_positions]
        candidates: List[Dict[str, Any]] = []

        for pos in positions:
            masked_text = insert_mask_at(text, pos)
            preds = self.predict_masked_char(masked_text)

            if not preds:
                continue

            best = preds[0]
            if best["score"] < threshold:
                continue

            candidate_text = insert_char_at(text, pos, best["token"])
            before_score = self.masked_pseudo_likelihood_score(text, score_max_positions)
            after_score = self.masked_pseudo_likelihood_score(candidate_text, score_max_positions)
            delta = after_score - before_score

            candidates.append({
                "operation": "insert",
                "position": pos,
                "before_char": "",
                "after_char": best["token"],
                "candidate_text": candidate_text,
                "mlm_score": round(best["score"], 6),
                "before_score": round(before_score, 6),
                "after_score": round(after_score, 6),
                "score_delta": round(delta, 6),
                "reason": "insert_candidate",
            })

        return candidates

    def unified_edit_denoise(
        self,
        noisy: str,
        noise_type: Optional[str] = None,
        max_rounds: int = 3,
        min_confidence: Optional[float] = None,
        min_score_delta: float = 0.0,
        replace_max_positions: int = 5,
        insert_max_positions: int = 20,
        score_max_positions: Optional[int] = 20,
        allow_insert: bool = True,
        allow_replace: bool = True,
    ) -> Dict[str, Any]:
        """Unified edit denoiser: replace and insert candidates compete.

        Each round generates both replace and insert candidates, ranks them
        by score_delta, and accepts the best one if it exceeds min_score_delta.
        Stops when no candidate exceeds the threshold or max_rounds reached.

        Args:
            noisy: The corrupted text.
            noise_type: Noise type for suspicious position detection.
            max_rounds: Maximum number of edit rounds.
            min_confidence: MLM score threshold.
            min_score_delta: Min sentence-level score improvement.
            replace_max_positions: Max suspicious positions for replace.
            insert_max_positions: Max candidate positions for insert.
            score_max_positions: Max positions for pseudo-likelihood scoring.
            allow_insert: Whether to generate insert candidates.
            allow_replace: Whether to generate replace candidates.

        Returns:
            Dict with original_noisy, predicted, num_rounds, num_edits,
            num_replaces, num_inserts, trace.
        """
        current = noisy
        trace: List[Dict[str, Any]] = []
        total_replaces = 0
        total_inserts = 0
        total_rounds = 0
        total_replace_candidates = 0
        total_insert_candidates = 0

        for round_num in range(1, max_rounds + 1):
            total_rounds = round_num

            # Generate candidates from both sources.
            all_candidates: List[Dict[str, Any]] = []

            if allow_replace:
                rep = self.generate_replace_candidates(
                    current, noise_type, replace_max_positions,
                    min_confidence, score_max_positions,
                )
                all_candidates.extend(rep)
                total_replace_candidates += len(rep)

            if allow_insert:
                ins = self.generate_insert_candidates(
                    current, insert_max_positions,
                    min_confidence, score_max_positions,
                )
                all_candidates.extend(ins)
                total_insert_candidates += len(ins)

            # Filter to those meeting min_score_delta.
            valid = [c for c in all_candidates if c["score_delta"] >= min_score_delta]

            if not valid:
                trace.append({
                    "round": round_num,
                    "operation": "stop",
                    "reason": "no_candidate_above_threshold",
                    "candidates_checked": len(all_candidates),
                    "num_replace_candidates": len(rep) if allow_replace else 0,
                    "num_insert_candidates": len(ins) if allow_insert else 0,
                })
                break

            # Pick the best candidate.
            best = max(valid, key=lambda c: c["score_delta"])
            current = best["candidate_text"]

            if best["operation"] == "replace":
                total_replaces += 1
            else:
                total_inserts += 1

            trace.append({
                "round": round_num,
                "operation": best["operation"],
                "position": best["position"],
                "before_char": best["before_char"],
                "after_char": best["after_char"],
                "mlm_score": best["mlm_score"],
                "score_delta": best["score_delta"],
                "accepted": True,
                "reason": f"{best['operation']}:best_score_delta",
                "num_replace_candidates": len(rep) if allow_replace else 0,
                "num_insert_candidates": len(ins) if allow_insert else 0,
                "best_operation": best["operation"],
                "best_score_delta": best["score_delta"],
            })

        return {
            "original_noisy": noisy,
            "predicted": current,
            "num_rounds": total_rounds,
            "num_edits": total_replaces + total_inserts,
            "num_replaces": total_replaces,
            "num_inserts": total_inserts,
            "num_replace_candidates_considered": total_replace_candidates,
            "num_insert_candidates_considered": total_insert_candidates,
            "num_scoring_calls_estimate": total_replace_candidates + total_insert_candidates,
            "trace": trace,
        }
