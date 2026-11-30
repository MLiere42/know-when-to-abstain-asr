"""Utterance-level confidence scores. Higher score means more confident.

Inputs are per-token quantities extracted from Whisper's decoder (see transcribe.py).
Every score is oriented so that a higher value means the transcription is more likely
correct, which keeps the selective and conformal code score-agnostic.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from .metrics import normalize, utterance_wer


def mean_logprob(token_logprobs) -> float:
    lp = np.asarray(token_logprobs, dtype=float)
    return float(lp.mean()) if lp.size else -np.inf


def min_logprob(token_logprobs) -> float:
    lp = np.asarray(token_logprobs, dtype=float)
    return float(lp.min()) if lp.size else -np.inf


def neg_mean_entropy(token_entropies) -> float:
    """Negative mean predictive entropy of the decoder over generated tokens."""
    h = np.asarray(token_entropies, dtype=float)
    return float(-h.mean()) if h.size else -np.inf


def token_entropy(logits: np.ndarray) -> np.ndarray:
    """Entropy of softmax(logits) along the last axis, numerically stable."""
    z = logits - logits.max(axis=-1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
    return -(np.exp(log_p) * log_p).sum(axis=-1)


def decode_agreement(main_hyp: str, other_hyps: list[str]) -> float:
    """One minus the mean WER between the main hypothesis and alternative decodes.

    Alternatives come from sampling or from other temperatures. A value near 1 means the
    decodes agree. The value can go below 0 when alternatives are much longer.
    """
    if not other_hyps:
        return 1.0
    if not normalize(main_hyp):
        return 1.0 - float(np.mean([len(normalize(h).split()) > 0 for h in other_hyps]))
    return 1.0 - float(np.mean([utterance_wer(main_hyp, h) for h in other_hyps]))


def words_per_second(hyp: str, duration_s: float) -> float:
    return len(normalize(hyp).split()) / max(duration_s, 1e-6)


def length_plausibility(hyp: str, duration_s: float, max_wps: float = 4.0) -> float:
    """Penalty for transcripts that are too long for the audio, a common hallucination sign.

    Returns 0 when the speaking rate is plausible and a negative value otherwise. max_wps is
    a placeholder, to be set from the rate distribution observed on control speakers.
    """
    return -max(0.0, words_per_second(hyp, duration_s) - max_wps)


def repetition_ratio(hyp: str, n: int = 2) -> float:
    """Share of word n-grams that are repeats. High values flag decoder loops."""
    words = normalize(hyp).split()
    if len(words) < n + 1:
        return 0.0
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    counts = Counter(grams)
    return sum(c - 1 for c in counts.values()) / len(grams)


def neg_repetition(hyp: str, n: int = 2) -> float:
    return -repetition_ratio(hyp, n)


SCORES = {
    "mean_logprob": mean_logprob,
    "min_logprob": min_logprob,
    "neg_mean_entropy": neg_mean_entropy,
    "decode_agreement": decode_agreement,
    "length_plausibility": length_plausibility,
    "neg_repetition": neg_repetition,
}
