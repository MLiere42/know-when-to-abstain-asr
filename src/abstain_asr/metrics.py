"""Per-utterance error metrics.

Utterance-level WER and CER are computed with a plain Levenshtein distance so that the
selective and conformal code only depends on numpy. Corpus-level numbers reported in the
README should be cross-checked with jiwer.
"""

from __future__ import annotations

import re
import unicodedata

import numpy as np

_PUNCT = re.compile(r"[^\w\s']")
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Lowercase, strip accents and punctuation, collapse whitespace."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = _PUNCT.sub(" ", text.lower())
    return _SPACES.sub(" ", text).strip()


def edit_distance(ref: list, hyp: list) -> int:
    """Levenshtein distance between two token sequences."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        curr = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, start=1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (r != h))
        prev = curr
    return prev[-1]


def utterance_wer(ref: str, hyp: str, do_normalize: bool = True, normalizer=None) -> float:
    """Word error rate of a single utterance. Can exceed 1 when the hypothesis is long.

    `normalizer` is a function applied to both texts, the basic `normalize` by default.
    Pass `text_norm.whisper_normalize` for the evaluation normalizer.
    """
    if do_normalize:
        norm = normalizer or normalize
        ref, hyp = norm(ref), norm(hyp)
    ref_w, hyp_w = ref.split(), hyp.split()
    if not ref_w:
        return float(len(hyp_w) > 0)
    return edit_distance(ref_w, hyp_w) / len(ref_w)


def utterance_cer(ref: str, hyp: str, do_normalize: bool = True, normalizer=None) -> float:
    """Character error rate of a single utterance, spaces removed."""
    if do_normalize:
        norm = normalizer or normalize
        ref, hyp = norm(ref), norm(hyp)
    ref_c, hyp_c = list(ref.replace(" ", "")), list(hyp.replace(" ", ""))
    if not ref_c:
        return float(len(hyp_c) > 0)
    return edit_distance(ref_c, hyp_c) / len(ref_c)


def corpus_wer(refs: list[str], hyps: list[str], do_normalize: bool = True, normalizer=None) -> float:
    """Corpus WER, total edits over total reference words."""
    norm = normalizer or normalize
    edits, words = 0, 0
    for ref, hyp in zip(refs, hyps, strict=True):
        if do_normalize:
            ref, hyp = norm(ref), norm(hyp)
        edits += edit_distance(ref.split(), hyp.split())
        words += len(ref.split())
    return edits / max(words, 1)


def clipped(losses, clip: float = 1.0) -> np.ndarray:
    """Clip losses to [0, clip] so that concentration bounds apply."""
    return np.clip(np.asarray(losses, dtype=float), 0.0, clip)
