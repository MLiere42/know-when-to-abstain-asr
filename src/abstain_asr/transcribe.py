"""Whisper decoding with the per-token quantities needed by confidence.py.

Week 1 to week 2. Plan:
- beam search with output_scores=True and return_dict_in_generate=True
- token log-probabilities from model.compute_transition_scores
- token entropies from the step logits (confidence.token_entropy)
- n sampled decodes at a given temperature for decode_agreement
- optional cross-attention maps for hallucination analysis

Output, one row per utterance, saved to outputs/<run>/predictions.parquet:
    utt_id, speaker, ref, hyp, duration_s, token_logprobs, token_entropies, samples
"""

from __future__ import annotations


def transcribe(model, processor, batch, decoding_cfg: dict):
    raise NotImplementedError
