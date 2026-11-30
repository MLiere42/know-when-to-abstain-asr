"""Whisper decoding with the per-token quantities used by confidence.py.

Token log-probabilities and entropies are computed by a teacher-forced pass on the final
hypothesis rather than read from `generate` scores. This gives the same numbers for beam
search, greedy decoding and LoRA models, and avoids depending on how a given transformers
version lays out beam scores.
"""

from __future__ import annotations

import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from .device import pick_device, pick_dtype


def load_model(
    model_name: str,
    device_pref: str = "auto",
    precision: str = "auto",
    adapter=None,
    attn_implementation: str | None = None,
):
    """Load Whisper. attn_implementation="eager" is needed to get attention weights back."""
    device = pick_device(device_pref)
    dtype = pick_dtype(device, precision)
    processor = WhisperProcessor.from_pretrained(model_name)
    extra = {"attn_implementation": attn_implementation} if attn_implementation else {}
    model = WhisperForConditionalGeneration.from_pretrained(model_name, torch_dtype=dtype, **extra)
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.to(device).eval()
    return model, processor, device, dtype


def _prefix_ids(processor, language: str, task: str) -> list[int]:
    tok = processor.tokenizer
    tok.set_prefix_tokens(language=language, task=task, predict_timestamps=False)
    return list(tok.prefix_tokens)


def _text_ids(processor, seq: torch.Tensor) -> list[int]:
    special = set(processor.tokenizer.all_special_ids)
    return [int(t) for t in seq.tolist() if int(t) not in special]


@torch.no_grad()
def _token_stats(model, encoder_out, prefix: list[int], text_ids: list[int], eot: int, device):
    """Log-probability and entropy of each text token, plus the end-of-text log-probability."""
    dec_in = torch.tensor([prefix + text_ids], device=device)
    logits = model(encoder_outputs=(encoder_out,), decoder_input_ids=dec_in).logits[0].float()
    log_p = torch.log_softmax(logits, dim=-1)
    # Position i predicts token i + 1. Text tokens start right after the prefix.
    start = len(prefix) - 1
    targets = text_ids + [eot]
    steps = log_p[start : start + len(targets)]
    token_lp = steps[torch.arange(len(targets)), torch.tensor(targets, device=device)]
    entropy = -(steps.exp() * steps).sum(-1)
    lp = token_lp.cpu().numpy()
    return lp[:-1], entropy.cpu().numpy()[:-1], float(lp[-1])


@torch.no_grad()
def transcribe_batch(model, processor, audios: list[np.ndarray], cfg: dict, device, dtype):
    """Decode a batch of 16 kHz mono waveforms and return one dict per utterance."""
    dec = cfg["decoding"]
    language, task = cfg.get("language", "en"), cfg.get("task", "transcribe")
    feats = processor.feature_extractor(
        audios, sampling_rate=cfg.get("sampling_rate", 16000), return_tensors="pt"
    ).input_features.to(device, dtype)

    gen_kwargs = dict(language=language, task=task, max_new_tokens=dec["max_new_tokens"])
    out = model.generate(feats, num_beams=dec["num_beams"], **gen_kwargs)
    seqs = out.sequences if hasattr(out, "sequences") else out
    hyps = processor.batch_decode(seqs, skip_special_tokens=True)

    # All sampled decodes in one generate call, by repeating each utterance n times.
    n = dec.get("n_samples", 0)
    samples = [[] for _ in audios]
    if n:
        s_out = model.generate(
            feats.repeat_interleave(n, dim=0), do_sample=True,
            temperature=dec["sampling_temperature"], num_beams=1, **gen_kwargs,
        )
        s_seqs = s_out.sequences if hasattr(s_out, "sequences") else s_out
        texts = [x.strip() for x in processor.batch_decode(s_seqs, skip_special_tokens=True)]
        samples = [texts[i * n : (i + 1) * n] for i in range(len(audios))]

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    encoder_out = base.model.encoder(feats).last_hidden_state
    prefix = _prefix_ids(processor, language, task)
    eot = processor.tokenizer.eos_token_id

    results = []
    for i, seq in enumerate(seqs):
        text_ids = _text_ids(processor, seq)
        lp, ent, eot_lp = _token_stats(base, encoder_out[i : i + 1], prefix, text_ids, eot, device)
        results.append(
            {
                "hyp": hyps[i].strip(),
                "n_tokens": len(text_ids),
                "token_logprobs": lp.tolist(),
                "token_entropies": ent.tolist(),
                "eot_logprob": eot_lp,
                "samples": samples[i],
            }
        )
    return results
