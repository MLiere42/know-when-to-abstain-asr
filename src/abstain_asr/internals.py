"""Read Whisper's internals on its own transcript: cross-attention and decoder hidden states.

The transcript is fed back to the decoder in one teacher-forced pass, the same pass that
produced the token log-probabilities in transcribe.py. Nothing is decoded again.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .transcribe import _prefix_ids

SECONDS_PER_ENCODER_FRAME = 0.02  # 30 s of audio -> 1500 encoder frames


def alignment_heads(model) -> list[tuple[int, int]]:
    """(layer, head) pairs known to follow the audio timeline, shipped with each Whisper size.

    Falls back to every head of the second half of the decoder if the config has none.
    """
    heads = getattr(model.generation_config, "alignment_heads", None)
    if heads:
        return [(int(layer), int(head)) for layer, head in heads]
    config = model.config
    return [
        (layer, head)
        for layer in range(config.decoder_layers // 2, config.decoder_layers)
        for head in range(config.decoder_attention_heads)
    ]


def text_token_ids(processor, hypothesis: str) -> list[int]:
    """Tokenize a transcript the way Whisper wrote it. Generated text starts with a space."""
    if not hypothesis:
        return []
    return processor.tokenizer(" " + hypothesis, add_special_tokens=False).input_ids


@torch.no_grad()
def read_internals(
    model,
    processor,
    audio: np.ndarray,
    hypothesis: str,
    duration_s: float,
    cfg: dict,
    device,
    dtype,
    heads: list[tuple[int, int]],
    hidden_layers: tuple[int, ...] = (4, 8, 12),
    encoder_layers: tuple[int, ...] = (6, 9, 12),
) -> tuple[dict, dict]:
    """Return (scalar features, pooled hidden-state vectors) for one utterance."""
    language, task = cfg.get("language", "en"), cfg.get("task", "transcribe")
    features = processor.feature_extractor(
        [audio], sampling_rate=cfg.get("sampling_rate", 16000), return_tensors="pt"
    ).input_features.to(device, dtype)

    prefix = _prefix_ids(processor, language, task)
    text_ids = text_token_ids(processor, hypothesis)
    end_of_text = processor.tokenizer.eos_token_id
    decoder_input = torch.tensor([prefix + text_ids], device=device)

    out = model(
        input_features=features,
        decoder_input_ids=decoder_input,
        output_attentions=True,
        output_hidden_states=True,
    )

    # Position i predicts token i + 1. These rows predict every text token, then end-of-text.
    first_row = len(prefix) - 1
    targets = text_ids + [end_of_text]
    rows = slice(first_row, first_row + len(targets))

    # Sanity check against the log-probabilities saved during transcription.
    log_p = torch.log_softmax(out.logits[0].float(), dim=-1)[rows]
    token_logprobs = log_p[torch.arange(len(targets)), torch.tensor(targets, device=device)].cpu().numpy()

    # Cross-attention of the alignment heads, averaged over heads: (n_rows, 1500).
    attention = torch.stack(
        [out.cross_attentions[layer][0, head, rows, :] for layer, head in heads]
    ).float().mean(dim=0)
    attention = attention / attention.sum(dim=-1, keepdim=True)

    n_frames = attention.shape[-1]
    audio_frames = min(n_frames, max(1, math.ceil(duration_s / SECONDS_PER_ENCODER_FRAME)))
    on_padding = attention[:, audio_frames:].sum(dim=-1)                    # per row, in [0, 1]
    entropy = -(attention * torch.log(attention + 1e-12)).sum(dim=-1)       # how spread the gaze is
    peak_frame = attention.argmax(dim=-1).float()                          # where the gaze peaks

    text_rows = slice(0, len(text_ids)) if text_ids else slice(0, 1)
    scalars = {
        "n_text_tokens_reread": len(text_ids),
        "eot_logprob_reread": float(token_logprobs[-1]),
        "token_logprobs_reread": token_logprobs[:-1].tolist(),
        "attn_padding_mean": float(on_padding[text_rows].mean()),
        "attn_padding_max": float(on_padding[text_rows].max()),
        "attn_padding_at_eot": float(on_padding[-1]),
        "attn_entropy_mean": float(entropy[text_rows].mean()),
        # Share of text tokens whose attention peak lies after the end of the audio.
        "attn_peak_after_audio": float((peak_frame[text_rows] >= audio_frames).float().mean()),
        "audio_frames": audio_frames,
    }

    hidden_states = out.decoder_hidden_states  # embeddings, then one entry per decoder layer
    vectors = {
        f"decoder_layer{layer}_mean": hidden_states[layer][0, rows].float().mean(dim=0).cpu().numpy()
        for layer in hidden_layers
    }
    vectors["decoder_last_layer_at_eot"] = hidden_states[-1][0, first_row + len(targets) - 1].float().cpu().numpy()

    # Encoder activations, averaged over the frames that contain the recording only.
    # Averaging over all 1500 frames would mostly measure how much padding there is.
    encoder_states = out.encoder_hidden_states  # embeddings, then one entry per encoder layer
    for layer in encoder_layers:
        voice_frames = encoder_states[layer][0, :audio_frames]
        vectors[f"encoder_layer{layer}_voice_mean"] = voice_frames.float().mean(dim=0).cpu().numpy()
    return scalars, vectors
