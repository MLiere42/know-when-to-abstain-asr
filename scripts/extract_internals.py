"""Re-read Whisper's own transcripts and save attention features and decoder hidden states.

Smoke test first
    python scripts/extract_internals.py --predictions outputs/whisper-small-zero-shot/dysarthric.parquet --limit 20

Writes next to the predictions file
    internals_<name>.parquet   scalar features, one row per utterance
    hidden_<name>.npz          pooled hidden-state vectors, aligned with utt_ids
"""

import argparse
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from datasets import Audio, load_dataset
from transformers.utils import logging as hf_logging

from abstain_asr.config import load_config
from abstain_asr.data.torgo import HF_DATASET
from abstain_asr.internals import alignment_heads, read_internals
from abstain_asr.transcribe import load_model


def read_audio(raw: bytes) -> np.ndarray:
    wav, _ = sf.read(io.BytesIO(raw), dtype="float32")
    return wav.mean(axis=1) if wav.ndim > 1 else wav


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/zero_shot.yaml")
    p.add_argument("--predictions", required=True)
    p.add_argument("--limit", type=int, help="first N utterances only, for a smoke test")
    args = p.parse_args()
    hf_logging.set_verbosity_error()

    cfg = load_config(args.config)
    predictions_path = Path(args.predictions)
    predictions = pd.read_parquet(predictions_path)
    if args.limit:
        predictions = predictions.head(args.limit)
    name = predictions_path.stem

    dataset = load_dataset(HF_DATASET)["train"].cast_column("audio", Audio(decode=False))
    model, processor, device, dtype = load_model(
        cfg["model_name"], cfg.get("device", "auto"), attn_implementation="eager"
    )
    heads = alignment_heads(model)
    print(f"device {device}, {len(predictions)} utterances, alignment heads {heads}")

    scalar_rows, vectors_by_name = [], {}
    started = time.time()
    for i, utterance in enumerate(predictions.itertuples(index=False), start=1):
        audio = read_audio(dataset[int(utterance.row_idx)]["audio"]["bytes"])
        scalars, vectors = read_internals(
            model, processor, audio, utterance.hyp, utterance.duration_s, cfg, device, dtype, heads
        )
        scalar_rows.append({"utt_id": utterance.utt_id, **scalars})
        for vector_name, vector in vectors.items():
            vectors_by_name.setdefault(vector_name, []).append(vector.astype(np.float16))
        print(f"{i}/{len(predictions)}  {i / (time.time() - started):.2f} utt/s", end="\r")
    print()

    internals = pd.DataFrame(scalar_rows)

    # Check that the re-read tokens are the ones Whisper wrote.
    same_length = internals.n_text_tokens_reread.to_numpy() == predictions.n_tokens.to_numpy()
    gaps = [
        np.abs(np.asarray(new) - np.asarray(old)).max()
        for new, old, ok in zip(internals.token_logprobs_reread, predictions.token_logprobs, same_length)
        if ok and len(old)
    ]
    print(f"same number of tokens as during transcription  {same_length.mean():.1%}")
    print(f"largest log-prob gap on those utterances       median {np.median(gaps):.2e}, max {np.max(gaps):.2e}")

    suffix = f"_limit{args.limit}" if args.limit else ""
    internals_path = predictions_path.with_name(f"internals_{name}{suffix}.parquet")
    hidden_path = predictions_path.with_name(f"hidden_{name}{suffix}.npz")
    internals.to_parquet(internals_path, index=False)
    np.savez_compressed(
        hidden_path,
        utt_id=internals.utt_id.to_numpy(),
        **{vector_name: np.stack(vectors) for vector_name, vectors in vectors_by_name.items()},
    )
    print(f"saved {internals_path} and {hidden_path}")


if __name__ == "__main__":
    main()
