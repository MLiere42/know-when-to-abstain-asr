"""Zero-shot Whisper on the TORGO mirror. Writes outputs/<run_name>/predictions.parquet.

Smoke test first, for example
    python scripts/run_zero_shot.py --config configs/zero_shot.yaml --limit 16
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
from abstain_asr.data.torgo import HF_DATASET, manifest_from_hf, select_mic
from abstain_asr.metrics import utterance_cer, utterance_wer
from abstain_asr.text_norm import whisper_normalize
from abstain_asr.transcribe import load_model, transcribe_batch


def read_audio(raw: bytes, target_sr: int) -> np.ndarray:
    wav, sr = sf.read(io.BytesIO(raw), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != target_sr:
        import librosa

        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
    return wav


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/zero_shot.yaml")
    p.add_argument("--speakers", nargs="*", help="restrict to these speakers")
    p.add_argument("--limit", type=int, help="first N utterances only, for a smoke test")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--out-name", default="predictions", help="file name without extension")
    args = p.parse_args()
    hf_logging.set_verbosity_error()  # silence repeated generation warnings

    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    out_dir = Path(cfg["output_dir"]) / cfg["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(HF_DATASET)["train"].cast_column("audio", Audio(decode=False))
    man = select_mic(manifest_from_hf(ds), cfg["data"]["microphone"])
    if args.speakers:
        man = man[man.speaker.isin(args.speakers)]
    if args.limit:
        man = man.head(args.limit)
    print(f"{len(man)} utterances")

    model, processor, device, dtype = load_model(cfg["model_name"], cfg.get("device", "auto"))
    print(f"device {device}, dtype {dtype}")

    rows, t0 = [], time.time()
    for start in range(0, len(man), args.batch_size):
        chunk = man.iloc[start : start + args.batch_size]
        raw = ds[chunk.row_idx.tolist()]["audio"]
        audios = [read_audio(a["bytes"], cfg["sampling_rate"]) for a in raw]
        for meta, res in zip(chunk.to_dict("records"), transcribe_batch(
            model, processor, audios, cfg, device, dtype
        )):
            rows.append({**meta, "ref": meta["text"], **res})
        done = start + len(chunk)
        print(f"{done}/{len(man)}  {done / (time.time() - t0):.2f} utt/s", end="\r")
    print()

    pred = pd.DataFrame(rows)
    pred["wer"] = [utterance_wer(r, h, normalizer=whisper_normalize) for r, h in zip(pred.ref, pred.hyp)]
    pred["cer"] = [utterance_cer(r, h, normalizer=whisper_normalize) for r, h in zip(pred.ref, pred.hyp)]
    pred.to_parquet(out_dir / f"{args.out_name}.parquet", index=False)

    print(pred.groupby(["group", "severity"])[["wer", "cer"]].mean().round(3))
    print(f"saved to {out_dir / (args.out_name + '.parquet')}")


if __name__ == "__main__":
    main()
