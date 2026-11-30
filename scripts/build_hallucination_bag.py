"""Build a bag of hallucinations: what Whisper writes when there is no speech at all.

Whisper is fed synthetic non-speech audio (silence, white, pink and brown noise, mains hum,
clicks) at several levels and durations, with the same decoding settings as the TORGO runs.
Every non-empty output is a hallucination by construction. Nothing here depends on TORGO.
Idea from Baranski et al. (2025), Investigation of Whisper ASR hallucinations induced by
non-speech audio.

    python scripts/build_hallucination_bag.py

Writes outputs/<run_name>/hallucination_bag.json
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers.utils import logging as hf_logging

from abstain_asr.config import load_config
from abstain_asr.text_norm import whisper_normalize
from abstain_asr.transcribe import load_model, transcribe_batch

SAMPLING_RATE = 16000


def coloured_noise(n_samples: int, exponent: float, random_generator) -> np.ndarray:
    """Noise whose power falls as 1 / frequency**exponent (0 white, 1 pink, 2 brown)."""
    spectrum = np.fft.rfft(random_generator.normal(size=n_samples))
    frequencies = np.fft.rfftfreq(n_samples)
    frequencies[0] = frequencies[1]
    spectrum /= frequencies ** (exponent / 2)
    signal = np.fft.irfft(spectrum, n=n_samples)
    return signal / (np.abs(signal).max() + 1e-12)


def mains_hum(n_samples: int, base_hz: float) -> np.ndarray:
    time = np.arange(n_samples) / SAMPLING_RATE
    return sum(np.sin(2 * np.pi * base_hz * k * time) / k for k in (1, 2, 3)) / 1.84


def clicks(n_samples: int, random_generator) -> np.ndarray:
    signal = np.zeros(n_samples)
    positions = random_generator.integers(0, n_samples, size=max(1, n_samples // 4000))
    signal[positions] = random_generator.choice([-1.0, 1.0], size=len(positions))
    return signal


def non_speech_clips(random_generator):
    """Yield (description, waveform) pairs for every combination of sound, level and duration."""
    durations_s = [1.0, 3.0, 6.0, 10.0]
    levels = [0.003, 0.01, 0.03, 0.1, 0.3]   # peak amplitude, from barely audible to loud
    for duration_s in durations_s:
        n_samples = int(duration_s * SAMPLING_RATE)
        yield f"silence {duration_s:g}s", np.zeros(n_samples, dtype=np.float32)
        for level in levels:
            sounds = {
                "white noise": coloured_noise(n_samples, 0.0, random_generator),
                "pink noise": coloured_noise(n_samples, 1.0, random_generator),
                "brown noise": coloured_noise(n_samples, 2.0, random_generator),
                "hum 50 Hz": mains_hum(n_samples, 50.0),
                "hum 60 Hz": mains_hum(n_samples, 60.0),
                "clicks": clicks(n_samples, random_generator),
            }
            for sound_name, waveform in sounds.items():
                yield f"{sound_name} {level:g} {duration_s:g}s", (level * waveform).astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/zero_shot.yaml")
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()
    hf_logging.set_verbosity_error()

    cfg = load_config(args.config)
    cfg["decoding"]["n_samples"] = 0              # beam search only, like the main transcript
    torch.manual_seed(cfg["seed"])
    random_generator = np.random.default_rng(cfg["seed"])

    model, processor, device, dtype = load_model(cfg["model_name"], cfg.get("device", "auto"))
    clips = list(non_speech_clips(random_generator))
    print(f"{len(clips)} non-speech clips on {device}")

    outputs = []
    for start in range(0, len(clips), args.batch_size):
        batch = clips[start : start + args.batch_size]
        results = transcribe_batch(model, processor, [waveform for _, waveform in batch], cfg, device, dtype)
        for (description, _), result in zip(batch, results):
            outputs.append({"clip": description, "hyp": result["hyp"], "hyp_normalized": whisper_normalize(result["hyp"])})

    hallucinations = Counter(o["hyp_normalized"] for o in outputs if o["hyp_normalized"])
    print(f"{sum(hallucinations.values())} clips produced text, {len(hallucinations)} distinct outputs")
    for text, count in hallucinations.most_common(25):
        print(f"  {count:3d}  {text}")

    out_dir = Path(cfg["output_dir"]) / cfg["run_name"]
    out_path = out_dir / "hallucination_bag.json"
    out_path.write_text(json.dumps({"bag": dict(hallucinations.most_common()), "outputs": outputs}, indent=2))
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
