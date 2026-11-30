"""Recompute WER and CER of an existing predictions file with the Whisper normalizer.

No transcription is redone. The previous scores are kept as wer_basic and cer_basic so
that the effect of normalization can be reported.

    python scripts/renormalize.py outputs/whisper-small-zero-shot/dysarthric.parquet
"""

import argparse

import pandas as pd

from abstain_asr.metrics import utterance_cer, utterance_wer
from abstain_asr.text_norm import whisper_normalize


def main():
    p = argparse.ArgumentParser()
    p.add_argument("predictions", nargs="+")
    args = p.parse_args()

    for path in args.predictions:
        pred = pd.read_parquet(path)
        # Keep the scores from the basic normalizer the first time only.
        if "wer_basic" not in pred.columns:
            pred["wer_basic"] = [utterance_wer(r, h) for r, h in zip(pred.ref, pred.hyp)]
            pred["cer_basic"] = [utterance_cer(r, h) for r, h in zip(pred.ref, pred.hyp)]
        pred["ref_normalized"] = pred.ref.map(whisper_normalize)
        pred["hyp_normalized"] = pred.hyp.map(whisper_normalize)
        pred["wer"] = [utterance_wer(r, h, normalizer=whisper_normalize) for r, h in zip(pred.ref, pred.hyp)]
        pred["cer"] = [utterance_cer(r, h, normalizer=whisper_normalize) for r, h in zip(pred.ref, pred.hyp)]
        pred.to_parquet(path, index=False)

        changed = (pred.wer != pred.wer_basic).mean()
        print(f"{path}")
        print(f"  utterances whose WER changed  {changed:.1%}")
        print(f"  correct before  {(pred.wer_basic == 0).mean():.1%}   after  {(pred.wer == 0).mean():.1%}")


if __name__ == "__main__":
    main()
