# Know When to Abstain: selective ASR for dysarthric speech

Selective prediction and conformal abstention for Whisper on dysarthric speech (TORGO).

> Work in progress. No result in this README is final until it is backed by a run in `outputs/`.

## Problem

Speech recognition models such as Whisper degrade sharply on dysarthric speech (stroke,
Parkinson's disease, ALS, head and neck cancer). The failure mode matters as much as the error
rate. On atypical speech the decoder tends to produce fluent but wrong sentences, sometimes with
a WER above 100 %. For an assistive tool, a plausible wrong transcript is worse than no answer.

## Research question

Can we detect when Whisper is wrong or hallucinating on dysarthric speech, and abstain so that
the error on accepted transcripts stays below a chosen level on unseen speakers?

## What is reproduced and what is new

| Part | Status |
| --- | --- |
| Whisper Small zero-shot on TORGO | Baseline, reproduced |
| Whisper Small + LoRA on TORGO | Baseline, reproduced (already covered by prior work) |
| Utterance-level confidence scores for dysarthric ASR | Contribution |
| Risk-coverage analysis per speaker and severity | Contribution |
| Calibrated abstention with conformal risk control and Learn-then-Test | Contribution |
| Analysis of where the guarantee breaks across speakers | Contribution |

## Method

1. **Baselines.** Whisper Small zero-shot, then LoRA on the decoder and on encoder plus decoder.
   WER and CER overall and by severity.
2. **Confidence scores** per utterance. Mean and minimum token log-probability, decoder
   entropy, agreement between beam search and sampled decodes, and hallucination indicators
   (speaking rate of the transcript, n-gram repetition, cross-attention).
3. **Selective prediction.** Risk-coverage curves, AURC and excess AURC.
4. **Calibrated abstention** on held-out calibration speakers, then checked on test speakers.
   - Conformal risk control bounds the expected error mass `E[loss · accept] ≤ α`.
   - Learn-then-Test bounds the selective risk `E[loss | accept] ≤ α` with probability
     `1 − δ`. This is the quantity the research question targets.
5. **Analysis** per speaker and severity, failure cases, and the limits of the exchangeability
   assumption between speakers.

## Data

TORGO (University of Toronto), 8 dysarthric and 7 control speakers. Access conditions and licence
are tracked in [`docs/data_access.md`](docs/data_access.md). Audio and transcripts are never
committed, only speaker and utterance identifiers.

All splits are speaker-disjoint. Each fold holds out one dysarthric speaker for test and two
other dysarthric speakers for calibration, the rest goes to training
(see [`splits/loso.json`](splits/loso.json)).

## Results

To be filled from experiments.

## Limitations

To be filled. Expected topics are the small number of speakers, the approximate exchangeability
between speakers, and the use of clipped WER as the loss.

## Reproduce

```bash
pip install -e ".[asr,analysis,dev]"
python scripts/make_splits.py
pytest
```

Training and decoding scripts are added in week 1.

## Repository layout

```
configs/                 experiment configs (zero-shot, LoRA decoder, LoRA encoder+decoder)
src/abstain_asr/
  data/                  TORGO manifest and speaker-disjoint splits
  metrics.py             utterance WER and CER
  confidence.py          confidence scores and hallucination indicators
  selective.py           risk-coverage curves, AURC
  conformal.py           conformal risk control and Learn-then-Test
  transcribe.py          Whisper decoding with token-level outputs
  train.py               LoRA fine-tuning
scripts/                 entry points
notebooks/               analysis
figures/                 figures used in this README
tests/                   unit tests
```

## References

To be completed with the papers used for the baseline numbers, TORGO, conformal risk control
and Learn-then-Test.
