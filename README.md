# Know When to Abstain

**Selective speech recognition for dysarthric speech, with a statistical guarantee on what is shown to the user.**

> Work in progress. Every number in the Results section comes from a run in this repository. Sections without runs say so.

**TL;DR.** Whisper transcribes dysarthric speech poorly and sometimes invents fluent sentences that have nothing to do with the audio. This project measures how well different confidence signals detect those errors, then calibrates an abstention rule so that the error rate on accepted transcripts stays below a chosen level on speakers the system has never heard.

---

## 1. Motivation

Dysarthria is a motor speech disorder that makes articulation slow, imprecise or irregular. People who live with it are among those who would benefit most from speech recognition, and they are also the ones for whom it works worst.

The error rate is only half of the problem. On atypical speech the Whisper decoder, which is a language model, tends to "correct" what it hears into a plausible sentence. A fluent but wrong transcript is harder to spot than a garbled one. For an assistive tool, it is worse than no answer at all.

The goal here is not to lower the WER. It is to make the system **know when it does not know**, and say "please repeat" instead of guessing.

## 2. Research questions

| | Question | How it is answered |
| --- | --- | --- |
| **RQ1** | How can we measure Whisper's doubt on a given utterance? | Six confidence signals, from output probabilities to internal states (Section 3.1) |
| **RQ2** | Which signal best separates correct from wrong transcripts? | Risk-coverage curves and AURC on unseen speakers (Section 3.2) |
| **RQ3** | Can we set a threshold with a guaranteed error rate on accepted transcripts, and does it hold on a new speaker? | Learn-then-Test calibration, checked with leave-one-speaker-out (Section 3.3) |

Hypotheses tested.

- **H1.** Whisper's own probabilities detect its hallucinations poorly on severe dysarthria.
- **H2.** Signals read inside the model (cross-attention, linear probes) detect errors better than output probabilities.
- **H3.** The calibrated guarantee roughly holds across speakers but breaks for speakers very different from the calibration set.
- **H4.** Fine-tuning lowers the error rate without necessarily making the confidence signals more informative.

## 3. Approach

```mermaid
flowchart TD
    A[Audio recording] --> B[Whisper transcribes]
    B --> C[Confidence signals]
    C --> D{Score above threshold?}
    D -- yes --> E[Show the transcript]
    D -- no --> F[Abstain and ask to repeat]
    G[Calibration speakers] -.-> H[Learn-then-Test sets the threshold]
    H -.-> D
```

Every utterance goes through the same path. Whisper transcribes, a confidence signal scores the transcript, and a threshold decides whether it is shown. The threshold is set on calibration speakers only, never on the test speaker.

### 3.1 Confidence signals

Each signal gives one number per utterance, higher meaning more confident.

| Signal | What it looks at | Kind | Status |
| --- | --- | --- | --- |
| Token log-probability (mean, min) | Probability the decoder gave to each token it wrote | Output | Extracted |
| Decoder entropy | How spread the next-token distribution was at each step | Output | Extracted |
| Decoding agreement | Agreement between beam search and 5 sampled decodes | Output | Extracted |
| Hallucination heuristics | Words per second of audio, repeated n-grams | Output | Implemented |
| Cross-attention on padding | Share of attention on the silent padding after the end of the audio | Internal | Planned |
| Linear probe | Logistic regression on decoder hidden states, trained to predict an error | Internal | Planned |

Whisper always pads its input to 30 s while TORGO utterances last a few seconds. A decoder that attends to the padded silence is likely not transcribing what was said, which motivates the cross-attention signal. The probe tests whether the model internally "knows" it is wrong even when its output probabilities look confident. It is trained on training speakers only and compared against a baseline that only knows the speaker's severity.

### 3.2 Selective prediction

Utterances are ranked by confidence and only the most confident ones are accepted.

- **Coverage** is the share of utterances accepted.
- **Selective risk** is the mean error on accepted utterances.
- **Risk-coverage curve** plots selective risk against coverage. A good signal gives a curve that drops fast when doubtful utterances are rejected.
- **AURC** is the area under that curve (lower is better). **E-AURC** subtracts the area of an oracle that ranks by the true error, which makes speakers with different base error rates comparable.

The per-utterance loss is WER clipped to [0, 1]. Isolated words make up most of TORGO, and for them this loss is simply 0 (correct) or 1 (wrong).

### 3.3 Calibrated abstention

Two calibration methods are compared, because they guarantee different things.

| Method | What it controls | Form of the guarantee |
| --- | --- | --- |
| Conformal Risk Control (CRC) | Error averaged over all utterances, abstentions counting as zero | In expectation |
| Learn-then-Test (LTT) | Error on accepted utterances only | With probability at least 1 − δ |

LTT answers RQ3 directly, since the user only sees accepted transcripts. Its guarantee reads

$$\Pr\left(\mathbb{E}\left[\text{loss} \mid \text{accepted}\right] \le \alpha\right) \ge 1 - \delta$$

Both methods assume that calibration and test data are exchangeable. Across different speakers this is only approximately true. Measuring how far the guarantee drifts on held-out speakers is part of the study, not a footnote.

## 4. Experimental setup

### 4.1 Data

TORGO ([Rudzicz et al., 2012](https://www.cs.toronto.edu/~complingweb/data/TORGO/torgo.html)) contains 8 speakers with dysarthria caused by cerebral palsy or ALS, and 7 control speakers. This project uses the Hugging Face mirror `abnerh/TORGO-database` (short words and restricted sentences only). Audio is never redistributed in this repository.

| | Dysarthric | Control |
| --- | --- | --- |
| Speakers | 8 | 7 |
| Utterances, head-mounted microphone | 2,820 | 5,035 |
| Hours, head-mounted microphone | 2.87 | 3.65 |
| Share of isolated words, both microphones | 76 % | 74 % |

Severity labels come from the mirror. F01, M01, M02 and M04 are severe, M05 is moderate to severe, F03 is moderate, F04 and M03 are mild. Only the head-mounted microphone is kept, since the same utterance often exists for both microphones.

**Prompt leakage.** TORGO speakers read the same prompts. For speaker M04, 99 % of utterances have a text that other speakers also recorded. A model fine-tuned on the other speakers has therefore seen almost every test sentence. Zero-shot results are unaffected. Fine-tuned results are reported twice, with speaker-disjoint splits (comparable to prior work) and with speaker- and text-disjoint splits.

### 4.2 Evaluation protocol

Leave-one-speaker-out over the 8 dysarthric speakers. In each round, one speaker is the test speaker and has never been seen when the threshold is set.

| Setting | Training | Calibration | Test |
| --- | --- | --- | --- |
| Zero-shot | none | the 7 other dysarthric speakers | 1 dysarthric speaker |
| LoRA | 5 dysarthric speakers and all controls | 2 dysarthric speakers | 1 dysarthric speaker |

The Learn-then-Test threshold grid is fixed from control speakers, which are never used for calibration.

### 4.3 Models

- **Whisper Small, zero-shot.** Beam search with 5 beams, plus 5 sampled decodes at temperature 0.7 for the agreement signal. Token probabilities and entropies come from a teacher-forced pass on the final hypothesis.
- **Whisper Small + LoRA** on the decoder. This baseline is **reproduced** from prior work and is not a contribution of this project.

## 5. Results

No result yet. The zero-shot run on the dysarthric speakers is in progress.

| Setting | WER, dysarthric | WER, control | Best signal | AURC | Coverage at α = 0.1 |
| --- | --- | --- | --- | --- | --- |
| Zero-shot | — | — | — | — | — |
| LoRA, speaker-disjoint | — | — | — | — | — |
| LoRA, speaker- and text-disjoint | — | — | — | — | — |

## 6. Contributions and status

| Part | Origin | Status |
| --- | --- | --- |
| Data pipeline, speaker-disjoint splits, prompt-leakage analysis | This project | Done |
| Evaluation code (risk-coverage, AURC, CRC, LTT) with unit tests | This project | Done |
| Whisper zero-shot with token-level signals | Baseline | In progress |
| Comparison of output-level confidence signals | This project | Planned |
| Cross-attention and probing signals | This project | Planned |
| Calibrated abstention across speakers | This project | Planned |
| Whisper + LoRA | Reproduced from prior work | Planned |

## 7. Limitations

- Eight dysarthric speakers is few, and each leave-one-speaker-out round tests a single person.
- Exchangeability between speakers is an assumption, not a fact, so the guarantee is approximate.
- TORGO covers cerebral palsy and ALS only. Other causes of dysarthria (stroke, Parkinson's disease, head and neck cancer) may behave differently.
- Most utterances are isolated words, which makes the loss nearly binary.
- Results use a third-party mirror of TORGO, not the official release.

## 8. Reproducing

```bash
pip install -e ".[asr,analysis,dev]"
pytest
python scripts/make_splits.py
python scripts/run_zero_shot.py --config configs/zero_shot.yaml \
  --speakers F01 F03 F04 M01 M02 M03 M04 M05 --out-name dysarthric
python scripts/run_zero_shot.py --config configs/zero_shot.yaml \
  --speakers FC01 FC02 FC03 MC01 MC02 MC03 MC04 --out-name control
```

Runs on CUDA, Apple Silicon (MPS) or CPU. The device is picked automatically.

## 9. Repository layout

```
configs/                 experiment configs
docs/                    data access notes
notebooks/               exploration and analysis (committed without outputs)
scripts/                 entry points
splits/                  speaker-disjoint folds (speaker IDs only)
src/abstain_asr/
  data/                  TORGO manifest and splits
  metrics.py             utterance WER and CER
  confidence.py          confidence signals
  selective.py           risk-coverage curves, AURC
  conformal.py           CRC and Learn-then-Test
  transcribe.py          Whisper decoding with token-level outputs
  train.py               LoRA fine-tuning
tests/                   unit tests
```

## References

<!-- Double-check venues and years before the final version. -->

- Radford et al. *Robust Speech Recognition via Large-Scale Weak Supervision.* ICML 2023. (Whisper)
- Rudzicz, Namasivayam and Wolff. *The TORGO database of acoustic and articulatory speech from speakers with dysarthria.* Language Resources and Evaluation 46(4), 2012.
- Geifman and El-Yaniv. *Selective Classification for Deep Neural Networks.* NeurIPS 2017.
- Angelopoulos, Bates, Candès, Jordan and Lei. *Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control.* 2021.
- Angelopoulos, Bates, Fisch, Lei and Schuster. *Conformal Risk Control.* ICLR 2024.
- Kuhn, Gal and Farquhar. *Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation.* ICLR 2023.
- Azaria and Mitchell. *The Internal State of an LLM Knows When It's Lying.* Findings of EMNLP 2023.
- Kossen et al. *Semantic Entropy Probes: Robust and Cheap Hallucination Detection in LLMs.* 2024.
- Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.
