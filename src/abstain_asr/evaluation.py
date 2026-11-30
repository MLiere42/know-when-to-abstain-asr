"""Shared evaluation helpers used by the analysis notebooks.

Conventions. A confidence score is higher when the model looks more certain. The loss is
the per-utterance WER capped at 1. A frame passed to these functions has one row per utterance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .confidence import (
    decode_agreement,
    length_plausibility,
    mean_logprob,
    min_logprob,
    neg_mean_entropy,
    neg_repetition,
)
from .selective import oracle_aurc, risk_coverage_curve

MAX_PLAUSIBLE_WORDS_PER_SECOND = 4.0


def add_labels(predictions: pd.DataFrame) -> pd.DataFrame:
    """Columns every analysis needs, computed from the saved predictions."""
    labelled = predictions.copy()
    labelled["wer_capped"] = labelled["wer"].clip(upper=1.0)
    labelled["is_correct"] = labelled["wer"] == 0
    labelled["utterance_type"] = np.where(labelled["n_words"] > 1, "sentence", "word")
    return labelled


def output_confidence_scores(predictions: pd.DataFrame) -> pd.DataFrame:
    """The seven output-level confidence scores of step 4, one column each (prefix conf_)."""

    def scores_for(utterance):
        return {
            "conf_mean_token_logprob": mean_logprob(utterance["token_logprobs"]),
            "conf_worst_token_logprob": min_logprob(utterance["token_logprobs"]),
            "conf_low_entropy": neg_mean_entropy(utterance["token_entropies"]),
            "conf_sample_agreement": decode_agreement(utterance["hyp"], list(utterance["samples"])),
            "conf_no_repetition": neg_repetition(utterance["hyp"]),
            "conf_plausible_length": length_plausibility(
                utterance["hyp"], utterance["duration_s"], max_wps=MAX_PLAUSIBLE_WORDS_PER_SECOND
            ),
            "conf_end_of_text_logprob": utterance["eot_logprob"],
        }

    rows = [scores_for(utterance) for _, utterance in predictions.iterrows()]
    return pd.DataFrame(rows, index=predictions.index)


def auroc(confidence, is_correct) -> float:
    """Probability that a random correct utterance has a higher confidence than a random
    wrong one, ties counting for half. 0.5 is chance, 1 is perfect."""
    ranks = pd.Series(np.asarray(confidence, dtype=float)).rank(method="average").to_numpy()
    is_correct = np.asarray(is_correct, dtype=bool)
    n_correct = is_correct.sum()
    n_wrong = len(is_correct) - n_correct
    if n_correct == 0 or n_wrong == 0:
        return float("nan")
    return float((ranks[is_correct].sum() - n_correct * (n_correct + 1) / 2) / (n_correct * n_wrong))


def risk_at_coverage(curve, target_coverage: float) -> float:
    """Selective risk read on a risk-coverage curve when keeping target_coverage of the data."""
    index = int(np.ceil(target_coverage * len(curve.risk))) - 1
    return float(curve.risk[index])


def compare_scores(group: pd.DataFrame, score_columns: list[str], loss_column: str = "wer_capped") -> pd.DataFrame:
    """One row per score with AUROC, AURC, E-AURC and risk at 20 % and 50 % coverage,
    plus two reference rows, (oracle) and (no abstention)."""
    group_loss = group[loss_column].to_numpy()
    is_correct = group_loss == 0
    best_possible = oracle_aurc(group_loss)
    results = {}
    for column in score_columns:
        curve = risk_coverage_curve(group[column].to_numpy(), group_loss)
        area = float(curve.risk.mean())
        results[column] = {
            "auroc": auroc(group[column], is_correct),
            "aurc": area,
            "e_aurc": area - best_possible,
            "risk_at_20pct": risk_at_coverage(curve, 0.20),
            "risk_at_50pct": risk_at_coverage(curve, 0.50),
        }
    no_sorting = float(group_loss.mean())
    results["(oracle)"] = {"auroc": 1.0, "aurc": best_possible, "e_aurc": 0.0,
                           "risk_at_20pct": np.nan, "risk_at_50pct": np.nan}
    results["(no abstention)"] = {"auroc": 0.5, "aurc": no_sorting, "e_aurc": no_sorting - best_possible,
                                  "risk_at_20pct": no_sorting, "risk_at_50pct": no_sorting}
    return pd.DataFrame(results).T.sort_values("aurc")


def share_of_gap_closed(e_aurc_table: pd.DataFrame) -> pd.DataFrame:
    """Share of the gap between no sorting and perfect sorting recovered by each score.
    Input has one row per score (with the two reference rows) and one column per group."""
    no_sorting = e_aurc_table.loc["(no abstention)"]
    return (1 - e_aurc_table / no_sorting).drop(["(oracle)", "(no abstention)"])


LOOP_REPETITION_THRESHOLD = -0.2  # conf_no_repetition below this = more than 20 % repeated bigrams
CLOSE_ERROR_MAX_CER = 0.5         # fewer than one wrong character in two
ERROR_FAMILY_ORDER = ["correct", "close_error", "unrelated_output", "loop"]


def error_family(is_correct: bool, no_repetition: float, cer: float) -> str:
    """Simple character-based family of an utterance. Homophones such as know / no fall
    into unrelated_output, so the shares are approximate."""
    if is_correct:
        return "correct"
    if no_repetition < LOOP_REPETITION_THRESHOLD:
        return "loop"
    if cer < CLOSE_ERROR_MAX_CER:
        return "close_error"
    return "unrelated_output"


def add_error_families(utterances: pd.DataFrame) -> pd.Series:
    """Error family of every utterance. Needs is_correct, conf_no_repetition and cer."""
    return pd.Series(
        [
            error_family(correct, repetition, cer)
            for correct, repetition, cer in zip(
                utterances["is_correct"], utterances["conf_no_repetition"], utterances["cer"]
            )
        ],
        index=utterances.index,
        name="error_family",
    )


def paired_bootstrap_aurc(
    utterances: pd.DataFrame,
    score_columns: list[str],
    reference_column: str,
    resample_by: str = "utterance",
    n_resamples: int = 1000,
    seed: int = 0,
    loss_column: str = "wer_capped",
    speaker_column: str = "speaker",
) -> pd.DataFrame:
    """Paired bootstrap of the AURC gap between each score and a reference score.

    resample_by="utterance" draws utterances with replacement. resample_by="speaker" draws
    speakers with replacement and keeps all their utterances, which accounts for utterances
    of the same person being alike. Every score is evaluated on the same resample, so the gap
    is paired. A positive gap means the score has a lower AURC than the reference (better).
    """
    from .selective import aurc

    random_generator = np.random.default_rng(seed)
    loss = utterances[loss_column].to_numpy()
    scores = {column: utterances[column].to_numpy() for column in score_columns + [reference_column]}
    n_utterances = len(utterances)
    speakers = utterances[speaker_column].to_numpy()
    speaker_names = np.unique(speakers)
    rows_by_speaker = {name: np.flatnonzero(speakers == name) for name in speaker_names}

    def draw_rows():
        if resample_by == "utterance":
            return random_generator.integers(0, n_utterances, size=n_utterances)
        if resample_by == "speaker":
            drawn = random_generator.choice(speaker_names, size=len(speaker_names), replace=True)
            return np.concatenate([rows_by_speaker[name] for name in drawn])
        raise ValueError(f"resample_by must be 'utterance' or 'speaker', not {resample_by!r}")

    gaps = {column: [] for column in score_columns}
    for _ in range(n_resamples):
        rows = draw_rows()
        reference_aurc = aurc(scores[reference_column][rows], loss[rows])
        for column in score_columns:
            gaps[column].append(reference_aurc - aurc(scores[column][rows], loss[rows]))

    summary = {}
    for column, values in gaps.items():
        values = np.asarray(values)
        summary[column] = {
            "aurc_gain_median": float(np.median(values)),
            "aurc_gain_low_95": float(np.quantile(values, 0.025)),
            "aurc_gain_high_95": float(np.quantile(values, 0.975)),
            "share_better_than_reference": float((values > 0).mean()),
        }
    return pd.DataFrame(summary).T
