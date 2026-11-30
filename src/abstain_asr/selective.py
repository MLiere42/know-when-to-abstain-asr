"""Selective prediction, risk-coverage curves and AURC.

Convention. `scores` are confidence scores (higher is more confident) and `losses` are
per-utterance losses (for example WER clipped to [0, 1]). Accepting the k most confident
utterances gives coverage k / n and selective risk equal to their mean loss.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RiskCoverage:
    coverage: np.ndarray    # k / n for k = 1..n
    risk: np.ndarray        # mean loss of the k most confident utterances
    thresholds: np.ndarray  # score of the k-th most confident utterance


def risk_coverage_curve(scores, losses) -> RiskCoverage:
    s = np.asarray(scores, dtype=float)
    l = np.asarray(losses, dtype=float)
    if s.shape != l.shape or s.ndim != 1 or s.size == 0:
        raise ValueError("scores and losses must be non-empty 1-D arrays of equal length")
    order = np.argsort(-s, kind="stable")
    s_sorted, l_sorted = s[order], l[order]

    # Utterances with the same score cannot be ordered among themselves. Replacing each loss
    # by the mean loss of its tie group gives the expected curve under random tie-breaking.
    # Without this, ties follow the file order and the curve reflects how the data is sorted.
    new_group = np.r_[True, s_sorted[1:] != s_sorted[:-1]]
    group_id = np.cumsum(new_group) - 1
    group_mean = np.bincount(group_id, weights=l_sorted) / np.bincount(group_id)
    cum = np.cumsum(group_mean[group_id])

    k = np.arange(1, s.size + 1)
    return RiskCoverage(coverage=k / s.size, risk=cum / k, thresholds=s_sorted)


def aurc(scores, losses) -> float:
    """Area under the risk-coverage curve, mean of the selective risks over k = 1..n."""
    return float(risk_coverage_curve(scores, losses).risk.mean())


def oracle_aurc(losses) -> float:
    """AURC of an oracle that ranks utterances by their true loss."""
    l = np.asarray(losses, dtype=float)
    return aurc(-l, l)


def excess_aurc(scores, losses) -> float:
    """E-AURC, AURC minus the oracle AURC. Removes the effect of the base error rate."""
    return aurc(scores, losses) - oracle_aurc(losses)


def selective_metrics(scores, losses, threshold: float) -> dict[str, float]:
    """Coverage and selective risk when accepting utterances with score >= threshold."""
    s = np.asarray(scores, dtype=float)
    l = np.asarray(losses, dtype=float)
    accept = s >= threshold
    n_acc = int(accept.sum())
    return {
        "threshold": float(threshold),
        "n": int(s.size),
        "n_accepted": n_acc,
        "coverage": n_acc / s.size if s.size else 0.0,
        "selective_risk": float(l[accept].mean()) if n_acc else 0.0,
        "risk_mass": float((l * accept).mean()) if s.size else 0.0,
    }
