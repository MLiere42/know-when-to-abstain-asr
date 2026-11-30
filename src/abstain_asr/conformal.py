"""Calibrated abstention.

Two procedures, which control different quantities. Keep the distinction explicit in the
README, it matters for what the guarantee actually says.

1. Conformal risk control (CRC, Angelopoulos et al., 2022). Controls the expected
   *error mass* E[loss * accept] <= alpha, marginally over a new utterance. This is not
   the error among accepted utterances, it also counts abstentions as zero loss.

2. Learn-then-Test (LTT, Angelopoulos et al., 2021). Controls the *selective risk*
   E[loss | accept] <= alpha with probability at least 1 - delta over the calibration
   draw. This is the quantity the research question asks for.

Both assume calibration and test utterances are exchangeable. With speaker-disjoint
splits this holds at best between speakers, not between utterances, so the guarantee is
approximate here. Measuring how badly it breaks on held-out speakers is part of the study.

Losses must lie in [0, B]. Use metrics.clipped to clip WER.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .selective import selective_metrics


@dataclass
class Calibration:
    threshold: float  # accept an utterance when its score >= threshold (inf means abstain on all)
    method: str
    alpha: float
    delta: float | None
    n_calibration: int
    calib_coverage: float
    calib_selective_risk: float


def _check(scores, losses, bound):
    s = np.asarray(scores, dtype=float)
    l = np.asarray(losses, dtype=float)
    if s.shape != l.shape or s.ndim != 1 or s.size == 0:
        raise ValueError("scores and losses must be non-empty 1-D arrays of equal length")
    if l.min() < 0 or l.max() > bound:
        raise ValueError(f"losses must lie in [0, {bound}], clip them first")
    return s, l


def _summary(s, l, threshold, method, alpha, delta) -> Calibration:
    m = selective_metrics(s, l, threshold)
    return Calibration(
        threshold=float(threshold),
        method=method,
        alpha=alpha,
        delta=delta,
        n_calibration=int(s.size),
        calib_coverage=m["coverage"],
        calib_selective_risk=m["selective_risk"],
    )


def crc_threshold(scores, losses, alpha: float, bound: float = 1.0) -> Calibration:
    """Smallest threshold lambda such that (n R_hat(lambda) + B) / (n + 1) <= alpha.

    R_hat(lambda) is the mean of loss * 1[score >= lambda], which is non-increasing in
    lambda, so the smallest valid lambda gives the largest coverage.
    """
    s, l = _check(scores, losses, bound)
    n = s.size
    candidates = np.append(np.unique(s), np.inf)  # ascending, inf accepts nothing
    for lam in candidates:
        r_hat = float((l * (s >= lam)).mean())
        if (n * r_hat + bound) / (n + 1) <= alpha:
            return _summary(s, l, lam, "crc", alpha, None)
    # Unreachable when n + 1 >= B / alpha, kept for small calibration sets.
    return _summary(s, l, np.inf, "crc", alpha, None)


def hoeffding_pvalue(mean_loss: float, n: int, alpha: float, bound: float = 1.0) -> float:
    """p-value for H0 selective risk > alpha, from Hoeffding's inequality."""
    if n == 0 or mean_loss >= alpha:
        return 1.0
    return float(np.exp(-2.0 * n * ((alpha - mean_loss) / bound) ** 2))


def ltt_threshold(
    scores,
    losses,
    lambdas,
    alpha: float,
    delta: float,
    bound: float = 1.0,
    correction: str = "bonferroni",
) -> Calibration:
    """Learn-then-Test on a grid of thresholds for the selective risk.

    `lambdas` must be fixed independently of the calibration data, for example quantiles of
    the scores of training speakers. Choosing the grid from the calibration set itself breaks
    the guarantee.

    correction="bonferroni" tests each lambda at level delta / m and is valid for any grid.
    correction="fixed_sequence" tests lambdas in the given order at level delta and stops at
    the first non-rejection. Order them from strict to permissive (descending), and drop
    very high thresholds that accept too few utterances, otherwise the procedure stops at once.

    Returns the smallest certified lambda (largest coverage), or inf if none is certified.
    """
    s, l = _check(scores, losses, bound)
    lambdas = np.asarray(lambdas, dtype=float)
    if lambdas.ndim != 1 or lambdas.size == 0:
        raise ValueError("lambdas must be a non-empty 1-D grid")

    def pval(lam):
        acc = s >= lam
        n_acc = int(acc.sum())
        return hoeffding_pvalue(float(l[acc].mean()) if n_acc else 1.0, n_acc, alpha, bound)

    certified = []
    if correction == "bonferroni":
        level = delta / lambdas.size
        certified = [lam for lam in lambdas if pval(lam) <= level]
    elif correction == "fixed_sequence":
        for lam in lambdas:
            if pval(lam) > delta:
                break
            certified.append(lam)
    else:
        raise ValueError(f"unknown correction {correction!r}")

    lam_hat = float(min(certified)) if certified else np.inf
    return _summary(s, l, lam_hat, f"ltt_{correction}", alpha, delta)


def evaluate(calib: Calibration, scores, losses) -> dict[str, float]:
    """Apply a calibrated threshold to test utterances and report coverage and risk."""
    out = selective_metrics(scores, losses, calib.threshold)
    out["alpha"] = calib.alpha
    out["method"] = calib.method
    out["risk_satisfied"] = (
        out["risk_mass"] <= calib.alpha
        if calib.method == "crc"
        else out["selective_risk"] <= calib.alpha
    )
    return out
