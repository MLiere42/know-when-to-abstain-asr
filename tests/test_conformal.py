import numpy as np

from abstain_asr import conformal


def _synthetic(n, rng):
    """Scores correlated with a bounded loss in [0, 1]."""
    latent = rng.normal(size=n)
    losses = np.clip(0.3 - 0.25 * latent + rng.normal(scale=0.15, size=n), 0, 1)
    scores = latent + rng.normal(scale=0.5, size=n)
    return scores, losses


def test_crc_controls_risk_mass_on_average():
    rng = np.random.default_rng(0)
    alpha, masses = 0.1, []
    for _ in range(300):
        s_cal, l_cal = _synthetic(200, rng)
        s_te, l_te = _synthetic(2000, rng)
        cal = conformal.crc_threshold(s_cal, l_cal, alpha)
        masses.append(conformal.evaluate(cal, s_te, l_te)["risk_mass"])
    assert np.mean(masses) <= alpha + 0.01


def test_ltt_controls_selective_risk_whp():
    rng = np.random.default_rng(1)
    alpha, delta, failures, coverages = 0.25, 0.1, 0, []
    grid_scores, _ = _synthetic(5000, rng)  # independent data to fix the grid
    grid = np.quantile(grid_scores, np.linspace(0.0, 0.95, 30))
    trials = 200
    for _ in range(trials):
        s_cal, l_cal = _synthetic(1000, rng)
        s_te, l_te = _synthetic(20000, rng)
        cal = conformal.ltt_threshold(s_cal, l_cal, grid, alpha, delta)
        res = conformal.evaluate(cal, s_te, l_te)
        failures += res["n_accepted"] > 0 and res["selective_risk"] > alpha
        coverages.append(res["coverage"])
    assert failures / trials <= delta
    assert np.mean(coverages) > 0.3  # valid but not trivially abstaining on everything


def test_ltt_abstains_when_impossible():
    s = np.linspace(0, 1, 100)
    l = np.ones(100)
    cal = conformal.ltt_threshold(s, l, np.linspace(0, 0.9, 10), alpha=0.1, delta=0.1)
    assert np.isinf(cal.threshold)
