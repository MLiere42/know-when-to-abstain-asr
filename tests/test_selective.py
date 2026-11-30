import numpy as np

from abstain_asr.selective import aurc, excess_aurc, oracle_aurc, risk_coverage_curve


def test_curve_shapes_and_values():
    scores = np.array([0.9, 0.1, 0.5])
    losses = np.array([0.0, 1.0, 0.5])
    rc = risk_coverage_curve(scores, losses)
    np.testing.assert_allclose(rc.coverage, [1 / 3, 2 / 3, 1.0])
    np.testing.assert_allclose(rc.risk, [0.0, 0.25, 0.5])


def test_oracle_is_lower_bound():
    rng = np.random.default_rng(0)
    losses = rng.uniform(size=200)
    scores = rng.normal(size=200)
    assert oracle_aurc(losses) <= aurc(scores, losses) + 1e-12
    assert excess_aurc(-losses, losses) == 0.0


def test_informative_score_beats_random():
    rng = np.random.default_rng(1)
    losses = rng.uniform(size=500)
    good = -losses + rng.normal(scale=0.1, size=500)
    rand = rng.normal(size=500)
    assert aurc(good, losses) < aurc(rand, losses)
