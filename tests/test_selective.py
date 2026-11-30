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


def test_ties_do_not_depend_on_data_order():
    # All scores tied, the curve must be flat at the mean loss whatever the order.
    losses = np.array([1.0, 1.0, 0.0, 0.0])
    rc = risk_coverage_curve(np.zeros(4), losses)
    np.testing.assert_allclose(rc.risk, [0.5, 0.5, 0.5, 0.5])
    rc_reversed = risk_coverage_curve(np.zeros(4), losses[::-1])
    np.testing.assert_allclose(rc.risk, rc_reversed.risk)


def test_partial_ties():
    # One confident correct utterance, then a tie group of one correct and one wrong.
    rc = risk_coverage_curve(np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    np.testing.assert_allclose(rc.risk, [0.0, 0.25, 1 / 3])
