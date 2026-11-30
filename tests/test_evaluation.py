import numpy as np
import pandas as pd

from abstain_asr.evaluation import auroc, compare_scores, share_of_gap_closed


def test_auroc_extremes_and_ties():
    is_correct = np.array([True, True, False, False])
    assert auroc([4, 3, 2, 1], is_correct) == 1.0
    assert auroc([1, 2, 3, 4], is_correct) == 0.0
    assert auroc([1, 1, 1, 1], is_correct) == 0.5


def test_compare_scores_reference_rows():
    frame = pd.DataFrame({"good": [3, 2, 1, 0], "wer_capped": [0.0, 0.0, 1.0, 1.0]})
    table = compare_scores(frame, ["good"])
    assert table.loc["good", "e_aurc"] == 0.0           # perfect ranking equals the oracle
    assert table.loc["(no abstention)", "aurc"] == 0.5


def test_share_of_gap_closed():
    table = pd.DataFrame({"group": [0.0, 0.1, 0.4]}, index=["(oracle)", "score", "(no abstention)"])
    np.testing.assert_allclose(share_of_gap_closed(table).loc["score", "group"], 0.75)


def test_error_family():
    from abstain_asr.evaluation import error_family

    assert error_family(True, -0.9, 3.0) == "correct"
    assert error_family(False, -0.5, 3.0) == "loop"
    assert error_family(False, 0.0, 0.25) == "close_error"
    assert error_family(False, 0.0, 1.0) == "unrelated_output"


def test_paired_bootstrap_aurc_detects_a_clearly_better_score():
    from abstain_asr.evaluation import paired_bootstrap_aurc

    rng = np.random.default_rng(0)
    loss = rng.integers(0, 2, size=400).astype(float)
    frame = pd.DataFrame({
        "wer_capped": loss,
        "perfect": -loss,                     # ranks every error last
        "random": rng.normal(size=400),
        "speaker": rng.choice(list("ABCDEFGH"), size=400),
    })
    table = paired_bootstrap_aurc(frame, ["perfect"], "random", n_resamples=200)
    assert table.loc["perfect", "aurc_gain_low_95"] > 0
    assert table.loc["perfect", "share_better_than_reference"] == 1.0
    by_speaker = paired_bootstrap_aurc(frame, ["perfect"], "random", resample_by="speaker", n_resamples=100)
    assert by_speaker.loc["perfect", "share_better_than_reference"] == 1.0
