import pytest

from abstain_asr.data.splits import loso_folds
from abstain_asr.data.torgo import CONTROL, DYSARTHRIC


def test_loso_is_speaker_disjoint():
    folds = loso_folds(DYSARTHRIC, CONTROL, n_calibration=2)
    assert len(folds) == len(DYSARTHRIC)
    for f in folds:
        assert f.test_speaker not in f.calibration + f.train
        assert not set(f.calibration) & set(f.train)
        assert set(CONTROL) <= set(f.train)


def test_invalid_calibration_size():
    with pytest.raises(ValueError):
        loso_folds(DYSARTHRIC, CONTROL, n_calibration=len(DYSARTHRIC) - 1)
