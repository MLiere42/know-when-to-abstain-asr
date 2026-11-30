import pytest

from abstain_asr.data.torgo import parse_filename


def test_parse_filename():
    d = parse_filename("FC01_1_arrayMic_0066.wav")
    assert d == {"speaker": "FC01", "session": 1, "mic": "arrayMic", "utt": "0066"}
    assert parse_filename("some/dir/M04_2_headMic_0101.wav")["speaker"] == "M04"


def test_parse_filename_rejects_unknown_format():
    with pytest.raises(ValueError):
        parse_filename("F01_Session1_0033.wav")
