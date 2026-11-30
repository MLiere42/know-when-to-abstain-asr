import pytest

from abstain_asr.text_norm import drop_punctuation_tokens, split_glued_numbers


def test_split_glued_numbers():
    assert split_glued_numbers("he is nearly ninetythree years old") == "he is nearly ninety three years old"
    assert split_glued_numbers("Twentyfive") == "Twenty five"
    assert split_glued_numbers("ninety three") == "ninety three"
    assert split_glued_numbers("network") == "network"


def test_whisper_normalize_contractions_and_numbers():
    pytest.importorskip("transformers")
    from abstain_asr.text_norm import whisper_normalize

    assert whisper_normalize("Well, he's nearly 93 years old.") == whisper_normalize(
        "Well he is nearly ninetythree years old"
    )
    assert whisper_normalize("I'm willing") == whisper_normalize("I am willing")


def test_drop_punctuation_tokens():
    assert drop_punctuation_tokens("and .") == "and"
    assert drop_punctuation_tokens("it was only . ") == "it was only"
    assert drop_punctuation_tokens("3.5 percent") == "3.5 percent"
    assert drop_punctuation_tokens(" . ") == ""
