from abstain_asr.metrics import corpus_wer, normalize, utterance_cer, utterance_wer


def test_normalize():
    assert normalize("  Hello, World!  ") == "hello world"


def test_wer_basic():
    assert utterance_wer("the cat sat", "the cat sat") == 0.0
    assert utterance_wer("the cat sat", "the dog sat") == 1 / 3
    assert utterance_wer("yes", "yes yes yes yes") == 3.0  # insertions push WER above 1


def test_wer_empty_reference():
    assert utterance_wer("", "") == 0.0
    assert utterance_wer("", "hello") == 1.0


def test_cer_and_corpus():
    assert utterance_cer("abc", "abd") == 1 / 3
    assert corpus_wer(["a b", "c d"], ["a b", "c x"]) == 0.25
