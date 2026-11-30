"""Text normalization for WER, based on Whisper's English normalizer.

The basic normalizer in metrics.py only lowercases and strips punctuation, so it counts
"he's" vs "he is" or "93" vs "ninety three" as errors. Whisper's English normalizer maps
contractions, spelled-out numbers and British spellings to a common form. It is also the
normalizer used by most papers that report Whisper WER, which makes numbers comparable.
"""

from __future__ import annotations

import re
from functools import lru_cache

# TORGO writes some numbers as one glued word ("ninetythree"), which no normalizer parses.
_TENS = "twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety"
_UNITS = "one|two|three|four|five|six|seven|eight|nine"
_GLUED_NUMBER = re.compile(rf"\b({_TENS})({_UNITS})\b", re.IGNORECASE)


def split_glued_numbers(text: str) -> str:
    """'ninetythree' -> 'ninety three', so that the number normalizer can turn it into 93."""
    return _GLUED_NUMBER.sub(r"\1 \2", text)


@lru_cache(maxsize=1)
def _english_normalizer(model_name: str = "openai/whisper-small"):
    """Load Whisper's English normalizer once. Needs transformers and the tokenizer files."""
    from transformers import WhisperTokenizer

    tokenizer = WhisperTokenizer.from_pretrained(model_name)
    return tokenizer.normalize


def drop_punctuation_tokens(text: str) -> str:
    """Remove "words" with no letter or digit, such as the lone "." that Whisper's normalizer
    leaves behind for an ellipsis ("And..." -> "and ."), which would count as an insertion."""
    return " ".join(word for word in text.split() if any(c.isalnum() for c in word))


def whisper_normalize(text: str) -> str:
    """Normalize a transcript the way Whisper evaluations do, plus two fixes for TORGO."""
    return drop_punctuation_tokens(_english_normalizer()(split_glued_numbers(text)))
