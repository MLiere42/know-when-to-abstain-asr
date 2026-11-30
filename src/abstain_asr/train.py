"""LoRA fine-tuning of Whisper Small on the training speakers of one fold.

This is the reproduced baseline, not the contribution. Week 1.
"""

from __future__ import annotations


def train_fold(cfg: dict, fold) -> str:
    """Train on fold.train and return the path of the saved adapter."""
    raise NotImplementedError
