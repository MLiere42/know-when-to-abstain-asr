"""Write the leave-one-speaker-out folds to splits/loso.json (speaker IDs only)."""

import argparse
import json
from pathlib import Path

from abstain_asr.config import load_config
from abstain_asr.data.splits import loso_folds
from abstain_asr.data.torgo import CONTROL, DYSARTHRIC


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--out", default="splits/loso.json")
    args = p.parse_args()

    cfg = load_config(args.config)["splits"]
    folds = loso_folds(
        DYSARTHRIC,
        CONTROL,
        n_calibration=cfg["n_calibration_speakers"],
        controls_in_train=cfg["controls_in_train"],
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([f.to_dict() for f in folds], indent=2))
    print(f"wrote {len(folds)} folds to {out}")


if __name__ == "__main__":
    main()
