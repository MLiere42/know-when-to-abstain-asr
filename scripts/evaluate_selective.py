"""Risk-coverage, AURC and calibrated abstention from a predictions table.

Expected CSV columns: utt_id, speaker, ref, hyp, and one column per confidence score
named score_<name>. Calibration and test speakers are given on the command line.
"""

import argparse
import json

import numpy as np
import pandas as pd

from abstain_asr import conformal, selective
from abstain_asr.metrics import clipped, utterance_wer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("predictions")
    p.add_argument("--calib", nargs="+", required=True)
    p.add_argument("--test", nargs="+", required=True)
    p.add_argument("--train", nargs="*", default=[], help="speakers used to fix the LTT grid")
    p.add_argument("--alpha", type=float, default=0.2)
    p.add_argument("--delta", type=float, default=0.1)
    p.add_argument("--clip", type=float, default=1.0)
    args = p.parse_args()

    df = pd.read_csv(args.predictions)
    df["loss"] = clipped([utterance_wer(r, h) for r, h in zip(df.ref, df.hyp)], args.clip)
    cal, test = df[df.speaker.isin(args.calib)], df[df.speaker.isin(args.test)]
    grid_src = df[df.speaker.isin(args.train)]

    results = {}
    for col in [c for c in df.columns if c.startswith("score_")]:
        if grid_src.empty:
            raise SystemExit("--train speakers are needed to build the LTT grid")
        grid = np.quantile(grid_src[col], np.linspace(0.0, 0.95, 40))
        crc = conformal.crc_threshold(cal[col], cal.loss, args.alpha, args.clip)
        ltt = conformal.ltt_threshold(cal[col], cal.loss, grid, args.alpha, args.delta, args.clip)
        results[col] = {
            "test_aurc": selective.aurc(test[col], test.loss),
            "test_eaurc": selective.excess_aurc(test[col], test.loss),
            "crc": conformal.evaluate(crc, test[col], test.loss),
            "ltt": conformal.evaluate(ltt, test[col], test.loss),
        }
    print(json.dumps(results, indent=2, default=float))


if __name__ == "__main__":
    main()
