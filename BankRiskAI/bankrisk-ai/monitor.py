"""Compare feature availability and mean shifts to a training reference."""

import argparse
from pathlib import Path
import pandas as pd
from data import load, features


def drift(root, x):
    ref = pd.read_csv(Path(root) / "features.csv", index_col=0)
    result = pd.DataFrame(
        {
            "missing_change": x.isna().mean() - ref.missing,
            "std_mean_shift": (x.mean() - ref["mean"])
            / ref["std"].replace(0, float("nan")),
        }
    )
    result["check"] = (
        (result.missing_change.abs() > 0.05)
        | (result.std_mean_shift.abs() > 0.3)
        | result.std_mean_shift.isna()
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("raw")
    args = parser.parse_args()
    print(drift(args.root, features(pd.read_csv(args.raw))[0]).round(4))
