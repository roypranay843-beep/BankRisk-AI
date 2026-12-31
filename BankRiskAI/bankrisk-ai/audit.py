"""Compute capacity curves for all candidates and TreeSHAP for tuned XGBoost."""

import argparse, joblib
from pathlib import Path
import numpy as np, pandas as pd
from xgboost import DMatrix
from data import load, features
from decision import select


def audit(root):
    root = Path(root)
    scores = pd.read_csv(root / "scores.csv")
    df = pd.read_csv(root / "evaluation.csv")
    ids = pd.read_csv(root / "test_order.csv").ID
    a = load().set_index("ID").loc[ids]
    np.testing.assert_array_equal(df.target, a.TARGET)
    x, _ = features(a)
    booster = joblib.load(root / "XGBoost.joblib").get_booster()
    matrix = DMatrix(x.values, nthread=2)
    phi = booster.predict(matrix, pred_contribs=True)
    np.testing.assert_allclose(
        phi.sum(1), booster.predict(matrix, output_margin=True), atol=1e-4
    )
    pd.DataFrame(
        dict(feature=x.columns, mean_abs_shap=np.abs(phi[:, :-1]).mean(0))
    ).sort_values("mean_abs_shap", ascending=False).to_csv(
        root / "xgb_shap.csv", index=False
    )
    result = []
    for name in scores:
        for pct in range(1, 51):
            k = len(df) * pct // 100
            chosen = select(scores[name].to_numpy(), k)
            hits = df.target[chosen].sum()
            result.append(
                dict(
                    model=name,
                    capacity=pct,
                    reviews=k,
                    defaults=hits,
                    precision=hits / k,
                    recall=hits / df.target.sum(),
                    lift=hits / k / df.target.mean(),
                )
            )
    pd.DataFrame(result).to_csv(root / "capacity.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default="run")
    audit(parser.parse_args().root)
