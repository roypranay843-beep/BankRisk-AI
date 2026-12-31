"""Recompute the selected model's results from source labels and saved scores."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from data import INPUT, load

def verify(root):
    a = load().set_index("ID")
    parts = pd.read_csv(root / "splits.csv").set_index("ID").partition
    ids = pd.read_csv(root / "test_order.csv").ID
    assert parts.index.is_unique and set(parts.index) == set(a.index)
    assert ids.is_unique and set(ids) == set(parts.index[parts == "test"])
    y = a.loc[ids, "TARGET"].to_numpy()
    val = pd.read_csv(root / "validation.csv")
    name = val.loc[val.average_precision.idxmax(), "model"]
    assert name == json.loads((root / "config.json").read_text())["winner"]
    scores = pd.read_csv(root / "scores.csv")
    assert scores.shape == (len(y), 9)
    assert scores.ge(0).all().all() and scores.le(1).all().all()
    p = scores[name].to_numpy()
    np.testing.assert_allclose(p, pd.read_csv(root / "evaluation.csv").chosen)
    train = pd.MultiIndex.from_frame(a.loc[parts.index[parts == "train"], INPUT])
    overlap = pd.MultiIndex.from_frame(a.loc[ids, INPUT]).isin(train)
    rows = []
    for label, mask in [("All test accounts", np.ones(len(y), bool)),
                        ("Exclude exact training feature matches", ~overlap)]:
        t, q = y[mask], p[mask]
        k = len(q) // 10
        ix = np.argsort(-q, kind="stable")[:k]
        hits = int(t[ix].sum())
        rows.append(dict(sample=label, model=name, accounts=len(q),
                         events=int(t.sum()), reviews=k, found=hits,
                         precision=hits / k, recall=hits / t.sum(),
                         lift=hits / k / t.mean(), auc=roc_auc_score(t, q),
                         average_precision=average_precision_score(t, q)))
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(root / "verification.csv", index=False)

if __name__ == "__main__":
    verify(Path(sys.argv[1] if len(sys.argv) > 1 else "run"))
