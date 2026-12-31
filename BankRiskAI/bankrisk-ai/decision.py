import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
)


def metrics(y, p):
    return dict(
        auc=roc_auc_score(y, p),
        average_precision=average_precision_score(y, p),
        brier=brier_score_loss(y, p),
        log_loss=log_loss(y, p),
        mean_score=p.mean(),
    )


def select(score, k):
    chosen = np.zeros(len(score), bool)
    if k:
        chosen[np.argsort(-score, kind="stable")[:k]] = True
    return chosen


def compare(df, capacity=0.1, lgd=0.45, eff=0.3, cost=100):
    y, p, s, e = [df[c].to_numpy() for c in ["target", "p", "sd", "exposure"]]
    k = int(np.floor(capacity * len(y) + 1e-9))
    loss = y * e * lgd
    rows = []
    masks = {}
    for name, priority in [
        ("Random", np.random.default_rng(42).random(len(y))),
        ("Selected risk", df.chosen.to_numpy()),
        ("Selected loss", df.chosen.to_numpy() * e),
        ("Hybrid risk", p),
        ("LightGBM risk", df.tree.to_numpy()),
        ("Uncertainty", s),
        ("Expected loss", p * e),
        ("Hybrid + uncertainty", (p + s) * e),
        ("LightGBM loss", df.tree.to_numpy() * e),
    ]:
        sel = select(priority, k)
        masks[name] = sel
        rows.append(
            dict(
                policy=name,
                reviews=k,
                events=y[sel].sum(),
                precision=y[sel].mean() if k else np.nan,
                recall=y[sel].sum() / max(1, y.sum()),
                retained_brier=np.mean((p[~sel] - y[~sel]) ** 2),
                simulated_net=loss[sel].sum() * eff - k * cost,
            )
        )
    return pd.DataFrame(rows), masks


def report(df, out):
    rows, masks = compare(df)
    rows.to_csv(out / "policies.csv", index=False)
    # Resample cases and rebuild both queues at fixed capacity.
    e, p, sd, y = [df[c].to_numpy() for c in ["exposure", "p", "sd", "target"]]

    def delta(i):
        k = len(i) // 10
        loss = y[i] * e[i] * 0.45 * 0.3
        gain = lambda score: loss[np.argpartition(score, -k)[-k:]].sum() if k else 0
        return gain((p[i] + sd[i]) * e[i]) - gain(p[i] * e[i])

    rng = np.random.default_rng(42)
    draws = [delta(rng.integers(len(y), size=len(y))) for _ in range(500)]
    pd.DataFrame(
        [
            dict(
                delta=delta(np.arange(len(y))),
                low=np.percentile(draws, 2.5),
                high=np.percentile(draws, 97.5),
            )
        ]
    ).to_csv(out / "difference.csv", index=False)
    audit = []
    for key in ["gender", "age_band", "prior_delay"]:
        for group, part in df.groupby(key):
            sel = masks["Selected risk"][part.index]
            y = part.target.to_numpy()
            audit.append(
                dict(
                    attribute=key,
                    group=group,
                    n=len(part),
                    events=y.sum(),
                    observed=y.mean(),
                    predicted=part.chosen.mean(),
                    review_rate=sel.mean(),
                    tpr=sel[y == 1].mean() if y.sum() else np.nan,
                    fpr=sel[y == 0].mean() if (1 - y).sum() else np.nan,
                )
            )
    pd.DataFrame(audit).to_csv(out / "groups.csv", index=False)
    pd.DataFrame(
        [
            dict(
                odds_multiplier=m,
                lgd=g,
                estimated_loss=(
                    expit(logit(df.chosen.clip(1e-8, 1 - 1e-8)) + np.log(m))
                    * df.exposure
                    * g
                ).sum(),
            )
            for m, g in [(1, 0.45), (1.5, 0.55), (2, 0.65)]
        ]
    ).to_csv(out / "stress.csv", index=False)


def uncertainty_intervals(df, out):
    """Paired resampling conditional on the fitted models and selected split."""
    y = df.target.to_numpy()
    selected = df.chosen.to_numpy()
    hybrid = df.p.to_numpy()

    def summarize(i):
        a, b = selected[i], hybrid[i]
        target = y[i]
        k = len(i) // 10
        precision = lambda z: target[select(z, k)].mean()
        ap = average_precision_score(target, a)
        return [
            roc_auc_score(target, a),
            ap,
            precision(a),
            ap - average_precision_score(target, b),
            precision(a) - precision(b),
        ]

    rng = np.random.default_rng(709)
    values = np.array(
        [summarize(rng.integers(len(y), size=len(y))) for _ in range(500)]
    )
    pd.DataFrame(
        dict(
            metric=[
                "ROC AUC",
                "Average precision",
                "Precision at 10%",
                "AP minus hybrid",
                "Precision at 10% minus hybrid",
            ],
            estimate=summarize(np.arange(len(y))),
            low=np.quantile(values, 0.025, axis=0),
            high=np.quantile(values, 0.975, axis=0),
        )
    ).to_csv(out / "intervals.csv", index=False)
