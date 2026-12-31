import argparse, json, sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
import torch, joblib
from scipy.special import logit
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from data import load, features, ID
from neural import fit, predict
from decision import metrics, report, uncertainty_intervals


def logits(p):
    return logit(p.clip(1e-6, 1 - 1e-6)).reshape(-1, 1)


def calibrate(cal, samples):
    p = cal.predict_proba(logits(samples.mean(0)))[:, 1]
    spread = cal.predict_proba(logits(samples))[:, 1].reshape(samples.shape).std(0)
    return p, spread


def split(y):
    def cut(ids, size):
        return train_test_split(ids, test_size=size, random_state=42, stratify=y[ids])

    work, test = cut(np.arange(len(y)), 0.15)
    work, cal = cut(work, 15 / 85)
    tr, val = cut(work, 1 / 7)
    return tr, val, cal, test


def run(raw=None, epochs=20, out="run", track=False):
    torch.set_num_threads(2)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Choose a fresh output folder")
    a = load(raw)
    if set(a.TARGET.unique()) != {0, 1} or a.TARGET.value_counts().min() < 20:
        raise ValueError("Need binary labels and at least 20 per class")
    x, H = features(a)
    y = a.TARGET.to_numpy(dtype=int)
    tr, val, ca, te = split(y)
    labels = np.empty(len(y), dtype=object)
    for name, i in zip(
        ["train", "validation", "calibration", "test"], [tr, val, ca, te]
    ):
        labels[i] = name
    pd.DataFrame({ID: a[ID], "partition": labels}).to_csv(
        out / "splits.csv", index=False
    )
    with sqlite3.connect(":memory:") as db:
        pd.DataFrame(dict(partition=labels, event=y, credit_limit=a.LIMIT_BAL)).to_sql(
            "apps", db, index=False
        )
        pd.read_sql_query(
            "SELECT partition, COUNT(*) AS n, AVG(event) AS event_rate, AVG(credit_limit) AS mean_limit FROM apps GROUP BY partition",
            db,
        ).to_csv(out / "summary.csv", index=False)
    x.iloc[tr].describe().T.assign(missing=x.iloc[tr].isna().mean()).to_csv(
        out / "features.csv"
    )
    prep = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        StandardScaler(),
    )
    prep.fit(x.iloc[tr])
    X = prep.transform(x).astype("float32")
    joblib.dump(prep, out / "prep.joblib")
    rows = []
    curves = []
    scores = {}
    from search import tune, prob, tree, stack_input

    Z = x.to_numpy()
    hp, stack = tune(Z[tr], y[tr], out)
    joblib.dump(stack, out / "Stack.joblib")
    idx = np.r_[val, ca, te]
    samples_by_model = {}
    base = {}
    for name in ("LightGBM", "XGBoost", "CatBoost"):
        m = tree(name, hp[name]).fit(Z[tr], y[tr])
        joblib.dump(m, out / (name + ".joblib"))
        base[name] = prob(m, Z[idx])
        samples_by_model[name] = base[name][None, :]
        if name == "LightGBM":
            shap = m.booster_.predict(Z[te[:3000]], pred_contrib=True, num_threads=2)[
                :, :-1
            ]
            pd.DataFrame(
                dict(feature=x.columns, mean_abs_shap=abs(shap).mean(0))
            ).sort_values("mean_abs_shap", ascending=False).to_csv(
                out / "shap.csv", index=False
            )
    samples_by_model["Stack"] = stack.predict_proba(stack_input(base))[:, 1][None, :]
    logistic = LogisticRegression(max_iter=1000).fit(X[tr], y[tr])
    joblib.dump(logistic, out / "Logistic.joblib")
    samples_by_model["Logistic"] = logistic.predict_proba(X[idx])[:, 1][None, :]
    # Reserve a training-only slice for neural early stopping.
    sub, stop = train_test_split(tr, test_size=0.12, stratify=y[tr], random_state=73)
    for name in ["ANN", "LSTM", "GRU", "Hybrid"]:
        print("Training", name, flush=True)
        net, trace = fit(name, X, H, y, sub, stop, epochs)
        torch.save(net.state_dict(), out / (name + ".pt"))
        pd.DataFrame(dict(validation_loss=trace)).to_csv(
            out / (name + "_training.csv"), index=False
        )
        samples_by_model[name] = predict(
            net,
            torch.from_numpy(X[idx]),
            torch.from_numpy(H[idx]),
            30 if name == "Hybrid" else 1,
        )
    val_table = pd.DataFrame(
        [
            dict(model=name, **metrics(y[val], draws[:, : len(val)].mean(0)))
            for name, draws in samples_by_model.items()
        ]
    ).sort_values("average_precision", ascending=False)
    winner = val_table.iloc[0].model
    val_table.to_csv(out / "validation.csv", index=False)
    print("Validation selection", winner, flush=True)
    for name, draws in samples_by_model.items():
        samples = draws[:, len(val) :]
        cal = LogisticRegression(C=10).fit(logits(samples[:, : len(ca)].mean(0)), y[ca])
        joblib.dump(cal, out / (name + "_cal.joblib"))
        raw_test = samples[:, len(ca) :]
        p, sd = calibrate(cal, raw_test)
        if name == "Hybrid":
            hybrid_sd = sd
        scores[name] = p
        for stage, prob in [("raw", raw_test.mean(0)), ("calibrated", p)]:
            rows.append(dict(model=name, stage=stage, **metrics(y[te], prob)))
            bins = (
                pd.DataFrame(dict(p=prob, y=y[te]))
                .groupby(pd.qcut(prob, 10, duplicates="drop"), observed=True)
                .agg(predicted=("p", "mean"), observed=("y", "mean"), n=("p", "size"))
                .reset_index(drop=True)
            )
            curves.append(bins.assign(model=name, stage=stage))
    table = pd.DataFrame(rows)
    table.to_csv(out / "metrics.csv", index=False)
    pd.concat(curves).to_csv(out / "calibration.csv", index=False)
    df = pd.DataFrame(
        dict(
            target=y[te],
            p=scores["Hybrid"],
            sd=hybrid_sd,
            tree=scores["LightGBM"],
            chosen=scores[winner],
            exposure=a.BILL_AMT1.clip(lower=0).values[te],
            gender=a.SEX.map({1: "Male", 2: "Female"}).values[te],
            age_band=pd.cut(
                a.AGE.values[te],
                [0, 30, 50, 200],
                labels=["<=30", "31-50", ">50"],
            ).astype(str),
            prior_delay=x.delay_months.values[te] > 0,
        )
    )
    df.to_csv(out / "evaluation.csv", index=False)
    pd.DataFrame(scores).to_csv(out / "scores.csv", index=False)
    pd.DataFrame({"ID": a.ID.values[te]}).to_csv(out / "test_order.csv", index=False)
    report(df, out)
    uncertainty_intervals(df, out)
    meta = dict(
        source="UCI Taiwan • credit card default",
        rows=len(a),
        epochs=epochs,
        seed=42,
        width=X.shape[1],
        draws=30,
        winner=winner,
    )
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    print(meta, table.round(4).to_string(index=False), sep="\n")
    if track:
        import mlflow

        mlflow.set_tracking_uri("sqlite:///" + str((out / "tracking.db").resolve()))
        with mlflow.start_run():
            mlflow.log_params(meta)
            for row in rows:
                mlflow.log_metrics(
                    {
                        row["model"] + "_" + row["stage"] + "_" + k: float(row[k])
                        for k in ["auc", "average_precision", "brier", "log_loss"]
                    }
                )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--out", default="run")
    parser.add_argument("--track", action="store_true")
    run(**vars(parser.parse_args()))
