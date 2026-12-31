"""Training-only model selection. No validation or test cases reach this module."""

import numpy as np, pandas as pd, optuna, json
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score
from sklearn.linear_model import LogisticRegression
from scipy.special import logit


def tree(name, params):
    if name == "CatBoost":
        return CatBoostClassifier(
            **params,
            thread_count=2,
            random_seed=42,
            verbose=False,
            allow_writing_files=False,
        )
    if name == "XGBoost":
        return XGBClassifier(**params, n_jobs=2, random_state=42, tree_method="hist")
    return LGBMClassifier(
        **params,
        n_jobs=2,
        random_state=42,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
    )


def params_for(name, t):
    rate = t.suggest_float("learning_rate", 0.025, 0.12, log=True)
    n = t.suggest_int("n_estimators", 100, 300, step=50)
    if name == "CatBoost":
        return dict(
            learning_rate=rate,
            n_estimators=n,
            depth=t.suggest_int("depth", 4, 7),
            l2_leaf_reg=t.suggest_float("l2_leaf_reg", 1, 15),
        )
    hp = dict(
        learning_rate=rate,
        n_estimators=n,
        reg_lambda=t.suggest_float("reg_lambda", 0.1, 15, log=True),
        colsample_bytree=t.suggest_float("colsample_bytree", 0.6, 1),
    )
    if name == "LightGBM":
        return dict(
            **hp,
            num_leaves=t.suggest_int("num_leaves", 6, 28),
            min_child_samples=t.suggest_int("min_child_samples", 25, 160),
        )
    return dict(
        **hp,
        max_depth=t.suggest_int("max_depth", 3, 6),
        min_child_weight=t.suggest_int("min_child_weight", 2, 30),
    )


def prob(model, x):
    if isinstance(model, LGBMClassifier):
        return model.booster_.predict(x, num_threads=2)
    return model.predict_proba(x)[:, 1]


def stack_input(scores):
    return logit(np.column_stack(list(scores.values())).clip(1e-6, 1 - 1e-6))


def tune(x, y, out, trials=10):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(x, y))
    best, stack, records = {}, {}, []

    def cv(name, hp, data, tag):
        oof = np.empty(len(y))
        values = []
        for i, (tr, va) in enumerate(folds):
            m = tree(name, hp).fit(data[tr], y[tr])
            oof[va] = prob(m, data[va])
            values.append(average_precision_score(y[va], oof[va]))
        records.append(
            dict(
                model=name,
                trial=tag,
                mean_ap=np.mean(values),
                sd=np.std(values),
                **{f"fold_{i+1}": v for i, v in enumerate(values)},
                params=json.dumps(hp),
            )
        )
        return np.mean(values), oof

    for name in ["LightGBM", "XGBoost", "CatBoost"]:
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=5),
        )

        def objective(t):
            hp = params_for(name, t)
            metric, oof = cv(name, hp, x, t.number)
            if name not in best or metric > best[name][0]:
                best[name] = (metric, hp)
                stack[name] = oof
            return metric

        study.optimize(objective, n_trials=trials)
        print(name, best[name], flush=True)
        pd.DataFrame(records).to_csv(out / "folds.csv", index=False)
    hp = {k: v[1] for k, v in best.items()}
    cv("LightGBM", hp["LightGBM"], x[:, :19], "raw_inputs_only")
    pd.DataFrame(records).to_csv(out / "folds.csv", index=False)
    (out / "params.json").write_text(json.dumps(hp, indent=2))
    pd.DataFrame(stack).to_csv(out / "oof.csv", index=False)
    return hp, LogisticRegression().fit(stack_input(stack), y)
