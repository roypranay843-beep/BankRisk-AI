"""Private research scoring service. Arrays run from April to September."""

import os, json, joblib, torch
import pandas as pd
from pathlib import Path
from functools import lru_cache
from typing import Annotated
from fastapi import FastAPI
from pydantic import BaseModel, Field, ConfigDict
from data import features, STATUS, BILLS, PAID
from neural import Network
from train import calibrate

torch.set_num_threads(2)
app = FastAPI(
    title="BankRisk AI | Taiwan benchmark",
    description="Enter exactly six months, oldest first. Educational use only.",
)


class Account(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    limit: float = Field(ge=1, le=1e9)
    status: list[Annotated[int, Field(ge=-2, le=8)]] = Field(min_length=6, max_length=6)
    bills: list[Annotated[float, Field(ge=-1e9, le=1e9)]] = Field(
        min_length=6, max_length=6
    )
    payments: list[Annotated[float, Field(ge=0, le=1e9)]] = Field(
        min_length=6, max_length=6
    )


from search import prob, stack_input


@lru_cache
def bundle():
    root = Path(os.getenv("RUN", "run"))
    meta = json.loads((root / "config.json").read_text())
    winner = meta["winner"]
    nets = {}
    for name in {"Hybrid", winner} & {"ANN", "LSTM", "GRU", "Hybrid"}:
        model = Network(meta["width"], name)
        model.load_state_dict(
            torch.load(root / (name + ".pt"), map_location="cpu", weights_only=True)
        )
        model.train(name == "Hybrid")
        nets[name] = model
    names = {"prep", "LightGBM", "LightGBM_cal", "Hybrid_cal", winner + "_cal"}
    if winner not in nets:
        names.add(winner)
    if winner == "Stack":
        names.update(["XGBoost", "CatBoost"])
    models = {key: joblib.load(root / (key + ".joblib")) for key in names}
    return meta, nets, models


@app.get("/health")
def health():
    meta, _, _ = bundle()
    return {"status": "ready", "data": meta["source"], "selected": meta["winner"]}


@app.post("/score")
@torch.no_grad()
def score(record: Account):
    meta, nets, models = bundle()
    winner = meta["winner"]
    a = dict(zip(STATUS + BILLS + PAID, record.status + record.bills + record.payments))
    a["LIMIT_BAL"] = record.limit
    x, h = features(pd.DataFrame([a]))
    z = models["prep"].transform(x).astype("float32")

    def neural(name, n):
        return (
            nets[name](torch.tensor(z).repeat(n, 1), torch.tensor(h).repeat(n, 1, 1))
            .sigmoid()
            .numpy()
            .astype(float)[:, None]
        )

    draws = neural("Hybrid", meta["draws"])
    p, sd = calibrate(models["Hybrid_cal"], draws)

    def tree_score(key):
        return prob(models[key], x.values)

    light = tree_score("LightGBM")
    q, _ = calibrate(models["LightGBM_cal"], light[None, :])
    if winner == "Hybrid":
        raw = draws
    elif winner in nets:
        raw = neural(winner, 1)
    elif winner == "Stack":
        base = {k: tree_score(k) for k in ["LightGBM", "XGBoost", "CatBoost"]}
        raw = prob(models[winner], stack_input(base))[None, :]
    elif winner == "Logistic":
        raw = prob(models[winner], z)[None, :]
    else:
        raw = tree_score(winner)[None, :]
    selected, _ = calibrate(models[winner + "_cal"], raw)
    return dict(
        selected_model=winner,
        selected_probability=float(selected[0]),
        hybrid_probability=float(p[0]),
        dropout_sd=float(sd[0]),
        lightgbm_probability=float(q[0]),
        use="Historical benchmark only",
    )
