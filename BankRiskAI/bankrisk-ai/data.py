"""UCI Default of Credit Card Clients. Yeh (2009), doi:10.24432/C55S3H."""

import hashlib, io, urllib.request, zipfile
from pathlib import Path
import pandas as pd
import numpy as np

ID = "ID"
URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
DIGEST = "56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602"
STATUS = ["PAY_6", "PAY_5", "PAY_4", "PAY_3", "PAY_2", "PAY_0"]
BILLS = [f"BILL_AMT{i}" for i in range(6, 0, -1)]
PAID = [f"PAY_AMT{i}" for i in range(6, 0, -1)]
INPUT = ["LIMIT_BAL"] + STATUS + BILLS + PAID


def load(raw=None):
    path = Path(raw or "data/uci.zip")
    if not path.exists():
        if raw:
            raise FileNotFoundError(path)
        path.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(URL, timeout=90) as stream:
            content = stream.read()
    else:
        content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != DIGEST:
        raise ValueError("UCI ZIP has changed. Verify source before use.")
    if not path.exists():
        path.write_bytes(content)
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        a = pd.read_excel(io.BytesIO(z.read(z.namelist()[0])), header=1, engine="xlrd")
    a = a.rename(columns={"default payment next month": "TARGET"})
    if len(a) != 30000 or not a.ID.is_unique or a.isna().any().any():
        raise ValueError("Unexpected dataset")
    return a


def features(a):
    x = a[INPUT].astype(float).copy()
    if not np.isfinite(x.values).all() or (x.LIMIT_BAL <= 0).any():
        raise ValueError("Expected finite values and positive limit")
    limit = x.LIMIT_BAL.to_numpy()[:, None]
    status, bill, pay = [x[c].to_numpy() for c in (STATUS, BILLS, PAID)]
    util = bill / limit
    x["delay_months"] = (status > 0).sum(1)
    x["worst_status"] = status.max(1)
    x["recent_utilization"] = util[:, -1]
    x["average_utilization"] = util.mean(1)
    x["utilization_change"] = util[:, -1] - util[:, 0]
    x["payment_mean"] = pay.mean(1)
    x["payment_months"] = (pay > 0).sum(1)
    coverage = pay[:, 1:] / np.maximum(bill[:, :-1], 1)
    x["recent_payment_to_prior_bill"] = np.where(
        bill[:, -2] > 0, coverage[:, -1].clip(0, 3), 0
    )
    x["prior_bill_positive"] = (bill[:, -2] > 0).astype(float)
    x["coverage_mean"] = np.where(bill[:, :-1] > 0, coverage.clip(0, 3), 0).mean(1)
    x["low_payment_count"] = ((coverage < 0.05) & (bill[:, :-1] > 0)).sum(1)
    x["status_change"] = status[:, -1] - status[:, -2]
    x["delay_streak"] = np.cumprod(status[:, ::-1] > 0, axis=1).sum(1)
    x["repeated_delay"] = (status >= 2).sum(1)
    x["util_sd"] = util.std(1)
    x["over_limit"] = (util > 1).sum(1)
    x["payment_fraction"] = pay.mean(1) / limit[:, 0]
    x["min_payment"] = pay.min(1)
    x["max_payment"] = pay.max(1)
    x["recent_payment_change"] = pay[:, -1] - pay[:, -2]
    H = np.stack([status / 3, util.clip(-3, 3), (pay / limit).clip(0, 3)], axis=-1)
    return x, H.astype("float32")
