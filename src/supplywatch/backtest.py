"""Rolling-origin backtest: for each test week, fit on every earlier week and forecast that week for all products."""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge

from .features import SIGNALS, build_frame, history, lag_columns
from .intermittent import croston, tsb

FORECASTERS = ("naive", "mean4", "croston", "sba", "tsb", "ridge", "ridge_graph", "gbm_poisson")
WARNERS = ("last_week_rule", "logistic", "gbm")


def _log(x):
    return np.log1p(np.clip(x, 0, None))


def is_shortfall(df: pd.DataFrame, cutoff: float) -> pd.Series:
    return (df["y"] > 0) & (df["deliv"] < cutoff * df["y"])


def run(W: Dict[str, pd.DataFrame], nodes: pd.DataFrame, test_weeks: int = 10, lags: int = 4, horizon: int = 1,
        cutoff: float = 0.7, seed: int = 0) -> pd.DataFrame:
    F = build_frame(W, nodes, lags=lags, horizon=horizon)
    own, peer = lag_columns("sales", lags), lag_columns("peer", lags)
    allx = [c for k in SIGNALS for c in lag_columns(k, lags)]
    T = int(F.t.max())
    out = []
    for t in range(T - test_weeks + 1, T + 1):
        # Train only on weeks whose targets were known at the origin (t - horizon).
        tr, te = F[F.t <= t - horizon], F[F.t == t].copy()
        res = te[["t", "product", "y", "deliv"]].copy()
        res["naive"] = te["sales_l1"].to_numpy()
        res["mean4"] = te[own].mean(axis=1).to_numpy()
        origin = t - horizon + 1  # number of weeks observed when the forecast is made
        for name, fn in (("croston", lambda h: croston(h)), ("sba", lambda h: croston(h, sba=True)),
                         ("tsb", lambda h: tsb(h))):
            res[name] = [fn(history(W, p, origin)) for p in te["product"]]
        for name, cols in (("ridge", own), ("ridge_graph", own + peer)):
            m = Ridge(alpha=1.0).fit(_log(tr[cols].to_numpy()), _log(tr["y"].to_numpy()))
            res[name] = np.expm1(m.predict(_log(te[cols].to_numpy()))).clip(0)
        g = HistGradientBoostingRegressor(loss="poisson", max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=20, l2_regularization=1.0, random_state=seed)
        res["gbm_poisson"] = g.fit(tr[allx + peer], tr["y"]).predict(te[allx + peer]).clip(0)

        # Shortfall warning, scored only on product-weeks that have orders.
        trs = tr[tr.y > 0]
        lab = is_shortfall(trs, cutoff)
        res["short"] = is_shortfall(te, cutoff).to_numpy()
        res["last_week_rule"] = (1 - te["delivery_l1"] / te["sales_l1"].replace(0, np.nan)).fillna(0).clip(0, 1).to_numpy()
        if lab.nunique() == 2:
            c = LogisticRegression(max_iter=5000, C=0.5).fit(_log(trs[allx].to_numpy()), lab)
            res["logistic"] = c.predict_proba(_log(te[allx].to_numpy()))[:, 1]
            gc = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=7, min_samples_leaf=15,
                                                l2_regularization=1.0, random_state=seed)
            res["gbm"] = gc.fit(trs[allx], lab).predict_proba(te[allx])[:, 1]
        else:
            res["logistic"] = res["gbm"] = np.nan
        out.append(res)
    return pd.concat(out, ignore_index=True)
