"""Two questions, rolling origin over the last 10 complete weeks (train on everything before each week):
1. Next-week sales orders per product: naive, 4-week mean, global ridge on lags, and ridge plus the lags of the
   product's sub-group (the product graph). Metric: WAPE, and MASE against the naive forecast.
2. Delivery shortfall next week (delivered < 70% of ordered, for products with orders): logistic regression on lags
   of orders, deliveries, production and factory issues. Metric: AUROC and recall at a 20% alert rate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

from . import data as D

LAGS = 4


def frame(W: dict, nodes: pd.DataFrame) -> pd.DataFrame:
    prods = [c for c in W["sales"].columns if c in nodes.index]
    rows = []
    sub = nodes["Sub-Group"]
    for t in range(LAGS, len(W["sales"])):
        for p in prods:
            r = {"t": t, "product": p, "y": W["sales"][p].iloc[t], "deliv": W["delivery"][p].iloc[t]}
            for k in ("sales", "delivery", "production", "issue"):
                for l in range(1, LAGS + 1):
                    r[f"{k}_l{l}"] = W[k][p].iloc[t - l]
            peers = [q for q in prods if q != p and sub[q] == sub[p]]
            for l in range(1, LAGS + 1):
                r[f"peer_l{l}"] = float(np.mean([W["sales"][q].iloc[t - l] for q in peers])) if peers else 0.0
            rows.append(r)
    return pd.DataFrame(rows)


def wape(y, f):
    return float(np.abs(y - f).sum() / np.abs(y).sum())


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); ap.add_argument("--out", default="results")
    ap.add_argument("--test-weeks", type=int, default=10)
    a = ap.parse_args(argv)
    ds = D.load(a.data); W = {k: D.weekly(v) for k, v in ds["series"].items()}
    F = frame(W, ds["nodes"]); T = F.t.max()
    own = [f"sales_l{l}" for l in range(1, LAGS + 1)]
    peer = [f"peer_l{l}" for l in range(1, LAGS + 1)]
    allx = [f"{k}_l{l}" for k in ("sales", "delivery", "production", "issue") for l in range(1, LAGS + 1)]
    preds = []
    for t in range(T - a.test_weeks + 1, T + 1):
        tr, te = F[F.t < t], F[F.t == t]
        out = te[["t", "product", "y", "deliv"]].copy()
        out["naive"] = te["sales_l1"].values
        out["mean4"] = te[own].mean(1).values
        tf = lambda X: np.log1p(np.clip(X, 0, None))
        for name, cols in (("ridge", own), ("ridge_graph", own + peer)):
            m = Ridge(alpha=1.0).fit(tf(tr[cols].values), tf(tr["y"].values))
            out[name] = np.expm1(m.predict(tf(te[cols].values))).clip(0)
        # shortfall
        lab = lambda d: (d["y"] > 0) & (d["deliv"] < 0.7 * d["y"])
        trs = tr[tr.y > 0]
        if lab(trs).nunique() == 2:
            c = LogisticRegression(max_iter=2000, C=0.5).fit(tf(trs[allx].values), lab(trs))
            out["p_short"] = c.predict_proba(tf(te[allx].values))[:, 1]
        out["short"] = lab(te)
        preds.append(out)
    P = pd.concat(preds)
    res = {"weeks": int(len(W["sales"])), "products": int(F["product"].nunique()), "test_weeks": a.test_weeks,
           "zero_order_weeks_share": float((P.y == 0).mean()), "forecast": {}}
    for m in ("naive", "mean4", "ridge", "ridge_graph"):
        res["forecast"][m] = {"wape": wape(P.y, P[m]), "mase_vs_naive": float(np.abs(P.y - P[m]).mean() / np.abs(P.y - P.naive).mean())}
    rng = np.random.default_rng(0); prods = P["product"].unique()
    G = P.groupby("product")
    def boot(m1, m2):
        y = G.y.apply(lambda v: np.abs(v).sum()).values
        e1 = G.apply(lambda d: np.abs(d.y - d[m1]).sum()).values; e2 = G.apply(lambda d: np.abs(d.y - d[m2]).sum()).values
        idx = rng.integers(0, len(y), (2000, len(y)))
        d = e2[idx].sum(1) / y[idx].sum(1) - e1[idx].sum(1) / y[idx].sum(1)
        return [float(np.quantile(d, .025)), float(np.quantile(d, .975))]
    res["forecast"]["ridge_graph_minus_ridge_wape_ci"] = boot("ridge", "ridge_graph")
    res["forecast"]["ridge_minus_mean4_wape_ci"] = boot("mean4", "ridge")
    S = P[(P.y > 0) & P.p_short.notna()]
    k = int(round(0.2 * len(S))); top = S.sort_values("p_short", ascending=False).head(k)
    res["shortfall"] = {"n": int(len(S)), "base_rate": float(S.short.mean()), "auroc": float(roc_auc_score(S.short, S.p_short)),
                        "recall_at_20pct_alerts": float(top.short.sum() / max(1, S.short.sum())),
                        "precision_at_20pct_alerts": float(top.short.mean())}
    Path(a.out).mkdir(exist_ok=True); Path(a.out, "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
