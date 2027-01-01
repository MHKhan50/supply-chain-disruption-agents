"""Accuracy and alerting metrics, plus a product-level bootstrap for paired differences."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def wape(y, f) -> float:
    """Weighted absolute percentage error: total absolute error over total demand."""
    y, f = np.asarray(y, float), np.asarray(f, float)
    return float(np.abs(y - f).sum() / np.abs(y).sum())


def bias(y, f) -> float:
    """Total forecast minus total demand, over total demand. Negative means under-forecasting."""
    y, f = np.asarray(y, float), np.asarray(f, float)
    return float((f - y).sum() / np.abs(y).sum())


def mase(y, f, naive) -> float:
    """Mean absolute error relative to the naive forecast on the same rows (below 1 beats naive)."""
    y = np.asarray(y, float)
    return float(np.abs(y - np.asarray(f, float)).mean() / np.abs(y - np.asarray(naive, float)).mean())


def alert_metrics(label, score, rate: float = 0.2) -> dict:
    """AUROC, average precision, and recall/precision when the top ``rate`` share of rows is flagged."""
    label, score = np.asarray(label, bool), np.asarray(score, float)
    k = max(1, int(round(rate * len(score))))
    top = np.argsort(-score, kind="stable")[:k]
    return {
        "auroc": float(roc_auc_score(label, score)),
        "average_precision": float(average_precision_score(label, score)),
        "recall_at_rate": float(label[top].sum() / max(1, label.sum())),
        "precision_at_rate": float(label[top].mean()),
    }


def paired_bootstrap(P: pd.DataFrame, a: str, b: str, stat: Callable = None, n: int = 2000, seed: int = 0) -> list:
    """95% interval for WAPE(b) - WAPE(a), resampling products (all weeks of a product stay together)."""
    g = P.groupby("product")
    y = g["y"].apply(lambda v: v.abs().sum()).to_numpy()
    ea = g.apply(lambda d: (d.y - d[a]).abs().sum(), include_groups=False).to_numpy()
    eb = g.apply(lambda d: (d.y - d[b]).abs().sum(), include_groups=False).to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(y), (n, len(y)))
    d = eb[idx].sum(1) / y[idx].sum(1) - ea[idx].sum(1) / y[idx].sum(1)
    return [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]
