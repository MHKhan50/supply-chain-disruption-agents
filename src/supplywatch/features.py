"""Turns weekly product series into one row per (week, product) with lagged inputs only.

Every feature for week ``t`` is built from weeks ``t - h - L + 1 .. t - h``, where ``h`` is the forecast horizon.
Nothing from week ``t`` itself (or later) is used, so a model trained on rows with ``t < origin`` never sees the
future. ``tests/test_features.py`` checks this property directly.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

SIGNALS = ("sales", "delivery", "production", "issue")


def build_frame(W: Dict[str, pd.DataFrame], nodes: pd.DataFrame, lags: int = 4, horizon: int = 1) -> pd.DataFrame:
    """Rows for every week t with enough history. ``y`` and ``deliv`` are the targets at week t."""
    if horizon < 1 or lags < 1:
        raise ValueError("lags and horizon must be at least 1")
    prods = [p for p in W["sales"].columns if p in nodes.index]
    sub = nodes["Sub-Group"]
    arr = {k: W[k][prods].to_numpy(float) for k in SIGNALS}
    peers = {p: [j for j, q in enumerate(prods) if q != p and sub[q] == sub[p]] for p in prods}
    rows = []
    for t in range(lags + horizon - 1, arr["sales"].shape[0]):
        for i, p in enumerate(prods):
            r = {"t": t, "product": p, "y": arr["sales"][t, i], "deliv": arr["delivery"][t, i]}
            for k in SIGNALS:
                for l in range(1, lags + 1):
                    r[f"{k}_l{l}"] = arr[k][t - horizon - l + 1, i]
            idx = peers[p]
            for l in range(1, lags + 1):
                r[f"peer_l{l}"] = float(arr["sales"][t - horizon - l + 1, idx].mean()) if idx else 0.0
            rows.append(r)
    return pd.DataFrame(rows)


def history(W: Dict[str, pd.DataFrame], product: str, until: int) -> np.ndarray:
    """Sales of one product for weeks 0 .. until-1 (the information available at the forecast origin)."""
    return W["sales"][product].to_numpy(float)[:until]


def lag_columns(prefix: str, lags: int) -> list[str]:
    return [f"{prefix}_l{l}" for l in range(1, lags + 1)]
