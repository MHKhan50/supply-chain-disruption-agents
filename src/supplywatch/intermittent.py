"""Forecasters made for intermittent (lumpy) demand, where many weeks have zero orders.

* Croston (1972): smooths the size of non-zero demands and the interval between them separately.
* SBA, Syntetos and Boylan (2005): Croston times (1 - alpha/2), which removes Croston's known upward bias.
* TSB, Teunter, Syntetos and Babai (2011): smooths the probability of a demand every period, so the forecast decays
  when a product stops selling (Croston keeps forecasting the old level forever).

Each function takes a 1-D history and returns one number: the expected demand per period.
"""
from __future__ import annotations

import numpy as np


def croston(y: np.ndarray, alpha: float = 0.1, sba: bool = False) -> float:
    y = np.asarray(y, float)
    nz = np.flatnonzero(y > 0)
    if nz.size == 0:
        return 0.0
    z = y[nz[0]]          # smoothed demand size
    p = float(nz[0] + 1)  # smoothed interval between demands
    q = 1                 # periods since the last demand
    for v in y[nz[0] + 1:]:
        if v > 0:
            z = z + alpha * (v - z)
            p = p + alpha * (q - p)
            q = 1
        else:
            q += 1
    f = z / p
    return float(f * (1 - alpha / 2) if sba else f)


def tsb(y: np.ndarray, alpha: float = 0.1, beta: float = 0.1) -> float:
    y = np.asarray(y, float)
    nz = np.flatnonzero(y > 0)
    if nz.size == 0:
        return 0.0
    z = y[nz].mean() if nz.size else 0.0   # start the size at the mean non-zero demand
    pr = nz.size / y.size                  # start the probability at the observed share
    for v in y:
        occ = 1.0 if v > 0 else 0.0
        pr = pr + beta * (occ - pr)
        if v > 0:
            z = z + alpha * (v - z)
    return float(pr * z)
