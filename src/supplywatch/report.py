"""Summarises a backtest into JSON and draws the figures."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import FORECASTERS, WARNERS
from .metrics import alert_metrics, bias, mase, paired_bootstrap, wape

BLUE, YELLOW, RED, GREEN = "#1f4e9c", "#e8b100", "#c8102e", "#7bc96f"


def summarise(P: pd.DataFrame, rate: float = 0.2) -> dict:
    s = {"rows": int(len(P)), "products": int(P["product"].nunique()), "test_weeks": int(P.t.nunique()),
         "zero_order_share": float((P.y == 0).mean()), "forecast": {}, "shortfall": {}}
    for m in FORECASTERS:
        s["forecast"][m] = {"wape": wape(P.y, P[m]), "mase_vs_naive": mase(P.y, P[m], P.naive), "bias": bias(P.y, P[m])}
    best = min(FORECASTERS, key=lambda m: s["forecast"][m]["wape"])
    s["best_forecaster"] = best
    s["wape_difference_vs_mean4_ci"] = {m: paired_bootstrap(P, "mean4", m) for m in FORECASTERS if m != "mean4"}
    S = P[(P.y > 0) & P["logistic"].notna()]
    s["shortfall"]["rows"] = int(len(S))
    s["shortfall"]["base_rate"] = float(S.short.mean())
    for w in WARNERS:
        s["shortfall"][w] = alert_metrics(S.short, S[w], rate)
    return s


def figures(P: pd.DataFrame, s: dict, out: Path, sens: dict | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    names = sorted(FORECASTERS, key=lambda m: s["forecast"][m]["wape"])
    vals = [s["forecast"][m]["wape"] for m in names]
    col = [GREEN if m in ("croston", "sba", "tsb") else YELLOW if m in ("naive", "mean4") else BLUE for m in names]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(names[::-1], vals[::-1], color=col[::-1])
    ax.set_xlabel("WAPE, next-week orders (lower is better)")
    for y, v in enumerate(vals[::-1]):
        ax.text(v + 0.004, y, f"{v:.3f}", va="center", fontsize=8)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=YELLOW, label="simple baselines"), Patch(color=GREEN, label="intermittent-demand"),
                       Patch(color=BLUE, label="learned models")], loc="upper right", fontsize=8, frameon=False)
    ax.set_xlim(0, max(vals) * 1.15)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "order_forecasts.png", dpi=160); plt.close(fig)

    from sklearn.metrics import precision_recall_curve
    S = P[(P.y > 0) & P["logistic"].notna()]
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for w, c in zip(("last_week_rule", "logistic", "gbm"), (YELLOW, BLUE, GREEN)):
        pr, rc, _ = precision_recall_curve(S.short, S[w])
        ax.plot(rc, pr, color=c, lw=2, label=f"{w} (AP {s['shortfall'][w]['average_precision']:.2f})")
    ax.axhline(s["shortfall"]["base_rate"], color=RED, ls="--", lw=1.2, label="base rate")
    ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "shortfall_pr.png", dpi=160); plt.close(fig)

    if sens:
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        cuts = sorted(sens)
        for w, c in zip(("last_week_rule", "logistic", "gbm"), (YELLOW, BLUE, GREEN)):
            ax.plot(cuts, [sens[k][w]["auroc"] for k in cuts], marker="o", color=c, lw=2, label=w)
        ax.axhline(0.5, color=RED, ls="--", lw=1.2, label="chance")
        ax.set_xlabel("shortfall cut-off (delivered / ordered)"); ax.set_ylabel("AUROC")
        ax.legend(fontsize=8, frameon=False); ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(out / "shortfall_cutoff_sensitivity.png", dpi=160); plt.close(fig)
