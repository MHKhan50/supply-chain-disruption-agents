"""Reorder list for a shop or distributor, from its own sales export: the study's winning method, put to work.

    supplywatch reorder --sales sales.csv [--stock stock.csv] --lead-weeks 1 --review-weeks 1 --out reorder.csv

sales.csv: one row per sale line, columns ``date`` (YYYY-MM-DD), ``product`` (SKU or name) and ``qty``. Any till's
CSV export works once its columns are renamed (or pass --date-col/--product-col/--qty-col).
stock.csv (optional): ``product`` and ``stock`` (units on hand now).

Method, as chosen by the study (README, Key findings): SBA for lumpy weekly demand; TSB once a product has had no
sales for four weeks, because its forecast fades instead of repeating the old level. Safety stock uses each product's
own one-week-ahead SBA errors (1.25 x MAE approximates one standard deviation) at about 95% service. The report also
backtests SBA against a 4-week mean on each product's last weeks, so the shop sees how reliable its forecast is.
Products with under three weeks of sales, and products that have stopped selling, get no automatic quantity.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from .intermittent import croston, tsb

ALPHA = 0.1
SERVICE_Z = 1.65
MIN_WEEKS_WITH_SALES = 3
STOPPED_AFTER = 4


def weekly_sales(df: pd.DataFrame, date_col="date", product_col="product", qty_col="qty",
                 today: pd.Timestamp | None = None) -> pd.DataFrame:
    """Units per product per complete Monday-to-Sunday week (rows: week start, columns: product)."""
    d = df[[date_col, product_col, qty_col]].copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    d[qty_col] = pd.to_numeric(d[qty_col], errors="coerce")
    bad = d[date_col].isna() | d[qty_col].isna()
    if bad.any():
        raise ValueError(f"{int(bad.sum())} row(s) have an unreadable date or quantity")
    d = d[d[qty_col] > 0]                                     # returns and corrections are not demand
    d["week"] = d[date_col].dt.to_period("W-SUN").dt.start_time
    this_week = (pd.Timestamp(today) if today is not None else pd.Timestamp.today()).to_period("W-SUN").start_time
    d = d[d["week"] < this_week]                              # the current, unfinished week is left out
    if d.empty:
        raise ValueError("no complete weeks of sales in the file")
    w = d.pivot_table(index="week", columns=product_col, values=qty_col, aggfunc="sum", fill_value=0)
    full = pd.date_range(w.index.min(), this_week - pd.Timedelta(days=7), freq="W-MON")
    return w.reindex(full, fill_value=0)


def _one_step(y: np.ndarray):
    """One-week-ahead SBA and 4-week-mean forecasts for weeks 2.. of the history."""
    sba, mean4 = [], []
    for t in range(2, len(y)):
        sba.append(croston(y[:t], ALPHA, sba=True))
        mean4.append(float(np.mean(y[max(0, t - 4):t])))
    return np.array(sba), np.array(mean4), y[2:]


def plan_one(product: str, y: np.ndarray, stock: float | None, lead: int, review: int) -> dict:
    y = np.asarray(y, float)
    weeks_with_sales = int((y > 0).sum())
    trailing = int(len(y) - (np.flatnonzero(y > 0)[-1] + 1)) if weeks_with_sales else len(y)
    row = {"product": product, "weeks_of_history": len(y), "weeks_with_sales": weeks_with_sales,
           "stock": stock if stock is not None else ""}
    if weeks_with_sales < MIN_WEEKS_WITH_SALES:
        return {**row, "method": "none", "weekly_forecast": 0.0, "safety_stock": 0, "reorder_point": 0,
                "order_qty": 0, "backtest_wape_sba": "", "backtest_wape_mean4": "",
                "note": "too little sales history for a forecast; decide by hand"}
    stopped = trailing >= STOPPED_AFTER
    f = tsb(y, ALPHA, ALPHA) if stopped else croston(y, ALPHA, sba=True)
    s_pred, m_pred, actual = _one_step(y)
    mae = float(np.mean(np.abs(actual - s_pred))) if len(actual) else 0.0
    cover = max(1, lead + review)
    safety = math.ceil(SERVICE_Z * 1.25 * mae * math.sqrt(cover))
    rop = math.ceil(f * cover) + safety
    tail = slice(-8, None)                                    # the last 8 weeks: how reliable is the forecast here?
    denom = float(np.abs(actual[tail]).sum())
    w_sba = round(float(np.abs(actual[tail] - s_pred[tail]).sum()) / denom, 3) if denom else ""
    w_m4 = round(float(np.abs(actual[tail] - m_pred[tail]).sum()) / denom, 3) if denom else ""
    if stopped:
        qty, note = 0, f"no sales for {trailing} weeks: not reordered automatically; check before ordering"
    elif stock is None:
        qty, note = "", "no stock figure given: order up to the reorder point"
    else:
        qty = max(0, rop - int(stock))
        note = f"order now to cover {cover} week(s) plus safety stock" if qty else "enough stock"
    return {**row, "method": "TSB" if stopped else "SBA", "weekly_forecast": round(f, 2), "safety_stock": safety,
            "reorder_point": rop, "order_qty": qty, "backtest_wape_sba": w_sba, "backtest_wape_mean4": w_m4,
            "note": note}


def plan(sales: pd.DataFrame, stock: pd.DataFrame | None = None, lead: int = 1, review: int = 1,
         today: pd.Timestamp | None = None, **cols) -> pd.DataFrame:
    w = weekly_sales(sales, today=today, **cols)
    on_hand = {}
    if stock is not None:
        cols_lower = {c.lower().strip(): c for c in stock.columns}
        prod = cols_lower.get("product") or cols_lower.get("item") or cols_lower.get("name")
        qty = next((cols_lower[k] for k in ("stock", "on_hand", "on hand", "qty", "quantity") if k in cols_lower), None)
        if not prod or not qty:
            raise ValueError("the stock file needs a product column (product, item or name) and a stock column "
                             f"(stock, on_hand or qty); it has: {', '.join(map(str, stock.columns))}")
        on_hand = dict(zip(stock[prod].astype(str), pd.to_numeric(stock[qty], errors="coerce"), strict=False))
    rows = [plan_one(str(p), w[p].to_numpy(), on_hand.get(str(p)), lead, review) for p in w.columns]
    out = pd.DataFrame(rows)
    key = pd.to_numeric(out["order_qty"], errors="coerce").fillna(-1)
    return out.assign(_k=key).sort_values(["_k", "product"], ascending=[False, True]).drop(columns="_k")


def main(argv=None) -> pd.DataFrame:
    import argparse

    ap = argparse.ArgumentParser(prog="supplywatch reorder", description="Reorder list from a sales export")
    ap.add_argument("--sales", required=True)
    ap.add_argument("--stock")
    ap.add_argument("--lead-weeks", type=int, default=1)
    ap.add_argument("--review-weeks", type=int, default=1)
    ap.add_argument("--out", default="reorder.csv")
    ap.add_argument("--date-col", default="date")
    ap.add_argument("--product-col", default="product")
    ap.add_argument("--qty-col", default="qty")
    ap.add_argument("--today", help="plan as of this date (YYYY-MM-DD), e.g. to rerun an old sales export")
    a = ap.parse_args(argv)
    sales = pd.read_csv(a.sales)
    stock = pd.read_csv(a.stock) if a.stock else None
    out = plan(sales, stock, a.lead_weeks, a.review_weeks, today=pd.Timestamp(a.today) if a.today else None,
               date_col=a.date_col, product_col=a.product_col, qty_col=a.qty_col)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    need = out[pd.to_numeric(out["order_qty"], errors="coerce").fillna(0) > 0]
    print(f"{len(out)} products, {len(need)} to order now. Written to {a.out}")
    for _, r in need.head(15).iterrows():
        print(f"  {r['product'][:40]:40} order {r['order_qty']:>5}  (forecast {r['weekly_forecast']}/week)")
    return out
