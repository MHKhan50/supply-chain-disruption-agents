"""More for a shop or distributor using its own data: Excel input, Eid and Ramadan effects, promotions and price,
forecast ranges, supplier lead times and lateness, single-supplier risk, risk from headlines, moving stock between
warehouses, expiry-first picking, weekly accuracy tracking, a weekly report (English and Urdu), a dashboard and an
alert message draft.
"""
from __future__ import annotations

import math
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from .intermittent import croston

BLUE, YELLOW, GREEN, RED = "#1F5AA6", "#F2B705", "#5BAE5B", "#D62828"


def read_any(path) -> pd.DataFrame:
    p = Path(path)
    if p.suffix.lower() in (".xlsx", ".xls", ".xlsm"):
        return pd.read_excel(p)
    return pd.read_csv(p)


# --------------------------------------------------------------------------- Islamic calendar (tabular, expected dates)


def _hijri_start(y: int, m: int) -> int:
    return math.ceil(29.5 * (m - 1)) + (y - 1) * 354 + (3 + 11 * y) // 30 + 1948439 - 1


def hijri_to_date(y: int, m: int, d: int) -> date:
    return date.fromordinal(_hijri_start(y, m) + d - 1721425)


def festive_weeks(years: Iterable[int]) -> dict:
    """Week starts (Mondays) of Ramadan, the week before Eid al-Fitr and Eid al-Adha, for Gregorian years. Dates are
    the tabular calendar's: the moon sighting can move them by a day."""
    out = {"ramadan": set(), "before_eid_fitr": set(), "eid_adha": set()}
    for gy in years:
        for hy in (gy - 580, gy - 579, gy - 578):
            r0 = hijri_to_date(hy, 9, 1)
            fitr = hijri_to_date(hy, 10, 1)
            adha = hijri_to_date(hy, 12, 10)
            if r0.year != gy and fitr.year != gy and adha.year != gy:
                continue
            d = r0
            while d < fitr:
                out["ramadan"].add(d - timedelta(days=d.weekday()))
                d += timedelta(days=7)
            out["before_eid_fitr"].add(fitr - timedelta(days=fitr.weekday() + 7))
            out["eid_adha"].add(adha - timedelta(days=adha.weekday()))
    return {k: sorted(v) for k, v in out.items()}


def event_effects(weekly: pd.DataFrame, min_weeks: int = 2) -> pd.DataFrame:
    """Per product: average sales in Ramadan, the week before Eid al-Fitr and Eid al-Adha week, as a multiple of
    ordinary weeks. Only shown where the history holds at least `min_weeks` such weeks."""
    years = range(weekly.index.min().year, weekly.index.max().year + 1)
    fw = {k: {pd.Timestamp(d) for d in v} for k, v in festive_weeks(years).items()}
    special = set().union(*fw.values())
    rows = []
    for p in weekly.columns:
        y = weekly[p]
        base = y[[i not in special for i in y.index]].mean()
        row = {"product": p, "ordinary_week": round(float(base), 2)}
        for k, weeks in fw.items():
            sel = y[[i in weeks for i in y.index]]
            row[k] = round(float(sel.mean() / base), 2) if len(sel) >= min_weeks and base > 0 else None
        rows.append(row)
    return pd.DataFrame(rows)


def adjust_for_events(forecast: float, week_start: pd.Timestamp, effects_row: dict) -> tuple[float, str]:
    years = [week_start.year]
    fw = festive_weeks(years)
    for k in ("before_eid_fitr", "eid_adha", "ramadan"):
        if week_start.date() in fw[k] and effects_row.get(k):
            return round(forecast * effects_row[k], 2), k
    return forecast, ""


# --------------------------------------------------------------------------- promotions and price


def price_effect(df: pd.DataFrame, product: str, qty="qty", price="price", promo="promo") -> dict:
    """For one product's weekly rows: the lift from promotions and the price elasticity (log-log), by least squares.
    Elasticity -1.5 means a 10% price cut sells about 15% more."""
    d = df[df["product"] == product].copy()
    d = d[(d[qty] > 0) & (d[price] > 0)]
    if len(d) < 8:
        return {"product": product, "weeks": len(d), "note": "fewer than 8 weeks with sales and a price"}
    X = np.column_stack([np.ones(len(d)), np.log(d[price].to_numpy(float)),
                         d[promo].astype(float).to_numpy() if promo in d else np.zeros(len(d))])
    yv = np.log(d[qty].to_numpy(float))
    coef, *_ = np.linalg.lstsq(X, yv, rcond=None)
    return {"product": product, "weeks": len(d), "elasticity": round(float(coef[1]), 2),
            "promo_lift": round(float(math.exp(coef[2]) - 1), 3) if promo in d else None}


# --------------------------------------------------------------------------- forecast ranges and accuracy


def forecast_range(y: np.ndarray, alpha: float = 0.1, level: float = 0.8) -> dict:
    """Next week's SBA forecast with a range from the product's own one-week-ahead errors (empirical quantiles)."""
    y = np.asarray(y, float)
    f = croston(y, alpha, sba=True)
    errs = [y[t] - croston(y[:t], alpha, sba=True) for t in range(3, len(y))]
    if len(errs) < 5:
        return {"forecast": round(f, 2), "low": None, "high": None, "note": "too few weeks for a range"}
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    return {"forecast": round(f, 2), "low": round(max(0.0, f + float(np.quantile(errs, lo_q))), 2),
            "high": round(f + float(np.quantile(errs, hi_q)), 2), "level": level}


def track_accuracy(log: pd.DataFrame) -> pd.DataFrame:
    """From a log of (week, product, forecast, actual): weekly WAPE and bias, to see if forecasts are slipping."""
    g = log.groupby("week")
    out = pd.DataFrame({"wape": g.apply(lambda d: (d.actual - d.forecast).abs().sum() / max(d.actual.abs().sum(), 1e-9),
                                        include_groups=False),
                        "bias": g.apply(lambda d: (d.forecast - d.actual).sum() / max(d.actual.abs().sum(), 1e-9),
                                        include_groups=False)}).round(3)
    out["worse_than_usual"] = out["wape"] > out["wape"].rolling(8, min_periods=4).mean().shift(1) * 1.3
    return out.reset_index()


# --------------------------------------------------------------------------- suppliers


def lead_times(po: pd.DataFrame) -> pd.DataFrame:
    """From purchase orders (supplier, ordered, promised, received): typical lead time, lateness and on-time share."""
    d = po.copy()
    for c in ("ordered", "promised", "received"):
        d[c] = pd.to_datetime(d[c], errors="coerce")
    d = d.dropna(subset=["ordered", "received"])
    d["lead_days"] = (d.received - d.ordered).dt.days
    d["late_days"] = (d.received - d.promised).dt.days.clip(lower=0) if "promised" in d else 0
    g = d.groupby("supplier")
    out = pd.DataFrame({"orders": g.size(), "lead_days_median": g.lead_days.median(),
                        "lead_days_p90": g.lead_days.quantile(0.9), "late_days_mean": g.late_days.mean(),
                        "on_time": g.late_days.apply(lambda s: (s == 0).mean())}).round(2)
    out["expected_delay_next"] = (out.late_days_mean * (1 - out.on_time) + 0).round(1)
    return out.reset_index().sort_values("on_time")


def single_source(items: pd.DataFrame, sales_value: Optional[pd.Series] = None) -> pd.DataFrame:
    """Products with only one supplier, the biggest sellers first: where one late supplier empties a shelf."""
    n = items.groupby("product")["supplier"].nunique()
    one = n[n == 1].index
    out = items[items["product"].isin(one)].drop_duplicates("product")[["product", "supplier"]]
    if sales_value is not None:
        out["sales_value"] = out["product"].map(sales_value).fillna(0)
        out = out.sort_values("sales_value", ascending=False)
    return out.reset_index(drop=True)


RISK_WORDS = {"strike": 3, "hartal": 3, "hartaal": 3, "port closed": 4, "port closure": 4, "flood": 3, "fire": 3,
              "shortage": 2, "ban": 2, "sanction": 3, "bankrupt": 4, "insolvency": 4, "protest": 1, "storm": 2,
              "customs": 1, "recall": 3, "explosion": 3, "earthquake": 4, "road closed": 2}


def headline_risk(headlines: Iterable[str], watch: Iterable[str]) -> list[dict]:
    """Headlines (that you supply, e.g. pasted or from an RSS export) mentioning a supplier, city, port or country on
    the watch list together with a risk word."""
    out = []
    watch = [w for w in watch if w]
    for h in headlines:
        low = h.lower()
        hits = [w for w in watch if re.search(r"\b" + re.escape(w.lower()) + r"\b", low)]
        if not hits:
            continue
        score = sum(v for k, v in RISK_WORDS.items() if k in low)
        if score:
            out.append({"headline": h.strip(), "about": hits, "score": score})
    return sorted(out, key=lambda r: -r["score"])


# --------------------------------------------------------------------------- stock moves and expiry


def transfers(stock: pd.DataFrame, need: pd.DataFrame, min_move: int = 1) -> pd.DataFrame:
    """Moves between warehouses before buying more: from places with stock above their need to places below it.
    stock: warehouse, product, stock; need: warehouse, product, need (e.g. reorder point)."""
    d = stock.merge(need, on=["warehouse", "product"], how="outer").fillna(0)
    d["spare"] = d["stock"] - d["need"]
    moves = []
    for p, g in d.groupby("product"):
        give = g[g.spare > 0].sort_values("spare", ascending=False)[["warehouse", "spare"]].values.tolist()
        take = g[g.spare < 0].sort_values("spare")[["warehouse", "spare"]].values.tolist()
        for wh_to, short in take:
            short = -short
            for item in give:
                if short <= 0:
                    break
                q = int(min(item[1], short))
                if q >= min_move:
                    moves.append({"product": p, "from": item[0], "to": wh_to, "qty": q})
                    item[1] -= q
                    short -= q
    return pd.DataFrame(moves, columns=["product", "from", "to", "qty"])


def expiry_first(lots: pd.DataFrame, demand: dict, today=None) -> pd.DataFrame:
    """Which lots to sell first (first-expiry, first-out) and which will expire before they can sell at the forecast
    rate. lots: product, lot, qty, expires; demand: product -> units per week."""
    today = pd.Timestamp(today) if today is not None else pd.Timestamp.today().normalize()
    d = lots.copy()
    d["expires"] = pd.to_datetime(d["expires"])
    d = d.sort_values(["product", "expires"])
    rows = []
    for p, g in d.groupby("product"):
        rate = float(demand.get(p, 0)) / 7.0
        sold_by = 0.0
        for order, (_, r) in enumerate(g.iterrows(), 1):
            days_left = (r.expires - today).days
            sell_days = (sold_by + r.qty) / rate if rate > 0 else math.inf
            at_risk = max(0, int(round((sold_by + r.qty) - rate * max(days_left, 0)))) if days_left >= 0 else int(r.qty)
            at_risk = min(int(r.qty), max(0, at_risk))
            rows.append({"product": p, "lot": r.lot, "sell_order": order, "qty": int(r.qty),
                         "expires": r.expires.date().isoformat(), "days_left": days_left,
                         "units_at_risk": at_risk, "note": "discount or move it now" if at_risk else ""})
            sold_by += r.qty
            _ = sell_days
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- outputs


def weekly_report(plan: pd.DataFrame, lang: str = "en") -> str:
    need = plan[pd.to_numeric(plan["order_qty"], errors="coerce").fillna(0) > 0]
    stopped = plan[plan["method"] == "TSB"]
    if lang == "ur":
        lines = ["# ہفتہ وار اسٹاک رپورٹ", "", f"کل {len(plan)} اشیاء؛ {len(need)} کا آرڈر دینا ہے؛ "
                 f"{len(stopped)} کی فروخت رکی ہوئی ہے۔", ""]
        lines += [f"- {r['product']}: {r['order_qty']} منگوائیں (ہفتہ وار اندازہ {r['weekly_forecast']})"
                  for _, r in need.head(20).iterrows()]
        lines += ["", "آرڈر دینے کا فیصلہ آپ کا ہے؛ یہ صرف تجویز ہے۔"]
    else:
        lines = ["# Weekly stock report", "", f"{len(plan)} products; {len(need)} to order; {len(stopped)} have "
                 "stopped selling.", "", "| Product | Order | Forecast per week | Note |", "|---|---|---|---|"]
        lines += [f"| {r['product']} | {r['order_qty']} | {r['weekly_forecast']} | {r['note']} |"
                  for _, r in need.head(30).iterrows()]
        lines += ["", "These are suggestions; placing an order is your decision."]
    return "\n".join(lines) + "\n"


def alert_text(plan: pd.DataFrame, shop: str = "") -> str:
    """A short message draft (WhatsApp or SMS) for the owner; sending it is left to a person or to ULAK's approval."""
    need = plan[pd.to_numeric(plan["order_qty"], errors="coerce").fillna(0) > 0].head(5)
    if need.empty:
        return f"{shop + ': ' if shop else ''}stock is fine this week."
    items = "; ".join(f"{r['product']} {r['order_qty']}" for _, r in need.iterrows())
    return f"{shop + ': ' if shop else ''}{len(need)} item(s) need ordering: {items}. Full list in the weekly report."


def dashboard(plan: pd.DataFrame, accuracy: Optional[pd.DataFrame] = None) -> str:
    top = plan.head(15)
    vals = pd.to_numeric(top["order_qty"], errors="coerce").fillna(0)
    mx = max(vals.max(), 1)
    bars = "".join(f'<text x="10" y="{40 + i * 24 + 13}" font-size="11">{str(p)[:22]}</text>'
                   f'<rect x="180" y="{40 + i * 24}" width="{380 * v / mx:.0f}" height="16" fill="{BLUE}"/>'
                   f'<text x="{185 + 380 * v / mx:.0f}" y="{40 + i * 24 + 13}" font-size="11">{int(v)}</text>'
                   for i, (p, v) in enumerate(zip(top["product"], vals)))
    acc = ""
    if accuracy is not None and len(accuracy):
        pts = " ".join(f"{40 + i * 560 / max(len(accuracy) - 1, 1):.0f},{220 - min(w, 1) * 180:.0f}"
                       for i, w in enumerate(accuracy["wape"]))
        acc = (f"<h2>Forecast error each week (WAPE)</h2><svg width='640' height='240'>"
               f"<polyline points='{pts}' fill='none' stroke='{YELLOW}' stroke-width='2'/></svg>")
    return ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>Stock</title></head><body style='font-family:"
            "system-ui,sans-serif;max-width:760px;margin:2rem auto'><h1>What to order</h1>"
            f"<svg width='640' height='{50 + 24 * len(top)}' font-family='sans-serif'>{bars}</svg>{acc}</body></html>")
