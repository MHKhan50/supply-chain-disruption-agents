"""Command line: ``supplywatch --data data --out results``."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import __version__
from . import data as D
from .backtest import run
from .report import figures, summarise
from .metrics import alert_metrics
import pandas as pd


SHOP = ("events", "price", "suppliers", "risk", "transfers", "expiry", "report")


def shop_cmd(args) -> int:
    from . import reorder, shop

    ap = argparse.ArgumentParser(prog=f"supplywatch {args[0]}")
    ap.add_argument("--out", default="results/shop")
    if args[0] in ("events", "report"):
        ap.add_argument("--sales", required=True, help="CSV or Excel: date, product, qty")
        ap.add_argument("--stock")
        ap.add_argument("--lead-weeks", type=int, default=1)
        ap.add_argument("--shop", default="")
    elif args[0] == "price":
        ap.add_argument("--weekly", required=True, help="week, product, qty, price[, promo]")
    elif args[0] == "suppliers":
        ap.add_argument("--orders", required=True, help="supplier, ordered, promised, received[, product]")
    elif args[0] == "risk":
        ap.add_argument("--headlines", required=True, help="text file, one headline per line")
        ap.add_argument("--watch", required=True, help="comma-separated suppliers, cities, ports, countries")
    elif args[0] == "transfers":
        ap.add_argument("--stock", required=True, help="warehouse, product, stock")
        ap.add_argument("--need", required=True, help="warehouse, product, need")
    elif args[0] == "expiry":
        ap.add_argument("--lots", required=True, help="product, lot, qty, expires")
        ap.add_argument("--sales", required=True)
    a = ap.parse_args(args[1:])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if args[0] == "events":
        w = reorder.weekly_sales(shop.read_any(a.sales))
        eff = shop.event_effects(w)
        eff.to_csv(out / "event_effects.csv", index=False)
        print(eff.to_string(index=False))
    elif args[0] == "report":
        sales = shop.read_any(a.sales)
        stock = shop.read_any(a.stock) if a.stock else None
        plan = reorder.plan(sales, stock, a.lead_weeks, 1)
        w = reorder.weekly_sales(sales)
        ranges = [{"product": p, **shop.forecast_range(w[p].to_numpy())} for p in w.columns]
        pd.DataFrame(ranges).to_csv(out / "forecast_ranges.csv", index=False)
        plan.to_csv(out / "reorder.csv", index=False)
        (out / "weekly_report.md").write_text(shop.weekly_report(plan), encoding="utf-8")
        (out / "weekly_report_ur.md").write_text(shop.weekly_report(plan, "ur"), encoding="utf-8")
        (out / "dashboard.html").write_text(shop.dashboard(plan), encoding="utf-8")
        (out / "alert.txt").write_text(shop.alert_text(plan, a.shop), encoding="utf-8")
        print(shop.alert_text(plan, a.shop))
    elif args[0] == "price":
        d = shop.read_any(a.weekly)
        rows = [shop.price_effect(d, p) for p in d["product"].unique()]
        pd.DataFrame(rows).to_csv(out / "price_effects.csv", index=False)
        print(pd.DataFrame(rows).to_string(index=False))
    elif args[0] == "suppliers":
        po = shop.read_any(a.orders)
        lt = shop.lead_times(po)
        lt.to_csv(out / "suppliers.csv", index=False)
        print(lt.to_string(index=False))
        if "product" in po:
            ss = shop.single_source(po)
            ss.to_csv(out / "single_source.csv", index=False)
            print(f"{len(ss)} product(s) with only one supplier")
    elif args[0] == "risk":
        lines = Path(a.headlines).read_text(encoding="utf-8").splitlines()
        for r in shop.headline_risk(lines, a.watch.split(",")):
            print(f"[{r['score']}] {', '.join(r['about'])}: {r['headline']}")
    elif args[0] == "transfers":
        m = shop.transfers(shop.read_any(a.stock), shop.read_any(a.need))
        m.to_csv(out / "transfers.csv", index=False)
        print(m.to_string(index=False) if len(m) else "no moves needed")
    elif args[0] == "expiry":
        w = reorder.weekly_sales(shop.read_any(a.sales))
        demand = {p: croston_rate for p, croston_rate in ((p, float(w[p].tail(8).mean())) for p in w.columns)}
        e = shop.expiry_first(shop.read_any(a.lots), demand)
        e.to_csv(out / "expiry.csv", index=False)
        print(e.to_string(index=False))
    return 0


def main(argv=None) -> dict:
    import sys
    args = sys.argv[1:] if argv is None else list(argv)
    if args[:1] and args[0] in SHOP:
        return {"exit": shop_cmd(args)}
    if args[:1] == ["reorder"]:                       # supplywatch reorder --sales ... (for a shop's own data)
        from .reorder import main as reorder_main
        reorder_main(args[1:])
        return {}
    ap = argparse.ArgumentParser(prog="supplywatch", description=__doc__ + " Shop use: supplywatch reorder --help")
    ap.add_argument("--data", default="data", help="folder for the SupplyGraph download")
    ap.add_argument("--out", default="results")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--test-weeks", type=int, default=10)
    ap.add_argument("--lags", type=int, default=4)
    ap.add_argument("--cutoff", type=float, default=0.7, help="delivered/ordered below this is a shortfall")
    ap.add_argument("--version", action="version", version=__version__)
    a = ap.parse_args(argv)

    ds = D.load(a.data)
    W = {k: D.weekly(v) for k, v in ds["series"].items()}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    result = {"version": __version__, "weeks": int(len(W["sales"])), "horizons": {}}
    P1 = None
    for h in (1, 2):
        P = run(W, ds["nodes"], test_weeks=a.test_weeks, lags=a.lags, horizon=h, cutoff=a.cutoff)
        result["horizons"][str(h)] = summarise(P)
        P.to_csv(out / f"predictions_h{h}.csv.gz", index=False)
        if h == 1:
            P1 = P
    sens = {}
    for c in (0.5, 0.6, 0.7, 0.8, 0.9):
        P = run(W, ds["nodes"], test_weeks=a.test_weeks, lags=a.lags, horizon=1, cutoff=c)
        S = P[(P.y > 0) & P["logistic"].notna()]
        sens[c] = {"base_rate": float(S.short.mean()),
                   **{w: alert_metrics(S.short, S[w]) for w in ("last_week_rule", "logistic", "gbm")}}
    result["cutoff_sensitivity"] = {str(k): v for k, v in sens.items()}
    (out / "summary.json").write_text(json.dumps(result, indent=1))
    figures(P1, result["horizons"]["1"], Path(a.figures), sens)
    print(json.dumps(result["horizons"]["1"]["forecast"], indent=1))
    return result


if __name__ == "__main__":
    main()
