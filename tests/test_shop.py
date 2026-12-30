from datetime import date

import numpy as np
import pandas as pd

from supplywatch import shop
from supplywatch.cli import main


def sales_frame(weeks=120, seed=0):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2024-01-01")
    fw = shop.festive_weeks(range(2024, 2027))
    before = {pd.Timestamp(d) for d in fw["before_eid_fitr"]}
    rows = []
    for w in range(weeks):
        wk = start + pd.Timedelta(weeks=w)
        base = 20 * (3 if wk in before else 1)
        rows.append({"date": (wk + pd.Timedelta(days=2)).date().isoformat(), "product": "dates",
                     "qty": int(rng.poisson(base))})
        rows.append({"date": (wk + pd.Timedelta(days=3)).date().isoformat(), "product": "soap",
                     "qty": int(rng.poisson(10))})
    return pd.DataFrame(rows)


def test_hijri_and_event_effects():
    assert shop.hijri_to_date(1448, 10, 1) == date(2027, 3, 9)
    assert shop.hijri_to_date(1448, 9, 1) == date(2027, 2, 7)
    from supplywatch.reorder import weekly_sales
    w = weekly_sales(sales_frame(), today=pd.Timestamp("2026-04-20"))
    eff = shop.event_effects(w).set_index("product")
    assert eff.loc["dates", "before_eid_fitr"] > 2 and 0.6 < eff.loc["soap", "before_eid_fitr"] < 1.5


def test_price_effect_and_range():
    rng = np.random.default_rng(1)
    price = rng.uniform(80, 120, 40)
    promo = rng.random(40) < 0.25
    qty = np.exp(8 - 1.5 * np.log(price)) * np.where(promo, 1.3, 1.0) * rng.lognormal(0, 0.05, 40) * 50
    d = pd.DataFrame({"product": "tea", "qty": qty, "price": price, "promo": promo})
    r = shop.price_effect(d, "tea")
    assert -1.8 < r["elasticity"] < -1.2 and 0.2 < r["promo_lift"] < 0.4
    assert "fewer than 8" in shop.price_effect(d.head(3), "tea")["note"]
    fr = shop.forecast_range(rng.poisson(10, 30))
    assert fr["low"] <= fr["forecast"] <= fr["high"]


def test_accuracy_suppliers_risk():
    log = pd.DataFrame({"week": np.repeat(range(12), 2), "product": ["a", "b"] * 12,
                        "forecast": [10] * 24, "actual": [10, 11] * 10 + [30, 30] * 2})
    acc = shop.track_accuracy(log)
    assert acc["worse_than_usual"].iloc[-1]
    po = pd.DataFrame({"supplier": ["S1"] * 4 + ["S2"] * 4, "product": ["x", "x", "y", "y", "z", "z", "z", "z"],
                       "ordered": ["2026-01-01"] * 8, "promised": ["2026-01-08"] * 8,
                       "received": ["2026-01-08", "2026-01-07", "2026-01-15", "2026-01-12"] + ["2026-01-05"] * 4})
    lt = shop.lead_times(po).set_index("supplier")
    assert lt.loc["S1", "on_time"] == 0.5 and lt.loc["S2", "on_time"] == 1.0
    assert set(shop.single_source(po)["product"]) == {"x", "y", "z"}
    hits = shop.headline_risk(["Karachi port closed after storm", "Lahore weather fine", "S1 Ltd goes bankrupt"],
                              ["Karachi", "S1"])
    assert hits[0]["score"] >= 4 and len(hits) == 2


def test_transfers_expiry_outputs(tmp_path):
    st = pd.DataFrame({"warehouse": ["A", "B"], "product": ["p", "p"], "stock": [50, 2]})
    nd = pd.DataFrame({"warehouse": ["A", "B"], "product": ["p", "p"], "need": [20, 12]})
    m = shop.transfers(st, nd)
    assert m.to_dict("records") == [{"product": "p", "from": "A", "to": "B", "qty": 10}]
    lots = pd.DataFrame({"product": ["milk", "milk"], "lot": ["L2", "L1"], "qty": [70, 70],
                         "expires": ["2027-01-20", "2027-01-10"]})
    e = shop.expiry_first(lots, {"milk": 35}, today="2027-01-01")
    assert e.iloc[0]["lot"] == "L1" and e.iloc[0]["units_at_risk"] == 25
    plan = pd.DataFrame({"product": ["a", "b"], "order_qty": [5, 0], "weekly_forecast": [3, 1], "method": ["SBA", "TSB"],
                         "note": ["order", "stopped"]})
    assert "| a | 5 |" in shop.weekly_report(plan) and "اسٹاک" in shop.weekly_report(plan, "ur")
    assert "a 5" in shop.alert_text(plan, "Shop") and "#1F5AA6" in shop.dashboard(plan)
    f = tmp_path / "sales.xlsx"
    sales_frame(60).to_excel(f, index=False)
    assert main(["report", "--sales", str(f), "--out", str(tmp_path / "r")]) == {"exit": 0}
    assert (tmp_path / "r" / "weekly_report_ur.md").exists()
    (tmp_path / "h.txt").write_text("Karachi port strike\n")
    assert main(["risk", "--headlines", str(tmp_path / "h.txt"), "--watch", "Karachi"]) == {"exit": 0}
