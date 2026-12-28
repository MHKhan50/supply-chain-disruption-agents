import numpy as np
import pandas as pd

from supplywatch.intermittent import croston
from supplywatch.reorder import plan, plan_one, weekly_sales

TODAY = pd.Timestamp("2027-01-06")       # a Wednesday: the week of 4 January is unfinished


def _sales():
    rows = []
    start = pd.Timestamp("2026-10-05")    # a Monday, 13 complete weeks before TODAY's week
    rice = [0, 5, 0, 0, 7, 3, 0, 6, 0, 4, 0, 0, 5]
    soap = [3, 4, 0, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    for w, (r, s) in enumerate(zip(rice, soap)):
        day = start + pd.Timedelta(weeks=w, days=2)
        if r:
            rows += [{"date": day.date().isoformat(), "product": "Rice 5kg", "qty": r - 1},
                     {"date": (day + pd.Timedelta(days=1)).date().isoformat(), "product": "Rice 5kg", "qty": 1}]
        if s:
            rows.append({"date": day.date().isoformat(), "product": "Soap", "qty": s})
    rows.append({"date": "2027-01-05", "product": "Rice 5kg", "qty": 50})   # this week: left out
    rows.append({"date": "2026-10-07", "product": "Rice 5kg", "qty": -2})   # a return: not demand
    rows += [{"date": "2026-12-30", "product": "New tea", "qty": 2}]
    return pd.DataFrame(rows)


def test_weekly_sales_uses_complete_weeks_and_ignores_returns():
    w = weekly_sales(_sales(), today=TODAY)
    assert w.index.min() == pd.Timestamp("2026-10-05") and w.index.max() == pd.Timestamp("2026-12-28")
    assert w["Rice 5kg"].tolist() == [0, 5, 0, 0, 7, 3, 0, 6, 0, 4, 0, 0, 5]


def test_plan_orders_lumpy_item_and_never_dead_stock():
    out = plan(_sales(), pd.DataFrame({"product": ["Rice 5kg", "Soap"], "stock": [2, 0]}), 1, 1, today=TODAY)
    rice = out.set_index("product").loc["Rice 5kg"]
    y = np.array([0, 5, 0, 0, 7, 3, 0, 6, 0, 4, 0, 0, 5], float)
    assert rice["method"] == "SBA" and rice["weekly_forecast"] == round(croston(y, 0.1, sba=True), 2)
    assert rice["order_qty"] == rice["reorder_point"] - 2 > 0
    soap = out.set_index("product").loc["Soap"]
    assert soap["method"] == "TSB" and soap["order_qty"] == 0 and "not reordered" in soap["note"]
    tea = out.set_index("product").loc["New tea"]
    assert tea["method"] == "none" and tea["order_qty"] == 0
    assert out.iloc[0]["product"] == "Rice 5kg"              # biggest order first


def test_backtest_columns_compare_sba_with_four_week_mean():
    r = plan_one("x", np.array([2, 0, 3, 0, 2, 0, 4, 0, 2, 0, 3, 0], float), 10, 1, 1)
    assert isinstance(r["backtest_wape_sba"], float) and isinstance(r["backtest_wape_mean4"], float)


def test_cli_writes_csv(tmp_path):
    from supplywatch.cli import main
    p = tmp_path / "sales.csv"
    _sales().to_csv(p, index=False)
    main(["reorder", "--sales", str(p), "--out", str(tmp_path / "r.csv")])
    assert "order_qty" in pd.read_csv(tmp_path / "r.csv").columns
