from pathlib import Path

import pandas as pd

from supplywatch import reorder

EX = Path(__file__).resolve().parents[1] / "examples"


def test_shop_example_matches_expected(tmp_path):
    out = reorder.main(["--sales", str(EX / "shop_sales.csv"), "--stock", str(EX / "shop_stock.csv"),
                        "--lead-weeks", "1", "--today", "2026-12-01", "--out", str(tmp_path / "r.csv")])
    exp = pd.read_csv(EX / "expected_reorder.csv")
    assert list(out["product"]) == list(exp["product"])
    assert list(out["order_qty"].astype(str)) == list(exp["order_qty"].astype(str))


def test_stock_columns_are_named_clearly():
    sales = pd.read_csv(EX / "shop_sales.csv")
    try:
        reorder.plan(sales, pd.DataFrame({"sku": ["x"], "count": [1]}), today=pd.Timestamp("2026-12-01"))
    except ValueError as e:
        assert "product column" in str(e)
    else:
        raise AssertionError("expected a clear error")
